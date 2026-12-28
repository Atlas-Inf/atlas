// SPDX-License-Identifier: AGPL-3.0-only

//! GPU tests (`#[ignore]`; a GB10 and the deepseek-v4.1-flash kernel target)
//! for the V4.1 attention kernels.
//!
//!   cargo test --release -p spark-model --lib deepseek_v41::ops -- --ignored --nocapture --test-threads=1
//!
//! The replay test also needs the reference recording
//! (`sparkseek/results/2026-11-15-reference-layers`, `ATLAS_DSV41_REC`) and
//! the released checkpoint (`ATLAS_DSV41_CKPT`).

use std::path::Path;

use anyhow::{Context, Result};
use spark_runtime::gpu::{DevicePtr, GpuBackend};

use super::*;
use crate::layers::deepseek_v41::cache_recipe as recipe;
use crate::layers::deepseek_v41::test_support::{
    Recording, Rng, activations, backend, bf16s, download, le_bytes as bytes_of, upload,
};
use crate::weight_map::test_checkpoint::read_checkpoint_tensor;

#[test]
#[ignore = "needs a GB10 GPU and the deepseek-v4.1-flash kernel target"]
fn cache_kernels_write_what_the_host_recipe_writes() -> Result<()> {
    let gpu = backend()?;
    let k = Kernels::load(gpu)?;
    let stream = gpu.default_stream();
    let mut rng = Rng(0x0d5e_e41c_ac4e_0001);

    // Quantizers, over 300 keys of 512.
    let host = activations(&mut rng, 300 * HEAD_DIM);
    for (name, launch, rule) in [
        ("fp8", 0, recipe::fp8_quant_dequant as fn(&mut [u16])),
        ("fp4 e8m0", 1, recipe::fp4_quant_dequant_e8m0),
        ("fp4 e4m3", 2, recipe::fp4_quant_dequant_e4m3),
    ] {
        let dev = upload(gpu, &bytes_of(&host, u16::to_le_bytes))?;
        match launch {
            0 => fp8_quant_dequant(gpu, k.fp8_quant_dequant, dev, dev, host.len(), stream)?,
            1 => fp4_quant_dequant(
                gpu,
                k.fp4_quant_dequant,
                dev,
                host.len(),
                Fp4Scale::PowerOfTwoPer32,
                stream,
            )?,
            _ => fp4_quant_dequant(
                gpu,
                k.fp4_quant_dequant,
                dev,
                host.len(),
                Fp4Scale::E4m3Per16,
                stream,
            )?,
        }
        let got = download(gpu, dev, host.len())?;
        let mut want = host.clone();
        rule(&mut want);
        assert!(got == want, "{name}: the kernel and the host rule differ");
        gpu.free(dev)?;
    }

    // Rotation of the last 64 values of 3 vectors a row, at scattered
    // positions, with both of the model's frequency ladders; then back.
    let (rows, vectors, rope) = (40usize, 3usize, 64usize);
    let positions: Vec<u32> = (0..rows as u32).map(|r| r * r * 613 % 1_000_003).collect();
    let dev_positions = upload(gpu, &bytes_of(&positions, u32::to_le_bytes))?;
    for freqs in [
        recipe::rope_freqs(rope, 0, 10_000.0, 16.0, 32.0, 1.0),
        recipe::rope_freqs(rope, 65536, 160_000.0, 16.0, 32.0, 1.0),
    ] {
        let host = activations(&mut rng, rows * vectors * HEAD_DIM);
        let dev = upload(gpu, &bytes_of(&host, u16::to_le_bytes))?;
        let dev_freqs = upload(gpu, &bytes_of(&freqs, f32::to_le_bytes))?;
        rotate(
            gpu,
            k.rotate,
            dev,
            dev_positions,
            dev_freqs,
            rows,
            vectors,
            HEAD_DIM,
            rope,
            false,
            stream,
        )?;
        let got = download(gpu, dev, host.len())?;
        let mut want = host.clone();
        for (v, vector) in want.chunks_exact_mut(HEAD_DIM).enumerate() {
            recipe::rotate_pairs(
                &mut vector[HEAD_DIM - rope..],
                positions[v / vectors] as usize,
                &freqs,
            );
        }
        let same = got.iter().zip(&want).filter(|(a, b)| a == b).count();
        println!("rotate: {same} of {} values equal the host's", got.len());
        // sin and cos of a large angle may differ in the last bit between
        // the host's libm and CUDA's; a BF16 result then moves by one step.
        let worst = got
            .iter()
            .zip(&want)
            .map(|(&a, &b)| (i32::from(a) - i32::from(b)).abs())
            .max()
            .unwrap_or(0);
        assert!(
            worst <= 1 && same * 1000 >= got.len() * 999,
            "worst step {worst}"
        );
        // The values not rotated are untouched.
        for (a, b) in got.chunks_exact(HEAD_DIM).zip(host.chunks_exact(HEAD_DIM)) {
            assert!(a[..HEAD_DIM - rope] == b[..HEAD_DIM - rope]);
        }
        gpu.free(dev)?;
        gpu.free(dev_freqs)?;
    }
    Ok(())
}

/// One launch's inputs on the host: `m` queries of `h` heads over `k` index
/// columns into `keys`.
struct Case {
    q: Vec<u16>,
    keys: Vec<u16>,
    idx: Vec<i32>,
    reference: Vec<u16>,
    m: usize,
    k: usize,
}

const HEADS: usize = 64;

fn run(gpu: &dyn GpuBackend, k: &Kernels, case: &Case, sink: DevicePtr) -> Result<Vec<u16>> {
    let q = upload(gpu, &bytes_of(&case.q, u16::to_le_bytes))?;
    let keys = upload(gpu, &bytes_of(&case.keys, u16::to_le_bytes))?;
    let idx = upload(gpu, &bytes_of(&case.idx, i32::to_le_bytes))?;
    let out = gpu.alloc(case.q.len() * 2)?;
    let records = gpu.alloc(attn_records(case.m, HEADS))?;
    sparse_attn(
        gpu,
        k,
        q,
        keys,
        keys,
        idx,
        sink,
        out,
        records,
        case.m,
        HEADS,
        case.k,
        case.k,
        None,
        false,
        None,
        gpu.default_stream(),
    )?;
    let got = download(gpu, out, case.q.len())?;
    for p in [q, keys, idx, out, records] {
        gpu.free(p)?;
    }
    Ok(got)
}

/// Plain softmax attention of one query head, in f64.
fn exact(q: &[u16], keys: &[u16], idx: &[i32], sink: f32) -> Vec<f64> {
    let value = |bits: u16| f64::from(recipe::bf16_to_f32(bits));
    let rows: Vec<&[u16]> = idx
        .iter()
        .filter(|&&i| i >= 0)
        .map(|&i| &keys[i as usize * HEAD_DIM..][..HEAD_DIM])
        .collect();
    let logits: Vec<f64> = rows
        .iter()
        .map(|row| {
            q.iter()
                .zip(*row)
                .map(|(&a, &b)| value(a) * value(b))
                .sum::<f64>()
                * (HEAD_DIM as f64).powf(-0.5)
        })
        .collect();
    let peak = logits.iter().copied().fold(f64::from(sink), f64::max);
    let weights: Vec<f64> = logits.iter().map(|l| (l - peak).exp()).collect();
    let total = weights.iter().sum::<f64>() + (f64::from(sink) - peak).exp();
    (0..HEAD_DIM)
        .map(|d| {
            rows.iter()
                .zip(&weights)
                .map(|(row, w)| w * value(row[d]))
                .sum::<f64>()
                / total
        })
        .collect()
}

fn rel_l2(got: &[u16], want: &[u16]) -> f64 {
    let value = |bits: u16| f64::from(recipe::bf16_to_f32(bits));
    let (mut diff, mut norm) = (0.0, 0.0);
    for (&a, &b) in got.iter().zip(want) {
        diff += (value(a) - value(b)).powi(2);
        norm += value(b).powi(2);
    }
    (diff / norm).sqrt()
}

#[test]
#[ignore = "needs a GB10 GPU, the deepseek-v4.1-flash kernel target, ATLAS_DSV41_REC and ATLAS_DSV41_CKPT"]
fn attention_replays_the_reference_recording() -> Result<()> {
    let rec = Recording::open()?;
    let ckpt = std::env::var("ATLAS_DSV41_CKPT").context("ATLAS_DSV41_CKPT=<checkpoint dir>")?;
    let gpu = backend()?;
    let k = Kernels::load(gpu)?;
    let (prefill, decode) = (rec.prefill, rec.decode);

    // 20, 21 and 35 are where a whole block's attention is furthest from the
    // reference.
    for layer in rec.sample(&[0, 1, 2], &[20, 21, 35]) {
        let l = format!("L{layer}.");
        let (_, _, sink) =
            read_checkpoint_tensor(Path::new(&ckpt), &format!("layers.{layer}.attn.attn_sink"))?;
        let sink_host: Vec<f32> = sink
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        anyhow::ensure!(
            sink_host.len() == HEADS,
            "attn_sink has {} heads",
            sink_host.len()
        );
        let sink_dev = upload(gpu, &sink)?;

        // Prefill: queries spread over the prompt, and its last positions.
        let (_, q) = rec.prefill(&format!("{l}sa_q"))?;
        let (_, o) = rec.prefill(&format!("{l}sa_o"))?;
        let (_, keys) = rec.prefill(&format!("{l}sa_kv"))?;
        let (idx_shape, idx) = rec.prefill(&format!("{l}sa_idxs"))?;
        let width = idx_shape[2];
        let picks: Vec<usize> = (0..24)
            .map(|i| i * (prefill - 1) / 23)
            .chain(prefill - 24..prefill)
            .collect();
        let per_query = HEADS * HEAD_DIM * 2;
        let gather = |all: &[u8], each: usize| -> Vec<u8> {
            picks
                .iter()
                .flat_map(|&p| all[p * each..(p + 1) * each].iter().copied())
                .collect()
        };
        let case = Case {
            q: bf16s(&gather(&q, per_query)),
            keys: bf16s(&keys),
            idx: gather(&idx, width * 4)
                .chunks_exact(4)
                .map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect(),
            reference: bf16s(&gather(&o, per_query)),
            m: picks.len(),
            k: width,
        };
        let got = run(gpu, &k, &case, sink_dev)?;
        let against_reference = rel_l2(&got, &case.reference);
        let equal = got
            .iter()
            .zip(&case.reference)
            .filter(|(a, b)| a == b)
            .count();

        // Plain softmax in f64, on a few heads of a few queries: the
        // reference's schedule is not it, by the BF16 rounding of the weights.
        let (mut diff, mut norm) = (0.0f64, 0.0f64);
        for query in (0..case.m).step_by(6) {
            for head in (0..HEADS).step_by(13) {
                let at = (query * HEADS + head) * HEAD_DIM;
                let want = exact(
                    &case.q[at..at + HEAD_DIM],
                    &case.keys,
                    &case.idx[query * width..(query + 1) * width],
                    sink_host[head],
                );
                for (d, w) in want.iter().enumerate() {
                    diff += (f64::from(recipe::bf16_to_f32(got[at + d])) - w).powi(2);
                    norm += w * w;
                }
            }
        }
        let from_exact = (diff / norm).sqrt();
        println!(
            "layer {layer} prefill: {} queries x {width} keys, {:.3}% of values equal the reference's ({against_reference:.2e} away); {from_exact:.2e} from plain softmax",
            case.m,
            100.0 * equal as f64 / got.len() as f64
        );
        assert!(
            equal * 1000 >= got.len() * 995 && against_reference < 2e-4,
            "layer {layer} prefill: {equal} of {} values equal, {against_reference:.3e} away",
            got.len()
        );
        assert!(
            from_exact < 3e-3,
            "layer {layer} prefill: {from_exact:.3e} from plain softmax"
        );

        // A query alone gives the same bytes as it did among the others.
        for query in [0, case.m / 2, case.m - 1] {
            let alone = Case {
                q: case.q[query * HEADS * HEAD_DIM..(query + 1) * HEADS * HEAD_DIM].to_vec(),
                keys: case.keys.clone(),
                idx: case.idx[query * width..(query + 1) * width].to_vec(),
                reference: Vec::new(),
                m: 1,
                k: width,
            };
            let bytes = run(gpu, &k, &alone, sink_dev)?;
            assert!(
                bytes[..] == got[query * HEADS * HEAD_DIM..(query + 1) * HEADS * HEAD_DIM],
                "layer {layer}: query {query} alone differs"
            );
        }

        // Decode: every recorded step.
        let mut worst = 0.0f64;
        for step in 0..decode {
            let (_, q) = rec.step(&format!("{l}sa_q"), step)?;
            let (_, o) = rec.step(&format!("{l}sa_o"), step)?;
            let (_, keys) = rec.step(&format!("{l}sa_kv"), step)?;
            let (idx_shape, idx) = rec.step(&format!("{l}sa_idxs"), step)?;
            let width = *idx_shape.last().context("idx shape")?;
            let case = Case {
                q: bf16s(&q),
                keys: bf16s(&keys),
                idx: idx
                    .chunks_exact(4)
                    .map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                    .collect(),
                reference: bf16s(&o),
                m: 1,
                k: width,
            };
            let got = run(gpu, &k, &case, sink_dev)?;
            worst = worst.max(rel_l2(&got, &case.reference));
        }
        println!("layer {layer} decode: {decode} steps, worst {worst:.2e} from the reference");
        assert!(
            worst < 4e-4,
            "layer {layer} decode: {worst:.3e} from the reference"
        );
        gpu.free(sink_dev)?;
    }
    Ok(())
}

/// The tensor-core form of `m` queries of `case`'s first, as a batch runs
/// them or, below 64 of them, spread over a grid row.
fn run_on_tensor_cores(
    gpu: &dyn GpuBackend,
    k: &Kernels,
    case: &Case,
    m: usize,
    sink: DevicePtr,
) -> Result<Vec<u16>> {
    run_coded(gpu, k, case, m, sink, None)
}

/// The same, with the output left in `coded` where one is given.
fn run_coded(
    gpu: &dyn GpuBackend,
    k: &Kernels,
    case: &Case,
    m: usize,
    sink: DevicePtr,
    coded: Option<Coded>,
) -> Result<Vec<u16>> {
    let values = m * HEADS * HEAD_DIM;
    let q = upload(gpu, &bytes_of(&case.q[..values], u16::to_le_bytes))?;
    let keys = upload(gpu, &bytes_of(&case.keys, u16::to_le_bytes))?;
    let idx = upload(gpu, &bytes_of(&case.idx[..m * case.k], i32::to_le_bytes))?;
    let out = gpu.alloc(values * 2)?;
    let records = gpu.alloc(attn_records(m, HEADS))?;
    let stream = gpu.default_stream();
    sparse_attn(
        gpu, k, q, keys, keys, idx, sink, out, records, m, HEADS, case.k, case.k, None, true,
        coded, stream,
    )?;
    let got = download(gpu, out, values)?;
    for p in [q, keys, idx, out, records] {
        gpu.free(p)?;
    }
    Ok(got)
}

/// `m` queries over `columns` of `keys` keys, some of them missing.
fn sparse_case(rng: &mut Rng, m: usize, keys: usize, columns: usize) -> Case {
    Case {
        q: activations(rng, m * HEADS * HEAD_DIM),
        keys: activations(rng, keys * HEAD_DIM),
        idx: (0..m * columns)
            .map(|_| match rng.next() % 9 {
                0 => -1,
                _ => (rng.next() % keys as u64) as i32,
            })
            .collect(),
        reference: Vec::new(),
        m,
        k: columns,
    }
}

#[test]
#[ignore = "needs a GB10 GPU and the deepseek-v4.1-flash kernel target"]
fn a_few_queries_spread_over_the_gpu_leave_a_batchs_bytes() -> Result<()> {
    let gpu = backend()?;
    let k = Kernels::load(gpu)?;
    let mut rng = Rng(0x7c5a_11ce);
    let sink: Vec<f32> = (0..HEADS).map(|h| h as f32 / 64.0 - 0.5).collect();
    let sink_dev = upload(gpu, &bytes_of(&sink, f32::to_le_bytes))?;
    // Key counts that end inside a step of 64 and on one, with keys missing.
    for (keys, columns) in [(700usize, 640usize), (300, 133), (90, 64)] {
        let m = 64;
        let case = sparse_case(&mut rng, m, keys, columns);
        let batch = run_on_tensor_cores(gpu, &k, &case, m, sink_dev)?;
        for few in [1usize, 6, 16] {
            let spread = run_on_tensor_cores(gpu, &k, &case, few, sink_dev)?;
            let err = rel_l2(&spread, &batch[..few * HEADS * HEAD_DIM]);
            assert!(
                err < 1e-3,
                "{few} queries over {columns} keys differ from the batch's (rel_l2={err:.3e})"
            );
        }
    }
    gpu.free(sink_dev)
}

/// A batch's output left in codes is `dsv41_mx_quant` of its output in
/// values, a group of eight heads an operand: the codes, and the scales in
/// their tiles.
#[test]
#[ignore = "needs a GB10 GPU and the deepseek-v4.1-flash kernel target"]
fn a_batchs_output_in_codes_is_its_output_rounded() -> Result<()> {
    use crate::layers::deepseek_v41::gemm::{GemmScratch, Input};
    use crate::layers::ops::{mx_lt_inner_pad, mx_lt_scale_bytes, mx_lt_sf_offset};
    const GROUP_HEADS: usize = 8;
    let gpu = backend()?;
    let k = Kernels::load(gpu)?;
    let stream = gpu.default_stream();
    let mut rng = Rng(0x51de_c0de);
    let sink: Vec<f32> = (0..HEADS).map(|h| h as f32 / 64.0 - 0.5).collect();
    let sink_dev = upload(gpu, &bytes_of(&sink, f32::to_le_bytes))?;
    let (m, keys, columns) = (64usize, 300usize, 133usize);
    let case = sparse_case(&mut rng, m, keys, columns);
    let (groups, width) = (HEADS / GROUP_HEADS, GROUP_HEADS * HEAD_DIM);
    let scale_bytes = mx_lt_scale_bytes(m, width);
    let coded = Coded {
        codes: gpu.alloc(groups * m * width)?,
        code_stride: m * width,
        scales: gpu.alloc(groups * scale_bytes)?,
        scale_stride: scale_bytes,
        group_heads: GROUP_HEADS,
    };
    let values = run_on_tensor_cores(gpu, &k, &case, m, sink_dev)?;
    run_coded(gpu, &k, &case, m, sink_dev, Some(coded))?;
    let read = |p: DevicePtr, bytes: usize| -> Result<Vec<u8>> {
        gpu.synchronize(stream)?;
        let mut out = vec![0u8; bytes];
        gpu.copy_d2h(p, &mut out)?;
        Ok(out)
    };
    let x = upload(gpu, &bytes_of(&values, u16::to_le_bytes))?;
    let scratch = GemmScratch::alloc(gpu, m, width)?;
    let pad = mx_lt_inner_pad(width);
    for group in 0..groups {
        let of = Input::rows(x.offset(group * width * 2), HEADS * HEAD_DIM);
        let want = scratch.quantize(gpu, of, m, width, stream)?;
        let (want_q, want_sf) = (read(want.q, m * width)?, read(want.sf, scale_bytes)?);
        let got = coded.operand(group);
        let (got_q, got_sf) = (read(got.q, m * width)?, read(got.sf, scale_bytes)?);
        assert!(got_q == want_q, "group {group}: the codes differ");
        for row in 0..m {
            for block in 0..width / 32 {
                let at = mx_lt_sf_offset(row, block, pad);
                assert!(
                    got_sf[at] == want_sf[at] && got_sf[at] != 0,
                    "group {group}, row {row}, block {block}: scale {} for {}",
                    got_sf[at],
                    want_sf[at]
                );
            }
        }
    }
    println!("{groups} groups of {m} rows: the output in codes is its values rounded");
    for p in [sink_dev, coded.codes, coded.scales, x] {
        gpu.free(p)?;
    }
    Ok(())
}

#[test]
#[ignore = "needs a GB10 GPU and the deepseek-v4.1-flash kernel target"]
fn native_fp4_kv_and_mxfp4_indexer_bit_exact_vs_qdq_bf16() -> Result<()> {
    let gpu = backend()?;
    let stream = gpu.default_stream();
    let k = Kernels::load(gpu)?;
    let ik = super::super::index::IndexKernels::load(gpu)?;
    let mut rng = Rng(0xF441_CAFE);

    // 1. Native 288B NVFP4 `keys_b` vs QDQ BF16 `keys_a` across plain, splitk, batch, and logits+few!
    let (n_keys, cols, split) = (320usize, 256usize, 128usize);
    let q_host = activations(&mut rng, 64 * HEADS * HEAD_DIM);
    let keys_host = activations(&mut rng, n_keys * HEAD_DIM);
    let mut idx_host = vec![-1i32; 64 * cols];
    for r in 0..64 {
        for c in 0..cols {
            idx_host[r * cols + c] = if (r + c) % 11 == 0 {
                -1
            } else {
                ((r * 7 + c * 3) % n_keys) as i32
            };
        }
    }
    let sink: Vec<f32> = (0..HEADS).map(|h| h as f32 / 64.0 - 0.5).collect();
    let q_dev = upload(gpu, &bytes_of(&q_host, u16::to_le_bytes))?;
    let keys_qdq = upload(gpu, &bytes_of(&keys_host, u16::to_le_bytes))?;
    let keys_fp4 = gpu.alloc(n_keys * FP4_KV_BYTES)?;
    // Pack raw BF16 -> 288B NVFP4, AND QDQ raw BF16 in-place using the reference kernel.
    pack_kv_fp4(gpu, k.pack_kv_fp4, keys_qdq, keys_fp4, n_keys, stream)?;
    fp4_quant_dequant(
        gpu,
        k.fp4_quant_dequant,
        keys_qdq,
        n_keys * HEAD_DIM,
        Fp4Scale::E4m3Per16,
        stream,
    )?;
    let idx_dev = upload(gpu, &bytes_of(&idx_host, i32::to_le_bytes))?;
    let sink_dev = upload(gpu, &bytes_of(&sink, f32::to_le_bytes))?;
    let (out_ref, out_fp4) = (
        gpu.alloc(64 * HEADS * HEAD_DIM * 2)?,
        gpu.alloc(64 * HEADS * HEAD_DIM * 2)?,
    );
    let records = gpu.alloc(attn_records(64, HEADS))?;
    for &(m, batch) in &[(1usize, false), (1, true), (6, true), (64, true)] {
        // Reference: all `cols` read from QDQ BF16 `keys_a` (`split = cols`).
        sparse_attn(
            gpu, k_ref(&k), q_dev, keys_qdq, keys_fp4, idx_dev, sink_dev, out_ref, records, m,
            HEADS, cols, cols, None, batch, None, stream,
        )?;
        // Native FP4: `[0..split)` from BF16 `keys_a`, `[split..cols)` from 288B NVFP4 `keys_b`!
        sparse_attn(
            gpu, k_ref(&k), q_dev, keys_qdq, keys_fp4, idx_dev, sink_dev, out_fp4, records, m,
            HEADS, cols, split, None, batch, None, stream,
        )?;
        let ref_b = download(gpu, out_ref, m * HEADS * HEAD_DIM)?;
        let fp4_b = download(gpu, out_fp4, m * HEADS * HEAD_DIM)?;
        assert_eq!(
            ref_b, fp4_b,
            "native 288B NVFP4 keys_b must be 100% BIT-EXACT vs QDQ BF16 (m={m}, batch={batch})!"
        );
    }
    // Also verify plain `dsv41_sparse_attn`!
    sparse_attn_plain(
        gpu, k.sparse_attn, q_dev, keys_qdq, keys_fp4, idx_dev, sink_dev, out_ref, 1, HEADS, cols,
        cols, stream,
    )?;
    sparse_attn_plain(
        gpu, k.sparse_attn, q_dev, keys_qdq, keys_fp4, idx_dev, sink_dev, out_fp4, 1, HEADS, cols,
        split, stream,
    )?;
    assert_eq!(
        download(gpu, out_ref, HEADS * HEAD_DIM)?,
        download(gpu, out_fp4, HEADS * HEAD_DIM)?,
        "plain dsv41_sparse_attn 288B NVFP4 keys_b must be BIT-EXACT vs QDQ BF16!"
    );

    // 2. Native SoA MXFP4 index keys (`dsv41_pack_ik_mxfp4`): TC score vs plain FP64 reference!
    let (groups, iheads, im) = (256usize, 32usize, 4usize);
    let ik_host = activations(&mut rng, groups * 128);
    let iq_host = activations(&mut rng, im * iheads * 128);
    let iw_host = activations(&mut rng, im * iheads);
    let ik_bf16 = upload(gpu, &bytes_of(&ik_host, u16::to_le_bytes))?;
    let iq_dev = upload(gpu, &bytes_of(&iq_host, u16::to_le_bytes))?;
    let iw_dev = upload(gpu, &bytes_of(&iw_host, u16::to_le_bytes))?;
    fp4_quant_dequant(
        gpu,
        k.fp4_quant_dequant,
        iq_dev,
        im * iheads * 128,
        Fp4Scale::PowerOfTwoPer32,
        stream,
    )?;
    let ik_data = gpu.alloc(groups * IK_DATA_BYTES)?;
    let ik_scales = gpu.alloc(groups * IK_SCALE_BYTES)?;
    pack_ik_mxfp4(gpu, k.pack_ik_mxfp4, ik_bf16, ik_data, ik_scales, groups, stream)?;
    let (p_plain, p_tc) = (gpu.alloc(im * groups * 4)?, gpu.alloc(im * groups * 4)?);
    let queries = super::super::index::Queries {
        count: im,
        position: groups - 1,
        ratio: 1,
        stride: groups,
    };
    let wscale = super::super::index::head_weight_scale(iheads);
    super::super::index::score_rows(
        gpu, ik.score, iq_dev, ik_data, ik_scales, iw_dev, p_plain, iheads, queries, wscale, stream,
    )?;
    super::super::index::score_rows_tc(
        gpu, ik.score_tc, iq_dev, ik_data, ik_scales, iw_dev, p_tc, iheads, queries, wscale, stream,
    )?;
    gpu.synchronize(stream)?;
    let (mut b_plain, mut b_tc) = (vec![0u8; im * groups * 4], vec![0u8; im * groups * 4]);
    gpu.copy_d2h(p_plain, &mut b_plain)?;
    gpu.copy_d2h(p_tc, &mut b_tc)?;
    assert_eq!(
        b_plain, b_tc,
        "SoA MXFP4 dsv41_index_score_tc must match dsv41_index_score BIT-EXACT!"
    );

    println!("[Native FP4 KV (288B) + MXFP4 Indexer (68B)] 100% BIT-EXACT across all attention & indexer kernels!");
    Ok(())
}

fn k_ref(k: &Kernels) -> &Kernels {
    k
}

#[test]
#[ignore = "needs a GB10 GPU and the deepseek-v4.1-flash kernel target"]
fn h24_matches_h16_bit_exact_and_benchmarks() -> Result<()> {
    let gpu = backend()?;
    let k = Kernels::load(gpu)?;
    let stream = gpu.default_stream();
    let mut rng = Rng(0x2424_5e3d_b001);
    let h = 24usize;
    let (n_keys, cols, split, rope) = (800usize, 640usize, 128usize, 64usize);
    let max_m = 256usize;
    let q_host = activations(&mut rng, max_m * h * HEAD_DIM);
    let k_host = activations(&mut rng, n_keys * HEAD_DIM);
    let sink_host: Vec<f32> = (0..h).map(|i| -2.0 + (i as f32) * 0.15).collect();
    let freqs_host = recipe::rope_freqs(rope, 0, 10_000.0, 16.0, 32.0, 1.0);
    let pos_host: Vec<u32> = (0..max_m as u32).map(|i| 1024 + i).collect();
    let mut idx_host = Vec::with_capacity(max_m * cols);
    for r in 0..max_m {
        for c in 0..cols {
            let v = if c >= cols - 17 && (r + c) % 3 == 0 {
                -1i32
            } else {
                ((r * 7 + c * 13) % n_keys) as i32
            };
            idx_host.push(v);
        }
    }
    let q_dev = upload(gpu, &bytes_of(&q_host, u16::to_le_bytes))?;
    let keys_bf16 = upload(gpu, &bytes_of(&k_host, u16::to_le_bytes))?;
    let keys_fp4 = gpu.alloc(n_keys * FP4_KV_BYTES)?;
    pack_kv_fp4(gpu, k.pack_kv_fp4, keys_bf16, keys_fp4, n_keys, stream)?;
    let idx_dev = upload(gpu, &bytes_of(&idx_host, i32::to_le_bytes))?;
    let sink_dev = upload(gpu, &bytes_of(&sink_host, f32::to_le_bytes))?;
    let freqs_dev = upload(gpu, &bytes_of(&freqs_host, f32::to_le_bytes))?;
    let pos_dev = upload(gpu, &bytes_of(&pos_host, u32::to_le_bytes))?;
    let out_h16 = gpu.alloc(max_m * h * HEAD_DIM * 2)?;
    let out_h24 = gpu.alloc(max_m * h * HEAD_DIM * 2)?;
    let out_q16 = gpu.alloc(max_m * h * HEAD_DIM)?;
    let out_sf16 = gpu.alloc(max_m * h * 16)?;
    let out_q24 = gpu.alloc(max_m * h * HEAD_DIM)?;
    let out_sf24 = gpu.alloc(max_m * h * 16)?;
    let records = gpu.alloc(attn_records(max_m, h))?;
    let scale = (HEAD_DIM as f32).powf(-0.5);

    // 1. Split-K decode parity (M=1, 6, 16) for BF16 output AND fused MXFP8 output,
    //    plus QTAIL split-buffer parity (q_local_heads=17, tail=7).
    for m in [1usize, 6, 16] {
        let groups16 = (m * 2) as u32;
        let steps = cols.div_ceil(64) as u32;
        let splits16 = steps.max(1).min((48 / groups16).max(1)).min(10);
        let splits24 = steps.max(1).min((48 / m as u32).max(1)).min(10);
        let block = [256u32, 1, 1];
        // Reference h16 (using same splits24 to test bit-exact accumulation order, then splits16 for numeric closeness)
        for &same_splits in &[true, false] {
            let sp_ref = if same_splits { splits24 } else { splits16 };
            KernelLaunch::new(gpu, k.attn_splitk)
                .grid([sp_ref, groups16, 1]).block(block)
                .arg_ptr(q_dev).arg_ptr(keys_bf16).arg_ptr(keys_fp4).arg_ptr(idx_dev)
                .arg_ptr(records).arg_u32(h as u32).arg_u32(cols as u32).arg_u32(split as u32)
                .arg_f32(scale).arg_ptr(pos_dev).arg_ptr(freqs_dev).arg_u32(rope as u32)
                .launch(stream)?;
            KernelLaunch::new(gpu, k.attn_splitk_combine)
                .grid([16, groups16, 1]).block(block)
                .arg_ptr(records).arg_ptr(sink_dev).arg_ptr(out_h16)
                .arg_ptr(DevicePtr::NULL).arg_ptr(DevicePtr::NULL)
                .arg_u32(h as u32).arg_u32(sp_ref)
                .arg_ptr(pos_dev).arg_ptr(freqs_dev).arg_u32(rope as u32)
                .launch(stream)?;
            KernelLaunch::new(gpu, k.attn_splitk_h24)
                .grid([splits24, m as u32, 1]).block(block)
                .arg_ptr(q_dev).arg_ptr(DevicePtr::NULL).arg_u32(24u32)
                .arg_ptr(keys_bf16).arg_ptr(keys_fp4).arg_ptr(idx_dev)
                .arg_ptr(records).arg_u32(cols as u32).arg_u32(split as u32)
                .arg_f32(scale).arg_ptr(pos_dev).arg_ptr(freqs_dev).arg_u32(rope as u32)
                .launch(stream)?;
            KernelLaunch::new(gpu, k.attn_splitk_combine_h24)
                .grid([16, m as u32, 1]).block(block)
                .arg_ptr(records).arg_ptr(sink_dev).arg_ptr(out_h24)
                .arg_ptr(DevicePtr::NULL).arg_ptr(DevicePtr::NULL)
                .arg_u32(splits24)
                .arg_ptr(pos_dev).arg_ptr(freqs_dev).arg_u32(rope as u32)
                .launch(stream)?;
            let a = download(gpu, out_h16, m * h * HEAD_DIM)?;
            let b = download(gpu, out_h24, m * h * HEAD_DIM)?;
            if same_splits {
                assert_eq!(a, b, "h24 splitk must be 100% BIT-EXACT to h16 at same splits (m={m})!");
            } else {
                let l2 = rel_l2(&a, &b);
                assert!(l2 < 1e-3, "h24 splitk rel_l2={l2:.3e} vs h16 (m={m})");
            }
        }
        // Fused MXFP8 output parity at same splits
        KernelLaunch::new(gpu, k.attn_splitk)
            .grid([splits24, groups16, 1]).block(block)
            .arg_ptr(q_dev).arg_ptr(keys_bf16).arg_ptr(keys_fp4).arg_ptr(idx_dev)
            .arg_ptr(records).arg_u32(h as u32).arg_u32(cols as u32).arg_u32(split as u32)
            .arg_f32(scale).arg_ptr(pos_dev).arg_ptr(freqs_dev).arg_u32(rope as u32)
            .launch(stream)?;
        KernelLaunch::new(gpu, k.attn_splitk_combine)
            .grid([16, groups16, 1]).block(block)
            .arg_ptr(records).arg_ptr(sink_dev).arg_ptr(out_h16)
            .arg_ptr(out_q16).arg_ptr(out_sf16)
            .arg_u32(h as u32).arg_u32(splits24)
            .arg_ptr(pos_dev).arg_ptr(freqs_dev).arg_u32(rope as u32)
            .launch(stream)?;
        KernelLaunch::new(gpu, k.attn_splitk_h24)
            .grid([splits24, m as u32, 1]).block(block)
            .arg_ptr(q_dev).arg_ptr(DevicePtr::NULL).arg_u32(24u32)
            .arg_ptr(keys_bf16).arg_ptr(keys_fp4).arg_ptr(idx_dev)
            .arg_ptr(records).arg_u32(cols as u32).arg_u32(split as u32)
            .arg_f32(scale).arg_ptr(pos_dev).arg_ptr(freqs_dev).arg_u32(rope as u32)
            .launch(stream)?;
        KernelLaunch::new(gpu, k.attn_splitk_combine_h24)
            .grid([16, m as u32, 1]).block(block)
            .arg_ptr(records).arg_ptr(sink_dev).arg_ptr(out_h24)
            .arg_ptr(out_q24).arg_ptr(out_sf24)
            .arg_u32(splits24)
            .arg_ptr(pos_dev).arg_ptr(freqs_dev).arg_u32(rope as u32)
            .launch(stream)?;
        gpu.synchronize(stream)?;
        let (mut q16, mut q24) = (vec![0u8; m * h * HEAD_DIM], vec![0u8; m * h * HEAD_DIM]);
        let (mut s16, mut s24) = (vec![0u8; m * h * 16], vec![0u8; m * h * 16]);
        gpu.copy_d2h(out_q16, &mut q16)?;
        gpu.copy_d2h(out_q24, &mut q24)?;
        gpu.copy_d2h(out_sf16, &mut s16)?;
        gpu.copy_d2h(out_sf24, &mut s24)?;
        assert_eq!(q16, q24, "h24 fused MXFP8 codes must be BIT-EXACT (m={m})!");
        assert_eq!(s16, s24, "h24 fused MXFP8 scales must be BIT-EXACT (m={m})!");
    }

    // 2. QTAIL split-buffer parity (q_local=17, q_tail=7) at M=6
    {
        let (m, q_loc, q_tl) = (6usize, 17usize, 7usize);
        let mut ql_host = Vec::with_capacity(m * q_loc * HEAD_DIM);
        let mut qt_host = Vec::with_capacity(m * q_tl * HEAD_DIM);
        for r in 0..m {
            let row_base = r * h * HEAD_DIM;
            ql_host.extend_from_slice(&q_host[row_base..row_base + q_loc * HEAD_DIM]);
            qt_host.extend_from_slice(&q_host[row_base + q_loc * HEAD_DIM..row_base + h * HEAD_DIM]);
        }
        let ql_dev = upload(gpu, &bytes_of(&ql_host, u16::to_le_bytes))?;
        let qt_dev = upload(gpu, &bytes_of(&qt_host, u16::to_le_bytes))?;
        let splits = 8u32;
        KernelLaunch::new(gpu, k.attn_splitk_h24)
            .grid([splits, m as u32, 1]).block([256, 1, 1])
            .arg_ptr(q_dev).arg_ptr(DevicePtr::NULL).arg_u32(24u32)
            .arg_ptr(keys_bf16).arg_ptr(keys_fp4).arg_ptr(idx_dev)
            .arg_ptr(records).arg_u32(cols as u32).arg_u32(split as u32)
            .arg_f32(scale).arg_ptr(pos_dev).arg_ptr(freqs_dev).arg_u32(rope as u32)
            .launch(stream)?;
        KernelLaunch::new(gpu, k.attn_splitk_combine_h24)
            .grid([16, m as u32, 1]).block([256, 1, 1])
            .arg_ptr(records).arg_ptr(sink_dev).arg_ptr(out_h16)
            .arg_ptr(DevicePtr::NULL).arg_ptr(DevicePtr::NULL)
            .arg_u32(splits).arg_ptr(pos_dev).arg_ptr(freqs_dev).arg_u32(rope as u32)
            .launch(stream)?;
        KernelLaunch::new(gpu, k.attn_splitk_h24)
            .grid([splits, m as u32, 1]).block([256, 1, 1])
            .arg_ptr(ql_dev).arg_ptr(qt_dev).arg_u32(q_loc as u32)
            .arg_ptr(keys_bf16).arg_ptr(keys_fp4).arg_ptr(idx_dev)
            .arg_ptr(records).arg_u32(cols as u32).arg_u32(split as u32)
            .arg_f32(scale).arg_ptr(pos_dev).arg_ptr(freqs_dev).arg_u32(rope as u32)
            .launch(stream)?;
        KernelLaunch::new(gpu, k.attn_splitk_combine_h24)
            .grid([16, m as u32, 1]).block([256, 1, 1])
            .arg_ptr(records).arg_ptr(sink_dev).arg_ptr(out_h24)
            .arg_ptr(DevicePtr::NULL).arg_ptr(DevicePtr::NULL)
            .arg_u32(splits).arg_ptr(pos_dev).arg_ptr(freqs_dev).arg_u32(rope as u32)
            .launch(stream)?;
        assert_eq!(
            download(gpu, out_h16, m * h * HEAD_DIM)?,
            download(gpu, out_h24, m * h * HEAD_DIM)?,
            "h24 QTAIL split-buffer (17+7) must be 100% BIT-EXACT!"
        );
    }

    // 3. Batch prefill parity (M=256) BF16 + Coded MXFP8
    {
        let m = max_m;
        let groups16 = (m * 2) as u32;
        KernelLaunch::new(gpu, k.attn_batch)
            .grid([groups16, 1, 1]).block([256, 1, 1])
            .arg_ptr(q_dev).arg_ptr(keys_bf16).arg_ptr(keys_fp4).arg_ptr(idx_dev)
            .arg_ptr(sink_dev).arg_ptr(out_h16).arg_u32(h as u32).arg_u32(cols as u32)
            .arg_u32(split as u32).arg_f32(scale).arg_ptr(pos_dev).arg_ptr(freqs_dev)
            .arg_u32(rope as u32).arg_ptr(DevicePtr::NULL).arg_u64(0)
            .arg_ptr(DevicePtr::NULL).arg_u64(0).arg_u32(8).arg_u32(0)
            .launch(stream)?;
        KernelLaunch::new(gpu, k.attn_batch_h24)
            .grid([m as u32, 1, 1]).block([256, 1, 1])
            .arg_ptr(q_dev).arg_ptr(keys_bf16).arg_ptr(keys_fp4).arg_ptr(idx_dev)
            .arg_ptr(sink_dev).arg_ptr(out_h24).arg_u32(cols as u32)
            .arg_u32(split as u32).arg_f32(scale).arg_ptr(pos_dev).arg_ptr(freqs_dev)
            .arg_u32(rope as u32).arg_ptr(DevicePtr::NULL).arg_u64(0)
            .arg_ptr(DevicePtr::NULL).arg_u64(0).arg_u32(8).arg_u32(0)
            .launch(stream)?;
        assert_eq!(
            download(gpu, out_h16, m * h * HEAD_DIM)?,
            download(gpu, out_h24, m * h * HEAD_DIM)?,
            "h24 batch prefill BF16 must be 100% BIT-EXACT to h16!"
        );
    }

    // 4. Microbenchmark: h16 vs h24 across decode (M=6, 640 keys) & prefill (M=256, 640 keys)
    let bench_us = |iters: usize, f: &dyn Fn() -> Result<()>| -> Result<f64> {
        for _ in 0..10 { f()?; }
        gpu.synchronize(stream)?;
        let t0 = std::time::Instant::now();
        for _ in 0..iters { f()?; }
        gpu.synchronize(stream)?;
        Ok(t0.elapsed().as_secs_f64() * 1e6 / iters as f64)
    };
    for m in [1usize, 6, 16] {
        let g16 = (m * 2) as u32;
        let sp16 = 10u32.min((48 / g16).max(1));
        let sp24 = 10u32.min((48 / m as u32).max(1));
        let t16 = bench_us(200, &|| {
            KernelLaunch::new(gpu, k.attn_splitk)
                .grid([sp16, g16, 1]).block([256, 1, 1])
                .arg_ptr(q_dev).arg_ptr(keys_bf16).arg_ptr(keys_fp4).arg_ptr(idx_dev)
                .arg_ptr(records).arg_u32(h as u32).arg_u32(cols as u32).arg_u32(split as u32)
                .arg_f32(scale).arg_ptr(pos_dev).arg_ptr(freqs_dev).arg_u32(rope as u32)
                .launch(stream)?;
            KernelLaunch::new(gpu, k.attn_splitk_combine)
                .grid([16, g16, 1]).block([256, 1, 1])
                .arg_ptr(records).arg_ptr(sink_dev).arg_ptr(out_h16)
                .arg_ptr(out_q16).arg_ptr(out_sf16)
                .arg_u32(h as u32).arg_u32(sp16)
                .arg_ptr(pos_dev).arg_ptr(freqs_dev).arg_u32(rope as u32)
                .launch(stream)
        })?;
        let t24 = bench_us(200, &|| {
            KernelLaunch::new(gpu, k.attn_splitk_h24)
                .grid([sp24, m as u32, 1]).block([256, 1, 1])
                .arg_ptr(q_dev).arg_ptr(DevicePtr::NULL).arg_u32(24u32)
                .arg_ptr(keys_bf16).arg_ptr(keys_fp4).arg_ptr(idx_dev)
                .arg_ptr(records).arg_u32(cols as u32).arg_u32(split as u32)
                .arg_f32(scale).arg_ptr(pos_dev).arg_ptr(freqs_dev).arg_u32(rope as u32)
                .launch(stream)?;
            KernelLaunch::new(gpu, k.attn_splitk_combine_h24)
                .grid([16, m as u32, 1]).block([256, 1, 1])
                .arg_ptr(records).arg_ptr(sink_dev).arg_ptr(out_h24)
                .arg_ptr(out_q24).arg_ptr(out_sf24)
                .arg_u32(sp24)
                .arg_ptr(pos_dev).arg_ptr(freqs_dev).arg_u32(rope as u32)
                .launch(stream)
        })?;
        println!(
            "[h24 splitk M={m:2} K=640] h16={t16:.1} us vs h24={t24:.1} us ({:+.1}%, 40L save={:.2} ms)",
            (t16 - t24) * 100.0 / t16,
            (t16 - t24) * 40.0 / 1000.0
        );
    }
    let tb16 = bench_us(40, &|| {
        KernelLaunch::new(gpu, k.attn_batch)
            .grid([(max_m * 2) as u32, 1, 1]).block([256, 1, 1])
            .arg_ptr(q_dev).arg_ptr(keys_bf16).arg_ptr(keys_fp4).arg_ptr(idx_dev)
            .arg_ptr(sink_dev).arg_ptr(out_h16).arg_u32(h as u32).arg_u32(cols as u32)
            .arg_u32(split as u32).arg_f32(scale).arg_ptr(pos_dev).arg_ptr(freqs_dev)
            .arg_u32(rope as u32).arg_ptr(DevicePtr::NULL).arg_u64(0)
            .arg_ptr(DevicePtr::NULL).arg_u64(0).arg_u32(8).arg_u32(0)
            .launch(stream)
    })?;
    let tb24 = bench_us(40, &|| {
        KernelLaunch::new(gpu, k.attn_batch_h24)
            .grid([max_m as u32, 1, 1]).block([256, 1, 1])
            .arg_ptr(q_dev).arg_ptr(keys_bf16).arg_ptr(keys_fp4).arg_ptr(idx_dev)
            .arg_ptr(sink_dev).arg_ptr(out_h24).arg_u32(cols as u32)
            .arg_u32(split as u32).arg_f32(scale).arg_ptr(pos_dev).arg_ptr(freqs_dev)
            .arg_u32(rope as u32).arg_ptr(DevicePtr::NULL).arg_u64(0)
            .arg_ptr(DevicePtr::NULL).arg_u64(0).arg_u32(8).arg_u32(0)
            .launch(stream)
    })?;
    println!(
        "[h24 batch  M={max_m} K=640] h16={tb16:.1} us vs h24={tb24:.1} us ({:+.1}%)",
        (tb16 - tb24) * 100.0 / tb16
    );
    Ok(())
}
