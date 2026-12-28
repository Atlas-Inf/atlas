// SPDX-License-Identifier: AGPL-3.0-only

//! GPU test (`#[ignore]`): the MoE of a token as the block runs it (every
//! expert's projections a row of one grid, from staged weights, the hidden
//! activations read in the parts they were computed in) against the launches
//! it stands for, one projection and one activation at a time, on the
//! release's weights and DeepSeek's recorded MoE inputs.
//!
//!   ATLAS_DSV41_REC=<recording with --ops> ATLAS_DSV41_CKPT=<checkpoint> \
//!     cargo test --release -p spark-model --lib deepseek_v41::block_moe -- --ignored --nocapture --test-threads=1

use std::sync::{Arc, Mutex};

use anyhow::{Context, Result};
use spark_runtime::gpu::GpuBackend;

use crate::layers::deepseek_v41::block::{BlockKernels, Handoff, Scratch, Shared};
use crate::layers::deepseek_v41::gemm::GemmWeights;
use crate::layers::deepseek_v41::moe;
use crate::layers::deepseek_v41::moe_gemm::expert_gemm_rows;
use crate::layers::deepseek_v41::ops;
use crate::layers::deepseek_v41::owned::Owned;
use crate::layers::deepseek_v41::parts::{self, Held, PARTS};
use crate::layers::deepseek_v41::test_support::{
    Recording, SHAPE, backend, block, download, free_store, picks, rows_of,
};
use crate::layers::deepseek_v41::weights::row_part;

const LAYER: usize = 1;

#[test]
#[ignore = "needs a GB10 GPU, the deepseek-v4.1-flash target, ATLAS_DSV41_REC (--ops) and ATLAS_DSV41_CKPT"]
fn the_moe_leaves_the_bytes_of_one_launch_at_a_time() -> Result<()> {
    let rec = Recording::open()?;
    let gpu = backend()?;
    let stream = gpu.default_stream();
    let shared = Shared {
        shape: SHAPE,
        held: Held::ALL,
        kernels: BlockKernels::load(gpu)?,
        scratch: Arc::new(Scratch::alloc(gpu, &SHAPE, 16)?),
        handoff: Arc::new(Mutex::new(Handoff::default())),
    };
    let (block, store) = block(gpu, LAYER, true, shared)?;
    let (s, k, sc, w) = (
        &block.shared.shape,
        &block.shared.kernels,
        &block.shared.scratch,
        &block.weights.moe,
    );
    let (slots, rows, n) = (s.top_k + 1, s.inter / PARTS, s.hidden / PARTS);
    let picks = picks(&rec, 12);
    let inputs = rows_of(
        &rec.prefill(&format!("L{LAYER}.op.ffn.in"))?.1,
        s.hidden,
        &picks,
    );
    // A part's gate and up rows; every slot's whole hidden activation; and
    // one part of the slots' outputs and of their sum.
    let (gate, up) = (gpu.alloc(rows * 2)?, gpu.alloc(rows * 2)?);
    let inner = gpu.alloc(slots * s.inter * 2)?;
    let (slot_out, one) = (gpu.alloc(slots * n * 2)?, gpu.alloc(n * 2)?);
    let read = |p, bytes: usize| -> Result<Vec<u8>> {
        gpu.synchronize(stream)?;
        let mut out = vec![0u8; bytes];
        gpu.copy_d2h(p, &mut out)?;
        Ok(out)
    };
    let mut compared = 0usize;
    for token in 0..picks.len() {
        gpu.synchronize(stream)?;
        gpu.copy_h2d(
            &inputs[token * s.hidden * 2..(token + 1) * s.hidden * 2],
            sc.normed,
        )?;
        ops::fp8_quant_dequant(
            gpu,
            k.cache.fp8_quant_dequant,
            sc.normed,
            sc.quantized,
            s.hidden,
            stream,
        )?;
        block.moe(gpu, 1, None, None, None, stream)?;
        let fused = read(sc.moe_out, PARTS * n * 2)?;
        let chosen: Vec<usize> = read(sc.chosen, s.top_k * 4)?
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]) as usize)
            .collect();
        let weights: Vec<f32> = read(sc.weights, s.top_k * 4)?
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        assert!(
            chosen.windows(2).all(|pair| pair[0] < pair[1]),
            "token {token}: {chosen:?} is not in expert order"
        );
        // The projections and the weight of a slot's expert, the last slot
        // being the shared one: FP8, and unweighted.
        let expert = |part: usize, slot: usize| -> Result<_> {
            let slab = w.experts[part].context("every part is held")?;
            Ok(match slot < s.top_k {
                true => {
                    let e = chosen[slot];
                    (
                        k.parts.fp4,
                        [slab.w1(e), slab.w3(e), slab.w2(e)],
                        weights[slot],
                    )
                }
                false => (
                    k.parts.fp8,
                    [
                        row_part(&w.shared_w1, part),
                        row_part(&w.shared_w3, part),
                        w.shared_w2[part].expect("shared_w2 column part"),
                    ],
                    1.0,
                ),
            })
        };
        let x = sc.quantized;
        for part in 0..PARTS {
            for slot in 0..slots {
                let (kernel, [w1, w3, _], weight) = expert(part, slot)?;
                parts::project(
                    gpu, kernel, x, w1.data, w1.scales, gate, rows, s.hidden, stream,
                )?;
                parts::project(
                    gpu, kernel, x, w3.data, w3.scales, up, rows, s.hidden, stream,
                )?;
                let at = inner.offset((slot * s.inter + part * rows) * 2);
                moe::swiglu(
                    gpu,
                    k.moe.swiglu,
                    gate,
                    up,
                    at,
                    rows,
                    weight,
                    s.swiglu_limit,
                    stream,
                )?;
                ops::fp8_quant_dequant(gpu, k.cache.fp8_quant_dequant, at, at, rows, stream)?;
            }
        }
        let partial = gpu.alloc(PARTS * s.hidden * 4)?;
        let slot_f32 = gpu.alloc(slots * s.hidden * 4)?;
        for part in 0..PARTS {
            for slot in 0..slots {
                let (is_fp4, [_, _, w2], _) = (slot < s.top_k, expert(part, slot)?.1, ());
                let kernel = if is_fp4 {
                    k.parts.fp4_f32
                } else {
                    k.parts.fp8_f32
                };
                parts::project_rows(
                    gpu,
                    kernel,
                    inner.offset((slot * s.inter + part * rows) * 2),
                    w2.data,
                    w2.scales,
                    slot_f32.offset(slot * s.hidden * 4),
                    4,
                    s.hidden,
                    1,
                    s.hidden,
                    rows,
                    stream,
                )?;
            }
            parts::slots_sum_f32(
                gpu,
                k.parts.slots_sum_f32,
                slot_f32,
                partial.offset(part * s.hidden * 4),
                1,
                slots,
                s.hidden,
                stream,
            )?;
        }
        let rounded = gpu.alloc(s.hidden * 2)?;
        parts::round(
            gpu,
            k.parts.round,
            partial,
            rounded,
            s.hidden,
            1,
            s.hidden,
            0,
            1,
            stream,
        )?;
        let want = read(rounded, s.hidden * 2)?;
        assert!(want == fused, "token {token}: the block's MoE differs");
        compared += s.hidden;
        gpu.free(partial)?;
        gpu.free(slot_f32)?;
        gpu.free(rounded)?;
        let _ = (slot_out, one, n);
    }
    println!(
        "layer {LAYER}: {compared} values of the MoE's output on {} tokens equal, the block against a launch a projection",
        picks.len()
    );
    for p in [gate, up, inner, slot_out, one] {
        gpu.free(p)?;
    }
    free_store(gpu, &store)?;
    block.weights.free_parts(gpu)?;
    Ok(())
}

/// A batch the ranks share out reads its input as the codes they gathered,
/// and a batch every rank has whole as the codes it rounds itself: the same
/// codes, so the same MoE.
#[test]
#[ignore = "needs a GB10 GPU, the deepseek-v4.1-flash target, ATLAS_DSV41_REC (--ops) and ATLAS_DSV41_CKPT"]
fn a_batchs_moe_from_gathered_codes_is_its_moe() -> Result<()> {
    let rec = Recording::open()?;
    let gpu = backend()?;
    let stream = gpu.default_stream();
    // Enough rows for the tensor cores' experts, and not a multiple of the
    // parts.
    let rows = expert_gemm_rows() + 3;
    let shared = Shared {
        shape: SHAPE,
        held: Held::ALL,
        kernels: BlockKernels::load(gpu)?,
        scratch: Arc::new(Scratch::alloc_rows(gpu, &SHAPE, 16, rows + 1, Held::ALL)?),
        handoff: Arc::new(Mutex::new(Handoff::default())),
    };
    let (mut block, store) = block(gpu, LAYER, true, shared)?;
    block.gemm = Some(
        GemmWeights::load(gpu, &SHAPE, &block.weights, Held::ALL, stream)
            .context("the GEMM operands")?,
    );
    let s = &SHAPE;
    // The recorded rows over and over.
    let picks: Vec<usize> = (0..rows).map(|row| row % rec.prefill).collect();
    let inputs = rows_of(
        &rec.prefill(&format!("L{LAYER}.op.ffn.in"))?.1,
        s.hidden,
        &picks,
    );
    {
        let sc = &block.shared.scratch;
        gpu.copy_h2d(&inputs, sc.normed).context("the inputs")?;
        let quant = block.shared.kernels.cache.fp8_quant_dequant;
        ops::fp8_quant_dequant(gpu, quant, sc.normed, sc.quantized, rows * s.hidden, stream)?;
    }
    let values = rows * s.hidden;
    let own = Owned::of(rows, Held::ALL);
    let moe = |block: &crate::layers::deepseek_v41::block::Block,
               own: Option<Owned>|
     -> Result<Vec<u16>> {
        block.moe(gpu, rows, None, None, own, stream)?;
        gpu.synchronize(stream)?;
        download(gpu, block.shared.scratch.moe_out, values)
    };
    // The pairs in two spans, the first's parts gathered beside the second.
    let whole = moe(&block, None).context("the MoE of a batch here whole")?;
    let shared_out = moe(&block, Some(own)).context("the MoE of a batch shared out")?;
    assert!(
        whole.iter().any(|&v| v != 0),
        "the MoE left nothing to compare"
    );
    assert!(whole == shared_out, "the MoE of rows shared out differs");
    // And in one span, gathered after every pair.
    let scratch = Arc::get_mut(&mut block.shared.scratch).context("the scratch is the block's")?;
    let big = scratch
        .expert_gemm
        .as_mut()
        .context("the tensor cores' experts")?;
    assert!(big.first_span > 0, "the pairs were in one span already");
    big.first_span = 0;
    let one_span = moe(&block, None).context("the MoE in one span")?;
    assert!(whole == one_span, "the MoE in two spans differs");
    println!(
        "layer {LAYER}: {values} values of a {rows}-row MoE equal: rows shared out or not, in two spans or one"
    );
    free_store(gpu, &store)?;
    block.weights.free_parts(gpu)?;
    Ok(())
}
