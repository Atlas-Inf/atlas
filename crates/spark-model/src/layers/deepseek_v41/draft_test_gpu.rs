// SPDX-License-Identifier: AGPL-3.0-only

//! GPU test (`#[ignore]`): the draft head's own kernels against the host's
//! arithmetic, and a sequence's ring of stream means across its wrap.
//!
//!   cargo test --release -p spark-model --lib deepseek_v41::draft_ops -- --ignored --nocapture --test-threads=1

use anyhow::Result;

use super::*;
use atlas_core::numeric::f32_to_bf16;

use crate::layers::deepseek_v41::cache_recipe::{WINDOW, bf16_to_f32};
use crate::layers::deepseek_v41::draft_seq::DraftSeq;
use crate::layers::deepseek_v41::test_support::{
    Rng, activations, backend, download, le_bytes, upload,
};

/// BF16 bits of a value BF16 holds exactly.
fn exact(v: f32) -> u16 {
    (v.to_bits() >> 16) as u16
}

#[test]
#[ignore = "needs a GB10 GPU and the deepseek-v4.1-flash target"]
fn the_markov_chain_over_the_parts_is_the_hosts_over_the_vocabulary() -> Result<()> {
    let gpu = backend()?;
    let (stream, k) = (gpu.default_stream(), DraftKernels::load(gpu)?);
    // A share that does not fill its last block, and values whose products
    // and sums are exact, so that the order of a sum cannot matter.
    let (rows, share, rank, token) = (5usize, 300usize, 16usize, 7u32);
    let vocab = PARTS * share;
    let mut rng = Rng(0x3a2c_0de5);
    let mut eighths = |n: usize, span: u64| -> Vec<f32> {
        (0..n)
            .map(|_| (rng.next() % span) as f32 / 8.0 - span as f32 / 16.0)
            .collect()
    };
    let (embed, head) = (eighths(vocab * rank, 33), eighths(vocab * rank, 33));
    // Few distinct logits, so that tokens tie and the tie rule shows.
    let logits = eighths(rows * vocab, 9);
    let bf16 = |v: &[f32]| -> Vec<u16> { v.iter().map(|&x| exact(x)).collect() };
    let markov = Markov {
        embed: upload(gpu, &le_bytes(&bf16(&embed), u16::to_le_bytes))?,
        head: upload(gpu, &le_bytes(&bf16(&head), u16::to_le_bytes))?,
        vocab,
        rank,
    };
    // A part's logits of a row, as a rank holds them: [rows, share].
    let part_logits: Vec<DevicePtr> = (0..PARTS)
        .map(|part| {
            let mine: Vec<f32> = (0..rows)
                .flat_map(|row| {
                    let from = row * vocab + part * share;
                    logits[from..from + share].to_vec()
                })
                .collect();
            upload(gpu, &le_bytes(&mine, f32::to_le_bytes))
        })
        .collect::<Result<_>>()?;
    let bytes = markov.bytes();
    let found = gpu.alloc(rows * PARTS * bytes)?;
    let drafts = gpu.alloc(rows * 4)?;
    let none = DevicePtr::NULL;
    for row in 0..rows {
        let (before, chosen) = match row {
            0 => (none, none),
            _ => (
                found.offset((row - 1) * PARTS * bytes),
                drafts.offset((row - 1) * 4),
            ),
        };
        for (part, of_part) in part_logits.iter().enumerate() {
            let mine = found.offset((row * PARTS + part) * bytes);
            let of_row = of_part.offset(row * share * 4);
            markov_round(
                gpu, &k, &markov, part, of_row, before, mine, chosen, token, stream,
            )?;
        }
    }
    let last = found.offset((rows - 1) * PARTS * bytes);
    markov_close(
        gpu,
        &k,
        &markov,
        last,
        drafts.offset((rows - 1) * 4),
        stream,
    )?;
    gpu.synchronize(stream)?;
    let mut got = vec![0u8; rows * 4];
    gpu.copy_d2h(drafts, &mut got)?;
    let got: Vec<u32> = got
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    // The host's chain: a row's largest logit plus gain, the lower token
    // among equals.
    let mut want = Vec::new();
    let mut before = token as usize;
    for row in 0..rows {
        let from = &embed[before * rank..(before + 1) * rank];
        let value = |v: usize| -> f32 {
            let gain: f32 = (0..rank).map(|i| from[i] * head[v * rank + i]).sum();
            logits[row * vocab + v] + gain
        };
        let best = (0..vocab).fold(0, |best, v| if value(v) > value(best) { v } else { best });
        want.push(best as u32);
        before = best;
    }
    assert_eq!(got, want);
    for p in [markov.embed, markov.head, found, drafts]
        .into_iter()
        .chain(part_logits)
    {
        gpu.free(p)?;
    }
    Ok(())
}

#[test]
#[ignore = "needs a GB10 GPU and the deepseek-v4.1-flash target"]
fn gathered_parts_come_back_a_row_at_a_time() -> Result<()> {
    let gpu = backend()?;
    let (stream, k) = (gpu.default_stream(), DraftKernels::load(gpu)?);
    let (rows, part_n) = (7usize, 96usize);
    let mut rng = Rng(0x9a27_5e11);
    let parts = activations(&mut rng, PARTS * rows * part_n);
    let on_device = upload(gpu, &le_bytes(&parts, u16::to_le_bytes))?;
    let out = gpu.alloc(rows * PARTS * part_n * 2)?;
    rows_of_parts(gpu, &k, on_device, out, rows, part_n, stream)?;
    let got = download(gpu, out, rows * PARTS * part_n)?;
    for row in 0..rows {
        for part in 0..PARTS {
            let from = (part * rows + row) * part_n;
            let to = (row * PARTS + part) * part_n;
            assert_eq!(
                got[to..to + part_n],
                parts[from..from + part_n],
                "row {row}, part {part}"
            );
        }
    }
    gpu.free(on_device)?;
    gpu.free(out)
}

#[test]
#[ignore = "needs a GB10 GPU and the deepseek-v4.1-flash target"]
fn a_layers_means_land_in_the_ring_across_its_wrap() -> Result<()> {
    let gpu = backend()?;
    let stream = gpu.default_stream();
    let mean = gpu.kernel("dsv41_draft", "dsv41_stream_mean")?;
    let (hidden, copies, targets) = (64usize, 4usize, 3usize);
    let mut seq = DraftSeq::alloc(gpu, hidden, targets, 1)?;
    let mut rng = Rng(0x3ea2_0f57);
    // More rows than a window, ending past a multiple of it: the last
    // window of them is kept, and the ring wraps inside it.
    let (position, rows) = (1000usize, 200usize);
    let streams: Vec<Vec<u16>> = (0..targets)
        .map(|_| activations(&mut rng, rows * copies * hidden))
        .collect();
    for (target, values) in streams.iter().enumerate() {
        let on_device = upload(gpu, &le_bytes(values, u16::to_le_bytes))?;
        seq.take(
            gpu, mean, target, on_device, rows, position, hidden, copies, stream,
        )?;
        gpu.synchronize(stream)?;
        gpu.free(on_device)?;
    }
    let ring = download(gpu, seq.means, WINDOW * targets * hidden)?;
    for at in position + rows - WINDOW..position + rows {
        for (target, values) in streams.iter().enumerate() {
            let row = at - position;
            let want: Vec<u16> = (0..hidden)
                .map(|d| {
                    let sum: f32 = (0..copies)
                        .map(|j| bf16_to_f32(values[(row * copies + j) * hidden + d]))
                        .sum();
                    f32_to_bf16(sum / copies as f32)
                })
                .collect();
            let from = ((at % WINDOW) * targets + target) * hidden;
            assert_eq!(
                ring[from..from + hidden],
                want,
                "position {at}, layer {target}"
            );
        }
    }
    // The head may draft at the end of those rows, from a window of them.
    let plan = seq.plan(position + rows).expect("a plan");
    assert_eq!(plan.ingest, position + rows - WINDOW..position + rows);
    assert_eq!(seq.plan(position + rows + 1), None);
    seq.free(gpu)
}

#[test]
#[ignore = "needs a GB10 GPU and the deepseek-v4.1-flash target"]
fn local_markov_chain_matches_host_for_single_and_batched() -> Result<()> {
    use crate::layers::deepseek_v41::draft_ops_batch::{
        MARKOV_LOCAL_K, markov_chain_local, markov_topk_local,
    };
    let gpu = backend()?;
    let (stream, k) = (gpu.default_stream(), DraftKernels::load(gpu)?);
    let (batch, rows, share, rank) = (3usize, 5usize, 128usize, 16usize);
    let total_rows = batch * rows;
    let vocab = PARTS * share;
    let mut rng = Rng(0x71c9_4a23);
    let mut vals = |n: usize, scale: f32| -> Vec<f32> {
        (0..n)
            .map(|_| ((rng.next() % 65) as f32 - 32.0) * scale)
            .collect()
    };
    let embed = vals(vocab * rank, 0.015625);
    let head = vals(vocab * rank, 0.015625);
    let mut logits = vals(total_rows * vocab, 0.25);
    // Boost a few tokens per row so the true winner is cleanly inside top-32/part.
    for r in 0..total_rows {
        for j in 0..8 {
            let v = (rng.next() as usize) % vocab;
            logits[r * vocab + v] += 8.0 + j as f32 * 0.5;
        }
    }
    let bf16 = |v: &[f32]| -> Vec<u16> { v.iter().map(|&x| exact(x)).collect() };
    let markov = Markov {
        embed: upload(gpu, &le_bytes(&bf16(&embed), u16::to_le_bytes))?,
        head: upload(gpu, &le_bytes(&bf16(&head), u16::to_le_bytes))?,
        vocab,
        rank,
    };
    let part_logits: Vec<DevicePtr> = (0..PARTS)
        .map(|part| {
            let mine: Vec<f32> = (0..total_rows)
                .flat_map(|row| {
                    let from = row * vocab + part * share;
                    logits[from..from + share].to_vec()
                })
                .collect();
            upload(gpu, &le_bytes(&mine, f32::to_le_bytes))
        })
        .collect::<Result<_>>()?;
    let cand_bytes = total_rows * MARKOV_LOCAL_K * 8;
    let cands = gpu.alloc(PARTS * cand_bytes)?;
    for (part, &pl) in part_logits.iter().enumerate() {
        markov_topk_local(
            gpu,
            &k,
            &markov,
            Held::ALL,
            part,
            pl,
            cands.offset(part * cand_bytes),
            total_rows,
            stream,
        )?;
    }
    let init_tokens = [7u32, 131u32, 405u32];
    let tok_dev = upload(gpu, &le_bytes(&init_tokens, u32::to_le_bytes))?;
    let drafts = gpu.alloc(total_rows * 4)?;
    markov_chain_local(
        gpu, &k, &markov, cands, tok_dev, drafts, PARTS, batch, rows, 0, stream,
    )?;
    gpu.synchronize(stream)?;
    let mut raw = vec![0u8; total_rows * 4];
    gpu.copy_d2h(drafts, &mut raw)?;
    let got: Vec<u32> = raw
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    let mut want = Vec::with_capacity(total_rows);
    for (b, &first) in init_tokens.iter().enumerate() {
        let mut before = first as usize;
        for row in 0..rows {
            let r = b * rows + row;
            let from = &embed[before * rank..(before + 1) * rank];
            let score = |v: usize| -> f32 {
                let g: f32 = (0..rank).map(|i| from[i] * head[v * rank + i]).sum();
                logits[r * vocab + v] + g
            };
            let best = (0..vocab).fold(0, |best, v| if score(v) > score(best) { v } else { best });
            want.push(best as u32);
            before = best;
        }
    }
    assert_eq!(got, want, "batched local Markov chain mismatch");
    for p in [markov.embed, markov.head, cands, tok_dev, drafts]
        .into_iter()
        .chain(part_logits)
    {
        gpu.free(p)?;
    }
    Ok(())
}

#[test]
#[ignore = "needs a GB10 GPU and the deepseek-v4.1-flash target"]
fn the_markov_tree_fp8_matches_exact_host_top_k() -> Result<()> {
    use crate::layers::deepseek_v41::draft_tree_dsv41::{TREE_REC_BYTES, merge_parent_records};
    use crate::layers::deepseek_v41::l3;
    use spark_runtime::kernel_args::KernelLaunch;

    let gpu = backend()?;
    let (stream, k, l3k) = (
        gpu.default_stream(),
        DraftKernels::load(gpu)?,
        l3::L3Kernels::load(gpu)?,
    );
    let (share, rank, p_cnt) = (320usize, 64usize, 3usize);
    let vocab = PARTS * share;
    let mut rng = Rng(0x7c1d_4a91);
    let mut vals = |n: usize, span: u64| -> Vec<f32> {
        (0..n)
            .map(|_| (rng.next() % span) as f32 / 8.0 - span as f32 / 16.0)
            .collect()
    };
    let embed = vals(vocab * rank, 17);
    let head = vals(vocab * rank, 17);
    let logits = vals(vocab, 33);
    let parents = [5u32, 137u32, 901u32];
    let bf16 = |v: &[f32]| -> Vec<u16> { v.iter().map(|&x| exact(x)).collect() };
    let embed_dev = upload(gpu, &le_bytes(&bf16(&embed), u16::to_le_bytes))?;
    let head_bf16 = upload(gpu, &le_bytes(&bf16(&head), u16::to_le_bytes))?;
    let head_q = gpu.alloc(vocab * rank)?;
    let head_sf = gpu.alloc(vocab * rank / 32)?;
    l3::act_quant_mx(gpu, &l3k, head_bf16, head_q, head_sf, vocab, rank, stream)?;
    let markov = Markov {
        embed: embed_dev,
        head: head_bf16,
        vocab,
        rank,
    };
    let parents_dev = upload(gpu, &le_bytes(&parents, u32::to_le_bytes))?;
    let part_logits: Vec<DevicePtr> = (0..PARTS)
        .map(|part| {
            let s = &logits[part * share..(part + 1) * share];
            upload(gpu, &le_bytes(s, f32::to_le_bytes))
        })
        .collect::<Result<_>>()?;
    let blocks = markov.candidates() as u32;
    let found = gpu.alloc(p_cnt * markov.candidates() * TREE_REC_BYTES)?;
    let winners = gpu.alloc(PARTS * p_cnt * TREE_REC_BYTES)?;
    for (part, &pl) in part_logits.iter().enumerate() {
        let at = part * share * rank;
        KernelLaunch::new(gpu, k.markov_tree_fp8)
            .grid([blocks, p_cnt as u32, 1])
            .block([MARKOV_THREADS as u32, 1, 1])
            .arg_ptr(pl)
            .arg_ptr(head_q.offset(at))
            .arg_ptr(head_sf.offset(at / 32))
            .arg_ptr(embed_dev)
            .arg_ptr(parents_dev)
            .arg_ptr(found)
            .arg_u32(share as u32)
            .arg_u32(rank as u32)
            .arg_u32((part * share) as u32)
            .arg_u32(vocab as u32)
            .launch(stream)?;
        KernelLaunch::new(gpu, k.markov_tree_reduce)
            .grid([1, p_cnt as u32, 1])
            .block([MARKOV_THREADS as u32, 1, 1])
            .arg_ptr(found)
            .arg_ptr(winners.offset(part * p_cnt * TREE_REC_BYTES))
            .arg_u32(blocks)
            .arg_ptr(DevicePtr::NULL)
            .arg_ptr(DevicePtr::NULL)
            .arg_ptr(DevicePtr::NULL)
            .arg_ptr(DevicePtr::NULL)
            .arg_ptr(DevicePtr::NULL)
            .arg_u32((part * share) as u32)
            .arg_u32(share as u32)
            .arg_u32(0)
            .arg_u32(rank as u32)
            .arg_u32(vocab as u32)
            .arg_u32(0)
            .launch(stream)?;
    }
    gpu.synchronize(stream)?;
    let mut raw = vec![0u8; PARTS * p_cnt * TREE_REC_BYTES];
    gpu.copy_d2h(winners, &mut raw)?;
    let words: Vec<u32> = raw
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    for (pi, &par) in parents.iter().enumerate() {
        let got = merge_parent_records(&words, pi, p_cnt, vocab as u32, 1.0);
        assert_eq!(got.len(), 4);
        let from = &embed[par as usize * rank..(par as usize + 1) * rank];
        let mut scores: Vec<(f64, u32)> = (0..vocab)
            .map(|v| {
                let g: f32 = (0..rank).map(|i| from[i] * head[v * rank + i]).sum();
                ((logits[v] + g) as f64, v as u32)
            })
            .collect();
        let gmax = scores.iter().map(|s| s.0).fold(f64::NEG_INFINITY, f64::max);
        let z: f64 = scores.iter().map(|s| (s.0 - gmax).exp()).sum();
        scores.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
        assert_eq!(got[0].0, scores[0].1, "parent {pi} top-1 token mismatch");
        let want_p0 = (scores[0].0 - gmax).exp() / z;
        assert!(
            (got[0].1 - want_p0).abs() < 0.03,
            "parent {pi} top-1 prob mismatch: got={} want={}",
            got[0].1,
            want_p0
        );
    }
    for p in [
        embed_dev,
        head_bf16,
        head_q,
        head_sf,
        parents_dev,
        found,
        winners,
    ]
    .into_iter()
    .chain(part_logits)
    {
        gpu.free(p)?;
    }
    Ok(())
}
