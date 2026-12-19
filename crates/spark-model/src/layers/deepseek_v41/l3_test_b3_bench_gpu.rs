// SPDX-License-Identifier: AGPL-3.0-only

//! Wave B3 Markov FP8 parity and real 1214 kernel microbench tests.

use anyhow::Result;
use spark_runtime::gpu::GpuBackend;

use super::*;
use crate::layers::deepseek_v41::draft_ops::{
    DraftKernels, Markov, markov_close, markov_close_count, markov_reduce, markov_round,
    markov_round_fp8,
};
use crate::layers::deepseek_v41::test_support::{Rng, backend, le_bytes, upload};
use crate::layers::ops::mxfp8_quantize;
use crate::weight_map::Mxfp8Weight;

#[test]
#[ignore = "needs GB10 GPU"]
fn wave_b3_markov_fp8_and_reduce_parity() -> Result<()> {
    let gpu = backend()?;
    let stream = gpu.default_stream();
    let dk = DraftKernels::load(gpu)?;
    let quantize = gpu.kernel("mxfp8_gemv", "mxfp8_quantize_bf16")?;
    let mut rng = Rng(0xB303_4242);

    let (rows, share, rank, token) = (5usize, 1024usize, 256usize, 17u32);
    let vocab = PARTS * share;
    let mut rand_bf16 = |n: usize| -> Vec<u16> {
        (0..n)
            .map(|_| atlas_core::numeric::f32_to_bf16(((rng.next() % 1001) as f32 - 500.0) * 0.004))
            .collect()
    };
    let embed = upload(gpu, &le_bytes(&rand_bf16(vocab * rank), u16::to_le_bytes))?;
    let head = upload(gpu, &le_bytes(&rand_bf16(vocab * rank), u16::to_le_bytes))?;
    // Give one clear winner per row so FP8 quantization never flips a near-tie
    let mut logits_h = vec![0.0f32; rows * vocab];
    for r in 0..rows {
        for v in 0..vocab {
            logits_h[r * vocab + v] = ((rng.next() % 100) as f32) * 0.01;
        }
        let target = (rng.next() as usize) % vocab;
        logits_h[r * vocab + target] = 20.0;
    }
    let part_logits: Vec<DevicePtr> = (0..PARTS)
        .map(|p| {
            let mine: Vec<f32> = (0..rows)
                .flat_map(|r| logits_h[r * vocab + p * share..r * vocab + (p + 1) * share].to_vec())
                .collect();
            upload(gpu, &le_bytes(&mine, f32::to_le_bytes))
        })
        .collect::<Result<_>>()?;
    let markov = Markov {
        embed,
        head,
        vocab,
        rank,
    };
    let head_fp8 = Mxfp8Weight::alloc(gpu, vocab, rank)?;
    mxfp8_quantize(
        gpu,
        quantize,
        head,
        head_fp8.data,
        head_fp8.scales,
        vocab,
        rank,
        stream,
    )?;

    // Reference BF16 chain
    let bytes = markov.bytes();
    let found_ref = gpu.alloc(rows * PARTS * bytes)?;
    let drafts_ref = gpu.alloc(rows * 4)?;
    for row in 0..rows {
        let (before, chosen) = if row == 0 {
            (DevicePtr::NULL, DevicePtr::NULL)
        } else {
            (
                found_ref.offset((row - 1) * PARTS * bytes),
                drafts_ref.offset((row - 1) * 4),
            )
        };
        for p in 0..PARTS {
            markov_round(
                gpu,
                &dk,
                &markov,
                p,
                part_logits[p].offset(row * share * 4),
                before,
                found_ref.offset((row * PARTS + p) * bytes),
                chosen,
                token,
                stream,
            )?;
        }
    }
    markov_close(
        gpu,
        &dk,
        &markov,
        found_ref.offset((rows - 1) * PARTS * bytes),
        drafts_ref.offset((rows - 1) * 4),
        stream,
    )?;

    // Wave B3 FP8 + 8-byte reduce chain
    let found_fp8 = gpu.alloc(bytes)?;
    let winners = gpu.alloc(rows * PARTS * 8)?;
    let drafts_fp8 = gpu.alloc(rows * 4)?;
    for row in 0..rows {
        let (before, chosen, bc) = if row == 0 {
            (DevicePtr::NULL, DevicePtr::NULL, 0)
        } else {
            (
                winners.offset((row - 1) * PARTS * 8),
                drafts_fp8.offset((row - 1) * 4),
                PARTS,
            )
        };
        for p in 0..PARTS {
            let at = p * share * rank;
            markov_round_fp8(
                gpu,
                &dk,
                &markov,
                p,
                head_fp8.data.offset(at),
                head_fp8.scales.offset(at / 32),
                part_logits[p].offset(row * share * 4),
                before,
                found_fp8,
                chosen,
                bc,
                token,
                stream,
            )?;
            markov_reduce(
                gpu,
                &dk,
                found_fp8,
                winners.offset((row * PARTS + p) * 8),
                markov.candidates(),
                stream,
            )?;
        }
    }
    markov_close_count(
        gpu,
        &dk,
        &markov,
        winners.offset((rows - 1) * PARTS * 8),
        PARTS,
        drafts_fp8.offset((rows - 1) * 4),
        stream,
    )?;
    gpu.synchronize(stream)?;
    let (mut dr, mut df) = (vec![0u8; rows * 4], vec![0u8; rows * 4]);
    gpu.copy_d2h(drafts_ref, &mut dr)?;
    gpu.copy_d2h(drafts_fp8, &mut df)?;
    assert_eq!(
        dr, df,
        "FP8 Markov + 8B reduce must pick identical draft chain!"
    );
    eprintln!("[Wave B3 markov_round_fp8 + markov_reduce] 5-row chain EXACT match vs BF16!");
    Ok(())
}
