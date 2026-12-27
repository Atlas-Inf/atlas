// SPDX-License-Identifier: AGPL-3.0-only

//! GPU tests for `kernels/gb10/common/sample_bf16.cu` (`head_shares_unpack_bf16`
//! and `sample_bf16_batch`), gated on `#[ignore = "requires GPU"]`.

use spark_runtime::cuda_backend::AtlasCudaBackend;
use spark_runtime::gpu::GpuBackend;

use crate::layers::ops::gpu_sample::{
    GpuSampleRow, SampleRowDesc, head_shares_unpack_bf16, sample_bf16_batch,
};

fn gpu_backend() -> AtlasCudaBackend {
    AtlasCudaBackend::new(0, &atlas_kernels::ptx_modules()).expect("CUDA backend")
}

fn f32_to_bf16_bits(v: f32) -> u16 {
    (v.to_bits() >> 16) as u16
}

fn bf16_bytes(vals: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 2);
    for &v in vals {
        out.extend_from_slice(&f32_to_bf16_bits(v).to_le_bytes());
    }
    out
}

#[test]
#[ignore = "requires GPU"]
fn head_shares_unpack_matches_row_major() {
    let gpu = gpu_backend();
    let kernel = gpu
        .kernel("sample_bf16", "head_shares_unpack_bf16")
        .expect("head_shares_unpack_bf16 kernel");
    let (world, rows, share, vocab) = (3usize, 16usize, 4096usize, 12352usize);
    let mut src_u16 = vec![0u16; world * rows * share];
    for rank in 0..world {
        for r in 0..rows {
            for c in 0..share {
                src_u16[(rank * rows + r) * share + c] =
                    ((rank * 10000 + r * 313 + c) & 0xFFFF) as u16;
            }
        }
    }
    let src_bytes: Vec<u8> = src_u16.iter().flat_map(|v| v.to_le_bytes()).collect();
    let src_dev = gpu.alloc(src_bytes.len()).unwrap();
    let dst_dev = gpu.alloc(rows * vocab * 2).unwrap();
    gpu.copy_h2d(&src_bytes, src_dev).unwrap();
    gpu.memset(dst_dev, 0, rows * vocab * 2).unwrap();
    let stream = gpu.default_stream();
    head_shares_unpack_bf16(
        &gpu,
        kernel,
        src_dev,
        dst_dev,
        rows as u32,
        share as u32,
        vocab as u32,
        world as u32,
        stream,
    )
    .unwrap();
    gpu.synchronize(stream).unwrap();
    let mut got = vec![0u8; rows * vocab * 2];
    gpu.copy_d2h(dst_dev, &mut got).unwrap();
    for r in 0..rows {
        for rank in 0..world {
            for c in 0..share {
                let off = (r * vocab + rank * share + c) * 2;
                let v = u16::from_le_bytes([got[off], got[off + 1]]);
                let want = src_u16[(rank * rows + r) * share + c];
                assert_eq!(v, want, "mismatch at row={r} rank={rank} col={c}");
            }
        }
    }
    let _ = gpu.free(src_dev);
    let _ = gpu.free(dst_dev);
}

#[test]
#[ignore = "requires GPU"]
fn sample_bf16_batch_covers_greedy_gumbel_nucleus_bans_and_bitmask() {
    let gpu = gpu_backend();
    let kernel = gpu
        .kernel("sample_bf16", "sample_bf16_batch")
        .expect("sample_bf16_batch kernel");
    let vocab = 129_280usize;
    let n_rows = 5usize;
    let mut host_logits = vec![-4.0f32; n_rows * vocab];

    // Row 0: greedy with ban_ids banning the raw top token (42 -> should pick 77).
    host_logits[42] = 15.0;
    host_logits[77] = 14.0;
    // Row 1: pure-temp + top_n_sigma (Arm A Gumbel-Max), peaked at 100 & 101.
    host_logits[vocab + 100] = 18.0;
    host_logits[vocab + 101] = 18.0;
    // Row 2: top_p = 0.95 + top_n_sigma = 1.0 (Arm B1 shared-mem sort), 3 clear winners.
    host_logits[2 * vocab + 500] = 16.0;
    host_logits[2 * vocab + 501] = 15.5;
    host_logits[2 * vocab + 502] = 15.0;
    // Row 3: grammar bitmask allows ONLY token 12345 (even though token 1 has logit 30.0).
    host_logits[3 * vocab + 1] = 30.0;
    host_logits[3 * vocab + 12345] = -2.0;
    // Row 4: completely flat distribution (Arm B2 2-level histogram fallback, top_p = 0.5).
    for c in 0..vocab {
        host_logits[4 * vocab + c] = 1.0;
    }
    host_logits[4 * vocab + 888] = 1.5;

    let logits_bytes = bf16_bytes(&host_logits);
    let logits_dev = gpu.alloc(logits_bytes.len()).unwrap();
    gpu.copy_h2d(&logits_bytes, logits_dev).unwrap();

    let words = vocab.div_ceil(32);
    let mut bm = vec![0i32; words];
    bm[12345 / 32] = 1i32 << (12345 % 32);
    let bm_bytes: Vec<u8> = bm.iter().flat_map(|w| w.to_le_bytes()).collect();
    let bm_dev = gpu.alloc(bm_bytes.len()).unwrap();
    gpu.copy_h2d(&bm_bytes, bm_dev).unwrap();

    let rows = [
        GpuSampleRow {
            row_idx: 0,
            temperature: 0.0,
            top_k: 0,
            top_p: 1.0,
            top_n_sigma: 0.0,
            min_p: 0.0,
            seed: 1,
            ban_ids: [42, u32::MAX, u32::MAX, u32::MAX],
            bitmask: None,
        },
        GpuSampleRow {
            row_idx: 1,
            temperature: 0.7,
            top_k: 0,
            top_p: 1.0,
            top_n_sigma: 1.0,
            min_p: 0.0,
            seed: 2,
            ban_ids: [u32::MAX; 4],
            bitmask: None,
        },
        GpuSampleRow {
            row_idx: 2,
            temperature: 0.7,
            top_k: 0,
            top_p: 0.95,
            top_n_sigma: 1.0,
            min_p: 0.0,
            seed: 3,
            ban_ids: [u32::MAX; 4],
            bitmask: None,
        },
        GpuSampleRow {
            row_idx: 3,
            temperature: 0.7,
            top_k: 0,
            top_p: 0.95,
            top_n_sigma: 1.0,
            min_p: 0.0,
            seed: 4,
            ban_ids: [u32::MAX; 4],
            bitmask: Some(&bm),
        },
        GpuSampleRow {
            row_idx: 4,
            temperature: 1.0,
            top_k: 0,
            top_p: 0.5,
            top_n_sigma: 0.0,
            min_p: 0.0,
            seed: 5,
            ban_ids: [u32::MAX; 4],
            bitmask: None,
        },
    ];
    let descs: Vec<SampleRowDesc> = rows
        .iter()
        .map(|r| SampleRowDesc::from_row(r, if r.bitmask.is_some() { bm_dev.0 } else { 0 }))
        .collect();
    let mut desc_bytes = Vec::new();
    SampleRowDesc::encode_slice(&descs, &mut desc_bytes);
    let descs_dev = gpu.alloc(desc_bytes.len()).unwrap();
    let out_dev = gpu.alloc(n_rows * 4).unwrap();
    gpu.copy_h2d(&desc_bytes, descs_dev).unwrap();

    let stream = gpu.default_stream();
    sample_bf16_batch(
        &gpu,
        kernel,
        logits_dev,
        descs_dev,
        out_dev,
        n_rows as u32,
        vocab as u32,
        vocab as u32,
        stream,
    )
    .unwrap();
    gpu.synchronize(stream).unwrap();

    let mut out_bytes = vec![0u8; n_rows * 4];
    gpu.copy_d2h(out_dev, &mut out_bytes).unwrap();
    let picks: Vec<u32> = out_bytes
        .chunks_exact(4)
        .map(|b| u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        .collect();

    assert_eq!(picks[0], 77, "row 0 greedy with ban_ids");
    assert!(
        picks[1] == 100 || picks[1] == 101,
        "row 1 Arm A Gumbel-Max got {}",
        picks[1]
    );
    assert!(
        (500..=502).contains(&picks[2]),
        "row 2 Arm B1 nucleus got {}",
        picks[2]
    );
    assert_eq!(picks[3], 12345, "row 3 grammar bitmask forced token");
    assert!(
        (picks[4] as usize) < vocab,
        "row 4 Arm B2 flat fallback valid id got {}",
        picks[4]
    );

    let _ = gpu.free(logits_dev);
    let _ = gpu.free(bm_dev);
    let _ = gpu.free(descs_dev);
    let _ = gpu.free(out_dev);
}
