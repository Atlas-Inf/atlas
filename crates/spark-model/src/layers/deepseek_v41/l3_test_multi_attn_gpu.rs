// SPDX-License-Identifier: AGPL-3.0-only

//! GB10 GPU parity & microbench test for 1-launch multi-seq batched attention.

use std::time::Instant;

use atlas_core::numeric::f32_to_bf16;
use spark_runtime::gpu::{DevicePtr, GpuBackend};
use spark_runtime::kernel_args::KernelLaunch;

use crate::layers::deepseek_v41::ops::{self, FP4_KV_BYTES, HEAD_DIM, Turn};
use crate::layers::deepseek_v41::test_support::{Rng, backend};

fn rand_f32(n: usize, seed: u64) -> Vec<f32> {
    let mut rng = Rng(seed);
    (0..n)
        .map(|_| ((rng.next() % 2001) as f32 - 1000.0) * 0.002)
        .collect()
}

fn bf16_bytes(v: &[f32]) -> Vec<u8> {
    v.iter()
        .flat_map(|&x| f32_to_bf16(x).to_le_bytes())
        .collect()
}

#[test]
#[ignore = "requires GB10 GPU"]
fn multi_seq_attn_batch_parity_and_bench() {
    let gpu = backend().unwrap();
    let stream = gpu.default_stream();
    let ck = ops::Kernels::load(gpu).unwrap();
    let (n, k_rows, heads, keys) = (16usize, 6usize, 16usize, 256usize);
    let r_total = n * k_rows;
    let q_f = rand_f32(r_total * heads * HEAD_DIM, 11);
    let q_dev = gpu.alloc(q_f.len() * 2).unwrap();
    gpu.copy_h2d(&bf16_bytes(&q_f), q_dev).unwrap();
    let sink_f = rand_f32(heads, 22);
    let sink_dev = gpu.alloc(heads * 4).unwrap();
    gpu.copy_h2d(
        &sink_f
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect::<Vec<_>>(),
        sink_dev,
    )
    .unwrap();
    let freqs_f = rand_f32(32, 33);
    let freqs_dev = gpu.alloc(32 * 4).unwrap();
    gpu.copy_h2d(
        &freqs_f
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect::<Vec<_>>(),
        freqs_dev,
    )
    .unwrap();

    let ka_dev = gpu.alloc(n * 136 * HEAD_DIM * 2).unwrap();
    let kb_bf16 = gpu.alloc(n * 256 * HEAD_DIM * 2).unwrap();
    let kb_dev = gpu.alloc(n * 256 * FP4_KV_BYTES).unwrap();
    gpu.copy_h2d(&bf16_bytes(&rand_f32(n * 136 * HEAD_DIM, 44)), ka_dev)
        .unwrap();
    gpu.copy_h2d(&bf16_bytes(&rand_f32(n * 256 * HEAD_DIM, 55)), kb_bf16)
        .unwrap();
    ops::pack_kv_fp4(gpu, ck.pack_kv_fp4, kb_bf16, kb_dev, n * 256, stream).unwrap();
    gpu.synchronize(stream).unwrap();
    gpu.free(kb_bf16).unwrap();

    let mut idx = vec![-1i32; r_total * keys];
    let mut pos_all = vec![0u32; r_total];
    let mut ka_ptrs = vec![0u64; r_total];
    let mut kb_ptrs = vec![0u64; r_total];
    let rk_all = vec![keys as u32; r_total];
    for i in 0..n {
        let base_pos = if i == 0 { 0 } else { 140 + i * 7 };
        for r in 0..k_rows {
            let row = i * k_rows + r;
            let pos = base_pos + r;
            pos_all[row] = pos as u32;
            ka_ptrs[row] = ka_dev.offset(i * 136 * HEAD_DIM * 2).0;
            kb_ptrs[row] = kb_dev.offset(i * 256 * FP4_KV_BYTES).0;
            let valid_w = (pos + 1).min(128);
            for j in 0..valid_w {
                idx[row * keys + j] = (j + r) as i32;
            }
            if pos >= 128 {
                for j in 128..keys {
                    idx[row * keys + j] = (j - 128) as i32;
                }
            }
        }
    }
    let idx_dev = gpu.alloc(idx.len() * 4).unwrap();
    gpu.copy_h2d(
        &idx.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>(),
        idx_dev,
    )
    .unwrap();
    let pos_dev = gpu.alloc(pos_all.len() * 4).unwrap();
    gpu.copy_h2d(
        &pos_all
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect::<Vec<_>>(),
        pos_dev,
    )
    .unwrap();
    let ka_p_dev = gpu.alloc(r_total * 8).unwrap();
    let kb_p_dev = gpu.alloc(r_total * 8).unwrap();
    let rk_dev = gpu.alloc(r_total * 4).unwrap();
    gpu.copy_h2d(
        &ka_ptrs
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect::<Vec<_>>(),
        ka_p_dev,
    )
    .unwrap();
    gpu.copy_h2d(
        &kb_ptrs
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect::<Vec<_>>(),
        kb_p_dev,
    )
    .unwrap();
    gpu.copy_h2d(
        &rk_all
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect::<Vec<_>>(),
        rk_dev,
    )
    .unwrap();

    let out_serial = gpu.alloc(r_total * heads * HEAD_DIM * 2).unwrap();
    let out_multi = gpu.alloc(r_total * heads * HEAD_DIM * 2).unwrap();
    let records = gpu.alloc(ops::attn_records(k_rows, heads)).unwrap();

    let run_serial = || {
        for i in 0..n {
            let row0 = i * k_rows;
            let turn = Turn {
                positions: pos_dev.offset(row0 * 4),
                freqs: freqs_dev,
                rope: 64,
            };
            ops::sparse_attn(
                gpu,
                &ck,
                q_dev.offset(row0 * heads * HEAD_DIM * 2),
                DevicePtr(ka_ptrs[row0]),
                DevicePtr(kb_ptrs[row0]),
                idx_dev.offset(row0 * keys * 4),
                sink_dev,
                out_serial.offset(row0 * heads * HEAD_DIM * 2),
                records,
                k_rows,
                heads,
                keys,
                128,
                Some(turn),
                true,
                None,
                stream,
            )
            .unwrap();
        }
    };
    let run_multi = || {
        KernelLaunch::new(gpu, ck.attn_batch_multi)
            .grid([1, (r_total * heads / 16) as u32, 1])
            .block([256, 1, 1])
            .arg_ptr(q_dev)
            .arg_ptr(ka_p_dev)
            .arg_ptr(kb_p_dev)
            .arg_ptr(idx_dev)
            .arg_ptr(sink_dev)
            .arg_ptr(out_multi)
            .arg_u32(heads as u32)
            .arg_ptr(rk_dev)
            .arg_u32(keys as u32)
            .arg_u32(128u32)
            .arg_f32((HEAD_DIM as f32).powf(-0.5))
            .arg_ptr(pos_dev)
            .arg_ptr(freqs_dev)
            .arg_u32(64u32)
            .launch(stream)
            .unwrap();
    };
    run_serial();
    run_multi();
    gpu.synchronize(stream).unwrap();

    let mut b_ser = vec![0u8; r_total * heads * HEAD_DIM * 2];
    let mut b_mul = vec![0u8; r_total * heads * HEAD_DIM * 2];
    gpu.copy_d2h(out_serial, &mut b_ser).unwrap();
    gpu.copy_d2h(out_multi, &mut b_mul).unwrap();
    assert_eq!(
        b_ser, b_mul,
        "dsv41_attn_batch_multi_tc must be BIT-EXACT vs serial sparse_attn!"
    );

    let iters = 20;
    let t0 = Instant::now();
    for _ in 0..iters {
        run_serial();
    }
    gpu.synchronize(stream).unwrap();
    let ser_us = t0.elapsed().as_secs_f64() * 1e6 / iters as f64;
    let t1 = Instant::now();
    for _ in 0..iters {
        run_multi();
    }
    gpu.synchronize(stream).unwrap();
    let mul_us = t1.elapsed().as_secs_f64() * 1e6 / iters as f64;
    eprintln!(
        "[Multi-Seq Attn C=16 R=96 keys={keys}] BIT-EXACT! | serial={ser_us:.0}us (40L={:.2}ms) vs multi={mul_us:.0}us (40L={:.2}ms) -> {:.2}x faster!",
        ser_us * 40.0 / 1e3,
        mul_us * 40.0 / 1e3,
        ser_us / mul_us
    );
}
