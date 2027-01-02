// SPDX-License-Identifier: AGPL-3.0-only

use super::*;

pub(super) fn run(gpu: &IntelGpuBackend) {
    // ── 3. Paged KV cache + Paged Decode Attention (Qwen4: 16Q/2KV, hd=256, seq=45, block=16) ──
    {
        let (nq, nkv, hd, bs, seq_len, max_blk) = (16u32, 2u32, 256u32, 16u32, 45u32, 4u32);
        let kv_stride = nkv * hd;
        let k_f = det(501, (seq_len * kv_stride) as usize, 0.35);
        let v_f = det(502, (seq_len * kv_stride) as usize, 0.35);
        let q_f = det(503, (nq * hd) as usize, 0.35);
        let k_q: Vec<f32> = k_f.iter().map(|&x| bf16_to_f32(f32_to_bf16(x))).collect();
        let v_q: Vec<f32> = v_f.iter().map(|&x| bf16_to_f32(f32_to_bf16(x))).collect();
        let q_q: Vec<f32> = q_f.iter().map(|&x| bf16_to_f32(f32_to_bf16(x))).collect();
        let block_table: Vec<i32> = vec![2, 0, 3, 1];
        let slots: Vec<i64> = (0..seq_len as usize)
            .map(|t| (block_table[t / bs as usize] as i64) * (bs as i64) + (t % bs as usize) as i64)
            .collect();
        let seq_lens: Vec<i32> = vec![seq_len as i32];

        let dk = upload(&gpu, &to_bf16_bytes(&k_f));
        let dv = upload(&gpu, &to_bf16_bytes(&v_f));
        let dkc = gpu.alloc((max_blk * bs * nkv * hd * 2) as usize).unwrap();
        let dvc = gpu.alloc((max_blk * bs * nkv * hd * 2) as usize).unwrap();
        let dslots = upload(&gpu, &slots);
        let kr = gpu
            .kernel("reshape_and_cache", "reshape_and_cache_flash")
            .unwrap();
        let (mut r0, mut r1, mut r2, mut r3, mut r4) = (dk, dv, dkc, dvc, dslots);
        let (mut r5, mut r6, mut r7, mut r8, mut r9) = (nkv, hd, bs, kv_stride, kv_stride);
        launch(
            &gpu,
            kr,
            [seq_len, 1, 1],
            &mut [
                &mut r0 as *mut _ as *mut c_void,
                &mut r1 as *mut _ as *mut c_void,
                &mut r2 as *mut _ as *mut c_void,
                &mut r3 as *mut _ as *mut c_void,
                &mut r4 as *mut _ as *mut c_void,
                &mut r5 as *mut _ as *mut c_void,
                &mut r6 as *mut _ as *mut c_void,
                &mut r7 as *mut _ as *mut c_void,
                &mut r8 as *mut _ as *mut c_void,
                &mut r9 as *mut _ as *mut c_void,
            ],
        );

        let dq = upload(&gpu, &to_bf16_bytes(&q_f));
        let dout = gpu.alloc((nq * hd * 2) as usize).unwrap();
        let dbt = upload(&gpu, &block_table);
        let dlens = upload(&gpu, &seq_lens);
        let kp = gpu.kernel("paged_decode", "paged_decode_attn").unwrap();
        let inv_sqrt_d = 1.0f32 / (hd as f32).sqrt();
        let q_stride = nq * hd;
        let (mut a0, mut a1, mut a2, mut a3, mut a4, mut a5) = (dq, dkc, dvc, dout, dbt, dlens);
        let (mut a6, mut a7, mut a8, mut a9, mut a10, mut a11, mut a12) =
            (max_blk, nq, nkv, hd, bs, inv_sqrt_d, q_stride);
        launch(
            &gpu,
            kp,
            [1, 1, 1],
            &mut [
                &mut a0 as *mut _ as *mut c_void,
                &mut a1 as *mut _ as *mut c_void,
                &mut a2 as *mut _ as *mut c_void,
                &mut a3 as *mut _ as *mut c_void,
                &mut a4 as *mut _ as *mut c_void,
                &mut a5 as *mut _ as *mut c_void,
                &mut a6 as *mut _ as *mut c_void,
                &mut a7 as *mut _ as *mut c_void,
                &mut a8 as *mut _ as *mut c_void,
                &mut a9 as *mut _ as *mut c_void,
                &mut a10 as *mut _ as *mut c_void,
                &mut a11 as *mut _ as *mut c_void,
                &mut a12 as *mut _ as *mut c_void,
            ],
        );
        gpu.synchronize(0).unwrap();

        let mut o_ref = vec![0.0f32; (nq * hd) as usize];
        let gqa = (nq / nkv) as usize;
        for qh in 0..nq as usize {
            let kvh = qh / gqa;
            let mut scores = vec![0.0f32; seq_len as usize];
            let mut mx = f32::NEG_INFINITY;
            for t in 0..seq_len as usize {
                let mut dot = 0.0f32;
                for d in 0..hd as usize {
                    dot +=
                        q_q[qh * hd as usize + d] * k_q[(t * nkv as usize + kvh) * hd as usize + d];
                }
                scores[t] = dot * inv_sqrt_d;
                mx = mx.max(scores[t]);
            }
            let mut sum = 0.0f32;
            for t in 0..seq_len as usize {
                scores[t] = (scores[t] - mx).exp();
                sum += scores[t];
            }
            for d in 0..hd as usize {
                let mut acc = 0.0f32;
                for t in 0..seq_len as usize {
                    acc += (scores[t] / sum) * v_q[(t * nkv as usize + kvh) * hd as usize + d];
                }
                o_ref[qh * hd as usize + d] = acc;
            }
        }
        check(
            "PagedDecodeAttn (16Q/2KV hd=256)",
            &read_bf16(&gpu, dout, o_ref.len()),
            &o_ref,
            3e-3,
            0.99999,
        );
    }
}
