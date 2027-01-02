// SPDX-License-Identifier: AGPL-3.0-only

use super::*;

pub(super) fn run(gpu: &IntelGpuBackend) {
    // ── 4. Misc: argmax_bf16_batch (lowest-index tie break!), bf16_add_inplace, batched_embed_fp8_const ──
    {
        let (rows, n) = (3u32, 4096u32);
        let mut l = det(601, (rows * n) as usize, 1.0);
        // Inject exact ties on row 1 to verify lowest-index tie-breaking!
        l[n as usize + 777] = 4.0;
        l[n as usize + 2345] = 4.0;
        let d_l = upload(&gpu, &to_bf16_bytes(&l));
        let d_o = gpu.alloc((rows * 4) as usize).unwrap();
        let ka = gpu.kernel("argmax", "argmax_bf16_batch").unwrap();
        let (mut p0, mut p1, mut p2, mut p3) = (d_l, d_o, n, n);
        launch(
            &gpu,
            ka,
            [rows, 1, 1],
            &mut [
                &mut p0 as *mut _ as *mut c_void,
                &mut p1 as *mut _ as *mut c_void,
                &mut p2 as *mut _ as *mut c_void,
                &mut p3 as *mut _ as *mut c_void,
            ],
        );
        gpu.synchronize(0).unwrap();
        let got = read_u32(&gpu, d_o, rows as usize);
        assert_eq!(got[1], 777, "argmax tie-break must pick lowest index");
        eprintln!(
            "  [ORACLE-W2] {:34} PASS (row1 tie -> idx={})",
            "argmax_bf16_batch (tie-break)", got[1]
        );

        // batched_embed_fp8_const
        let (vocab, h) = (32usize, 128usize);
        let table: Vec<u8> = (0..vocab * h)
            .map(|i| ((i * 37 + 11) % 240) as u8)
            .collect();
        let ids: Vec<u32> = vec![3, 19, 0, 31];
        let scale = 0.125f32;
        let d_ids = upload(&gpu, &ids);
        let d_tab = upload(&gpu, &table);
        let d_out = gpu.alloc(ids.len() * h * 2).unwrap();
        let ke = gpu
            .kernel("embed_from_argmax", "batched_embed_fp8_const")
            .unwrap();
        let (mut e0, mut e1, mut e2, mut e3, mut e4) = (d_ids, d_tab, scale, d_out, h as u32);
        launch(
            &gpu,
            ke,
            [ids.len() as u32, 1, 1],
            &mut [
                &mut e0 as *mut _ as *mut c_void,
                &mut e1 as *mut _ as *mut c_void,
                &mut e2 as *mut _ as *mut c_void,
                &mut e3 as *mut _ as *mut c_void,
                &mut e4 as *mut _ as *mut c_void,
            ],
        );
        gpu.synchronize(0).unwrap();
        let mut ref_e = Vec::with_capacity(ids.len() * h);
        for &id in &ids {
            for j in 0..h {
                ref_e.push(fp8_e4m3_to_f32(table[id as usize * h + j]) * scale);
            }
        }
        check(
            "batched_embed_fp8_const",
            &read_bf16(&gpu, d_out, ref_e.len()),
            &ref_e,
            1e-2,
            0.99999,
        );
    }
}
