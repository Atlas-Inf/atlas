// SPDX-License-Identifier: AGPL-3.0-only

use super::*;
use spark_runtime::gpu::mock::MockGpuBackend;

#[test]
fn runtime_mma_defaults_graduate_linear_expert_and_mla_while_keeping_router_opt_in() {
    assert_eq!(prefill_rows(), 4096);
    assert!(prefill_rows() >= 512 && prefill_rows() > MAX_ROWS);
    for f in [linear_mma_from_env, expert_mma_from_env, mla_mma_from_env] {
        assert!(f(None));
        assert!(f(Some("1")));
        assert!(f(Some("true")));
        assert!(!f(Some("0")));
    }
    assert!(!router_mma_from_env(None));
    assert!(!router_mma_from_env(Some("0")));
    assert!(!router_mma_from_env(Some("true")));
    assert!(router_mma_from_env(Some("1")));
    assert!(linear_mma());
    assert!(expert_mma());
    assert!(mla_mma());
    assert!(!router_mma());
}

#[test]
fn proj_gemm_threshold_and_cublaslt_knob_resolution() {
    assert_eq!(proj_gemm_min_rows_from(None), 16);
    assert_eq!(proj_gemm_min_rows_from(Some("0")), u32::MAX);
    assert_eq!(proj_gemm_min_rows_from(Some("16")), 16);
    assert_eq!(proj_gemm_min_rows_from(Some("3")), 3);
    assert_eq!(proj_gemm_min_rows_from(Some("8192")), 8192);
    assert_eq!(proj_gemm_min_rows_from(Some("not-a-number")), 16);

    assert!(cublaslt_enabled_from(None));
    assert!(cublaslt_enabled_from(Some("1")));
    assert!(cublaslt_enabled_from(Some("true")));
    assert!(!cublaslt_enabled_from(Some("0")));
    assert!(!cublaslt_enabled_from(Some("false")));
}

#[test]
fn cublaslt_plan_covers_packed_strided_and_multihead_and_rejects_unsafe_shapes() {
    // 1. Contiguous 1-head BF16 projection -> Packed
    assert_eq!(
        cublaslt_plan(
            [4096, 3072, 32, 1, 0, 0, 3072, 4096, 3072],
            [0, 0],
            false,
            true,
            16
        ),
        Some(CublasLtPlan::Packed {
            m: 32,
            n: 4096,
            k: 3072,
        })
    );

    // 2. TP2 qa/kva into share (heads == 1, yr = stride > n) -> Strided(g = 1)
    assert_eq!(
        cublaslt_plan(
            [768, 3072, 32, 1, 0, 0, 3072, 1056, 3072],
            [0, 0],
            false,
            true,
            16
        ),
        Some(CublasLtPlan::Strided {
            m: 32,
            g: 1,
            n: 768,
            k: 3072,
            a_stride: 3072,
            c_stride: 1056,
            a_batch_stride: 3072,
            c_batch_stride: 768,
        })
    );

    // 3. Multi-head wk (q_absorb): N=512, K=192, heads=16, xh=256, yh=576 -> Strided
    assert_eq!(
        cublaslt_plan(
            [512, 192, 64, 16, 256, 576, 16 * 256, 16 * 576, 192],
            [0, 0],
            false,
            true,
            16
        ),
        Some(CublasLtPlan::Strided {
            m: 64,
            g: 16,
            n: 512,
            k: 192,
            a_stride: 16 * 256,
            c_stride: 16 * 576,
            a_batch_stride: 256,
            c_batch_stride: 576,
        })
    );

    // 4. Multi-head wv (value extract): N=256, K=512, heads=16, xh=512, yh=256 -> Strided
    assert_eq!(
        cublaslt_plan(
            [256, 512, 64, 16, 512, 256, 16 * 512, 16 * 256, 512],
            [0, 0],
            false,
            true,
            16
        ),
        Some(CublasLtPlan::Strided {
            m: 64,
            g: 16,
            n: 256,
            k: 512,
            a_stride: 16 * 512,
            c_stride: 16 * 256,
            a_batch_stride: 512,
            c_batch_stride: 256,
        })
    );

    // 5. Rejects: disabled knob, below min_rows, FP8 (kind=1), router (float_out=1), bias/scale present
    let base = [4096, 3072, 32, 1, 0, 0, 3072, 4096, 3072];
    assert_eq!(cublaslt_plan(base, [0, 0], false, false, 16), None);
    assert_eq!(cublaslt_plan(base, [0, 0], false, true, 64), None);
    assert_eq!(cublaslt_plan(base, [1, 0], false, true, 16), None);
    assert_eq!(cublaslt_plan(base, [0, 1], false, true, 16), None);
    assert_eq!(cublaslt_plan(base, [0, 0], true, true, 16), None);

    // 6. Rejects: TP2 Engram column-sliced weight (`wr != k`) and overlapping row/head strides
    assert_eq!(
        cublaslt_plan(
            [3072, 768, 32, 1, 0, 0, 768, 12288, 1536],
            [0, 0],
            false,
            true,
            16
        ),
        None
    );
    assert_eq!(
        cublaslt_plan(
            [768, 3072, 32, 1, 0, 0, 3072, 512, 3072],
            [0, 0],
            false,
            true,
            16
        ),
        None
    );
    assert_eq!(
        cublaslt_plan(
            [512, 192, 64, 16, 128, 576, 16 * 256, 16 * 576, 192],
            [0, 0],
            false,
            true,
            16
        ),
        None
    );
}

#[test]
fn batch_lane_uses_only_in_order_no_workspace_and_falls_back_cleanly() {
    let src = include_str!("batch.rs")
        .splitn(2, "#[cfg(test)]")
        .next()
        .unwrap();
    assert!(src.contains("bf16_gemm_act_weight_t_in_order_no_workspace"));
    assert!(src.contains("bf16_grouped_gemm_act_weight_t_strided_in_order"));
    assert!(!src.contains("bf16_gemm_act_weight_t("));
    assert!(!src.contains("bf16_grouped_gemm_act_weight_t("));

    // Under CI GPU stubs, cuBLASLt is unavailable (`Ok(false)` or `Err`),
    // so both packed and strided calls fall back to `hy4_batch_linear`.
    let gpu = MockGpuBackend::new();
    linear(
        &gpu,
        [DevicePtr(16), DevicePtr(32), DevicePtr::NULL, DevicePtr(64)],
        [128, 64, 32],
        [0, 0],
        0,
    )
    .unwrap();
    gemm(
        &gpu,
        [DevicePtr(16), DevicePtr(32), DevicePtr::NULL, DevicePtr(64)],
        [512, 192, 32, 4, 256, 576, 4 * 256, 4 * 576, 192],
        [0, 0],
        0,
    )
    .unwrap();
    assert_eq!(gpu.launch_count(), 2);
}

#[test]
fn mla_mma_kernel_includes_partition_and_chunk_early_exits() {
    let cuh = include_str!("../../../../../kernels/gb10/hy4-flash/nvfp4/hy4_mla_mma.cuh");
    assert!(cuh.contains("if (first >= row_count)"));
    assert!(cuh.contains("out[tid * splits * 514 + 512] = -INFINITY;"));
    assert!(cuh.contains("out[tid * splits * 514 + 513] = 0.f;"));
    assert!(cuh.contains("if (chunk == 1 && first + MLM_KCH >= row_count) break;"));
}
