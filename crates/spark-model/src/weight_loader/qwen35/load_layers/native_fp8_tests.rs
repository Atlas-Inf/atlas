// SPDX-License-Identifier: AGPL-3.0-only

use spark_runtime::gpu::DevicePtr;
use spark_runtime::weights::{WeightDtype, WeightStore, WeightTensor};

use super::{proj_is_fp8_per_row, proj_is_native_fp8};

fn store(scale: &[usize]) -> WeightStore {
    let mut store = WeightStore::empty();
    let mut put = |name: &str, shape: &[usize], dtype| {
        let tensor = WeightTensor {
            ptr: DevicePtr(0x1000),
            shape: shape.to_vec(),
            dtype,
        };
        store.insert(name.into(), tensor).unwrap();
    };
    put("p.weight", &[512, 2048], WeightDtype::FP8E4M3);
    put("p.weight_scale", scale, WeightDtype::BF16);
    store
}

/// The block kernels read `scale[n/128, k/128]`: a per-row scale must never
/// reach them, and the two layouts must never both claim a projection.
#[test]
fn a_per_row_scale_is_not_native_block_fp8() {
    let block = store(&[4, 16]);
    assert!(proj_is_native_fp8(&block, "p") && !proj_is_fp8_per_row(&block, "p"));
    let per_row = store(&[512, 1]);
    assert!(!proj_is_native_fp8(&per_row, "p") && proj_is_fp8_per_row(&per_row, "p"));
}
