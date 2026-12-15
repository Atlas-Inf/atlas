// SPDX-License-Identifier: AGPL-3.0-only

//! Hyper-Connection stream initialization (`dsv41_hc_start`) and split-weight tests.

use anyhow::{Result, ensure};
use spark_runtime::gpu::{DevicePtr, GpuBackend};
use spark_runtime::kernel_args::{KernelLaunch, div_ceil};

use super::{HcKernels, HcShape, IDENTITY_PRE};

/// Where a pass starts for `rows` tokens: every copy of `streams` (`[rows,
/// copies, hidden]` BF16) the token's embedding (`tokens`, `[rows, hidden]`
/// BF16), and `pre` (`[rows, copies]` FP32) [`IDENTITY_PRE`].
#[allow(clippy::too_many_arguments)]
pub fn start(
    gpu: &dyn GpuBackend,
    kernels: &HcKernels,
    shape: &HcShape,
    tokens: DevicePtr,
    streams: DevicePtr,
    pre: DevicePtr,
    rows: usize,
    stream: u64,
) -> Result<()> {
    ensure!(
        shape.hidden.is_multiple_of(8) && shape.copies == IDENTITY_PRE.len(),
        "dsv41_hc_start: {} copies of {}",
        shape.copies,
        shape.hidden
    );
    KernelLaunch::new(gpu, kernels.start)
        .grid([div_ceil((rows * shape.hidden / 8) as u32, 256), 1, 1])
        .block([256, 1, 1])
        .arg_ptr(tokens)
        .arg_ptr(streams)
        .arg_ptr(pre)
        .arg_u32(rows as u32)
        .arg_u32(shape.hidden as u32)
        .arg_u32(shape.copies as u32)
        .launch(stream)
}

#[cfg(test)]
mod split_tests {
    use super::super::split_fn;

    #[test]
    fn an_fp32_weight_is_the_sum_of_its_three_bf16_shares() {
        let widen = |bits: u16| f32::from_bits(u32::from(bits) << 16);
        // Every mantissa, over the exponents a weight has.
        let words: Vec<f32> = (0..4096u32)
            .map(|i| {
                let bits = i.wrapping_mul(0x9e37_79b9);
                f32::from_bits((bits & 0x807f_ffff) | ((100 + i % 30) << 23))
            })
            .chain([0.0, -0.0, 1.0, -1.5, 3.0e-3])
            .collect();
        let shares = split_fn(&words).expect("every value splits");
        for (i, &w) in words.iter().enumerate() {
            let [a, b, c] = [0, 1, 2].map(|s| widen(shares[s * words.len() + i]));
            assert_eq!((a + b) + c, w, "{w:e}");
        }
    }
}
