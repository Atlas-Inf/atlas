// SPDX-License-Identifier: AGPL-3.0-only

//! Calibrated static input scales for the dense W4A4 prefill prototype.

use std::collections::HashMap;
use std::sync::{Mutex, OnceLock};

use anyhow::Result;
use spark_runtime::gpu::{DevicePtr, GpuBackend};

/// `ATLAS_DENSE_PREFILL_STATIC_INPUT_SCALE=1`: use the checkpoint's
/// calibrated NVFP4 activation scale for the MLP groups instead of a
/// per-token dynamic power-of-two scale. Prototype lever; quality and
/// TTFT are hardware-gated before it belongs in a recipe.
pub(super) fn static_input_scale_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("ATLAS_DENSE_PREFILL_STATIC_INPUT_SCALE").as_deref() == Ok("1")
    })
}

/// Read one checkpoint `input_scale` scalar, once per resident tensor.
/// Invalid or missing scales return `None`, which keeps the dynamic
/// quantizer rather than inventing a calibration value.
fn input_scale_value(gpu: &dyn GpuBackend, ptr: DevicePtr) -> Result<Option<f32>> {
    if ptr.is_null() {
        return Ok(None);
    }
    static CACHE: OnceLock<Mutex<HashMap<u64, Option<f32>>>> = OnceLock::new();
    let cache = CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    if let Some(hit) = cache.lock().unwrap().get(&ptr.0).copied() {
        return Ok(hit);
    }
    let mut bytes = [0u8; 4];
    gpu.copy_d2h(ptr, &mut bytes)?;
    let scale = f32::from_le_bytes(bytes);
    let valid = (scale.is_finite() && scale > 0.0 && (1.0 / scale).is_finite()).then_some(scale);
    cache.lock().unwrap().insert(ptr.0, valid);
    Ok(valid)
}

/// The common static scale of the weights sharing one activation, or 0
/// for the dynamic quantizer. A fused gate/up launch uses the maximum,
/// the calibrated-input-scale reference's conservative choice for one
/// shared quantization; if either side lacks a usable scale the launch
/// stays dynamic.
pub(crate) fn scale_for_shared_activation(
    gpu: &dyn GpuBackend,
    weights: &[&crate::weight_map::QuantizedWeight],
) -> Result<f32> {
    if !static_input_scale_enabled() {
        return Ok(0.0);
    }
    let mut scale = 0.0f32;
    for w in weights {
        let Some(s) = input_scale_value(gpu, w.input_scale)? else {
            return Ok(0.0);
        };
        scale = scale.max(s);
    }
    Ok(scale)
}
