// SPDX-License-Identifier: AGPL-3.0-only
//! Shape-checked consolidated checkpoint router. Coalesce 57,344 expert
//! fragments directly into final GPU storage. Never materialize BF16 experts.
use super::*;
mod load;
mod post;
mod quant;
mod shape;
pub(crate) mod spectral;
use memmap2::MmapOptions;
use quant::{
    finalize_mx, pack_mx, quantize_mxfp8, quantize_nv4_dual_mx, quantize_nv4_mse,
    quantize_output_lm_head,
};
use safetensors::{Dtype, SafeTensors};
use std::{collections::HashMap, fs::File, path::Path};
pub struct Weights {
    pub(self) ptrs: HashMap<String, P>,
    pub mx: HashMap<String, P>,
    pub mx_col: HashMap<String, P>,
    pub bf16_col: HashMap<String, P>,
    pub dense: HashMap<String, P>,
    pub nv4: HashMap<String, P>,
    pub nv4_scale: HashMap<String, f32>,
    pub nv4_tiled: HashMap<String, (P, P)>,
    pub nv4_col: HashMap<String, (P, P)>,
    pub gdp_qkv_fused: HashMap<String, (P, P, f32, [f32; 4])>,
    pub sparse_qkv_fused: HashMap<String, (P, P)>,
    pub router_mx: HashMap<String, (P, P)>,
    pub w4a4_gdp: bool,
    pub w4a4_gdp_min_layer: usize,
    pub w4a4_ffn: u8,
    pub w4a4_2term: u8,
    pub tiled: bool,
    pub w2_col: bool,
    pub spectral_w1: HashMap<String, (P, P)>,
    pub spectral_c: f32,
    pub spectral_tau_z: f32,
    pub fp8: HashMap<String, (P, P)>,
    pub(crate) shapes: HashMap<String, (usize, usize)>,
}
struct Slot {
    base: P,
    addr: P,
    dtype: Dtype,
    dims: Vec<usize>,
}
struct Loader<'a> {
    gpu: &'a dyn GpuBackend,
    slots: HashMap<String, Slot>,
    weights: Weights,
}
impl Loader<'_> {
    fn add(&mut self, k: &str, d: Dtype, shape: &[usize]) -> Result<()> {
        let size = shape.iter().product::<usize>()
            * match d {
                Dtype::BF16 => 2,
                Dtype::F32 => 4,
                Dtype::U8 => 1,
                _ => bail!("dtype"),
            };
        let addr = self.gpu.alloc(size)?;
        ensure!(
            self.weights.ptrs.insert(k.into(), addr).is_none(),
            "duplicate {k}"
        );
        self.slots.insert(
            k.into(),
            Slot {
                base: addr,
                addr,
                dtype: d,
                dims: shape.into(),
            },
        );
        Ok(())
    }
    fn bf(&mut self, k: &str, shape: &[usize]) -> Result<()> {
        self.add(k, Dtype::BF16, shape)
    }
    fn linear(&mut self, base: &str, n: usize, k: usize, mx: bool) -> Result<()> {
        self.weights.shapes.insert(format!("{base}.weight"), (n, k));
        self.bf(&format!("{base}.weight"), &[n, k])?;
        if mx {
            self.add(&format!("{base}.qscale_weight"), Dtype::F32, &[n, k / 32])?;
        }
        Ok(())
    }
}
const GDP_PROJ: [(&str, usize, usize); 5] = [
    ("wq", 3072, 3072),
    ("wk", 9216, 3072),
    ("wv", 4608, 3072),
    ("wo_gate", 1536, 3072),
    ("wo", 3072, 1536),
];
const ROUTED_PROJ: [(&str, usize, usize); 2] = [
    ("routed_expert_down_proj", 768, 3072),
    ("routed_expert_up_proj", 3072, 768),
];
impl Weights {
    pub(crate) fn device_ptrs(&self) -> Vec<P> {
        let mut out = Vec::new();
        out.extend(self.ptrs.values().copied());
        out.extend(self.mx.values().copied());
        out.extend(self.mx_col.values().copied());
        out.extend(self.bf16_col.values().copied());
        out.extend(self.dense.values().copied());
        out.extend(self.nv4.values().copied());
        for pair in self.nv4_tiled.values().chain(self.nv4_col.values()) {
            out.extend([pair.0, pair.1]);
        }
        for packed in self.gdp_qkv_fused.values() {
            out.extend([packed.0, packed.1]);
        }
        for pair in self
            .sparse_qkv_fused
            .values()
            .chain(self.router_mx.values())
            .chain(self.spectral_w1.values())
            .chain(self.fp8.values())
        {
            out.extend([pair.0, pair.1]);
        }
        out
    }

    pub fn at(&self, k: &str) -> P {
        self.ptrs[k]
    }
    pub fn has(&self, k: &str) -> bool {
        self.ptrs.contains_key(k)
    }
}
