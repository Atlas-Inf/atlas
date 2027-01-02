// SPDX-License-Identifier: AGPL-3.0-only

//! Loading policy stub for the dedicated NemoChonk runtime loader.
use super::*;
use crate::weight_map::DenseWeight;

pub struct NemoChonkWeightLoader;
impl ModelWeightLoader for NemoChonkWeightLoader {
    fn supports_tp(&self) -> bool {
        false
    }
    fn load_layers(
        &self,
        _s: &WeightStore,
        _c: &ModelConfig,
        _g: &dyn GpuBackend,
        _d: &[KvCacheDtype],
    ) -> Result<Vec<Box<dyn TransformerLayer>>> {
        anyhow::bail!(
            "NemoChonk uses its dedicated coalescing loader, not generic TransformerLayers"
        )
    }
    fn load_embedding(
        &self,
        _s: &WeightStore,
        _c: &ModelConfig,
        _g: &dyn GpuBackend,
    ) -> Result<DenseWeight> {
        anyhow::bail!("NemoChonk embedding is loaded by its dedicated runtime loader")
    }
    fn load_final_norm(
        &self,
        _s: &WeightStore,
        _c: &ModelConfig,
        _g: &dyn GpuBackend,
    ) -> Result<DenseWeight> {
        anyhow::bail!("NemoChonk final norm is loaded by its dedicated runtime loader")
    }
    fn load_lm_head(
        &self,
        _s: &WeightStore,
        _c: &ModelConfig,
        _g: &dyn GpuBackend,
    ) -> Result<DenseWeight> {
        anyhow::bail!("NemoChonk LM head is loaded by its dedicated runtime loader")
    }
    fn load_mtp_weights(
        &self,
        _s: &WeightStore,
        _c: &ModelConfig,
        _g: &dyn GpuBackend,
    ) -> Result<Option<MtpWeights>> {
        Ok(None)
    }
}
