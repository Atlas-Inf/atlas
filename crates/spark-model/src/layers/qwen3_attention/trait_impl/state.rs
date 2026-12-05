// SPDX-License-Identifier: AGPL-3.0-only
//! Attention auxiliary-state release; mechanically extracted from the trait impl.
use super::*;

pub(super) fn free_attention_state(
    layer: &Qwen3AttentionLayer,
    gpu: &dyn GpuBackend,
    state: &mut dyn LayerState,
) -> Result<()> {
    let Some(qsa) = layer.qsa.as_ref() else {
        return Ok(());
    };
    let Some(attn) = state
        .as_any_mut()
        .downcast_mut::<crate::layer::AttnLayerState>()
    else {
        return Ok(());
    };
    if let Some(st) = attn.qsa.as_mut() {
        qsa.free_seq_state(st, gpu)?;
    }
    Ok(())
}

pub(super) fn restore_aux_inner(
    layer: &Qwen3AttentionLayer,
    state: &mut dyn LayerState,
    blob: &[u8],
    gpu: &dyn GpuBackend,
    stream: u64,
) -> Result<()> {
    let qsa = layer
        .qsa
        .as_ref()
        .ok_or_else(|| anyhow::anyhow!("restore_aux: no QSA on this layer"))?;
    let attn = state
        .as_any_mut()
        .downcast_mut::<crate::layer::AttnLayerState>()
        .ok_or_else(|| anyhow::anyhow!("QSA host layer state is not AttnLayerState"))?;
    if attn.qsa.is_none() {
        attn.qsa = Some(qsa.new_seq_state(gpu)?);
    }
    qsa.restore_aux(attn.qsa.as_mut().expect("just created"), blob, gpu, stream)
}

pub(super) fn snapshot_aux_inner(
    layer: &Qwen3AttentionLayer,
    state: &dyn LayerState,
    gpu: &dyn GpuBackend,
    stream: u64,
) -> Result<Option<Vec<u8>>> {
    let Some(qsa) = layer.qsa.as_ref() else {
        return Ok(None);
    };
    let attn = state
        .as_any()
        .downcast_ref::<crate::layer::AttnLayerState>()
        .ok_or_else(|| anyhow::anyhow!("QSA host layer state is not AttnLayerState"))?;
    match attn.qsa.as_ref() {
        Some(st) => Ok(Some(qsa.snapshot_aux(st, gpu, stream)?)),
        // Sequence never reached this layer's ingest: nothing to carry.
        None => Ok(None),
    }
}
