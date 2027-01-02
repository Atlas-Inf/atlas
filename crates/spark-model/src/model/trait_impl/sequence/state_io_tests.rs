// SPDX-License-Identifier: AGPL-3.0-only

//! A sequence saved to a swap file and restored into a fresh one, on the real
//! model over simulated device memory.

// The real model and recording layer of `prefill_stream_tests`.
#[allow(clippy::duplicate_mod)]
#[path = "../prefill_stream_test_fixture.rs"]
mod fixture;

use std::sync::Arc;

use anyhow::Result;
use fixture::*;
use parking_lot::Mutex;
use spark_runtime::gpu::{DevicePtr, GpuBackend};
use spark_runtime::kv_cache::{KvCacheConfig, KvCacheDtype, PagedKvCache};

use crate::layer::{ForwardContext, LayerState, SsmLayerState, TransformerLayer};
use crate::traits::{Model, SequenceState};

/// A layer whose sequences carry state besides KV and SSM, as PLE and QSA do.
struct Carry(Arc<Mutex<Vec<u8>>>);
impl TransformerLayer for Carry {
    fn alloc_state(&self, _: &dyn GpuBackend) -> Result<Box<dyn LayerState>> {
        anyhow::bail!("an SSM layer: the model builds its state")
    }
    fn decode(
        &self,
        _: DevicePtr,
        _: DevicePtr,
        _: &mut dyn LayerState,
        _: &mut PagedKvCache,
        _: usize,
        _: &mut Vec<u32>,
        _: &mut Vec<u32>,
        _: &mut Vec<u32>,
        _: &ForwardContext,
        _: u64,
    ) -> Result<()> {
        anyhow::bail!("unused")
    }
    fn has_aux_state(&self) -> bool {
        true
    }
    fn snapshot_aux(
        &self,
        _: &dyn LayerState,
        _: &dyn GpuBackend,
        _: u64,
    ) -> Result<Option<Vec<u8>>> {
        Ok(Some(self.0.lock().clone()))
    }
    fn restore_aux(
        &self,
        _: &mut dyn LayerState,
        blob: &[u8],
        _: &dyn GpuBackend,
        _: u64,
    ) -> Result<()> {
        *self.0.lock() = blob.to_vec();
        Ok(())
    }
}

/// One SSM layer with a [`Carry`], and `blocks` blocks whose keys are wider
/// than their values.
fn model(blocks: usize) -> (Fixture, Arc<Mutex<Vec<u8>>>) {
    let mut f = Fixture::with_tail_split(1, 1, 0);
    let carry = Arc::new(Mutex::new(Vec::new()));
    f.model.layers = vec![Box::new(Carry(carry.clone()))];
    let config = KvCacheConfig {
        block_size: 16,
        num_kv_heads: 1,
        head_dim: 128,
        num_layers: 1,
        dtype: KvCacheDtype::Bf16KTurbo4V,
        layer_dtypes: vec![],
        layer_dims: vec![],
        cache_blocks_per_seq: None,
    };
    let kv = PagedKvCache::new(config, blocks, f.model.gpu.as_ref()).unwrap();
    f.model.kv_cache = Mutex::new(kv);
    (f, carry)
}

fn ssm(seq: &mut SequenceState) -> &mut SsmLayerState {
    seq.layer_states[0].as_any_mut().downcast_mut().unwrap()
}

/// Every piece of device memory a one-layer sequence owns.
fn pieces(f: &Fixture, seq: &mut SequenceState) -> Vec<(DevicePtr, usize)> {
    let kv = f.model.kv_cache.lock();
    let (k, v) = (
        kv.k_block_stride_bytes_for_layer(0),
        kv.v_block_stride_bytes_for_layer(0),
    );
    assert!(k > v, "keys wider than values: {k} {v}");
    let mut all = Vec::new();
    for &b in &seq.block_table {
        all.extend([(kv.k_cache_ptr(0, b), k), (kv.v_cache_ptr(0, b), v)]);
    }
    let pool = &f.model.ssm_pool;
    let (h, c) = (pool.h_stored_bytes, pool.conv_bytes);
    all.extend([(ssm(seq).h_state, h), (ssm(seq).conv_state, c)]);
    all
}

fn read(f: &Fixture, seq: &mut SequenceState) -> Vec<Vec<u8>> {
    let gpu = f.model.gpu.as_ref();
    let one = |(ptr, bytes)| {
        let mut data = vec![0u8; bytes];
        gpu.copy_d2h(ptr, &mut data).unwrap();
        data
    };
    pieces(f, seq).into_iter().map(one).collect()
}

/// A sequence of three blocks, taken out of order, with distinct bytes in
/// every piece.
fn filled(f: &Fixture, carry: &Mutex<Vec<u8>>) -> SequenceState {
    let mut seq = f.model.alloc_sequence().unwrap();
    {
        let mut kv = f.model.kv_cache.lock();
        seq.block_table = (0..3).map(|_| kv.alloc_block().unwrap()).collect();
    }
    seq.block_table.swap(0, 2);
    for (i, (ptr, bytes)) in pieces(f, &mut seq).into_iter().enumerate() {
        let data: Vec<u8> = (0..bytes).map(|b| (b * 7 + i * 31 + 1) as u8).collect();
        f.model.gpu.copy_h2d(&data, ptr).unwrap();
    }
    ssm(&mut seq).h_is_bf16 = true;
    *carry.lock() = vec![5, 4, 3, 2, 1];
    seq
}

#[test]
fn a_swapped_sequence_comes_back_whole() {
    let (f, carry) = model(8);
    let mut seq = filled(&f, &carry);
    let before = read(&f, &mut seq);
    f.order();
    let mut image = Vec::new();
    f.model.save_sequence_state(&seq, &mut image).unwrap();
    // The last verify commits on the secondary stream: wait for it first.
    let wait = Order::Wait(DEFAULT, f.model.secondary_event);
    assert_eq!(f.order().first(), Some(&wait));

    f.model.free_sequence(&mut seq).unwrap();
    carry.lock().clear();
    let mut back = f.model.alloc_sequence().unwrap();
    // Others took and wrote its memory meanwhile.
    for (ptr, bytes) in pieces(&f, &mut back) {
        f.model.gpu.copy_h2d(&vec![0xEE; bytes], ptr).unwrap();
    }
    let mut reader = image.as_slice();
    f.model
        .restore_sequence_state(&mut back, 3, &mut reader)
        .unwrap();
    assert!(reader.is_empty(), "{} bytes left unread", reader.len());
    assert_eq!(read(&f, &mut back), before);
    // How the recurrent state is stored, and what the layer carries.
    assert!(ssm(&mut back).h_is_bf16 && !ssm(&mut back).h_is_f16);
    assert_eq!(*carry.lock(), vec![5, 4, 3, 2, 1]);
}

/// A restore that fails gives its blocks back with the sequence.
#[test]
fn a_failed_restore_leaks_no_block() {
    let (f, carry) = model(8);
    let mut seq = filled(&f, &carry);
    let mut image = Vec::new();
    f.model.save_sequence_state(&seq, &mut image).unwrap();
    f.model.free_sequence(&mut seq).unwrap();
    assert_eq!(f.model.num_free_blocks(), 8);

    // Cut off in the recurrent state; then a pool with two blocks for three.
    let cut = image.len() - 40;
    for (bytes, taken) in [(&image[..cut], 0), (&image[..], 6)] {
        let mut kv = f.model.kv_cache.lock();
        let held: Vec<u32> = (0..taken).map(|_| kv.alloc_block().unwrap()).collect();
        drop(kv);
        let mut back = f.model.alloc_sequence().unwrap();
        let mut reader = bytes;
        let restored = f.model.restore_sequence_state(&mut back, 3, &mut reader);
        assert!(restored.is_err());
        f.model.free_sequence(&mut back).unwrap();
        f.model.kv_cache.lock().free_blocks(&held);
        assert_eq!(f.model.num_free_blocks(), 8, "{taken} blocks held");
    }
}

#[test]
fn only_a_whole_image_makes_a_model_resumable() {
    let (mut f, _) = model(8);
    f.model.config.model_type = "qwen4_exp".into();
    assert!(f.model.swap_resumable());
    f.model.config.model_type = "deepseek_v41".into();
    assert!(!f.model.swap_resumable());
}
