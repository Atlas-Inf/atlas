// SPDX-License-Identifier: AGPL-3.0-only

//! Marconi prefix-cache aux state serialization for DeepSeek-V4.1 (`SeqState`).
//!
//! Captures the complete per-sequence state outside the paged KV pool:
//!   - 128-token attention window ring (`[128, 512]` BF16)
//!   - on key-source layers (`2, 8, 14, 20`): live compressed keys, index keys,
//!     and open-group compressor carry (`kv_state`, `score_state`)
//!   - on Engram layers (`0, 1, 14`): compressed token history

use anyhow::{Context, Result, ensure};
use spark_runtime::gpu::GpuBackend;

use super::super::cache_recipe::WINDOW;
use super::super::ops::{FP4_KV_BYTES, HEAD_DIM, IK_DATA_BYTES, IK_SCALE_BYTES};
use super::super::shape::MAX_RATIO;
use super::super::state::{KEPT_ROWS, SeqState};
use super::Layer;
use crate::layer::LayerState;

const WINDOW_BYTES: usize = WINDOW * HEAD_DIM * 2;
const MAGIC: [u8; 4] = *b"DV42";

/// Fixed device bytes allocated up front by [`SeqState::alloc_lazy`] for a
/// sequence slot (window + rollback ring, plus compressor carry and the
/// 1-group non-null compressed placeholder on key-source layers).
pub(super) fn fixed_seq_bytes_for_ratio(ratio: usize) -> usize {
    let windows = (WINDOW + KEPT_ROWS) * HEAD_DIM * 2;
    if ratio == 0 {
        windows
    } else {
        windows
            + (FP4_KV_BYTES + IK_DATA_BYTES + IK_SCALE_BYTES)
            + 2 * (ratio + MAX_RATIO + KEPT_ROWS) * HEAD_DIM * 4
    }
}

impl Layer {
    pub(super) fn fixed_seq_bytes(&self) -> usize {
        fixed_seq_bytes_for_ratio(self.compresses)
    }
    pub(super) fn recycle_or_free_state(
        &self,
        gpu: &dyn GpuBackend,
        state: &mut dyn LayerState,
    ) -> Result<()> {
        let is_three = self.block.shared.held.is_three();
        let max_pool = 8;
        let max_large_pool = if is_three { 2 } else { 4 };
        let small_reuse_groups = 8192;
        const MAX_REUSE_GROUPS: usize = 65_536;
        let Some(state) = state.as_any_mut().downcast_mut::<SeqState>() else {
            return Ok(());
        };
        let cap = state.compressed.as_ref().map_or(0, |c| c.capacity);
        if !state.window.is_null() && cap <= MAX_REUSE_GROUPS {
            let mut pool = self.state_pool.lock().expect("state pool");
            let large_count = pool
                .iter()
                .filter(|s| {
                    s.compressed
                        .as_ref()
                        .is_some_and(|c| c.capacity > small_reuse_groups)
                })
                .count();
            if pool.len() < max_pool && (cap <= small_reuse_groups || large_count < max_large_pool)
            {
                state.reset_for_reuse(gpu)?;
                pool.push(std::mem::replace(state, SeqState::empty()));
                return Ok(());
            }
        }
        state.free(gpu)
    }

    pub(super) fn drain_retired(
        &self,
        state: &mut dyn LayerState,
        gpu: &dyn GpuBackend,
        stream: u64,
    ) -> Result<()> {
        if self.compresses > 0
            && let Some(st) = state.as_any_mut().downcast_mut::<SeqState>()
        {
            st.drain_retired(gpu, stream)?;
        }
        Ok(())
    }

    pub(super) fn drain_retired_slice<'a, 'b: 'a>(
        &self,
        states: &'a mut [&'b mut (dyn LayerState + 'static)],
        gpu: &dyn GpuBackend,
        stream: u64,
    ) -> Result<()> {
        if self.compresses > 0 {
            for s in states.iter_mut() {
                if let Some(st) = s.as_any_mut().downcast_mut::<SeqState>() {
                    st.drain_retired(gpu, stream)?;
                }
            }
        }
        Ok(())
    }

    pub(super) fn snapshot_aux_inner(
        &self,
        state: &dyn LayerState,
        buf: &mut Vec<u8>,
        gpu: &dyn GpuBackend,
        stream: u64,
    ) -> Result<bool> {
        let st = state
            .as_any()
            .downcast_ref::<SeqState>()
            .context("deepseek_v41: snapshot_aux state type mismatch")?;
        ensure!(
            st.taken_back.is_none(),
            "deepseek_v41: cannot snapshot with pending window rollback"
        );
        let ratio = self.compresses;
        let (groups, open) = if ratio > 0 {
            (st.len / ratio, st.len % ratio)
        } else {
            (0, 0)
        };
        let keys_b = groups * FP4_KV_BYTES;
        let ik_data_b = groups * IK_DATA_BYTES;
        let ik_scales_b = groups * IK_SCALE_BYTES;
        let open_b = open * HEAD_DIM * 4;
        let hist_b = st.history.len() * 4;

        let has_comp = u8::from(st.compressed.is_some() && ratio > 0);
        let comp_meta = if has_comp != 0 { 16 } else { 0 };
        let comp_data = if has_comp != 0 {
            keys_b + ik_data_b + ik_scales_b + 2 * open_b
        } else {
            0
        };

        let needed = 4 + 8 + WINDOW_BYTES + 1 + comp_meta + comp_data + 8 + hist_b;
        buf.clear();
        if buf.capacity() < needed {
            buf.reserve_exact(needed);
        } else if buf.capacity() > needed + needed / 4 {
            buf.shrink_to(needed);
        }
        buf.extend_from_slice(&MAGIC);
        buf.extend_from_slice(&(st.len as u64).to_le_bytes());

        crate::layers::aux_d2h::copy_pinned_append(gpu, st.window, WINDOW_BYTES, buf, stream)?;

        buf.push(has_comp);
        if let Some(c) = st.compressed.as_ref().filter(|_| has_comp != 0) {
            buf.extend_from_slice(&(ratio as u32).to_le_bytes());
            buf.extend_from_slice(&(open as u32).to_le_bytes());
            buf.extend_from_slice(&(groups as u64).to_le_bytes());
            for (ptr, len) in [
                (c.keys_fp4, keys_b),
                (c.index_keys_data, ik_data_b),
                (c.index_keys_scales, ik_scales_b),
                (c.kv_state, open_b),
                (c.score_state, open_b),
            ] {
                if len > 0 {
                    crate::layers::aux_d2h::copy_pinned_append(gpu, ptr, len, buf, stream)?;
                }
            }
        }
        buf.extend_from_slice(&(st.history.len() as u64).to_le_bytes());
        for &id in &st.history {
            buf.extend_from_slice(&id.to_le_bytes());
        }
        Ok(true)
    }

    pub(super) fn restore_aux_inner(
        &self,
        state: &mut dyn LayerState,
        blob: &[u8],
        gpu: &dyn GpuBackend,
        stream: u64,
    ) -> Result<()> {
        let st = state
            .as_any_mut()
            .downcast_mut::<SeqState>()
            .context("deepseek_v41: restore_aux state type mismatch")?;
        let mut cur = 0usize;
        let take = |cur: &mut usize, n: usize| -> Result<&[u8]> {
            ensure!(*cur + n <= blob.len(), "deepseek_v41 aux blob truncated");
            let s = &blob[*cur..*cur + n];
            *cur += n;
            Ok(s)
        };
        ensure!(
            take(&mut cur, 4)? == MAGIC,
            "deepseek_v41 aux blob bad magic"
        );
        let len = u64::from_le_bytes(take(&mut cur, 8)?.try_into().unwrap()) as usize;
        let win = take(&mut cur, WINDOW_BYTES)?;
        crate::layers::aux_d2h::copy_h2d_pinned(gpu, win, st.window, stream)?;

        let has_comp = take(&mut cur, 1)?[0];
        if has_comp != 0 {
            let ratio = u32::from_le_bytes(take(&mut cur, 4)?.try_into().unwrap()) as usize;
            let open = u32::from_le_bytes(take(&mut cur, 4)?.try_into().unwrap()) as usize;
            let groups = u64::from_le_bytes(take(&mut cur, 8)?.try_into().unwrap()) as usize;
            ensure!(
                ratio == self.compresses && open < ratio,
                "deepseek_v41 aux ratio mismatch: {ratio} vs {}",
                self.compresses
            );
            let c = st
                .compressed
                .as_mut()
                .context("deepseek_v41 aux compressed blob on non-source layer")?;
            c.reserve(gpu, groups.max(1), stream)?;
            let keys_b = groups * FP4_KV_BYTES;
            let ik_data_b = groups * IK_DATA_BYTES;
            let ik_scales_b = groups * IK_SCALE_BYTES;
            let open_b = open * HEAD_DIM * 4;
            for (ptr, bytes) in [
                (c.keys_fp4, keys_b),
                (c.index_keys_data, ik_data_b),
                (c.index_keys_scales, ik_scales_b),
                (c.kv_state, open_b),
                (c.score_state, open_b),
            ] {
                if bytes > 0 {
                    let slice = take(&mut cur, bytes)?;
                    crate::layers::aux_d2h::copy_h2d_pinned(gpu, slice, ptr, stream)?;
                }
            }
        }
        let hist_len = u64::from_le_bytes(take(&mut cur, 8)?.try_into().unwrap()) as usize;
        let hist_bytes = take(&mut cur, hist_len * 4)?;
        ensure!(cur == blob.len(), "deepseek_v41 aux blob trailing bytes");
        st.history.clear();
        st.history.reserve(hist_len);
        for chunk in hist_bytes.chunks_exact(4) {
            st.history
                .push(u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
        }
        st.len = len;
        st.swa_floor = 0;
        st.kept = None;
        st.taken_back = None;
        if let Some(draft) = &st.draft {
            draft.lock().expect("draft sequence").reset();
        }
        Ok(())
    }
}

/// Synthesize a valid `DV42` aux blob at block-aligned `cut` (`cut <= exact_len`)
/// from an `exact_leaf` aux blob already in CPU RAM plus the 128-row BF16
/// `tail_window` captured in-pass at `cut`. Zero GPU D2H for compressed KV.
pub fn slice_aux_to_cut(
    exact_blob: &[u8],
    cut: usize,
    tail_window: &[u8],
    out: &mut Vec<u8>,
) -> Result<()> {
    ensure!(
        tail_window.len() == WINDOW_BYTES,
        "deepseek_v41 slice_aux_to_cut: bad tail_window len {}",
        tail_window.len()
    );
    let mut cur = 0usize;
    let take = |cur: &mut usize, n: usize| -> Result<&[u8]> {
        ensure!(*cur + n <= exact_blob.len(), "deepseek_v41 aux blob truncated");
        let s = &exact_blob[*cur..*cur + n];
        *cur += n;
        Ok(s)
    };
    ensure!(take(&mut cur, 4)? == MAGIC, "deepseek_v41 aux bad magic");
    let exact_len = u64::from_le_bytes(take(&mut cur, 8)?.try_into().unwrap()) as usize;
    ensure!(
        cut <= exact_len,
        "deepseek_v41 slice_aux_to_cut: cut {cut} > exact_len {exact_len}"
    );
    let _exact_win = take(&mut cur, WINDOW_BYTES)?;
    let has_comp = take(&mut cur, 1)?[0];

    let comp_parts = if has_comp != 0 {
        let ratio = u32::from_le_bytes(take(&mut cur, 4)?.try_into().unwrap()) as usize;
        let open = u32::from_le_bytes(take(&mut cur, 4)?.try_into().unwrap()) as usize;
        let groups = u64::from_le_bytes(take(&mut cur, 8)?.try_into().unwrap()) as usize;
        ensure!(
            ratio > 0 && cut.is_multiple_of(ratio),
            "deepseek_v41 slice_aux_to_cut: cut {cut} not divisible by ratio {ratio}"
        );
        let keys = take(&mut cur, groups * FP4_KV_BYTES)?;
        let ik_data = take(&mut cur, groups * IK_DATA_BYTES)?;
        let ik_scales = take(&mut cur, groups * IK_SCALE_BYTES)?;
        let open_b = open * HEAD_DIM * 4;
        let _kv_st = take(&mut cur, open_b)?;
        let _sc_st = take(&mut cur, open_b)?;
        let cut_groups = cut / ratio;
        ensure!(
            cut_groups <= groups,
            "deepseek_v41 slice_aux_to_cut: cut_groups {cut_groups} > groups {groups}"
        );
        Some((
            ratio,
            cut_groups,
            &keys[..cut_groups * FP4_KV_BYTES],
            &ik_data[..cut_groups * IK_DATA_BYTES],
            &ik_scales[..cut_groups * IK_SCALE_BYTES],
        ))
    } else {
        None
    };

    let hist_len = u64::from_le_bytes(take(&mut cur, 8)?.try_into().unwrap()) as usize;
    let hist_bytes = take(&mut cur, hist_len * 4)?;
    ensure!(cur == exact_blob.len(), "deepseek_v41 aux trailing bytes");
    let cut_hist_len = hist_len.min(cut);
    let cut_hist_bytes = &hist_bytes[..cut_hist_len * 4];

    let comp_total = comp_parts
        .map_or(0, |(_, _, k, d, s)| 16 + k.len() + d.len() + s.len());
    let needed = 4 + 8 + WINDOW_BYTES + 1 + comp_total + 8 + cut_hist_bytes.len();
    out.clear();
    if out.capacity() < needed {
        out.reserve_exact(needed);
    } else if out.capacity() > needed + needed / 4 {
        out.shrink_to(needed);
    }
    out.extend_from_slice(&MAGIC);
    out.extend_from_slice(&(cut as u64).to_le_bytes());
    out.extend_from_slice(tail_window);
    out.push(has_comp);
    if let Some((ratio, cut_groups, k, d, s)) = comp_parts {
        out.extend_from_slice(&(ratio as u32).to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes());
        out.extend_from_slice(&(cut_groups as u64).to_le_bytes());
        out.extend_from_slice(k);
        out.extend_from_slice(d);
        out.extend_from_slice(s);
    }
    out.extend_from_slice(&(cut_hist_len as u64).to_le_bytes());
    out.extend_from_slice(cut_hist_bytes);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::super::super::state::next_compressed_capacity;
    use super::*;

    #[test]
    fn compressed_capacity_grows_bounded_above_32k_groups() {
        assert_eq!(next_compressed_capacity(4096, 4097), 8192);
        assert_eq!(next_compressed_capacity(16384, 16385), 32768);
        assert_eq!(next_compressed_capacity(32768, 32769), 65536);
        assert_eq!(next_compressed_capacity(65536, 65537), 98304);
        assert_eq!(next_compressed_capacity(262_144, 295_000), 295_000);
        assert_eq!(next_compressed_capacity(262_144, 270_000), 294_912);
    }

    #[test]
    fn dsv41_true_aux_bytes_per_token_matches_compressed_kv_and_engram() {
        // Key sources [2, 8, 14, 20] with ratios [2, 2, 2, 1] + 2 Engram layers.
        let per_group = FP4_KV_BYTES + IK_DATA_BYTES + IK_SCALE_BYTES;
        let kv_total: usize = [2usize, 2, 2, 1].iter().map(|&r| per_group / r).sum();
        let engram_total = 2 * 4;
        assert_eq!(kv_total, 890);
        assert_eq!(kv_total + engram_total, 898);
    }

    #[test]
    fn empty_padding_state_holds_no_gpu_memory_and_frees_cleanly() {
        let gpu = spark_runtime::gpu::mock::MockGpuBackend::new();
        let mut st = SeqState::empty();
        assert!(st.window.is_null());
        assert!(st.kept_window.is_null());
        assert!(st.compressed.is_none());
        st.free(&gpu).unwrap();
    }

    #[test]
    fn lazy_sequence_state_matches_fixed_bytes_and_warms_on_first_grow() {
        use super::super::super::draft_seq::DraftSeq;
        let gpu = spark_runtime::gpu::mock::MockGpuBackend::new();
        let per_group = FP4_KV_BYTES + IK_DATA_BYTES + IK_SCALE_BYTES;
        for ratio in [0usize, 1, 2] {
            let before = gpu.live_bytes();
            let mut st = SeqState::alloc_lazy(&gpu, ratio, 32_768).unwrap();
            assert_eq!(
                gpu.live_bytes() - before,
                fixed_seq_bytes_for_ratio(ratio),
                "lazy alloc ratio {ratio}"
            );
            if let Some(c) = st.compressed.as_mut() {
                assert_eq!(c.capacity, 1);
                c.reserve(&gpu, 2, 0).unwrap();
                assert_eq!(c.capacity, 32_768 / ratio);
            }
            st.free(&gpu).unwrap();
            assert_eq!(gpu.live_bytes(), before, "freed ratio {ratio}");
        }
        // Eager alloc matches fixed bytes minus the 1 placeholder group + requested keys.
        for ratio in [1usize, 2] {
            let before = gpu.live_bytes();
            let mut st = SeqState::alloc(&gpu, ratio, 4096).unwrap();
            let extra_keys = (4096 / ratio - 1) * per_group;
            assert_eq!(
                gpu.live_bytes() - before,
                fixed_seq_bytes_for_ratio(ratio) + extra_keys,
                "eager alloc ratio {ratio}"
            );
            st.free(&gpu).unwrap();
            assert_eq!(gpu.live_bytes(), before);
        }
        let before = gpu.live_bytes();
        let draft = DraftSeq::alloc(&gpu, 5120, 3, 3).unwrap();
        assert_eq!(gpu.live_bytes() - before, DraftSeq::bytes(5120, 3, 3));
        draft.free(&gpu).unwrap();
        assert_eq!(gpu.live_bytes(), before);
    }
}
