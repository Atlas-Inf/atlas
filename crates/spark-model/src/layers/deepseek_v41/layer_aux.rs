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
use super::super::index::INDEX_DIM;
use super::super::ops::HEAD_DIM;
use super::super::state::SeqState;
use super::Layer;
use crate::layer::LayerState;

const WINDOW_BYTES: usize = WINDOW * HEAD_DIM * 2;
const MAGIC: [u8; 4] = *b"DV41";

impl Layer {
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
        let keys_b = groups * HEAD_DIM * 2;
        let ikeys_b = groups * INDEX_DIM * 2;
        let open_b = open * HEAD_DIM * 4;
        let hist_b = st.history.len() * 4;

        let has_comp = u8::from(st.compressed.is_some() && ratio > 0);
        let comp_meta = if has_comp != 0 { 16 } else { 0 };
        let comp_data = if has_comp != 0 {
            keys_b + ikeys_b + 2 * open_b
        } else {
            0
        };

        buf.clear();
        buf.reserve(4 + 8 + WINDOW_BYTES + 1 + comp_meta + comp_data + 8 + hist_b);
        buf.extend_from_slice(&MAGIC);
        buf.extend_from_slice(&(st.len as u64).to_le_bytes());

        let win_off = buf.len();
        buf.resize(win_off + WINDOW_BYTES, 0);
        crate::layers::aux_d2h::copy_pinned(
            gpu,
            st.window,
            &mut buf[win_off..win_off + WINDOW_BYTES],
            stream,
        )?;

        buf.push(has_comp);
        if let Some(c) = st.compressed.as_ref().filter(|_| has_comp != 0) {
            buf.extend_from_slice(&(ratio as u32).to_le_bytes());
            buf.extend_from_slice(&(open as u32).to_le_bytes());
            buf.extend_from_slice(&(groups as u64).to_le_bytes());
            for (ptr, len) in [
                (c.keys, keys_b),
                (c.index_keys, ikeys_b),
                (c.kv_state, open_b),
                (c.score_state, open_b),
            ] {
                if len > 0 {
                    let off = buf.len();
                    buf.resize(off + len, 0);
                    crate::layers::aux_d2h::copy_pinned(
                        gpu,
                        ptr,
                        &mut buf[off..off + len],
                        stream,
                    )?;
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
            let keys_b = groups * HEAD_DIM * 2;
            let ikeys_b = groups * INDEX_DIM * 2;
            let open_b = open * HEAD_DIM * 4;
            for (ptr, bytes) in [
                (c.keys, keys_b),
                (c.index_keys, ikeys_b),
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
