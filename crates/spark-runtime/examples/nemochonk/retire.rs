// SPDX-License-Identifier: AGPL-3.0-only
//! A request leaves its slot here, finished or cancelled. The slot keeps the
//! part of the prompt whose KV and checkpoint are both valid.
use super::*;
/// Leading key tokens to keep once prefill has reached `pos`. A slot takes its
/// checkpoint one token before the end of the key. Until then it still holds
/// the one the request resumed from, `cached` tokens in, or none.
pub(super) fn retained(key: usize, cached: usize, pos: usize) -> usize {
    if pos + 1 >= key {
        key
    } else if cached > 0 {
        cached + 1
    } else {
        0
    }
}
impl<'g> Scheduler<'g> {
    pub(super) fn retire(&mut self, s: &mut Session<'g>, i: usize) -> Result<serde_json::Value> {
        let slot = &mut self.slots[i];
        let w = slot.job.take().context("empty slot")?;
        if w.placement.is_some() {
            // Cancelled during prefill, which may still be reading the image features.
            s.engine.gpu.synchronize(s.engine.gpu.default_stream())?;
        }
        let l = w.lane;
        self.epoch += 1;
        slot.touched = self.epoch;
        let ids = &mut slot.key.as_mut().context("slot has no key")?.ids;
        ids.truncate(retained(ids.len(), w.cached, w.pos));
        let keep = ids.len().saturating_sub(1);
        if keep == 0 {
            slot.key = None;
        }
        Self::resize(s, i, keep)?;
        let mut row = json!({"ids":l.ids,"prompt":l.req.ids.len(),"cached":w.cached,"cache_source":if w.from_disk{"nvme"}else if w.cached>0{"device"}else{"cold"},"joined":w.joined,"peak_lanes":w.peak,"admission_s":w.admission_s,"ttft_s":l.ttft,"elapsed_s":l.end,"drafted":l.drafted,"accepted":l.accepted,"decode_tps":l.ids.len().saturating_sub(1) as f64/(l.end-l.ttft).max(1e-9)});
        if w.vision_images > 0 {
            row["vision_s"] = json!(w.vision_s);
            row["vision_images"] = json!(w.vision_images);
            row["vision_skipped"] = json!(w.vision_skipped);
            row["vision_hits"] = json!(w.vision_hits);
            row["vision_encoded"] = json!(w.vision_encoded);
        }
        Ok(json!({"tag":w.tag,"row":row}))
    }
    /// Drop a request at the owner's word. Its tag may have finished already.
    pub(super) fn cancel(
        &mut self,
        s: &mut Session<'g>,
        tag: usize,
    ) -> Result<Option<serde_json::Value>> {
        if let Some(p) = self.queue.iter().position(|a| a.tag == tag) {
            let a = self.queue.remove(p).context("queue changed")?;
            s.tower.unpin_images(&a.req.images);
            return Ok(Some(
                json!({"tag":tag,"row":{"ids":[],"prompt":a.req.ids.len(),"cached":0}}),
            ));
        }
        let live = |v: &Slot<'_>| v.job.as_ref().is_some_and(|w| w.tag == tag);
        match self.slots.iter().position(live) {
            Some(i) => self.retire(s, i).map(Some),
            None => Ok(None),
        }
    }
}
