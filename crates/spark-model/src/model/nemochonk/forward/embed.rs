// SPDX-License-Identifier: AGPL-3.0-only
use super::*;

impl Engine<'_> {
    pub(super) fn embed_input(&self, m: u32) -> Result<(bool, P)> {
        let res_i8 = self.wide(m)
            && !self.w.nv4.is_empty()
            && m >= 1024
            && std::env::var("NANO_RES_I8").as_deref() != Ok("0");
        let res_s = self
            .slot(1)
            .offset((m as usize * 3 * 3072).next_multiple_of(256));
        if res_i8 {
            self.op(
                "nano_embed_i8",
                m,
                1,
                1,
                192,
                &[
                    self.w.at("tok_embeddings.weight"),
                    self.token(),
                    self.slot(1),
                    res_s,
                ],
                &[],
            )?;
        } else {
            self.op(
                "nano_embed",
                m,
                1,
                1,
                256,
                &[
                    self.w.at("tok_embeddings.weight"),
                    self.token(),
                    self.slot(1),
                ],
                &[],
            )?;
        }
        Ok((res_i8, res_s))
    }
}
