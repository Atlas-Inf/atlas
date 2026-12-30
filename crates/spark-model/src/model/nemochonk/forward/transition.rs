// SPDX-License-Identifier: AGPL-3.0-only
use super::*;

impl Engine<'_> {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn transition_ext(
        &self,
        m: u32,
        m_pad: u32,
        res_i8: bool,
        res_s: P,
        writer: Option<[P; 3]>,
        inputs: [P; 6],
        o2_mx: Option<(P, P)>,
    ) -> Result<()> {
        let [read, norm, out, r2, w2, o2] = inputs;
        let (o2_q, o2_sf) = o2_mx.unwrap_or((P::NULL, P::NULL));
        let grid_m = if !o2_q.is_null() { m_pad } else { m };
        if let Some([extra, wr, keep]) = writer {
            if res_i8 {
                self.op(
                    "nano_transition_i8",
                    grid_m,
                    1,
                    1,
                    192,
                    &[
                        self.slot(1),
                        res_s,
                        self.slot(4),
                        extra,
                        wr,
                        keep,
                        read,
                        norm,
                        out,
                        r2,
                        w2,
                        o2,
                        o2_q,
                        o2_sf,
                    ],
                    &[m],
                )
            } else {
                self.op(
                    "nano_transition",
                    m,
                    1,
                    1,
                    192,
                    &[
                        self.slot(1),
                        self.slot(4),
                        extra,
                        wr,
                        keep,
                        read,
                        norm,
                        out,
                        r2,
                        w2,
                        o2,
                    ],
                    &[],
                )
            }
        } else if res_i8 {
            self.op(
                "nano_read_i8",
                m,
                1 + u32::from(!r2.is_null()),
                1,
                192,
                &[self.slot(1), res_s, read, norm, out, r2, w2, o2],
                &[],
            )
        } else {
            self.op(
                "nano_read",
                m,
                1 + u32::from(!r2.is_null()),
                1,
                192,
                &[self.slot(1), read, norm, out, r2, w2, o2],
                &[],
            )
        }
    }
}
