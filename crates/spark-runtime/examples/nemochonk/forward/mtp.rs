// SPDX-License-Identifier: AGPL-3.0-only
//! One native prediction block. Same vocabulary and embedded tokens as the target.
//! Prefix priming only populates KV. Each subsequent draft is target-verified.
use super::*;
const A: &str = "mtp_layers.0.attention";
const F: &str = "mtp_layers.0";
impl Engine<'_> {
    fn mtp_input(&self, m: u32) -> Result<()> {
        let t = |i| self.slot(i);
        self.op(
            "nano_mtp_concat",
            m,
            2,
            1,
            256,
            &[
                self.w.at("tok_embeddings.weight"),
                self.token(),
                t(2),
                self.w.at("mtp_norm_e.weight"),
                self.w.at("mtp_norm_h.weight"),
                t(19),
            ],
            &[],
        )?;
        self.proj("mtp_linear.weight", t(19), t(24), m, 3072, 6144)?;
        self.op(
            "nano_mtp_norm",
            m,
            1,
            1,
            256,
            &[
                t(24),
                P::NULL,
                P::NULL,
                self.w.at("mtp_layers.0.attention_norm.weight"),
                t(2),
                P::NULL,
            ],
            &[],
        )
    }
    pub fn prime(&self, m: u32) -> Result<()> {
        let t = |i| self.slot(i);
        self.mtp_input(m)?;
        for (name, n, i) in [("wk", 256, 6), ("wv", 256, 7), ("indexer.wk", 128, 8)] {
            self.proj(&format!("{A}.{name}.weight"), t(2), t(i), m, n, 3072)?;
        }
        self.op(
            "nano_ln",
            m,
            1,
            1,
            256,
            &[
                t(8),
                self.w.at("mtp_layers.0.attention.indexer.k_norm.weight"),
                self.w.at("mtp_layers.0.attention.indexer.k_norm.bias"),
                t(8),
            ],
            &[128],
        )?;
        self.op(
            "nano_cache",
            m,
            1,
            1,
            256,
            &[
                t(6),
                t(7),
                t(8),
                self.kv.offset(8 * self.cap as usize * 1280),
                self.pos(),
            ],
            &[],
        )
    }
    pub fn draft(&self, indexed: bool) -> Result<()> {
        let t = |i| self.slot(i);
        let rows = self.parallel.max(1);
        self.mtp_input(rows)?;
        self.sparse(A, rows, 8, indexed)?;
        self.op(
            "nano_mtp_norm",
            rows,
            1,
            1,
            256,
            &[
                t(24),
                P::NULL,
                P::NULL,
                self.w.at("mtp_layers.0.shortcut_moe_pre_norm.weight"),
                t(3),
                P::NULL,
            ],
            &[],
        )?;
        self.op(
            "nano_mtp_norm",
            rows,
            1,
            1,
            256,
            &[
                t(24),
                t(4),
                P::NULL,
                self.w.at("mtp_layers.0.ffn_norm.weight"),
                t(2),
                t(1),
            ],
            &[],
        )?;
        self.routed(F, rows)?;
        self.proj(
            "mtp_layers.0.shared_experts.w1.weight",
            t(2),
            t(5),
            rows,
            4096,
            3072,
        )?;
        self.op("nano_relu", 16 * rows, 1, 1, 256, &[t(5)], &[])?;
        self.proj(
            "mtp_layers.0.shared_experts.w2.weight",
            t(5),
            t(4),
            rows,
            3072,
            4096,
        )?;
        self.op(
            "nano_mtp_norm",
            rows,
            1,
            1,
            256,
            &[
                t(1),
                t(4),
                t(18),
                self.w.at("mtp_norm.weight"),
                t(2),
                P::NULL,
            ],
            &[],
        )?;
        // Q2 only proposes a token. The verifier chooses every committed token.
        // Draft-only hot vocabulary, as in Atlas DFlash. Tekken's
        // control ids are at the beginning. Keep all target ids live.
        self.score(
            0,
            rows,
            true,
            if self.w.nv4.is_empty() { VOCAB } else { 65536 },
            false,
        )
    }
    pub fn verify_pair(&self, screen: bool, indexed: bool) -> Result<()> {
        let g = self.gpu;
        self.trunk(2, indexed)?;
        self.score(0, 2, screen, VOCAB, true)?;
        g.copy_d2d_async(
            self.slot(2).offset(6144),
            self.slot(25),
            6144,
            g.default_stream(),
        )
    }
}
