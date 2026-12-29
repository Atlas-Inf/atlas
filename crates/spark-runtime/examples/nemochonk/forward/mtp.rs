// SPDX-License-Identifier: AGPL-3.0-only
//! One native prediction block. Same vocabulary and embedded tokens as the target.
//! Prefix priming only populates KV. Each subsequent draft is target-verified.
use super::*;
const A: &str = "mtp_layers.0.attention";
const F: &str = "mtp_layers.0";
impl Engine<'_> {
    fn mtp_input_from(&self, h_src: P, m: u32) -> Result<()> {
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
                h_src,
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
    fn mtp_input(&self, m: u32) -> Result<()> {
        self.mtp_input_from(self.slot(2), m)
    }
    pub fn prime(&self, m: u32) -> Result<()> {
        self.prime_from(self.slot(2), m)
    }
    pub fn prime_from(&self, h_src: P, m: u32) -> Result<()> {
        let t = |i| self.slot(i);
        self.mtp_input_from(h_src, m)?;
        let wk_k = format!("{A}.wk.weight");
        let wv_k = format!("{A}.wv.weight");
        if self.wide(m) && self.w.fp8.contains_key(&wk_k) && self.w.fp8.contains_key(&wv_k) {
            self.quantize_input(t(2), m, 3072)?;
            self.mx_product(self.w.fp8[&wk_k], t(6), [m, 256, 3072])?;
            self.mx_product(self.w.fp8[&wv_k], t(7), [m, 256, 3072])?;
            self.proj(&format!("{A}.indexer.wk.weight"), t(2), t(8), m, 128, 3072)?;
        } else {
            for (name, n, i) in [("wk", 256, 6), ("wv", 256, 7), ("indexer.wk", 128, 8)] {
                self.proj(&format!("{A}.{name}.weight"), t(2), t(i), m, n, 3072)?;
            }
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
            if self.fp8_kv {
                "nano_cache_fp8"
            } else {
                "nano_cache"
            },
            m,
            1,
            1,
            256,
            &[
                t(6),
                t(7),
                t(8),
                self.kv.offset(8 * self.cap as usize * self.kv_row_bytes()),
                self.pos(),
            ],
            &[],
        )
    }
    pub fn draft(&self, indexed: bool) -> Result<()> {
        self.draft_step(indexed, 196608)
    }
    pub fn draft_step(&self, indexed: bool, default_vocab: u32) -> Result<()> {
        let rows = self.parallel.max(1);
        self.draft_step_impl(indexed, default_vocab, rows, None)
    }
    pub fn draft_step_topk(
        &self,
        indexed: bool,
        default_vocab: u32,
        rows: u32,
        top_ids: P,
        top_probs: P,
    ) -> Result<()> {
        self.draft_step_impl(indexed, default_vocab, rows, Some((top_ids, top_probs)))
    }
    fn draft_step_impl(
        &self,
        indexed: bool,
        default_vocab: u32,
        rows: u32,
        topk: Option<(P, P)>,
    ) -> Result<()> {
        let t = |i| self.slot(i);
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
        self.routed(F, rows, self.slot(18), false)?;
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
        // Draft-only hot vocabulary: Tekken CDF shows 99% < 196K, 96% < 131K, only 88-91% < 65K.
        // Using 196K step-0 / 131K deeper steps with G64 Q2 avoids ~10% forced misses on code/prose.
        let step0_vocab = std::env::var("NANO_DRAFT_VOCAB0")
            .ok()
            .and_then(|v| v.parse::<u32>().ok())
            .filter(|&v| matches!(v, 32768 | 65536 | 131072 | 196608 | 262144))
            .unwrap_or(196608);
        let step1_vocab = std::env::var("NANO_DRAFT_VOCAB1")
            .ok()
            .and_then(|v| v.parse::<u32>().ok())
            .filter(|&v| matches!(v, 32768 | 65536 | 131072 | 196608 | 262144))
            .unwrap_or(131072);
        let base_vocab = if default_vocab == 196608 {
            step0_vocab
        } else {
            step1_vocab
        };
        let draft_vocab = std::env::var("NANO_DRAFT_VOCAB")
            .ok()
            .and_then(|v| v.parse::<u32>().ok())
            .filter(|&v| matches!(v, 32768 | 65536 | 131072 | 196608 | 262144))
            .unwrap_or(base_vocab);
        if let Some((top_ids, top_probs)) = topk {
            self.score_draft_topk(0, rows, draft_vocab, top_ids, top_probs)
        } else {
            self.score_draft(0, rows, draft_vocab)
        }
    }
    pub fn verify_pair(&self, screen: bool, indexed: bool) -> Result<()> {
        let g = self.gpu;
        self.trunk(2, indexed)?;
        self.score(0, 2, screen, VOCAB, true)?;
        g.copy_d2d_async(
            self.mtp_hidden_src().offset(6144),
            self.slot(25),
            6144,
            g.default_stream(),
        )
    }
}
