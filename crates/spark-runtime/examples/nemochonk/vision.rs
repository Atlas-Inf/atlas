// SPDX-License-Identifier: AGPL-3.0-only
//! Lazy Pixtral tower for the Nano checkpoint. Reuse the Qwen ViT kernels and
//! Atlas GEMMs. One image per attention matrix, one head of scratch at a time.
//! Supports up to 64 images per conversation, dynamic per-request feature
//! buffers sized only for uncached images, content-addressed prefix keys, and
//! an LRU host cache of post-adapter BF16 features.
use super::*;
use memmap2::MmapOptions;
use safetensors::{Dtype, SafeTensors};
use sha2::{Digest, Sha256};
use spark_runtime::{
    cublaslt::{bf16_gemm_act_weight_t as gemm, bf16_gemm_act_weight_t_f32out as scores},
    prefix_cache::vision_key::vision_cache_key,
};
use std::{
    collections::{HashMap, HashSet},
    fs::File,
    path::PathBuf,
};

pub(super) const MAX_IMAGES: usize = 64;
const SIDE: usize = 110;
const DEFAULT_CACHE_MB: usize = 1024;
const MAX_CACHE_MB: usize = 8192;
const VIT: &str = "vision_encoder";

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Image {
    pub(super) rows: usize,
    pub(super) cols: usize,
    // Legacy BF16 in little-endian hex, [patch_y, patch_x, channel, dy, dx].
    #[serde(default)]
    pub(super) patches: Option<String>,
    // Compact BF16 in little-endian base64, same layout.
    #[serde(default)]
    pub(super) patches_b64: Option<String>,
    // Optional 64-char SHA-256 hex of (rows_u64_le || cols_u64_le || bf16_bytes).
    // Required when patches/patches_b64 are omitted (referencing Tower cache).
    #[serde(default)]
    pub(super) hash: Option<String>,
    #[serde(skip)]
    pub(super) digest: Option<[u8; 32]>,
    #[serde(skip)]
    pub(super) raw: Option<Vec<u8>>,
}

fn hex_nibble(b: u8) -> Result<u8> {
    match b {
        b'0'..=b'9' => Ok(b - b'0'),
        b'a'..=b'f' => Ok(b - b'a' + 10),
        b'A'..=b'F' => Ok(b - b'A' + 10),
        _ => bail!("invalid hex digit"),
    }
}

fn decode_hex_bytes(s: &str) -> Result<Vec<u8>> {
    let bytes = s.as_bytes();
    ensure!(bytes.len().is_multiple_of(2), "odd hex length");
    bytes
        .chunks_exact(2)
        .map(|b| Ok(hex_nibble(b[0])? * 16 + hex_nibble(b[1])?))
        .collect()
}

fn parse_digest_hex(s: &str) -> Result<[u8; 32]> {
    ensure!(s.len() == 64, "image hash must be 64 hex chars");
    let raw = decode_hex_bytes(s)?;
    Ok(raw.try_into().unwrap())
}

pub(super) fn format_digest_hex(d: &[u8; 32]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(64);
    for &b in d {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0xf) as usize] as char);
    }
    out
}

impl Image {
    pub(super) fn merged_tokens(&self) -> usize {
        (self.rows / 2) * (self.cols / 2)
    }

    pub(super) fn compute_digest(rows: usize, cols: usize, raw: &[u8]) -> [u8; 32] {
        let mut h = Sha256::new();
        h.update((rows as u64).to_le_bytes());
        h.update((cols as u64).to_le_bytes());
        h.update(raw);
        h.finalize().into()
    }

    pub(super) fn validate_and_decode(&mut self) -> Result<[u8; 32]> {
        if let Some(d) = self.digest {
            return Ok(d);
        }
        for d in [self.rows, self.cols] {
            ensure!((2..=SIDE).contains(&d) && d % 2 == 0, "invalid patch grid");
        }
        ensure!(
            !(self.patches.is_some() && self.patches_b64.is_some()),
            "specify patches or patches_b64, not both"
        );
        let declared = self.hash.as_deref().map(parse_digest_hex).transpose()?;
        let expected = self.rows * self.cols * 588 * 2;
        let raw = if let Some(b64) = self.patches_b64.take() {
            Some(decode_base64(&b64)?)
        } else if let Some(hex) = self.patches.take() {
            ensure!(hex.len() == expected * 2, "bad patch length");
            Some(decode_hex_bytes(&hex)?)
        } else {
            None
        };
        if let Some(raw) = raw {
            ensure!(raw.len() == expected, "bad patch length");
            ensure!(
                raw.chunks_exact(2)
                    .all(|b| u16::from_le_bytes([b[0], b[1]]) & 0x7f80 != 0x7f80),
                "non-finite patch"
            );
            let digest = Self::compute_digest(self.rows, self.cols, &raw);
            if let Some(d) = declared {
                ensure!(d == digest, "image hash mismatch");
            }
            self.digest = Some(digest);
            self.raw = Some(raw);
            Ok(digest)
        } else {
            let digest = declared.context("image requires patches, patches_b64, or hash")?;
            self.digest = Some(digest);
            Ok(digest)
        }
    }

    pub(super) fn hash_u128(&self) -> Result<u128> {
        let d = self.digest.context("unvalidated image")?;
        Ok(u128::from_le_bytes(d[..16].try_into().unwrap()))
    }
}

struct Layout {
    per_image: Vec<Vec<usize>>,
}

fn analyze_layout(ids: &[u32], images: &[Image]) -> Result<Layout> {
    ensure!(
        (1..=MAX_IMAGES).contains(&images.len()),
        "expected 1..={MAX_IMAGES} images"
    );
    let mut it = ids
        .iter()
        .enumerate()
        .filter(|(_, id)| matches!(**id, 10 | 12 | 13));
    let mut per_image = Vec::with_capacity(images.len());
    for image in images {
        for d in [image.rows, image.cols] {
            ensure!((2..=SIDE).contains(&d) && d % 2 == 0, "invalid patch grid");
        }
        let mut positions = Vec::with_capacity(image.merged_tokens());
        let mut at = None;
        for y in 0..image.rows / 2 {
            for x in 0..=image.cols / 2 {
                let (pos, &id) = it.next().context("missing image token")?;
                let expected = if x < image.cols / 2 {
                    10
                } else if y + 1 == image.rows / 2 {
                    13
                } else {
                    12
                };
                ensure!(
                    id == expected && at.is_none_or(|i| i == pos),
                    "image layout mismatch"
                );
                at = Some(pos + 1);
                if id == 10 {
                    positions.push(pos);
                }
            }
        }
        per_image.push(positions);
    }
    ensure!(it.next().is_none(), "unmatched image tokens");
    Ok(Layout { per_image })
}

pub(super) fn prepare_images(
    images: &mut [Image],
    ids: &[u32],
    tower: &Tower<'_>,
) -> Result<()> {
    if images.is_empty() {
        return Ok(());
    }
    ensure!(
        images.len() <= MAX_IMAGES,
        "expected 1..={MAX_IMAGES} images"
    );
    for img in images.iter_mut() {
        let digest = img.validate_and_decode()?;
        ensure!(
            img.raw.is_some() || tower.has_cached(digest, img.rows, img.cols),
            "missing patches for uncached image"
        );
    }
    let _ = analyze_layout(ids, images)?;
    Ok(())
}

pub(super) fn cache_key(ids: &[u32], images: &[Image]) -> Result<Vec<u32>> {
    if images.is_empty() {
        return Ok(ids.to_vec());
    }
    let mut items = Vec::with_capacity(images.len());
    for img in images {
        items.push((img.hash_u128()?, img.merged_tokens()));
    }
    vision_cache_key(ids, |t| t == 10, &items).context("vision cache key mismatch")
}

struct Allocation<'g>(&'g dyn GpuBackend, P);
impl Drop for Allocation<'_> {
    fn drop(&mut self) {
        let _ = self.0.free(self.1);
    }
}

#[derive(Clone, Copy)]
pub(super) struct Splice {
    features: P,
    map: P,
    first: usize,
    end: usize,
    pos_start: usize,
    tok0: usize,
    len: usize,
}

impl Splice {
    fn window(&self) -> Option<(usize, usize, u32)> {
        let skip = self.first.saturating_sub(self.pos_start);
        let eff_pos = self.pos_start + skip;
        let eff_end = (self.pos_start + self.len).min(self.end);
        if eff_pos >= eff_end {
            return None;
        }
        Some((self.tok0 + skip, eff_pos - self.first, (eff_end - eff_pos) as u32))
    }

    pub fn insert(self, g: &dyn GpuBackend, res_base: P) -> Result<()> {
        let Some((eff_tok0, map_start, eff_len)) = self.window() else {
            return Ok(());
        };
        let res = res_base.offset(eff_tok0 * 3 * 3072 * 2);
        launch(
            g,
            VIT,
            "pixtral_insert",
            [eff_len, 1, 1],
            256,
            &[self.features, self.map, res],
            &[map_start as u32],
        )
    }
}

pub(super) struct Placement<'g> {
    pub first: usize,
    pub end: usize,
    _features: Allocation<'g>,
    _map: Allocation<'g>,
}

impl Placement<'_> {
    pub fn splice(&self, pos_start: usize, tok0: usize, len: usize) -> Option<Splice> {
        if pos_start < self.end && pos_start + len > self.first {
            Some(Splice {
                features: self._features.1,
                map: self._map.1,
                first: self.first,
                end: self.end,
                pos_start,
                tok0,
                len,
            })
        } else {
            None
        }
    }
}

pub(super) struct Prepared<'g> {
    pub placement: Option<Placement<'g>>,
    pub vision_s: f64,
    pub skipped: usize,
    pub hits: usize,
    pub encoded: usize,
}

struct CachedEntry {
    rows: usize,
    cols: usize,
    bytes: Vec<u8>,
    touched: u64,
    pins: usize,
}

struct FeatureCache {
    budget: usize,
    used: usize,
    epoch: u64,
    entries: HashMap<[u8; 32], CachedEntry>,
    pending_added: HashSet<[u8; 32]>,
    pending_evicted: HashSet<[u8; 32]>,
}

impl FeatureCache {
    fn new(budget: usize) -> Self {
        Self {
            budget,
            used: 0,
            epoch: 0,
            entries: HashMap::new(),
            pending_added: HashSet::new(),
            pending_evicted: HashSet::new(),
        }
    }

    fn from_env() -> Self {
        let mb = std::env::var("NANO_VISION_CACHE_MB")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or(DEFAULT_CACHE_MB)
            .min(MAX_CACHE_MB);
        Self::new(mb << 20)
    }

    fn can_store(&self, bytes: usize) -> bool {
        self.budget > 0 && bytes <= self.budget
    }

    fn contains(&self, digest: [u8; 32], rows: usize, cols: usize) -> bool {
        self.entries
            .get(&digest)
            .is_some_and(|e| e.rows == rows && e.cols == cols)
    }

    fn get(&mut self, digest: [u8; 32], rows: usize, cols: usize) -> Option<&[u8]> {
        let entry = self.entries.get_mut(&digest)?;
        if entry.rows != rows || entry.cols != cols {
            return None;
        }
        self.epoch += 1;
        entry.touched = self.epoch;
        Some(&entry.bytes)
    }

    fn pin(&mut self, digest: [u8; 32]) {
        if let Some(entry) = self.entries.get_mut(&digest) {
            entry.pins += 1;
        }
    }

    fn unpin(&mut self, digest: [u8; 32]) {
        if let Some(entry) = self.entries.get_mut(&digest) {
            entry.pins = entry.pins.saturating_sub(1);
        }
    }

    fn clear(&mut self) {
        self.entries.clear();
        self.used = 0;
        self.pending_added.clear();
        self.pending_evicted.clear();
    }

    fn insert(&mut self, digest: [u8; 32], rows: usize, cols: usize, bytes: Vec<u8>) {
        let len = bytes.len();
        if !self.can_store(len) {
            return;
        }
        if let Some(entry) = self.entries.get_mut(&digest) {
            self.epoch += 1;
            entry.touched = self.epoch;
            return;
        }
        while self.used + len > self.budget {
            let Some((&victim, _)) = self
                .entries
                .iter()
                .filter(|(_, e)| e.pins == 0)
                .min_by_key(|(_, e)| e.touched)
            else {
                // Every resident entry is pinned by queued arrivals; skip caching this item.
                return;
            };
            if let Some(old) = self.entries.remove(&victim) {
                self.used -= old.bytes.len();
                if !self.pending_added.remove(&victim) {
                    self.pending_evicted.insert(victim);
                }
            }
        }
        self.epoch += 1;
        self.used += len;
        self.entries.insert(
            digest,
            CachedEntry {
                rows,
                cols,
                bytes,
                touched: self.epoch,
                pins: 0,
            },
        );
        if !self.pending_evicted.remove(&digest) {
            self.pending_added.insert(digest);
        }
    }

    fn take_delta(&mut self) -> (Vec<String>, Vec<String>) {
        let mut added: Vec<String> = self
            .pending_added
            .drain()
            .map(|d| format_digest_hex(&d))
            .collect();
        let mut evicted: Vec<String> = self
            .pending_evicted
            .drain()
            .map(|d| format_digest_hex(&d))
            .collect();
        added.sort();
        evicted.sort();
        (added, evicted)
    }
}

pub(super) struct Tower<'g> {
    path: PathBuf,
    weights: HashMap<String, P>,
    storage: Option<Allocation<'g>>,
    cache: FeatureCache,
}

impl<'g> Tower<'g> {
    pub fn new(root: &Path) -> Self {
        Self {
            path: root.join("consolidated-00003-of-00004.safetensors"),
            weights: HashMap::new(),
            storage: None,
            cache: FeatureCache::from_env(),
        }
    }

    pub fn has_cached(&self, digest: [u8; 32], rows: usize, cols: usize) -> bool {
        self.cache.contains(digest, rows, cols)
    }

    pub fn pin_images(&mut self, images: &[Image]) {
        for img in images {
            if img.raw.is_none()
                && let Some(d) = img.digest
            {
                self.cache.pin(d);
            }
        }
    }

    pub fn unpin_images(&mut self, images: &[Image]) {
        for img in images {
            if img.raw.is_none()
                && let Some(d) = img.digest
            {
                self.cache.unpin(d);
            }
        }
    }

    pub fn clear_cache(&mut self) {
        self.cache.clear();
    }

    pub fn take_cache_delta(&mut self) -> (Vec<String>, Vec<String>) {
        self.cache.take_delta()
    }

    fn load(&mut self, g: &'g dyn GpuBackend) -> Result<()> {
        if self.storage.is_some() {
            return Ok(());
        }
        let file = File::open(&self.path)?;
        // SAFETY: the owner keeps the checkpoint immutable throughout inference.
        let mmap = unsafe { MmapOptions::new().map(&file)? };
        let shard = SafeTensors::deserialize(&mmap)?;
        let mut keys = Vec::new();
        let mut expect = |name: &str, dims: &[usize]| -> Result<()> {
            let key = format!("{name}.weight");
            let t = shard.tensor(&key)?;
            ensure!(
                t.dtype() == Dtype::BF16 && t.shape() == dims,
                "invalid {key}"
            );
            keys.push((name.to_owned(), t));
            Ok(())
        };
        expect("vision_encoder.patch_conv", &[2048, 3, 14, 14])?;
        expect("vision_encoder.ln_pre", &[2048])?;
        for i in 0..30 {
            let layer = format!("vision_encoder.transformer.layers.{i}");
            for norm in ["attention_norm", "ffn_norm"] {
                expect(&format!("{layer}.{norm}"), &[2048])?;
            }
            for p in ["wq", "wk", "wv", "wo"] {
                expect(&format!("{layer}.attention.{p}"), &[2048, 2048])?;
            }
            for (p, dims) in [
                ("w1", [6144, 2048]),
                ("w3", [6144, 2048]),
                ("w2", [2048, 6144]),
            ] {
                expect(&format!("{layer}.feed_forward.{p}"), &dims)?;
            }
        }
        expect("pre_mm_projector_norm", &[2048])?;
        expect("patch_merger.merging_layer", &[2048, 8192])?;
        expect("vision_language_adapter.w_in", &[3072, 2048])?;
        expect("vision_language_adapter.w_out", &[3072, 3072])?;
        let bytes: usize = keys.iter().map(|(_, t)| t.data().len()).sum();
        let buf = Allocation(g, g.alloc(bytes)?);
        let mut offset = 0usize;
        let mut weights = HashMap::new();
        for (name, t) in keys {
            let dst = buf.1.offset(offset);
            g.copy_h2d(t.data(), dst)?;
            weights.insert(name, dst);
            offset += t.data().len();
        }
        self.weights = weights;
        self.storage = Some(buf);
        Ok(())
    }

    pub fn prepare_from(
        &mut self,
        g: &'g dyn GpuBackend,
        images: &[Image],
        ids: &[u32],
        cached_pos: usize,
    ) -> Result<Prepared<'g>> {
        let t0 = Instant::now();
        let layout = analyze_layout(ids, images)?;
        let mut skipped = 0usize;
        let mut needed = Vec::new();
        for (img, positions) in images.iter().zip(layout.per_image.iter()) {
            let last_pos = positions.last().copied().unwrap_or(0);
            if last_pos < cached_pos {
                skipped += 1;
            } else {
                needed.push((img, positions));
            }
        }
        if needed.is_empty() {
            return Ok(Prepared {
                placement: None,
                vision_s: 0.0,
                skipped,
                hits: 0,
                encoded: 0,
            });
        }
        let mut first = usize::MAX;
        let mut end = 0usize;
        let mut total_feat_tokens = 0usize;
        for (img, positions) in &needed {
            total_feat_tokens += img.merged_tokens();
            for &p in *positions {
                if p >= cached_pos {
                    first = first.min(p);
                    end = end.max(p + 1);
                }
            }
        }
        ensure!(first < end, "no uncached image positions");
        let features = Allocation(g, g.alloc(total_feat_tokens * 6144)?);
        let map_alloc = Allocation(g, g.alloc((end - first) * 4)?);
        let mut map = vec![-1i32; end - first];
        let mut feat_tok_off = 0usize;
        let mut hits = 0usize;
        let mut encoded = 0usize;
        for (img, positions) in needed {
            let digest = img.digest.context("unvalidated image")?;
            let n_toks = img.merged_tokens();
            let byte_len = n_toks * 6144;
            let dst = features.1.offset(feat_tok_off * 6144);
            if let Some(cached_bytes) = self.cache.get(digest, img.rows, img.cols) {
                g.copy_h2d(cached_bytes, dst)?;
                hits += 1;
            } else {
                let raw = img
                    .raw
                    .as_deref()
                    .context("missing patches for uncached image")?;
                self.load(g)?;
                self.encode(g, img.rows, img.cols, raw, dst)?;
                encoded += 1;
                if self.cache.can_store(byte_len) {
                    let mut host_bytes = vec![0u8; byte_len];
                    g.copy_d2h(dst, &mut host_bytes)?;
                    self.cache.insert(digest, img.rows, img.cols, host_bytes);
                }
            }
            for (tok_i, &p) in positions.iter().enumerate() {
                if p >= cached_pos {
                    map[p - first] = (feat_tok_off + tok_i) as i32;
                }
            }
            feat_tok_off += n_toks;
        }
        g.copy_h2d(
            &map.into_iter()
                .flat_map(i32::to_le_bytes)
                .collect::<Vec<_>>(),
            map_alloc.1,
        )?;
        Ok(Prepared {
            placement: Some(Placement {
                first,
                end,
                _features: features,
                _map: map_alloc,
            }),
            vision_s: t0.elapsed().as_secs_f64(),
            skipped,
            hits,
            encoded,
        })
    }

    fn encode(
        &self,
        g: &dyn GpuBackend,
        img_rows: usize,
        img_cols: usize,
        patches: &[u8],
        dst: P,
    ) -> Result<()> {
        let rows = img_rows * img_cols;
        let m = rows as u32;
        let w = img_cols as u32;
        let n = m * 2048;
        let pitch = rows * 2048 * 2;
        // Slots 0..8: residual, norm, three projections, rotated Q/K,
        // transposed V and the packed attention output. Reuse 2..7 for FFN.
        let scratch = Allocation(g, g.alloc(9 * pitch + 6 * rows * rows)?);
        let slot = |i: usize| scratch.1.offset(i * pitch);
        let wt = |key: &str| self.weights[key];
        let stream = g.default_stream();
        let mm = |x: P, weight: P, y: P, n, k| gemm(x.0, weight.0, y.0, m, n, k, stream);
        let norm = |x: P, key: &str, y: P| {
            launch(
                g,
                "rms_norm_vanilla",
                "rms_norm_vanilla",
                [m, 1, 1],
                1024,
                &[x, wt(key), y],
                &[2048, 1e-5f32.to_bits()],
            )
        };
        let op = |name: &str, blocks, ptrs: &[P], dims: &[u32]| {
            launch(g, VIT, name, [blocks, 1, 1], 256, ptrs, dims)
        };
        g.copy_h2d(patches, slot(0))?;
        mm(slot(0), wt("vision_encoder.patch_conv"), slot(1), 2048, 588)?;
        norm(slot(1), "vision_encoder.ln_pre", slot(0))?;
        let logits = slot(9);
        let probs = logits.offset(rows * rows * 4);
        for i in 0..30 {
            let layer = format!("vision_encoder.transformer.layers.{i}");
            let weight = |name: &str| wt(&format!("{layer}.{name}"));
            norm(slot(0), &format!("{layer}.attention_norm"), slot(1))?;
            for (j, p) in ["attention.wq", "attention.wk", "attention.wv"]
                .iter()
                .enumerate()
            {
                mm(slot(1), weight(p), slot(2 + j), 2048, 2048)?;
            }
            launch(
                g,
                VIT,
                "pixtral_split",
                [m, 16, 1],
                64,
                &[slot(2), slot(3), slot(4), slot(5), slot(6), slot(7)],
                &[m, w],
            )?;
            for h in 0..16 {
                let head = |idx| slot(idx).offset(h * rows * 256).0;
                scores(head(5), head(6), logits.0, m, m, 128, stream)?;
                op("vit_softmax_rows", m, &[logits, probs], &[m, 128])?;
                gemm(probs.0, head(7), slot(2).0, m, 128, m, stream)?;
                op(
                    "vit_scatter_head",
                    (m * 128).div_ceil(256),
                    &[slot(2), slot(8).offset(h * 256)],
                    &[m, 128, 2048],
                )?;
            }
            mm(slot(8), weight("attention.wo"), slot(1), 2048, 2048)?;
            op("vision_add_inplace", n / 256, &[slot(0), slot(1)], &[n])?;
            norm(slot(0), &format!("{layer}.ffn_norm"), slot(1))?;
            mm(slot(1), weight("feed_forward.w1"), slot(2), 6144, 2048)?;
            mm(slot(1), weight("feed_forward.w3"), slot(5), 6144, 2048)?;
            op("pixtral_gate", 3 * n / 256, &[slot(2), slot(5)], &[])?;
            mm(slot(5), weight("feed_forward.w2"), slot(1), 2048, 6144)?;
            op("vision_add_inplace", n / 256, &[slot(0), slot(1)], &[n])?;
        }
        norm(slot(0), "pre_mm_projector_norm", slot(1))?;
        op("pixtral_merge", m / 4, &[slot(1), slot(2)], &[w])?;
        gemm(
            slot(2).0,
            wt("patch_merger.merging_layer").0,
            slot(1).0,
            m / 4,
            2048,
            8192,
            stream,
        )?;
        gemm(
            slot(1).0,
            wt("vision_language_adapter.w_in").0,
            slot(2).0,
            m / 4,
            3072,
            2048,
            stream,
        )?;
        op("vision_gelu", m * 3, &[slot(2)], &[m * 768])?;
        gemm(
            slot(2).0,
            wt("vision_language_adapter.w_out").0,
            dst.0,
            m / 4,
            3072,
            3072,
            stream,
        )?;
        g.synchronize(stream)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mk_img(rows: usize, cols: usize, fill: u8) -> Image {
        let mut raw = vec![fill; rows * cols * 588 * 2];
        // Keep every BF16 value finite (clear exponent MSB).
        for chunk in raw.chunks_exact_mut(2) {
            chunk[1] &= 0x3f;
        }
        let mut hex = String::with_capacity(raw.len() * 2);
        const H: &[u8; 16] = b"0123456789abcdef";
        for b in raw {
            hex.push(H[(b >> 4) as usize] as char);
            hex.push(H[(b & 0xf) as usize] as char);
        }
        Image {
            rows,
            cols,
            patches: Some(hex),
            patches_b64: None,
            hash: None,
            digest: None,
            raw: None,
        }
    }

    #[test]
    fn validates_patch_geometry_and_separators() {
        let mut imgs = [mk_img(4, 2, 0)];
        imgs[0].validate_and_decode().unwrap();
        let layout = analyze_layout(&[1, 10, 12, 10, 13, 5], &imgs).unwrap();
        assert_eq!(layout.per_image, vec![vec![1, 3]]);
        for bad in [
            &[10, 13, 10, 13][..],
            &[10, 12, 7, 10, 13],
            &[10, 12, 10],
            &[10, 12, 10, 13, 10],
        ] {
            assert!(analyze_layout(bad, &imgs).is_err());
        }
        imgs[0].cols = usize::MAX;
        assert!(analyze_layout(&[10], &imgs).is_err());
    }

    #[test]
    fn supports_up_to_64_images_and_distinct_cache_keys() {
        let mut imgs: Vec<Image> = (0..MAX_IMAGES).map(|i| mk_img(2, 2, i as u8)).collect();
        let mut ids = vec![1u32];
        for img in &mut imgs {
            img.validate_and_decode().unwrap();
            ids.extend([10, 13, 42]);
        }
        let layout = analyze_layout(&ids, &imgs).unwrap();
        assert_eq!(layout.per_image.len(), MAX_IMAGES);
        let key_a = cache_key(&ids, &imgs).unwrap();
        assert_eq!(key_a.len(), ids.len());
        // Changing one image's pixels alters only that image's cache-key token.
        let mut imgs_b: Vec<Image> = (0..MAX_IMAGES)
            .map(|i| mk_img(2, 2, if i == 5 { 0x2a } else { i as u8 }))
            .collect();
        for img in &mut imgs_b {
            img.validate_and_decode().unwrap();
        }
        let key_b = cache_key(&ids, &imgs_b).unwrap();
        let pos5 = layout.per_image[5][0];
        assert_eq!(key_a[..pos5], key_b[..pos5]);
        assert_ne!(key_a[pos5], key_b[pos5]);
        assert_eq!(key_a[pos5 + 1..], key_b[pos5 + 1..]);

        // Reject 65 images.
        imgs.push(mk_img(2, 2, 0));
        ids.extend([10, 13]);
        assert!(analyze_layout(&ids, &imgs).is_err());
    }

    #[test]
    fn splice_window_clips_prefix_and_suffix() {
        let mk = |pos_start, tok0, len| Splice {
            features: P::NULL,
            map: P::NULL,
            first: 250,
            end: 450,
            pos_start,
            tok0,
            len,
        };
        assert_eq!(mk(100, 200, 500).window(), Some((350, 0, 200)));
        assert_eq!(mk(300, 50, 100).window(), Some((50, 50, 100)));
        assert_eq!(mk(400, 0, 200).window(), Some((0, 150, 50)));
        assert_eq!(mk(0, 0, 250).window(), None);
        assert_eq!(mk(450, 0, 100).window(), None);
    }

    #[test]
    fn feature_cache_lru_pins_and_delta_invariant() {
        let mut fc = FeatureCache::new(100);
        let d1 = [1u8; 32];
        let d2 = [2u8; 32];
        let d3 = [3u8; 32];
        fc.insert(d1, 2, 2, vec![0; 60]);
        assert!(fc.contains(d1, 2, 2));
        assert!(!fc.contains(d1, 4, 2));
        let (a, e) = fc.take_delta();
        assert_eq!(a, vec![format_digest_hex(&d1)]);
        assert!(e.is_empty());

        // Pin d1: inserting d2 (60B) cannot evict d1, so d2 is skipped.
        fc.pin(d1);
        fc.insert(d2, 2, 2, vec![0; 60]);
        assert!(fc.contains(d1, 2, 2));
        assert!(!fc.contains(d2, 2, 2));
        fc.unpin(d1);

        // Now d2 evicts d1 cleanly.
        fc.insert(d2, 2, 2, vec![0; 60]);
        assert!(!fc.contains(d1, 2, 2));
        assert!(fc.contains(d2, 2, 2));
        let (a, e) = fc.take_delta();
        assert_eq!(a, vec![format_digest_hex(&d2)]);
        assert_eq!(e, vec![format_digest_hex(&d1)]);

        // Insert d3 (evicts d2) and immediately re-insert d2 (evicts d3) before take_delta:
        // net delta must be empty!
        fc.insert(d3, 2, 2, vec![0; 60]);
        fc.insert(d2, 2, 2, vec![0; 60]);
        let (a, e) = fc.take_delta();
        assert!(a.is_empty() && e.is_empty());
        assert!(fc.contains(d2, 2, 2));
    }

    #[test]
    #[ignore = "requires idle SM121"]
    fn device_patch_merge_and_placement() -> Result<()> {
        use super::super::tests::{bf, put};
        use half::bf16;
        let g = backend()?;
        // A rectangular grid exposes any swap of dy, dx or the channel axis.
        let src: Vec<_> = (0..8 * 2048)
            .map(|i| (i / 2048 * 16 + i % 13) as f32)
            .collect();
        let x = bf(&g, &src)?;
        let y = g.alloc(src.len() * 2)?;
        launch(&g, VIT, "pixtral_merge", [2, 1, 1], 256, &[x, y], &[4])?;
        let mut data = vec![0; src.len() * 2];
        g.copy_d2h(y, &mut data)?;
        let read = |d: &[u8], i: usize| bf16::from_le_bytes([d[2 * i], d[2 * i + 1]]).to_f32();
        for i in 0..src.len() {
            let patch = (i / 8192) * 2 + (i % 4) / 2 * 4 + i % 2;
            assert_eq!(read(&data, i), src[patch * 2048 + i % 8192 / 4]);
        }
        // Map spans [first=1, end=4) -> map[0]=1 (pos 1), map[1]=-1 (pos 2), map[2]=0 (pos 3).
        let map = put(
            &g,
            &[1i32, -1, 0]
                .into_iter()
                .flat_map(i32::to_le_bytes)
                .collect::<Vec<_>>(),
        )?;
        let placement = Placement {
            _features: Allocation(&g, x),
            _map: Allocation(&g, map),
            first: 1,
            end: 4,
        };
        // Packed batch of 5 rows: tok0=1 holds prompt positions [0..4), so image positions
        // [1..4) land at output rows [2..5) while rows 0 and 1 stay zero.
        let out = g.alloc(5 * 3 * 6144)?;
        g.memset(out, 0, 5 * 3 * 6144)?;
        placement.splice(0, 1, 4).unwrap().insert(&g, out)?;
        data.resize(5 * 3 * 6144, 0);
        g.copy_d2h(out, &mut data)?;
        for row in 0..5 {
            for j in 0..3 * 3072 {
                let want = match row {
                    2 => src[3072 + j % 3072],
                    4 => src[j % 3072],
                    _ => 0.,
                };
                assert_eq!(read(&data, row * 3 * 3072 + j), want);
            }
        }
        let _ = g.free(y);
        let _ = g.free(out);
        Ok(())
    }
}
