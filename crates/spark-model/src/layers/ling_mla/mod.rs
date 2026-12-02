// SPDX-License-Identifier: AGPL-3.0-only

//! Native causal MLA for Ling 3.2 air.
//!
//! Ling's full-attention layers are the direct (q_lora-free) Bailing MLA:
//! q_proj, kv_a_proj_with_mqa + RMSNorm, kv_b_proj, interleaved RoPE,
//! a paged latent cache, a head-wise sigmoid gate, and the checkpoint's dense
//! output projection. Each BF16 cache row stores the 512-channel latent and
//! one shared 64-channel RoPE tail; decode attends it in absorbed form and
//! prompts expand it into per-head keys and values (`ling_mla_latent.cu`).

use anyhow::{Result, ensure};
use spark_runtime::gpu::{DevicePtr, GpuBackend, KernelHandle};
use spark_runtime::kernel_args::KernelLaunch;
use spark_runtime::kv_cache::{KvCacheDtype, PagedKvCache};
use spark_runtime::weights::{WeightDtype, WeightStore};

use crate::layer::AttnMetadataDev;
use crate::layers::ling_projection::{LingProjection, LingProjectionScratch};
use crate::layers::ops;
use crate::weight_map::{DenseWeight, QuantizedWeight, quantize_to_nvfp4};

/// Current Ling 3.2 air MLA geometry.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LingMlaConfig {
    pub hidden_size: usize,
    pub num_heads: usize,
    pub kv_lora_rank: usize,
    pub qk_nope_head_dim: usize,
    pub qk_rope_head_dim: usize,
    pub v_head_dim: usize,
    pub rope_theta: f32,
    pub rms_eps: f32,
}

impl Default for LingMlaConfig {
    fn default() -> Self {
        Self {
            hidden_size: 2560,
            num_heads: 32,
            kv_lora_rank: 512,
            qk_nope_head_dim: 128,
            qk_rope_head_dim: 64,
            v_head_dim: 128,
            rope_theta: 6_000_000.0,
            rms_eps: 1e-6,
        }
    }
}

impl LingMlaConfig {
    pub fn qk_head_dim(self) -> usize {
        self.qk_nope_head_dim + self.qk_rope_head_dim
    }

    pub fn q_proj_rows(self) -> usize {
        self.num_heads * self.qk_head_dim()
    }

    pub fn kv_b_rows(self) -> usize {
        self.num_heads * (self.qk_nope_head_dim + self.v_head_dim)
    }

    pub fn validate(self) -> Result<()> {
        ensure!(self.hidden_size > 0, "Ling MLA hidden size is zero");
        // The latent kernels (ling_mla_latent.cu) are built for this geometry.
        ensure!(
            (
                self.num_heads,
                self.kv_lora_rank,
                self.qk_nope_head_dim,
                self.qk_rope_head_dim,
                self.v_head_dim
            ) == (32, 512, 128, 64, 128),
            "Ling MLA latent kernels need 32 heads, rank 512, NoPE 128, RoPE 64 and V 128; got {self:?}"
        );
        ensure!(
            self.rope_theta.is_finite() && self.rope_theta > 0.0,
            "invalid Ling MLA RoPE theta"
        );
        ensure!(
            self.rms_eps.is_finite() && self.rms_eps > 0.0,
            "invalid Ling MLA RMS epsilon"
        );
        Ok(())
    }
}

/// Tensors required by one Ling MLA layer. Prefix is normally
/// model.layers.{layer}.attention.
pub struct LingMlaWeights {
    pub q_proj: LingProjection,
    pub kv_a_proj_with_mqa: LingProjection,
    pub kv_a_layernorm: DenseWeight,
    pub kv_b_proj: LingProjection,
    pub g_proj: LingProjection,
    /// The checkpoint calls this projection dense, not o_proj.
    pub dense: LingProjection,
    /// kv_b_proj as BF16 `[heads * 256, 512]`: the absorbed query and value
    /// sides of the latent cache.
    pub kv_b_bf16: DevicePtr,
    /// The key half of `kv_b_bf16` transposed to `[heads * 512, 128]`, so each
    /// absorbed query row is one contiguous read (`ling_kb_transpose`).
    pub kb_t: DevicePtr,
    /// Under NVFP4 decode precision (`ATLAS_LING_NVFP4_DECODE=1`), the key half
    /// (as `kb_t`) and the value half `[heads * 128, 512]` as NVFP4; `kb_t` is
    /// then released. Against vLLM on the same weights the decode-path
    /// distributions match BF16 absorption and 0.1.0 within error.
    pub absorb_nvfp4: Option<(QuantizedWeight, QuantizedWeight)>,
    /// Device table [qk_rope_head_dim / 2] for the interleaved RoPE kernel.
    pub rope_inv_freq: DevicePtr,
}

impl LingMlaWeights {
    pub fn load(
        gpu: &dyn GpuBackend,
        store: &WeightStore,
        prefix: &str,
        config: LingMlaConfig,
        rope_inv_freq: DevicePtr,
    ) -> Result<Self> {
        config.validate()?;
        let h = config.hidden_size;
        let q = config.q_proj_rows();
        let kv_a = config.kv_lora_rank + config.qk_rope_head_dim;
        let kv_b = config.kv_b_rows();
        let norm = store.get(&format!("{prefix}.kv_a_layernorm.weight"))?;
        ensure!(
            norm.shape == [config.kv_lora_rank],
            "{prefix}.kv_a_layernorm.weight has shape {:?}; expected [{}]",
            norm.shape,
            config.kv_lora_rank
        );
        ensure!(
            norm.dtype == WeightDtype::BF16,
            "{prefix}.kv_a_layernorm.weight must be BF16"
        );
        let kv_b_proj = LingProjection::load(
            gpu,
            store,
            &format!("{prefix}.kv_b_proj"),
            kv_b,
            config.kv_lora_rank,
        )?;
        let kv_b_bf16 = kv_b_proj.bf16_weight(gpu, store, &format!("{prefix}.kv_b_proj"))?;
        let kb_t =
            gpu.alloc(config.num_heads * config.kv_lora_rank * config.qk_nope_head_dim * 2)?;
        KernelLaunch::new(gpu, gpu.kernel("ling_mla_latent", "ling_kb_transpose")?)
            .grid([(config.num_heads * config.kv_lora_rank / 256) as u32, 1, 1])
            .block([256, 1, 1])
            .arg_ptr(kv_b_bf16)
            .arg_ptr(kb_t)
            .launch(gpu.default_stream())?;
        let (kb_t, absorb_nvfp4) = if std::env::var("ATLAS_LING_NVFP4_DECODE").as_deref() == Ok("1")
        {
            let packed = absorb_nvfp4(gpu, kv_b_bf16, kb_t)?;
            gpu.free(kb_t)?;
            (DevicePtr::NULL, Some(packed))
        } else {
            (kb_t, None)
        };
        Ok(Self {
            q_proj: LingProjection::load(gpu, store, &format!("{prefix}.q_proj"), q, h)?,
            kv_a_proj_with_mqa: LingProjection::load(
                gpu,
                store,
                &format!("{prefix}.kv_a_proj_with_mqa"),
                kv_a,
                h,
            )?,
            kv_a_layernorm: DenseWeight { weight: norm.ptr },
            kv_b_proj,
            kv_b_bf16,
            kb_t,
            absorb_nvfp4,
            g_proj: LingProjection::load(
                gpu,
                store,
                &format!("{prefix}.g_proj"),
                config.num_heads,
                h,
            )?,
            dense: LingProjection::load(
                gpu,
                store,
                &format!("{prefix}.dense"),
                h,
                config.num_heads * config.v_head_dim,
            )?,
            rope_inv_freq,
        })
    }
}

/// The NVFP4 copies of kv_b_proj's two halves the absorbed decode reads under
/// NVFP4 decode precision, quantized like every Ling NVFP4 decode projection.
fn absorb_nvfp4(
    gpu: &dyn GpuBackend,
    kv_b: DevicePtr,
    key: DevicePtr,
) -> Result<(QuantizedWeight, QuantizedWeight)> {
    let (heads, latent, half) = (32usize, 512usize, 128usize);
    let stream = gpu.default_stream();
    let absmax = gpu.kernel("quantize_nvfp4", "nvfp4_global_absmax")?;
    let quantize = gpu.kernel("quantize_nvfp4", "quantize_bf16_to_nvfp4")?;
    let value = gpu.alloc(heads * half * latent * 2)?;
    gpu.copy_d2d_2d_async(
        kv_b.offset(half * latent * 2),
        2 * half * latent * 2,
        value,
        half * latent * 2,
        half * latent * 2,
        heads,
        stream,
    )?;
    let pack = |weight, rows, cols| {
        quantize_to_nvfp4(
            &DenseWeight { weight },
            rows,
            cols,
            gpu,
            absmax,
            quantize,
            stream,
        )
    };
    let packed = (
        pack(key, heads * latent, half)?,
        pack(value, heads * half, latent)?,
    );
    gpu.synchronize(stream)?;
    gpu.free(value)?;
    Ok(packed)
}

/// Maximum rows per MLA projection tile. Decode uses the first row.
pub(super) const MLA_TILE_ROWS: usize = 128;
/// Query rows a prompt tile attends at once: a whole prefill chunk, so each
/// chunk expands its prefix from the latent once per layer.
const MLA_PROMPT_TILE_ROWS: usize = 8192;
/// Rows a projection GEMM covers inside a prompt tile at most, and kv_b_proj's
/// latent expansion pieces. The GEMM's rounding follows its row count.
const PROJECTION_ROWS: usize = 2048;

/// Width of one cached token: the normalized latent then the rotated RoPE key
/// shared by every head (`ling_mla_latent.cu`). V aliases K in the pool.
pub(crate) const LATENT_ROW: usize = 512 + 64;
/// Rows one absorbed decode launch attends (its split buffers' height).
const DECODE_ROWS: usize = 32;
/// Key splits per decode row (`DEC_SPLITS` in the kernel).
const DECODE_SPLITS: usize = 64;
/// `DEC_BUFS` in the kernel: AMD's 64 KB of LDS a workgroup holds one key
/// tile, not two.
const DECODE_BUFS: u32 = if cfg!(atlas_hip) { 1 } else { 2 };
/// `LING_DECODE_SMEM`: DECODE_BUFS 32-key tiles at a 584-value stride, two
/// score halves, P and per-head softmax state.
const DECODE_SMEM: u32 = DECODE_BUFS * 32 * 584 * 2 + 2 * 32 * 32 * 4 + 32 * 40 * 2 + 3 * 32 * 4;
/// Keys a prompt tile rebuilds from the latent before attending them. The
/// last tile also holds the prompt's own rows, up to MLA_PROMPT_TILE_ROWS.
const PROMPT_KEY_TILE: usize = 8192;
/// Expanded per-token row width ling_mla_prefill reads: 32 x 128 NoPE
/// channels and the RoPE tail.
const EXPANDED_ROW: usize = 32 * 128 + 64;

/// Scratch layout for a projection tile. All pointers are BF16 except
/// projection activation/scales, whose sizes are described by the nested
/// LingProjectionScratch. The caller owns and reuses this storage.
#[derive(Clone, Copy)]
pub struct LingMlaScratch {
    pub projection: LingProjectionScratch,
    pub q_full: DevicePtr,
    pub kv_a: DevicePtr,
    pub kv_norm: DevicePtr,
    pub q_rope: DevicePtr,
    pub k_rope: DevicePtr,
    pub attn_compact: DevicePtr,
    pub attn_gated: DevicePtr,
    pub gate: DevicePtr,
    pub latent: LingLatentScratch,
    /// Rows each q/kv_a/gate/dense GEMM covers (`LingProjection::forward_pieces`).
    pub projection_rows: u32,
}

impl LingMlaScratch {
    /// Borrow the routed-expert output arena while attention is running.
    /// FFN starts after all MLA tiles on the same stream have finished.
    pub(super) fn prompt_tile(
        self,
        config: LingMlaConfig,
        arena: DevicePtr,
        bytes: usize,
        tokens: usize,
    ) -> (Self, usize) {
        let compact = config.num_heads * config.v_head_dim;
        let widths = [
            config.q_proj_rows(),
            config.kv_lora_rank + config.qk_rope_head_dim,
            config.kv_lora_rank,
            config.num_heads * config.qk_rope_head_dim,
            config.qk_rope_head_dim,
            compact,
            compact,
            config.num_heads,
        ];
        let row_bytes = 2 * widths.iter().sum::<usize>();
        // Projections keep the 2048-row tiling (the whole prompt, rounded down
        // to 128 rows, below that) that the attention tiles had before they
        // grew to a chunk: a GEMM rounds by its row count, so every row keeps
        // its bytes. Attention tiles are whole multiples of that piece.
        let piece = tokens.min(PROJECTION_ROWS) / MLA_TILE_ROWS * MLA_TILE_ROWS;
        let capacity = (bytes / row_bytes).min(MLA_PROMPT_TILE_ROWS);
        if piece <= MLA_TILE_ROWS || capacity < piece || arena.is_null() {
            return (self, MLA_TILE_ROWS);
        }
        let rows = if piece < PROJECTION_ROWS {
            piece
        } else {
            capacity / piece * piece
        };
        let mut offset = 0;
        let [
            q_full,
            kv_a,
            kv_norm,
            q_rope,
            k_rope,
            attn_compact,
            attn_gated,
            gate,
        ] = widths.map(|width| {
            let ptr = arena.offset(offset);
            offset += 2 * rows * width;
            ptr
        });
        (
            Self {
                q_full,
                kv_a,
                kv_norm,
                q_rope,
                k_rope,
                attn_compact,
                attn_gated,
                gate,
                projection_rows: piece as u32,
                ..self
            },
            rows,
        )
    }
}

/// Buffers every Ling MLA layer (and the native predictor's) shares on the
/// one model stream: absorbed decode and prompt-tile expansion.
#[derive(Clone, Copy)]
pub struct LingLatentScratch {
    q_abs: DevicePtr,
    latent_out: DevicePtr,
    part_o: DevicePtr,
    part_ml: DevicePtr,
    gather_latent: DevicePtr,
    gather_rope: DevicePtr,
    expand_kv_b: DevicePtr,
    k_rows: DevicePtr,
    v_rows: DevicePtr,
    tile_o: DevicePtr,
    tile_ml: DevicePtr,
    acc_o: DevicePtr,
    acc_ml: DevicePtr,
}

static LATENT_SCRATCH: std::sync::OnceLock<LingLatentScratch> = std::sync::OnceLock::new();

impl LingLatentScratch {
    /// Allocate once per process; every later caller shares it.
    pub fn shared(gpu: &dyn GpuBackend) -> Result<Self> {
        if let Some(s) = LATENT_SCRATCH.get() {
            return Ok(*s);
        }
        let heads = 32;
        let keys = PROMPT_KEY_TILE + MLA_PROMPT_TILE_ROWS;
        let prompt = MLA_PROMPT_TILE_ROWS;
        let s = Self {
            q_abs: gpu.alloc(MLA_TILE_ROWS * heads * LATENT_ROW * 2)?,
            latent_out: gpu.alloc(MLA_TILE_ROWS * heads * 512 * 2)?,
            part_o: gpu.alloc(DECODE_ROWS * DECODE_SPLITS * heads * 512 * 4)?,
            part_ml: gpu.alloc(DECODE_ROWS * DECODE_SPLITS * heads * 2 * 4)?,
            gather_latent: gpu.alloc(PROJECTION_ROWS * 512 * 2)?,
            gather_rope: gpu.alloc(PROJECTION_ROWS * 64 * 2)?,
            expand_kv_b: gpu.alloc(PROJECTION_ROWS * heads * 256 * 2)?,
            k_rows: gpu.alloc(keys * EXPANDED_ROW * 2)?,
            v_rows: gpu.alloc(keys * EXPANDED_ROW * 2)?,
            tile_o: gpu.alloc(prompt * heads * 128 * 4)?,
            tile_ml: gpu.alloc(prompt * heads * 2 * 4)?,
            acc_o: gpu.alloc(prompt * heads * 128 * 4)?,
            acc_ml: gpu.alloc(prompt * heads * 2 * 4)?,
        };
        Ok(*LATENT_SCRATCH.get_or_init(|| s))
    }
}

#[cfg(test)]
mod tests {
    use super::LingMlaConfig;

    #[test]
    fn pinned_geometry_is_direct_headwise_mla() {
        let c = LingMlaConfig::default();
        assert_eq!(c.qk_head_dim(), 192);
        assert_eq!(c.q_proj_rows(), 32 * 192);
        assert_eq!(c.kv_b_rows(), 32 * (128 + 128));
        assert!(c.validate().is_ok());
    }
}

mod forward;
mod kernels;

pub use kernels::*;
