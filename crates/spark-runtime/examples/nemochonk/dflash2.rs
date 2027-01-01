// SPDX-License-Identifier: AGPL-3.0-only
//! Native DFlash2 5-layer block-diffusion speculative drafter for NemoChonk Nano.
//! Loads TensorFold/NemoChonk-Nano-95B-A7B-DFlash2 (`DFlash2DraftModel`, 81 BF16 tensors),
//! optionally quantizes body projections to tiled MSE-NVFP4 (~442 MiB -> ~2.0 ms/block),
//! and pairs with Atlas's `dflash2_conv` and `dflash2_candidate_selector_k32` kernels.

use super::*;
use memmap2::MmapOptions;
use safetensors::{Dtype, SafeTensors};
use std::collections::{BinaryHeap, HashMap};
use std::fs::File;
use std::io::Read;
use std::path::Path;

pub const DF2_LAYERS: usize = 5;
pub const DF2_TAPS: [usize; 5] = [0, 10, 19, 29, 39];
pub const DF2_BLOCK: usize = 16;
pub const DF2_BATCH_MAX: usize = 8;
pub const DF2_RANK: usize = 256;
pub const DF2_TOPK: usize = 32;
pub const DF2_MASK_ID: u32 = 999;
pub const DF2_MAX_CTX: usize = 4096;
pub const DF2_TAP_CAP: usize = 4096;
pub const DF2_CONV_TAPS: u32 = 4;
pub const DF2_CONV_GROUP: u32 = 16;
pub const DF2_CONV_NGROUPS: u32 = 3072 / 16; // 192

const DF2_MOD: &str = "dflash2_nano";
const DF2_CONV_MOD: &str = "dflash2_conv";
const DF2_SEL_MOD: &str = "dflash2_candidate_selector_k32";

#[derive(Clone, Copy)]
pub struct Nv4Linear {
    pub w_tiled: P,
    pub sf_tiled: P,
    pub scale2: f32,
    pub bf16: P, // non-null only if NANO_DF2_BF16=1
    pub n: u32,
    pub k: u32,
}

pub struct DFlash2Layer {
    pub input_layernorm: P,
    pub post_attention_layernorm: P,
    pub q_norm: P,
    pub k_norm: P,
    pub attn_conv_base: P, // [2, 4, 3072] BF16
    pub mlp_conv_base: P,  // [2, 4, 3072] BF16
    pub attn_conv_proj: Nv4Linear,
    pub mlp_conv_proj: Nv4Linear,
    pub q_proj: Nv4Linear,
    pub k_proj: Nv4Linear,
    pub v_proj: Nv4Linear,
    pub o_proj: Nv4Linear,
    pub gate_proj: Nv4Linear,
    pub up_proj: Nv4Linear,
    pub down_proj: Nv4Linear,
    pub apply_rope: bool,
    pub sliding_window: usize,
}

pub struct DFlash2 {
    pub fc: Nv4Linear,
    pub hidden_norm: P,
    pub norm: P,
    pub layers: Vec<DFlash2Layer>,
    pub sel_hidden_proj: P, // [256, 3072] BF16
    pub sel_pred_dev: P,    // [262144, 256] BF16
    pub sel_succ_dev: P,    // [262144, 256] BF16
    #[allow(dead_code)]
    pub sel_pred_host: Vec<half::bf16>,
    #[allow(dead_code)]
    pub sel_succ_host: Vec<half::bf16>,

    // Per-lane circular KV cache: [lanes, 5, DF2_MAX_CTX, 8, 128] BF16
    pub k_cache: P,
    pub v_cache: P,
    pub lane_ctx_len: Vec<usize>,
    pub lane_ctx_start: Vec<usize>,
    pub max_lanes: usize,

    // Scratch buffers
    pub tap_buf: P,        // [512, 5, 3072] BF16 (15 MiB)
    pub fc_out: P,         // [512, 3072] BF16
    pub ctx_k: P,          // [512, 1024] BF16
    pub ctx_v: P,          // [512, 1024] BF16
    pub block_x: P,        // [16, 3072] BF16
    pub block_norm: P,     // [16, 3072] BF16
    pub conv_delta: P,     // [16, 1536] BF16
    pub conv_out: P,       // [16, 3072] BF16
    pub q_buf: P,          // [16, 3072] BF16
    pub k_noise: P,        // [16, 1024] BF16
    pub v_noise: P,        // [16, 1024] BF16
    pub attn_out: P,       // [16, 3072] BF16
    pub attn_split_buf: P, // [16, 16, 4, 130] FP32 (532 KiB for Split-K=4 GQA8)
    pub o_out: P,          // [16, 3072] BF16
    pub mlp_gate: P,       // [16, 12288] BF16
    pub mlp_up: P,         // [16, 12288] BF16
    pub mlp_mid: P,        // [16, 12288] BF16
    pub mlp_out: P,        // [16, 3072] BF16
    pub logits_bf16: P,    // [16, 262144] BF16 (8 MiB)
    pub proj_hidden: P,    // [16, 256] BF16
    pub sel_scratch: [P; 2], // 2 x 74 KiB zeroed (separate row_ticket layout for gh=8 vs gh=16)
    pub sel_out_buf: P,    // contiguous [sel_lists (4 KiB), proj_hidden (8 KiB)] for 1 D2H
    pub sel_lists: P,      // [2 * 16 * 32] u32/f32 = 4 KiB
    pub ctx_args_dev: P,   // 16 B: [anchor_tok, ctx_len, ctx_start_swa, ctx_start_full]
    pub anchor_dev: P,     // alias of ctx_args_dev[0]
    pub out_tokens_dev: P, // 64 B
    pub spec_buf: P,       // 6592 B payload for spec_sample / tree_sample
    pub shortlist_q: P,    // AffQ4-b64 packed ASCII/UTF-8 shortlist draft head
    pub shortlist_meta: P, // [shortlist_n/16, 48, 16] half2
    pub shortlist_map: P,  // [shortlist_n] u32 -> full 262K vocab ID
    pub shortlist_n: u32,
    pub fwd_graphs: std::cell::RefCell<Vec<[Option<GraphHandle>; 2]>>,

    // Batched multi-lane DFlash2 (n = 2..=8) buffers & graphs
    pub batch_proj_hidden: P,     // [32, 256] BF16
    pub batch_sel_lists: P,       // [8, 2 * 8 * 32] u32/f32
    pub batch_args_dev: P,        // [8, 5] u32: [anchor, ctx_len, swa_start, full_start, slot]
    pub batch_out_tokens_dev: P,  // [8, 16] u32
    pub ingest_map_dev: P,        // 64 u32 src_rows + 128 u32 slot_pos_pairs = 768 B
    pub batch_sel_scratch: std::cell::RefCell<HashMap<u32, Vec<P>>>,
    pub batch_fwd_graphs: std::cell::RefCell<HashMap<(usize, usize, u64), GraphHandle>>,
    pub sel_scratch_bytes: usize,

    pub tap_mode: u32,
    pub tap_blocks: [usize; 5],
    pub hq: u32,
    pub hkv: u32,
    pub mlp_inter: u32,
    pub conv_taps: u32,
    pub is_causal: bool,
    pub max_ctx: usize,
    pub swa_window: usize,
    pub draft_vocab: u32,
    pub df2_k: usize,
    pub tree_rows: usize,
    pub tree_tau: f64,
    pub tree_tau_sample: f64,
    pub adapt_tree: bool,
    pub batch_blk: usize,
    pub batch_max_lanes: usize,
    pub use_graph: bool,
    pub use_bf16: bool,
    pub use_wht: bool,
}

fn quantize_df2_linear(
    gpu: &dyn GpuBackend,
    raw: &[u8],
    n: usize,
    k: usize,
    use_bf16: bool,
    use_wht: bool,
) -> Result<Nv4Linear> {
    let bf_dev = gpu.alloc(n * k * 2)?;
    gpu.copy_h2d(raw, bf_dev)?;
    if use_bf16 {
        return Ok(Nv4Linear {
            w_tiled: P::NULL,
            sf_tiled: P::NULL,
            scale2: 1.0,
            bf16: bf_dev,
            n: n as u32,
            k: k as u32,
        });
    }
    let inner = k / 16;
    let packed = gpu.alloc(n * k / 2)?;
    let sf = gpu.alloc(n * inner)?;
    let norm_buf = gpu.alloc(n * 8)?;
    let q_kern = if use_wht {
        "nano_quant_nvfp4_mse_wht"
    } else {
        "nano_quant_nvfp4_mse"
    };
    KernelLaunch::new(gpu, gpu.kernel("nano_w4", q_kern)?)
        .grid([n as u32, 1, 1])
        .block([256, 1, 1])
        .arg_ptr(bf_dev)
        .arg_ptr(packed)
        .arg_ptr(sf)
        .arg_ptr(norm_buf)
        .arg_f32(1. / 256.)
        .arg_u32(n as u32)
        .arg_u32(k as u32)
        .launch(gpu.default_stream())?;
    let (wt, st) = (gpu.alloc(n * k / 2)?, gpu.alloc(n * inner)?);
    let total = (n / 16) * (k / 128) * 32;
    launch(
        gpu,
        "nano_w4",
        "nano_w4a16_tile16",
        [total.div_ceil(256) as u32, 1, 1],
        256,
        &[packed, sf, wt, st],
        &[n as u32, k as u32],
    )?;
    gpu.synchronize(gpu.default_stream())?;
    let mut norm_bytes = vec![0u8; n * 8];
    gpu.copy_d2h(norm_buf, &mut norm_bytes)?;
    let (mut orig_ss, mut quant_ss) = (0.0f64, 0.0f64);
    for row in norm_bytes.chunks_exact(8) {
        orig_ss += f32::from_le_bytes(row[0..4].try_into().unwrap()) as f64;
        quant_ss += f32::from_le_bytes(row[4..8].try_into().unwrap()) as f64;
    }
    let comp = if orig_ss > 0. && quant_ss > 0. {
        (orig_ss / quant_ss).sqrt() as f32
    } else {
        1.0
    };
    gpu.free(norm_buf)?;
    gpu.free(packed)?;
    gpu.free(sf)?;
    gpu.free(bf_dev)?;
    Ok(Nv4Linear {
        w_tiled: wt,
        sf_tiled: st,
        scale2: (1. / 256.) * comp,
        bf16: P::NULL,
        n: n as u32,
        k: k as u32,
    })
}

/// Build a prioritized `target_n`-token Tekken shortlist (special tokens + ASCII by BPE rank +
/// Latin/punctuation by rank + remaining tokens) so a 64K or 128K AffQ4 draft head covers
/// ~99.9%-100% of English/code/SQL/JSON tokens instead of truncating at raw vocab ID.
fn build_tekken_shortlist(model_dir: &Path, target_n: usize) -> Option<Vec<u32>> {
    let raw = std::fs::read_to_string(model_dir.join("tekken.json")).ok()?;
    let tj: serde_json::Value = serde_json::from_str(&raw).ok()?;
    let sp_n = tj["config"]["default_num_special_tokens"].as_u64()? as u32;
    let vocab = tj["vocab"].as_array()?;

    let mut out = Vec::with_capacity(target_n);
    for id in 0..sp_n {
        if out.len() < target_n {
            out.push(id);
        }
    }
    let mut latin = Vec::new();
    let mut rest = Vec::new();
    for item in vocab {
        let Some(rank) = item["rank"].as_u64() else {
            continue;
        };
        let tid = rank as u32 + sp_n;
        if tid >= VOCAB {
            continue;
        }
        let s = item["token_str"].as_str().unwrap_or("");
        if !s.is_empty() && s.is_ascii() {
            if out.len() < target_n {
                out.push(tid);
            }
        } else if !s.is_empty()
            && s.chars()
                .all(|c| (c as u32) < 0x0250 || (0x2000..=0x26FF).contains(&(c as u32)))
        {
            latin.push(tid);
        } else {
            rest.push(tid);
        }
    }
    for tid in latin.into_iter().chain(rest) {
        if out.len() >= target_n {
            break;
        }
        out.push(tid);
    }
    if out.len() == target_n {
        Some(out)
    } else {
        None
    }
}

impl DFlash2 {
    pub fn load(
        gpu: &dyn GpuBackend,
        dir: &Path,
        model_dir: &Path,
        output_w: P,
        max_lanes: usize,
    ) -> Result<Self> {
        let use_bf16 = std::env::var("NANO_DF2_BF16").as_deref() == Ok("1");
        let cfg: Option<serde_json::Value> = File::open(dir.join("config.json"))
            .ok()
            .and_then(|f| serde_json::from_reader(f).ok());
        let hq = cfg
            .as_ref()
            .and_then(|c| c["num_attention_heads"].as_u64())
            .unwrap_or(24) as u32;
        let hkv = cfg
            .as_ref()
            .and_then(|c| c["num_key_value_heads"].as_u64())
            .unwrap_or(8) as u32;
        let mlp_inter = cfg
            .as_ref()
            .and_then(|c| c["intermediate_size"].as_u64())
            .unwrap_or(12288) as u32;
        let is_causal = cfg
            .as_ref()
            .and_then(|c| c["is_causal"].as_bool())
            .unwrap_or(false);
        let swa_window = cfg
            .as_ref()
            .and_then(|c| c["sliding_window"].as_u64())
            .unwrap_or(4096) as usize;
        let max_window_layers = cfg
            .as_ref()
            .and_then(|c| c["max_window_layers"].as_u64())
            .unwrap_or(4) as usize;
        let conv_taps = cfg
            .as_ref()
            .and_then(|c| c["dflash_config"]["conv_kernel_size"].as_u64())
            .unwrap_or(DF2_CONV_TAPS as u64) as u32;
        let cfg_tap_mode = cfg
            .as_ref()
            .and_then(|c| c["dflash_config"]["tap_mode"].as_str())
            .unwrap_or("");
        let default_tap_mode: u32 = if cfg_tap_mode == "readout" { 5 } else { 7 };
        let tap_blocks: [usize; 5] = cfg
            .as_ref()
            .and_then(|c| c["dflash_config"]["target_layer_ids"].as_array())
            .and_then(|arr| {
                if arr.len() != 5 {
                    return None;
                }
                let ids: Vec<usize> = arr.iter().filter_map(|v| v.as_u64().map(|x| x as usize)).collect();
                if ids == [5, 21, 39, 57, 72] {
                    Some([2, 11, 21, 31, 39])
                } else if ids.len() == 5 && ids.iter().all(|&x| x < 40) {
                    Some([ids[0], ids[1], ids[2], ids[3], ids[4]])
                } else {
                    None
                }
            })
            .unwrap_or(DF2_TAPS);
        let no_rope_layers: Vec<usize> = cfg
            .as_ref()
            .and_then(|c| c["no_rope_layers"].as_array())
            .map(|arr| arr.iter().filter_map(|v| v.as_u64().map(|x| x as usize)).collect())
            .unwrap_or_else(|| if max_window_layers >= DF2_LAYERS { vec![] } else { vec![4] });
        let max_ctx = if max_window_layers >= DF2_LAYERS {
            swa_window
        } else {
            DF2_MAX_CTX
        };
        ensure!(
            (hq == 24 && hkv == 8 && !is_causal) || hq == hkv * 8,
            "unsupported DFlash2 GQA geometry hq={hq} hkv={hkv} is_causal={is_causal}"
        );
        let q_dim = (hq as usize) * 128;
        let kv_dim = (hkv as usize) * 128;
        let conv_proj_dim = 2 * (conv_taps as usize) * (DF2_CONV_NGROUPS as usize);
        let tap_mode: u32 = std::env::var("NANO_DF2_TAP_MODE")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(default_tap_mode);
        let draft_vocab: u32 = std::env::var("NANO_DF2_VOCAB")
            .ok()
            .and_then(|v| v.parse().ok())
            .filter(|&v| matches!(v, 32768 | 65536 | 131072 | 196608 | 262144))
            .unwrap_or(131072);
        let df2_k: usize = std::env::var("NANO_DF2_K")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(5)
            .clamp(1, 15);
        let tree_rows: usize = std::env::var("NANO_DF2_TREE")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(6);
        let tree_tau_env = std::env::var("NANO_DF2_TREE_TAU")
            .ok()
            .and_then(|v| v.parse::<f64>().ok());
        let tree_tau: f64 = tree_tau_env.unwrap_or(1.3);
        let tree_tau_sample: f64 = tree_tau_env.unwrap_or(1.55);
        let adapt_tree = std::env::var("NANO_DF2_ADAPT").as_deref() != Ok("0");
        let batch_blk: usize = std::env::var("NANO_DF2_BATCH_BLK")
            .ok()
            .and_then(|v| v.parse().ok())
            .filter(|&v| v == 8 || v == 16)
            .unwrap_or(DF2_BLOCK);
        let batch_max_lanes: usize = std::env::var("NANO_DF2_BATCH_MAX")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(0)
            .min(DF2_BATCH_MAX);
        let use_graph = std::env::var("NANO_DF2_GRAPH").as_deref() != Ok("0");
        let use_wht = !use_bf16 && std::env::var("NANO_NV4_WHT").as_deref() == Ok("1");

        let file = File::open(dir.join("model.safetensors"))
            .with_context(|| format!("open DFlash2 safetensors in {}", dir.display()))?;
        // SAFETY: read-only immutable checkpoint file.
        let map = unsafe { MmapOptions::new().map(&file)? };
        let st = SafeTensors::deserialize(&map)?;

        let get_raw = |name: &str, expected_shape: &[usize]| -> Result<&[u8]> {
            let t = st.tensor(name).with_context(|| format!("missing DFlash2 tensor {name}"))?;
            ensure!(t.dtype() == Dtype::BF16, "{name}: expected BF16");
            ensure!(t.shape() == expected_shape, "{name}: shape {:?} != {:?}", t.shape(), expected_shape);
            Ok(t.data())
        };
        let upload_bf16 = |name: &str, shape: &[usize]| -> Result<P> {
            let raw = get_raw(name, shape)?;
            let p = gpu.alloc(raw.len())?;
            gpu.copy_h2d(raw, p)?;
            Ok(p)
        };
        let load_lin = |name: &str, n: usize, k: usize| -> Result<Nv4Linear> {
            let raw = get_raw(name, &[n, k])?;
            quantize_df2_linear(gpu, raw, n, k, use_bf16, use_wht)
        };

        // Keep fc.weight BF16 by default (protects DFlash2 5-tap conditioning & acceptance;
        // NANO_DF2_FC_NV4=1 opts into NVFP4 fc).
        let fc_bf16 = use_bf16 || std::env::var("NANO_DF2_FC_NV4").as_deref() != Ok("1");
        let fc = quantize_df2_linear(gpu, get_raw("fc.weight", &[3072, 15360])?, 3072, 15360, fc_bf16, use_wht)?;
        let hidden_norm = upload_bf16("hidden_norm.weight", &[3072])?;
        let norm = upload_bf16("norm.weight", &[3072])?;

        let mut layers = Vec::with_capacity(DF2_LAYERS);
        for l in 0..DF2_LAYERS {
            let pfx = format!("layers.{l}");
            layers.push(DFlash2Layer {
                input_layernorm: upload_bf16(&format!("{pfx}.input_layernorm.weight"), &[3072])?,
                post_attention_layernorm: upload_bf16(&format!("{pfx}.post_attention_layernorm.weight"), &[3072])?,
                q_norm: upload_bf16(&format!("{pfx}.self_attn.q_norm.weight"), &[128])?,
                k_norm: upload_bf16(&format!("{pfx}.self_attn.k_norm.weight"), &[128])?,
                attn_conv_base: upload_bf16(&format!("{pfx}.attention_conv.base_kernel"), &[2, conv_taps as usize, 3072])?,
                mlp_conv_base: upload_bf16(&format!("{pfx}.mlp_conv.base_kernel"), &[2, conv_taps as usize, 3072])?,
                attn_conv_proj: load_lin(&format!("{pfx}.attention_conv.kernel_projection.weight"), conv_proj_dim, 3072)?,
                mlp_conv_proj: load_lin(&format!("{pfx}.mlp_conv.kernel_projection.weight"), conv_proj_dim, 3072)?,
                q_proj: load_lin(&format!("{pfx}.self_attn.q_proj.weight"), q_dim, 3072)?,
                k_proj: load_lin(&format!("{pfx}.self_attn.k_proj.weight"), kv_dim, 3072)?,
                v_proj: load_lin(&format!("{pfx}.self_attn.v_proj.weight"), kv_dim, 3072)?,
                o_proj: load_lin(&format!("{pfx}.self_attn.o_proj.weight"), 3072, q_dim)?,
                gate_proj: load_lin(&format!("{pfx}.mlp.gate_proj.weight"), mlp_inter as usize, 3072)?,
                up_proj: load_lin(&format!("{pfx}.mlp.up_proj.weight"), mlp_inter as usize, 3072)?,
                down_proj: load_lin(&format!("{pfx}.mlp.down_proj.weight"), 3072, mlp_inter as usize)?,
                apply_rope: !no_rope_layers.contains(&l),
                sliding_window: if l < max_window_layers { swa_window } else { max_ctx },
            });
        }

        let sel_hidden_proj = upload_bf16("candidate_selector.hidden_projection.weight", &[DF2_RANK, 3072])?;
        let pred_raw = get_raw("candidate_selector.predecessor_codebook", &[VOCAB as usize, DF2_RANK])?;
        let succ_raw = get_raw("candidate_selector.successor_codebook", &[VOCAB as usize, DF2_RANK])?;
        let sel_pred_dev = gpu.alloc(pred_raw.len())?;
        let sel_succ_dev = gpu.alloc(succ_raw.len())?;
        gpu.copy_h2d(pred_raw, sel_pred_dev)?;
        gpu.copy_h2d(succ_raw, sel_succ_dev)?;
        let to_bf16_vec = |raw: &[u8]| -> Vec<half::bf16> {
            raw.chunks_exact(2)
                .map(|c| half::bf16::from_le_bytes([c[0], c[1]]))
                .collect()
        };
        let sel_pred_host = to_bf16_vec(pred_raw);
        let sel_succ_host = to_bf16_vec(succ_raw);

        let kv_per_lane = DF2_LAYERS * max_ctx * kv_dim * 2;
        let k_cache = gpu.alloc(max_lanes * kv_per_lane)?;
        let v_cache = gpu.alloc(max_lanes * kv_per_lane)?;

        let sel_scratch_bytes = 16 + 2 * 4 * DF2_BLOCK * 16 * DF2_TOPK + 4 * DF2_BLOCK + 2 * 4 * DF2_BLOCK * DF2_TOPK;
        let sel_scratch0 = gpu.alloc(sel_scratch_bytes)?;
        let sel_scratch1 = gpu.alloc(sel_scratch_bytes)?;
        gpu.memset(sel_scratch0, 0, sel_scratch_bytes)?;
        gpu.memset(sel_scratch1, 0, sel_scratch_bytes)?;
        let sel_scratch = [sel_scratch0, sel_scratch1];

        // Pack prioritized Tekken ASCII/Latin shortlist draft head in AffQ4-b64 (108 MiB at 64K).
        let use_shortlist = std::env::var("NANO_DF2_SHORTLIST").as_deref() != Ok("0");
        let (shortlist_q, shortlist_meta, shortlist_map, shortlist_n) =
            if use_shortlist && !use_bf16 && draft_vocab < VOCAB {
                if let Some(sub_ids) = build_tekken_shortlist(model_dir, draft_vocab as usize) {
                    let sub_n = sub_ids.len() as u32;
                    let smap = gpu.alloc(sub_n as usize * 4)?;
                    let bytes: Vec<u8> = sub_ids.iter().flat_map(|v| v.to_le_bytes()).collect();
                    gpu.copy_h2d(&bytes, smap)?;
                    let sq = gpu.alloc(sub_n as usize * 3072 / 2)?;
                    let smeta = gpu.alloc(sub_n as usize * (3072 / 64) * 4)?;
                    launch(
                        gpu,
                        "lm_head_cert_q4",
                        "lm_head_cert_q4_pack_subset",
                        [sub_n / 16, 1, 1],
                        256,
                        &[output_w, smap, sq, smeta],
                        &[sub_n, 3072],
                    )?;
                    gpu.synchronize(gpu.default_stream())?;
                    (sq, smeta, smap, sub_n)
                } else {
                    (P::NULL, P::NULL, P::NULL, 0)
                }
            } else {
                (P::NULL, P::NULL, P::NULL, 0)
            };

        let sel_lists_bytes = 2 * 4 * DF2_BLOCK * DF2_TOPK;
        let proj_bytes = DF2_BLOCK * DF2_RANK * 2;
        let sel_out_buf = gpu.alloc(sel_lists_bytes + proj_bytes)?;
        let sel_lists = sel_out_buf;
        let proj_hidden = sel_out_buf.offset(sel_lists_bytes);
        let ctx_args_dev = gpu.alloc(16)?;
        let batch_rows = DF2_BATCH_MAX * DF2_BLOCK;

        Ok(Self {
            fc,
            hidden_norm,
            norm,
            layers,
            sel_hidden_proj,
            sel_pred_dev,
            sel_succ_dev,
            sel_pred_host,
            sel_succ_host,
            k_cache,
            v_cache,
            lane_ctx_len: vec![0; max_lanes],
            lane_ctx_start: vec![0; max_lanes],
            max_lanes,
            tap_buf: gpu.alloc(DF2_TAP_CAP * 5 * 3072 * 2)?,
            fc_out: gpu.alloc(512 * 3072 * 2)?,
            ctx_k: gpu.alloc(512 * kv_dim * 2)?,
            ctx_v: gpu.alloc(512 * kv_dim * 2)?,
            block_x: gpu.alloc(batch_rows * 3072 * 2)?,
            block_norm: gpu.alloc(batch_rows * 3072 * 2)?,
            conv_delta: gpu.alloc(batch_rows * conv_proj_dim * 2)?,
            conv_out: gpu.alloc(batch_rows * 3072 * 2)?,
            q_buf: gpu.alloc(batch_rows * q_dim * 2)?,
            k_noise: gpu.alloc(batch_rows * kv_dim * 2)?,
            v_noise: gpu.alloc(batch_rows * kv_dim * 2)?,
            attn_out: gpu.alloc(batch_rows * q_dim * 2)?,
            attn_split_buf: gpu.alloc(DF2_BLOCK * (hq as usize) * 4 * 130 * 4)?,
            o_out: gpu.alloc(batch_rows * 3072 * 2)?,
            mlp_gate: gpu.alloc(batch_rows * mlp_inter as usize * 2)?,
            mlp_up: gpu.alloc(batch_rows * mlp_inter as usize * 2)?,
            mlp_mid: gpu.alloc(batch_rows * mlp_inter as usize * 2)?,
            mlp_out: gpu.alloc(batch_rows * 3072 * 2)?,
            logits_bf16: gpu.alloc(32 * VOCAB as usize * 2)?,
            proj_hidden,
            sel_scratch,
            sel_out_buf,
            sel_lists,
            ctx_args_dev,
            anchor_dev: ctx_args_dev,
            out_tokens_dev: gpu.alloc(DF2_BLOCK * 4)?,
            spec_buf: gpu.alloc(8192)?,
            shortlist_q,
            shortlist_meta,
            shortlist_map,
            shortlist_n,
            fwd_graphs: std::cell::RefCell::new(vec![[None, None]; max_lanes]),
            batch_proj_hidden: gpu.alloc(32 * DF2_RANK * 2)?,
            batch_sel_lists: gpu.alloc(DF2_BATCH_MAX * 2 * 4 * 8 * DF2_TOPK)?,
            batch_args_dev: gpu.alloc(DF2_BATCH_MAX * 5 * 4)?,
            batch_out_tokens_dev: gpu.alloc(DF2_BATCH_MAX * DF2_BLOCK * 4)?,
            ingest_map_dev: gpu.alloc(64 * 4 + 64 * 8)?,
            batch_sel_scratch: std::cell::RefCell::new(HashMap::new()),
            batch_fwd_graphs: std::cell::RefCell::new(HashMap::new()),
            sel_scratch_bytes,
            tap_mode,
            tap_blocks,
            hq,
            hkv,
            mlp_inter,
            conv_taps,
            is_causal,
            max_ctx,
            swa_window,
            draft_vocab,
            df2_k,
            tree_rows,
            tree_tau,
            tree_tau_sample,
            adapt_tree,
            batch_blk,
            batch_max_lanes,
            use_graph,
            use_bf16,
            use_wht,
        })
    }

    fn kv_layer_ptr(&self, base: P, lane: usize, layer: usize) -> P {
        let per_layer = self.max_ctx * (self.hkv as usize * 128) * 2;
        base.offset((lane * DF2_LAYERS + layer) * per_layer)
    }

    fn linear(&self, gpu: &dyn GpuBackend, lin: &Nv4Linear, x: P, y: P, m: u32) -> Result<()> {
        if !lin.bf16.is_null() {
            return spark_runtime::cublaslt::bf16_gemm_act_weight_t(
                x.0,
                lin.bf16.0,
                y.0,
                m,
                lin.n,
                lin.k,
                gpu.default_stream(),
            );
        }
        for base in (0..m as usize).step_by(32) {
            let rows = (m as usize - base).min(32) as u32;
            let kname = match (rows <= 8, rows <= 16, self.use_wht) {
                (true, _, true) => "nano_w4a16_gemv_tc8_tiled_wht",
                (false, true, true) => "nano_w4a16_gemv_tc16_tiled_wht",
                (false, false, true) => "nano_w4a16_gemv_tc32_tiled_wht",
                (true, _, false) => "nano_w4a16_gemv_tc8_tiled",
                (false, true, false) => "nano_w4a16_gemv_tc16_tiled",
                (false, false, false) => "nano_w4a16_gemv_tc32_tiled",
            };
            KernelLaunch::new(gpu, gpu.kernel("nano_w4", kname)?)
                .grid([lin.n / 16, 1, 1])
                .block([256, 1, 1])
                .arg_ptr(x.offset(base * lin.k as usize * 2))
                .arg_ptr(lin.w_tiled)
                .arg_ptr(lin.sf_tiled)
                .arg_f32(lin.scale2)
                .arg_ptr(y.offset(base * lin.n as usize * 2))
                .arg_u32(rows)
                .arg_u32(lin.n)
                .arg_u32(lin.k)
                .launch(gpu.default_stream())?;
        }
        Ok(())
    }

    fn linear_parts2(
        &self,
        gpu: &dyn GpuBackend,
        lins: [&Nv4Linear; 2],
        x: P,
        ys: [P; 2],
        m: u32,
    ) -> Result<()> {
        if !lins[0].bf16.is_null() || !lins[1].bf16.is_null() {
            self.linear(gpu, lins[0], x, ys[0], m)?;
            return self.linear(gpu, lins[1], x, ys[1], m);
        }
        let k = lins[0].k;
        let s1 = lins[0].n / 16;
        let total = (lins[0].n + lins[1].n) / 16;
        for base in (0..m as usize).step_by(32) {
            let rows = (m as usize - base).min(32) as u32;
            let kname = match (rows <= 8, rows <= 16, self.use_wht) {
                (true, _, true) => "nano_w4a16_gemv_tc8_tiled_parts_wht",
                (false, true, true) => "nano_w4a16_gemv_tc16_tiled_parts_wht",
                (false, false, true) => "nano_w4a16_gemv_tc32_tiled_parts_wht",
                (true, _, false) => "nano_w4a16_gemv_tc8_tiled_parts",
                (false, true, false) => "nano_w4a16_gemv_tc16_tiled_parts",
                (false, false, false) => "nano_w4a16_gemv_tc32_tiled_parts",
            };
            KernelLaunch::new(gpu, gpu.kernel("nano_w4", kname)?)
                .grid([total, 1, 1])
                .block([256, 1, 1])
                .arg_ptr(x.offset(base * k as usize * 2))
                .arg_u32(rows)
                .arg_u32(k)
                .arg_ptr(lins[0].w_tiled)
                .arg_ptr(lins[0].sf_tiled)
                .arg_f32(lins[0].scale2)
                .arg_ptr(ys[0].offset(base * lins[0].n as usize * 2))
                .arg_u32(lins[0].n)
                .arg_ptr(lins[1].w_tiled)
                .arg_ptr(lins[1].sf_tiled)
                .arg_f32(lins[1].scale2)
                .arg_ptr(ys[1].offset(base * lins[1].n as usize * 2))
                .arg_u32(lins[1].n)
                .arg_u32(s1)
                .arg_ptr(lins[1].w_tiled)
                .arg_ptr(lins[1].sf_tiled)
                .arg_f32(lins[1].scale2)
                .arg_ptr(ys[1].offset(base * lins[1].n as usize * 2))
                .arg_u32(lins[1].n)
                .arg_u32(total)
                .launch(gpu.default_stream())?;
        }
        Ok(())
    }

    fn linear_parts3(
        &self,
        gpu: &dyn GpuBackend,
        lins: [&Nv4Linear; 3],
        x: P,
        ys: [P; 3],
        m: u32,
    ) -> Result<()> {
        if lins.iter().any(|l| !l.bf16.is_null()) {
            for i in 0..3 {
                self.linear(gpu, lins[i], x, ys[i], m)?;
            }
            return Ok(());
        }
        let k = lins[0].k;
        let s1 = lins[0].n / 16;
        let s2 = (lins[0].n + lins[1].n) / 16;
        let total = (lins[0].n + lins[1].n + lins[2].n) / 16;
        for base in (0..m as usize).step_by(32) {
            let rows = (m as usize - base).min(32) as u32;
            let kname = match (rows <= 8, rows <= 16, self.use_wht) {
                (true, _, true) => "nano_w4a16_gemv_tc8_tiled_parts_wht",
                (false, true, true) => "nano_w4a16_gemv_tc16_tiled_parts_wht",
                (false, false, true) => "nano_w4a16_gemv_tc32_tiled_parts_wht",
                (true, _, false) => "nano_w4a16_gemv_tc8_tiled_parts",
                (false, true, false) => "nano_w4a16_gemv_tc16_tiled_parts",
                (false, false, false) => "nano_w4a16_gemv_tc32_tiled_parts",
            };
            KernelLaunch::new(gpu, gpu.kernel("nano_w4", kname)?)
                .grid([total, 1, 1])
                .block([256, 1, 1])
                .arg_ptr(x.offset(base * k as usize * 2))
                .arg_u32(rows)
                .arg_u32(k)
                .arg_ptr(lins[0].w_tiled)
                .arg_ptr(lins[0].sf_tiled)
                .arg_f32(lins[0].scale2)
                .arg_ptr(ys[0].offset(base * lins[0].n as usize * 2))
                .arg_u32(lins[0].n)
                .arg_ptr(lins[1].w_tiled)
                .arg_ptr(lins[1].sf_tiled)
                .arg_f32(lins[1].scale2)
                .arg_ptr(ys[1].offset(base * lins[1].n as usize * 2))
                .arg_u32(lins[1].n)
                .arg_u32(s1)
                .arg_ptr(lins[2].w_tiled)
                .arg_ptr(lins[2].sf_tiled)
                .arg_f32(lins[2].scale2)
                .arg_ptr(ys[2].offset(base * lins[2].n as usize * 2))
                .arg_u32(lins[2].n)
                .arg_u32(s2)
                .launch(gpu.default_stream())?;
        }
        Ok(())
    }

    pub fn reset_lane(&mut self, lane: usize) {
        if lane < self.lane_ctx_len.len() {
            self.lane_ctx_len[lane] = 0;
            self.lane_ctx_start[lane] = 0;
        }
    }

    pub fn set_lane_window(&mut self, lane: usize, pos: usize) {
        if lane < self.lane_ctx_len.len() {
            self.lane_ctx_len[lane] = pos;
            self.lane_ctx_start[lane] = pos;
        }
    }

    pub fn has_prefix(&self, lane: usize, pos: usize) -> bool {
        lane < self.lane_ctx_len.len()
            && pos <= self.max_ctx
            && self.lane_ctx_len[lane] <= self.max_ctx
            && self.lane_ctx_len[lane] >= pos
            && self.lane_ctx_start[lane] <= pos
    }

    /// Reconcile DFlash2 KV cache on a prefix cache hit or NVMe restore at `pos`.
    /// When `in_device` is true and the circular KV cache never wrapped past `pos`,
    /// the cached prefix taps `[0..pos)` are still intact in `k_cache/v_cache` (zero recompute!).
    /// Otherwise, advance `lane_ctx_start = pos` so DFlash2 attends only to freshly ingested tokens.
    pub fn restore_prefix(&mut self, lane: usize, pos: usize, in_device: bool) {
        if lane >= self.lane_ctx_len.len() {
            return;
        }
        if in_device && self.has_prefix(lane, pos) {
            self.lane_ctx_len[lane] = pos;
        } else {
            self.lane_ctx_len[lane] = pos;
            self.lane_ctx_start[lane] = pos;
        }
    }

    /// Ingest `count` newly committed target tap rows starting at `tap_buf[src_row_offset]`
    /// into lane's DFlash2 KV cache starting at `pos_base = lane_ctx_len[lane]`.
    pub fn ingest_taps(
        &mut self,
        gpu: &dyn GpuBackend,
        lane: usize,
        src_row_offset: usize,
        count: usize,
    ) -> Result<()> {
        if count == 0 || lane >= self.max_lanes {
            return Ok(());
        }
        ensure!(
            src_row_offset + count <= DF2_TAP_CAP,
            "ingest_taps range {}..{} exceeds DF2_TAP_CAP",
            src_row_offset,
            src_row_offset + count
        );
        let row_bytes = 5 * 3072 * 2;
        let mut done = 0usize;
        while done < count {
            let chunk = (count - done).min(512);
            let pos_base = self.lane_ctx_len[lane] as u32;
            let src = self.tap_buf.offset((src_row_offset + done) * row_bytes);
            self.linear(gpu, &self.fc, src, self.fc_out, chunk as u32)?;
            launch(
                gpu,
                DF2_MOD,
                "df2_rms_norm_3072",
                [chunk as u32, 1, 1],
                256,
                &[self.fc_out, self.hidden_norm, self.fc_out],
                &[],
            )?;
            for (l, layer) in self.layers.iter().enumerate() {
                self.linear_parts2(
                    gpu,
                    [&layer.k_proj, &layer.v_proj],
                    self.fc_out,
                    [self.ctx_k, self.ctx_v],
                    chunk as u32,
                )?;
                let kc = self.kv_layer_ptr(self.k_cache, lane, l);
                let vc = self.kv_layer_ptr(self.v_cache, lane, l);
                launch(
                    gpu,
                    DF2_MOD,
                    "df2_cache_ctx_kv",
                    [chunk as u32, self.hkv, 1],
                    64,
                    &[self.ctx_k, self.ctx_v, layer.k_norm, kc, vc],
                    &[pos_base, self.max_ctx as u32, u32::from(layer.apply_rope)],
                )?;
            }
            self.lane_ctx_len[lane] += chunk;
            done += chunk;
        }
        Ok(())
    }

    /// Batched tap ingestion across multiple lanes in one `fc` + 5-layer `k_proj/v_proj` pass.
    /// `items` lists `(slot, src_tap_row_offset, count)`.
    pub fn ingest_taps_batch(
        &mut self,
        gpu: &dyn GpuBackend,
        items: &[(usize, usize, usize)],
    ) -> Result<()> {
        let mut src_rows: Vec<u32> = Vec::new();
        let mut slot_pos: Vec<u32> = Vec::new();
        for &(slot, src_off, count) in items {
            if count == 0 || slot >= self.max_lanes {
                continue;
            }
            let base_pos = self.lane_ctx_len[slot];
            for r in 0..count {
                src_rows.push((src_off + r) as u32);
                slot_pos.push(slot as u32);
                slot_pos.push((base_pos + r) as u32);
            }
            self.lane_ctx_len[slot] += count;
        }
        if src_rows.is_empty() {
            return Ok(());
        }
        let dst_base = DF2_TAP_CAP - 64;
        let row_bytes = 5 * 3072 * 2;
        let mut done = 0usize;
        while done < src_rows.len() {
            let chunk = (src_rows.len() - done).min(64);
            let sbytes: Vec<u8> = src_rows[done..done + chunk]
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect();
            let pbytes: Vec<u8> = slot_pos[done * 2..(done + chunk) * 2]
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect();
            gpu.copy_h2d(&sbytes, self.ingest_map_dev)?;
            gpu.copy_h2d(&pbytes, self.ingest_map_dev.offset(256))?;
            launch(
                gpu,
                DF2_MOD,
                "df2_compact_taps",
                [chunk as u32, 5, 1],
                256,
                &[self.tap_buf, self.ingest_map_dev],
                &[dst_base as u32],
            )?;
            let src = self.tap_buf.offset(dst_base * row_bytes);
            self.linear(gpu, &self.fc, src, self.fc_out, chunk as u32)?;
            launch(
                gpu,
                DF2_MOD,
                "df2_rms_norm_3072",
                [chunk as u32, 1, 1],
                256,
                &[self.fc_out, self.hidden_norm, self.fc_out],
                &[],
            )?;
            for (l, layer) in self.layers.iter().enumerate() {
                self.linear_parts2(
                    gpu,
                    [&layer.k_proj, &layer.v_proj],
                    self.fc_out,
                    [self.ctx_k, self.ctx_v],
                    chunk as u32,
                )?;
                launch(
                    gpu,
                    DF2_MOD,
                    "df2_cache_ctx_kv_batch",
                    [chunk as u32, self.hkv, 1],
                    64,
                    &[
                        self.ctx_k,
                        self.ctx_v,
                        layer.k_norm,
                        self.k_cache,
                        self.v_cache,
                        self.ingest_map_dev.offset(256),
                    ],
                    &[l as u32, self.max_ctx as u32, u32::from(layer.apply_rope)],
                )?;
            }
            done += chunk;
        }
        Ok(())
    }

    /// Batched multi-lane greedy DFlash2 drafting (`2 <= n <= 8`), writing `k_draft` tokens per
    /// lane directly into `target_token_buf[NANO_DRAFT_OFF + 8*b + 0..k_draft]` with zero D2H sync.
    #[allow(clippy::too_many_arguments)]
    pub fn propose_batch_greedy(
        &self,
        gpu: &dyn GpuBackend,
        tok_emb: P,
        cert_q: P,
        cert_meta: P,
        output_w: P,
        cert_q4: bool,
        lanes: &[(usize, u32)],
        k_draft: usize,
        target_token_buf: P,
    ) -> Result<()> {
        let n = lanes.len();
        let gh = (k_draft + 1) as u32;
        let g_blk = if self.is_causal { gh } else { self.batch_blk as u32 };
        ensure!(
            (2..=DF2_BATCH_MAX).contains(&n)
                && (1..=7).contains(&k_draft)
                && gh <= g_blk
                && n * gh as usize <= 32,
            "invalid batched DFlash2 geometry n={n} k={k_draft} blk={g_blk}"
        );
        let mut args_bytes = Vec::with_capacity(n * 5 * 4);
        for &(slot, anchor) in lanes {
            let ctx_len = self.lane_ctx_len[slot];
            let ctx_min = self.lane_ctx_start[slot];
            for v in [
                anchor,
                ctx_len as u32,
                ctx_len.saturating_sub(self.swa_window).max(ctx_min) as u32,
                ctx_len.saturating_sub(self.max_ctx).max(ctx_min) as u32,
                slot as u32,
            ] {
                args_bytes.extend_from_slice(&v.to_le_bytes());
            }
        }
        gpu.copy_h2d(&args_bytes, self.batch_args_dev)?;

        let use_sl = !self.shortlist_q.is_null() && !self.use_bf16;
        let use_q4_head = use_sl || (cert_q4 && !cert_q.is_null() && !self.use_bf16);
        let can_graph = self.use_graph
            && !self.use_bf16
            && use_q4_head
            && !gpu.debug_sync_kernels();
        let stream = gpu.default_stream();
        let gkey = (n, k_draft, target_token_buf.0);
        if can_graph
            && let Some(&h) = self.batch_fwd_graphs.borrow().get(&gkey)
        {
            return gpu.launch_graph(h, stream);
        }

        // Allocate dedicated zeroed selector scratch buffers for this `gh` before any graph capture.
        let scratches: Vec<P> = {
            let mut map = self.batch_sel_scratch.borrow_mut();
            if let std::collections::hash_map::Entry::Vacant(e) = map.entry(gh) {
                let mut v = Vec::with_capacity(DF2_BATCH_MAX);
                for _ in 0..DF2_BATCH_MAX {
                    let p = gpu.alloc(self.sel_scratch_bytes)?;
                    gpu.memset(p, 0, self.sel_scratch_bytes)?;
                    v.push(p);
                }
                e.insert(v);
            }
            map[&gh].clone()
        };

        let m = n as u32 * g_blk;
        let head_m = n as u32 * gh;
        let conv_blocks = (g_blk * 3072).div_ceil(256);
        let out_delta_off = (self.conv_taps * DF2_CONV_NGROUPS * 2) as usize;
        let out_base_off = (self.conv_taps * 3072 * 2) as usize;
        let scan = if use_sl {
            self.shortlist_n
        } else {
            self.draft_vocab
        };

        let emit_body = || -> Result<()> {
            launch(
                gpu,
                DF2_MOD,
                "df2_embed_block_batch",
                [g_blk, n as u32, 1],
                256,
                &[tok_emb, self.batch_args_dev, self.block_x],
                &[g_blk, DF2_MASK_ID],
            )?;

            for (l, layer) in self.layers.iter().enumerate() {
                launch(
                    gpu,
                    DF2_MOD,
                    "df2_rms_norm_3072",
                    [m, 1, 1],
                    256,
                    &[self.block_x, layer.input_layernorm, self.block_norm],
                    &[],
                )?;
                self.linear(gpu, &layer.attn_conv_proj, self.block_norm, self.conv_delta, m)?;
                launch(
                    gpu,
                    DF2_CONV_MOD,
                    "dflash2_grouped_dynamic_causal_conv",
                    [conv_blocks, n as u32, 1],
                    256,
                    &[self.conv_out, self.block_norm, self.conv_delta, layer.attn_conv_base],
                    &[g_blk, 3072, DF2_CONV_GROUP, DF2_CONV_NGROUPS, self.conv_taps],
                )?;
                self.linear_parts3(
                    gpu,
                    [&layer.q_proj, &layer.k_proj, &layer.v_proj],
                    self.conv_out,
                    [self.q_buf, self.k_noise, self.v_noise],
                    m,
                )?;
                let start_slot = if layer.sliding_window == self.swa_window { 2u32 } else { 3u32 };
                if self.hq == 24 && self.hkv == 8 && !self.is_causal {
                    launch(
                        gpu,
                        DF2_MOD,
                        "df2_head_norm_rope_batch",
                        [m, 32, 1],
                        64,
                        &[
                            self.q_buf,
                            self.k_noise,
                            layer.q_norm,
                            layer.k_norm,
                            self.batch_args_dev,
                        ],
                        &[g_blk, u32::from(layer.apply_rope)],
                    )?;
                    launch(
                        gpu,
                        DF2_MOD,
                        "df2_block_attn_batch",
                        [8, m / 4, 1],
                        384,
                        &[
                            self.q_buf,
                            self.k_cache,
                            self.v_cache,
                            self.k_noise,
                            self.v_noise,
                            self.attn_out,
                            self.batch_args_dev,
                        ],
                        &[start_slot, l as u32, self.max_ctx as u32, g_blk],
                    )?;
                } else {
                    launch(
                        gpu,
                        DF2_MOD,
                        "df2_head_norm_rope_batch_cfg",
                        [m, self.hq + self.hkv, 1],
                        64,
                        &[
                            self.q_buf,
                            self.k_noise,
                            layer.q_norm,
                            layer.k_norm,
                            self.batch_args_dev,
                        ],
                        &[g_blk, self.hq, self.hkv, u32::from(layer.apply_rope)],
                    )?;
                    launch(
                        gpu,
                        DF2_MOD,
                        "df2_block_attn_gqa8_batch",
                        [self.hkv, m, 1],
                        256,
                        &[
                            self.q_buf,
                            self.k_cache,
                            self.v_cache,
                            self.k_noise,
                            self.v_noise,
                            self.attn_out,
                            self.batch_args_dev,
                        ],
                        &[start_slot, l as u32, self.max_ctx as u32, g_blk, u32::from(self.is_causal)],
                    )?;
                }
                self.linear(gpu, &layer.o_proj, self.attn_out, self.o_out, m)?;
                launch(
                    gpu,
                    DF2_CONV_MOD,
                    "dflash2_grouped_dynamic_causal_conv",
                    [conv_blocks, n as u32, 1],
                    256,
                    &[
                        self.conv_out,
                        self.o_out,
                        self.conv_delta.offset(out_delta_off),
                        layer.attn_conv_base.offset(out_base_off),
                    ],
                    &[g_blk, 3072, DF2_CONV_GROUP, DF2_CONV_NGROUPS, self.conv_taps],
                )?;
                launch(
                    gpu,
                    DF2_MOD,
                    "df2_res_add",
                    [(m * 3072).div_ceil(256), 1, 1],
                    256,
                    &[self.block_x, self.conv_out],
                    &[m * 3072],
                )?;

                launch(
                    gpu,
                    DF2_MOD,
                    "df2_rms_norm_3072",
                    [m, 1, 1],
                    256,
                    &[self.block_x, layer.post_attention_layernorm, self.block_norm],
                    &[],
                )?;
                self.linear(gpu, &layer.mlp_conv_proj, self.block_norm, self.conv_delta, m)?;
                launch(
                    gpu,
                    DF2_CONV_MOD,
                    "dflash2_grouped_dynamic_causal_conv",
                    [conv_blocks, n as u32, 1],
                    256,
                    &[self.conv_out, self.block_norm, self.conv_delta, layer.mlp_conv_base],
                    &[g_blk, 3072, DF2_CONV_GROUP, DF2_CONV_NGROUPS, self.conv_taps],
                )?;
                self.linear_parts2(
                    gpu,
                    [&layer.gate_proj, &layer.up_proj],
                    self.conv_out,
                    [self.mlp_gate, self.mlp_up],
                    m,
                )?;
                launch(
                    gpu,
                    DF2_MOD,
                    "df2_silu_mul",
                    [(m * self.mlp_inter).div_ceil(256), 1, 1],
                    256,
                    &[self.mlp_gate, self.mlp_up, self.mlp_mid],
                    &[m * self.mlp_inter],
                )?;
                self.linear(gpu, &layer.down_proj, self.mlp_mid, self.mlp_out, m)?;
                launch(
                    gpu,
                    DF2_CONV_MOD,
                    "dflash2_grouped_dynamic_causal_conv",
                    [conv_blocks, n as u32, 1],
                    256,
                    &[
                        self.conv_out,
                        self.mlp_out,
                        self.conv_delta.offset(out_delta_off),
                        layer.mlp_conv_base.offset(out_base_off),
                    ],
                    &[g_blk, 3072, DF2_CONV_GROUP, DF2_CONV_NGROUPS, self.conv_taps],
                )?;
                launch(
                    gpu,
                    DF2_MOD,
                    "df2_res_add",
                    [(m * 3072).div_ceil(256), 1, 1],
                    256,
                    &[self.block_x, self.conv_out],
                    &[m * 3072],
                )?;
            }

            // Final RMSNorm + gather only first `gh` rows of each lane into [head_m, 3072].
            launch(
                gpu,
                DF2_MOD,
                "df2_rms_norm_gather_batch",
                [head_m, 1, 1],
                256,
                &[self.block_x, self.norm, self.block_norm],
                &[g_blk, gh],
            )?;

            // Draft LM head over `head_m` rows in <=16-row tiles.
            for base in (0..head_m as usize).step_by(16) {
                let rows = (head_m as usize - base).min(16) as u32;
                let draft_head_k = if rows <= 8 {
                    "lm_head_cert_q4_draft_bf16_8"
                } else {
                    "lm_head_cert_q4_draft_bf16_16"
                };
                let x_off = self.block_norm.offset(base * 3072 * 2);
                let l_off = self.logits_bf16.offset(base * scan as usize * 2);
                if use_sl {
                    launch(
                        gpu,
                        "lm_head_cert_q4",
                        draft_head_k,
                        [scan.div_ceil(128), 1, 1],
                        256,
                        &[x_off, self.shortlist_q, self.shortlist_meta, l_off],
                        &[rows, scan, 3072],
                    )?;
                } else if cert_q4 && !cert_q.is_null() && !self.use_bf16 {
                    launch(
                        gpu,
                        "lm_head_cert_q4",
                        draft_head_k,
                        [scan.div_ceil(128), 1, 1],
                        256,
                        &[x_off, cert_q, cert_meta, l_off],
                        &[rows, scan, 3072],
                    )?;
                } else {
                    spark_runtime::cublaslt::bf16_gemm_act_weight_t(
                        x_off.0,
                        output_w.0,
                        l_off.0,
                        rows,
                        scan,
                        3072,
                        stream,
                    )?;
                }
            }

            // Hidden projection [head_m, 256] BF16 (pure CUDA TC GEMV, graph-safe).
            let proj_k = if head_m <= 8 {
                "nano_bf16_tc8"
            } else if head_m <= 16 {
                "nano_bf16_tc16"
            } else {
                "nano_bf16_tc32"
            };
            launch(
                gpu,
                "nano",
                proj_k,
                [DF2_RANK as u32 / 16, 1, 1],
                256,
                &[self.block_norm, self.sel_hidden_proj, self.batch_proj_hidden],
                &[head_m, DF2_RANK as u32, 3072],
            )?;

            // Per-lane top-32 extraction + shortlist remap + greedy bilinear selector walk.
            let splits = 8u32;
            let list_slot_bytes = 2 * 4 * 8 * DF2_TOPK;
            for b in 0..n {
                let b_logits = self.logits_bf16.offset(b * gh as usize * scan as usize * 2);
                let b_lists = self.batch_sel_lists.offset(b * list_slot_bytes);
                let b_proj = self.batch_proj_hidden.offset(b * gh as usize * DF2_RANK * 2);
                let b_anchor = self.batch_args_dev.offset(b * 5 * 4);
                let b_out = self.batch_out_tokens_dev.offset(b * DF2_BLOCK * 4);
                KernelLaunch::new(gpu, gpu.kernel(DF2_SEL_MOD, "dflash2_selector_topk_k32")?)
                    .grid([splits, gh, 1])
                    .block([1024, 1, 1])
                    .arg_ptr(b_logits)
                    .arg_u32(scan)
                    .arg_u32(scan)
                    .arg_u32(0u32)
                    .arg_u32(gh)
                    .arg_ptr(b_lists)
                    .arg_ptr(scratches[b])
                    .launch(stream)?;
                if use_sl {
                    launch(
                        gpu,
                        DF2_MOD,
                        "df2_remap_sel_ids",
                        [(gh * DF2_TOPK as u32).div_ceil(256), 1, 1],
                        256,
                        &[b_lists, self.shortlist_map],
                        &[gh, DF2_TOPK as u32, self.shortlist_n],
                    )?;
                }
                KernelLaunch::new(gpu, gpu.kernel(DF2_SEL_MOD, "dflash2_selector_walk_ranks_k32")?)
                    .grid([1, 1, 1])
                    .block([1024, 1, 1])
                    .arg_ptr(b_lists)
                    .arg_u32(2 * gh * DF2_TOPK as u32)
                    .arg_u32(1u32)
                    .arg_ptr(b_proj)
                    .arg_ptr(self.sel_pred_dev)
                    .arg_ptr(self.sel_succ_dev)
                    .arg_ptr(b_out)
                    .arg_ptr(b_anchor)
                    .arg_ptr(P::NULL)
                    .arg_u32(gh)
                    .arg_u32(VOCAB)
                    .arg_u32(DF2_RANK as u32)
                    .arg_u32(DF2_TOPK as u32)
                    .arg_u32(u32::MAX)
                    .arg_u32(u32::MAX)
                    .arg_u32(u32::MAX)
                    .arg_u32(u32::MAX)
                    .launch(stream)?;
            }

            // Scatter all n * k_draft proposals directly into target_token_buf[NANO_DRAFT_OFF + 8*b].
            launch(
                gpu,
                DF2_MOD,
                "df2_scatter_batch_drafts",
                [1, 1, 1],
                32,
                &[self.batch_out_tokens_dev, target_token_buf],
                &[n as u32, k_draft as u32],
            )
        };

        if can_graph {
            let capture = (|| -> Result<GraphHandle> {
                gpu.begin_capture(stream)?;
                emit_body()?;
                gpu.end_capture(stream)
            })();
            if capture.is_err() {
                gpu.abort_capture_if_active(stream);
            }
            let h = capture?;
            self.batch_fwd_graphs.borrow_mut().insert(gkey, h);
            gpu.launch_graph(h, stream)
        } else {
            emit_body()
        }
    }

    /// Run DFlash2 forward + top-32 unary extraction (shared by greedy chain, stochastic chain, and tree).
    /// Captures the entire 5-layer + shortlist LM head + top-32 selector sequence into a single CUDA graph per lane.
    /// `head_rows` is 8 (using faster 4-blocks/SM `draft_bf16_8` when max depth <= 7) or 16.
    #[allow(clippy::too_many_arguments)]
    fn forward_to_topk(
        &self,
        gpu: &dyn GpuBackend,
        tok_emb: P,
        cert_q: P,
        cert_meta: P,
        output_w: P,
        cert_q4: bool,
        lane: usize,
        anchor_tok: u32,
        head_rows: u32,
    ) -> Result<()> {
        let gh = if head_rows <= 8 { 8u32 } else { DF2_BLOCK as u32 };
        let g = if self.is_causal { gh } else { DF2_BLOCK as u32 };
        let gslot = usize::from(gh > 8);
        let ctx_len = self.lane_ctx_len[lane];
        let ctx_min = self.lane_ctx_start[lane];
        let args = [
            anchor_tok,
            ctx_len as u32,
            ctx_len.saturating_sub(self.swa_window).max(ctx_min) as u32,
            ctx_len.saturating_sub(self.max_ctx).max(ctx_min) as u32,
        ];
        let mut args_bytes = [0u8; 16];
        for (i, v) in args.iter().enumerate() {
            args_bytes[i * 4..i * 4 + 4].copy_from_slice(&v.to_le_bytes());
        }
        gpu.copy_h2d(&args_bytes, self.ctx_args_dev)?;

        let use_sl = !self.shortlist_q.is_null() && !self.use_bf16;
        let use_q4_head = use_sl || (cert_q4 && !cert_q.is_null() && !self.use_bf16);
        let can_graph = self.use_graph
            && !self.use_bf16
            && use_q4_head
            && !gpu.debug_sync_kernels();
        let stream = gpu.default_stream();
        if can_graph {
            let graphs = self.fwd_graphs.borrow();
            if let Some(h) = graphs[lane][gslot] {
                return gpu.launch_graph(h, stream);
            }
        }

        let emit_body = || -> Result<()> {
            // 1. Embed [anchor, mask, mask, ..., mask]
            launch(
                gpu,
                DF2_MOD,
                "df2_embed_block",
                [g, 1, 1],
                256,
                &[tok_emb, self.ctx_args_dev, self.block_x],
                &[DF2_MASK_ID],
            )?;

            // 2. Five DFlash2 layers with dynamic convs + fused QKV/GateUp + fused norm/RoPE + GQA
            let conv_blocks = (g * 3072).div_ceil(256);
            let out_delta_off = (self.conv_taps * DF2_CONV_NGROUPS * 2) as usize;
            let out_base_off = (self.conv_taps * 3072 * 2) as usize;

            for (l, layer) in self.layers.iter().enumerate() {
                launch(
                    gpu,
                    DF2_MOD,
                    "df2_rms_norm_3072",
                    [g, 1, 1],
                    256,
                    &[self.block_x, layer.input_layernorm, self.block_norm],
                    &[],
                )?;
                self.linear(gpu, &layer.attn_conv_proj, self.block_norm, self.conv_delta, g)?;
                launch(
                    gpu,
                    DF2_CONV_MOD,
                    "dflash2_grouped_dynamic_causal_conv",
                    [conv_blocks, 1, 1],
                    256,
                    &[self.conv_out, self.block_norm, self.conv_delta, layer.attn_conv_base],
                    &[g, 3072, DF2_CONV_GROUP, DF2_CONV_NGROUPS, self.conv_taps],
                )?;
                self.linear_parts3(
                    gpu,
                    [&layer.q_proj, &layer.k_proj, &layer.v_proj],
                    self.conv_out,
                    [self.q_buf, self.k_noise, self.v_noise],
                    g,
                )?;
                let start_slot = if layer.sliding_window == self.swa_window { 2u32 } else { 3u32 };
                let kc = self.kv_layer_ptr(self.k_cache, lane, l);
                let vc = self.kv_layer_ptr(self.v_cache, lane, l);
                if self.hq == 24 && self.hkv == 8 && !self.is_causal {
                    launch(
                        gpu,
                        DF2_MOD,
                        "df2_head_norm_rope_dev",
                        [g, 32, 1],
                        64,
                        &[
                            self.q_buf,
                            self.k_noise,
                            layer.q_norm,
                            layer.k_norm,
                            self.ctx_args_dev,
                        ],
                        &[u32::from(layer.apply_rope)],
                    )?;
                    launch(
                        gpu,
                        DF2_MOD,
                        "df2_block_attn_dev",
                        [8, g / 4, 1],
                        384,
                        &[
                            self.q_buf,
                            kc,
                            vc,
                            self.k_noise,
                            self.v_noise,
                            self.attn_out,
                            self.ctx_args_dev,
                        ],
                        &[start_slot, self.max_ctx as u32, g],
                    )?;
                } else {
                    launch(
                        gpu,
                        DF2_MOD,
                        "df2_head_norm_rope_dev_cfg",
                        [g, self.hq + self.hkv, 1],
                        64,
                        &[
                            self.q_buf,
                            self.k_noise,
                            layer.q_norm,
                            layer.k_norm,
                            self.ctx_args_dev,
                        ],
                        &[self.hq, self.hkv, u32::from(layer.apply_rope)],
                    )?;
                    launch(
                        gpu,
                        DF2_MOD,
                        "df2_block_attn_gqa8_split_dev",
                        [self.hkv, g, 4],
                        256,
                        &[
                            self.q_buf,
                            kc,
                            vc,
                            self.k_noise,
                            self.v_noise,
                            self.attn_split_buf,
                            self.ctx_args_dev,
                        ],
                        &[start_slot, self.max_ctx as u32, g, u32::from(self.is_causal)],
                    )?;
                    launch(
                        gpu,
                        DF2_MOD,
                        "df2_block_attn_gqa8_reduce_dev",
                        [self.hkv, g, 1],
                        256,
                        &[self.attn_split_buf, self.attn_out],
                        &[4u32],
                    )?;
                }
                self.linear(gpu, &layer.o_proj, self.attn_out, self.o_out, g)?;
                launch(
                    gpu,
                    DF2_CONV_MOD,
                    "dflash2_grouped_dynamic_causal_conv",
                    [conv_blocks, 1, 1],
                    256,
                    &[
                        self.conv_out,
                        self.o_out,
                        self.conv_delta.offset(out_delta_off),
                        layer.attn_conv_base.offset(out_base_off),
                    ],
                    &[g, 3072, DF2_CONV_GROUP, DF2_CONV_NGROUPS, self.conv_taps],
                )?;
                launch(
                    gpu,
                    DF2_MOD,
                    "df2_res_add",
                    [conv_blocks, 1, 1],
                    256,
                    &[self.block_x, self.conv_out],
                    &[g * 3072],
                )?;

                // MLP sublayer
                launch(
                    gpu,
                    DF2_MOD,
                    "df2_rms_norm_3072",
                    [g, 1, 1],
                    256,
                    &[self.block_x, layer.post_attention_layernorm, self.block_norm],
                    &[],
                )?;
                self.linear(gpu, &layer.mlp_conv_proj, self.block_norm, self.conv_delta, g)?;
                launch(
                    gpu,
                    DF2_CONV_MOD,
                    "dflash2_grouped_dynamic_causal_conv",
                    [conv_blocks, 1, 1],
                    256,
                    &[self.conv_out, self.block_norm, self.conv_delta, layer.mlp_conv_base],
                    &[g, 3072, DF2_CONV_GROUP, DF2_CONV_NGROUPS, self.conv_taps],
                )?;
                self.linear_parts2(
                    gpu,
                    [&layer.gate_proj, &layer.up_proj],
                    self.conv_out,
                    [self.mlp_gate, self.mlp_up],
                    g,
                )?;
                launch(
                    gpu,
                    DF2_MOD,
                    "df2_silu_mul",
                    [(g * self.mlp_inter).div_ceil(256), 1, 1],
                    256,
                    &[self.mlp_gate, self.mlp_up, self.mlp_mid],
                    &[g * self.mlp_inter],
                )?;
                self.linear(gpu, &layer.down_proj, self.mlp_mid, self.mlp_out, g)?;
                launch(
                    gpu,
                    DF2_CONV_MOD,
                    "dflash2_grouped_dynamic_causal_conv",
                    [conv_blocks, 1, 1],
                    256,
                    &[
                        self.conv_out,
                        self.mlp_out,
                        self.conv_delta.offset(out_delta_off),
                        layer.mlp_conv_base.offset(out_base_off),
                    ],
                    &[g, 3072, DF2_CONV_GROUP, DF2_CONV_NGROUPS, self.conv_taps],
                )?;
                launch(
                    gpu,
                    DF2_MOD,
                    "df2_res_add",
                    [conv_blocks, 1, 1],
                    256,
                    &[self.block_x, self.conv_out],
                    &[g * 3072],
                )?;
            }

            // 3. Final RMSNorm (only first `gh` rows needed by LM head + selector!)
            launch(
                gpu,
                DF2_MOD,
                "df2_rms_norm_3072",
                [gh, 1, 1],
                256,
                &[self.block_x, self.norm, self.block_norm],
                &[],
            )?;

            // 4. Draft logits [gh, scan] BF16
            let scan = if use_sl {
                self.shortlist_n
            } else {
                self.draft_vocab
            };
            let draft_head_k = if gh <= 8 {
                "lm_head_cert_q4_draft_bf16_8"
            } else {
                "lm_head_cert_q4_draft_bf16_16"
            };
            if use_sl {
                launch(
                    gpu,
                    "lm_head_cert_q4",
                    draft_head_k,
                    [scan.div_ceil(128), 1, 1],
                    256,
                    &[self.block_norm, self.shortlist_q, self.shortlist_meta, self.logits_bf16],
                    &[gh, scan, 3072],
                )?;
            } else if cert_q4 && !cert_q.is_null() && !self.use_bf16 {
                launch(
                    gpu,
                    "lm_head_cert_q4",
                    draft_head_k,
                    [scan.div_ceil(128), 1, 1],
                    256,
                    &[self.block_norm, cert_q, cert_meta, self.logits_bf16],
                    &[gh, scan, 3072],
                )?;
            } else {
                spark_runtime::cublaslt::bf16_gemm_act_weight_t(
                    self.block_norm.0,
                    output_w.0,
                    self.logits_bf16.0,
                    gh,
                    scan,
                    3072,
                    stream,
                )?;
            }

            // 5. Project hidden -> [gh, 256] BF16 (pure CUDA TC GEMV, graph-safe) + top-32 extraction
            launch(
                gpu,
                "nano",
                "nano_bf16_tc",
                [DF2_RANK as u32 / 16, 1, 1],
                256,
                &[self.block_norm, self.sel_hidden_proj, self.proj_hidden],
                &[gh, DF2_RANK as u32, 3072],
            )?;
            let splits = 8u32;
            KernelLaunch::new(gpu, gpu.kernel(DF2_SEL_MOD, "dflash2_selector_topk_k32")?)
                .grid([splits, gh, 1])
                .block([1024, 1, 1])
                .arg_ptr(self.logits_bf16)
                .arg_u32(scan)
                .arg_u32(scan)
                .arg_u32(0u32)
                .arg_u32(gh)
                .arg_ptr(self.sel_lists)
                .arg_ptr(self.sel_scratch[gslot])
                .launch(stream)?;
            if use_sl {
                launch(
                    gpu,
                    DF2_MOD,
                    "df2_remap_sel_ids",
                    [(gh * DF2_TOPK as u32).div_ceil(256), 1, 1],
                    256,
                    &[self.sel_lists, self.shortlist_map],
                    &[gh, DF2_TOPK as u32, self.shortlist_n],
                )?;
            }
            Ok(())
        };

        if can_graph {
            let capture = (|| -> Result<GraphHandle> {
                gpu.begin_capture(stream)?;
                emit_body()?;
                gpu.end_capture(stream)
            })();
            if capture.is_err() {
                gpu.abort_capture_if_active(stream);
            }
            let h = capture?;
            self.fwd_graphs.borrow_mut()[lane][gslot] = Some(h);
            gpu.launch_graph(h, stream)
        } else {
            emit_body()
        }
    }

    /// Run one parallel 16-token DFlash2 forward pass for greedy drafting.
    #[allow(clippy::too_many_arguments)]
    pub fn propose_chain(
        &self,
        gpu: &dyn GpuBackend,
        tok_emb: P,
        cert_q: P,
        cert_meta: P,
        output_w: P,
        cert_q4: bool,
        lane: usize,
        anchor_tok: u32,
        eos: u32,
    ) -> Result<Vec<u32>> {
        self.forward_to_topk(gpu, tok_emb, cert_q, cert_meta, output_w, cert_q4, lane, anchor_tok, DF2_BLOCK as u32)?;
        let g = DF2_BLOCK as u32;
        KernelLaunch::new(gpu, gpu.kernel(DF2_SEL_MOD, "dflash2_selector_walk_ranks_k32")?)
            .grid([1, 1, 1])
            .block([1024, 1, 1])
            .arg_ptr(self.sel_lists)
            .arg_u32(2 * g * DF2_TOPK as u32)
            .arg_u32(1u32)
            .arg_ptr(self.proj_hidden)
            .arg_ptr(self.sel_pred_dev)
            .arg_ptr(self.sel_succ_dev)
            .arg_ptr(self.out_tokens_dev)
            .arg_ptr(self.anchor_dev)
            .arg_ptr(P::NULL)
            .arg_u32(g)
            .arg_u32(VOCAB)
            .arg_u32(DF2_RANK as u32)
            .arg_u32(DF2_TOPK as u32)
            .arg_u32(u32::MAX)
            .arg_u32(u32::MAX)
            .arg_u32(u32::MAX)
            .arg_u32(u32::MAX)
            .launch(gpu.default_stream())?;
        let _ = eos;
        let mut raw = [0u8; DF2_BLOCK * 4];
        gpu.copy_d2h(self.out_tokens_dev, &mut raw)?;
        let all: Vec<u32> = raw
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        Ok(all[1..].to_vec())
    }

    /// Stochastic DFlash2 proposal for exact 0.000000-KL speculative rejection sampling:
    /// samples `k` tokens sequentially from the exact normalized top-32 CandidateSelector
    /// distribution `q_r(c)` under `(temp, min_p)` and uploads the 6592-byte rejection
    /// payload directly into `self.spec_buf` for `lm_head_cert_q4_spec_sample`.
    #[allow(clippy::too_many_arguments)]
    pub fn propose_stochastic(
        &self,
        gpu: &dyn GpuBackend,
        tok_emb: P,
        cert_q: P,
        cert_meta: P,
        output_w: P,
        cert_q4: bool,
        lane: usize,
        anchor_tok: u32,
        k_draft: usize,
        [temp, min_p]: [f32; 2],
    ) -> Result<Vec<u32>> {
        let gh = if k_draft <= 7 { 8usize } else { DF2_BLOCK };
        self.forward_to_topk(gpu, tok_emb, cert_q, cert_meta, output_w, cert_q4, lane, anchor_tok, gh as u32)?;
        let topk = DF2_TOPK;
        let lists_stride = 2 * 4 * DF2_BLOCK * topk;
        let mut both_raw = vec![0u8; lists_stride + gh * DF2_RANK * 2];
        gpu.copy_d2h(self.sel_out_buf, &mut both_raw)?;
        let lists_raw = &both_raw[..2 * 4 * gh * topk];
        let proj_raw = &both_raw[lists_stride..];

        let vals: Vec<f32> = lists_raw[..4 * gh * topk]
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        let ids: Vec<u32> = lists_raw[4 * gh * topk..]
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        let proj: Vec<f32> = proj_raw
            .chunks_exact(2)
            .map(|c| half::bf16::from_le_bytes([c[0], c[1]]).to_f32())
            .collect();

        // Draw (k_draft draft + k_draft accept + (k_draft+1) residual/bonus) FP64 uniforms.
        let n_u = 3 * k_draft + 1;
        let mut rbytes = vec![0u8; n_u * 8];
        File::open("/dev/urandom")?.read_exact(&mut rbytes)?;
        let mut uniforms = Vec::with_capacity(n_u);
        for chunk in rbytes.chunks_exact(8) {
            let raw = u64::from_le_bytes(chunk.try_into().unwrap());
            uniforms.push((raw >> 11) as f64 / (1_u64 << 53) as f64);
        }

        let mut payload = vec![0u8; 6592];
        let mut drafts = Vec::with_capacity(k_draft);
        let mut prev = anchor_tok;
        let inv_t = 1.0 / (temp as f64);
        let mp = min_p as f64;

        for j in 0..k_draft {
            let row = j + 1;
            let h = &proj[row * DF2_RANK..(row + 1) * DF2_RANK];
            let pt = (prev as usize).min(VOCAB as usize - 1);
            let p_row = &self.sel_pred_host[pt * DF2_RANK..(pt + 1) * DF2_RANK];
            let mut ctx = [0.0f32; DF2_RANK];
            for i in 0..DF2_RANK {
                ctx[i] = p_row[i].to_f32() * h[i];
            }
            let r_ids = &ids[row * topk..(row + 1) * topk];
            let r_vals = &vals[row * topk..(row + 1) * topk];
            let mut cands: [(u32, f64); DF2_TOPK] = [(u32::MAX, f64::NEG_INFINITY); DF2_TOPK];
            let mut max_s = f64::NEG_INFINITY;
            let mut n_valid = 0usize;
            for m in 0..topk {
                let cid = r_ids[m];
                let u = r_vals[m];
                if cid >= VOCAB || !u.is_finite() {
                    continue;
                }
                let s_row = &self.sel_succ_host[cid as usize * DF2_RANK..(cid as usize + 1) * DF2_RANK];
                let mut dot = 0.0f32;
                for i in 0..DF2_RANK {
                    dot += ctx[i] * s_row[i].to_f32();
                }
                let sc = (u + dot) as f64;
                cands[n_valid] = (cid, sc);
                if sc > max_s {
                    max_s = sc;
                }
                n_valid += 1;
            }
            let mut probs = [0.0f64; DF2_TOPK];
            let mut sum_w = 0.0f64;
            for m in 0..n_valid {
                let w = ((cands[m].1 - max_s) * inv_t).exp();
                if w >= mp {
                    probs[m] = w;
                    sum_w += w;
                }
            }
            if sum_w <= 0.0 || !sum_w.is_finite() {
                // Degenerate fallback: point mass on top candidate.
                probs[0] = 1.0;
                sum_w = 1.0;
            }
            let inv_sum = 1.0 / sum_w;
            for m in 0..n_valid {
                probs[m] *= inv_sum;
            }
            // Draw draft token d_j from normalized q_j.
            let mut cut = uniforms[j];
            let mut chosen_idx = 0usize;
            for m in 0..n_valid {
                if probs[m] > 0.0 {
                    chosen_idx = m;
                    cut -= probs[m];
                    if cut < 0.0 {
                        break;
                    }
                }
            }
            let d_tok = cands[chosen_idx].0;
            let q_d = probs[chosen_idx];
            drafts.push(d_tok);
            prev = d_tok;

            // Pack spec_ids[j, 0..32] at offset 0 and spec_q[j, 0..32] at offset 2048.
            for m in 0..topk {
                let (cid, qv) = if m < n_valid && probs[m] > 0.0 {
                    (cands[m].0, probs[m])
                } else {
                    (u32::MAX, 0.0)
                };
                let ioff = (j * topk + m) * 4;
                payload[ioff..ioff + 4].copy_from_slice(&cid.to_le_bytes());
                let qoff = 2048 + (j * topk + m) * 8;
                payload[qoff..qoff + 8].copy_from_slice(&qv.to_le_bytes());
            }
            let coff = 6144 + j * 4;
            payload[coff..coff + 4].copy_from_slice(&d_tok.to_le_bytes());
            let cqoff = 6208 + j * 8;
            payload[cqoff..cqoff + 8].copy_from_slice(&q_d.to_le_bytes());
            let uaoff = 6336 + j * 8;
            payload[uaoff..uaoff + 8].copy_from_slice(&uniforms[k_draft + j].to_le_bytes());
        }
        for r in 0..=k_draft {
            let udoff = 6464 + r * 8;
            payload[udoff..udoff + 8].copy_from_slice(&uniforms[2 * k_draft + r].to_le_bytes());
        }
        gpu.copy_h2d(&payload, self.spec_buf)?;
        Ok(drafts)
    }

    /// Run one DFlash2 pass and expand a best-first DFS pre-order DraftTree of `max_rows` (<= 16)
    /// nodes, upload `tree_meta` (1280 B) to `tree_meta_dev` (plus random FP64 uniforms into
    /// `self.spec_buf + 6336` when `sample_temp.is_some()`), and return the tree node count `S`.
    #[allow(clippy::too_many_arguments)]
    pub fn propose_tree(
        &self,
        gpu: &dyn GpuBackend,
        tok_emb: P,
        cert_q: P,
        cert_meta: P,
        output_w: P,
        cert_q4: bool,
        lane: usize,
        anchor_tok: u32,
        max_rows: usize,
        max_depth: usize,
        sample_temp: Option<f32>,
        tree_meta_dev: P,
    ) -> Result<usize> {
        let gh = if max_depth <= 7 { 8usize } else { DF2_BLOCK };
        self.forward_to_topk(gpu, tok_emb, cert_q, cert_meta, output_w, cert_q4, lane, anchor_tok, gh as u32)?;
        let temp = sample_temp
            .map(|t| (t as f64) * self.tree_tau_sample)
            .unwrap_or(self.tree_tau)
            .max(0.05);
        let tree = self.build_tree_from_last(gpu, anchor_tok, max_rows, max_depth, temp, gh)?;
        let s = tree.tokens.len();
        ensure!((2..=DF2_BLOCK).contains(&s), "invalid draft tree size {s}");

        // Pack tree_meta [320 i32 = 1280 B]:
        //   [0..16]   parent[16]
        //   [16..32]  depth[16]
        //   [32..288] anc_list[16 * 16]
        //   [288..304] tree_toks[16]
        let mut meta = [0i32; 320];
        for i in 0..16 {
            meta[i] = -1;
        }
        for r in 0..s {
            meta[r] = tree.parent[r];
            meta[16 + r] = tree.depth[r] as i32;
            meta[288 + r] = tree.tokens[r] as i32;
            // Walk parent chain from r back to root 0 to build anc_list[r][0..=depth[r]].
            let mut path = Vec::with_capacity(tree.depth[r] as usize + 1);
            let mut cur = r as i32;
            while cur >= 0 {
                path.push(cur);
                cur = tree.parent[cur as usize];
            }
            path.reverse();
            for (d, &node) in path.iter().enumerate() {
                meta[32 + r * 16 + d] = node;
            }
        }
        let mbytes: Vec<u8> = meta.iter().flat_map(|v| v.to_le_bytes()).collect();
        gpu.copy_h2d(&mbytes, tree_meta_dev)?;

        if sample_temp.is_some() {
            // Upload 16 accept uniforms + 16 draw uniforms (256 B) to spec_buf + 6336.
            let mut rbytes = [0u8; 32 * 8];
            File::open("/dev/urandom")?.read_exact(&mut rbytes)?;
            let mut ubytes = [0u8; 32 * 8];
            for (i, ch) in rbytes.chunks_exact(8).enumerate() {
                let raw = u64::from_le_bytes(ch.try_into().unwrap());
                let u = (raw >> 11) as f64 / (1_u64 << 53) as f64;
                ubytes[i * 8..i * 8 + 8].copy_from_slice(&u.to_le_bytes());
            }
            gpu.copy_h2d(&ubytes, self.spec_buf.offset(6336))?;
        }
        Ok(s)
    }

    /// Build a best-first DFS pre-order DraftTree of up to `max_rows` (root included, <= 16)
    /// directly from the top-32 lattice already produced by `forward_to_topk`.
    pub fn build_tree_from_last(
        &self,
        gpu: &dyn GpuBackend,
        anchor_tok: u32,
        max_rows: usize,
        max_depth: usize,
        temp: f64,
        gh: usize,
    ) -> Result<DraftTree> {
        let k = DF2_TOPK;
        let lists_stride = 2 * 4 * DF2_BLOCK * k;
        let mut both_raw = vec![0u8; lists_stride + gh * DF2_RANK * 2];
        gpu.copy_d2h(self.sel_out_buf, &mut both_raw)?;
        let lists_raw = &both_raw[..2 * 4 * gh * k];
        let proj_raw = &both_raw[lists_stride..];

        let vals: Vec<f32> = lists_raw[..4 * gh * k]
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        let ids: Vec<u32> = lists_raw[4 * gh * k..]
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        let proj: Vec<f32> = proj_raw
            .chunks_exact(2)
            .map(|c| half::bf16::from_le_bytes([c[0], c[1]]).to_f32())
            .collect();

        let score = |depth_idx: usize, pred_tok: u32| -> Vec<(u32, f32)> {
            let row = depth_idx + 1;
            let h = &proj[row * DF2_RANK..(row + 1) * DF2_RANK];
            let pt = (pred_tok as usize).min(VOCAB as usize - 1);
            let p_row = &self.sel_pred_host[pt * DF2_RANK..(pt + 1) * DF2_RANK];
            let mut ctx = [0.0f32; DF2_RANK];
            for i in 0..DF2_RANK {
                ctx[i] = p_row[i].to_f32() * h[i];
            }
            let r_ids = &ids[row * k..(row + 1) * k];
            let r_vals = &vals[row * k..(row + 1) * k];
            let mut out = Vec::with_capacity(k);
            for (&cid, &u) in r_ids.iter().zip(r_vals.iter()) {
                if cid >= VOCAB || !u.is_finite() {
                    continue;
                }
                let s_row = &self.sel_succ_host[cid as usize * DF2_RANK..(cid as usize + 1) * DF2_RANK];
                let mut dot = 0.0f32;
                for i in 0..DF2_RANK {
                    dot += ctx[i] * s_row[i].to_f32();
                }
                out.push((cid, u + dot));
            }
            out
        };

        Ok(DraftTree::best_first(
            anchor_tok,
            max_rows.clamp(2, DF2_BLOCK),
            max_depth.clamp(1, DF2_BLOCK - 1),
            temp,
            score,
        ))
    }
}

#[allow(dead_code)]
#[derive(Clone, Debug)]
pub struct DraftTree {
    pub tokens: Vec<u32>,
    pub parent: Vec<i32>,
    pub depth: Vec<u8>,
    pub anc_mask: Vec<u16>,
}

#[allow(dead_code)]
#[derive(Clone, Copy)]
struct TreeCand {
    prob: f64,
    parent: usize,
    depth: usize,
    token: u32,
}
impl PartialEq for TreeCand {
    fn eq(&self, o: &Self) -> bool {
        self.cmp(o) == std::cmp::Ordering::Equal
    }
}
impl Eq for TreeCand {}
impl PartialOrd for TreeCand {
    fn partial_cmp(&self, o: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(o))
    }
}
impl Ord for TreeCand {
    fn cmp(&self, o: &Self) -> std::cmp::Ordering {
        self.prob
            .total_cmp(&o.prob)
            .then_with(|| o.depth.cmp(&self.depth))
            .then_with(|| o.token.cmp(&self.token))
    }
}

#[allow(dead_code)]
impl DraftTree {
    pub fn best_first<F>(
        anchor: u32,
        max_rows: usize,
        max_depth: usize,
        temp: f64,
        mut score: F,
    ) -> Self
    where
        F: FnMut(usize, u32) -> Vec<(u32, f32)>,
    {
        let mut nodes: Vec<(usize, usize, u32, f64)> = vec![(usize::MAX, 0, anchor, 1.0)];
        let mut children: Vec<Vec<usize>> = vec![Vec::new()];
        let mut heap: BinaryHeap<TreeCand> = BinaryHeap::new();
        let inv_t = 1.0 / temp.max(0.05);

        let push = |node: usize,
                    nodes: &[(usize, usize, u32, f64)],
                    heap: &mut BinaryHeap<TreeCand>,
                    score: &mut F| {
            let (_, depth, tok, prob) = nodes[node];
            if depth >= max_depth {
                return;
            }
            let cands = score(depth, tok);
            if cands.is_empty() {
                return;
            }
            let max_s = cands.iter().map(|&(_, s)| s).fold(f32::NEG_INFINITY, f32::max);
            let sum_e: f64 = cands
                .iter()
                .map(|&(_, s)| (((s - max_s) as f64) * inv_t).exp())
                .sum();
            if sum_e <= 0.0 || !sum_e.is_finite() {
                return;
            }
            for &(cid, s) in &cands {
                let p = prob * ((((s - max_s) as f64) * inv_t).exp() / sum_e);
                heap.push(TreeCand {
                    prob: p,
                    parent: node,
                    depth: depth + 1,
                    token: cid,
                });
            }
        };

        push(0, &nodes, &mut heap, &mut score);
        while nodes.len() < max_rows {
            let Some(c) = heap.pop() else { break };
            if children[c.parent].iter().any(|&ch| nodes[ch].2 == c.token) {
                continue;
            }
            let idx = nodes.len();
            nodes.push((c.parent, c.depth, c.token, c.prob));
            children.push(Vec::new());
            children[c.parent].push(idx);
            push(idx, &nodes, &mut heap, &mut score);
        }

        // Flatten in DFS pre-order so every parent precedes its children and first child is best.
        let mut tokens = Vec::with_capacity(nodes.len());
        let mut parent = Vec::with_capacity(nodes.len());
        let mut depth = Vec::with_capacity(nodes.len());
        let mut anc_mask = Vec::with_capacity(nodes.len());
        let mut stack: Vec<(usize, i32, u16)> = vec![(0, -1, 0u16)];
        while let Some((old_idx, new_par, par_mask)) = stack.pop() {
            let new_idx = tokens.len();
            let my_mask = par_mask | (1u16 << new_idx);
            tokens.push(nodes[old_idx].2);
            parent.push(new_par);
            depth.push(nodes[old_idx].1 as u8);
            anc_mask.push(my_mask);
            for &ch in children[old_idx].iter().rev() {
                stack.push((ch, new_idx as i32, my_mask));
            }
        }
        Self {
            tokens,
            parent,
            depth,
            anc_mask,
        }
    }

    pub fn walk(&self, target_picks: &[u32]) -> Vec<usize> {
        let mut path = vec![0usize];
        let mut cur = 0usize;
        loop {
            let want = target_picks[cur];
            let next = (cur + 1..self.tokens.len())
                .find(|&c| self.parent[c] == cur as i32 && self.tokens[c] == want);
            match next {
                Some(c) => {
                    path.push(c);
                    cur = c;
                }
                None => return path,
            }
        }
    }
}

