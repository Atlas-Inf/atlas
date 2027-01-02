// SPDX-License-Identifier: AGPL-3.0-only
use super::*;

impl Weights {
    pub fn load(
        gpu: &dyn GpuBackend,
        root: &Path,
        blocks: &[Block],
        fast: bool,
        turbo: bool,
        draft: bool,
        options: &Schedule,
    ) -> Result<Self> {
        let cfg: serde_json::Value =
            serde_json::from_reader(File::open(root.join("params.json"))?)?;
        ensure!(
            cfg["hybrid_layer_pattern"] == PATTERN
                && cfg["dim"] == 3072
                && cfg["vocab_size"] == VOCAB
                && cfg["gdp"]["num_householder"] == 3
                && cfg["moe"]["router_bias_space"] == "score"
                && cfg["converted"]["PackMxfp4RoutedExperts"] == true,
            "expected Nano MXFP4 Preview"
        );
        let mut l = Loader {
            gpu,
            slots: HashMap::new(),
            weights: Weights {
                ptrs: HashMap::new(),
                mx: HashMap::new(),
                mx_col: HashMap::new(),
                bf16_col: HashMap::new(),
                dense: HashMap::new(),
                nv4: HashMap::new(),
                nv4_scale: HashMap::new(),
                nv4_tiled: HashMap::new(),
                nv4_col: HashMap::new(),
                gdp_qkv_fused: HashMap::new(),
                sparse_qkv_fused: HashMap::new(),
                router_mx: HashMap::new(),
                w4a4_gdp: options.nv4 && std::env::var("NANO_W4A4_GDP").as_deref() != Ok("0"),
                w4a4_gdp_min_layer: std::env::var("NANO_W4A4_GDP_MIN_LAYER")
                    .ok()
                    .and_then(|v| v.parse::<usize>().ok())
                    .unwrap_or(0),
                w4a4_ffn: if options.nv4 {
                    std::env::var("NANO_NV4_W4A4_FFN")
                        .ok()
                        .and_then(|v| v.parse::<u8>().ok())
                        .unwrap_or(2)
                } else {
                    0
                },
                w4a4_2term: if options.nv4 {
                    std::env::var("NANO_W4A4_2TERM")
                        .ok()
                        .and_then(|v| v.parse::<u8>().ok())
                        .unwrap_or(3)
                } else {
                    0
                },
                tiled: options.tiled || options.nv4,
                w2_col: false,
                spectral_w1: HashMap::new(),
                spectral_c: 0.0,
                spectral_tau_z: 0.0,
                fp8: HashMap::new(),
                shapes: HashMap::new(),
            },
        };
        for name in ["tok_embeddings.weight", "output.weight"] {
            l.bf(name, &[VOCAB as usize, 3072])?;
        }
        l.bf("norm.weight", &[3072])?;
        l.bf("wide_residual_readout.read_logit", &[3])?;
        for b in blocks {
            l.block(b, false)?;
        }
        if draft {
            let b = Block {
                idx: 0,
                sparse: true,
                ffn: Some(b'E'),
            };
            l.block(&b, true)?;
            for name in ["mtp_norm", "mtp_norm_e", "mtp_norm_h"] {
                l.bf(&format!("{name}.weight"), &[3072])?;
            }
            l.linear("mtp_linear", 3072, 6144, true)?;
        }
        let scales: Vec<_> = l
            .slots
            .iter()
            .filter_map(|(key, slot)| {
                key.strip_suffix(".qscale_weight")
                    .map(|k| (k.to_string(), slot.dims.iter().product::<usize>()))
            })
            .collect();
        for i in 1..=4 {
            l.upload(&root.join(format!("consolidated-{i:05}-of-00004.safetensors")))?;
        }
        ensure!(
            l.slots.is_empty(),
            "missing {:?}",
            l.slots.keys().take(4).collect::<Vec<_>>()
        );
        let mut weights = l.weights;
        // Pack fused [w_beta (72x3072); w_decay (24x3072)] = [96, 3072] BF16 per GDP layer (~18.8 MB total)
        // so prefill reads t(2) ONCE instead of TWICE per GDP layer (-30 ms at 32K, -240 ms at 262K).
        if options.width > 8 {
            let stream = gpu.default_stream();
            for b in blocks.iter().filter(|b| !b.sparse) {
                let wb = weights.at(&format!("layers.{}.attention.w_beta.weight", b.idx));
                let wd = weights.at(&format!("layers.{}.attention.w_decay.weight", b.idx));
                let wbd = gpu.alloc(128 * 3072 * 2)?;
                gpu.memset_async(wbd.offset(96 * 3072 * 2), 0, 32 * 3072 * 2, stream)?;
                gpu.copy_d2d_async(wb, wbd, 72 * 3072 * 2, stream)?;
                gpu.copy_d2d_async(wd, wbd.offset(72 * 3072 * 2), 24 * 3072 * 2, stream)?;
                weights
                    .ptrs
                    .insert(format!("layers.{}.attention.w_bd.weight", b.idx), wbd);
            }
            gpu.synchronize(stream)?;
        }
        if options.nv4 {
            // Build Spectral Conformal W1 basis + P16 descriptors BEFORE routed_expert_down_proj
            // is quantized to NVFP4 (so zero-file W_down SVD sees exact BF16 weights).
            spectral::build_spectral_w1(gpu, &mut weights, blocks, root, draft)?;
            // Hybrid Spark v0.6.0 mode:
            // Decode/verify uses pure chunk-tiled MSE-NVFP4 across ALL 32 GDP layers,
            // ALL 4 Dense FFNs, ALL 36 Shared Experts, ALL 36 Routed Bottlenecks, and MTP
            // (zero decode MXFP8 tax on non-attention layers; 8 sparse attention layers stay MXFP8).
            // Wide prefill / Prompt NLL uses dual-resident MXFP8 on the NLL-sensitive layers
            // selected by NANO_PREFILL_MX (default 7 = 32 gdp.wo + 4 dense FFNs + 36 routed proj;
            // bit 3 = all 36 shared experts, bit 4 = shared experts < 10, bit 5 = GDP qkv < 6).
            let nv4_ext: u8 = std::env::var("NANO_NV4_EXT")
                .ok()
                .and_then(|v| v.parse::<u8>().ok())
                .unwrap_or(7);
            let prefill_mx: u8 = std::env::var("NANO_PREFILL_MX")
                .ok()
                .and_then(|v| v.parse::<u8>().ok())
                .unwrap_or(7);
            let shared_min_layer: usize = std::env::var("NANO_NV4_SHARED_MIN_LAYER")
                .ok()
                .and_then(|v| v.parse::<usize>().ok())
                .unwrap_or(0);
            let prefill_mx_sh_max: usize = std::env::var("NANO_PREFILL_MX_SH_MAX")
                .ok()
                .and_then(|v| v.parse::<usize>().ok())
                .unwrap_or(99);
            let prefill_mx_wo_max: usize = std::env::var("NANO_PREFILL_MX_WO_MAX")
                .ok()
                .and_then(|v| v.parse::<usize>().ok())
                .unwrap_or(99);
            let prefill_mx_rt_max: usize = std::env::var("NANO_PREFILL_MX_RT_MAX")
                .ok()
                .and_then(|v| v.parse::<usize>().ok())
                .unwrap_or(99);
            let prefill_mx_dense_max: usize = std::env::var("NANO_PREFILL_MX_DENSE_MAX")
                .ok()
                .and_then(|v| v.parse::<usize>().ok())
                .unwrap_or(99);
            let nv4_sparse_attn = std::env::var("NANO_NV4_SPARSE_ATTN").as_deref() != Ok("0");
            let mtp_nv4 = draft && std::env::var("NANO_MTP_NV4").as_deref() != Ok("0");
            let mut mx_shapes = Vec::new();
            for (base, blocks_cnt) in scales {
                let key = format!("{base}.weight");
                let s = weights
                    .ptrs
                    .remove(&format!("{base}.qscale_weight"))
                    .unwrap();
                let is_mtp = key.starts_with("mtp_");
                let layer_idx = key
                    .strip_prefix("layers.")
                    .and_then(|rest| rest.split('.').next())
                    .and_then(|n| n.parse::<usize>().ok())
                    .unwrap_or(0);
                let is_shared = key.starts_with("layers.") && key.contains(".shared_experts.");
                let is_dense_ffn = key.starts_with("layers.") && key.contains(".ffn.ffn.");
                let is_sparse_attn = key.starts_with("layers.")
                    && key.contains(".attention.")
                    && !key.contains(".indexer.");
                let use_nv4 = (is_mtp && mtp_nv4)
                    || (is_sparse_attn && nv4_sparse_attn)
                    || (is_shared && (nv4_ext & 1) != 0 && layer_idx >= shared_min_layer)
                    || (is_dense_ffn && (nv4_ext & 2) != 0)
                    || ((nv4_ext & 8) != 0
                        && (key.starts_with("layers.2.ffn.ffn.")
                            || key.starts_with("layers.3.ffn.ffn.")))
                    || ((nv4_ext & 16) != 0
                        && (key.starts_with("layers.1.ffn.ffn.")
                            || key.starts_with("layers.2.ffn.ffn.")
                            || key.starts_with("layers.3.ffn.ffn.")));
                let dual_mx = !is_mtp
                    && ((is_sparse_attn && nv4_sparse_attn)
                        || (is_dense_ffn
                            && (prefill_mx & 2) != 0
                            && layer_idx < prefill_mx_dense_max)
                        || (is_shared
                            && ((prefill_mx & 8) != 0
                                || ((prefill_mx & 16) != 0 && layer_idx < 10)
                                || ((prefill_mx & 64) != 0
                                    && key.ends_with(".w1.weight")
                                    && layer_idx < prefill_mx_sh_max)
                                || ((prefill_mx & 128) != 0 && key.ends_with(".w2.weight")))));
                if use_nv4 && dual_mx {
                    let (n, k) = weights.shapes[&key];
                    quantize_nv4_dual_mx(gpu, &mut weights, key, n, k, Some((s, blocks_cnt)))?;
                } else if use_nv4 {
                    let (n, k) = weights.shapes[&key];
                    quantize_nv4_mse(gpu, &mut weights, key, n, k)?;
                } else {
                    let count = pack_mx(gpu, &mut weights, key.clone(), s, blocks_cnt)?;
                    mx_shapes.push((key, count));
                }
                gpu.free(s)?;
            }
            for b in blocks {
                if b.sparse
                    && options.width > 8
                    && std::env::var("NANO_FUSE_SPARSE_QKV").as_deref() != Ok("0")
                {
                    let att = format!("layers.{}.attention", b.idx);
                    let parts: [(&str, usize); 3] = [("wq", 4096), ("wk", 256), ("wv", 256)];
                    if parts
                        .iter()
                        .all(|(nm, _)| weights.fp8.contains_key(&format!("{att}.{nm}.weight")))
                    {
                        let n_tot: usize = 4608;
                        let inner: usize = 3072 / 32;
                        let w_all = gpu.alloc(n_tot * 3072)?;
                        let sf_all = gpu.alloc(n_tot * inner)?;
                        let stream = gpu.default_stream();
                        let mut row_off = 0usize;
                        for &(nm, nrows) in &parts {
                            let (wp, sfp) = weights.fp8[&format!("{att}.{nm}.weight")];
                            gpu.copy_d2d_async(
                                wp,
                                w_all.offset(row_off * 3072),
                                nrows * 3072,
                                stream,
                            )?;
                            gpu.copy_d2d_async(
                                sfp,
                                sf_all.offset(row_off * inner),
                                nrows * inner,
                                stream,
                            )?;
                            row_off += nrows;
                        }
                        gpu.synchronize(stream)?;
                        weights.sparse_qkv_fused.insert(att, (w_all, sf_all));
                    }
                }
                if !b.sparse {
                    for (name, n, k) in GDP_PROJ {
                        let key = format!("layers.{}.attention.{name}.weight", b.idx);
                        let dual_mx =
                            (name == "wo" && (prefill_mx & 1) != 0 && b.idx < prefill_mx_wo_max)
                                || (name != "wo" && (prefill_mx & 32) != 0 && b.idx < 6);
                        if dual_mx {
                            quantize_nv4_dual_mx(gpu, &mut weights, key, n, k, None)?;
                        } else {
                            quantize_nv4_mse(gpu, &mut weights, key, n, k)?;
                        }
                    }
                    let wbd_src_key = format!("layers.{}.attention.w_bd.weight", b.idx);
                    if weights.has(&wbd_src_key)
                        && std::env::var("NANO_WBD_NV4").as_deref() != Ok("0")
                    {
                        let wbd_nv4_key = format!("layers.{}.attention.w_bd_nv4.weight", b.idx);
                        let wbd_copy = gpu.alloc(128 * 3072 * 2)?;
                        gpu.copy_d2d_async(
                            weights.at(&wbd_src_key),
                            wbd_copy,
                            128 * 3072 * 2,
                            gpu.default_stream(),
                        )?;
                        weights.ptrs.insert(wbd_nv4_key.clone(), wbd_copy);
                        quantize_nv4_mse(gpu, &mut weights, wbd_nv4_key, 128, 3072)?;
                    }
                    // Fuse [wq(3072); wk(9216); wv(4608); wo_gate(1536); w_bd_nv4(128)] -> single
                    // [18560, 3072] NVFP4 GEMM for wide prefill (4x less x_nvfp4 reads, 1 launch vs 5).
                    if options.width > 8 && std::env::var("NANO_FUSE_GDP_QKV").as_deref() != Ok("0")
                    {
                        let att = format!("layers.{}.attention", b.idx);
                        let parts: [(&str, usize); 5] = [
                            ("wq", 3072),
                            ("wk", 9216),
                            ("wv", 4608),
                            ("wo_gate", 1536),
                            ("w_bd_nv4", 128),
                        ];
                        let all_nv4 = parts.iter().all(|(nm, _)| {
                            let k = format!("{att}.{nm}.weight");
                            weights.nv4.contains_key(&k) && !weights.fp8.contains_key(&k)
                        });
                        if all_nv4 {
                            let n_tot: usize = 18560;
                            let inner: usize = 3072 / 16;
                            let w_all = gpu.alloc(n_tot * 3072 / 2)?;
                            let sf_rm = gpu.alloc(n_tot * inner)?;
                            let sf_lt = gpu.alloc(n_tot * inner)?;
                            let stream = gpu.default_stream();
                            let mut row_off = 0usize;
                            for &(nm, nrows) in &parts {
                                let k = format!("{att}.{nm}.weight");
                                gpu.copy_d2d_async(
                                    weights.at(&k),
                                    w_all.offset(row_off * (3072 / 2)),
                                    nrows * (3072 / 2),
                                    stream,
                                )?;
                                gpu.copy_d2d_async(
                                    weights.nv4[&k],
                                    sf_rm.offset(row_off * inner),
                                    nrows * inner,
                                    stream,
                                )?;
                                row_off += nrows;
                            }
                            launch(
                                gpu,
                                "mxfp8_act_quant",
                                "mxfp8_lt_scale_tile",
                                [(n_tot * inner).div_ceil(256) as u32, 1, 1],
                                256,
                                &[sf_rm, sf_lt],
                                &[n_tot as u32, inner as u32, inner as u32, inner as u32],
                            )?;
                            gpu.synchronize(stream)?;
                            gpu.free(sf_rm)?;
                            let s2_q = weights.nv4_scale[&format!("{att}.wq.weight")];
                            let s2_k = weights.nv4_scale[&format!("{att}.wk.weight")];
                            let s2_v = weights.nv4_scale[&format!("{att}.wv.weight")];
                            let s2_g = weights.nv4_scale[&format!("{att}.wo_gate.weight")];
                            let s2_bd = weights.nv4_scale[&format!("{att}.w_bd_nv4.weight")];
                            weights.gdp_qkv_fused.insert(
                                att,
                                (
                                    w_all,
                                    sf_lt,
                                    s2_v,
                                    [s2_q / s2_v, s2_k / s2_v, s2_g / s2_v, s2_bd / s2_v],
                                ),
                            );
                        }
                    }
                }
                if b.ffn == Some(b'E') {
                    let f = b.ffn_key();
                    if options.width > 8 && std::env::var("NANO_MX_ROUTER").as_deref() != Ok("0") {
                        let gkey = format!("layers.{f}.gate.weight");
                        let old = weights.at(&gkey);
                        let (gn, gk) = (512usize, 3072usize);
                        let blocks_cnt = gn * gk / 32;
                        let (q_mx, e_mx, sf_lt) = (
                            gpu.alloc(gn * gk)?,
                            gpu.alloc(blocks_cnt)?,
                            gpu.alloc(blocks_cnt)?,
                        );
                        KernelLaunch::new(gpu, gpu.kernel("mxfp8_gemv", "mxfp8_quantize_bf16")?)
                            .grid([blocks_cnt.div_ceil(256) as u32, 1, 1])
                            .block([256, 1, 1])
                            .arg_ptr(old)
                            .arg_ptr(q_mx)
                            .arg_ptr(e_mx)
                            .arg_u64(blocks_cnt as u64)
                            .launch(gpu.default_stream())?;
                        launch(
                            gpu,
                            "mxfp8_act_quant",
                            "mxfp8_lt_scale_tile",
                            [blocks_cnt.div_ceil(256) as u32, 1, 1],
                            256,
                            &[e_mx, sf_lt],
                            &[
                                gn as u32,
                                (gk / 32) as u32,
                                (gk / 32) as u32,
                                (gk / 32) as u32,
                            ],
                        )?;
                        gpu.synchronize(gpu.default_stream())?;
                        gpu.free(e_mx)?;
                        weights.router_mx.insert(gkey, (q_mx, sf_lt));
                    }
                    for (name, n, k) in ROUTED_PROJ {
                        let key = format!("layers.{f}.{name}.weight");
                        if (nv4_ext & 4) != 0 && (prefill_mx & 4) != 0 && b.idx < prefill_mx_rt_max
                        {
                            quantize_nv4_dual_mx(gpu, &mut weights, key, n, k, None)?;
                        } else if (nv4_ext & 4) != 0 {
                            quantize_nv4_mse(gpu, &mut weights, key, n, k)?;
                        } else {
                            quantize_mxfp8(gpu, &mut weights, key.clone(), n, k)?;
                            mx_shapes.push((key, n * k));
                        }
                    }
                }
            }
            if draft {
                for (name, n, k) in ROUTED_PROJ {
                    let key = format!("mtp_layers.0.{name}.weight");
                    if mtp_nv4 {
                        quantize_nv4_mse(gpu, &mut weights, key, n, k)?;
                    } else {
                        quantize_mxfp8(gpu, &mut weights, key.clone(), n, k)?;
                        mx_shapes.push((key, n * k));
                    }
                }
                if weights.has("mtp_fc_3tap.weight") {
                    let key = "mtp_fc_3tap.weight".to_string();
                    quantize_mxfp8(gpu, &mut weights, key.clone(), 3072, 9216)?;
                    mx_shapes.push((key, 3072 * 9216));
                }
            }
            quantize_output_lm_head(gpu, &mut weights)?;
            finalize_mx(gpu, &mut weights, &mx_shapes, true, true, false)?;
            return Ok(weights);
        }
        let mut shapes = Vec::new();
        for (base, blocks_cnt) in scales {
            let key = format!("{base}.weight");
            let s = weights
                .ptrs
                .remove(&format!("{base}.qscale_weight"))
                .unwrap();
            if fast || (draft && key.starts_with("mtp_")) {
                let count = pack_mx(gpu, &mut weights, key.clone(), s, blocks_cnt)?;
                shapes.push((key, count));
            }
            gpu.free(s)?;
        }
        if !fast && draft {
            for (name, n, k) in ROUTED_PROJ {
                let key = format!("mtp_layers.0.{name}.weight");
                quantize_mxfp8(gpu, &mut weights, key.clone(), n, k)?;
                shapes.push((key, n * k));
            }
            weights.tiled = true;
            finalize_mx(gpu, &mut weights, &shapes, true, true, false)?;
            return Ok(weights);
        }
        if turbo {
            for b in blocks.iter().filter(|b| !b.sparse) {
                for (name, n, k) in GDP_PROJ {
                    let key = format!("layers.{}.attention.{name}.weight", b.idx);
                    quantize_mxfp8(gpu, &mut weights, key.clone(), n, k)?;
                    shapes.push((key, n * k));
                }
            }
        }
        finalize_mx(
            gpu,
            &mut weights,
            &shapes,
            options.fp8,
            options.tiled,
            options.width > 8,
        )?;
        Ok(weights)
    }
}
