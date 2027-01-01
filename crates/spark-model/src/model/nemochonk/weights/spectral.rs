// SPDX-License-Identifier: AGPL-3.0-only
//! Spectral Conformal W1 Early-Exit basis builder and P16 packer (R=16, exact FP16 p_0).
//! Builds an orthonormal rank-16 subspace V [16, 768] per eligible MoE layer from either
//! an optional SPW1H001 empirical activation covariance file (NANO_SPECTRAL_HFILE)
//! or weight-space W_down * diag(norm_w^2) * W_down^T (zero external files).
use super::*;
use std::io::Read;

const SPEC_R: usize = 16;
const SPEC_Q: usize = 24; // oversampled subspace dimension for rapid convergence
const SPEC_D: usize = 768;

/// Load empirical H_w1 [n_layers, 768, 768] FP32 from a SPW1H001 file if provided.
fn load_hfile(root: &Path) -> Result<HashMap<usize, Vec<f32>>> {
    let path = match std::env::var("NANO_SPECTRAL_HFILE") {
        Ok(p) if !p.trim().is_empty() => std::path::PathBuf::from(p.trim()),
        _ => {
            let candidate = root.join("spectral_w1_hw1_v9.bin");
            if candidate.exists() {
                candidate
            } else {
                return Ok(HashMap::new());
            }
        }
    };
    let mut f = File::open(&path).with_context(|| format!("open spectral H file {:?}", path))?;
    let mut magic = [0u8; 8];
    f.read_exact(&mut magic)?;
    ensure!(&magic == b"SPW1H001", "bad spectral H magic in {:?}", path);
    let mut hdr = [0u8; 8];
    f.read_exact(&mut hdr)?;
    let n_layers = u32::from_le_bytes(hdr[0..4].try_into().unwrap()) as usize;
    let d = u32::from_le_bytes(hdr[4..8].try_into().unwrap()) as usize;
    ensure!(d == SPEC_D, "spectral H dim mismatch: {d} != {SPEC_D}");
    let mut lid_bytes = vec![0u8; n_layers * 4];
    f.read_exact(&mut lid_bytes)?;
    let lids: Vec<usize> = lid_bytes
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes(c.try_into().unwrap()) as usize)
        .collect();
    let mut out = HashMap::with_capacity(n_layers);
    let mut raw = vec![0u8; SPEC_D * SPEC_D * 4];
    for lid in lids {
        f.read_exact(&mut raw)?;
        let mat: Vec<f32> = raw
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        out.insert(lid, mat);
    }
    Ok(out)
}

/// Exact Jacobi eigensolver for a small symmetric q x q matrix (row-major).
/// Returns (eigenvalues, eigenvectors_as_rows [q][q]) sorted by descending eigenvalue.
fn jacobi_sym_eigh(mut a: Vec<f32>, q: usize) -> (Vec<f32>, Vec<f32>) {
    let mut v = vec![0.0f32; q * q];
    for i in 0..q {
        v[i * q + i] = 1.0;
    }
    for _ in 0..32 {
        let mut max_off = 0.0f32;
        for p in 0..q {
            for r in (p + 1)..q {
                let apq = a[p * q + r];
                if apq.abs() <= 1e-10 {
                    continue;
                }
                max_off = max_off.max(apq.abs());
                let app = a[p * q + p];
                let arr = a[r * q + r];
                let tau = (arr - app) / (2.0 * apq);
                let t = if tau >= 0.0 {
                    1.0 / (tau + (1.0 + tau * tau).sqrt())
                } else {
                    -1.0 / (-tau + (1.0 + tau * tau).sqrt())
                };
                let c = 1.0 / (1.0 + t * t).sqrt();
                let s = t * c;
                a[p * q + p] = app - t * apq;
                a[r * q + r] = arr + t * apq;
                a[p * q + r] = 0.0;
                a[r * q + p] = 0.0;
                for k in 0..q {
                    if k != p && k != r {
                        let akp = a[k * q + p];
                        let akr = a[k * q + r];
                        let np = c * akp - s * akr;
                        let nr = s * akp + c * akr;
                        a[k * q + p] = np;
                        a[p * q + k] = np;
                        a[k * q + r] = nr;
                        a[r * q + k] = nr;
                    }
                    let vkp = v[k * q + p];
                    let vkr = v[k * q + r];
                    v[k * q + p] = c * vkp - s * vkr;
                    v[k * q + r] = s * vkp + c * vkr;
                }
            }
        }
        if max_off <= 1e-9 {
            break;
        }
    }
    let mut order: Vec<usize> = (0..q).collect();
    order.sort_by(|&i, &j| {
        a[j * q + j]
            .partial_cmp(&a[i * q + i])
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    let evals: Vec<f32> = order.iter().map(|&i| a[i * q + i]).collect();
    let mut rows = vec![0.0f32; q * q];
    for (out_r, &col) in order.iter().enumerate() {
        for k in 0..q {
            rows[out_r * q + k] = v[k * q + col];
        }
    }
    (evals, rows)
}

/// Compute top-24 orthonormal eigenvectors V_all [24, 768] of symmetric PSD G [768, 768] on GPU
/// using oversampled subspace iteration (q=24, 30 steps) + exact 24x24 Rayleigh-Ritz Jacobi.
/// Writes the first `n_out` (16 or 24) rows to `v_out` and returns all 24 sorted eigenvalues.
pub(crate) fn topq_eigenvectors_gpu(
    gpu: &dyn GpuBackend,
    g_dev: P,
    q_dev: P,
    y_dev: P,
    v_out: P,
    n_out: usize,
) -> Result<Vec<f32>> {
    let mut q_init = vec![0.0f32; SPEC_Q * SPEC_D];
    for i in 0..SPEC_Q {
        for k in 0..SPEC_D {
            let x = ((i + 1) * (k + 1)) as f32 * 0.17320508 + (i as f32) * 1.13;
            q_init[i * SPEC_D + k] = x.sin() + 0.5 * (x * 2.31).cos();
        }
    }
    let init_bytes: &[u8] =
        unsafe { std::slice::from_raw_parts(q_init.as_ptr() as *const u8, q_init.len() * 4) };
    gpu.copy_h2d(init_bytes, q_dev)?;
    launch(
        gpu,
        "nano",
        "nano_spectral_mgs",
        [1, 1, 1],
        256,
        &[q_dev],
        &[SPEC_Q as u32],
    )?;

    for _ in 0..30 {
        launch(
            gpu,
            "nano",
            "nano_spectral_matvec",
            [SPEC_Q as u32, 3, 1],
            256,
            &[q_dev, g_dev, y_dev],
            &[],
        )?;
        launch(
            gpu,
            "nano",
            "nano_spectral_mgs",
            [1, 1, 1],
            256,
            &[y_dev],
            &[SPEC_Q as u32],
        )?;
        gpu.copy_d2d_async(y_dev, q_dev, SPEC_Q * SPEC_D * 4, gpu.default_stream())?;
    }
    launch(
        gpu,
        "nano",
        "nano_spectral_matvec",
        [SPEC_Q as u32, 3, 1],
        256,
        &[q_dev, g_dev, y_dev],
        &[],
    )?;
    gpu.synchronize(gpu.default_stream())?;

    let mut q_bytes = vec![0u8; SPEC_Q * SPEC_D * 4];
    let mut y_bytes = vec![0u8; SPEC_Q * SPEC_D * 4];
    gpu.copy_d2h(q_dev, &mut q_bytes)?;
    gpu.copy_d2h(y_dev, &mut y_bytes)?;
    let q_host: Vec<f32> = q_bytes
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
        .collect();
    let y_host: Vec<f32> = y_bytes
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
        .collect();

    let mut s_mat = vec![0.0f32; SPEC_Q * SPEC_Q];
    for i in 0..SPEC_Q {
        for j in i..SPEC_Q {
            let mut dot = 0.0f64;
            for k in 0..SPEC_D {
                dot += (y_host[i * SPEC_D + k] as f64) * (q_host[j * SPEC_D + k] as f64);
            }
            s_mat[i * SPEC_Q + j] = dot as f32;
            s_mat[j * SPEC_Q + i] = dot as f32;
        }
    }
    let (evals, u_rows) = jacobi_sym_eigh(s_mat, SPEC_Q);

    let mut v_host = vec![0.0f32; n_out * SPEC_D];
    for r in 0..n_out {
        for k in 0..SPEC_D {
            let mut sum = 0.0f64;
            for j in 0..SPEC_Q {
                sum += (u_rows[r * SPEC_Q + j] as f64) * (q_host[j * SPEC_D + k] as f64);
            }
            v_host[r * SPEC_D + k] = sum as f32;
        }
    }
    let v_bytes: &[u8] =
        unsafe { std::slice::from_raw_parts(v_host.as_ptr() as *const u8, v_host.len() * 4) };
    gpu.copy_h2d(v_bytes, v_out)?;
    launch(
        gpu,
        "nano",
        "nano_spectral_mgs",
        [1, 1, 1],
        256,
        &[v_out],
        &[n_out as u32],
    )?;
    gpu.synchronize(gpu.default_stream())?;
    Ok(evals)
}

#[cfg(test)]
pub(crate) fn top16_eigenvectors_gpu(
    gpu: &dyn GpuBackend,
    g_dev: P,
    q_dev: P,
    y_dev: P,
    v_out: P,
) -> Result<f32> {
    let evals = topq_eigenvectors_gpu(gpu, g_dev, q_dev, y_dev, v_out, SPEC_R)?;
    Ok(evals.iter().take(SPEC_R).map(|&e| e.max(0.0)).sum())
}

pub(super) fn build_spectral_w1(
    gpu: &dyn GpuBackend,
    weights: &mut Weights,
    blocks: &[Block],
    root: &Path,
    draft: bool,
) -> Result<()> {
    let c: f32 = std::env::var("NANO_SPECTRAL_C")
        .ok()
        .and_then(|v| v.parse::<f32>().ok())
        .unwrap_or(0.0);
    if c <= 0.0 {
        weights.spectral_c = 0.0;
        return Ok(());
    }
    weights.spectral_c = c;
    weights.spectral_tau_z = std::env::var("NANO_SPECTRAL_TAU_Z")
        .ok()
        .and_then(|v| v.parse::<f32>().ok())
        .unwrap_or(0.0);
    let min_layer: usize = std::env::var("NANO_SPECTRAL_MIN_LAYER")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .unwrap_or(9); // Skip layers 5 & 7 (26/28 deep MoE layers, higher sparsity!)

    let hmap = load_hfile(root)?;
    let g_dev = gpu.alloc(SPEC_D * SPEC_D * 4)?;
    let q_dev = gpu.alloc(SPEC_Q * SPEC_D * 4)?;
    let y_dev = gpu.alloc(SPEC_Q * SPEC_D * 4)?;
    let v_all = gpu.alloc(SPEC_Q * SPEC_D * 4)?;
    let stats_dev = gpu.alloc(10 * 4)?;

    let mut targets: Vec<(String, Option<usize>)> = blocks
        .iter()
        .filter(|b| b.ffn == Some(b'E') && b.idx >= min_layer)
        .map(|b| (format!("layers.{}", b.ffn_key()), Some(b.idx)))
        .collect();
    if draft && std::env::var("NANO_SPECTRAL_MTP").as_deref() != Ok("0") {
        targets.push(("mtp_layers.0".to_string(), None));
    }

    let mut g_host_buf = vec![0u8; SPEC_D * SPEC_D * 4];
    let mut h_hits = 0usize;
    for (prefix, lid_opt) in targets {
        let tr_g: f32 = if let Some(h_mat) = lid_opt.and_then(|lid| hmap.get(&lid)) {
            h_hits += 1;
            let h_bytes: &[u8] =
                unsafe { std::slice::from_raw_parts(h_mat.as_ptr() as *const u8, h_mat.len() * 4) };
            gpu.copy_h2d(h_bytes, g_dev)?;
            (0..SPEC_D).map(|i| h_mat[i * SPEC_D + i].max(0.0)).sum()
        } else {
            let w_down = weights.at(&format!("{prefix}.routed_expert_down_proj.weight"));
            let norm_w = weights.at(&format!("{prefix}.shortcut_moe_pre_norm.weight"));
            launch(
                gpu,
                "nano",
                "nano_spectral_gram_bf16",
                [48, 48, 1],
                256,
                &[w_down, norm_w, g_dev],
                &[],
            )?;
            gpu.copy_d2h(g_dev, &mut g_host_buf)?;
            (0..SPEC_D)
                .map(|i| {
                    let off = (i * SPEC_D + i) * 4;
                    f32::from_le_bytes(g_host_buf[off..off + 4].try_into().unwrap()).max(0.0)
                })
                .sum()
        };
        let evals = topq_eigenvectors_gpu(gpu, g_dev, q_dev, y_dev, v_all, SPEC_Q)?;
        let v_dev = gpu.alloc(SPEC_R * SPEC_D * 4)?;
        gpu.copy_d2d_async(v_all, v_dev, SPEC_R * SPEC_D * 4, gpu.default_stream())?;

        let sum16: f32 = evals.iter().take(SPEC_R).map(|&e| e.max(0.0)).sum();
        let sum24: f32 = evals.iter().take(SPEC_Q).map(|&e| e.max(0.0)).sum();
        let tr_a = tr_g.max(sum24);
        let tr_p16 = (tr_a - sum16).max(1e-12);
        let tr_tail24 = (tr_a - sum24).max(0.0);
        let mut stats = [0.0f32; 10];
        for j in 0..8 {
            stats[j] = evals[SPEC_R + j].max(0.0);
        }
        stats[8] = tr_p16;
        stats[9] = tr_tail24 / ((SPEC_D - SPEC_Q) as f32);
        let st_bytes: &[u8] =
            unsafe { std::slice::from_raw_parts(stats.as_ptr() as *const u8, stats.len() * 4) };
        gpu.copy_h2d(st_bytes, stats_dev)?;

        let p16 = gpu.alloc(512 * 4096 * 16)?;
        let w1 = weights.at(&format!("{prefix}.experts.w1.weight"));
        let s1 = weights.at(&format!("{prefix}.experts.w1.weight_scale"));
        let stats_ptr = if c >= 27.4 { P::NULL } else { stats_dev };
        launch(
            gpu,
            "nano",
            "nano_spectral_pack_w1",
            [512, 512, 1],
            256,
            &[w1, s1, v_all, stats_ptr, p16],
            &[],
        )?;
        weights.spectral_w1.insert(prefix, (v_dev, p16));
    }
    gpu.synchronize(gpu.default_stream())?;
    let _ = h_hits;
    gpu.free(stats_dev)?;
    gpu.free(v_all)?;
    gpu.free(g_dev)?;
    gpu.free(q_dev)?;
    gpu.free(y_dev)?;
    Ok(())
}
