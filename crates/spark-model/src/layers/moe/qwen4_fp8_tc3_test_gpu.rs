// SPDX-License-Identifier: AGPL-3.0-only

//! gfx1151 GPU oracle for the native block-128 FP8 Qwen4-35B-A3B persistent
//! TC3 MoE. Directly launches `qwen4_moe_c8_tc3_plan128` +
//! `qwen4_moe_fp8_tc3[_nc]` over rows 1, 2, 8, 16, 32 and 64, then compares
//! every BF16 down output with a host FP32 two-level block-scale oracle that
//! mirrors the kernel's BF16 gate/up and activation rounding.
//!
//!   cargo test --release -p spark-model --lib qwen4_fp8_tc3 -- --ignored --nocapture --test-threads=1

use anyhow::{Context, Result, ensure};
use spark_runtime::cuda_backend::AtlasCudaBackend;
use spark_runtime::gpu::{DevicePtr, GpuBackend, KernelHandle};
use spark_runtime::kernel_args::KernelLaunch;
use std::time::Instant;

use crate::layers::ops::QWEN4EXP_MOE_UNITS_WS_BYTES;

const H: usize = 2048;
const I: usize = 512;
const E: usize = 256;
const TOP_K: usize = 8;
const MAX_ROWS: usize = 64;
const MAX_SLOTS: usize = MAX_ROWS * TOP_K;
const ROWS: [usize; 6] = [1, 2, 8, 16, 32, 64];
const TIMED_ROWS: [usize; 4] = [1, 8, 32, 64];

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }
}

fn bf16_bits(x: f32) -> u16 {
    let b = x.to_bits();
    ((b + 0x7fff + ((b >> 16) & 1)) >> 16) as u16
}

fn bf16_round(x: f32) -> f32 {
    f32::from_bits(u32::from(bf16_bits(x)) << 16)
}

fn bf16_value(bits: u16) -> f32 {
    f32::from_bits(u32::from(bits) << 16)
}

fn bf16_ulp(a: u16, b: u16) -> u32 {
    let ord = |x: u16| -> i32 {
        let x = i32::from(x);
        if x & 0x8000 != 0 {
            0x8000 - (x & 0x7fff)
        } else {
            x
        }
    };
    (ord(a) - ord(b)).unsigned_abs()
}

fn e4m3(b: u8) -> f32 {
    let sign = if b & 0x80 != 0 { -1.0f32 } else { 1.0 };
    let exp = (b >> 3) & 0x0f;
    let man = f32::from(b & 7) / 8.0;
    let mag = if exp == 0 {
        man * 2f32.powi(-6)
    } else {
        (1.0 + man) * 2f32.powi(i32::from(exp) - 7)
    };
    if b & 0x7f == 0x7f { 0.0 } else { sign * mag }
}

fn words<T: Copy>(v: &[T]) -> &[u8] {
    // SAFETY: plain-old-data slices read as bytes for upload.
    unsafe { std::slice::from_raw_parts(v.as_ptr().cast(), std::mem::size_of_val(v)) }
}

fn upload(gpu: &dyn GpuBackend, bytes: &[u8]) -> Result<DevicePtr> {
    let p = gpu.alloc(bytes.len().max(1))?;
    gpu.copy_h2d(bytes, p)?;
    Ok(p)
}

struct Weights {
    gate: Vec<u8>,
    up: Vec<u8>,
    down: Vec<u8>,
    gate_scales: Vec<f32>,
    up_scales: Vec<f32>,
    down_scales: Vec<f32>,
}

impl Weights {
    fn random(rng: &mut Rng) -> Self {
        let proj = |rng: &mut Rng, signed_experts: bool| {
            let mut out = Vec::with_capacity(E * I * H);
            for _e in 0..E {
                // One random sign per gate/up expert keeps every dot product
                // single-signed beneath positive inputs: gate and up have the
                // same sign, so SwiGLU activations stay positive and the down
                // oracle remains free of cancellation. The bytes still exercise
                // negative E4M3 decoding, zero, every mantissa pattern and both
                // clamped tails; mixed-sign cancellation is a host-reduction
                // modelling problem, not a kernel control-flow dimension.
                let sign = if signed_experts && rng.below(2) == 1 {
                    0x80
                } else {
                    0
                };
                for _ in 0..I * H {
                    let b = if rng.below(16) == 0 {
                        0
                    } else {
                        // Normal E4M3 values in a bounded exponent range. Their
                        // products with the quantized BF16 inputs below are
                        // exactly representable and exactly summed in FP32,
                        // making the host oracle independent of tensor-core
                        // reduction order.
                        sign | (((5 + rng.below(4)) as u8) << 3) | rng.below(8) as u8
                    };
                    out.push(b);
                }
            }
            out
        };
        let scales = |rng: &mut Rng, blocks: usize| {
            (0..E * blocks)
                .map(|_| 0.015625f32 * (1u32 << rng.below(3)) as f32)
                .collect::<Vec<f32>>()
        };
        Self {
            gate: proj(rng, true),
            up: proj(rng, true),
            down: proj(rng, false),
            gate_scales: scales(rng, (I / 128) * (H / 128)),
            up_scales: scales(rng, (I / 128) * (H / 128)),
            down_scales: scales(rng, (H / 128) * (I / 128)),
        }
    }

    fn table(&self, e: usize, n: usize, k: usize, kind: usize) -> (&[u8], &[f32]) {
        let (w, s) = match kind {
            0 => (&self.gate, &self.gate_scales),
            1 => (&self.up, &self.up_scales),
            _ => (&self.down, &self.down_scales),
        };
        let wb = n * k;
        let sb = (n / 128) * (k / 128);
        (&w[e * wb..(e + 1) * wb], &s[e * sb..(e + 1) * sb])
    }
}

/// FP32 two-level block-scale dot product. `w` is `[n,k]`, scales
/// `[n/128,k/128]`; the BF16 activation values are already exact in `x`.
fn dot128(x: &[f32], w: &[u8], scales: &[f32], k: usize, j: usize) -> f32 {
    let row = &w[j * k..(j + 1) * k];
    let mut outer = 0.0f32;
    for kb in 0..k / 128 {
        // One pairwise-reduced 16-wide dot per WMMA K step, then the eight
        // K-step partials in order: the closest host model of the gfx1151
        // tensor-core reduction tree inside one 128-K scale block.
        let mut inner = 0.0f32;
        for k16 in 0..8 {
            let base = kb * 128 + k16 * 16;
            let mut p = [0.0f32; 16];
            for kk in 0..16 {
                p[kk] = x[base + kk] * e4m3(row[base + kk]);
            }
            let mut width = 16usize;
            while width > 1 {
                for i in 0..width / 2 {
                    p[i] = p[2 * i] + p[2 * i + 1];
                }
                width /= 2;
            }
            inner += p[0];
        }
        outer += inner * scales[(j / 128) * (k / 128) + kb];
    }
    outer
}

struct OracleInput<'a> {
    input: &'a [u16],
    indices: &'a [u32],
    weights: &'a Weights,
}

/// One routed slot's down row. Returns both the clamped and unclamped BF16
/// output rows, exactly mirroring the kernels' intermediate BF16 rounding.
fn oracle_slot(q: usize, inp: &OracleInput<'_>, clamped: &mut [u16], unclamped: &mut [u16]) {
    let token = q / TOP_K;
    let e = inp.indices[q] as usize;
    let x: Vec<f32> = inp.input[token * H..(token + 1) * H]
        .iter()
        .map(|&b| bf16_value(b))
        .collect();
    let (gw, gs) = inp.weights.table(e, I, H, 0);
    let (uw, us) = inp.weights.table(e, I, H, 1);
    let (dw, ds) = inp.weights.table(e, H, I, 2);
    let mut ac = vec![0.0f32; I];
    let mut an = vec![0.0f32; I];
    for j in 0..I {
        let g = bf16_round(dot128(&x, gw, gs, H, j));
        let u = bf16_round(dot128(&x, uw, us, H, j));
        let (gc, uc) = (g.min(10.0), u.clamp(-10.0, 10.0));
        ac[j] = bf16_round((gc / (1.0 + (-gc).exp())) * uc);
        an[j] = bf16_round((g / (1.0 + (-g).exp())) * u);
    }
    for (which, act) in [(clamped, &ac), (unclamped, &an)] {
        for j in 0..H {
            which[j] = bf16_bits(dot128(act, dw, ds, I, j));
        }
    }
}

fn oracle(inp: &OracleInput<'_>, slots: usize) -> (Vec<u16>, Vec<u16>) {
    let mut clamped = vec![0u16; slots * H];
    let mut unclamped = vec![0u16; slots * H];
    let threads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1)
        .clamp(1, 16);
    let chunk_slots = slots.div_ceil(threads);
    std::thread::scope(|s| {
        let mut rest_c = &mut clamped[..];
        let mut rest_n = &mut unclamped[..];
        for first in (0..slots).step_by(chunk_slots) {
            let nslots = chunk_slots.min(slots - first);
            let take = nslots * H;
            let (cc, rc) = rest_c.split_at_mut(take);
            let (nn, rn) = rest_n.split_at_mut(take);
            rest_c = rc;
            rest_n = rn;
            s.spawn(move || {
                for q in first..first + nslots {
                    let off = (q - first) * H;
                    oracle_slot(q, inp, &mut cc[off..off + H], &mut nn[off..off + H]);
                }
            });
        }
    });
    (clamped, unclamped)
}

struct Rig {
    gpu: AtlasCudaBackend,
    plan: KernelHandle,
    fused: KernelHandle,
    fused_nc: KernelHandle,
    input: DevicePtr,
    indices: DevicePtr,
    ws: DevicePtr,
    act: DevicePtr,
    output: DevicePtr,
    ptrs: [DevicePtr; 6],
}

impl Rig {
    fn new(weights: &Weights, input: &[u16], indices: &[u32]) -> Result<Self> {
        let set = atlas_kernels::ptx_for_exact_target("qwen4-35b-a3b", "nvfp4")
            .context("qwen4-35b-a3b/nvfp4 kernels are not embedded in this build")?;
        let gpu = AtlasCudaBackend::new(0, &set.modules).context("GPU backend")?;
        let slabs = [
            &weights.gate,
            &weights.up,
            &weights.down,
            words(&weights.gate_scales),
            words(&weights.up_scales),
            words(&weights.down_scales),
        ]
        .into_iter()
        .map(|b| upload(&gpu, b))
        .collect::<Result<Vec<_>>>()?;
        let ptr_host = |base: DevicePtr, per: usize| -> Result<DevicePtr> {
            let p: Vec<u64> = (0..E).map(|e| base.offset(e * per).0).collect();
            upload(&gpu, words(&p))
        };
        let weight_bytes = I * H;
        let scale_bytes = (I / 128) * (H / 128) * 4;
        let ptrs = [
            ptr_host(slabs[0], weight_bytes)?,
            ptr_host(slabs[3], scale_bytes)?,
            ptr_host(slabs[1], weight_bytes)?,
            ptr_host(slabs[4], scale_bytes)?,
            ptr_host(slabs[2], weight_bytes)?,
            ptr_host(slabs[5], scale_bytes)?,
        ];
        Ok(Self {
            plan: gpu.kernel("qwen4_moe_tc3_plan128", "qwen4_moe_c8_tc3_plan128")?,
            fused: gpu.kernel("qwen4_moe_fp8_tc3", "qwen4_moe_fp8_tc3")?,
            fused_nc: gpu.kernel("qwen4_moe_fp8_tc3", "qwen4_moe_fp8_tc3_nc")?,
            input: upload(&gpu, words(input))?,
            indices: upload(&gpu, words(indices))?,
            ws: gpu.alloc(QWEN4EXP_MOE_UNITS_WS_BYTES)?,
            act: gpu.alloc(MAX_SLOTS * I * 2)?,
            output: gpu.alloc(MAX_SLOTS * H * 2)?,
            ptrs,
            gpu,
        })
    }

    fn run(&self, nc: bool, rows: usize) -> Result<()> {
        let stream = self.gpu.default_stream();
        KernelLaunch::new(&self.gpu, self.plan)
            .grid([1, 1, 1])
            .block([1024, 1, 1])
            .arg_ptr(self.indices)
            .arg_ptr(self.ptrs[0])
            .arg_ptr(self.ws)
            .arg_u32(TOP_K as u32)
            .arg_u32(rows as u32)
            .arg_u32(0)
            .launch(stream)?;
        let ctas = self.gpu.sm_count().unwrap_or(40).max(1) * 2;
        KernelLaunch::new(&self.gpu, if nc { self.fused_nc } else { self.fused })
            .grid([ctas, 1, 1])
            .block([256, 1, 1])
            .arg_ptr(self.input)
            .arg_ptr(self.ptrs[0])
            .arg_ptr(self.ptrs[1])
            .arg_ptr(self.ptrs[2])
            .arg_ptr(self.ptrs[3])
            .arg_ptr(self.ptrs[4])
            .arg_ptr(self.ptrs[5])
            .arg_ptr(self.ws)
            .arg_ptr(self.act)
            .arg_ptr(self.output)
            .arg_u32(TOP_K as u32)
            .arg_u32(rows as u32)
            .launch(stream)
    }

    fn read_u16s(&self, ptr: DevicePtr, len: usize) -> Result<Vec<u16>> {
        let mut bytes = vec![0u8; len * 2];
        self.gpu
            .copy_d2h_on_stream(ptr, &mut bytes, self.gpu.default_stream())?;
        Ok(bytes
            .chunks_exact(2)
            .map(|c| u16::from_le_bytes([c[0], c[1]]))
            .collect())
    }

    fn read_output(&self, slots: usize) -> Result<Vec<u16>> {
        self.read_u16s(self.output, slots * H)
    }
}

fn compare(name: &str, got: &[u16], reference: &[u16]) -> Result<()> {
    ensure!(
        got.len() == reference.len(),
        "{name}: output length mismatch"
    );
    let (mut max_abs, mut max_ulp, mut nan) = (0f64, 0u32, 0usize);
    let (mut dot, mut gg, mut rr) = (0f64, 0f64, 0f64);
    let mut worst: Vec<(u32, usize, f32, f32)> = Vec::new();
    for (idx, (&a, &b)) in got.iter().zip(reference).enumerate() {
        let (x, y) = (bf16_value(a), bf16_value(b));
        nan += usize::from(!x.is_finite());
        let ulps = bf16_ulp(a, b);
        max_abs = max_abs.max((x - y).abs() as f64);
        max_ulp = max_ulp.max(ulps);
        worst.push((ulps, idx, x, y));
        dot += f64::from(x) * f64::from(y);
        gg += f64::from(x) * f64::from(x);
        rr += f64::from(y) * f64::from(y);
    }
    worst.sort_by_key(|v| u32::MAX - v.0);
    let cosine = dot / (gg.sqrt() * rr.sqrt()).max(1e-30);
    eprintln!(
        "{name}: max_abs={max_abs:.6e} max_bf16_ulp={max_ulp} cosine={cosine:.12} nans={nan} elements={}",
        got.len()
    );
    for &(ulps, idx, x, y) in worst.iter().take(8) {
        eprintln!(
            "  worst slot={} col={} got={x:.9e} ref={y:.9e} ulp={ulps}",
            idx / H,
            idx % H
        );
    }
    ensure!(nan == 0, "{name}: non-finite outputs");
    ensure!(max_ulp <= 8, "{name}: max BF16 ULP {max_ulp}");
    ensure!(cosine > 0.999999, "{name}: cosine {cosine}");
    Ok(())
}

fn picks(rng: &mut Rng) -> Vec<u32> {
    let mut out = Vec::with_capacity(MAX_SLOTS);
    for row in 0..MAX_ROWS {
        for k in 0..TOP_K {
            // Hot low experts repeat across rows; the high part varies. Every
            // row still has distinct experts, as router top-k does.
            let e = if k < 5 {
                (row * 3 + k * 11) % 24
            } else {
                24 + rng.below(E - 24)
            };
            out.push(e as u32);
        }
    }
    out
}

#[test]
#[ignore = "needs a gfx1151 GPU and a qwen4-35b-a3b strix-hip kernel build"]
fn qwen4_fp8_tc3_matches_cpu_oracle_and_reports_latency() -> Result<()> {
    let mut rng = Rng(0x51e4_8f31_9a44_u64);
    let weights = Weights::random(&mut rng);
    let input: Vec<u16> = (0..MAX_ROWS * H)
        .map(|_| bf16_bits(rng.below(25) as f32 / 16.0))
        .collect();
    let indices = picks(&mut rng);
    let oracle_in = OracleInput {
        input: &input,
        indices: &indices,
        weights: &weights,
    };
    eprintln!("qwen4_fp8_tc3: building {E}-expert CPU oracle for {MAX_ROWS} rows");
    let started = Instant::now();
    let (reference, reference_nc) = oracle(&oracle_in, MAX_SLOTS);
    eprintln!(
        "qwen4_fp8_tc3: CPU oracle done in {:.2?}",
        started.elapsed()
    );

    let rig = Rig::new(&weights, &input, &indices)?;
    for nc in [false, true] {
        for rows in ROWS {
            let slots = rows * TOP_K;
            rig.gpu.memset(rig.output, 0xa5, slots * H * 2)?;
            rig.run(nc, rows)?;
            rig.gpu.synchronize(rig.gpu.default_stream())?;
            let got = rig.read_output(slots)?;
            let want = if nc { &reference_nc } else { &reference };
            compare(
                &format!("qwen4_fp8_tc3{} rows={rows}", if nc { "_nc" } else { "" }),
                &got,
                &want[..slots * H],
            )?;
        }
    }

    for rows in TIMED_ROWS {
        for _ in 0..3 {
            rig.run(false, rows)?;
        }
        rig.gpu.synchronize(rig.gpu.default_stream())?;
        let start = Instant::now();
        let iters = 20;
        for _ in 0..iters {
            rig.run(false, rows)?;
        }
        rig.gpu.synchronize(rig.gpu.default_stream())?;
        eprintln!(
            "qwen4_fp8_tc3 latency rows={rows}: {:.3} ms/launch (plan+fused, {iters} iterations)",
            start.elapsed().as_secs_f64() * 1e3 / iters as f64
        );
    }
    Ok(())
}
