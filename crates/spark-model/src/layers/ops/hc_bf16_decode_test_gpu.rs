// SPDX-License-Identifier: AGPL-3.0-only

//! gfx1151 oracle and latency benchmark for the streaming lossless BF16 mHC
//! decode kernels. Checks a host FP32 reference, proves the common rows of
//! R=1/R=4/R=8 are bit-identical, and times the two-kernel BF16 path against
//! the legacy three-launch vectorized BF16 path.
//!
//!   cargo test --release -p spark-model --lib hc_bf16_decode -- --ignored --nocapture --test-threads=1

use anyhow::{Context, Result, ensure};
use spark_runtime::cuda_backend::AtlasCudaBackend;
use spark_runtime::gpu::{DevicePtr, GpuBackend, KernelHandle};
use spark_runtime::kernel_args::KernelLaunch;
use std::time::Instant;

const H: usize = 2048;
const STREAMS: usize = 4;
const WIDE: usize = 8192;
const RANK: usize = 256;
const MAX_R: usize = 8;
const EPS: f32 = 1e-5;
// Eight weight-set copies exceed gfx1151's 32 MiB MALL, so benchmark
// iterations measure production cold streaming rather than cache-hot repeats.
const COPIES: usize = 8;

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    fn bit(&mut self, n: u64) -> u64 {
        self.next() % n
    }
}

fn bf16_bits(x: f32) -> u16 {
    let b = x.to_bits();
    ((b + 0x7fff + ((b >> 16) & 1)) >> 16) as u16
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
fn bytes<T: Copy>(v: &[T]) -> &[u8] {
    // SAFETY: plain-old-data slices read as bytes for upload.
    unsafe { std::slice::from_raw_parts(v.as_ptr().cast(), std::mem::size_of_val(v)) }
}
fn upload(gpu: &dyn GpuBackend, b: &[u8]) -> Result<DevicePtr> {
    let p = gpu.alloc(b.len().max(1))?;
    gpu.copy_h2d(b, p)?;
    Ok(p)
}
fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}
fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

fn small_bf16(rng: &mut Rng) -> u16 {
    let mag = [0.0, 0.125, -0.125, 0.25, -0.25, 0.5, -0.5][rng.bit(7) as usize];
    bf16_bits(mag)
}
fn small_h(rng: &mut Rng) -> f32 {
    [0.0, 0.25, -0.25, 0.5, -0.5, 1.0, -1.0][rng.bit(7) as usize]
}

struct Data {
    h: Vec<f32>,
    norm: Vec<f32>,
    down: Vec<u16>,
    inject: Vec<u16>,
    up: Vec<u16>,
}
impl Data {
    fn random() -> Self {
        let mut rng = Rng(0xbf16_140b_a110_u64);
        let h = (0..MAX_R * WIDE).map(|_| small_h(&mut rng)).collect();
        // Zero or one-quarter norm weights keep the oracle in a low-dynamic-
        // range exact-dot regime while still exercising the norm multiply.
        let norm = (0..WIDE)
            .map(|_| if rng.bit(3) == 0 { 0.25 } else { 0.0 })
            .collect();
        Self {
            h,
            norm,
            down: (0..RANK * WIDE).map(|_| small_bf16(&mut rng)).collect(),
            inject: (0..STREAMS * WIDE).map(|_| small_bf16(&mut rng)).collect(),
            up: (0..RANK * WIDE).map(|_| small_bf16(&mut rng)).collect(),
        }
    }
}

fn host_reference(d: &Data, rows: usize) -> (Vec<u16>, Vec<f32>) {
    let mut y = vec![0u16; rows * H];
    let mut inj = vec![0f32; rows * STREAMS];
    for r in 0..rows {
        let hb = r * WIDE;
        let mut inv = [0f32; STREAMS];
        let mut scaled = vec![0f32; WIDE];
        for s in 0..STREAMS {
            let mut ssq = 0f32;
            for x in &d.h[hb + s * H..hb + (s + 1) * H] {
                ssq += x * x;
            }
            inv[s] = (ssq / H as f32 + EPS).sqrt().recip();
            for k in 0..H {
                let i = s * H + k;
                scaled[i] = d.h[hb + i] * (1.0 + d.norm[i]);
            }
        }
        let mut ts = vec![0f32; RANK];
        for m in 0..RANK {
            let mut a = 0f32;
            for s in 0..STREAMS {
                let mut part = 0f32;
                for k in 0..H {
                    let i = s * H + k;
                    part += bf16_value(d.down[m * WIDE + i]) * scaled[i];
                }
                a += inv[s] * part;
            }
            ts[m] = silu(a * 0.25);
        }
        for q in 0..STREAMS {
            let mut a = 0f32;
            for s in 0..STREAMS {
                let mut part = 0f32;
                for k in 0..H {
                    let i = s * H + k;
                    part += bf16_value(d.inject[q * WIDE + i]) * scaled[i];
                }
                a += inv[s] * part;
            }
            inj[r * STREAMS + q] = 2.0 * sigmoid(a * 0.25);
        }
        for k in 0..H {
            let mut sum = 0f32;
            for s in 0..STREAMS {
                let i = s * H + k;
                let mut g = 0f32;
                for m in 0..RANK {
                    g += bf16_value(d.up[m * WIDE + i]) * ts[m];
                }
                sum += sigmoid(g) * d.h[hb + i] * inv[s] * (1.0 + d.norm[i]);
            }
            y[r * H + k] = bf16_bits(sum * 0.25);
        }
    }
    (y, inj)
}

struct Rig {
    gpu: AtlasCudaBackend,
    kd4: KernelHandle,
    kd8: KernelHandle,
    km4: KernelHandle,
    km8: KernelHandle,
    stage: KernelHandle,
    vdown: KernelHandle,
    vdown8: KernelHandle,
    vfin: KernelHandle,
    vfin8: KernelHandle,
    h: DevicePtr,
    norm: DevicePtr,
    down: Vec<DevicePtr>,
    inject: Vec<DevicePtr>,
    up: Vec<DevicePtr>,
    scratch: DevicePtr,
    y: DevicePtr,
    inj: DevicePtr,
}
impl Rig {
    fn new(d: &Data) -> Result<Self> {
        let set = atlas_kernels::ptx_for_exact_target("qwen4-35b-a3b", "nvfp4")
            .context("qwen4-35b-a3b/nvfp4 kernels are not embedded")?;
        let gpu = AtlasCudaBackend::new(0, &set.modules).context("GPU backend")?;
        let k = |m, n| gpu.kernel(m, n);
        Ok(Self {
            kd4: k("hc_bf16_decode", "hc_bf16_dots_r4")?,
            kd8: k("hc_bf16_decode", "hc_bf16_dots_r8")?,
            km4: k("hc_bf16_decode", "hc_bf16_mix_r4")?,
            km8: k("hc_bf16_decode", "hc_bf16_mix_r8")?,
            stage: k("hyper_connection", "hc_pre_stage_vec")?,
            vdown: k("hyper_connection", "hc_pre_down_vec")?,
            vdown8: k("hyper_connection", "hc_pre_down_vec8")?,
            vfin: k("hyper_connection", "hc_pre_finish_vec")?,
            vfin8: k("hyper_connection", "hc_pre_finish_vec8")?,
            h: upload(&gpu, bytes(&d.h))?,
            norm: upload(&gpu, bytes(&d.norm))?,
            down: (0..COPIES)
                .map(|_| upload(&gpu, bytes(&d.down)))
                .collect::<Result<_>>()?,
            inject: (0..COPIES)
                .map(|_| upload(&gpu, bytes(&d.inject)))
                .collect::<Result<_>>()?,
            up: (0..COPIES)
                .map(|_| upload(&gpu, bytes(&d.up)))
                .collect::<Result<_>>()?,
            scratch: gpu.alloc(64 * WIDE * 4 + 64 * RANK * 4)?,
            y: gpu.alloc(MAX_R * H * 2)?,
            inj: gpu.alloc(MAX_R * STREAMS * 4)?,
            gpu,
        })
    }
    fn stream(&self) -> u64 {
        self.gpu.default_stream()
    }
    fn run_dots(&self, rows: usize, copy: usize) -> Result<()> {
        let kd = if rows <= 4 { self.kd4 } else { self.kd8 };
        KernelLaunch::new(&self.gpu, kd)
            .grid([17, 16, 1])
            .block([128, 1, 1])
            .arg_ptr(self.down[copy % COPIES])
            .arg_ptr(self.inject[copy % COPIES])
            .arg_ptr(self.norm)
            .arg_u32(260)
            .arg_ptr(self.h)
            .arg_ptr(self.scratch)
            .arg_i32(rows as i32)
            .launch(self.stream())
    }
    fn run_mix(&self, rows: usize, copy: usize) -> Result<()> {
        let km = if rows <= 4 { self.km4 } else { self.km8 };
        let mix_grid = if rows <= 4 { 32 } else { 64 };
        KernelLaunch::new(&self.gpu, km)
            .grid([mix_grid, 1, 1])
            .block([256, 1, 1])
            .arg_ptr(self.up[copy % COPIES])
            .arg_ptr(self.norm)
            .arg_ptr(self.scratch)
            .arg_ptr(self.h)
            .arg_ptr(self.y)
            .arg_ptr(self.inj)
            .arg_f32(EPS)
            .arg_i32(rows as i32)
            .launch(self.stream())
    }
    fn run_new(&self, rows: usize, copy: usize) -> Result<()> {
        let (kd, km) = if rows <= 4 {
            (self.kd4, self.km4)
        } else {
            (self.kd8, self.km8)
        };
        KernelLaunch::new(&self.gpu, kd)
            .grid([17, 16, 1])
            .block([128, 1, 1])
            .arg_ptr(self.down[copy % COPIES])
            .arg_ptr(self.inject[copy % COPIES])
            .arg_ptr(self.norm)
            .arg_u32(260)
            .arg_ptr(self.h)
            .arg_ptr(self.scratch)
            .arg_i32(rows as i32)
            .launch(self.stream())?;
        let mix_grid = if rows <= 4 { 32 } else { 64 };
        KernelLaunch::new(&self.gpu, km)
            .grid([mix_grid, 1, 1])
            .block([256, 1, 1])
            .arg_ptr(self.up[copy % COPIES])
            .arg_ptr(self.norm)
            .arg_ptr(self.scratch)
            .arg_ptr(self.h)
            .arg_ptr(self.y)
            .arg_ptr(self.inj)
            .arg_f32(EPS)
            .arg_i32(rows as i32)
            .launch(self.stream())
    }
    fn run_legacy(&self, rows: usize, copy: usize) -> Result<()> {
        let wide8 = rows > 4;
        KernelLaunch::new(&self.gpu, self.stage)
            .grid([rows as u32, 8, 1])
            .block([1024, 1, 1])
            .arg_ptr(self.h)
            .arg_ptr(self.norm)
            .arg_ptr(self.scratch)
            .arg_u32(H as u32)
            .arg_u32(STREAMS as u32)
            .arg_f32(EPS)
            .launch(self.stream())?;
        let low = self.scratch.offset(64 * WIDE * 4);
        KernelLaunch::new(&self.gpu, if wide8 { self.vdown8 } else { self.vdown })
            .grid([33, 1, 1])
            .block([128, 1, 1])
            .arg_ptr(self.scratch)
            .arg_ptr(self.down[copy % COPIES])
            .arg_ptr(self.inject[copy % COPIES])
            .arg_ptr(low)
            .arg_ptr(self.inj)
            .arg_u32(H as u32)
            .arg_u32(STREAMS as u32)
            .arg_u32(RANK as u32)
            .arg_u32(rows as u32)
            .launch(self.stream())?;
        KernelLaunch::new(&self.gpu, if wide8 { self.vfin8 } else { self.vfin })
            .grid([16, 1, 1])
            .block([128, 1, 1])
            .shared_mem((rows * RANK * 4) as u32)
            .arg_ptr(self.scratch)
            .arg_ptr(low)
            .arg_ptr(self.up[copy % COPIES])
            .arg_ptr(self.y)
            .arg_u32(H as u32)
            .arg_u32(RANK as u32)
            .arg_u32(rows as u32)
            .launch(self.stream())
    }
    fn read_y(&self, rows: usize) -> Result<Vec<u16>> {
        let mut b = vec![0u8; rows * H * 2];
        self.gpu.copy_d2h_on_stream(self.y, &mut b, self.stream())?;
        Ok(b.chunks_exact(2)
            .map(|x| u16::from_le_bytes([x[0], x[1]]))
            .collect())
    }
    fn read_inj(&self, rows: usize) -> Result<Vec<f32>> {
        let mut b = vec![0u8; rows * STREAMS * 4];
        self.gpu
            .copy_d2h_on_stream(self.inj, &mut b, self.stream())?;
        Ok(b.chunks_exact(4)
            .map(|x| f32::from_le_bytes([x[0], x[1], x[2], x[3]]))
            .collect())
    }
}

fn compare(rows: usize, got: &[u16], want: &[u16], gi: &[f32], wi: &[f32]) -> Result<()> {
    let (mut ulp, mut abs, mut nan) = (0u32, 0f64, 0usize);
    let (mut dot, mut aa, mut bb) = (0f64, 0f64, 0f64);
    for (&a, &b) in got.iter().zip(want) {
        let (x, y) = (bf16_value(a), bf16_value(b));
        nan += usize::from(!x.is_finite());
        ulp = ulp.max(bf16_ulp(a, b));
        abs = abs.max((x - y).abs() as f64);
        dot += f64::from(x) * f64::from(y);
        aa += f64::from(x) * f64::from(x);
        bb += f64::from(y) * f64::from(y);
    }
    let inj_abs = gi
        .iter()
        .zip(wi)
        .map(|(a, b)| (a - b).abs())
        .fold(0f32, f32::max);
    let cosine = dot / (aa.sqrt() * bb.sqrt()).max(1e-30);
    eprintln!(
        "hc_bf16 rows={rows}: y max_abs={abs:.6e} max_bf16_ulp={ulp} cosine={cosine:.12} inj_max_abs={inj_abs:.3e} nans={nan}"
    );
    ensure!(nan == 0, "non-finite y");
    ensure!(ulp <= 1, "host oracle mismatch: {ulp} BF16 ULP");
    ensure!(cosine > 0.999999, "host oracle cosine {cosine}");
    ensure!(inj_abs < 2e-3, "injection mismatch {inj_abs}");
    Ok(())
}

fn bench(label: &str, rig: &Rig, rows: usize, legacy: bool) -> Result<f64> {
    for copy in 0..5 {
        if legacy {
            rig.run_legacy(rows, copy)?
        } else {
            rig.run_new(rows, copy)?
        }
    }
    rig.gpu.synchronize(rig.stream())?;
    let t = Instant::now();
    let iters = 64;
    for copy in 0..iters {
        if legacy {
            rig.run_legacy(rows, copy)?
        } else {
            rig.run_new(rows, copy)?
        }
    }
    rig.gpu.synchronize(rig.stream())?;
    let ms = t.elapsed().as_secs_f64() * 1e3 / iters as f64;
    eprintln!("hc_bf16 latency {label} rows={rows}: {ms:.3} ms/launch");
    Ok(ms)
}

#[test]
#[ignore = "needs a gfx1151 GPU and a qwen4-35b-a3b strix-hip kernel build"]
fn hc_bf16_decode_matches_oracle_is_row_invariant_and_benchmarks() -> Result<()> {
    let data = Data::random();
    eprintln!("hc_bf16: building host FP32 reference");
    let (want_y, want_inj) = host_reference(&data, MAX_R);
    let rig = Rig::new(&data)?;
    rig.run_legacy(1, 0)?;
    rig.gpu.synchronize(rig.stream())?;
    let legacy_y = rig.read_y(1)?;
    let legacy_inj = rig.read_inj(1)?;
    compare(
        1,
        &legacy_y,
        &want_y[..H],
        &legacy_inj,
        &want_inj[..STREAMS],
    )
    .context("legacy vectorized path does not match the test host reference")?;
    let mut outs = Vec::new();
    let mut injs = Vec::new();
    for rows in [1usize, 4, 8] {
        rig.run_new(rows, 0)?;
        rig.gpu.synchronize(rig.stream())?;
        let y = rig.read_y(rows)?;
        let inj = rig.read_inj(rows)?;
        compare(
            rows,
            &y,
            &want_y[..rows * H],
            &inj,
            &want_inj[..rows * STREAMS],
        )?;
        outs.push(y);
        injs.push(inj);
    }
    for (idx, rows) in [1usize, 4, 8].iter().enumerate() {
        let common = (*rows).min(1);
        assert_eq!(
            &outs[idx][..common * H],
            &outs[0][..common * H],
            "R={rows} row0 y differs from R=1"
        );
        assert_eq!(
            &injs[idx][..common * STREAMS],
            &injs[0][..STREAMS],
            "R={rows} row0 injection differs"
        );
    }
    assert_eq!(
        &outs[1][..4 * H],
        &outs[2][..4 * H],
        "R=4 rows differ in R=8"
    );
    eprintln!("hc_bf16 row invariance: 0 ULP for R=1 vs R=4 vs R=8 common rows");
    for rows in [1usize, 2, 4, 8] {
        for copy in 0..5 {
            rig.run_dots(rows, copy)?;
        }
        rig.gpu.synchronize(rig.stream())?;
        let t = Instant::now();
        for copy in 0..64 {
            rig.run_dots(rows, copy)?;
        }
        rig.gpu.synchronize(rig.stream())?;
        let dots_ms = t.elapsed().as_secs_f64() * 15.625;
        for copy in 0..5 {
            rig.run_mix(rows, copy)?;
        }
        rig.gpu.synchronize(rig.stream())?;
        let t = Instant::now();
        for copy in 0..64 {
            rig.run_mix(rows, copy)?;
        }
        rig.gpu.synchronize(rig.stream())?;
        let mix_ms = t.elapsed().as_secs_f64() * 15.625;
        eprintln!("hc_bf16 latency parts rows={rows}: dots={dots_ms:.3} ms mix={mix_ms:.3} ms");
        let new = bench("streaming-bf16", &rig, rows, false)?;
        let old = bench("legacy-3pass", &rig, rows, true)?;
        eprintln!("hc_bf16 speedup rows={rows}: {:.2}x", old / new);
    }
    Ok(())
}
