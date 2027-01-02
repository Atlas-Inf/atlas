// SPDX-License-Identifier: AGPL-3.0-only
//! Byte-parity oracle for qwen4exp_moe_rows on qwen4-35b-a3b shapes.
//! Compares the R-row gate/up and silu/down pair with R repetitions of the
//! serial fused MoE kernels, including the BF16 shared-expert side rows.

use anyhow::Result;
use half::bf16;
use spark_runtime::cuda_backend::AtlasCudaBackend;
use spark_runtime::gpu::{DevicePtr, GpuBackend, KernelHandle};
use spark_runtime::kernel_args::{KernelLaunch, div_ceil};

const H: usize = 2048;
const I: usize = 512;
const TOPK: usize = 8;
const NE: usize = 32;
const ROWS: usize = 2;

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        self.0 >> 11
    }
    fn uniform(&mut self, lo: f32, hi: f32) -> f32 {
        lo + (hi - lo) * (self.next() as f64 / (1u64 << 53) as f64) as f32
    }
}

fn bytes_bf16(v: &[bf16]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_bits().to_le_bytes()).collect()
}
fn up(g: &dyn GpuBackend, b: &[u8]) -> Result<DevicePtr> {
    let p = g.alloc(b.len().max(16))?;
    g.copy_h2d(b, p)?;
    Ok(p)
}
fn down_bytes(g: &dyn GpuBackend, p: DevicePtr, len: usize) -> Result<Vec<u8>> {
    let mut b = vec![0u8; len];
    g.copy_d2h(p, &mut b)?;
    Ok(b)
}
fn table(g: &dyn GpuBackend, vals: &[u64]) -> Result<DevicePtr> {
    let b: Vec<u8> = vals.iter().flat_map(|x| x.to_le_bytes()).collect();
    up(g, &b)
}
fn table_f32(g: &dyn GpuBackend, vals: &[f32]) -> Result<DevicePtr> {
    let b: Vec<u8> = vals.iter().flat_map(|x| x.to_le_bytes()).collect();
    up(g, &b)
}
fn diff_count(a: &[u8], b: &[u8]) -> usize {
    a.chunks_exact(2)
        .zip(b.chunks_exact(2))
        .filter(|(x, y)| x != y)
        .count()
}

struct Proj {
    packed: DevicePtr,
    scale: DevicePtr,
    s2: f32,
}
struct Tables {
    gp: DevicePtr,
    gs: DevicePtr,
    g2: DevicePtr,
    up: DevicePtr,
    us: DevicePtr,
    u2: DevicePtr,
    dp: DevicePtr,
    ds: DevicePtr,
    d2: DevicePtr,
}
struct Bufs {
    a: DevicePtr,
    ids: DevicePtr,
    gate: DevicePtr,
    up: DevicePtr,
    shg: DevicePtr,
    shu: DevicePtr,
    down: DevicePtr,
    shd: DevicePtr,
}

#[allow(clippy::too_many_arguments)]
fn serial_pair(
    g: &dyn GpuBackend,
    gu: KernelHandle,
    sd: KernelHandle,
    t: &Tables,
    sh: &(Proj, Proj, Proj),
    b: &Bufs,
    rows: usize,
) -> Result<()> {
    for r in 0..rows {
        let a = b.a.offset(r * H * 2);
        let ids = b.ids.offset(r * TOPK * 4);
        let gate = b.gate.offset(r * TOPK * I * 2);
        let upout = b.up.offset(r * TOPK * I * 2);
        let shg = b.shg.offset(r * I * 2);
        let shu = b.shu.offset(r * I * 2);
        KernelLaunch::new(g, gu)
            .grid([div_ceil(I as u32, 8), TOPK as u32 + 1, 2])
            .block([128, 1, 1])
            .arg_ptr(a)
            .arg_ptr(t.gp)
            .arg_ptr(t.gs)
            .arg_ptr(t.g2)
            .arg_ptr(gate)
            .arg_ptr(t.up)
            .arg_ptr(t.us)
            .arg_ptr(t.u2)
            .arg_ptr(upout)
            .arg_ptr(ids)
            .arg_ptr(sh.0.packed)
            .arg_ptr(sh.0.scale)
            .arg_f32(sh.0.s2)
            .arg_ptr(shg)
            .arg_ptr(sh.1.packed)
            .arg_ptr(sh.1.scale)
            .arg_f32(sh.1.s2)
            .arg_ptr(shu)
            .arg_u32(I as u32)
            .arg_u32(H as u32)
            .arg_u32(TOPK as u32)
            .launch(0)?;
        let down = b.down.offset(r * TOPK * H * 2);
        let shd = b.shd.offset(r * H * 2);
        KernelLaunch::new(g, sd)
            .grid([div_ceil(H as u32, 8), TOPK as u32 + 1, 1])
            .block([128, 1, 1])
            .shared_mem((I * 4) as u32)
            .arg_ptr(gate)
            .arg_ptr(upout)
            .arg_ptr(t.dp)
            .arg_ptr(t.ds)
            .arg_ptr(t.d2)
            .arg_ptr(down)
            .arg_ptr(ids)
            .arg_ptr(shg)
            .arg_ptr(shu)
            .arg_ptr(sh.2.packed)
            .arg_ptr(sh.2.scale)
            .arg_f32(sh.2.s2)
            .arg_ptr(shd)
            .arg_u32(H as u32)
            .arg_u32(I as u32)
            .arg_u32(TOPK as u32)
            .launch(0)?;
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn rows_pair(
    g: &dyn GpuBackend,
    plan: KernelHandle,
    gu: KernelHandle,
    sd: KernelHandle,
    t: &Tables,
    sh: &(Proj, Proj, Proj),
    b: &Bufs,
    order: DevicePtr,
    rows: usize,
) -> Result<()> {
    let slots = rows * TOPK;
    KernelLaunch::new(g, plan)
        .grid([1, 1, 1])
        .block([256, 1, 1])
        .arg_ptr(b.ids)
        .arg_ptr(order)
        .arg_u32(slots as u32)
        .launch(0)?;
    KernelLaunch::new(g, gu)
        .grid([div_ceil(I as u32, 8), (slots + rows) as u32, 2])
        .block([128, 1, 1])
        .arg_ptr(b.a)
        .arg_ptr(t.gp)
        .arg_ptr(t.gs)
        .arg_ptr(t.g2)
        .arg_ptr(b.gate)
        .arg_ptr(t.up)
        .arg_ptr(t.us)
        .arg_ptr(t.u2)
        .arg_ptr(b.up)
        .arg_ptr(b.ids)
        .arg_ptr(order)
        .arg_ptr(sh.0.packed)
        .arg_ptr(sh.0.scale)
        .arg_f32(sh.0.s2)
        .arg_ptr(b.shg)
        .arg_ptr(sh.1.packed)
        .arg_ptr(sh.1.scale)
        .arg_f32(sh.1.s2)
        .arg_ptr(b.shu)
        .arg_u32(I as u32)
        .arg_u32(H as u32)
        .arg_u32(TOPK as u32)
        .arg_u32(rows as u32)
        .launch(0)?;
    let smem = 64 * (I / 2 + I / 16) + 2 * I * 4;
    KernelLaunch::new(g, sd)
        .grid([(H / 64) as u32, (rows.div_ceil(8) + slots) as u32, 1])
        .block([256, 1, 1])
        .shared_mem(smem as u32)
        .arg_ptr(b.gate)
        .arg_ptr(b.up)
        .arg_ptr(t.dp)
        .arg_ptr(t.ds)
        .arg_ptr(t.d2)
        .arg_ptr(b.down)
        .arg_ptr(b.ids)
        .arg_ptr(order)
        .arg_ptr(b.shg)
        .arg_ptr(b.shu)
        .arg_ptr(sh.2.packed)
        .arg_ptr(sh.2.scale)
        .arg_f32(sh.2.s2)
        .arg_ptr(b.shd)
        .arg_u32(H as u32)
        .arg_u32(I as u32)
        .arg_u32(TOPK as u32)
        .arg_u32(rows as u32)
        .launch(0)?;
    Ok(())
}

fn main() -> Result<()> {
    let backend = AtlasCudaBackend::new(0, &atlas_kernels::ptx_modules())?;
    let g: &dyn GpuBackend = &backend;
    let serial_gu = g.kernel("moe_shared_expert_fused", "moe_expert_gate_up_shared")?;
    let serial_sd = g.kernel(
        "moe_shared_expert_fused",
        "moe_expert_silu_down_shared_noclamp",
    )?;
    let plan = g.kernel("qwen4exp_moe_rows", "qwen4exp_moe_rows_plan")?;
    let rows_gu = g.kernel("qwen4exp_moe_rows", "qwen4exp_moe_rows_gate_up")?;
    let rows_sd = g.kernel("qwen4exp_moe_rows", "qwen4exp_moe_rows_silu_down_nc_512")?;

    let mut rng = Rng(0x5170);
    let proj = |n: usize, k: usize, rng: &mut Rng| -> Result<Proj> {
        let packed: Vec<u8> = (0..n * k / 2).map(|_| rng.next() as u8).collect();
        let scales: Vec<u8> = (0..n * k / 16)
            .map(|_| 1 + (rng.next() % 120) as u8)
            .collect();
        Ok(Proj {
            packed: up(g, &packed)?,
            scale: up(g, &scales)?,
            s2: rng.uniform(0.5, 2.0) / 448.0,
        })
    };
    let mut mk = |n: usize, k: usize| {
        let mut ps = Vec::new();
        for _ in 0..4 {
            ps.push(proj(n, k, &mut rng).unwrap());
        }
        ps
    };
    let gate_ps = mk(I, H);
    let up_ps = mk(I, H);
    let down_ps = mk(H, I);
    let tab = |ps: &[Proj]| -> (Vec<u64>, Vec<u64>, Vec<f32>) {
        let mut p = vec![];
        let mut s = vec![];
        let mut s2 = vec![];
        for e in 0..NE {
            let q = &ps[e % ps.len()];
            p.push(q.packed.0);
            s.push(q.scale.0);
            s2.push(q.s2);
        }
        (p, s, s2)
    };
    let (gp, gs, g2) = tab(&gate_ps);
    let (up_, us, u2) = tab(&up_ps);
    let (dp, ds, d2) = tab(&down_ps);
    let tables = Tables {
        gp: table(g, &gp)?,
        gs: table(g, &gs)?,
        g2: table_f32(g, &g2)?,
        up: table(g, &up_)?,
        us: table(g, &us)?,
        u2: table_f32(g, &u2)?,
        dp: table(g, &dp)?,
        ds: table(g, &ds)?,
        d2: table_f32(g, &d2)?,
    };
    let shared = (
        proj(I, H, &mut rng)?,
        proj(I, H, &mut rng)?,
        proj(H, I, &mut rng)?,
    );

    let alloc_bufs = || -> Result<Bufs> {
        Ok(Bufs {
            a: g.alloc(ROWS * H * 2)?,
            ids: g.alloc(ROWS * TOPK * 4)?,
            gate: g.alloc(ROWS * TOPK * I * 2)?,
            up: g.alloc(ROWS * TOPK * I * 2)?,
            shg: g.alloc(ROWS * I * 2)?,
            shu: g.alloc(ROWS * I * 2)?,
            down: g.alloc(ROWS * TOPK * H * 2)?,
            shd: g.alloc(ROWS * H * 2)?,
        })
    };
    let refr = alloc_bufs()?;
    let got = alloc_bufs()?;
    let order = g.alloc(ROWS * TOPK * 4)?;

    for scale in [0.02f32, 1.0, 30.0] {
        let a: Vec<bf16> = (0..ROWS * H)
            .map(|_| bf16::from_f32(rng.uniform(-scale, scale)))
            .collect();
        let ab = bytes_bf16(&a);
        g.copy_h2d(&ab, refr.a)?;
        g.copy_h2d(&ab, got.a)?;
        let mut ids = Vec::new();
        for r in 0..ROWS {
            for j in 0..TOPK {
                ids.push(((r * 13 + j * 5) % NE) as u32);
            }
        }
        let idb: Vec<u8> = ids.iter().flat_map(|x| x.to_le_bytes()).collect();
        g.copy_h2d(&idb, refr.ids)?;
        g.copy_h2d(&idb, got.ids)?;
        serial_pair(g, serial_gu, serial_sd, &tables, &shared, &refr, ROWS)?;
        rows_pair(
            g, plan, rows_gu, rows_sd, &tables, &shared, &got, order, ROWS,
        )?;
        g.synchronize(0)?;
        let mut bad = 0usize;
        for (name, rp, gp_, len) in [
            ("gate", refr.gate, got.gate, ROWS * TOPK * I * 2),
            ("up", refr.up, got.up, ROWS * TOPK * I * 2),
            ("shared_gate", refr.shg, got.shg, ROWS * I * 2),
            ("shared_up", refr.shu, got.shu, ROWS * I * 2),
            ("down", refr.down, got.down, ROWS * TOPK * H * 2),
            ("shared_down", refr.shd, got.shd, ROWS * H * 2),
        ] {
            let x = down_bytes(g, rp, len)?;
            let y = down_bytes(g, gp_, len)?;
            let d = diff_count(&x, &y);
            println!("scale {scale:5.2} {name:11}: diff {d}/{}", len / 2);
            bad += d;
        }
        if bad != 0 {
            println!("RESULT: FAIL");
            std::process::exit(1);
        }
    }
    println!("RESULT: PASS");
    Ok(())
}
