// SPDX-License-Identifier: AGPL-3.0-only
//! Atlas inference runner for Mistral 5 Nano. One JSON object per line.
//! The owner of stdin controls request boundaries. No socket or shell commands.
use anyhow::{Context, Result, bail, ensure};
use serde::Deserialize;
use serde_json::json;
use spark_runtime::{
    cuda_backend::AtlasCudaBackend,
    gpu::{DevicePtr as P, GpuBackend, GraphHandle},
    kernel_args::KernelLaunch,
};
use std::{
    io::{self, BufRead},
    path::Path,
    time::Instant,
};
mod forward;
mod lanes;
mod logprobs;
mod pages;
mod profile;
mod sampling;
mod scheduler;
mod speculation;
#[cfg(test)]
mod tests;
#[cfg(test)]
mod tests_fp4;
#[cfg(test)]
mod tests_opt;
#[cfg(test)]
mod tests_prompt;
mod vision;
mod weights;
use forward::{Engine, REC};
const PATTERN: &str = "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-";
const MAX_PROMPT_TILE: usize = 32768;
const VOCAB: u32 = 262144;
struct Block {
    idx: usize,
    sparse: bool,
    ffn: Option<u8>,
}
impl Block {
    fn ffn_key(&self) -> usize {
        self.idx + usize::from(self.ffn == Some(b'-'))
    }
}
fn plan(p: &str) -> Result<Vec<Block>> {
    let mut v = vec![];
    let mut i = 0;
    let p = p.as_bytes();
    while i < p.len() {
        ensure!(matches!(p[i], b'M' | b'*'), "mixer expected at {i}");
        let ffn = p.get(i + 1).copied().filter(|c| matches!(c, b'E' | b'-'));
        v.push(Block {
            idx: i,
            sparse: p[i] == b'*',
            ffn,
        });
        i += 1 + usize::from(ffn.is_some());
    }
    Ok(v)
}
fn validate(ids: &[u32], n: usize, cap: usize) -> Result<()> {
    ensure!(
        !ids.is_empty() && ids.iter().all(|&i| i < VOCAB),
        "invalid prompt"
    );
    ensure!(
        n > 0 && ids.len().saturating_add(n) <= cap,
        "invalid length or insufficient context"
    );
    Ok(())
}
fn launch(
    g: &dyn GpuBackend,
    module: &str,
    name: &str,
    grid: [u32; 3],
    threads: u32,
    ptrs: &[P],
    dims: &[u32],
) -> Result<()> {
    let mut l = KernelLaunch::new(g, g.kernel(module, name)?)
        .grid(grid)
        .block([threads, 1, 1]);
    for &x in ptrs {
        l = l.arg_ptr(x);
    }
    for &n in dims {
        l = l.arg_u32(n);
    }
    l.launch(g.default_stream())
        .with_context(|| name.to_string())
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Request {
    #[serde(default)]
    images: Vec<vision::Image>,
    #[serde(default)]
    logprobs: bool,
    #[serde(default)]
    cache_salt: Option<String>,
    #[serde(default)]
    sample: Option<[f32; 2]>,
    #[serde(default)]
    stream: bool,
    ids: Vec<u32>,
    max_tokens: usize,
    eos: u32,
    screen: bool,
    cache: bool,
    serial: bool,
    #[serde(default)]
    mtp: bool,
}
struct Schedule {
    width: usize,
    tiled: bool,
    fp8: bool,
    nv4: bool,
}
impl Schedule {
    fn read(cap: u32, fast: bool) -> Result<Self> {
        let width = match std::env::var("NANO_PREFILL") {
            Ok(v) => v.parse::<usize>()?,
            Err(std::env::VarError::NotPresent) => {
                if fast {
                    16384
                } else {
                    8
                }
            }
            Err(e) => return Err(e.into()),
        };
        ensure!(
            width == 8 || (128..=MAX_PROMPT_TILE).contains(&width),
            "invalid NANO_PREFILL"
        );
        let tiled = match std::env::var("NANO_TILED").as_deref() {
            Ok("0") => false,
            Ok("1") | Err(std::env::VarError::NotPresent) => fast,
            _ => bail!("invalid NANO_TILED"),
        };
        let fp8 = match std::env::var("NANO_W8A8").as_deref() {
            Ok("1") if fast && width > 8 && cap >= 128 => true,
            Ok("0") | Err(std::env::VarError::NotPresent) => false,
            _ => bail!("W8A8 requires spark or turbo and wide prompts"),
        };
        Ok(Self {
            nv4: false,
            fp8,
            width: width.min(cap as usize).max(8),
            tiled,
        })
    }
}
const GRAPH_COUNT: usize = 26;
struct Session<'a> {
    capturing: bool,
    engine: Engine<'a>,
    tower: vision::Tower<'a>,
    placement: Option<vision::Placement>,
    snapshot: P,
    prefix: Vec<u32>,
    salt: Option<String>,
    graphs: [Option<GraphHandle>; GRAPH_COUNT],
    lane_graphs: std::collections::HashMap<(usize, bool, u8), GraphHandle>,
    mtp_max_lanes: usize,
}
impl Session<'_> {
    fn execute(&self, rows: u32, head: Option<bool>, indexed: bool) -> Result<()> {
        profile::run(rows, self.engine.gpu.default_stream(), || {
            self.engine.trunk(rows, indexed)
        })?;
        if let Some(screen) = head {
            self.engine.head(rows - 1, screen)?;
        }
        Ok(())
    }
    fn step(&mut self, pos: usize, rows: u32, head: Option<bool>, serial: bool) -> Result<()> {
        self.engine.visible = pos as u32 + rows;
        let g = self.engine.gpu;
        let stream = g.default_stream();
        if rows as usize > forward::MQA_WINDOW {
            let positions: Vec<u8> = (pos..pos + rows as usize)
                .step_by(forward::MQA_WINDOW)
                .flat_map(|p| (p as u32).to_le_bytes())
                .collect();
            g.copy_h2d(&positions, self.engine.pos())?;
        } else {
            g.copy_h2d(&(pos as u32).to_le_bytes(), self.engine.pos())?;
        }
        // Captured short-context graphs omit the sparse query projection.
        // Always write the index key for reuse by queries after the boundary.
        let indexed = pos + rows as usize > 2048;
        // Never record a prompt-specific image map in reusable text graphs.
        if let Some(p) = self
            .placement
            .filter(|p| pos < p.end && pos + rows as usize > p.first)
        {
            self.engine.trunk_impl(rows, indexed, Some((p, pos)))?;
            if let Some(screen) = head {
                self.engine.head(rows - 1, screen)?;
            }
            return Ok(());
        }
        let regime = if indexed { 7 } else { 0 };
        let idx = match (rows, head) {
            (1, Some(false)) => regime,
            (1, Some(true)) => regime + 1,
            (8, None) => regime + 2,
            (1, None) => 24 + usize::from(indexed),
            (32, None) if !self.engine.wide(32) => 21 + usize::from(indexed),
            _ => return self.execute(rows, head, indexed),
        };
        if serial || g.debug_sync_kernels() {
            return self.execute(rows, head, indexed);
        }
        if self.graphs[idx].is_none() {
            g.begin_capture(stream)?;
            self.execute(rows, head, indexed)?;
            self.graphs[idx] = Some(g.end_capture(stream)?);
        }
        if self.capturing {
            return Ok(());
        }
        g.launch_graph(self.graphs[idx].unwrap(), stream)
    }
    fn run(&mut self, r: Request) -> Result<serde_json::Value> {
        let g = self.engine.gpu;
        validate(&r.ids, r.max_tokens, self.engine.cap as usize)?;
        ensure!(
            r.eos <= VOCAB && (!r.screen || !self.engine.codes.is_null()),
            "bad EOS or unavailable Q2 mode"
        );
        if let Some([t, p]) = r.sample {
            ensure!(
                !r.mtp
                    && !r.screen
                    && t.is_finite()
                    && t > 0.
                    && t <= 10.
                    && (0.0..=1.0).contains(&p),
                "invalid sampling mode"
            );
        }
        self.placement = None;
        // VOCAB is the out-of-range sentinel used for ignore_eos.
        if r.logprobs {
            return self.echo(r);
        }
        let mut vision_time = 0.;
        if !r.images.is_empty() {
            self.prefix.clear();
            ensure!(!r.cache, "image requests cannot reuse text prefixes");
            let t = Instant::now();
            self.placement = Some(self.tower.prepare(g, &r.images, &r.ids)?);
            vision_time = t.elapsed().as_secs_f64();
        }
        let mut result = self.generate(r)?;
        if self.placement.take().is_some() {
            result["vision_s"] = json!(vision_time);
            for key in ["ttft_s", "elapsed_s"] {
                result[key] = json!(result[key].as_f64().unwrap_or_default() + vision_time);
            }
        }
        Ok(result)
    }
    fn generate(&mut self, r: Request) -> Result<serde_json::Value> {
        let g = self.engine.gpu;
        let stream = g.default_stream();
        if r.mtp {
            return self.speculate(r);
        }
        let start = Instant::now();
        // Prefix excludes the final prompt token. Restoring GDP+conv is sufficient:
        // the corresponding KV prefix is immutable until a non-extension resets it.
        let n = r.ids.len();
        let hit = r.cache
            && r.cache_salt == self.salt
            && !self.prefix.is_empty()
            && r.ids[..n - 1].starts_with(&self.prefix);
        let cached = if hit { self.prefix.len() } else { 0 };
        self.prefix.clear();
        if hit {
            g.copy_d2d_async(self.snapshot, self.engine.recurrent, REC, stream)?;
        } else {
            g.memset_async(self.engine.recurrent, 0, REC, stream)?;
        }
        let mut pos = cached;
        let stop = if r.cache { n - 1 } else { n };
        let mut first = true;
        let mut generated = vec![];
        let mut ttft = 0.;
        loop {
            let m = if first && !r.serial && pos < stop {
                self.engine.tile(stop - pos)
            } else {
                1
            };
            if first {
                if r.cache && pos == n - 1 {
                    g.copy_d2d_async(self.engine.recurrent, self.snapshot, REC, stream)?;
                }
                self.upload(&r.ids[pos..pos + m])?;
            }
            let head = pos + m >= n;
            self.step(pos, m as u32, head.then_some(r.screen), r.serial)?;
            pos += m;
            if !head {
                continue;
            }
            // copy_d2h synchronizes the same stream after transferring the id.
            let id = if let Some(params) = r.sample {
                let id = sampling::sample(&self.engine, params)?;
                self.upload(&[id])?;
                id
            } else {
                let mut token = [0; 4];
                g.copy_d2h(self.engine.token(), &mut token)?;
                u32::from_le_bytes(token)
            };
            ensure!(id < VOCAB, "non-finite or empty logits");
            if first {
                ttft = start.elapsed().as_secs_f64();
                first = false;
            }
            generated.push(id);
            if r.stream {
                lanes::emit(0, &[id]);
            }
            if id == r.eos || generated.len() == r.max_tokens {
                break;
            }
        }
        let elapsed = start.elapsed().as_secs_f64();
        if r.cache {
            self.salt = r.cache_salt;
            self.prefix.extend_from_slice(&r.ids[..n - 1]);
        }
        Ok(
            json!({"ids":generated,"prompt":n,"cached":cached,"ttft_s":ttft,"elapsed_s":elapsed,
        "decode_tps":(generated.len()-1) as f64/(elapsed-ttft).max(1e-9)}),
        )
    }
}
// Loading the full GB10 common set JITs hundreds of unused PTX modules on WSL.
fn backend() -> Result<AtlasCudaBackend> {
    let mut set = atlas_kernels::ptx_for_model("nemochonk-nano")
        .context("build the nemochonk-nano target")?;
    let required = [
        "gemv",
        "dense_gemv_bf16_batchm",
        "nano",
        "mxfp8_gemv",
        "mxfp8_act_quant",
        "w4a16_gemv",
        "nano_w4",
        "quantize_nvfp4",
        "lm_head_q2_exact",
        "vision_encoder",
        "rms_norm_vanilla",
    ];
    set.modules.retain(|(name, _)| required.contains(name));
    ensure!(
        set.modules.len() == required.len(),
        "incomplete Nano PTX set, need {required:?}"
    );
    AtlasCudaBackend::new(0, &set.modules)
}
fn main() -> Result<()> {
    let args: Vec<_> = std::env::args().collect();
    ensure!(
        (4..=5).contains(&args.len()),
        "usage: nemochonk WEIGHTS CONTEXT fidelity|spark|turbo|flash [full|screen|draft]"
    );
    let cap: u32 = args[2].parse()?;
    ensure!((2..=1048576).contains(&cap), "invalid context");
    let fast = match args[3].as_str() {
        "spark" | "turbo" | "flash" => true,
        "fidelity" => false,
        _ => bail!("unknown precision mode"),
    };
    let profile = args.get(4).map_or("full", String::as_str);
    let (screen, draft) = match profile {
        "full" => (false, false),
        "screen" if fast => (true, false),
        "draft" => (true, true),
        _ => bail!("invalid head profile"),
    };
    let start = Instant::now();
    let gpu = backend()?;
    let free = gpu.free_memory()?;
    ensure!(
        free >= (62usize << 30) + cap as usize * 11552,
        "insufficient memory for weights, scratch and KV"
    );
    let mut opts = Schedule::read(cap, fast)?;
    opts.nv4 = args[3] == "flash";
    ensure!(!opts.nv4 || !opts.fp8, "flash uses hybrid NVFP4+MXFP8");
    let dynamic = std::env::var_os("NANO_KV_POOL").is_some();
    let lanes = std::env::var("NANO_LANES")
        .unwrap_or_else(|_| "1".into())
        .parse::<usize>()?;
    ensure!(
        lanes == 1 || ((2..=32).contains(&lanes) && opts.nv4 && draft && cap >= 8),
        "parallel decode needs flash, draft and 2..32 lanes"
    );
    let overhead = if opts.width > 8 {
        (8usize << 30) + forward::layout(opts.width, opts.nv4).1 + (128 << 20)
    } else {
        0
    };
    ensure!(
        free >= (62usize << 30)
            + overhead
            + cap as usize * 11552 * if dynamic { 1 } else { lanes }
            + (lanes - 1) * 2 * REC,
        "insufficient workspace, use NANO_PREFILL=8"
    );
    let blocks = plan(PATTERN)?;
    let w = weights::Weights::load(
        &gpu,
        Path::new(&args[1]),
        &blocks,
        fast,
        args[3] == "turbo",
        draft,
        &opts,
    )?;
    let engine = Engine::new(&gpu, w, blocks, cap, screen, draft, [opts.width, lanes])?;
    let mtp_max_lanes = std::env::var("NANO_MTP_MAX_LANES")
        .ok()
        .map(|v| v.parse::<usize>())
        .transpose()?
        .unwrap_or(32);
    let mut session = Session {
        capturing: false,
        engine,
        tower: vision::Tower::new(Path::new(&args[1])),
        placement: None,
        snapshot: gpu.alloc(REC)?,
        prefix: vec![],
        salt: None,
        graphs: [None; GRAPH_COUNT],
        lane_graphs: std::collections::HashMap::new(),
        mtp_max_lanes,
    };
    let mut driver = scheduler::Scheduler::new(&session, cap as usize)?;
    if let Some(pool) = &mut session.engine.pool {
        pool.resize(&gpu, 0, 8)?;
    }
    // Resolve kernel handles and lazy module loads before capture.
    gpu.memset(session.engine.recurrent, 0, REC)?;
    gpu.memset(session.engine.base, 0, 32)?;
    gpu.memset(session.engine.pos(), 0, 4)?;
    session.execute(1, Some(false), cap > 2048)?;
    if screen {
        session.engine.head(0, true)?;
    }
    // Keep the batched warmup independent of the token produced by the head.
    gpu.memset(session.engine.base, 0, 32)?;
    gpu.memset(session.engine.pos(), 0, 4)?;
    gpu.memset(session.engine.recurrent, 0, REC)?;
    session.execute(8.min(cap), None, cap > 2048)?;
    gpu.synchronize(gpu.default_stream())?;
    driver.prepare(&mut session)?;
    if let Some(pool) = &mut session.engine.pool {
        pool.resize(&gpu, 0, 0)?;
        let requested = std::env::var("NANO_KV_POOL")?.parse::<usize>()?;
        let safe = gpu.free_memory()?.saturating_sub(5 << 30) / 11520;
        let budget = if requested == 0 {
            safe
        } else {
            requested.min(safe)
        };
        pool.limit = pool.limit.min(budget / 16384 * 16384);
        ensure!(
            pool.limit >= pages::rounded(cap as usize),
            "KV pool too small for one full context"
        );
        // Prime the allocator for short chats on WSL. These pages are idle
        // victims, never reserved against a later long-context admission.
        let seed = (pool.limit / 4 / session.engine.banks / 16384).min(2) * 16384;
        for i in 0..session.engine.banks {
            pool.resize(&gpu, i, seed.min(cap as usize))?;
        }
    }
    println!(
        "{}",
        json!({"ready":true,"lanes":lanes,"mode":args[3],"head_profile":profile,"tile":opts.width,"tiled_mx":opts.tiled,"short_graphs":true,"w8a8":opts.fp8,"nvfp4":opts.nv4,"context":cap,"load_s":start.elapsed().as_secs_f64(),
    "session_slots":session.engine.banks,"kv_pool_tokens":session.engine.pool.as_ref().map(|p|p.limit),"free_bytes":gpu.free_memory()?,"start_bytes":free})
    );
    driver.serve(&mut session)
}
