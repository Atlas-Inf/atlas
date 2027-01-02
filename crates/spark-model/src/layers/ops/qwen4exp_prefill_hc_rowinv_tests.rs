// SPDX-License-Identifier: AGPL-3.0-only
//! GPU test: in a row-invariant prefill pass a row's mHC bytes (highway, `y`,
//! injection weights) are the same whether its pass was tall enough for the
//! fused seam, short, or had its post run on its own. `#[ignore]` per repo
//! convention:
//!
//! ```text
//! ATLAS_TARGET_MODEL=qwen4-35b-a3b ATLAS_QWEN4EXP_PREFILL_HC=1 \
//!   cargo test -p spark-model --release --lib qwen4exp_prefill_hc::rowinv -- --ignored
//! ```
use spark_runtime::gpu::{DevicePtr, GpuBackend};

use crate::layers::ops::{self, qwen4exp_prefill_hc as fast, qwen4exp_rowinv};
use crate::layers::qwen3_attention::{HcLowRank, HcSiteWeights, HcWeights};

const H: usize = 2048;
const HC: usize = 4;
const RANK: usize = 256;
const EPS: f32 = 1e-6;
/// Two full 512-row slabs and a tail.
const ROWS: usize = 1100;

struct Lcg(u64);
impl Lcg {
    fn f(&mut self) -> f32 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((self.0 >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
    }
    fn bf16s(&mut self, n: usize, scale: f32) -> Vec<u8> {
        (0..n)
            .flat_map(|_| half::bf16::from_f32(self.f() * scale).to_le_bytes())
            .collect()
    }
    fn f32s(&mut self, n: usize, base: f32, scale: f32) -> Vec<u8> {
        (0..n)
            .flat_map(|_| (base + self.f() * scale).to_le_bytes())
            .collect()
    }
}

fn up(g: &dyn GpuBackend, bytes: &[u8]) -> DevicePtr {
    let p = g.alloc(bytes.len()).unwrap();
    g.copy_h2d(bytes, p).unwrap();
    p
}

fn site(g: &dyn GpuBackend, rng: &mut Lcg) -> HcSiteWeights {
    let wide = HC * H;
    HcSiteWeights {
        hc_fn: DevicePtr::NULL,
        hc_fn_bf16: DevicePtr::NULL,
        hc_base: DevicePtr::NULL,
        hc_scale: DevicePtr::NULL,
        lowrank: Some(HcLowRank {
            norm_w: up(g, &rng.f32s(wide, 0.0, 0.1)),
            down_w: up(g, &rng.bf16s(RANK * wide, 0.02)),
            up_w: up(g, &rng.bf16s(RANK * wide, 0.05)),
            inject_w: up(g, &rng.bf16s(HC * wide, 0.01)),
            rank: RANK,
            fp8: None,
            down_fp8_w: DevicePtr::NULL,
            down_fp8_scale: DevicePtr::NULL,
            up_fp8_w: DevicePtr::NULL,
            up_fp8_scale: DevicePtr::NULL,
        }),
    }
}

#[test]
#[ignore = "GPU; needs ATLAS_QWEN4EXP_PREFILL_HC=1"]
fn a_row_does_not_depend_on_the_width_of_its_pass() {
    assert!(fast::hc_requested(), "set ATLAS_QWEN4EXP_PREFILL_HC=1");
    let set = atlas_kernels::ptx_for_exact_target("qwen4-35b-a3b", "nvfp4").expect("target set");
    let gpu = spark_runtime::cuda_backend::AtlasCudaBackend::new(0, &set.modules).unwrap();
    let g: &dyn GpuBackend = &gpu;
    let mut rng = Lcg(0x5EA7);
    let hc = HcWeights {
        attn: site(g, &mut rng),
        ffn: site(g, &mut rng),
        head: None,
        hc_mult: HC,
        sinkhorn_iters: 0,
        hc_eps: 0.0,
        is_first_model_layer: false,
        is_last_model_layer: false,
    };
    let (k_pre, k_post) = (
        g.kernel("hyper_connection", "hc_pre").unwrap(),
        g.kernel("hyper_connection", "hc_post").unwrap(),
    );
    let layout = spark_runtime::buffers::hc_pre_scratch_layout(ROWS, HC * H, RANK, HC);
    let scratch = g.alloc(layout.total).unwrap();
    let comb = g.alloc(ROWS * HC * HC * 4).unwrap();
    let highway0 = rng.f32s(ROWS * HC * H, 0.0, 3.0);
    let inj0 = rng.f32s(ROWS * HC, 1.0, 1.0);
    let block = up(g, &rng.bf16s(ROWS * H, 1.0));
    let (highway, inj, y) = (
        g.alloc(highway0.len()).unwrap(),
        g.alloc(inj0.len()).unwrap(),
        g.alloc(ROWS * H * 2).unwrap(),
    );
    let _scope = qwen4exp_rowinv::enter_test(g, 2048, false, true);

    // Every row in passes of `width` rows; returns [highway, y, inj] and how
    // many passes the fused seam served.
    let run = |width: usize, fuse: bool| {
        g.copy_h2d(&highway0, highway).unwrap();
        g.copy_h2d(&inj0, inj).unwrap();
        let mut fused = 0;
        for at in (0..ROWS).step_by(width) {
            let n = width.min(ROWS - at) as u32;
            let (b, s, o, i) = (
                block.offset(at * H * 2),
                highway.offset(at * HC * H * 4),
                y.offset(at * H * 2),
                inj.offset(at * HC * 4),
            );
            let h = H as u32;
            if fuse
                && fast::hc_post_pre_seam(g, &hc, &hc.ffn, b, s, o, i, scratch, n, h, EPS, 0)
                    .unwrap()
            {
                fused += 1;
                continue;
            }
            ops::hc_post_site(g, k_post, &hc, b, s, i, comb, s, n, h, 0).unwrap();
            ops::hc_pre_site(g, k_pre, s, &hc.ffn, &hc, o, i, comb, scratch, n, h, EPS, 0).unwrap();
        }
        g.synchronize(0).unwrap();
        let read = |p, len| {
            let mut v = vec![0u8; len];
            g.copy_d2h(p, &mut v).unwrap();
            v
        };
        let out = [
            read(highway, highway0.len()),
            read(y, ROWS * H * 2),
            read(inj, inj0.len()),
        ];
        (out, fused)
    };

    let (want, fused) = run(ROWS, true);
    assert_eq!(fused, 1, "the tall pass must take the fused seam");
    for (width, fuse) in [(ROWS, false), (512, true), (64, true), (7, true), (1, true)] {
        let (got, _) = run(width, fuse);
        for (name, (g, w)) in ["highway", "y", "inj"].iter().zip(got.iter().zip(&want)) {
            assert!(
                g == w,
                "{name} differs: passes of {width} rows, fuse {fuse}"
            );
        }
    }
}
