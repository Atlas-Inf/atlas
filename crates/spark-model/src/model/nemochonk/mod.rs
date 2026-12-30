// SPDX-License-Identifier: AGPL-3.0-only

//! Native NemoChonk Nano text model.

use anyhow::{Context, Result, bail, ensure};
use spark_runtime::{
    gpu::{DevicePtr as P, GpuBackend},
    kernel_args::KernelLaunch,
};
use std::path::Path;

mod forward;
mod model_trait;
mod runtime;
mod weights;

pub const PATTERN: &str =
    "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-";
pub const MAX_PROMPT_TILE: usize = 32768;
pub const VOCAB: u32 = 262144;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Block {
    pub(crate) idx: usize,
    pub(crate) sparse: bool,
    pub(crate) ffn: Option<u8>,
}
impl Block {
    pub(crate) fn ffn_key(&self) -> usize {
        self.idx + usize::from(self.ffn == Some(b'-'))
    }
}

pub(crate) fn plan(p: &str) -> Result<Vec<Block>> {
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

pub(crate) fn launch(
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

pub(crate) struct Schedule {
    pub(crate) width: usize,
    pub(crate) tiled: bool,
    pub(crate) fp8: bool,
    pub(crate) nv4: bool,
}

mod profile {
    use anyhow::Result;
    pub(crate) fn mark(_name: &'static str) -> Result<()> {
        Ok(())
    }
}

mod dflash2 {
    use spark_runtime::gpu::DevicePtr;
    pub(crate) struct DFlash2 {
        pub(crate) tap_blocks: Vec<usize>,
        pub(crate) tap_mode: u32,
        pub(crate) tap_buf: DevicePtr,
    }
}

mod pages {
    use anyhow::Result;
    use spark_runtime::gpu::DevicePtr;
    pub(crate) struct Pool {
        pub(crate) base: DevicePtr,
        pub(crate) limit: usize,
    }
    impl Pool {
        pub(crate) fn new(_cap: usize, _banks: usize, _row: usize) -> Result<Self> {
            anyhow::bail!("NemoChonk dynamic KV pool is not available in spark serve")
        }
    }
    pub(crate) fn rounded(n: usize) -> usize {
        n.next_multiple_of(64)
    }
}

pub(crate) struct NemoChonkModel {
    cell: parking_lot::Mutex<Option<runtime::ModelCell>>,
}

#[cfg(test)]
mod tests {
    #[test]
    fn plan_nano_pattern() {
        let blocks = super::plan(super::PATTERN).unwrap();
        assert_eq!(blocks.len(), 40);
        assert_eq!(blocks.iter().filter(|b| b.sparse).count(), 8);
        assert_eq!(blocks.iter().filter(|b| !b.sparse).count(), 32);
        let sparse: Vec<_> = blocks.iter().filter(|b| b.sparse).map(|b| b.idx).collect();
        assert_eq!(sparse, [5, 12, 21, 30, 39, 48, 57, 64]);
        assert_eq!(blocks.iter().filter(|b| b.ffn == Some(b'E')).count(), 28);
        assert_eq!(blocks.iter().filter(|b| b.ffn == Some(b'-')).count(), 4);
    }

    #[test]
    fn prompt_tile_and_workspace_layout() {
        assert_eq!(super::forward::tile(4, 2048), 4);
        assert_eq!(super::forward::tile(128, 2048), 128);
        assert_eq!(super::forward::tile(2160, 2048), 1920);
        let (slots, total) = super::forward::layout(2050, true, false);
        assert_eq!(slots.len(), 26);
        assert_eq!(slots[0], 0);
        assert!(slots[1] > slots[0]);
        assert!(slots[13] > slots[12]);
        assert!(slots.iter().all(|x| x % 256 == 0));
        assert_eq!(total % 256, 0);
        assert!(total > slots[24]);
        let (strict_slots, strict_total) = super::forward::layout(8, false, false);
        assert!(strict_total < total);
        assert!(strict_slots.iter().all(|x| x % 256 == 0));
    }
}
