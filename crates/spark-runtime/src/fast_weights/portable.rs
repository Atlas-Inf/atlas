// SPDX-License-Identifier: AGPL-3.0-only

//! `fast_weights` off unix (Windows): the loader itself is unix-only
//! (`O_DIRECT`, raw fds), but reading part of a deferred tensor is not, and
//! model loaders call it unconditionally. Same API, buffered positional reads.

use anyhow::Result;

#[path = "deferred_slice.rs"]
mod deferred_slice;

pub use deferred_slice::{SliceAxis, decode_deferred_csf_scale, with_deferred_slice};

/// Run `f` over `len` bytes at `start` within a deferred tensor (buffered:
/// there is no `O_DIRECT` here).
pub fn with_deferred_bytes<T>(
    d: &crate::weights::DeferredTensor,
    start: usize,
    len: usize,
    f: impl FnOnce(&[u8]) -> Result<T>,
) -> Result<T> {
    use std::os::windows::fs::FileExt;
    let file = std::fs::File::open(&d.path)?;
    let mut buf = vec![0u8; len];
    let (mut done, at) = (0usize, d.offset + start as u64);
    while done < len {
        let n = file.seek_read(&mut buf[done..], at + done as u64)?;
        anyhow::ensure!(
            n > 0,
            "{}: short read at {}",
            d.path.display(),
            at + done as u64
        );
        done += n;
    }
    f(&buf)
}
