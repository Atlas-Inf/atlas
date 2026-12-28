// SPDX-License-Identifier: AGPL-3.0-only

//! `fast_weights` off unix (Windows): the loader itself is unix-only
//! (`O_DIRECT`, raw fds), but reading part of a deferred tensor is not, and
//! model loaders call it unconditionally. Same API, buffered positional reads.

use anyhow::Result;

#[path = "deferred_slice.rs"]
mod deferred_slice;

#[path = "read_ahead.rs"]
mod read_ahead;

pub use deferred_slice::{
    SliceAxis, SliceBytes, decode_deferred_csf_scale, read_deferred_slice, with_deferred_slice,
};
pub use read_ahead::{Limits, read_ahead};

/// The shard at `path`, for its header, and its length.
pub(crate) fn open_header(path: &std::path::Path) -> Result<(std::fs::File, u64)> {
    let file = std::fs::File::open(path)?;
    let len = file.metadata()?.len();
    Ok((file, len))
}

/// The `len` bytes at `start` within a deferred tensor (buffered: there is no
/// `O_DIRECT` here).
fn read_deferred_bytes(
    d: &crate::weights::DeferredTensor,
    start: usize,
    len: usize,
) -> Result<Vec<u8>> {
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
    Ok(buf)
}

/// Run `f` over what [`read_deferred_bytes`] reads.
pub fn with_deferred_bytes<T>(
    d: &crate::weights::DeferredTensor,
    start: usize,
    len: usize,
    f: impl FnOnce(&[u8]) -> Result<T>,
) -> Result<T> {
    f(&read_deferred_bytes(d, start, len)?)
}
