// SPDX-License-Identifier: AGPL-3.0-only

//! A checkpoint shard to read from: this machine's file, or the home
//! rank's when this machine has none and the launch keeps one copy ([`super::one_copy`]).

use super::direct_io::{AlignedBuffer, aligned_window, open_direct, pread_window};
use super::one_copy::{self, Remote};
use anyhow::{Context, Result, ensure};
use std::fs::File;
use std::io::Read;
use std::os::unix::io::AsRawFd;
use std::path::Path;

enum Bytes {
    Local { file: File, direct: bool },
    Remote { from: &'static Remote, name: String },
}

pub(super) struct ShardFile {
    bytes: Bytes,
    len: u64,
}

impl ShardFile {
    /// Open the shard at `path`, with `O_DIRECT` if `direct` and the
    /// filesystem allows it. A shard that is here is read here.
    pub(super) fn open(path: &Path, direct: bool) -> Result<Self> {
        if let Some((from, name)) = one_copy::remote_for(path) {
            let len = from.size(&name)?;
            let bytes = Bytes::Remote { from, name };
            return Ok(Self { bytes, len });
        }
        let opened = match direct.then(|| open_direct(path)) {
            Some(Ok(file)) => Ok((file, true)),
            _ => File::open(path).map(|file| (file, false)),
        };
        let (file, direct) =
            opened.with_context(|| format!("Failed to open {}", path.display()))?;
        let len = file.metadata()?.len();
        let bytes = Bytes::Local { file, direct };
        Ok(Self { bytes, len })
    }

    pub(super) fn len(&self) -> u64 {
        self.len
    }

    /// Whether reads must keep to `O_DIRECT`'s alignment.
    pub(super) fn is_direct(&self) -> bool {
        matches!(self.bytes, Bytes::Local { direct: true, .. })
    }

    /// This machine's file, if that is what is read.
    pub(super) fn local(&self) -> Option<&File> {
        match &self.bytes {
            Bytes::Local { file, .. } => Some(file),
            Bytes::Remote { .. } => None,
        }
    }

    /// Read up to `window` bytes at `start` into `dst` and return how many
    /// arrived: at least `need`, fewer than `window` only at the file's end.
    ///
    /// # Safety
    /// `dst` must be valid for `window` bytes of writes.
    pub(super) unsafe fn read_window(
        &self,
        dst: *mut u8,
        start: u64,
        window: usize,
        need: usize,
    ) -> Result<usize> {
        match &self.bytes {
            // SAFETY: the caller's promise about `dst`; the file is open.
            Bytes::Local { file, .. } => unsafe {
                pread_window(file.as_raw_fd(), dst, start, window, need)
            },
            Bytes::Remote { from, name } => {
                let there = self.len.saturating_sub(start).min(window as u64) as usize;
                ensure!(
                    there >= need,
                    "short read: {name} has {there} bytes at offset {start}, need {need}"
                );
                // SAFETY: `there <= window`, which the caller made writable.
                unsafe { from.read(name, start, dst, there) }?;
                Ok(there)
            }
        }
    }

    /// The `len` bytes at `offset`, in a buffer of their own.
    pub(super) fn read(&self, offset: u64, len: usize) -> Result<ShardBytes> {
        let (start, window, at) = aligned_window(offset, len, self.is_direct());
        let mut buf = AlignedBuffer::new(window);
        debug_assert!(buf.spare_len() >= window);
        // SAFETY: `spare_ptr()` is `buf`'s first unwritten byte, with at least
        // `window` bytes of capacity behind it.
        let filled = unsafe { self.read_window(buf.spare_ptr(), start, window, at + len) }?;
        // Only now are those bytes initialised: before this the buffer must
        // not be viewed as a `&[u8]` at all.
        buf.mark_initialised(filled);
        Ok(ShardBytes { buf, at, len })
    }
}

/// Bytes read from a shard, within the aligned window that holds them.
pub(super) struct ShardBytes {
    buf: AlignedBuffer,
    at: usize,
    len: usize,
}

impl AsRef<[u8]> for ShardBytes {
    fn as_ref(&self) -> &[u8] {
        &self.buf.as_slice()[self.at..self.at + self.len]
    }
}

/// The shard at `path` from its start, for its header, and its length.
pub(crate) fn open_header(path: &Path) -> Result<(impl Read, u64)> {
    let file = ShardFile::open(path, false)?;
    let len = file.len();
    Ok((Header { file, at: 0 }, len))
}

struct Header {
    file: ShardFile,
    at: u64,
}

impl Read for Header {
    fn read(&mut self, out: &mut [u8]) -> std::io::Result<usize> {
        // SAFETY: `out` is writable for its own length.
        let n = unsafe {
            self.file
                .read_window(out.as_mut_ptr(), self.at, out.len(), 0)
        }
        .map_err(std::io::Error::other)?;
        self.at += n as u64;
        Ok(n)
    }
}

#[cfg(test)]
#[path = "shard_file_tests.rs"]
mod tests;
