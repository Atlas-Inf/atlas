// SPDX-License-Identifier: AGPL-3.0-only

//! OneCopy: one copy of the weights for all the ranks. One rank's machine, the
//! home, keeps the shards on its SSD; a rank whose machine does not have one
//! reads it from there over the link the ranks already share, and only while it
//! loads. Everything else in the model's directory, a shard its index does not
//! name included, has to be on every machine.
//!
//! This re-implements an idea of Herlon Aguiar's (@mxfp0, Zero Hops): one copy
//! of the weights for four Sparks, read over the ring, with DeepSeek's Engram
//! tables kept on each. "Can four Sparks share storage faster than local
//! NVMe?", 2026-12-28, <https://zerohops.ai/blog/beegfs-four-sparks/>. That
//! setup stripes the files over all four SSDs with BeeGFS; here one SSD holds
//! them and the engine serves them itself, sharing no code with either.
//!
//! A request is `[op, name length: u16, offset: u64, length: u64, name]` and a
//! reply `[status, length: u64, bytes]`, little-endian, any number to a
//! connection. Only `.safetensors` files under the model's own directory are
//! served, for reading, to whoever reaches the address it listens on: that of
//! the ranks' private link.

use super::shard_file::ShardFile;
use anyhow::{Context, Result, bail, ensure};
use std::collections::HashMap;
use std::io::{Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::path::{Component, Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, OnceLock, PoisonError};
use std::time::{Duration, Instant};

const OP_SIZE: u8 = 0;
const OP_READ: u8 = 1;
const OK: u8 = 0;
const FAILED: u8 = 1;
const REQUEST_HEAD: usize = 19;
const REPLY_HEAD: usize = 9;

/// The most a request may ask for; a longer read is several.
const MAX_READ: usize = 16 << 20;
/// More than every reader of three other ranks.
const MAX_CONNECTIONS: usize = 128;
/// The home may still be starting.
const CONNECT_WITHIN: Duration = Duration::from_secs(300);
/// How long one read or write may stall before the other side counts as gone.
const STALLED: Duration = Duration::from_secs(60);

/// The home's shards, as this rank reads them.
pub(super) struct Remote {
    addr: SocketAddr,
    /// This rank's model directory, whose missing shards are asked for by
    /// their path within it.
    root: PathBuf,
    connect_within: Duration,
    idle: Mutex<Vec<TcpStream>>,
    sizes: Mutex<HashMap<String, u64>>,
}

static REMOTE: OnceLock<Remote> = OnceLock::new();

/// Read the shards that `root` lacks from the rank serving them at `addr`.
pub fn fetch_missing(root: &Path, addr: SocketAddr) -> Result<()> {
    ensure!(
        REMOTE.set(Remote::new(root, addr, CONNECT_WITHIN)).is_ok(),
        "OneCopy: the rank to read weights from is already set"
    );
    Ok(())
}

/// The model is loaded: close the connections kept between reads. A later read
/// opens its own.
pub fn hang_up() {
    if let Some(remote) = REMOTE.get() {
        remote.hang_up();
    }
}

/// Where to read `path` from, when that is not here.
pub(super) fn remote_for(path: &Path) -> Option<(&'static Remote, String)> {
    let remote = REMOTE.get()?;
    Some((remote, remote.name_of(path)?))
}

impl Remote {
    fn new(root: &Path, addr: SocketAddr, connect_within: Duration) -> Self {
        Self {
            addr,
            root: root.to_path_buf(),
            connect_within,
            idle: Mutex::new(Vec::new()),
            sizes: Mutex::new(HashMap::new()),
        }
    }

    /// The name to ask for `path` by: none for a file that is here, or that is
    /// not one of the model's shards.
    fn name_of(&self, path: &Path) -> Option<String> {
        let name = path.strip_prefix(&self.root).ok()?;
        let name = is_shard(name).then(|| name.to_str())??;
        (!path.exists()).then(|| name.to_string())
    }

    fn idle(&self) -> MutexGuard<'_, Vec<TcpStream>> {
        self.idle.lock().unwrap_or_else(PoisonError::into_inner)
    }

    fn hang_up(&self) {
        self.idle().clear();
    }

    fn connect(&self) -> Result<TcpStream> {
        let idle = self.idle().pop();
        if let Some(stream) = idle {
            return Ok(stream);
        }
        let start = Instant::now();
        loop {
            match TcpStream::connect_timeout(&self.addr, Duration::from_secs(5)) {
                Ok(stream) => return tuned(stream).context("OneCopy: set up the connection"),
                Err(e) if start.elapsed() >= self.connect_within => {
                    return Err(e).with_context(|| {
                        format!("OneCopy: no rank serves weights at {}", self.addr)
                    });
                }
                Err(_) => std::thread::sleep(Duration::from_millis(250)),
            }
        }
    }

    /// Send one request and hand the reply's bytes, `want` of them, to `take`.
    fn ask(
        &self,
        op: u8,
        name: &str,
        offset: u64,
        want: usize,
        take: impl FnOnce(&mut TcpStream) -> std::io::Result<()>,
    ) -> Result<()> {
        let mut stream = self.connect()?;
        let exchange = || -> Result<()> {
            let mut request = Vec::with_capacity(REQUEST_HEAD + name.len());
            request.push(op);
            request.extend(u16::try_from(name.len())?.to_le_bytes());
            request.extend(offset.to_le_bytes());
            request.extend((want as u64).to_le_bytes());
            request.extend(name.as_bytes());
            stream.write_all(&request)?;
            let mut head = [0u8; REPLY_HEAD];
            stream.read_exact(&mut head)?;
            let len = le_u64(&head[1..]);
            if head[0] != OK {
                let mut why = String::new();
                (&mut stream).take(len.min(4096)).read_to_string(&mut why)?;
                bail!("the home answered: {why}");
            }
            ensure!(len == want as u64, "{len} bytes came for {want}");
            Ok(take(&mut stream)?)
        };
        exchange().with_context(|| {
            format!(
                "OneCopy: {want} bytes at {offset} of {name} from {}",
                self.addr
            )
        })?;
        // A connection that failed is dropped: what it carries next is unknown.
        self.idle().push(stream);
        Ok(())
    }

    /// The length of the shard `name`, asked for once.
    pub(super) fn size(&self, name: &str) -> Result<u64> {
        let sizes = || self.sizes.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some(&len) = sizes().get(name) {
            return Ok(len);
        }
        let mut len = [0u8; 8];
        self.ask(OP_SIZE, name, 0, 8, |s| s.read_exact(&mut len))?;
        let len = u64::from_le_bytes(len);
        sizes().insert(name.to_string(), len);
        Ok(len)
    }

    /// Read `len` bytes at `offset` of the shard `name` into `dst`.
    ///
    /// # Safety
    /// `dst` must be valid for `len` bytes of writes.
    pub(super) unsafe fn read(
        &self,
        name: &str,
        offset: u64,
        dst: *mut u8,
        len: usize,
    ) -> Result<()> {
        let mut done = 0;
        while done < len {
            let n = (len - done).min(MAX_READ);
            self.ask(OP_READ, name, offset + done as u64, n, |s| {
                // SAFETY: `done + n <= len`, which the caller made writable.
                unsafe { read_exact_into(s, dst.add(done), n) }
            })?;
            done += n;
        }
        Ok(())
    }
}

/// `read_exact` into memory that may not be initialised.
///
/// # Safety
/// `dst` must be valid for `len` bytes of writes.
unsafe fn read_exact_into(s: &TcpStream, dst: *mut u8, len: usize) -> std::io::Result<()> {
    use std::os::unix::io::AsRawFd;
    let mut done = 0;
    while done < len {
        // SAFETY: the kernel writes at most `len - done` bytes at `dst + done`,
        // within what the caller made writable; the socket is open.
        let n = unsafe { libc::recv(s.as_raw_fd(), dst.add(done).cast(), len - done, 0) };
        match n {
            0 => return Err(std::io::ErrorKind::UnexpectedEof.into()),
            n if n > 0 => done += n as usize,
            _ => {
                let e = std::io::Error::last_os_error();
                if e.kind() != std::io::ErrorKind::Interrupted {
                    return Err(e);
                }
            }
        }
    }
    Ok(())
}

fn le_u64(bytes: &[u8]) -> u64 {
    bytes[..8]
        .iter()
        .rev()
        .fold(0, |n, &b| (n << 8) | u64::from(b))
}

fn tuned(stream: TcpStream) -> std::io::Result<TcpStream> {
    stream.set_nodelay(true)?;
    stream.set_read_timeout(Some(STALLED))?;
    stream.set_write_timeout(Some(STALLED))?;
    Ok(stream)
}

/// Whether `name` is a shard's path within a model directory, and stays in it.
fn is_shard(name: &Path) -> bool {
    name.extension().is_some_and(|x| x == "safetensors")
        && name.components().all(|c| matches!(c, Component::Normal(_)))
}

/// Serve the shards under `root` at `addr` until the process ends: another
/// rank may finish loading long after this one. Returns the address.
pub fn serve(root: &Path, addr: SocketAddr) -> Result<SocketAddr> {
    ensure!(
        !addr.ip().is_unspecified(),
        "OneCopy: serve weights at the address of the ranks' private link, not on every network"
    );
    let listener = TcpListener::bind(addr)
        .with_context(|| format!("OneCopy: cannot serve weights at {addr}"))?;
    let addr = listener.local_addr()?;
    let (root, open) = (Arc::new(root.to_path_buf()), Arc::new(AtomicUsize::new(0)));
    std::thread::Builder::new()
        .name("one-copy".into())
        .spawn(move || {
            for stream in listener.incoming() {
                let Ok(stream) = stream else {
                    std::thread::sleep(Duration::from_millis(50));
                    continue;
                };
                let slot = Slot::take(&open);
                if slot.1 > MAX_CONNECTIONS {
                    continue; // both dropped: the asker sees it close
                }
                let root = root.clone();
                let _ = std::thread::Builder::new()
                    .name("one-copy-read".into())
                    .spawn(move || {
                        let _slot = slot;
                        if let Err(e) = answer(&root, stream) {
                            tracing::warn!("OneCopy: a rank's connection ended: {e:#}");
                        }
                    });
            }
        })?;
    Ok(addr)
}

/// One of the open connections, and how many there were with it.
struct Slot(Arc<AtomicUsize>, usize);

impl Slot {
    fn take(open: &Arc<AtomicUsize>) -> Self {
        Self(open.clone(), open.fetch_add(1, Ordering::AcqRel) + 1)
    }
}

impl Drop for Slot {
    fn drop(&mut self) {
        if self.0.fetch_sub(1, Ordering::AcqRel) == 1 {
            #[cfg(all(target_os = "linux", target_env = "gnu"))]
            unsafe {
                unsafe extern "C" {
                    fn malloc_trim(pad: usize) -> i32;
                }
                malloc_trim(0);
            }
        }
    }
}

/// Answer one connection's requests until it closes.
fn answer(root: &Path, stream: TcpStream) -> Result<()> {
    let mut stream = tuned(stream)?;
    // A rank keeps its connections between shards, for as long as it likes.
    stream.set_read_timeout(None)?;
    let mut last: Option<(String, ShardFile)> = None;
    loop {
        let mut head = [0u8; REQUEST_HEAD];
        match stream.read_exact(&mut head) {
            Err(e) if e.kind() == std::io::ErrorKind::UnexpectedEof => return Ok(()),
            other => other?,
        }
        let mut name = vec![0u8; usize::from(u16::from_le_bytes([head[1], head[2]]))];
        stream.read_exact(&mut name)?;
        let (offset, len) = (le_u64(&head[3..]), le_u64(&head[11..]));
        let look = || -> Result<Reply> {
            let name = String::from_utf8(name)?;
            if last.as_ref().is_none_or(|(open, _)| *open != name) {
                ensure!(is_shard(Path::new(&name)), "{name:?} is not a shard's name");
                last = Some((name.clone(), ShardFile::open(&root.join(&name), true)?));
            }
            let (_, file) = last.as_ref().context("no shard open")?;
            match head[0] {
                OP_SIZE => Ok(Reply::Size(file.len().to_le_bytes())),
                OP_READ => {
                    ensure!(len <= MAX_READ as u64, "{len} bytes in one read");
                    Ok(Reply::Bytes(file.read(offset, len as usize)?))
                }
                op => bail!("unknown request {op}"),
            }
        };
        match look() {
            Ok(Reply::Size(size)) => reply(&mut stream, OK, &size)?,
            Ok(Reply::Bytes(bytes)) => reply(&mut stream, OK, bytes.as_ref())?,
            Err(e) => reply(&mut stream, FAILED, format!("{e:#}").as_bytes())?,
        }
    }
}

enum Reply {
    Size([u8; 8]),
    Bytes(super::shard_file::ShardBytes),
}

fn reply(stream: &mut TcpStream, status: u8, bytes: &[u8]) -> std::io::Result<()> {
    let mut head = [status; REPLY_HEAD];
    head[1..].copy_from_slice(&(bytes.len() as u64).to_le_bytes());
    stream.write_all(&head)?;
    stream.write_all(bytes)
}

#[cfg(test)]
#[path = "one_copy_tests.rs"]
mod tests;
