// SPDX-License-Identifier: AGPL-3.0-only

//! Reads that run ahead of the one thread that uses them, handed to it in
//! order. One reader waiting on one read at a time is what bounds a checkpoint
//! of many small tensors (~0.7 GB/s over a GLM-5 TP4 rank's shards).

use anyhow::{Result, anyhow, bail};
use std::collections::BTreeMap;
use std::sync::{Condvar, Mutex, MutexGuard, PoisonError};

/// How far the reads may run ahead of the item wanted next, which is always
/// read whatever its size.
#[derive(Clone, Copy, Debug)]
pub struct Limits {
    /// Reader threads.
    pub readers: usize,
    /// Items read or being read.
    pub items: usize,
    /// Bytes read or being read.
    pub bytes: usize,
}

struct State<T> {
    /// The next item a reader may claim.
    next: usize,
    /// Items handed over.
    taken: usize,
    /// Bytes read or being read, not yet handed over.
    held: usize,
    ready: BTreeMap<usize, Result<T>>,
    /// Raised when nothing more is wanted, or when a reader died.
    stop: bool,
}

struct Shared<T> {
    state: Mutex<State<T>>,
    /// Signalled when a reader may claim again.
    room: Condvar,
    /// Signalled when a read arrives.
    arrived: Condvar,
}

impl<T> Shared<T> {
    fn lock(&self) -> MutexGuard<'_, State<T>> {
        // Nothing panics while holding it.
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }
}

/// Stops the readers and wakes everyone when dropped, so that no early return
/// or panic, on either side, leaves the other waiting.
struct StopOnDrop<'a, T>(&'a Shared<T>);

impl<T> Drop for StopOnDrop<'_, T> {
    fn drop(&mut self) {
        self.0.lock().stop = true;
        self.0.room.notify_all();
        self.0.arrived.notify_all();
    }
}

/// `read(i)` for every `i` in `0..count` on reader threads, `bytes(i)` being
/// its size, and `take(i, what it read)` on this thread in order. The first
/// error, of either, ends it; every reader is joined before it returns.
pub fn read_ahead<T: Send>(
    limits: Limits,
    count: usize,
    bytes: impl Fn(usize) -> usize + Sync,
    read: impl Fn(usize) -> Result<T> + Sync,
    mut take: impl FnMut(usize, T) -> Result<()>,
) -> Result<()> {
    let shared = Shared {
        state: Mutex::new(State {
            next: 0,
            taken: 0,
            held: 0,
            ready: BTreeMap::new(),
            stop: false,
        }),
        room: Condvar::new(),
        arrived: Condvar::new(),
    };
    let claim = || -> Option<usize> {
        let mut s = shared.lock();
        loop {
            if s.stop || s.next >= count {
                return None;
            }
            let (idx, len) = (s.next, bytes(s.next));
            if idx == s.taken || (idx < s.taken + limits.items && s.held + len <= limits.bytes) {
                s.next += 1;
                s.held += len;
                return Some(idx);
            }
            s = shared.room.wait(s).unwrap_or_else(PoisonError::into_inner);
        }
    };
    let reader = || {
        while let Some(idx) = claim() {
            let died = StopOnDrop(&shared);
            let result = read(idx);
            std::mem::forget(died);
            shared.lock().ready.insert(idx, result);
            shared.arrived.notify_one();
        }
    };
    std::thread::scope(|scope| {
        let readers: Vec<_> = (0..limits.readers.clamp(1, count.max(1)))
            .map(|_| scope.spawn(reader))
            .collect();
        let consumed = (|| {
            let _stop = StopOnDrop(&shared);
            for want in 0..count {
                let mut s = shared.lock();
                let result = loop {
                    if let Some(result) = s.ready.remove(&want) {
                        break result;
                    }
                    if s.stop {
                        bail!("a reader thread panicked");
                    }
                    s = shared
                        .arrived
                        .wait(s)
                        .unwrap_or_else(PoisonError::into_inner);
                };
                s.taken = want + 1;
                s.held -= bytes(want);
                drop(s);
                shared.room.notify_all();
                take(want, result?)?;
            }
            Ok(())
        })();
        let mut panicked = 0;
        for reader in readers {
            panicked += usize::from(reader.join().is_err());
        }
        match panicked {
            0 => consumed,
            n => Err(anyhow!("{n} reader thread(s) panicked")),
        }
    })
}

#[cfg(test)]
#[path = "read_ahead_tests.rs"]
mod tests;
