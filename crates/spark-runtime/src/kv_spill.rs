// SPDX-License-Identifier: AGPL-3.0-only

//! File-backed KV cache spill manager.
//!
//! Manages swap files for sequence-level KV cache + SSM state overflow.
//! The serialization format is owned by the Model; this module handles
//! file lifecycle and disk space enforcement.

use anyhow::Result;
use std::collections::HashMap;
use std::fs;
use std::io::{self, BufReader, BufWriter, Write};
use std::path::PathBuf;

/// Manages swap file creation, opening, deletion, and space limits.
pub struct KvSpillManager {
    spill_dir: PathBuf,
    next_id: u64,
    max_bytes: u64,
    /// Bytes each complete swap file holds.
    sizes: HashMap<u64, u64>,
}

/// A swap file that refuses to grow past what is left of the budget, so a
/// save fails instead of filling the disk (or the memory behind a tmpfs).
pub struct SpillFile {
    file: fs::File,
    left: u64,
}

impl Write for SpillFile {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        if buf.len() as u64 > self.left {
            return Err(io::Error::other("swap space is full (--swap-space-gb)"));
        }
        let n = self.file.write(buf)?;
        self.left -= n as u64;
        Ok(n)
    }

    fn flush(&mut self) -> io::Result<()> {
        self.file.flush()
    }
}

impl KvSpillManager {
    /// Create a new spill manager rooted at `spill_dir` with a byte budget.
    ///
    /// Creates the directory if it doesn't exist. Removes any stale files
    /// from prior runs.
    pub fn new(spill_dir: PathBuf, max_bytes: u64) -> Result<Self> {
        if spill_dir.exists() {
            // Clean stale swap files from prior runs.
            for entry in fs::read_dir(&spill_dir)? {
                let entry = entry?;
                if entry.file_name().to_string_lossy().starts_with("swap_") {
                    let _ = fs::remove_file(entry.path());
                }
            }
        } else {
            fs::create_dir_all(&spill_dir)?;
        }
        Ok(Self {
            spill_dir,
            next_id: 0,
            max_bytes,
            sizes: HashMap::new(),
        })
    }

    /// Create a new swap file. Returns `(id, buffered_writer)`; the writer
    /// fails once the files together would pass the budget.
    pub fn create_file(&mut self) -> Result<(u64, BufWriter<SpillFile>)> {
        let id = self.next_id;
        self.next_id += 1;
        let path = self.file_path(id);
        let file = fs::File::create(&path)?;
        let left = self.max_bytes.saturating_sub(self.used_bytes());
        Ok((id, BufWriter::new(SpillFile { file, left })))
    }

    /// Open an existing swap file for reading.
    pub fn open_file(&self, id: u64) -> Result<BufReader<fs::File>> {
        let path = self.file_path(id);
        let file = fs::File::open(&path)?;
        Ok(BufReader::new(file))
    }

    /// Remove a swap file and reclaim its disk usage.
    pub fn remove_file(&mut self, id: u64) -> Result<()> {
        fs::remove_file(self.file_path(id))?;
        self.sizes.remove(&id);
        Ok(())
    }

    /// Record bytes written to a swap file (call after flush).
    pub fn record_usage(&mut self, id: u64) {
        let path = self.file_path(id);
        if let Ok(meta) = fs::metadata(&path) {
            self.sizes.insert(id, meta.len());
        }
    }

    /// Current disk usage in bytes.
    pub fn used_bytes(&self) -> u64 {
        self.sizes.values().sum()
    }

    fn file_path(&self, id: u64) -> PathBuf {
        self.spill_dir.join(format!("swap_{id}.bin"))
    }
}

impl Drop for KvSpillManager {
    fn drop(&mut self) {
        // Best-effort cleanup of remaining swap files.
        if let Ok(entries) = fs::read_dir(&self.spill_dir) {
            for entry in entries.flatten() {
                if entry.file_name().to_string_lossy().starts_with("swap_") {
                    let _ = fs::remove_file(entry.path());
                }
            }
        }
        // And the directory itself. It is named per-PID, so a server that
        // clears its files but leaves the directory strands one empty
        // directory per start, forever — 28 of them had collected on the test
        // box. The shared path this replaced could not accumulate, so the
        // per-PID fix for cross-process wipes brought this with it.
        //
        // `remove_dir` refuses a non-empty directory, which is the behaviour
        // to want: anything left in there is not ours to delete.
        let _ = fs::remove_dir(&self.spill_dir);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    fn temp_dir() -> PathBuf {
        std::env::temp_dir().join(format!(
            "atlas_spill_test_{}",
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ))
    }

    #[test]
    fn test_create_open_remove_lifecycle() {
        let dir = temp_dir();
        let mut mgr = KvSpillManager::new(dir.clone(), 1024 * 1024).unwrap();

        // Create and write data.
        let (id, mut writer) = mgr.create_file().unwrap();
        writer.write_all(&[1u8; 256]).unwrap();
        writer.flush().unwrap();
        drop(writer);
        mgr.record_usage(id);
        assert_eq!(mgr.used_bytes(), 256);

        // Open and read back.
        let mut reader = mgr.open_file(id).unwrap();
        let mut buf = Vec::new();
        std::io::Read::read_to_end(&mut reader, &mut buf).unwrap();
        assert_eq!(buf.len(), 256);
        assert!(buf.iter().all(|&b| b == 1));

        // Remove.
        mgr.remove_file(id).unwrap();
        assert_eq!(mgr.used_bytes(), 0);
        assert!(!dir.join("swap_0.bin").exists());

        // Cleanup test dir.
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_save_past_the_budget_fails_and_gives_its_space_back() {
        let dir = temp_dir();
        let mut mgr = KvSpillManager::new(dir.clone(), 512).unwrap();
        let save = |mgr: &mut KvSpillManager, bytes: usize| {
            let (id, mut w) = mgr.create_file().unwrap();
            let r = w.write_all(&vec![0u8; bytes]).and_then(|()| w.flush());
            // As a failed save does: the file goes, buffered bytes with it.
            drop(w);
            match r {
                Ok(()) => mgr.record_usage(id),
                Err(_) => mgr.remove_file(id).unwrap(),
            }
            r.is_ok()
        };
        assert!(save(&mut mgr, 300));
        assert!(!save(&mut mgr, 213), "300 + 213 > 512");
        assert_eq!(mgr.used_bytes(), 300, "the failed save took nothing");
        assert!(save(&mut mgr, 212), "exactly full");
        mgr.remove_file(0).unwrap();
        assert!(save(&mut mgr, 300));

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_stale_cleanup_on_new() {
        let dir = temp_dir();
        fs::create_dir_all(&dir).unwrap();

        // Create a stale swap file.
        fs::write(dir.join("swap_99.bin"), [0u8; 64]).unwrap();
        assert!(dir.join("swap_99.bin").exists());

        // Creating a new manager should clean it up.
        let _mgr = KvSpillManager::new(dir.clone(), 1024).unwrap();
        assert!(!dir.join("swap_99.bin").exists());

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_drop_cleanup() {
        let dir = temp_dir();
        {
            let mut mgr = KvSpillManager::new(dir.clone(), 1024).unwrap();
            let (_, mut writer) = mgr.create_file().unwrap();
            writer.write_all(&[0u8; 32]).unwrap();
            writer.flush().unwrap();
            drop(writer);
            // mgr drops here.
        }
        // File should be cleaned up by Drop.
        assert!(!dir.join("swap_0.bin").exists());
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_sequential_ids() {
        let dir = temp_dir();
        let mut mgr = KvSpillManager::new(dir.clone(), 1024 * 1024).unwrap();

        let (id0, w0) = mgr.create_file().unwrap();
        drop(w0);
        let (id1, w1) = mgr.create_file().unwrap();
        drop(w1);

        assert_eq!(id0, 0);
        assert_eq!(id1, 1);

        let _ = fs::remove_dir_all(&dir);
    }
}

#[cfg(test)]
mod dir_cleanup_tests {
    use super::*;

    #[test]
    fn dropping_the_manager_leaves_no_directory_behind() {
        // The path is per-PID, so clearing the files but keeping the directory
        // strands one empty directory per server start, forever. 28 had
        // collected on the test box before this was noticed.
        let dir = std::env::temp_dir().join(format!(
            "atlas_spill_cleanup_{}_{:?}",
            std::process::id(),
            std::thread::current().id()
        ));
        {
            let mgr = KvSpillManager::new(dir.clone(), 1024).expect("constructs");
            assert!(dir.exists(), "the manager creates its directory");
            drop(mgr);
        }
        assert!(!dir.exists(), "and removes it again");
    }

    #[test]
    fn a_directory_holding_someone_elses_file_is_left_alone() {
        // `remove_dir` refuses a non-empty directory, which is the behaviour to
        // want: anything not ours is not ours to delete.
        let dir = std::env::temp_dir().join(format!(
            "atlas_spill_shared_{}_{:?}",
            std::process::id(),
            std::thread::current().id()
        ));
        std::fs::create_dir_all(&dir).expect("mkdir");
        std::fs::write(dir.join("not-ours.txt"), b"keep me").expect("write");
        {
            let _mgr = KvSpillManager::new(dir.clone(), 1024).expect("constructs");
        }
        assert!(dir.exists(), "a directory with a foreign file survives");
        assert!(dir.join("not-ours.txt").exists(), "and so does the file");
        let _ = std::fs::remove_dir_all(&dir);
    }
}
