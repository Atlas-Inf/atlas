// SPDX-License-Identifier: AGPL-3.0-only

//! Single-thread Linux native AIO (`io_setup`/`io_submit`/`io_getevents`) batch
//! reader for [`super::NgramRowCache`].
//!
//! Why native AIO instead of a 64-thread `pread` pool:
//! - Works inside default Docker seccomp (`io_uring_setup` is blocked by default
//!   Docker seccomp, whereas `io_setup`/`io_submit`/`io_getevents` are allowed).
//! - Zero worker threads and zero mutex/condvar wakeups, so CPU cores (and the
//!   RDMA proxy pinned to the fastest core) are never starved.
//! - Uses 512-byte `O_DIRECT` alignment on 512 B NVMe devices (reading 512 B or
//!   1024 B per 256 B row instead of 4096–8192 B), hitting ~320k IOPS at QD=128
//!   for cold prefill and ~95 us for 8-padded decode batches on Samsung PM9C1a.

#[cfg(target_os = "linux")]
mod linux {
    use std::os::fd::AsRawFd;
    use std::ptr;

    use anyhow::{Result, bail};

    use super::super::fault::{ArenaPtrs, Fault, RowSource};

    const QD: usize = 128;
    const SLOT_BUF: usize = 8192;
    const IOCB_CMD_PREAD: u16 = 0;

    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    struct Iocb {
        aio_data: u64,
        aio_key: u32,
        aio_rw_flags: u32,
        aio_lio_opcode: u16,
        aio_reqprio: i16,
        aio_fildes: u32,
        aio_buf: u64,
        aio_nbytes: u64,
        aio_offset: i64,
        aio_reserved2: u64,
        aio_flags: u32,
        aio_resfd: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    struct IoEvent {
        data: u64,
        obj: u64,
        res: i64,
        res2: i64,
    }

    #[derive(Clone, Copy)]
    struct Pending {
        id: u64,
        dst_slot: u32,
        within: usize,
        need: usize,
        is_pad: bool,
    }

    pub(in crate::ngram_cache) struct AioReader {
        ctx: libc::c_ulong,
        bounce: *mut u8,
        bounce_len: usize,
        force_4k: bool,
        ka_rnd: u64,
    }

    // SAFETY: `AioReader` is owned exclusively inside `NgramRowCache` (behind a
    // `Mutex` in `EngramTable`) and never shared concurrently across threads.
    unsafe impl Send for AioReader {}

    impl AioReader {
        pub(in crate::ngram_cache) fn try_new() -> Option<Self> {
            if std::env::var("ATLAS_PLE_AIO").as_deref() == Ok("0") {
                return None;
            }
            let mut ctx: libc::c_ulong = 0;
            // SAFETY: kernel syscall `io_setup(QD, &ctx)`.
            let rc = unsafe { libc::syscall(libc::SYS_io_setup, QD as libc::c_uint, &mut ctx) };
            if rc != 0 {
                tracing::debug!("NgramRowCache AIO: io_setup unavailable (errno={})", rc);
                return None;
            }
            let bounce_len = QD * SLOT_BUF;
            // SAFETY: anonymous page-aligned mapping owned by `Self`.
            let bounce = unsafe {
                libc::mmap(
                    ptr::null_mut(),
                    bounce_len,
                    libc::PROT_READ | libc::PROT_WRITE,
                    libc::MAP_PRIVATE | libc::MAP_ANONYMOUS,
                    -1,
                    0,
                )
            };
            if bounce == libc::MAP_FAILED {
                unsafe { libc::syscall(libc::SYS_io_destroy, ctx) };
                return None;
            }
            Some(Self {
                ctx,
                bounce: bounce.cast::<u8>(),
                bounce_len,
                force_4k: false,
                ka_rnd: 0x9E37_79B9_7F4A_7C15,
            })
        }

        pub(in crate::ngram_cache) fn fetch_batch(
            &mut self,
            src: &RowSource<'_>,
            ptrs: &ArenaPtrs,
            faults: &[Fault],
            rows_total: u64,
            pad_multiple: usize,
        ) -> Result<()> {
            let align = if self.force_4k || src.row_stride > 512 {
                4096u64
            } else {
                512u64
            };
            match self.fetch_aligned(src, ptrs, faults, rows_total, pad_multiple, align) {
                Ok(()) => Ok(()),
                Err(_) if !self.force_4k && align == 512 => {
                    self.force_4k = true;
                    self.fetch_aligned(src, ptrs, faults, rows_total, pad_multiple, 4096)
                }
                Err(e) => Err(e),
            }
        }

        fn next_pad_offset(&mut self, src: &RowSource<'_>, rows_total: u64, align: u64) -> u64 {
            let mut x = self.ka_rnd;
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            self.ka_rnd = x;
            let span = rows_total.saturating_sub(2).max(1);
            let row = x % span;
            let byte = src.base_offset + row * src.row_stride as u64;
            byte & !(align - 1)
        }

        fn fetch_aligned(
            &mut self,
            src: &RowSource<'_>,
            ptrs: &ArenaPtrs,
            faults: &[Fault],
            rows_total: u64,
            pad_multiple: usize,
            align: u64,
        ) -> Result<()> {
            let mut iocbs = [Iocb::default(); QD];
            let mut ptr_arr = [ptr::null_mut::<Iocb>(); QD];
            let mut pending = [None::<Pending>; QD];
            let mut free_slots = [0usize; QD];
            for (i, slot) in free_slots.iter_mut().enumerate() {
                *slot = QD - 1 - i;
            }
            let mut free_top = QD;
            let mut events = [IoEvent::default(); QD];

            let mut next = 0usize;
            let mut in_flight = 0usize;
            let mut total_submitted = 0usize;
            let mut first_err: Option<anyhow::Error> = None;

            // Pad small decode batches up to a multiple of `pad_multiple` (default 8)
            // so Samsung PM9C1a trips its 8-completion IRQ threshold (~95 us vs 200 us).
            let want_pad =
                pad_multiple > 1 && faults.len() <= 64 && src.segments.is_none() && rows_total >= 4;
            let pad_count = if want_pad {
                faults.len().next_multiple_of(pad_multiple) - faults.len()
            } else {
                0
            };
            let mut pads_left = pad_count;

            while next < faults.len() || pads_left > 0 || in_flight > 0 {
                let mut to_submit = 0usize;
                while free_top > 0 && (next < faults.len() || pads_left > 0) {
                    free_top -= 1;
                    let bi = free_slots[free_top];
                    let buf_addr = unsafe { self.bounce.add(bi * SLOT_BUF) } as u64;
                    if next < faults.len() {
                        let f = &faults[next];
                        next += 1;
                        let (file, byte) = src.row_loc(f.id);
                        let off = byte & !(align - 1);
                        let within = (byte - off) as usize;
                        let need = within + src.row_stride;
                        let len = need.next_multiple_of(align as usize);
                        iocbs[bi] = Iocb {
                            aio_data: bi as u64,
                            aio_lio_opcode: IOCB_CMD_PREAD,
                            aio_fildes: file.as_raw_fd() as u32,
                            aio_buf: buf_addr,
                            aio_nbytes: len as u64,
                            aio_offset: off as i64,
                            ..Iocb::default()
                        };
                        pending[bi] = Some(Pending {
                            id: f.id,
                            dst_slot: f.slot,
                            within,
                            need,
                            is_pad: false,
                        });
                    } else {
                        pads_left -= 1;
                        let off = self.next_pad_offset(src, rows_total, align);
                        iocbs[bi] = Iocb {
                            aio_data: bi as u64,
                            aio_lio_opcode: IOCB_CMD_PREAD,
                            aio_fildes: src.file.as_raw_fd() as u32,
                            aio_buf: buf_addr,
                            aio_nbytes: align,
                            aio_offset: off as i64,
                            ..Iocb::default()
                        };
                        pending[bi] = Some(Pending {
                            id: 0,
                            dst_slot: 0,
                            within: 0,
                            need: 1,
                            is_pad: true,
                        });
                    }
                    ptr_arr[to_submit] = &mut iocbs[bi];
                    to_submit += 1;
                }

                if to_submit > 0 {
                    let mut submitted = 0usize;
                    while submitted < to_submit {
                        // SAFETY: `ptr_arr[submitted..to_submit]` points to live `iocbs`.
                        let rc = unsafe {
                            libc::syscall(
                                libc::SYS_io_submit,
                                self.ctx,
                                (to_submit - submitted) as libc::c_long,
                                ptr_arr.as_mut_ptr().add(submitted),
                            )
                        };
                        if rc > 0 {
                            submitted += rc as usize;
                            in_flight += rc as usize;
                            total_submitted += rc as usize;
                        } else {
                            let err = std::io::Error::last_os_error();
                            if err.kind() == std::io::ErrorKind::Interrupted {
                                continue;
                            }
                            // Drain anything already in flight before returning so kernel
                            // never writes into freed stack/bounce buffers.
                            first_err.get_or_insert_with(|| {
                                anyhow::anyhow!("NgramRowCache AIO: io_submit failed: {err}")
                            });
                            next = faults.len();
                            pads_left = 0;
                            break;
                        }
                    }
                }

                if in_flight == 0 {
                    break;
                }
                let more = next < faults.len() || pads_left > 0;
                let min_nr = if more { 1 } else { in_flight };
                // SAFETY: `events` holds `QD >= in_flight` entries.
                let got = unsafe {
                    libc::syscall(
                        libc::SYS_io_getevents,
                        self.ctx,
                        min_nr as libc::c_long,
                        in_flight as libc::c_long,
                        events.as_mut_ptr(),
                        ptr::null::<libc::timespec>(),
                    )
                };
                if got < 0 {
                    let err = std::io::Error::last_os_error();
                    if err.kind() == std::io::ErrorKind::Interrupted {
                        continue;
                    }
                    bail!("NgramRowCache AIO: io_getevents failed: {err}");
                }
                for ev in &events[..got as usize] {
                    let bi = ev.data as usize;
                    in_flight -= 1;
                    let p = pending[bi].take().expect("AIO pending slot");
                    if ev.res < p.need as i64 {
                        if !p.is_pad && first_err.is_none() {
                            first_err = Some(anyhow::anyhow!(
                                "NgramRowCache AIO: read row {} returned {}, needed {}",
                                p.id,
                                ev.res,
                                p.need
                            ));
                        }
                    } else if !p.is_pad {
                        // SAFETY: `dst_slot` is uniquely pinned for this batch; bounce[bi]
                        // holds the completed read of `p.need` bytes.
                        unsafe {
                            let src_ptr = self.bounce.add(bi * SLOT_BUF + p.within);
                            let dst_ptr = ptrs.rows.add(p.dst_slot as usize * src.row_stride);
                            ptr::copy_nonoverlapping(src_ptr, dst_ptr, src.row_stride);
                            if let (Some(ssrc), Some(sbase)) = (&src.scale_src, ptrs.scales)
                                && let Some(bytes) =
                                    ssrc.scale_resident_slice(p.id, src.scale_stride)
                            {
                                let sdst = sbase.add(p.dst_slot as usize * src.scale_stride);
                                ptr::copy_nonoverlapping(bytes.as_ptr(), sdst, src.scale_stride);
                            }
                        }
                    }
                    free_slots[free_top] = bi;
                    free_top += 1;
                }
            }
            let _ = total_submitted;
            match first_err {
                Some(e) => Err(e),
                None => Ok(()),
            }
        }
    }

    impl Drop for AioReader {
        fn drop(&mut self) {
            unsafe {
                libc::syscall(libc::SYS_io_destroy, self.ctx);
                libc::munmap(self.bounce.cast(), self.bounce_len);
            }
        }
    }
}

#[cfg(target_os = "linux")]
pub(super) use linux::AioReader;

/// Pin an Engram prefetch worker thread to a fast core distinct from the
/// highest-numbered fastest core reserved by the RDMA proxy.
#[cfg(target_os = "linux")]
pub fn pin_prefetch_core(idx: usize) {
    let mut set: libc::cpu_set_t = unsafe { std::mem::zeroed() };
    let sz = std::mem::size_of::<libc::cpu_set_t>();
    if unsafe { libc::sched_getaffinity(0, sz, &mut set) } != 0 {
        return;
    }
    let mut cores: Vec<(u64, usize)> = (0..libc::CPU_SETSIZE as usize)
        .filter(|&c| unsafe { libc::CPU_ISSET(c, &set) })
        .filter_map(|c| {
            let p = format!("/sys/devices/system/cpu/cpu{c}/cpufreq/cpuinfo_max_freq");
            let f = std::fs::read_to_string(p)
                .ok()?
                .trim()
                .parse::<u64>()
                .ok()?;
            Some((f, c))
        })
        .collect();
    cores.sort_unstable();
    if let Some(&(_, cpu)) = cores.len().checked_sub(2 + idx).and_then(|i| cores.get(i)) {
        unsafe {
            libc::CPU_ZERO(&mut set);
            libc::CPU_SET(cpu, &mut set);
            let _ = libc::sched_setaffinity(0, sz, &set);
        }
    }
}

#[cfg(not(target_os = "linux"))]
pub fn pin_prefetch_core(_idx: usize) {}

#[cfg(not(target_os = "linux"))]
pub(super) struct AioReader;

#[cfg(not(target_os = "linux"))]
impl AioReader {
    pub(super) fn try_new() -> Option<Self> {
        None
    }

    pub(super) fn fetch_batch(
        &mut self,
        _src: &super::fault::RowSource<'_>,
        _ptrs: &super::fault::ArenaPtrs,
        _faults: &[super::fault::Fault],
        _rows_total: u64,
        _pad_multiple: usize,
    ) -> anyhow::Result<()> {
        unreachable!("AioReader::try_new always returns None off Linux")
    }
}
