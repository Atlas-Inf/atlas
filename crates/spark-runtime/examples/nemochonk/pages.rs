// SPDX-License-Identifier: AGPL-3.0-only
//! CUDA virtual addresses stay fixed across graph replays. Only mapped
//! token pages consume physical memory. See cuda_backend/display_carveout.
use super::*;
const UNIT: usize = 16384;
pub(super) fn rounded(n: usize) -> usize {
    n.next_multiple_of(UNIT)
}
pub(super) fn fits(limit: usize, used: usize, prompt: usize, out: usize) -> bool {
    rounded(prompt + out) <= limit.saturating_sub(used)
}
// CUDA driver ABI: pinned device-local memory without exported handles.
#[repr(C)]
struct Prop {
    kind: u32,
    handles: u32,
    location: u32,
    device: i32,
    win: *mut std::ffi::c_void,
    flags: [u8; 8],
}
#[repr(C)]
struct Access {
    location: u32,
    device: i32,
    flags: u32,
}
unsafe extern "C" {
    fn cuCtxGetDevice(id: *mut i32) -> i32;
    fn cuMemGetAllocationGranularity(bytes: *mut usize, p: *const Prop, mode: u32) -> i32;
    fn cuMemAddressReserve(
        addr: *mut u64,
        size: usize,
        align: usize,
        start: u64,
        flags: u64,
    ) -> i32;
    fn cuMemAddressFree(addr: u64, size: usize) -> i32;
    fn cuMemCreate(handle: *mut u64, size: usize, p: *const Prop, flags: u64) -> i32;
    fn cuMemRelease(handle: u64) -> i32;
    fn cuMemMap(addr: u64, size: usize, offset: usize, handle: u64, flags: u64) -> i32;
    fn cuMemUnmap(addr: u64, size: usize) -> i32;
    fn cuMemSetAccess(addr: u64, size: usize, access: *const Access, count: usize) -> i32;
}
fn check(rc: i32, op: &str) -> Result<()> {
    ensure!(rc == 0, "CUDA virtual KV {op} returned {rc}");
    Ok(())
}
struct Mapping(u64, usize);
impl Mapping {
    fn new(addr: u64, block: usize, p: &Prop) -> Result<Self> {
        let mut h = 0;
        // SAFETY: addr is an aligned, unoccupied subrange of our reservation.
        unsafe {
            check(cuMemCreate(&mut h, block, p, 0), "create")?;
            let rc = cuMemMap(addr, block, 0, h, 0);
            cuMemRelease(h);
            check(rc, "map")?;
            let owned = Self(addr, block);
            let access = Access {
                location: 1,
                device: p.device,
                flags: 3,
            };
            check(cuMemSetAccess(addr, block, &access, 1), "set access")?;
            Ok(owned)
        }
    }
}
impl Drop for Mapping {
    fn drop(&mut self) {
        // SAFETY: only constructed after successful map. Owner fences before release.
        unsafe {
            cuMemUnmap(self.0, self.1);
        }
    }
}
pub(super) struct Pool {
    pub base: P,
    prop: Prop,
    row_bytes: usize,
    block: usize,
    stride: usize,
    slots: Vec<Vec<Mapping>>,
    pub limit: usize,
}
impl Pool {
    pub fn new(cap: usize, slots: usize, row_bytes: usize) -> Result<Self> {
        let mut device = 0;
        // SAFETY: the backend created the current context on this thread.
        check(unsafe { cuCtxGetDevice(&mut device) }, "device")?;
        let prop = Prop {
            kind: 1,
            handles: 0,
            location: 1,
            device,
            win: std::ptr::null_mut(),
            flags: [0; 8],
        };
        let mut gran = 0;
        let mut base = 0;
        let block = UNIT * row_bytes;
        let stride = rounded(cap) * row_bytes;
        // SAFETY: output pointers are live and the allocation properties match CUDA.
        unsafe {
            check(
                cuMemGetAllocationGranularity(&mut gran, &prop, 0),
                "granularity",
            )?;
            ensure!(
                gran > 0 && block.is_multiple_of(gran),
                "unsupported CUDA allocation granularity {gran}"
            );
            check(
                cuMemAddressReserve(&mut base, stride * 9 * slots, 0, 0, 0),
                "reserve",
            )?;
        }
        Ok(Self {
            base: P(base),
            prop,
            row_bytes,
            block,
            stride,
            slots: (0..slots).map(|_| Vec::new()).collect(),
            limit: slots * rounded(cap),
        })
    }
    pub fn used(&self) -> usize {
        self.slots.iter().map(|v| v.len() * UNIT / 9).sum()
    }
    pub fn size(&self, i: usize) -> usize {
        self.slots[i].len() * UNIT / 9
    }
    pub fn resize(&mut self, g: &dyn GpuBackend, i: usize, n: usize) -> Result<()> {
        let n = rounded(n);
        let before = self.size(i);
        if n == before {
            return Ok(());
        }
        ensure!(
            n * self.row_bytes <= self.stride && fits(self.limit, self.used() - before, n, 0),
            "KV admission exceeds pool"
        );
        g.synchronize(g.default_stream())?;
        let v = &mut self.slots[i];
        let target = n / UNIT * 9;
        v.truncate(target);
        let old = v.len();
        for k in old..target {
            let off = (9 * i + k % 9) * self.stride + (k / 9) * self.block;
            match Mapping::new(self.base.offset(off).0, self.block, &self.prop) {
                Ok(m) => v.push(m),
                Err(err) => {
                    v.truncate(old);
                    return Err(err);
                }
            }
        }
        Ok(())
    }
}
impl Drop for Pool {
    fn drop(&mut self) {
        let bytes = self.slots.len() * 9 * self.stride;
        self.slots.clear();
        // SAFETY: release exactly the original reservation after all unmaps.
        unsafe {
            cuMemAddressFree(self.base.0, bytes);
        }
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn boundaries() {
        assert_eq!(rounded(0), 0);
        assert_eq!(rounded(1), 16384);
        assert_eq!(rounded(16385), 32768);
        assert_eq!(rounded(1048576) * 1280 * 9, 11520 << 20);
        assert_eq!(rounded(16384) * 768, 12 << 20);
        assert_eq!(rounded(1048576) * 768 * 9, 6912 << 20);
    }
    #[test]
    fn admission_reserves_the_output() {
        assert!(fits(65536, 32768, 32767, 1));
        assert!(!fits(65536, 32768, 32768, 1));
        assert!(!fits(65536, 65536, 1, 1));
    }
}
