// SPDX-License-Identifier: AGPL-3.0-only

use super::*;

impl RdmaChain {
    /// An in-place BF16 all-reduce of any size on `stream`: consecutive
    /// one-shot ops of at most its maximum, each capturable like one.
    /// `false` (nothing enqueued) while the kernel is missing.
    pub(in crate::nccl_backend) fn all_reduce(
        &self,
        ptr: u64,
        bytes: usize,
        stream: u64,
    ) -> Result<bool> {
        let max = self.oneshot().max_bytes();
        if max == 0 {
            return Ok(false);
        }
        ensure!(
            bytes.is_multiple_of(2),
            "RDMA chain: an all-reduce of {bytes} bytes is not a whole number of BF16 values"
        );
        // Large payloads: a reduce-scatter then an all-gather of the summed
        // slices. Every link then carries (R-1)/R + (R-1)/R of the payload
        // instead of (R-1) payloads, and the words are the flood's (the
        // reduce-scatter sums in its tree; the gather copies).
        let ranks = self.oneshot().ranks();
        let can_split = ranks == MAX_RANKS || (ranks == 3 && self.oneshot().is_ring());
        let slice = bytes / ranks;
        if can_split
            && bytes >= AR_SPLIT_MIN
            && bytes.is_multiple_of(ranks * 128)
            && ptr.is_multiple_of(16)
            && self.reduce_scatter(ptr, slice as i64, slice, false, stream)?
        {
            ensure!(
                self.gather(ptr, slice as i64, slice, stream)?,
                "RDMA chain: the all-reduce's gather was refused after its reduce-scatter"
            );
            return Ok(true);
        }
        for (at, len) in chunks(bytes, max, 64) {
            let part = ptr + at as u64;
            ensure!(self.oneshot().sum(part, part, len, true, stream)?);
        }
        Ok(true)
    }

    /// An in-place all-gather of every rank's `bytes` at `base + rank *
    /// stride` (`CommBackend::gather_async`) on `stream`: consecutive one-shot
    /// ops of at most its maximum per part, each capturable like one. `false`
    /// (nothing enqueued) while the kernel is missing.
    pub(in crate::nccl_backend) fn gather(
        &self,
        base: u64,
        stride: i64,
        bytes: usize,
        stream: u64,
    ) -> Result<bool> {
        let max = self.oneshot().max_bytes();
        if max == 0 {
            return Ok(false);
        }
        ensure!(
            bytes.is_multiple_of(2) && stride.unsigned_abs() as usize >= bytes,
            "RDMA chain: a gather of {bytes}-byte parts {stride} bytes apart"
        );
        for (at, len) in chunks(bytes, max, 64) {
            ensure!(
                self.oneshot()
                    .gather(base + at as u64, stride, len, stream)?
            );
        }
        Ok(true)
    }

    /// A broadcast of rank `root`'s `ptr[..bytes]` into every rank's `ptr`
    /// (`CommBackend::broadcast_async`) on `stream`: consecutive one-shot ops
    /// of at most its maximum, each capturable like one. `false` (nothing
    /// enqueued) while the kernel is missing.
    pub(in crate::nccl_backend) fn broadcast(
        &self,
        ptr: u64,
        bytes: usize,
        root: usize,
        stream: u64,
    ) -> Result<bool> {
        let max = self.oneshot().max_bytes();
        if max == 0 {
            return Ok(false);
        }
        ensure!(
            bytes.is_multiple_of(2),
            "RDMA chain: a broadcast of {bytes} bytes is not a whole number of BF16 values"
        );
        for (at, len) in chunks(bytes, max, 64) {
            let part = ptr + at as u64;
            ensure!(self.oneshot().broadcast(part, len, root, stream)?);
        }
        Ok(true)
    }

    /// The four-rank reduce-scatter (`CommBackend::reduce_scatter_async`):
    /// segment `d` of every rank's partial, `bytes` at `seg0 + d * stride`,
    /// summed as the all-reduce sums, lands in rank `d`'s segment, on
    /// `stream`: consecutive one-shot ops of one slice of every segment, each
    /// capturable like one. `false` (nothing enqueued) when it does not
    /// apply (not four ranks, the kernel missing, `bytes` not whole 128-byte
    /// units, misaligned); every rank sees the same answer. `fp8`: the
    /// lossy FP8 pieces (`CommBackend::reduce_scatter_fp8_async`), ops of
    /// whole 8 KiB of every segment (so each piece is whole KiB).
    pub(in crate::nccl_backend) fn reduce_scatter(
        &self,
        seg0: u64,
        stride: i64,
        bytes: usize,
        fp8: bool,
        stream: u64,
    ) -> Result<bool> {
        let ranks = self.oneshot().ranks();
        let unit = if fp8 { 8192 } else { 512 };
        let slice = Self::rs_slice_for(self.oneshot().max_bytes(), ranks) / unit * unit;
        if slice == 0 || bytes == 0 || !bytes.is_multiple_of(if fp8 { unit } else { 128 }) {
            return Ok(false);
        }
        ensure!(
            stride.unsigned_abs() as usize >= bytes,
            "RDMA chain: a reduce-scatter of {bytes}-byte segments {stride} bytes apart"
        );
        for (at, part) in chunks(bytes, slice, unit) {
            if !self.oneshot().reduce_scatter(
                seg0 + at as u64,
                stride,
                ranks * part,
                fp8,
                stream,
            )? {
                // Only the first op can decline (alignment and size do not
                // change along the way).
                ensure!(at == 0, "RDMA chain: reduce-scatter op refused mid-way");
                return Ok(false);
            }
        }
        Ok(true)
    }

    /// The three-rank ring or four-rank chain all-to-all
    /// (`CommBackend::all_to_all_async`) on `stream`: consecutive one-shot ops
    /// of a run of every plane's rows (`a2a_split`), each capturable like one.
    /// `false` (nothing enqueued) when it does not apply.
    pub(in crate::nccl_backend) fn all_to_all(
        &self,
        planes: &[crate::AllToAllPlane],
        stream: u64,
    ) -> Result<bool> {
        let ranks = self.oneshot().ranks();
        let max = self.oneshot().max_bytes().min(oneshot::RS_BIT - 1);
        if max == 0 || planes.is_empty() || planes.len() > 2 {
            return Ok(false);
        }
        let shape: Vec<(usize, usize)> = planes.iter().map(|p| (p.rows, p.row_bytes)).collect();
        let Some(ops) = a2a_split::ops_for(&shape, max, ranks) else {
            return Ok(false);
        };
        for (i, op) in ops.iter().enumerate() {
            let mut a2a = oneshot::A2a::default();
            for (k, (p, &(at, rows))) in planes.iter().zip(op).enumerate() {
                let (Ok(row_bytes), Ok(pitch), Ok(bytes)) = (
                    u32::try_from(p.row_bytes),
                    u32::try_from(p.pitch),
                    u32::try_from(rows * p.row_bytes),
                ) else {
                    return Ok(false);
                };
                a2a.planes[k] = oneshot::A2aPlane {
                    src: p.src + (at * p.row_bytes) as u64,
                    src_stride: p.src_stride,
                    dst: p.dst + (at * p.pitch) as u64,
                    dst_stride: p.dst_stride,
                    row_bytes,
                    pitch,
                    bytes,
                    pad: 0,
                };
            }
            if !self.oneshot().all_to_all(a2a, stream)? {
                // Only the first op can decline (every op is whole rows
                // within the maximum).
                ensure!(i == 0, "RDMA chain: all-to-all op refused mid-way");
                return Ok(false);
            }
        }
        Ok(true)
    }

    /// [`OneShot::rs_fused_begin`] on channel 0, the one with the fused
    /// region (`CommBackend::rs_fused_begin`).
    pub(in crate::nccl_backend) fn rs_fused_begin(
        &self,
        seg0: u64,
        stride: i64,
        bytes: usize,
        unit: usize,
    ) -> Result<Option<crate::RsFused>> {
        self.oneshot[0].rs_fused_begin(seg0, stride, bytes, unit)
    }

    /// The chain kernel of a begun fused op, on channel 0.
    pub(in crate::nccl_backend) fn reduce_scatter_fused(
        &self,
        fused: &crate::RsFused,
        stream: u64,
    ) -> Result<bool> {
        self.oneshot[0].reduce_scatter_fused(fused, stream)
    }

    /// `stream` waits for a piece of a fused op's own segment.
    pub(in crate::nccl_backend) fn rs_fused_wait(
        &self,
        fused: &crate::RsFused,
        piece: usize,
        stream: u64,
    ) -> Result<()> {
        self.oneshot[0].rs_fused_wait(fused, piece, stream)
    }

    /// The per-segment slice of one `ranks`-rank reduce-scatter op under a
    /// one-shot maximum of `max` bytes (0: unavailable): whole 512-byte units
    /// of `1 / ranks` of the op, below `oneshot::RS_BIT`.
    pub(in crate::nccl_backend) fn rs_slice_for(max: usize, ranks: usize) -> usize {
        if ranks == 0 {
            return 0;
        }
        max.min(oneshot::RS_BIT - 1) / ranks / 512 * 512
    }

    /// The per-segment slice of one four-rank reduce-scatter op under a
    /// one-shot maximum of `max` bytes.
    #[allow(dead_code)]
    pub(in crate::nccl_backend) fn rs_slice(max: usize) -> usize {
        Self::rs_slice_for(max, MAX_RANKS)
    }
}
