// SPDX-License-Identifier: AGPL-3.0-only

use super::*;

impl Relay {
    /// Whether this reduce-scatter `code` uses the 4-rank ring's symmetric
    /// 1-hop pairwise schedule (zero proxy forwarding, 2.0 segs/link max).
    pub(super) fn rs_uses_ring(&self, code: usize) -> bool {
        self.topology == Topology::Ring && !is_fused(code) && !is_fp8(code)
    }

    /// Four-rank ring pairwise reduce-scatter roles (bit-exact `(x0+x1)+(x2+x3)`).
    pub(super) fn rs_role_ring(rank: usize) -> RsRole {
        match rank {
            0 => RsRole {
                raw: (1, &[2, 1]),
                computed: Some((0, &[3])),
                forward: None,
            },
            1 => RsRole {
                raw: (0, &[3, 0]),
                computed: Some((1, &[2])),
                forward: None,
            },
            2 => RsRole {
                raw: (1, &[0, 3]),
                computed: Some((0, &[1])),
                forward: None,
            },
            _ => RsRole {
                raw: (0, &[1, 2]),
                computed: Some((1, &[0])),
                forward: None,
            },
        }
    }

    /// Forward origin `o`'s next op on, each piece as soon as it landed.
    pub(super) fn forward(&mut self, links: &mut Links, o: usize) -> Result<bool> {
        let rank = self.shape.rank;
        // On a 3-rank ring (K3 triangle), every peer is directly connected
        // 1-hop on its own port; no collective ever needs proxy forwarding.
        if self.topology == Topology::Ring && self.shape.ranks == 3 {
            return Ok(false);
        }
        if self.topology == Topology::Chain
            && self
                .topology
                .flood_forward(rank, o, self.shape.ranks)
                .is_none()
        {
            return Ok(false);
        }
        let slot = origin_slot(o, rank);
        let seq = self.forwarded[slot] + 1;
        // Our own reduce-scatter op `seq` that `o` sends nothing of here:
        // nothing to wait for (it would only show by `o`'s next op).
        if seq <= self.served {
            let known = self.sizes[seq as usize % SIZES];
            if decode_size(known).1 == OpKind::ReduceScatter
                && (!rs_hears(rank, o) || self.rs_uses_ring(known) || self.shape.ranks == 3)
            {
                self.forwarded[slot] = seq;
                return Ok(true);
            }
        }
        let here = self.ctrl();
        // SAFETY: as in `word`; the line is written by the neighbour's NIC.
        let flag = |p: usize| {
            unsafe { &*((here + chain_flag_line(slot, p, seq)) as *const AtomicU64) }
                .load(Ordering::Acquire)
        };
        // Fast path when this rank already staged `seq`: we know `code` and the
        // exact route/piece count, so non-forwarded Ring Flood origins skip all
        // flag polling and 1-piece decode ops touch only piece 0 (1 cache line
        // instead of 32).
        let code = if self.served >= seq && self.served < seq + SIZES as u64 {
            let known = self.sizes[seq as usize % SIZES];
            let (kb, kk) = decode_size(known);
            if kk == OpKind::Flood {
                let n = if kb < self.cfg.stripe_min {
                    1
                } else {
                    pieces(kb, self.cfg.stripe_min).len()
                };
                let fwd_any = (0..n).any(|p| {
                    self.topology
                        .flood_forward_piece(rank, o, self.shape.ranks, p)
                        .is_some()
                });
                if !fwd_any {
                    self.forwarded[slot] = seq;
                    self.fwd_sent[slot] = 0;
                    return Ok(true);
                }
                if n == 1 {
                    let f0 = flag(0);
                    if f0 >> 24 < seq {
                        return Ok(false);
                    }
                    if f0 >> 24 == seq {
                        (f0 & 0xff_ffff) as usize
                    } else {
                        known
                    }
                } else {
                    let Some(head) = (0..n)
                        .filter(|&p| {
                            self.topology
                                .flood_forward_piece(rank, o, self.shape.ranks, p)
                                .is_some()
                        })
                        .map(flag)
                        .find(|f| f >> 24 >= seq)
                    else {
                        return Ok(false);
                    };
                    if head >> 24 == seq {
                        (head & 0xff_ffff) as usize
                    } else {
                        known
                    }
                }
            } else {
                let n = rs_wire_pieces_for(known, self.shape.ranks).len();
                let Some(head) = (0..n).map(flag).find(|f| f >> 24 >= seq) else {
                    return Ok(false);
                };
                if head >> 24 == seq {
                    (head & 0xff_ffff) as usize
                } else {
                    known
                }
            }
        } else {
            // Peer arrived ahead of our own stage: check piece 0 first (100% of
            // 1-piece decode ops), plus piece 1 on Ring's counter-clockwise
            // forwarder (which forwards odd pieces first!); only scan 2..MAX_PIECES
            // when multi-piece or periodically on idle spins.
            let f0 = flag(0);
            let f1_early = self.topology == Topology::Ring
                && rank == (o + self.shape.ranks - 1) % self.shape.ranks;
            let head = if f0 >> 24 >= seq {
                Some(f0)
            } else if f1_early && flag(1) >> 24 >= seq {
                Some(flag(1))
            } else if self.multi_piece || (self.scan_tick & 7) == 0 {
                (1..MAX_PIECES).map(flag).find(|f| f >> 24 >= seq)
            } else {
                None
            };
            let Some(head) = head else {
                return Ok(false);
            };
            if head >> 24 == seq {
                (head & 0xff_ffff) as usize
            } else {
                ensure!(
                    self.served >= seq && self.served < seq + SIZES as u64,
                    "RDMA one-shot: rank {o}'s flag {} is ahead of op {seq}, which this rank has not issued (ranks diverged)",
                    head >> 24
                );
                self.sizes[seq as usize % SIZES]
            }
        };
        let (bytes, kind) = decode_size(code);
        // The send path's eligibility: 3- and 4-rank RS/AllToAll or any Flood.
        ensure!(
            self.fits(code)
                && (kind == OpKind::Flood
                    || self.shape.ranks == MAX_RANKS
                    || (self.shape.ranks == 3 && !is_fused(code) && !is_fp8(code))),
            "RDMA one-shot: rank {o}'s op {seq} has an ineligible size {bytes}"
        );
        let route = if kind == OpKind::Flood {
            self.topology
        } else {
            Topology::Chain
        };
        // A flood op: pieces routed through this rank (piece-balanced on a ring);
        // a reduce-scatter: the pieces this rank forwards for `o`, if any;
        // an all-to-all: `o`'s segments for the ranks beyond this one.
        let (side, parts, wanted) = if kind == OpKind::AllToAll {
            let Some(side) = route.flood_forward(rank, o, self.shape.ranks) else {
                self.forwarded[slot] = seq;
                self.fwd_sent[slot] = 0;
                return Ok(true);
            };
            let ranks = self.shape.ranks;
            let k = rs_per_segment_for(bytes, ranks);
            let beyond = |d: usize| if o < rank { d > rank } else { d < rank };
            let wanted = (0..ranks)
                .filter(|&d| beyond(d))
                .flat_map(|d| d * k..(d + 1) * k)
                .fold(0u64, |m, p| m | 1 << p);
            (side, rs_wire_pieces_for(code, ranks), wanted)
        } else if kind == OpKind::ReduceScatter {
            if self.rs_uses_ring(code) || self.shape.ranks == 3 {
                self.forwarded[slot] = seq;
                self.fwd_sent[slot] = 0;
                return Ok(true);
            }
            let Some(side) = route.flood_forward(rank, o, self.shape.ranks) else {
                self.forwarded[slot] = seq;
                self.fwd_sent[slot] = 0;
                return Ok(true);
            };
            let k = rs_per_segment(bytes);
            let wanted = match rs_role(rank).forward {
                Some((origin, segs)) if origin == o => {
                    rs_segment_pieces(segs, k).fold(0u64, |m, p| m | 1 << p)
                }
                _ => 0,
            };
            (side, rs_wire_pieces(code), wanted)
        } else {
            let parts = pieces(bytes, self.cfg.stripe_min);
            let mut side = None;
            let mut wanted = 0u64;
            for p in 0..parts.len() {
                if let Some(s) = route.flood_forward_piece(rank, o, self.shape.ranks, p) {
                    side = Some(s);
                    wanted |= 1u64 << p;
                }
            }
            let Some(side) = side else {
                self.forwarded[slot] = seq;
                self.fwd_sent[slot] = 0;
                return Ok(true);
            };
            (side, parts, wanted)
        };
        let next = route.neighbor(rank, self.shape.ranks, side).unwrap();
        if wanted == 0 {
            self.forwarded[slot] = seq;
            self.fwd_sent[slot] = 0;
            return Ok(true);
        }
        let parity = (seq & 1) as usize;
        let local = self.host + recv_off(self.cfg.max, slot, parity);
        let ctrl = ctrl_off(self.cfg.max, self.shape.origins());
        let remote_slot = origin_slot(o, next);
        // A fused op's piece goes from our slot of `o`'s segment to the next
        // rank's (`oneshot::fused`).
        let fused_at = self
            .fused
            .filter(|_| is_fused(code))
            .map(|f| (f, next, rs_per_segment(bytes)));
        let mut worked = false;
        for (p, &(off, len)) in parts.iter().enumerate() {
            if wanted & 1 << p == 0 || self.fwd_sent[slot] & 1 << p != 0 || flag(p) >> 24 < seq {
                continue;
            }
            // `rs_post_write_flag` copies the 8-byte flag inline at `ibv_post_send`
            // time (`IBV_SEND_INLINE`), and parity slot `seq & 1` keeps consecutive
            // ops in distinct words anyway — no blocking `wait(ticket)` needed here
            // (`Qp::admit` already caps in-flight posts at `IN_FLIGHT`).
            let link = links[side].as_mut().unwrap();
            let remote = link.base + self.chan_off as u64;
            let rails = link.qps.len();
            let qp = &mut link.qps[p % rails];
            let src = self.ctrl() + FWD_SRC + ORIGIN_LINES * slot + 64 * p + 8 * parity;
            // SAFETY: parity-indexed forward flag word in the control page;
            // `write_flag` copies its 8 bytes inline before returning.
            unsafe { (src as *mut u64).write(flag_word(seq, code)) };
            // SAFETY: the receive slot holds `o`'s op `seq` until `o` stages
            // `seq + 2`, which waits for this forward (module doc); the flag
            // source word stays as written until the ticket is done.
            let (from, to) = match fused_at {
                Some((f, next, k)) => {
                    let bank = fused::bank(code);
                    let (seg, j) = (p / k, p % k);
                    let entry = fused::nraw(rank) + fused::recv_index(rank, o, seg);
                    (
                        f.local(rank, bank, entry, j, len),
                        link.base + f.remote(next, bank, o, seg, j, len),
                    )
                }
                None => (
                    local + off,
                    remote + (recv_off(self.cfg.max, remote_slot, parity) + off) as u64,
                ),
            };
            self.fwd_tickets[slot][p] = unsafe {
                qp.write_flag(
                    from,
                    to,
                    len,
                    src,
                    remote + (ctrl + chain_flag_line(remote_slot, p, seq)) as u64,
                )
            }?;
            self.fwd_sent[slot] |= 1 << p;
            worked = true;
        }
        if self.fwd_sent[slot] == wanted {
            self.forwarded[slot] = seq;
            self.fwd_sent[slot] = 0;
        }
        Ok(worked)
    }
}
