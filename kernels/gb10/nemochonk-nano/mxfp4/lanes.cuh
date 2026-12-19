// SPDX-License-Identifier: AGPL-3.0-only
// Negative first word selects a group of independent requests (up to 32 lanes).
// Rows of each request remain contiguous. Compacting live rows changes their
// rank only, never the backing KV or recurrent state slot.
// [ -rows_per_request, KV stride (tokens), (slot, position, token, parity)* ]
// parity in {0, 1} selects which of {recurrent, saved} holds committed state,
// eliminating all rollback D2D copies on draft rejection.
#pragma once
constexpr int NANO_MAX_LANES = 32;
constexpr int NANO_DRAFT_OFF = 64;   // ids[64..96]: draft proposals
constexpr int NANO_OUT_OFF = 96;     // ids[96..192]: (first, bonus, proposal) triples

__device__ __forceinline__ int nano_pos(const int *p, int r) {
    if (p[0] >= 0) return p[0] + r;
    if (p[0] == -100) return p[3 + 2 * r];
    int step = -p[0];
    return p[3 + 4 * (r / step)] + r % step;
}
__device__ __forceinline__ size_t nano_bank(const int *p, int r) {
    if (p[0] >= 0) return 0;
    if (p[0] == -100) return size_t(p[2 + 2 * r]) * p[1] * 640;
    return size_t(p[2 + 4 * (r / (-p[0]))]) * p[1] * 640;
}
// State is laid out exactly as in forward.rs. One complete 32-layer
// register/conv image per lane, independent of live batch width.
constexpr int NANO_REC = 32 * (24 * 64 * 128 * 4 + 16896 * 3 * 2);

extern "C" __global__ void nano_lanes_input(B *x, const B *prev, int *ids, const int *p) {
    int l = blockIdx.x, slot = p[2 + 4 * l], t = threadIdx.x;
    if (!t) ids[l] = p[4 + 4 * l];
    for (int j = t; j < D; j += 256) x[l * D + j] = prev[slot * D + j];
}
extern "C" __global__ void nano_lanes_pair(int *ids, int *p, int lanes) {
    int l = threadIdx.x;
    int token = l < lanes ? ids[l] : 0;
    __syncwarp();
    if (!l) p[0] = -2;
    if (l < lanes) {
        ++p[3 + 4 * l];
        ids[2 * l] = p[4 + 4 * l];
        ids[2 * l + 1] = unsigned(token) < 262144u ? token : 0;
        ids[NANO_DRAFT_OFF + l] = token;
    }
}
// One warp reads all target and draft choices before repacking the
// draft IDs. Publish triples independently of the prime scratch.
extern "C" __global__ void nano_lanes_pick(int *ids, int *p, int lanes) {
    int l = threadIdx.x;
    int a = 0, b = 0, d = 0;
    if (l < lanes) {
        a = ids[2 * l];
        b = ids[2 * l + 1];
        d = ids[NANO_DRAFT_OFF + l];
    }
    __syncwarp();
    if (!l) p[0] = -1;
    if (l < lanes) {
        ids[l] = unsigned(d) < 262144u ? d : 0;
        ids[NANO_OUT_OFF + 3 * l] = a;
        ids[NANO_OUT_OFF + 3 * l + 1] = b;
        ids[NANO_OUT_OFF + 3 * l + 2] = d;
    }
}
extern "C" __global__ void nano_lanes_hidden(const B *x, B *prev, B *prime, const int *ids, const int *p) {
    int l = blockIdx.x, slot = p[2 + 4 * l], t = threadIdx.x;
    int take = (ids[NANO_OUT_OFF + 3 * l] == ids[NANO_OUT_OFF + 3 * l + 2]);
    for (int j = t; j < D; j += 256) {
        prev[slot * D + j] = x[(2 * l + take) * D + j];
        prime[l * D + j] = x[2 * l * D + j];
    }
}
// Direct (non-MTP) multi-lane step helpers: advance position after priming draft KV
// and retain the new target hidden state so later steps can re-enter MTP seamlessly.
extern "C" __global__ void nano_lanes_step1(int *ids, int *p, int lanes) {
    int l = threadIdx.x;
    if (l < lanes) {
        ++p[3 + 4 * l];
        ids[l] = p[4 + 4 * l];
    }
}
extern "C" __global__ void nano_lanes_save_hidden(const B *x, B *prev, const int *p) {
    int l = blockIdx.x, slot = p[2 + 4 * l], t = threadIdx.x;
    for (int j = t; j < D; j += 256) prev[slot * D + j] = x[l * D + j];
}
