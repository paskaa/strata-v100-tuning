// src/split/src/tq_dot.cuh - Gyro-L pair-trellis (TQP5/6/7, ggml ids 147-149) decode dots.
//
// The split engine's decode path (job_rows / k_moe_down via vdot<type>) needs, per type:
// qk/qi traits, a vdr, and a vec-dot.  This header provides them for the three pair-trellis
// types, following the fork's own recipe (third_party/ggml/ggml-common-tq.h block structs,
// src/kernels/cuda/tq_lut_i8.cuh int8 codebook, the state walk of tqp_states8_cheap and the
// LUT hash of tq_load_tqp in src/kernels/cuda/iq_kernels.cu):
//   state t of step t = 16 stream bits from bit (63-t)*K, LSB first, circular over 8*K bytes;
//   pair index x = (s & 0x7FFF) * 0x9E3779B1u; weights = lut[x>>21], lut[(x>>10)&2047] as int8;
//   value ~= TQ_LUT_I8_SCALE * int8 * block_scale.
//
// vdot convention (matches tq_apply there): 8 calls per 128-value block, iqs = 0,4,...,28;
// call p covers weights [16p,16p+16) and reads 4 int32 of y (16 int8).
#pragma once

#include "../../../third_party/ggml/ggml-common-tq.h"   // block_tqp5/6/7 (agention fork layout)
#include "../../kernels/cuda/tq_lut_i8.cuh"                 // int8 codebook + TQ_LUT_I8_SCALE

// ggml traits the split decode path reads (moe.cuh job_rows / unit_dot / moe_g):
// qk = values per block, qi/vdr = lanes sharing a block (8), vdr = 4 (iqs stride).
// The primary template lives in frozen ggml common.cuh at GLOBAL scope, so these
// specializations must too (explicit specializations belong to the primary's namespace).
template <> struct ggml_cuda_type_traits<(ggml_type)144> {
    static constexpr int qk = 128, qr = 1, qi = 32;
};
template <> struct ggml_cuda_type_traits<(ggml_type)147> {
    static constexpr int qk = 128, qr = 1, qi = 32;
};
template <> struct ggml_cuda_type_traits<(ggml_type)148> {
    static constexpr int qk = 128, qr = 1, qi = 32;
};
template <> struct ggml_cuda_type_traits<(ggml_type)149> {
    static constexpr int qk = 128, qr = 1, qi = 32;
};

namespace fnx {
namespace tq {

// K bits and block bytes per pair-trellis type (ggml-common-tq.h static_asserts the sizes)
template <ggml_type type> constexpr int tqp_k();
template <> constexpr int tqp_k<(ggml_type)144>() { return 8; }   // unused: TQ2_T's lane walk is byte-aligned
template <> constexpr int tqp_k<(ggml_type)147>() { return 5; }
template <> constexpr int tqp_k<(ggml_type)148>() { return 6; }
template <> constexpr int tqp_k<(ggml_type)149>() { return 7; }
template <ggml_type type> constexpr size_t tqp_block_bytes();
template <> constexpr size_t tqp_block_bytes<(ggml_type)144>() { return sizeof(block_tq2_t); }   // Gyro-S/M: TQ2_T
template <> constexpr size_t tqp_block_bytes<(ggml_type)147>() { return sizeof(block_tqp5); }
template <> constexpr size_t tqp_block_bytes<(ggml_type)148>() { return sizeof(block_tqp6); }
template <> constexpr size_t tqp_block_bytes<(ggml_type)149>() { return sizeof(block_tqp7); }
template <ggml_type type> constexpr bool is_tqp() {
    return type == (ggml_type)147 || type == (ggml_type)148 || type == (ggml_type)149;
}

// 8 trellis states for one lane (16 weights): steps [8*lane, 8*lane+8)
template <int K>
__device__ __forceinline__ void tqp_states8(const uint8_t* __restrict__ qs, int lane, uint32_t s[8]) {
    // the fork's window form (iq_kernels.cu's tqp_states8): a lane's eight states are the 16-bit fields at bit i*K
    // of the stream that starts at its 8th-to-last step, so K + 2 bytes hold them all - one 64-bit window built from
    // 7..9 read-only loads and eight shifts, instead of three loads a state
    constexpr int NB = 8 * K, NW = K + 2 < 8 ? K + 2 : 8;
    const int pidx = (7 - lane) * K;
    uint64_t w = 0;
#pragma unroll
    for (int j = 0; j < NW; ++j) {
        const int idx0 = pidx + j;
        w |= (uint64_t) __ldg(qs + (idx0 < NB ? idx0 : idx0 - NB)) << (8 * j);
    }
    const int i8 = pidx + 8;
    const uint32_t hi = K == 7 ? (uint32_t) __ldg(qs + (i8 < NB ? i8 : i8 - NB)) : 0u;   // the 65th bit
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int sh = (7 - i) * K;
        const uint32_t lo = (uint32_t) (w >> sh);
        const uint32_t top = sh > 48 ? (uint32_t) (hi << (64 - sh)) : 0u;
        s[i] = (lo | top) & 0xFFFFu;
    }
}

struct TqLane {
    int q[4];   // 16 int8 weights (8 pairs) as 4 dp4a words
    float d;    // block scale
};

// The step table: tq_step_u32[s] is a TQ2_T step's four weights (two codebook points, one point per 16-bit half)
// packed into one word, indexed by the 15-bit state itself. One load a step instead of the hash (one multiply, two
// shifts) plus two lookups - the density the decode was walking per weight.
static __global__ void k_tq_make_step_table(uint32_t* __restrict__ tab) {
    const uint32_t s = blockIdx.x * blockDim.x + threadIdx.x;
    if (s >= 32768u) return;
    const uint32_t x = (s & 0x7FFFu) * 0x9E3779B1u;
    tab[s] = (uint32_t) tq_lut_i8[x >> 21] | ((uint32_t) tq_lut_i8[(x >> 10) & 2047u] << 16);
}

// TQ2_T (Gyro-S/M, ggml id 144): 32 byte-aligned steps of 8 bits, 4 weights a step (two codebook points). A
// lane covers steps [4*lane, 4*lane+4) = 16 weights, the state of step t being qs[(t+31) & 31] << 8 | qs[t]
// (ggml-common-tq.h's block_tq2_t, iq_kernels.cu's tq_states4<144>).
__device__ __forceinline__ void tq2t_states4(const uint8_t* __restrict__ qs, int lane, uint32_t s[4]) {
    // the block's qs is 2-byte aligned (34-byte blocks), so the four consecutive step bytes and the wrapping
    // "previous" byte are read as three 16-bit loads (the fork's STRATA_TQ_LD16 does the same)
    const uint16_t* q16 = (const uint16_t*) qs;
    const uint32_t w01 = __ldg(q16 + 2 * lane);        // qs[4*lane], qs[4*lane+1]
    const uint32_t w23 = __ldg(q16 + 2 * lane + 1);    // qs[4*lane+2], qs[4*lane+3]
    const uint32_t wp = __ldg(q16 + (((4 * lane + 30) & 31) >> 1));   // qs[4*lane+30], qs[4*lane+31]
    const uint32_t b0 = w01 & 0xFF, b1 = w01 >> 8, b2 = w23 & 0xFF, b3 = w23 >> 8;
    const uint32_t prev = wp >> 8;
    s[0] = (prev << 8) | b0;
    s[1] = (b0 << 8) | b1;
    s[2] = (b1 << 8) | b2;
    s[3] = (b2 << 8) | b3;
}

__device__ __forceinline__ TqLane tq2t_load_lane(const uint8_t* __restrict__ qs, uint16_t dh, int lane,
                                                const uint32_t* __restrict__ step = nullptr) {
    uint32_t st[4];
    tq2t_states4(qs, lane, st);
    TqLane r;
#pragma unroll
    for (int i = 0; i < 4; ++i) {   // a step's 4 weights: one step-table word (or the hash and two lookups)
        if (step) r.q[i] = (int) __ldg(step + (st[i] & 0x7FFFu));
        else {
            const uint32_t x = (st[i] & 0x7FFFu) * 0x9E3779B1u;
            r.q[i] = (int) ((uint32_t) __ldg(&tq_lut_i8[x >> 21]) | ((uint32_t) __ldg(&tq_lut_i8[(x >> 10) & 2047u]) << 16));
        }
    }
    r.d = __half2float(__ushort_as_half(dh));
    return r;
}


// one lane (16 weights) of a TQP block: states -> LUT pairs -> dp4a words
template <int K>
__device__ __forceinline__ TqLane tqp_load_lane(const uint8_t* __restrict__ qs, uint16_t dh, int lane) {
    uint32_t s[8];
    tqp_states8<K>(qs, lane, s);
    TqLane r;
#pragma unroll
    for (int i = 0; i < 4; ++i) {   // two steps (2+2 weights) per int
        const uint32_t x0 = (s[2 * i] & 0x7FFFu) * 0x9E3779B1u;
        const uint32_t x1 = (s[2 * i + 1] & 0x7FFFu) * 0x9E3779B1u;
        r.q[i] = (int)((uint32_t) __ldg(&tq_lut_i8[x0 >> 21]) | ((uint32_t) __ldg(&tq_lut_i8[x1 >> 21]) << 16));
        (void)x1;
    }
    r.d = __half2float(__ushort_as_half(dh));
    return r;
}

}  // namespace tq

namespace tq {

// gate|up dot: one vdot call = 16 weights (lane = iqs/4) against 4 int32 of y.
// y points at the call's 4 q8_1 blocks already (kby = kbx*4), as tq_apply does.
template <ggml_type type>
__device__ __forceinline__ float vec_dot_tqp(const void* __restrict__ vb, const block_q8_1* __restrict__ y,
                                             int kbx, int iqs, const uint32_t* __restrict__ step = nullptr) {
    constexpr int K = tqp_k<type>();
    const uint8_t* qs;
    uint16_t dh;
    if constexpr (type == (ggml_type)144) {
        const auto* b = (const block_tq2_t*)vb + kbx;
        qs = b->qs;
        dh = b->d;
    } else if constexpr (type == (ggml_type)147) {
        const auto* b = (const block_tqp5*)vb + kbx;
        qs = b->qs;
        dh = b->d;
    } else if constexpr (type == (ggml_type)148) {
        const auto* b = (const block_tqp6*)vb + kbx;
        qs = b->qs;
        dh = b->d;
    } else {
        const auto* b = (const block_tqp7*)vb + kbx;
        qs = b->qs;
        dh = b->d;
    }
    const int lane = iqs / 4;
    TqLane r;
    if constexpr (type == (ggml_type)144) r = tq2t_load_lane(qs, dh, lane, step);
    else r = tqp_load_lane<K>(qs, dh, lane);
    const block_q8_1* b8 = y + lane / 2;
    const int* q8 = (const int*)b8->qs + 4 * (lane & 1);
    int sumi = 0;
#pragma unroll
    for (int i = 0; i < 4; ++i) sumi = ggml_cuda_dp4a(r.q[i], q8[i], sumi);
    return r.d * (__low2float(b8->ds) * TQ_LUT_I8_SCALE) * (float)sumi;
}

// down dot: 32-wide unit u of a row against ONE q8_1 block (down's hq[j][u]).
// The unit is quarter q = u%4 of block blk = u/4: parts 2q,2q+1 (32 values); y ints [0,8).
template <ggml_type type>
__device__ __forceinline__ float down_dot_tqp(const char* __restrict__ wrow, int blk, int q,
                                              const block_q8_1* __restrict__ y,
                                              const uint32_t* __restrict__ step = nullptr) {
    constexpr int K = tqp_k<type>();
    constexpr size_t BB = tqp_block_bytes<type>();
    const uint8_t* qs;
    uint16_t dh;
    if constexpr (type == (ggml_type)144) {
        const auto* b = (const block_tq2_t*)(wrow + (size_t)blk * BB);
        qs = b->qs;
        dh = b->d;
    } else if constexpr (type == (ggml_type)147) {
        const auto* b = (const block_tqp5*)(wrow + (size_t)blk * BB);
        qs = b->qs;
        dh = b->d;
    } else if constexpr (type == (ggml_type)148) {
        const auto* b = (const block_tqp6*)(wrow + (size_t)blk * BB);
        qs = b->qs;
        dh = b->d;
    } else {
        const auto* b = (const block_tqp7*)(wrow + (size_t)blk * BB);
        qs = b->qs;
        dh = b->d;
    }
    const float yd = __low2float(y->ds);
    const int* yq = (const int*)y->qs;
    float s = 0.0f;
    for (int k = 0; k < 2; ++k) {
        TqLane r;
        if constexpr (type == (ggml_type)144) r = tq2t_load_lane(qs, dh, 2 * q + k, step);
        else r = tqp_load_lane<K>(qs, dh, 2 * q + k);
        int sumi = 0;
#pragma unroll
        for (int i = 0; i < 4; ++i) sumi = ggml_cuda_dp4a(r.q[i], yq[4 * k + i], sumi);
        s += r.d * yd * TQ_LUT_I8_SCALE * (float)sumi;
    }
    return s;
}

// ---- decode once, apply per token (the fork's tq_load / tq_apply split): a weight block is decoded once and every
// token of the job reuses it, instead of vec_dot_tqp re-reading and re-walking the block per token
template <ggml_type type>
__device__ __forceinline__ TqLane tq_load_lane(const void* __restrict__ vb, int kbx, int iqs,
                                              const uint32_t* __restrict__ step = nullptr) {
    constexpr int K = tqp_k<type>();
    const uint8_t* qs;
    uint16_t dh;
    if constexpr (type == (ggml_type)144) {
        const auto* b = (const block_tq2_t*) vb + kbx;
        qs = b->qs;
        dh = b->d;
    } else if constexpr (type == (ggml_type)147) {
        const auto* b = (const block_tqp5*) vb + kbx;
        qs = b->qs;
        dh = b->d;
    } else if constexpr (type == (ggml_type)148) {
        const auto* b = (const block_tqp6*) vb + kbx;
        qs = b->qs;
        dh = b->d;
    } else {
        const auto* b = (const block_tqp7*) vb + kbx;
        qs = b->qs;
        dh = b->d;
    }
    const int lane = iqs / 4;
    if constexpr (type == (ggml_type)144) return tq2t_load_lane(qs, dh, lane, step);
    else return tqp_load_lane<K>(qs, dh, lane);
}

// the activation side of a decoded lane against the q8_1 blocks its lane covers (y already points at the call's block)
__device__ __forceinline__ float tq_apply(const TqLane& r, const block_q8_1* __restrict__ y, int iqs) {
    const int lane = iqs / 4;
    const block_q8_1* b8 = y + lane / 2;
    const int* q8 = (const int*) b8->qs + 4 * (lane & 1);
    int sumi = 0;
#pragma unroll
    for (int i = 0; i < 4; ++i) sumi = ggml_cuda_dp4a(r.q[i], q8[i], sumi);
    return r.d * (__low2float(b8->ds) * TQ_LUT_I8_SCALE) * (float) sumi;
}

// the down side of a folded layer, split the same way: a 32-wide unit's two lanes are decoded once for the whole
// job, then applied to each token's h block
template <ggml_type type>
__device__ __forceinline__ void tq_down_load(const char* __restrict__ wrow, int blk, int q, TqLane r[2],
                                             const uint32_t* __restrict__ step = nullptr) {
    constexpr int K = tqp_k<type>();
    constexpr size_t BB = tqp_block_bytes<type>();
    const uint8_t* qs;
    uint16_t dh;
    if constexpr (type == (ggml_type)144) {
        const auto* b = (const block_tq2_t*)(wrow + (size_t) blk * BB);
        qs = b->qs;
        dh = b->d;
    } else if constexpr (type == (ggml_type)147) {
        const auto* b = (const block_tqp5*)(wrow + (size_t) blk * BB);
        qs = b->qs;
        dh = b->d;
    } else if constexpr (type == (ggml_type)148) {
        const auto* b = (const block_tqp6*)(wrow + (size_t) blk * BB);
        qs = b->qs;
        dh = b->d;
    } else {
        const auto* b = (const block_tqp7*)(wrow + (size_t) blk * BB);
        qs = b->qs;
        dh = b->d;
    }
#pragma unroll
    for (int k = 0; k < 2; ++k) {
        if constexpr (type == (ggml_type)144) r[k] = tq2t_load_lane(qs, dh, 2 * q + k, step);
        else r[k] = tqp_load_lane<K>(qs, dh, 2 * q + k);
    }
}

__device__ __forceinline__ float tq_down_apply(const TqLane r[2], const block_q8_1* __restrict__ y) {
    const float yd = __low2float(y->ds);
    const int* yq = (const int*) y->qs;
    float s = 0.0f;
#pragma unroll
    for (int k = 0; k < 2; ++k) {
        int sumi = 0;
#pragma unroll
        for (int i = 0; i < 4; ++i) sumi = ggml_cuda_dp4a(r[k].q[i], yq[4 * k + i], sumi);
        s += r[k].d * yd * TQ_LUT_I8_SCALE * (float) sumi;
    }
    return s;
}

}  // namespace tq
}  // namespace fnx
