/* zfp fixed-rate compression of 2D float fields, and of 3D groups of 4 planes, on AMD GPUs. See gpu_zfp.h.
 *
 * Ported from zfp 1.0.1 src/cuda_zfp (float path only); the output is bit-identical to the CPU libzfp.
 * Changes from cuda_zfp, none of which alter the output:
 *   - bits are written through a register buffer with libzfp's bitstream logic, not an atomicAdd per bit;
 *   - blocks are kept in registers (unrolled loops with constant indices);
 *   - the float -> int cast and the lifting arithmetic reproduce x86 behaviour on overflow;
 *   - many fields per launch, 64-bit strides, 3D groups of 4 planes.
 *
 * Original copyright and license (zfp LICENSE):
 *
 * BSD 3-Clause License
 *
 * Copyright (c) 2014-2023, Lawrence Livermore National Security, LLC
 * All rights reserved.
 *
 * Redistribution and use in source and binary forms, with or without
 * modification, are permitted provided that the following conditions are met:
 *
 * * Redistributions of source code must retain the above copyright notice, this
 *   list of conditions and the following disclaimer.
 *
 * * Redistributions in binary form must reproduce the above copyright notice,
 *   this list of conditions and the following disclaimer in the documentation
 *   and/or other materials provided with the distribution.
 *
 * * Neither the name of the copyright holder nor the names of its
 *   contributors may be used to endorse or promote products derived from
 *   this software without specific prior written permission.
 *
 * THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
 * AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
 * IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
 * DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
 * FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
 * DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
 * SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
 * CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
 * OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
 * OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
 */
#include <hip/hip_runtime.h>
#include <climits>
#include <cmath>
#include <cstdio>
#include "gpu_zfp.h"

#ifndef GZFP_TPB
#define GZFP_TPB 128
#endif

namespace {

typedef unsigned long long Word;     /* the CPU build's ZFP_BIT_STREAM_WORD_SIZE = 64 */
typedef unsigned long long uint64;
constexpr int WSIZE = 64;
constexpr int EBITS = 8, EBIAS = 127; /* float */
constexpr unsigned NBMASK = 0xaaaaaaaau;

/* ---- bit stream: libzfp bitstream.inl, one block's words ---------------------------------- */

struct Writer {
  Word *p; Word buf; unsigned bits;
  __device__ Writer(Word *w) : p(w), buf(0), bits(0) {}
  __device__ unsigned write_bit(unsigned bit) {
    buf += (Word)bit << bits;
    if (++bits == WSIZE) { *p++ = buf; buf = 0; bits = 0; }
    return bit;
  }
  /* write the low n <= 64 bits of value; return value >> n */
  __device__ uint64 write_bits(uint64 value, unsigned n) {
    buf += (Word)(value << bits);
    bits += n;
    if (bits >= WSIZE) {
      value >>= 1; n--;
      bits -= WSIZE;
      *p++ = buf;
      buf = (Word)(value >> (n - bits));
    }
    buf &= ((Word)1 << bits) - 1;
    return value >> n;
  }
  /* stream_pad to the end of the block, then flush: every word of the block is stored */
  __device__ void finish(Word *end) {
    if (p < end) *p++ = buf;
    while (p < end) *p++ = 0;
  }
};

struct Reader {
  const Word *p; Word buf; unsigned bits;
  __device__ Reader(const Word *w) : p(w), buf(0), bits(0) {}
  __device__ unsigned read_bit() {
    if (!bits) { buf = *p++; bits = WSIZE; }
    bits--;
    unsigned bit = (unsigned)buf & 1u;
    buf >>= 1;
    return bit;
  }
  __device__ uint64 read_bits(unsigned n) {
    uint64 value = buf;
    if (bits < n) {
      buf = *p++;
      value += (uint64)buf << bits;
      bits += WSIZE;
      bits -= n;
      if (!bits) buf = 0;
      else { buf >>= WSIZE - bits; value &= ((uint64)2 << (n - 1)) - 1; }
    } else {
      bits -= n;
      buf >>= n;
      value &= ~(~(uint64)0 << n);
    }
    return value;
  }
};

/* ---- block transform (shared.h / encode.cuh / decode.cuh), registers only ------------------ */

__device__ __forceinline__ int wadd(int a, int b) { return (int)((unsigned)a + (unsigned)b); }
__device__ __forceinline__ int wsub(int a, int b) { return (int)((unsigned)a - (unsigned)b); }
__device__ __forceinline__ int wshl(int a) { return (int)((unsigned)a << 1); }

/* forward lifting transform of a 4-vector:
 *        ( 4  4  4  4) (x)
 * 1/16 * ( 5  1 -1 -5) (y)
 *        (-4  4  4 -4) (z)
 *        (-2  6 -6  2) (w) */
__device__ __forceinline__ void fwd_lift(int &x, int &y, int &z, int &w) {
  x = wadd(x, w); x >>= 1; w = wsub(w, x);
  z = wadd(z, y); z >>= 1; y = wsub(y, z);
  x = wadd(x, z); x >>= 1; z = wsub(z, x);
  w = wadd(w, y); w >>= 1; y = wsub(y, w);
  w = wadd(w, y >> 1); y = wsub(y, w >> 1);
}

/* inverse lifting transform of a 4-vector:
 *       ( 4  6 -4 -1) (x)
 * 1/4 * ( 4  2  4  5) (y)
 *       ( 4 -2  4 -5) (z)
 *       ( 4 -6 -4  1) (w) */
__device__ __forceinline__ void inv_lift(int &x, int &y, int &z, int &w) {
  y = wadd(y, w >> 1); w = wsub(w, y >> 1);
  y = wadd(y, w); w = wshl(w); w = wsub(w, y);
  z = wadd(z, x); x = wshl(x); x = wsub(x, z);
  y = wadd(y, z); z = wshl(z); z = wsub(z, y);
  w = wadd(w, x); x = wshl(x); x = wsub(x, w);
}

__device__ __forceinline__ void fwd_xform(int *p) {
#pragma unroll
  for (int y = 0; y < 4; y++) fwd_lift(p[4 * y], p[4 * y + 1], p[4 * y + 2], p[4 * y + 3]);
#pragma unroll
  for (int x = 0; x < 4; x++) fwd_lift(p[x], p[x + 4], p[x + 8], p[x + 12]);
}

__device__ __forceinline__ void inv_xform(int *p) {
#pragma unroll
  for (int x = 0; x < 4; x++) inv_lift(p[x], p[x + 4], p[x + 8], p[x + 12]);
#pragma unroll
  for (int y = 0; y < 4; y++) inv_lift(p[4 * y], p[4 * y + 1], p[4 * y + 2], p[4 * y + 3]);
}

/* 3D (encode3.c / decode3.c): lift along x, then y, then z; the inverse in reverse order; index x + 4y + 16z */
__device__ __forceinline__ void fwd_xform3(int *p) {
#pragma unroll
  for (int z = 0; z < 4; z++)
#pragma unroll
    for (int y = 0; y < 4; y++) fwd_lift(p[4 * y + 16 * z], p[4 * y + 16 * z + 1], p[4 * y + 16 * z + 2], p[4 * y + 16 * z + 3]);
#pragma unroll
  for (int x = 0; x < 4; x++)
#pragma unroll
    for (int z = 0; z < 4; z++) fwd_lift(p[16 * z + x], p[16 * z + x + 4], p[16 * z + x + 8], p[16 * z + x + 12]);
#pragma unroll
  for (int y = 0; y < 4; y++)
#pragma unroll
    for (int x = 0; x < 4; x++) fwd_lift(p[x + 4 * y], p[x + 4 * y + 16], p[x + 4 * y + 32], p[x + 4 * y + 48]);
}

__device__ __forceinline__ void inv_xform3(int *p) {
#pragma unroll
  for (int y = 0; y < 4; y++)
#pragma unroll
    for (int x = 0; x < 4; x++) inv_lift(p[x + 4 * y], p[x + 4 * y + 16], p[x + 4 * y + 32], p[x + 4 * y + 48]);
#pragma unroll
  for (int x = 0; x < 4; x++)
#pragma unroll
    for (int z = 0; z < 4; z++) inv_lift(p[16 * z + x], p[16 * z + x + 4], p[16 * z + x + 8], p[16 * z + x + 12]);
#pragma unroll
  for (int z = 0; z < 4; z++)
#pragma unroll
    for (int y = 0; y < 4; y++) inv_lift(p[4 * y + 16 * z], p[4 * y + 16 * z + 1], p[4 * y + 16 * z + 2], p[4 * y + 16 * z + 3]);
}

/* constants.h / codec3.c perm_3 as indices x + 4y + 16z (from zfp src/template/codec3.c) */
#define GZFP_PERM3 { 0, 1, 4, 16, 20, 17, 5, 2, 8, 32, 21, 6, 18, 24, 9, 33, 36, 3, 12, 48, 22, 25, 37, 40, 34, 10, 7, 19, 28, \
    13, 49, 52, 41, 38, 26, 23, 29, 53, 11, 35, 44, 14, 50, 56, 42, 27, 39, 45, 30, 54, 57, 60, 51, 15, 43, 46, 58, \
    61, 55, 31, 62, 59, 47, 63 }

/* constants.h perm_2: coefficients (i, j) ordered by i + j, then i^2 + j^2; index i + 4j */
#define GZFP_PERM2 { 0, 1, 4, 5, 2, 8, 6, 9, 3, 12, 10, 7, 13, 11, 14, 15 }

/* two's complement <-> negabinary */
__device__ __forceinline__ unsigned int2uint(int x) { return ((unsigned)x + NBMASK) ^ NBMASK; }
__device__ __forceinline__ int uint2int(unsigned x) { return (int)((x ^ NBMASK) - NBMASK); }

/* ---- integer coding (encode.c encode_few_ints / decode.c decode_few_ints, size N = 16 or 64) --------------------------- */

/* bit planes MSB first, group-tested; kmin = 0 since maxprec >= 32 */
template <int N>
__device__ __forceinline__ void encode_ints(Writer &s, const unsigned *u, unsigned bits) {
  unsigned n = 0;
  for (unsigned k = 32; bits && k-- > 0;) {
    uint64 x = 0;
#pragma unroll
    for (int i = 0; i < N; i++) x += (uint64)((u[i] >> k) & 1u) << i;
    const unsigned m = min(n, bits);
    bits -= m;
    x = s.write_bits(x, m);
#ifdef GZFP_BITWISE_GROUPS   /* libzfp's loop, a bit at a time */
    for (; bits && n < N; x >>= 1, n++) {
      bits--;
      if (s.write_bit(!!x)) {
        for (; bits && n < N - 1; x >>= 1, n++) {
          bits--;
          if (s.write_bit(x & 1u)) break;
        }
      } else break;
    }
#else
    /* the same bits a run at a time: for the next one-bit at j >= n, a group-test 1, then the zeros up to j and the 1 at j (the one
     * at N - 1 is implied), as one write of L bits, cut at the budget; when no one-bit is left, a group-test 0 */
    while (bits && n < N) {
      if (!x) { s.write_bit(0); bits--; break; }
      const unsigned z = (unsigned)__ffsll((long long)x) - 1, j = n + z;          /* x holds bits n.. of the plane */
      const unsigned L = j < N - 1 ? z + 2 : N - n;
      const uint64 v = j < N - 1 ? 1ull | (2ull << z) : 1ull;
      const unsigned w = min(L, bits);
      s.write_bits(v, w); bits -= w;
      if (w < L) break;
      n = j + 1; x = z + 1 < 64 ? x >> (z + 1) : 0;
    }
#endif
  }
}

/* rl (ZFP_ROUND_LAST): add libzfp's inv_round offset to unbias the truncation. m: values that reached the last
 * decoded plane k; prec: planes decoded (no offset when all 32 were). */
template <int N>
__device__ __forceinline__ void decode_ints(Reader &s, unsigned *u, unsigned bits, bool rl) {
#pragma unroll
  for (int i = 0; i < N; i++) u[i] = 0;
  unsigned n = 0, m = 0, k = 32;
  for (; bits && (m = 0, k-- > 0);) {
    m = min(n, bits);
    bits -= m;
    uint64 x = s.read_bits(m);
    for (; bits && n < N; n++, m = n) {
      bits--;
      if (s.read_bit()) {
        for (; bits && n < N - 1; n++) {
          bits--;
          if (s.read_bit()) break;
        }
        x += (uint64)1 << n;
      } else { m = N; break; }
    }
#pragma unroll
    for (int i = 0; i < N; i++) u[i] += (unsigned)((x >> i) & 1u) << k;
  }
  const unsigned prec = 32u - k;
  if (rl && prec < 31u) {
#pragma unroll
    for (unsigned i = 0; i < N; i++) u[i] += (i < m ? (NBMASK >> 2) : (NBMASK >> 1)) >> prec;
  }
}

/* ---- encode (encode.cuh zfp_encode_block / encode_block; CPU encodef.c, encode.c) ---------- */

/* (int)v as x86-64 computes it: cvttss2si gives INT_MIN for NaN and out-of-range v */
__device__ __forceinline__ int cast_x86(float v) {
  return (v >= -2147483648.0f && v < 2147483648.0f) ? (int)v : INT_MIN;
}

__device__ void encode_block(const float *fb, unsigned maxbits, Word *w) {
  Writer s(w);
  /* exponent_block: max |x| with the CPU's comparison (a NaN never wins) */
  float mx = 0;
#pragma unroll
  for (int i = 0; i < 16; i++) { const float f = fabsf(fb[i]); if (mx < f) mx = f; }
  int emax = -EBIAS;
  if (mx > 0) { frexpf(mx, &emax); emax = max(emax, 1 - EBIAS); }
  /* precision(emax, ZFP_MAX_PREC, ZFP_MIN_EXP, 2) is never 0 for a float, so e = 0 iff all zero */
  const unsigned e = (unsigned)(emax + EBIAS);
  if (e) {
    s.write_bits(2 * e + 1, 1 + EBITS);
    /* fwd_cast */
    const float q = ldexpf(1.0f, 30 - emax);
    int ib[16];
#pragma unroll
    for (int i = 0; i < 16; i++) ib[i] = cast_x86(q * fb[i]);
    fwd_xform(ib);
    /* fwd_order */
    constexpr unsigned char perm[16] = GZFP_PERM2;
    unsigned u[16];
#pragma unroll
    for (int i = 0; i < 16; i++) u[i] = int2uint(ib[perm[i]]);
    encode_ints<16>(s, u, maxbits - (1 + EBITS));
  }
  /* e == 0: a single zero bit, then zero padding; finish writes both */
  s.finish(w + maxbits / WSIZE);
}

/* ---- decode (decode.cuh zfp_decode / decode_ints; CPU decodef.c, decode.c) ----------------- */

__device__ void decode_block(const Word *w, unsigned maxbits, float *fb, bool rl) {
  Reader s(w);
  if (!s.read_bit()) {
#pragma unroll
    for (int i = 0; i < 16; i++) fb[i] = 0;
    return;
  }
  const int emax = (int)s.read_bits(EBITS) - EBIAS;
  unsigned u[16];
  decode_ints<16>(s, u, maxbits - (1 + EBITS), rl);
  /* inv_order, inv_xform, inv_cast */
  constexpr unsigned char perm[16] = GZFP_PERM2;
  int ib[16];
#pragma unroll
  for (int i = 0; i < 16; i++) ib[perm[i]] = uint2int(u[i]);
  inv_xform(ib);
  const float q = ldexpf(1.0f, emax - 30);
#pragma unroll
  for (int i = 0; i < 16; i++) fb[i] = q * (float)ib[i];
}

/* 3D blocks: as encode_block / decode_block with 64 values */
__device__ void encode_block3(const float *fb, unsigned maxbits, Word *w) {
  Writer s(w);
  float mx = 0;
#pragma unroll
  for (int i = 0; i < 64; i++) { const float f = fabsf(fb[i]); if (mx < f) mx = f; }
  int emax = -EBIAS;
  if (mx > 0) { frexpf(mx, &emax); emax = max(emax, 1 - EBIAS); }
  const unsigned e = (unsigned)(emax + EBIAS);
  if (e) {
    s.write_bits(2 * e + 1, 1 + EBITS);
    const float q = ldexpf(1.0f, 30 - emax);
    int ib[64];
#pragma unroll
    for (int i = 0; i < 64; i++) ib[i] = cast_x86(q * fb[i]);
    fwd_xform3(ib);
    constexpr unsigned char perm[64] = GZFP_PERM3;
    unsigned u[64];
#pragma unroll
    for (int i = 0; i < 64; i++) u[i] = int2uint(ib[perm[i]]);
    encode_ints<64>(s, u, maxbits - (1 + EBITS));
  }
  s.finish(w + maxbits / WSIZE);
}

__device__ void decode_block3(const Word *w, unsigned maxbits, float *fb, bool rl) {
  Reader s(w);
  if (!s.read_bit()) {
#pragma unroll
    for (int i = 0; i < 64; i++) fb[i] = 0;
    return;
  }
  const int emax = (int)s.read_bits(EBITS) - EBIAS;
  unsigned u[64];
  decode_ints<64>(s, u, maxbits - (1 + EBITS), rl);
  constexpr unsigned char perm[64] = GZFP_PERM3;
  int ib[64];
#pragma unroll
  for (int i = 0; i < 64; i++) ib[perm[i]] = uint2int(u[i]);
  inv_xform3(ib);
  const float q = ldexpf(1.0f, emax - 30);
#pragma unroll
  for (int i = 0; i < 64; i++) fb[i] = q * (float)ib[i];
}

/* ---- kernels (encode2.cuh cudaEncode2 / decode2.cuh cudaDecode2) ---------------------------- */

/* field f: ptr[f] when ptr is set, else base + f*sf */
struct Fields { const float *const *ptr; const float *base; long sf; };
struct OutFields { float *const *ptr; float *base; long sf; };

struct Geom {
  int nx, ny, bxn;           /* field extent, blocks along x */
  unsigned nblk, total;      /* blocks per field, nfields*nblk */
  long sx, sy, sz;           /* sz: between the 4 planes of a 3D group (unused in 2D) */
  unsigned maxbits;
  size_t wpf;                /* words per field */
  int rl;                    /* decode with the ZFP_ROUND_LAST bias correction */
};

__global__ void __launch_bounds__(GZFP_TPB) k_encode(Fields in, Geom g, Word *out) {
  const unsigned t = blockIdx.x * GZFP_TPB + threadIdx.x;
  if (t >= g.total) return;
  const unsigned f = t / g.nblk, b = t - f * g.nblk;
  const int by = (int)(b / (unsigned)g.bxn), bx = (int)b - by * g.bxn;
  const int x0 = 4 * bx, y0 = 4 * by;
  const float *p = (in.ptr ? in.ptr[f] : in.base + (long)f * in.sf) + x0 * g.sx + y0 * g.sy;
  float q[16];
  const int nx = min(4, g.nx - x0), ny = min(4, g.ny - y0);
  if (nx == 4 && ny == 4) {
#pragma unroll
    for (int y = 0; y < 4; y++)
#pragma unroll
      for (int x = 0; x < 4; x++) q[4 * y + x] = p[x * g.sx + y * g.sy];
  } else {
    /* gather_partial2: copy the valid nx x ny corner, pad_block each row, then each column */
#pragma unroll
    for (int y = 0; y < 4; y++) {
#pragma unroll
      for (int x = 0; x < 4; x++) q[4 * y + x] = (x < nx && y < ny) ? p[x * g.sx + y * g.sy] : 0.0f;
      if (y < ny) {
        if (nx <= 1) q[4 * y + 1] = q[4 * y + 0];
        if (nx <= 2) q[4 * y + 2] = q[4 * y + 1];
        if (nx <= 3) q[4 * y + 3] = q[4 * y + 0];
      }
    }
#pragma unroll
    for (int x = 0; x < 4; x++) {
      if (ny <= 1) q[x + 4] = q[x];
      if (ny <= 2) q[x + 8] = q[x + 4];
      if (ny <= 3) q[x + 12] = q[x];
    }
  }
  encode_block(q, g.maxbits, out + f * g.wpf + (size_t)b * (g.maxbits / WSIZE));
}

__global__ void __launch_bounds__(GZFP_TPB) k_decode(const Word *in, Geom g, OutFields out) {
  const unsigned t = blockIdx.x * GZFP_TPB + threadIdx.x;
  if (t >= g.total) return;
  const unsigned f = t / g.nblk, b = t - f * g.nblk;
  const int by = (int)(b / (unsigned)g.bxn), bx = (int)b - by * g.bxn;
  const int x0 = 4 * bx, y0 = 4 * by;
  float q[16];
  decode_block(in + f * g.wpf + (size_t)b * (g.maxbits / WSIZE), g.maxbits, q, g.rl != 0);
  float *p = (out.ptr ? out.ptr[f] : out.base + (long)f * out.sf) + x0 * g.sx + y0 * g.sy;
  const int nx = min(4, g.nx - x0), ny = min(4, g.ny - y0);
  /* scatter2 / scatter_partial2 */
#pragma unroll
  for (int y = 0; y < 4; y++)
#pragma unroll
    for (int x = 0; x < 4; x++)
      if (x < nx && y < ny) p[x * g.sx + y * g.sy] = q[4 * y + x];
}

/* 3D: field f is a group of 4 planes at base + f*sf, plane z at + z*sz; blocks never cross the group (gather_partial3 /
 * scatter_partial3 with nz = 4, so only x and y can be partial) */
__global__ void __launch_bounds__(GZFP_TPB) k_encode3(const float *base, long sf, Geom g, Word *out) {
  const unsigned t = blockIdx.x * GZFP_TPB + threadIdx.x;
  if (t >= g.total) return;
  const unsigned f = t / g.nblk, b = t - f * g.nblk;
  const int by = (int)(b / (unsigned)g.bxn), bx = (int)b - by * g.bxn;
  const int x0 = 4 * bx, y0 = 4 * by;
  const float *p = base + (long)f * sf + x0 * g.sx + y0 * g.sy;
  const int nx = min(4, g.nx - x0), ny = min(4, g.ny - y0);
  float q[64];
#pragma unroll
  for (int z = 0; z < 4; z++) {
#pragma unroll
    for (int y = 0; y < 4; y++) {
#pragma unroll
      for (int x = 0; x < 4; x++)
        q[16 * z + 4 * y + x] = (x < nx && y < ny) ? p[x * g.sx + y * g.sy + z * g.sz] : 0.0f;
      if (y < ny) {   /* pad_block along x */
        if (nx <= 1) q[16 * z + 4 * y + 1] = q[16 * z + 4 * y + 0];
        if (nx <= 2) q[16 * z + 4 * y + 2] = q[16 * z + 4 * y + 1];
        if (nx <= 3) q[16 * z + 4 * y + 3] = q[16 * z + 4 * y + 0];
      }
    }
#pragma unroll
    for (int x = 0; x < 4; x++) {   /* pad_block along y */
      if (ny <= 1) q[16 * z + x + 4] = q[16 * z + x];
      if (ny <= 2) q[16 * z + x + 8] = q[16 * z + x + 4];
      if (ny <= 3) q[16 * z + x + 12] = q[16 * z + x];
    }
  }
  encode_block3(q, g.maxbits, out + f * g.wpf + (size_t)b * (g.maxbits / WSIZE));
}

__global__ void __launch_bounds__(GZFP_TPB) k_decode3(const Word *in, Geom g, float *base, long sf) {
  const unsigned t = blockIdx.x * GZFP_TPB + threadIdx.x;
  if (t >= g.total) return;
  const unsigned f = t / g.nblk, b = t - f * g.nblk;
  const int by = (int)(b / (unsigned)g.bxn), bx = (int)b - by * g.bxn;
  const int x0 = 4 * bx, y0 = 4 * by;
  float q[64];
  decode_block3(in + f * g.wpf + (size_t)b * (g.maxbits / WSIZE), g.maxbits, q, g.rl != 0);
  float *p = base + (long)f * sf + x0 * g.sx + y0 * g.sy;
  const int nx = min(4, g.nx - x0), ny = min(4, g.ny - y0);
#pragma unroll
  for (int z = 0; z < 4; z++)
#pragma unroll
    for (int y = 0; y < 4; y++)
#pragma unroll
      for (int x = 0; x < 4; x++)
        if (x < nx && y < ny) p[x * g.sx + y * g.sy + z * g.sz] = q[16 * z + 4 * y + x];
}

/* ---- host ---------------------------------------------------------------------------------- */

int setup(Geom *g, const char *who, int nfields, int nx, int ny, long sx, long sy, double rate,
          const void *a, const void *b, int dims = 2) {
  if (nfields < 0 || nx < 1 || ny < 1 || !(rate > 0 && rate <= 1024) || (nfields && (!a || !b))) {
    fprintf(stderr, "%s: bad arguments (nfields %d, %d x %d, rate %g)\n", who, nfields, nx, ny, rate);
    return 1;
  }
  g->nx = nx; g->ny = ny; g->sx = sx; g->sy = sy;
  g->bxn = (nx + 3) / 4;
  const size_t nblk = (size_t)g->bxn * (size_t)((ny + 3) / 4);
  const size_t total = nblk * (size_t)nfields;
  if (total > (size_t)UINT_MAX - GZFP_TPB) {
    fprintf(stderr, "%s: %zu blocks in one call exceed the 32-bit launch index\n", who, total);
    return 1;
  }
  g->nblk = (unsigned)nblk; g->total = (unsigned)total;
  g->sz = 0;
  g->maxbits = (unsigned)(dims == 3 ? gzfp_maxbits3(rate) : gzfp_maxbits(rate));
  g->wpf = nblk * (g->maxbits / WSIZE);
  g->rl = 0;
  return 0;
}

int launched(const char *who) {
  const hipError_t e = hipGetLastError();
  if (e != hipSuccess) { fprintf(stderr, "%s: %s\n", who, hipGetErrorString(e)); return 1; }
  return 0;
}

int g_round_last = 1;

unsigned nwg(const Geom &g) { return (g.total + GZFP_TPB - 1) / GZFP_TPB; }

int encode(const char *who, Fields in, int nfields, int nx, int ny, long sx, long sy, double rate,
           void *out, void *stream) {
  Geom g;
  if (setup(&g, who, nfields, nx, ny, sx, sy, rate, in.ptr ? (const void *)in.ptr : in.base, out)) return 1;
  if (((size_t)out & 7) != 0) { fprintf(stderr, "%s: output not 8-byte aligned\n", who); return 1; }
  if (!g.total) return 0;
  hipLaunchKernelGGL(k_encode, dim3(nwg(g)), dim3(GZFP_TPB), 0, (hipStream_t)stream, in, g, (Word *)out);
  return launched(who);
}

int decode(const char *who, const void *in, int nfields, int nx, int ny, long sx, long sy, double rate,
           OutFields out, void *stream) {
  Geom g;
  if (setup(&g, who, nfields, nx, ny, sx, sy, rate, in, out.ptr ? (const void *)out.ptr : out.base)) return 1;
  if (((size_t)in & 7) != 0) { fprintf(stderr, "%s: input not 8-byte aligned\n", who); return 1; }
  if (!g.total) return 0;
  g.rl = g_round_last;
  hipLaunchKernelGGL(k_decode, dim3(nwg(g)), dim3(GZFP_TPB), 0, (hipStream_t)stream, (const Word *)in, g, out);
  return launched(who);
}

int encode3(const char *who, const float *in, long sf, long sz, int nfields, int nx, int ny, long sx, long sy, double rate,
            void *out, void *stream) {
  Geom g;
  if (setup(&g, who, nfields, nx, ny, sx, sy, rate, in, out, 3)) return 1;
  if (((size_t)out & 7) != 0) { fprintf(stderr, "%s: output not 8-byte aligned\n", who); return 1; }
  if (!g.total) return 0;
  g.sz = sz;
  hipLaunchKernelGGL(k_encode3, dim3(nwg(g)), dim3(GZFP_TPB), 0, (hipStream_t)stream, in, sf, g, (Word *)out);
  return launched(who);
}

int decode3(const char *who, const void *in, int nfields, int nx, int ny, long sx, long sy, double rate, float *out, long sf,
            long sz, void *stream) {
  Geom g;
  if (setup(&g, who, nfields, nx, ny, sx, sy, rate, in, out, 3)) return 1;
  if (((size_t)in & 7) != 0) { fprintf(stderr, "%s: input not 8-byte aligned\n", who); return 1; }
  if (!g.total) return 0;
  g.sz = sz; g.rl = g_round_last;
  hipLaunchKernelGGL(k_decode3, dim3(nwg(g)), dim3(GZFP_TPB), 0, (hipStream_t)stream, (const Word *)in, g, out, sf);
  return launched(who);
}

} /* namespace */

extern "C" void gzfp_set_round_last(int on) { g_round_last = on != 0; }

extern "C" int gzfp_maxbits(double rate) {
  /* zfp_stream_set_rate(zfp, rate, zfp_type_float, 2, zfp_true) */
  unsigned bits = (unsigned)floor(16 * rate + 0.5);
  bits = bits > 1u + EBITS ? bits : 1u + EBITS;
  bits += WSIZE - 1;
  bits &= ~(unsigned)(WSIZE - 1);
  return (int)bits;
}

extern "C" size_t gzfp_field_bytes(int nx, int ny, double rate) {
  return (size_t)((nx + 3) / 4) * (size_t)((ny + 3) / 4) * (size_t)(gzfp_maxbits(rate) / 8);
}

extern "C" int gzfp_encode2f(const float *const *in, int nfields, int nx, int ny, long sx, long sy,
                             double rate, void *out, void *stream) {
  return encode("gzfp_encode2f", Fields{ in, nullptr, 0 }, nfields, nx, ny, sx, sy, rate, out, stream);
}

extern "C" int gzfp_encode2f_uniform(const float *in, long sf, int nfields, int nx, int ny, long sx, long sy,
                                     double rate, void *out, void *stream) {
  return encode("gzfp_encode2f_uniform", Fields{ nullptr, in, sf }, nfields, nx, ny, sx, sy, rate, out, stream);
}

extern "C" int gzfp_decode2f(const void *in, int nfields, int nx, int ny, long sx, long sy,
                             double rate, float *const *out, void *stream) {
  return decode("gzfp_decode2f", in, nfields, nx, ny, sx, sy, rate, OutFields{ out, nullptr, 0 }, stream);
}

extern "C" int gzfp_decode2f_uniform(const void *in, int nfields, int nx, int ny, long sx, long sy,
                                     double rate, float *out, long sf, void *stream) {
  return decode("gzfp_decode2f_uniform", in, nfields, nx, ny, sx, sy, rate, OutFields{ nullptr, out, sf }, stream);
}

extern "C" int gzfp_maxbits3(double rate) {
  /* zfp_stream_set_rate(zfp, rate, zfp_type_float, 3, zfp_true): 64 values a block */
  unsigned bits = (unsigned)floor(64 * rate + 0.5);
  bits = bits > 1u + EBITS ? bits : 1u + EBITS;
  bits += WSIZE - 1;
  bits &= ~(unsigned)(WSIZE - 1);
  return (int)bits;
}

extern "C" size_t gzfp_field_bytes3(int nx, int ny, double rate) {
  return (size_t)((nx + 3) / 4) * (size_t)((ny + 3) / 4) * (size_t)(gzfp_maxbits3(rate) / 8);
}

extern "C" int gzfp_encode3f_uniform(const float *in, long sf, long sz, int nfields, int nx, int ny, long sx, long sy,
                                     double rate, void *out, void *stream) {
  return encode3("gzfp_encode3f_uniform", in, sf, sz, nfields, nx, ny, sx, sy, rate, out, stream);
}

extern "C" int gzfp_decode3f_uniform(const void *in, int nfields, int nx, int ny, long sx, long sy, double rate,
                                     float *out, long sf, long sz, void *stream) {
  return decode3("gzfp_decode3f_uniform", in, nfields, nx, ny, sx, sy, rate, out, sf, sz, stream);
}
