/* Rate-distortion allocation of zfp fixed-rate classes within a fixed-rate slot, on the GPU.
 * A slot holds one 4-plane group of one field in the bytes of fixed rate R (gzfp_field_bytes3):
 *   [ class codes, 4 bits a block, 16 a word ][ block 0 ][ block 1 ] ...   (block b: CLS[class_b] x 64 bits)
 * Each 4x4x4 block is fixed-rate zfp at one class; a per-slot threshold on error saved per bit picks the classes.
 * Encode: k_tab, k_thresh, k_assign, scan, k_enc. Decode: k_cls, scan, k_dec. Includes gpu_zfp.hip and replaces it in a build. */
#include "gpu_zfp.hip"
#include "gpu_rd.h"
#include <hipcub/hipcub.hpp>

#define RCK(x) do { hipError_t e_ = (x); if (e_ != hipSuccess) { fprintf(stderr, "gpu_rd: %s at %s:%d\n", hipGetErrorString(e_), __FILE__, __LINE__); return 1; } } while (0)

namespace rd {
constexpr int K = 12;
#define RD_CLASSES {0, 2, 3, 4, 5, 6, 7, 8, 10, 12, 14, 16}
__constant__ unsigned CLS[K] = RD_CLASSES;   /* bits per value of each class */
constexpr unsigned CLS_H[K] = RD_CLASSES;
constexpr int NBIN = 2048;                 /* histogram of log2(slope), 1/32 octave bins over [-48, 16) */
__device__ __forceinline__ int bin_of(double s) { if (!(s > 0)) return -1; int b = (int)floor((log2(s) + 48.0) * 32.0); return b < 0 ? 0 : (b >= NBIN ? NBIN - 1 : b); }

/* slot s = (group s / nf, field s % nf); slotw: words a slot */
struct G3 { int nx, ny, bxn, nf, kmin; unsigned nblk, nslot; long sx, sy, sz, sf, sg; unsigned slotw; };   /* kmin: lowest class a block may take */

__device__ void load(const float *base, const G3 &g, unsigned s, unsigned b, float *q) {
  const int by = (int)(b / (unsigned)g.bxn), bx = (int)b - by * g.bxn;
  const float *p = base + (long)(s / g.nf) * g.sg + (long)(s % g.nf) * g.sf + 4 * bx * g.sx + 4 * by * g.sy;
  for (int z = 0; z < 4; z++) for (int y = 0; y < 4; y++) for (int x = 0; x < 4; x++) q[16 * z + 4 * y + x] = p[x * g.sx + y * g.sy + z * g.sz];
}

__device__ double W3[64];          /* energy of inverse-transformed unit coefficient i (coefficient order u[i]), set by k_weights */
__constant__ float W3c[64];        /* the same, in constant memory for k_tab */

__global__ void k_weights() {
  const int i = threadIdx.x;
  if (i >= 64) return;
  constexpr unsigned char perm[64] = GZFP_PERM3;
  int ib[64];
  for (int j = 0; j < 64; j++) ib[j] = 0;
  ib[perm[i]] = 1 << 20; inv_xform3(ib);
  double e = 0;
  for (int j = 0; j < 64; j++) e += (double)ib[j] * ib[j];
  W3[i] = e / ((double)(1 << 20) * (double)(1 << 20));
}

/* error estimate of keeping p bit planes (W3c-weighted, in the block's integer units) */
__device__ __forceinline__ float plane_err(const unsigned *u, int p) {
  /* uint2int(u) - uint2int(u & keep) = ((u ^ NBMASK) & low) - (NBMASK & low), low = ~keep */
  const unsigned low = p <= 0 ? ~0u : (p >= 32 ? 0u : ~0u >> p), ml = NBMASK & low; float e = 0;
#pragma unroll
  for (int i = 0; i < 64; i++) { const float d = (float)(int)(((u[i] ^ NBMASK) & low) - ml); e += W3c[i] * d * d; }
  return e;
}

/* bits encode_ints<64> spends on one bit plane x (bit i: coefficient i) with n coefficients already significant, unbounded budget, and
 * the n after it. The coder sends the n verbatim bits; then for each one-bit at j1 < ... < jt above n, a group-test 1 and the bits up to
 * and including it (the bit at 63 implied); then a group-test 0 unless all 64 are significant. Telescoping: t + n_t - [j_t = 63] + [n_t < 64]. */
__device__ __forceinline__ unsigned plane_bits(unsigned long long x, unsigned &n) {
  if (n >= 64) return 64;
  const unsigned long long r = x & (~0ull << n);
  if (!r) return n + 1;
  const unsigned t = (unsigned)__popcll(r), j = 63u - (unsigned)__clzll(r), nt = j + 1;
  n = nt;
  return t + nt - (j == 63) + (nt < 64);
}

/* per block: the slope bin of each class step c-1 -> c (error saved per bit), non-increasing in c so a block takes a prefix
 * of the steps; bins[0] unused. Array indices are compile-time constants to keep the arrays in registers. */
__device__ void slopes(const float *q, unsigned short *bins, int kmin) {
  float e0 = 0, mx = 0;
#pragma unroll
  for (int i = 0; i < 64; i++) { e0 += q[i] * q[i]; mx = fmaxf(mx, fabsf(q[i])); }
  int emax = -EBIAS;
  if (mx > 0) { frexpf(mx, &emax); emax = max(emax, 1 - EBIAS); }
  float err[K];
  if (!(emax + EBIAS)) {
#pragma unroll
    for (int c = 0; c < K; c++) err[c] = c ? 0.f : e0;
  } else {
    const float sc = ldexpf(1.0f, 30 - emax);
    int ib[64];
#pragma unroll
    for (int i = 0; i < 64; i++) ib[i] = cast_x86(sc * q[i]);
    fwd_xform3(ib);
    constexpr unsigned char perm[64] = GZFP_PERM3;
    unsigned u[64];
#pragma unroll
    for (int i = 0; i < 64; i++) u[i] = int2uint(ib[perm[i]]);
    /* counting pass of encode_ints<64>: each class records the plane p where its budget ends, and the fraction of it */
    int pc[K]; float fc[K];
#pragma unroll
    for (int c = 0; c < K; c++) { pc[c] = 32; fc[c] = 0.f; }
    const unsigned start = CLS_H[K - 1] * 64 - (1 + EBITS); unsigned bits = start, n = 0, prev = 0; int p = 0;
    unsigned U = 0;
    for (unsigned k = 32; bits && k-- > 0;) {
      uint64 x = 0;
#pragma unroll
      for (int i = 0; i < 64; i++) x += (uint64)((u[i] >> k) & 1u) << i;
      U += plane_bits(x, n);
      bits = start - min(U, start);
      const unsigned used = start - bits;
#pragma unroll
      for (int c = 1; c < K; c++) {
        const unsigned B = CLS_H[c] * 64 - (1 + EBITS);
        if (pc[c] == 32 && used > B) { pc[c] = p; fc[c] = (float)(B - prev) / (float)(used - prev); }
      }
      prev = used; p++;
    }
    const float s2 = ldexpf(1.0f, 2 * (emax - 30));
    /* each needed plane's error once; classes pick theirs by comparison */
    int plo = 32, phi = 0;
    unsigned long long need = 0;                                 /* planes some class reads: pc and pc + 1 */
#pragma unroll
    for (int c = 1; c < K; c++) if (c >= kmin) { plo = min(plo, pc[c]); phi = max(phi, min(pc[c] + 1, 32)); need |= 3ull << pc[c]; }
    float ea[K], eb[K];
#pragma unroll
    for (int c = 0; c < K; c++) { ea[c] = 0.f; eb[c] = 0.f; }
    for (int pp = plo; pp <= phi; pp++) {
      if (!((need >> pp) & 1)) continue;
      const float e = plane_err(u, pp);
#pragma unroll
      for (int c = 1; c < K; c++) { if (pc[c] == pp) ea[c] = e; if (pc[c] + 1 == pp) eb[c] = e; }
    }
    err[0] = e0;
#pragma unroll
    for (int c = 1; c < K; c++) err[c] = pc[c] < 32 ? (ea[c] - (ea[c] - eb[c]) * fc[c]) * s2 : 0.f;
  }
  float smax = 3.4e38f;
#pragma unroll
  for (int c = 1; c < K; c++) {
    float sl = fmaxf(err[c - 1] - err[c], 0.f) / (float)((CLS_H[c] - CLS_H[c - 1]) * 64);
    if (c > kmin) { sl = fminf(sl, smax); smax = sl; }
    bins[c] = (unsigned short)(bin_of(sl) + 1);              /* 0: no gain */
  }
}

__global__ void __launch_bounds__(128) k_tab(const float *base, G3 g, unsigned long long *hist, unsigned short *binsg) {
  __shared__ unsigned lh[NBIN];
  for (int i = threadIdx.x; i < NBIN; i += blockDim.x) lh[i] = 0;
  __syncthreads();
  const unsigned t = blockIdx.x * blockDim.x + threadIdx.x;
  const bool live = t < g.nslot * g.nblk;
  const unsigned s = (blockIdx.x * blockDim.x) / g.nblk, b = t - s * g.nblk;   /* a thread block lies in one slot (nblk % 128 == 0) */
  if (live) {
    float q[64]; load(base, g, s, b, q);
    unsigned short bins[K]; slopes(q, bins, g.kmin);
#pragma unroll
    for (int c = 1; c < K; c++) {
      binsg[(size_t)t * K + c] = bins[c];
      if (bins[c] && c > g.kmin) atomicAdd(&lh[bins[c] - 1], (CLS_H[c] - CLS_H[c - 1]) * 64);
    }
  }
  __syncthreads();
  for (int i = threadIdx.x; i < NBIN; i += blockDim.x) if (lh[i]) atomicAdd(&hist[(size_t)s * NBIN + i], (unsigned long long)lh[i]);
}

/* per slot: steepest bins first, keep adding while it fits; thr = lowest bin taken */
__global__ void k_thresh(G3 g, const unsigned long long *hist, int *thr, unsigned availbits) {
  const unsigned s = blockIdx.x * blockDim.x + threadIdx.x;
  if (s >= g.nslot) return;
  unsigned long long used = (unsigned long long)g.nblk * CLS[g.kmin] * 64; int b = NBIN;   /* every block takes at least class kmin */
  while (b > 0 && used + hist[(size_t)s * NBIN + b - 1] <= availbits) { used += hist[(size_t)s * NBIN + b - 1]; b--; }
  thr[s] = b;
}

__global__ void k_assign(G3 g, const unsigned short *binsg, const int *thr, unsigned char *cls, unsigned *words) {
  const unsigned t = blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= g.nslot * g.nblk) return;
  const unsigned s = t / g.nblk; int k = g.kmin;
#pragma unroll
  for (int c = 1; c < K; c++) { const int bn = (int)binsg[(size_t)t * K + c] - 1; if (c > g.kmin && bn >= 0 && bn >= thr[s] && k == c - 1) k = c; }
  cls[t] = (unsigned char)k; words[t] = CLS_H[k];
}

__global__ void k_enc(const float *base, G3 g, const unsigned char *cls, const unsigned *off, Word *out) {
  const unsigned t = blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= g.nslot * g.nblk) return;
  const unsigned s = t / g.nblk, b = t - s * g.nblk, codew = (g.nblk + 15) / 16;
  Word *slot = out + (size_t)s * g.slotw;
  float q[64]; load(base, g, s, b, q);
  if (CLS[cls[t]]) encode_block3(q, CLS[cls[t]] * 64, slot + codew + off[t] - off[(size_t)s * g.nblk]);
  atomicOr(&slot[b / 16], (Word)cls[t] << (4 * (b % 16)));
}

__global__ void k_cls(G3 g, const Word *in, unsigned char *cls, unsigned *words) {
  const unsigned t = blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= g.nslot * g.nblk) return;
  const unsigned s = t / g.nblk, b = t - s * g.nblk;
  const unsigned c = (unsigned)(in[(size_t)s * g.slotw + b / 16] >> (4 * (b % 16))) & 15u;
  cls[t] = (unsigned char)(c < K ? c : 0); words[t] = c < K ? CLS[c] : 0;
}

__global__ void k_dec(const Word *in, G3 g, const unsigned char *cls, const unsigned *off, float *base, int rl) {
  const unsigned t = blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= g.nslot * g.nblk) return;
  const unsigned s = t / g.nblk, b = t - s * g.nblk, codew = (g.nblk + 15) / 16;
  const Word *slot = in + (size_t)s * g.slotw;
  float q[64];
  if (CLS[cls[t]]) decode_block3(slot + codew + off[t] - off[(size_t)s * g.nblk], CLS[cls[t]] * 64, q, rl != 0);
  else for (int i = 0; i < 64; i++) q[i] = 0;
  const int by = (int)(b / (unsigned)g.bxn), bx = (int)b - by * g.bxn;
  float *p = base + (long)(s / g.nf) * g.sg + (long)(s % g.nf) * g.sf + 4 * bx * g.sx + 4 * by * g.sy;
  for (int z = 0; z < 4; z++) for (int y = 0; y < 4; y++) for (int x = 0; x < 4; x++) p[x * g.sx + y * g.sy + z * g.sz] = q[16 * z + 4 * y + x];
}

struct Ctx { G3 g; unsigned maxslot; unsigned long long *hist; unsigned *words, *off; unsigned char *cls; unsigned short *bins; int *thr; void *tmp; size_t tmpn; };
}  // namespace rd

extern "C" void *grd_create(int nx, int ny, long sx, long sy, long sz, long sf, long sg, int nf, unsigned maxslot, double rate, double minbits) {
  if (nx % 4 || ny % 4 || ((nx / 4) * (ny / 4)) % 128 || rate != (double)(long)rate || rate < 1) {
    fprintf(stderr, "gpu_rd: needs nx, ny multiples of 4, (nx/4)(ny/4) a multiple of 128 and a whole rate; got %d x %d, rate %g\n", nx, ny, rate);
    return NULL;
  }
  rd::Ctx *x = new rd::Ctx(); rd::G3 &g = x->g;
  g.nx = nx; g.ny = ny; g.bxn = nx / 4; g.nf = nf; g.nblk = (unsigned)(nx / 4) * (ny / 4); g.nslot = maxslot;
  /* class floor: no block falls below minbits; very low classes can drive a repeatedly coded state non-finite */
  g.kmin = 0;
  while (g.kmin < rd::K - 1 && rd::CLS_H[g.kmin] < minbits) g.kmin++;
  while (g.kmin > 0 && rd::CLS_H[g.kmin] >= rate) g.kmin--;          /* keep the floor below the rate so the class codes fit */
  g.sx = sx; g.sy = sy; g.sz = sz; g.sf = sf; g.sg = sg; g.slotw = (unsigned)rate * g.nblk;     /* R x 64 bits a block = R words */
  x->maxslot = maxslot;
  const size_t nb = (size_t)maxslot * g.nblk;
  if (hipMalloc(&x->hist, (size_t)maxslot * rd::NBIN * 8) || hipMalloc(&x->thr, maxslot * 4) || hipMalloc(&x->bins, nb * rd::K * 2) ||
      hipMalloc(&x->cls, nb) || hipMalloc(&x->words, nb * 4) || hipMalloc(&x->off, (nb + 1) * 4)) { fprintf(stderr, "gpu_rd: allocation\n"); return NULL; }
  static int weights = 0;
  if (!weights) {
    hipLaunchKernelGGL(rd::k_weights, dim3(1), dim3(64), 0, 0);
    double w[64]; float wf[64];
    if (hipDeviceSynchronize() || hipMemcpyFromSymbol(w, HIP_SYMBOL(rd::W3), sizeof w)) return NULL;
    for (int i = 0; i < 64; i++) wf[i] = (float)w[i];
    if (hipMemcpyToSymbol(HIP_SYMBOL(rd::W3c), wf, sizeof wf)) return NULL;
    weights = 1;
  }
  x->tmp = NULL; x->tmpn = 0;
  (void)hipcub::DeviceScan::ExclusiveSum(x->tmp, x->tmpn, x->words, x->off, (int)nb);
  if (hipMalloc(&x->tmp, x->tmpn)) return NULL;
  return x;
}

extern "C" int grd_encode(void *c, const float *in, unsigned nslot, void *out, void *stream) {
  rd::Ctx *x = (rd::Ctx *)c; hipStream_t st = (hipStream_t)stream;
  if (nslot > x->maxslot) { fprintf(stderr, "gpu_rd: %u slots, context holds %u\n", nslot, x->maxslot); return 1; }
  rd::G3 g = x->g; g.nslot = nslot;
  const size_t nb = (size_t)nslot * g.nblk; const unsigned T = 128, B = (unsigned)((nb + T - 1) / T);
  const unsigned avail = g.slotw * 64 - ((g.nblk + 15) / 16) * 64;
  RCK(hipMemsetAsync(x->hist, 0, (size_t)nslot * rd::NBIN * 8, st));
  RCK(hipMemsetAsync(out, 0, (size_t)nslot * g.slotw * 8, st));
  hipLaunchKernelGGL(rd::k_tab, dim3(B), dim3(T), 0, st, in, g, x->hist, x->bins);
  hipLaunchKernelGGL(rd::k_thresh, dim3((nslot + 63) / 64), dim3(64), 0, st, g, x->hist, x->thr, avail);
  hipLaunchKernelGGL(rd::k_assign, dim3(B), dim3(T), 0, st, g, x->bins, x->thr, x->cls, x->words);
  RCK(hipcub::DeviceScan::ExclusiveSum(x->tmp, x->tmpn, x->words, x->off, (int)nb, st));
  hipLaunchKernelGGL(rd::k_enc, dim3(B), dim3(T), 0, st, in, g, x->cls, x->off, (Word *)out);
  RCK(hipGetLastError());
  return 0;
}

extern "C" int grd_decode(void *c, const void *in, unsigned nslot, float *out, void *stream) {
  rd::Ctx *x = (rd::Ctx *)c; hipStream_t st = (hipStream_t)stream;
  if (nslot > x->maxslot) { fprintf(stderr, "gpu_rd: %u slots, context holds %u\n", nslot, x->maxslot); return 1; }
  rd::G3 g = x->g; g.nslot = nslot;
  const size_t nb = (size_t)nslot * g.nblk; const unsigned T = 128, B = (unsigned)((nb + T - 1) / T);
  hipLaunchKernelGGL(rd::k_cls, dim3(B), dim3(T), 0, st, g, (const Word *)in, x->cls, x->words);
  RCK(hipcub::DeviceScan::ExclusiveSum(x->tmp, x->tmpn, x->words, x->off, (int)nb, st));
  hipLaunchKernelGGL(rd::k_dec, dim3(B), dim3(T), 0, st, (const Word *)in, g, x->cls, x->off, out, g_round_last);
  RCK(hipGetLastError());
  return 0;
}

extern "C" void grd_destroy(void *c) {
  rd::Ctx *x = (rd::Ctx *)c;
  if (!x) return;
  (void)hipFree(x->hist); (void)hipFree(x->thr); (void)hipFree(x->bins); (void)hipFree(x->cls); (void)hipFree(x->words); (void)hipFree(x->off);
  (void)hipFree(x->tmp);
  delete x;
}
