/* GPU solver: kernels call the same per-cell and per-line functions as the CPU solver (kernels.h).
 * Threads span the computed Band, one per cell, except the y and z fluxes, which sweep one line per thread. */
#include <hip/hip_runtime.h>
#ifdef SIGR_ROCTX
#include <rocprofiler-sdk-roctx/roctx.h>
#endif
#include "kernels.h"
#include "pipeline.h"
#include <stdio.h>
#include <string.h>
#include <stdlib.h>

#define HIPOK(call) do { hipError_t e_ = (call); if (e_ != hipSuccess) {                      \
      fprintf(stderr, "hip: %s at %s:%d\n", hipGetErrorString(e_), __FILE__, __LINE__);         \
      return 1; } } while (0)

#ifndef TPB
#define TPB 256
#endif
/* -DFLUX_WAVES=n: occupancy hint (n waves per SIMD) for the flux line kernels */
#ifdef FLUX_WAVES
#define FLUX_OCC __attribute__((amdgpu_waves_per_eu(FLUX_WAVES, 8)))
#else
#define FLUX_OCC
#endif
static inline long nblocks(long n) { return (n + TPB - 1) / TPB; }
#define GRID(n) dim3((unsigned)nblocks(n)), dim3(TPB), 0, st

/* ---- kernels -------------------------------------------------------------------------- */

/* i on the grid's x, j and k on y and z, so a thread finds its cell without 64-bit integer division */
#define CELL3(b) \
  const long i = (b).i0 + (long)blockIdx.x * TPB + threadIdx.x;                              \
  if (i >= (b).i1) return;                                                                   \
  const long j = (b).j0 + (long)blockIdx.y, k = (b).k0 + (long)blockIdx.z;

static inline dim3 g3(Band b)  { return dim3((unsigned)nblocks(b.i1 - b.i0), (unsigned)(b.j1 - b.j0), (unsigned)(b.k1 - b.k0)); }
static inline dim3 gik(Band b) { return dim3((unsigned)nblocks(b.i1 - b.i0), (unsigned)(b.k1 - b.k0)); }
static inline dim3 gij(Band b, int nch = 1) { return dim3((unsigned)nblocks(b.i1 - b.i0), (unsigned)(b.j1 - b.j0), (unsigned)nch); }

/* x flux with each face computed once: thread t computes face base+t-1/2 into shared memory, and each of the
 * TPB-1 cells differences its two faces. Bitwise equal to the host, which computes each face twice.
 * assign = 1 writes div (0 - d keeps the host's signed zero); 0 subtracts from it. */
#define XCELLS (TPB - 1)
static inline dim3 g3x(Band b) { return dim3((unsigned)((b.i1 - b.i0 + XCELLS - 1) / XCELLS), (unsigned)(b.j1 - b.j0), (unsigned)(b.k1 - b.k0)); }
__global__ void k_flux_x(real *div, const real *q, const real *sig, Grid g, Band b,
                         real gam, real h, Recon recon, int assign) {
  __shared__ real F[TPB][NV];
  const long base = b.i0 + (long)blockIdx.x * XCELLS, i = base + threadIdx.x;
  const long j = b.j0 + (long)blockIdx.y, k = b.k0 + (long)blockIdx.z;
  const long iend = base + XCELLS < b.i1 ? base + XCELLS : b.i1;
  if (i <= iend) {
    real w[6][NW], L[NW], R[NW];
    for (int s = 0; s < 6; ++s) win_load(w[s], q, sig, g, k, j, i + s - 3, recon, gam);
    face_flux((const real (*)[NW])w, recon, 1, gam, L, R, F[threadIdx.x]);
  }
  __syncthreads();
  if (i >= iend) return;
  const real inv_h = (real)1 / h;
  const size_t sv = (size_t)g.ay * (size_t)g.ax, cc = (size_t)k * NV * sv + (size_t)j * (size_t)g.ax + (size_t)i;
  for (int v = 0; v < NV; ++v) {
    const real d = (F[threadIdx.x + 1][v] - F[threadIdx.x][v]) * inv_h;
    if (assign) div[cc + (size_t)v * sv] = (real)0 - d;
    else div[cc + (size_t)v * sv] -= d;
  }
}

__global__ void k_flux_y(real *div, const real *q, const real *sig, Grid g, Band b,
                         real gam, real h, Recon recon) {
  const long i = b.i0 + (long)blockIdx.x * TPB + threadIdx.x;
  if (i >= b.i1) return;
  flux_line_y(div, q, sig, g, b.k0 + (long)blockIdx.y, b.j0, b.j1, i, gam, h, recon);
}

/* nch > 1 splits each z line into nch chunks on blockIdx.z, each with its own window, for bands with few lines */
__global__ void k_flux_z(real *div, const real *q, const real *sig, Grid g, long kp, Band b, int nch,
                         real gam, real h, Recon recon) {
  const long i = b.i0 + (long)blockIdx.x * TPB + threadIdx.x;
  if (i >= b.i1) return;
  long ka = b.k0, kb = b.k1;
  if (nch > 1) {
    const int n = (int)(b.k1 - b.k0), kc = (n + nch - 1) / nch;
    ka = b.k0 + (long)blockIdx.z * kc;
    kb = ka + kc < b.k1 ? ka + kc : b.k1;
    if (ka >= kb) return;
  }
  flux_line_z(div, q, sig, g, kp, ka, kb, b.j0 + (long)blockIdx.y, i, gam, h, recon);
}

/* x flux one cell per thread, both faces from a 7-cell window, no shared memory; SIGR_XFLUX=cell selects it */
__global__ void k_flux_x_cell(real *div, const real *q, const real *sig, Grid g, Band b,
                              real gam, real h, Recon recon, int assign) {
  CELL3(b);
  const real inv_h = (real)1 / h;
  real w7[7][NW], wl[6][NW], wr[6][NW], L[NW], R[NW], fl[NV], fr[NV];
  for (int s = 0; s < 7; ++s) win_load(w7[s], q, sig, g, k, j, i + s - 3, recon, gam);
  for (int s = 0; s < 6; ++s)
    for (int v = 0; v < NW; ++v) { wl[s][v] = w7[s][v]; wr[s][v] = w7[s + 1][v]; }
  face_flux((const real (*)[NW])wl, recon, 1, gam, L, R, fl);
  face_flux((const real (*)[NW])wr, recon, 1, gam, L, R, fr);
  const size_t sv = (size_t)g.ay * (size_t)g.ax, cc = (size_t)k * NV * sv + (size_t)j * (size_t)g.ax + (size_t)i;
  for (int v = 0; v < NV; ++v) {
    const real d = (fr[v] - fl[v]) * inv_h;
    if (assign) div[cc + (size_t)v * sv] = (real)0 - d;
    else div[cc + (size_t)v * sv] -= d;
  }
}
static int xflux_shared(void) { static int m = -1; if (m < 0) { const char *e = getenv("SIGR_XFLUX"); m = !(e && !strcmp(e, "cell")); } return m; }

/* x flux fused into the y line sweep. Each thread sweeps its column over rows [j0, j1) with the y window in registers;
 * at each row the block stages row j in shared memory for the x faces, and div is written once as (0 - dx) - dy, the
 * host's order. A block spans TPB columns and owns the TPB - 6 in the middle; the 3 on each side only load. */
#define XYCELLS (TPB - 6)
static inline dim3 gxy(Band b, int nch = 1) { return dim3((unsigned)((b.i1 - b.i0 + XYCELLS - 1) / XYCELLS), (unsigned)(b.k1 - b.k0), (unsigned)nch); }
__global__ FLUX_OCC void k_flux_xy(real *div, const real *q, const real *sig, Grid g, Band bnd, int nch, real gam, real h, Recon recon) {
  Band b = bnd;                          /* nch > 1: this block's chunk of the rows */
  if (nch > 1) {
    const long n = bnd.j1 - bnd.j0, jc = (n + nch - 1) / nch;
    b.j0 = bnd.j0 + (long)blockIdx.z * jc;
    b.j1 = b.j0 + jc < bnd.j1 ? b.j0 + jc : bnd.j1;
    if (b.j0 >= b.j1) return;          /* whole block returns: no barrier left waiting */
  }
  __shared__ real S[TPB][NW];
  __shared__ real F[TPB][NV];
  const int t = threadIdx.x;
  const long base = b.i0 + (long)blockIdx.x * XYCELLS, i = base - 3 + t, k = b.k0 + (long)blockIdx.y;
  const long iend = base + XYCELLS < b.i1 ? base + XYCELLS : b.i1;          /* owned cells [base, iend) */
  const int own = i >= base && i < iend, face = i >= base && i <= iend, live = i <= iend + 2;
  const real inv_h = (real)1 / h;
  const size_t sv = (size_t)g.ay * (size_t)g.ax;
  real w[6][NW], L[NW], R[NW], fl[NV], fr[NV];
  if (own) {
    for (int s = 0; s < 6; ++s) win_load(w[s], q, sig, g, k, b.j0 + (long)s - 3, i, recon, gam);
    face_flux((const real (*)[NW])w, recon, 2, gam, L, R, fl);
  }
  for (long j = b.j0; j < b.j1; ++j) {
    if (own) {
      win_shift(w);
      win_load(w[5], q, sig, g, k, j + 3, i, recon, gam);
      for (int v = 0; v < NW; ++v) S[t][v] = w[2][v];                  /* w[2] is row j */
    } else if (live) win_load(S[t], q, sig, g, k, j, i, recon, gam);
    __syncthreads();
    if (face) {                                                           /* face i - 1/2 from cells i-3 .. i+2 */
      real wx[6][NW];
      for (int s = 0; s < 6; ++s) for (int v = 0; v < NW; ++v) wx[s][v] = S[t + s - 3][v];
      real Lx[NW], Rx[NW];
      face_flux((const real (*)[NW])wx, recon, 1, gam, Lx, Rx, F[t]);
    }
    __syncthreads();
    if (own) {
      face_flux((const real (*)[NW])w, recon, 2, gam, L, R, fr);
      const size_t cc = (size_t)k * NV * sv + (size_t)j * (size_t)g.ax + (size_t)i;
      for (int v = 0; v < NV; ++v) {
        real d = (real)0 - (F[t + 1][v] - F[t][v]) * inv_h;
        d -= (fr[v] - fl[v]) * inv_h;
        div[cc + (size_t)v * sv] = d;
        fl[v] = fr[v];
      }
    }
    __syncthreads();                                                      /* S and F are reused next row */
  }
}
static int xy_fused(void) { static int m = -1; if (m < 0) { const char *e = getenv("SIGR_XY"); m = !(e && !strcmp(e, "split")); } return m; }

/* z flux fused with the stage's combine: out = ca*qa + cb*qb + cdt*(div - dz) per cell. out must not be the array
 * the line reads (a line that wraps in z rereads its first planes); it may be div, which each cell reads before writing. */
__global__ FLUX_OCC void k_flux_z_comb(real *out, const real *qa, const real *qb, const real *div, const real *q, const real *sig,
                                       Grid g, long kp, Band bnd, int nch, real gam, real h, Recon recon, real ca, real cb, real cdt) {
  const long i = bnd.i0 + (long)blockIdx.x * TPB + threadIdx.x;
  if (i >= bnd.i1) return;
  const long j = bnd.j0 + (long)blockIdx.y;
  Band b = bnd;                          /* nch > 1: this thread's chunk of the line */
  if (nch > 1) {
    const long n = bnd.k1 - bnd.k0, kc = (n + nch - 1) / nch;
    b.k0 = bnd.k0 + (long)blockIdx.z * kc;
    b.k1 = b.k0 + kc < bnd.k1 ? b.k0 + kc : bnd.k1;
    if (b.k0 >= b.k1) return;
  }
  const real inv_h = (real)1 / h;
  const size_t sv = (size_t)g.ay * (size_t)g.ax;
  real w[6][NW], L[NW], R[NW], fl[NV], fr[NV];
  for (int s = 0; s < 6; ++s)
    win_load(w[s], q, sig, g, zclamp(b.k0 + (long)s - 3, kp, g.zslab_wrap), j, i, recon, gam);
  face_flux((const real (*)[NW])w, recon, 3, gam, L, R, fl);
  for (long k = b.k0; k < b.k1; ++k) {
    win_shift(w);
    win_load(w[5], q, sig, g, zclamp(k + 3, kp, g.zslab_wrap), j, i, recon, gam);
    face_flux((const real (*)[NW])w, recon, 3, gam, L, R, fr);
    const size_t cc = (size_t)k * NV * sv + (size_t)j * (size_t)g.ax + (size_t)i;
    for (int v = 0; v < NV; ++v) {
      const size_t o = cc + (size_t)v * sv;
      real d = div[o];
      d -= (fr[v] - fl[v]) * inv_h;
      out[o] = ca * qa[o] + cb * qb[o] + cdt * d;
      fl[v] = fr[v];
    }
#ifdef SIGR_POSFIX
    cell_floor(out, cc, sv, gam);
#endif
  }
}

__global__ void k_src(real *bb, const real *q, Grid g, long kp, int zper, Band b,
                      real alpha, real h) {
  CELL3(b);
  bb[KSI(g, k, j, i)] = k_sigma_source_at(q, g, kp, zper, k, j, i, alpha, h);
}

__global__ void k_jac(real *work, const real *sig, const real *bs, const real *q, Grid g,
                      long kp, int zper, Band b, real alpha, real ih2) {
  CELL3(b);
  work[KSI(g, k, j, i)] = k_sigma_jacobi_at(sig, bs, q, g, kp, zper, k, j, i, alpha, ih2);
}

/* one Jacobi sweep, as k_sigma_jacobi_at with the face coefficients computed once (same values) */
__global__ void k_jac1c(real *work, const real *sig, const real *bs, const real *q, Grid g,
                        long kp, int zper, Band b, real alpha, real ih2) {
  CELL3(b);
  real fc[6], ir0;
  k_face_coef(q, g, kp, zper, k, j, i, fc, &ir0);
  const long kc = zclamp(k, kp, zper);
  const real sc = sig[KSI(g, k, j, i)];
  const real axp = fc[0] * (sig[KSI(g, kc, j, i + 1)] - sc);
  const real axm = fc[1] * (sc - sig[KSI(g, kc, j, i - 1)]);
  const real ayp = fc[2] * (sig[KSI(g, kc, j + 1, i)] - sc);
  const real aym = fc[3] * (sc - sig[KSI(g, kc, j - 1, i)]);
  const real azp = fc[4] * (sig[KSI(g, zclamp(k + 1, kp, zper), j, i)] - sc);
  const real azm = fc[5] * (sc - sig[KSI(g, zclamp(k - 1, kp, zper), j, i)]);
  const real as = ir0 * sc - alpha * ((axp - axm) + (ayp - aym) + (azp - azm)) * ih2;
  real fsum = 0;
  for (int f = 0; f < 6; ++f) fsum += fc[f];
  work[KSI(g, k, j, i)] = sc + SIGR_JAC_OMEGA * (bs[KSI(g, k, j, i)] - as) / (ir0 + alpha * ih2 * fsum);
}

/* source and first Jacobi sweep from Sigma = 0 (cold start) in one pass; stores b for the next sweep */
__global__ void k_src_jac0(real *work, real *bs, const real *q, Grid g, long kp, int zper, Band b,
                           real alpha, real h, real ih2) {
  CELL3(b);
  const real bb = k_sigma_source_at(q, g, kp, zper, k, j, i, alpha, h);
  bs[KSI(g, k, j, i)] = bb;
  real fc[6], ir0;
  k_face_coef(q, g, kp, zper, k, j, i, fc, &ir0);
  real fsum = 0;
  for (int f = 0; f < 6; ++f) fsum += fc[f];
  work[KSI(g, k, j, i)] = (real)0 + SIGR_JAC_OMEGA * (bb - (real)0) / (ir0 + alpha * ih2 * fsum);
}

__global__ void k_visc(real *div, const real *q, Grid g, long kp, Band b, real gam, real h, real mu, real kap) {
  CELL3(b);
  k_visc_at(div, q, g, kp, k, j, i, gam, h, mu, kap);
}

/* Viscous terms with each cell loaded once. A VT x VT tile over x and y walks z and owns its inner (VT-2)^2 cells.
 * Each thread puts u, v, w, T of its column in shared memory, one plane a step; four plane slots rotate, so one
 * barrier a step suffices. Same arithmetic as the host (visc_from). */
#if TPB == 256
#define VT 16
#define VOWN (VT - 2)
static inline dim3 gvis(Band b, int nch) { return dim3((unsigned)((b.i1 - b.i0 + VOWN - 1) / VOWN), (unsigned)((b.j1 - b.j0 + VOWN - 1) / VOWN), (unsigned)nch); }
__global__ void k_visc_line(real *div, const real *q, Grid g, long kp, Band bnd, int nch, real gam, real h, real mu, real kap) {
  Band b = bnd;                          /* nch > 1: this block's chunk of the planes */
  if (nch > 1) {
    const long n = bnd.k1 - bnd.k0, kc = (n + nch - 1) / nch;
    b.k0 = bnd.k0 + (long)blockIdx.z * kc;
    b.k1 = b.k0 + kc < bnd.k1 ? b.k0 + kc : bnd.k1;
    if (b.k0 >= b.k1) return;          /* whole block returns: no barrier left waiting */
  }
  __shared__ real S[4][TPB][4];
  const int t = threadIdx.x, tx = t & (VT - 1), ty = t / VT;
  const long i = b.i0 + (long)blockIdx.x * VOWN - 1 + tx, j = b.j0 + (long)blockIdx.y * VOWN - 1 + ty;
  const int live = i <= b.i1 && j <= b.j1;                                   /* a cell of the band or of its rim */
  const int own = tx >= 1 && tx <= VOWN && ty >= 1 && ty <= VOWN && i < b.i1 && j < b.j1;
  const size_t sv = (size_t)g.ay * (size_t)g.ax, col = (size_t)j * (size_t)g.ax + (size_t)i;
  const real gm1 = gam - (real)1, ih = (real)1 / h;
  real Pm[4] = { 0, 0, 0, 0 }, Pc[4] = { 0, 0, 0, 0 }, Pp[4] = { 0, 0, 0, 0 };
  if (live) {
    visc_prim(q, (size_t)zclamp(b.k0 - 1, kp, g.zslab_wrap) * NV * sv + col, sv, gm1, Pm);
    visc_prim(q, (size_t)b.k0 * NV * sv + col, sv, gm1, Pc);
    for (int f = 0; f < 4; ++f) { S[0][t][f] = Pm[f]; S[1][t][f] = Pc[f]; }
  }
  for (long k = b.k0; k < b.k1; ++k) {
    const int sm = (int)((k - b.k0) & 3), sc = (sm + 1) & 3, sp = (sm + 2) & 3;   /* the slots of planes k-1, k, k+1 */
    if (live) {
      visc_prim(q, (size_t)zclamp(k + 1, kp, g.zslab_wrap) * NV * sv + col, sv, gm1, Pp);
      for (int f = 0; f < 4; ++f) S[sp][t][f] = Pp[f];
    }
    __syncthreads();
    if (own) {
      ViscSt s;
      for (int f = 0; f < 4; ++f) {
        s.c[f] = Pc[f]; s.zm[f] = Pm[f]; s.zp[f] = Pp[f];
        s.xm[f] = S[sc][t - 1][f]; s.xp[f] = S[sc][t + 1][f]; s.ym[f] = S[sc][t - VT][f]; s.yp[f] = S[sc][t + VT][f];
      }
#define E2(n, slot, tt, a, b) s.n[0] = S[slot][tt][a]; s.n[1] = S[slot][tt][b]
      E2(xmym, sc, t - VT - 1, 0, 1); E2(xpym, sc, t - VT + 1, 0, 1); E2(xmyp, sc, t + VT - 1, 0, 1); E2(xpyp, sc, t + VT + 1, 0, 1);
      E2(xmzm, sm, t - 1, 0, 2); E2(xpzm, sm, t + 1, 0, 2); E2(xmzp, sp, t - 1, 0, 2); E2(xpzp, sp, t + 1, 0, 2);
      E2(ymzm, sm, t - VT, 1, 2); E2(ypzm, sm, t + VT, 1, 2); E2(ymzp, sp, t - VT, 1, 2); E2(ypzp, sp, t + VT, 1, 2);
#undef E2
      real acc[4];
      visc_from(&s, ih, mu, kap, acc);
      const size_t o = (size_t)k * NV * sv + col;
      for (int c = 0; c < 4; ++c) div[o + (size_t)(c + 1) * sv] += acc[c];
    }
    for (int f = 0; f < 4; ++f) { Pm[f] = Pc[f]; Pc[f] = Pp[f]; }
  }
}
#endif

__global__ void k_comb(real *out, const real *qa, const real *qb, const real *div, Grid g,
                       Band b, real ca, real cb, real cdt) {
  CELL3(b);
  for (int v = 0; v < NV; ++v) k_combine_at(out, qa, qb, div, g, k, v, j, i, ca, cb, cdt);
#ifdef SIGR_POSFIX
  cell_floor(out, (size_t)k * NV * ((size_t)g.ay * (size_t)g.ax) + (size_t)j * (size_t)g.ax + (size_t)i, (size_t)g.ay * (size_t)g.ax, (real)1.4);
#endif
}

/* halo faces packed [side][plane-field][element]; unpack=0 gathers interior edges, 1 scatters into ghosts */
__global__ void k_face_copy(real *buf, real *slab, Grid g, long units, int axis, int unpack) {
  const long one = face_len(g, axis), per = one * units;
  const long n = (long)blockIdx.x * TPB + threadIdx.x;
  if (n >= 2 * per) return;
  const long side = n / per, u = (n % per) / one, r = n % one;
  real *cell = slab + face_at(g, axis, (int)side, unpack, u, r);
  if (unpack) *cell = buf[n];
  else buf[n] = *cell;
}

/* one rank: each ghost is the opposite interior edge */
__global__ void k_wrap_self(real *slab, Grid g, long units, int axis) {
  const long one = face_len(g, axis);
  const long n = (long)blockIdx.x * TPB + threadIdx.x;
  if (n >= one * units) return;
  const long u = n / one, r = n % one;
  slab[face_at(g, axis, 0, 1, u, r)] = slab[face_at(g, axis, 1, 0, u, r)];
  slab[face_at(g, axis, 1, 1, u, r)] = slab[face_at(g, axis, 0, 0, u, r)];
}

/* ---- one RK3 step --------------------------------------------------------------------- */

#define CLAMP(x, hi) ((x) < 0 ? 0 : ((x) > (hi) ? (hi) : (x)))

static double gs_launch, gs_span;
static double ov_exch, ov_core;     /* overlapped steps: exchange wall time, core GPU time */
static int ov_pending;
extern "C" void gpu_overlap_stats(double out[2]) { out[0] = ov_exch; out[1] = ov_core; }
extern "C" void gpu_step_stats(double out[2]) { out[0] = gs_launch; out[1] = gs_span; }

static int exchange_on(GpuState *G, const Grid *g, long kp, hipStream_t st);

extern "C" int gpu_step_slab(GpuState *G, const Grid *g, const Config *c, long kp,
                             long k0, long k1, real gam, real h, real dt, int njac) {
  int ex = 0;
  return gpu_step_slab_ex(G, g, c, kp, k0, k1, gam, h, dt, njac, 0, &ex);
}

#ifdef SIGR_WAVE
/* Wave build (SIGR_WAVE): a leapfrog step of u_tt = c^2 lap u, 8th-order Laplacian, halo width 4.
 * k_wave writes u^(n+1) into scratch; k_wave_shift moves u^n to u^(n-1) and u^(n+1) to u^n. */
#define WQ(kk, jj, ii) q[(size_t)zclamp((kk), kp, zper) * NV * sv + (size_t)(jj) * (size_t)g.ax + (size_t)(ii)]
__global__ void k_wave(real *out, const real *q, const real *vel, Grid g, long kp, int zper, Band b, real r2) {
  CELL3(b);
  const size_t sv = (size_t)g.ay * (size_t)g.ax;
  const real c0 = (real)(-205.0 / 72.0), c1 = (real)(8.0 / 5.0), c2 = (real)(-1.0 / 5.0), c3 = (real)(8.0 / 315.0), c4 = (real)(-1.0 / 560.0);
  const real u = WQ(k, j, i);
  real lap = (real)3 * c0 * u;
  lap += c1 * ((WQ(k, j, i + 1) + WQ(k, j, i - 1)) + (WQ(k, j + 1, i) + WQ(k, j - 1, i)) + (WQ(k + 1, j, i) + WQ(k - 1, j, i)));
  lap += c2 * ((WQ(k, j, i + 2) + WQ(k, j, i - 2)) + (WQ(k, j + 2, i) + WQ(k, j - 2, i)) + (WQ(k + 2, j, i) + WQ(k - 2, j, i)));
  lap += c3 * ((WQ(k, j, i + 3) + WQ(k, j, i - 3)) + (WQ(k, j + 3, i) + WQ(k, j - 3, i)) + (WQ(k + 3, j, i) + WQ(k - 3, j, i)));
  lap += c4 * ((WQ(k, j, i + 4) + WQ(k, j, i - 4)) + (WQ(k, j + 4, i) + WQ(k, j - 4, i)) + (WQ(k + 4, j, i) + WQ(k - 4, j, i)));
  const size_t o = (size_t)k * NV * sv + (size_t)j * (size_t)g.ax + (size_t)i;
  out[(size_t)k * sv + (size_t)j * (size_t)g.ax + (size_t)i] = (real)2 * u - q[o + sv] + vel[(size_t)k * sv + (size_t)j * (size_t)g.ax + (size_t)i] * r2 * lap;
}
#undef WQ
__global__ void k_wave_shift(real *q, const real *out, Grid g, Band b) {
  CELL3(b);
  const size_t sv = (size_t)g.ay * (size_t)g.ax, c = (size_t)j * (size_t)g.ax + (size_t)i, o = (size_t)k * NV * sv + c;
  q[o + sv] = q[o];
  q[o] = out[(size_t)k * sv + c];
}
static int wave_step(GpuState *G, const Grid *g, long kp, long k0, long k1, real h, real dt, int *exchanged) {
  *exchanged = 0;
  static hipEvent_t e0, e1; static int made;
  if (!made) { HIPOK(hipEventCreate(&e0)); HIPOK(hipEventCreate(&e1)); made = 1; }
  const double t_enter = wall();
  const Grid gg = *g;
  hipStream_t st = (hipStream_t)G->s;
  const Band b = { k0, k1, gg.iy0, gg.iy0 + gg.nyi, gg.ix0, gg.ix0 + gg.nxi };
  if (b.k1 <= b.k0) return 0;
  const real r2 = (dt / h) * (dt / h);
  HIPOK(hipEventRecord(e0, st));
  hipLaunchKernelGGL(k_wave, g3(b), dim3(TPB), 0, st, G->scratch, G->q, G->sig, gg, kp, gg.zslab_wrap, b, r2);
  hipLaunchKernelGGL(k_wave_shift, g3(b), dim3(TPB), 0, st, G->q, G->scratch, gg, b);
  HIPOK(hipEventRecord(e1, st));
  gs_launch += wall() - t_enter;
  HIPOK(hipStreamSynchronize(st));
  { float ms = 0; HIPOK(hipEventElapsedTime(&ms, e0, e1)); gs_span += (double)ms * 1e-3; }
  HIPOK(hipGetLastError());
  return 0;
}
#endif

extern "C" int gpu_step_slab_ex(GpuState *G, const Grid *g, const Config *c, long kp,
                                long k0, long k1, real gam, real h, real dt, int njac,
                                int exch_next, int *exchanged) {
#ifdef SIGR_WAVE
  (void)c; (void)gam; (void)njac; (void)exch_next;
  return wave_step(G, g, kp, k0, k1, h, dt, exchanged);
#endif
  *exchanged = 0;
  static hipEvent_t ev_ring, ev_core; static int ring_made;
  if (!ring_made) { HIPOK(hipEventCreate(&ev_ring)); HIPOK(hipEventCreate(&ev_core)); ring_made = 1; }
  static hipEvent_t ev0, ev1; static int ev_made;
  if (!ev_made) { HIPOK(hipEventCreate(&ev0)); HIPOK(hipEventCreate(&ev1)); ev_made = 1; }
  const double t_enter = wall();
  const Grid gg = *g;
  const size_t nc = (size_t)kp * (size_t)gg.ay * (size_t)gg.ax, nq = nc * NV;
  const real alpha = (real)(c->acoef * (double)h * (double)h), ih2 = (real)1 / (h * h);
  const long R = 3;
  const int zper = gg.zslab_wrap;
  hipStream_t st = (hipStream_t)G->s;

  HIPOK(hipEventRecord(ev0, st));
  /* slab_trim: copy and zero only the planes this step can read */
  long la = 0, lb = kp;
  if (c->slab_trim && k1 > k0) slab_live(g, kp, k0, k1, &la, &lb);
  const size_t pcs = (size_t)gg.ay * (size_t)gg.ax, lq = (size_t)la * pcs * NV, nlq = (size_t)(lb - la) * pcs * NV;
  /* with lagged Sigma no cell of scratch is read before it is written, so the copy is not needed */
  static const int force_copy = getenv("SIGR_SCRATCH_COPY") != NULL;   /* debug: keep the copy */
  if (!c->sigma_lag || force_copy) HIPOK(hipMemcpyAsync(G->scratch + lq, G->q + lq, nlq * sizeof(real), hipMemcpyDeviceToDevice, st));

  /* With lagged Sigma the stages rotate buffers so no stage writes an array it reads: q -> scratch, scratch -> div,
   * div -> q (divergence in scratch). Otherwise the stages run in place with the copy, and the in-place stage is unfused. */
  const int rot = c->sigma_lag && !force_copy;
  for (int stage = 0; stage < 3; ++stage) {      /* bands as step_slab */
    const real *src = stage == 0 ? G->q : (stage == 2 && rot ? G->div : G->scratch);
    real *divb = stage == 2 && rot ? G->scratch : G->div;
    const long w = (2 - stage) * R;
    Band fb = { CLAMP(k0 - w, kp), CLAMP(k1 + w, kp),
                CLAMP(gg.iy0 - w, gg.ay), CLAMP(gg.iy0 + gg.nyi + w, gg.ay),
                CLAMP(gg.ix0 - w, gg.ax), CLAMP(gg.ix0 + gg.nxi + w, gg.ax)
              };
    if (fb.k1 <= fb.k0) continue;

    if (stage == 0 || !c->sigma_lag) {
      const long sw = 3 * R + njac;
      Band sb = { CLAMP(k0 - sw, kp), CLAMP(k1 + sw, kp),
                  CLAMP(gg.iy0 - sw, gg.ay), CLAMP(gg.iy0 + gg.nyi + sw, gg.ay),
                  CLAMP(gg.ix0 - sw, gg.ax), CLAMP(gg.ix0 + gg.nxi + sw, gg.ax)
                };
      const size_t off = (size_t)sb.k0 * (size_t)gg.ay * (size_t)gg.ax;
      static const int sig_fast = !(getenv("SIGR_SIGMA_FAST") && !strcmp(getenv("SIGR_SIGMA_FAST"), "0"));
      if (sig_fast && c->sigma_lag && !c->sigma_warm && njac == 2) {
        /* cold start, two sweeps: source + sweep 1 into signew (zero outside sb), sweep 2 into Sigma, no copies */
        HIPOK(hipMemsetAsync(G->signew + (size_t)la * pcs, 0, (size_t)(lb - la) * pcs * sizeof(real), st));
        hipLaunchKernelGGL(k_src_jac0, g3(sb), dim3(TPB), 0, st, G->signew, G->b, src, gg, kp, zper, sb, alpha, h, ih2);
        hipLaunchKernelGGL(k_jac1c, g3(sb), dim3(TPB), 0, st, G->sig, G->signew, G->b, src, gg, kp, zper, sb, alpha, ih2);
      } else {
        if (!c->sigma_warm) HIPOK(hipMemsetAsync(G->sig + (size_t)la * pcs, 0, (size_t)(lb - la) * pcs * sizeof(real), st));
        hipLaunchKernelGGL(k_src, g3(sb), dim3(TPB), 0, st, G->b, src, gg, kp, zper, sb, alpha, h);
        for (int it = 0; it < njac; ++it) {
          hipLaunchKernelGGL(k_jac1c, g3(sb), dim3(TPB), 0, st, G->signew, G->sig, G->b, src, gg, kp, zper,
                             sb, alpha, ih2);
          HIPOK(hipMemcpyAsync(G->sig + off, G->signew + off,
                               (size_t)(sb.k1 - sb.k0) * (size_t)gg.ay * (size_t)gg.ax *
                               sizeof(real), hipMemcpyDeviceToDevice, st));
        }
      }
    }
    /* the x flux assigns div, so div needs no zeroing. SSP-RK3 combine: out = ca qa + cb qb + cd div */
    real *co = stage == 2 ? G->q : (stage == 1 && rot ? G->div : G->scratch);
    const real *cqa = stage == 0 ? G->q : (stage == 2 && rot ? G->div : G->scratch);
    const int fuse_ok = co != src;              /* a line may not overwrite what it still reads */
    const real ca = stage == 0 ? (real)1 : stage == 1 ? (real)0.25 : (real)(2.0 / 3.0);
    const real cb = stage == 0 ? (real)0 : stage == 1 ? (real)0.75 : (real)(1.0 / 3.0);
    const real cd = stage == 0 ? dt : stage == 1 ? (real)0.25 * dt : (real)(2.0 / 3.0) * dt;
    auto run_band = [&](const Band &bb, int nch) {
      if (bb.k1 <= bb.k0 || bb.j1 <= bb.j0 || bb.i1 <= bb.i0) return;
      if (xy_fused() && bb.i1 - bb.i0 >= 64) {      /* not for thin ring strips */
        /* rows in chunks of ~128 */
        static const int xych = getenv("SIGR_XYCH") ? atoi(getenv("SIGR_XYCH")) : 0;
        const long nj = bb.j1 - bb.j0;
        const int ny = xych > 0 ? xych : (int)(nj / 128 < 1 ? 1 : nj / 128 > 8 ? 8 : nj / 128);
        hipLaunchKernelGGL(k_flux_xy, gxy(bb, ny), dim3(TPB), 0, st, divb, src, G->sig, gg, bb, ny, gam, h, c->recon);
      } else {
        if (xflux_shared()) hipLaunchKernelGGL(k_flux_x, g3x(bb), dim3(TPB), 0, st, divb, src, G->sig, gg, bb, gam, h, c->recon, 1);
        else hipLaunchKernelGGL(k_flux_x_cell, g3(bb), dim3(TPB), 0, st, divb, src, G->sig, gg, bb, gam, h, c->recon, 1);
        hipLaunchKernelGGL(k_flux_y, gik(bb), dim3(TPB), 0, st, divb, src, G->sig, gg, bb, gam, h, c->recon);
      }
      if (c->mu > 0) {   /* after x and y have written div, before z adds to it and combines */
        const real vmu = (real)c->mu, vkap = (real)(c->mu * (double)gam / (((double)gam - 1.0) * (c->pr > 0 ? c->pr : 0.71)));
        static const int vcell = getenv("SIGR_VISC") && !strcmp(getenv("SIGR_VISC"), "cell");   /* force k_visc */
#if TPB == 256
        if (!vcell && bb.i1 - bb.i0 >= 8 && bb.j1 - bb.j0 >= 8) {   /* not for thin ring strips */
          const long nk = bb.k1 - bb.k0;
          const int nv = (int)(nk / 128 < 1 ? 1 : nk / 128 > 8 ? 8 : nk / 128);
          hipLaunchKernelGGL(k_visc_line, gvis(bb, nv), dim3(TPB), 0, st, divb, src, gg, kp, bb, nv, gam, h, vmu, vkap);
        } else
#endif
          hipLaunchKernelGGL(k_visc, g3(bb), dim3(TPB), 0, st, divb, src, gg, kp, bb, gam, h, vmu, vkap);
      }
      static const int zcomb = !(getenv("SIGR_ZCOMB") && !strcmp(getenv("SIGR_ZCOMB"), "0"));
      /* z lines in chunks of ~128 planes */
      static const int zch = getenv("SIGR_ZCH") ? atoi(getenv("SIGR_ZCH")) : 0;
      if (zcomb && fuse_ok) {
        const long nk = bb.k1 - bb.k0;
        const int nz = nch > 1 ? nch : zch > 0 ? zch : (int)(nk / 128 < 1 ? 1 : nk / 128 > 8 ? 8 : nk / 128);
        hipLaunchKernelGGL(k_flux_z_comb, gij(bb, nz), dim3(TPB), 0, st, co, cqa, G->q, divb, src, G->sig, gg, kp, bb,
                           nz, gam, h, c->recon, ca, cb, cd);
      } else {
        hipLaunchKernelGGL(k_flux_z, gij(bb, nch), dim3(TPB), 0, st, divb, src, G->sig, gg, kp, bb, nch, gam, h, c->recon);
        hipLaunchKernelGGL(k_comb, g3(bb), dim3(TPB), 0, st, co, cqa, G->q, divb, gg, bb, ca, cb, cd);
      }
    };
    /* Last stage, multi-rank: compute the boundary ring first, then exchange the next step's halo on s2 while
     * the core computes. The core is at least `reach` from the ghosts, so it reads nothing the exchange writes. */
    const long rr = gg.reach;
    const int split = exch_next && stage == 2 && c->sigma_lag && gg.px * gg.py > 1 &&
                      gg.nxi > 2 * rr && gg.nyi > 2 * rr;
    if (split) {
      const Band ring[4] = {
        { fb.k0, fb.k1, fb.j0,      fb.j0 + rr, fb.i0,      fb.i1      },
        { fb.k0, fb.k1, fb.j1 - rr, fb.j1,      fb.i0,      fb.i1      },
        { fb.k0, fb.k1, fb.j0 + rr, fb.j1 - rr, fb.i0,      fb.i0 + rr },
        { fb.k0, fb.k1, fb.j0 + rr, fb.j1 - rr, fb.i1 - rr, fb.i1      }
      };
      const Band core = { fb.k0, fb.k1, fb.j0 + rr, fb.j1 - rr, fb.i0 + rr, fb.i1 - rr };
      static const int rch = getenv("SIGR_RING_CHUNKS") ? atoi(getenv("SIGR_RING_CHUNKS")) : 8;
      const int nch_ring = rch < 1 ? 1 : (int)((fb.k1 - fb.k0) / 16 < rch ? ((fb.k1 - fb.k0) / 16 < 1 ? 1 : (fb.k1 - fb.k0) / 16) : rch);
      for (int rb = 0; rb < 4; ++rb) run_band(ring[rb], nch_ring);
      HIPOK(hipEventRecord(ev_ring, st));
      RANGE("core_launch");
      run_band(core, 1);
      HIPOK(hipEventRecord(ev_core, st));
      RANGE_END();
      hipStream_t s2 = (hipStream_t)G->s2;
      static const int serial = getenv("SIGR_OVERLAP_SERIAL") != NULL;   /* debug: no concurrency */
      if (serial) HIPOK(hipStreamSynchronize(st));
      HIPOK(hipStreamWaitEvent(s2, ev_ring, 0));
      static const int split_only = getenv("SIGR_SPLIT_ONLY") != NULL;   /* debug: split bands, no early exchange */
      if (split_only) {
        HIPOK(hipStreamSynchronize(st));
      } else {
        const double t_ex0 = wall();
        RANGE("exch_overlapped");
        if (exchange_on(G, &gg, kp, s2)) return 1;
        RANGE_END();
        ov_exch += wall() - t_ex0;
        ov_pending = 1;
        *exchanged = 1;
      }
    } else {
      run_band(fb, 1);
    }
  }
  HIPOK(hipEventRecord(ev1, st));
  gs_launch += wall() - t_enter;
  HIPOK(hipStreamSynchronize(st));
  { float ms = 0; HIPOK(hipEventElapsedTime(&ms, ev0, ev1)); gs_span += (double)ms * 1e-3; }
  if (ov_pending) {   /* core GPU time, to compare with the exchange */
    float ms = 0; HIPOK(hipEventElapsedTime(&ms, ev_ring, ev_core));
    ov_core += (double)ms * 1e-3;
    ov_pending = 0;
  }
  HIPOK(hipGetLastError());
  return 0;
}

extern "C" int gpu_breakdown(GpuState *G, const Grid *g, const Config *c, long kp,
                             long k0, long k1, real gam, real h, int reps, double out[6]) {
  const Grid gg = *g;
  const real alpha = (real)(c->acoef * (double)h * (double)h), ih2 = (real)1 / (h * h);
  const int zper = gg.zslab_wrap;
  hipStream_t st = (hipStream_t)G->s;
  Band bd = { k0, k1, gg.iy0, gg.iy0 + gg.nyi, gg.ix0, gg.ix0 + gg.nxi };
  hipEvent_t e0, e1;
  HIPOK(hipEventCreate(&e0)); HIPOK(hipEventCreate(&e1));
  for (int pass = 0; pass < 6; ++pass)
    for (int timed = 0; timed < 2; ++timed) {       /* one untimed rep warms the cache */
      if (timed) HIPOK(hipEventRecord(e0, st));
      for (int r = 0; r < reps; ++r)
        switch (pass) {
        case 0: if (xflux_shared()) hipLaunchKernelGGL(k_flux_x, g3x(bd), dim3(TPB), 0, st, G->div, G->q, G->sig, gg, bd, gam, h, c->recon, 0);
          else hipLaunchKernelGGL(k_flux_x_cell, g3(bd), dim3(TPB), 0, st, G->div, G->q, G->sig, gg, bd, gam, h, c->recon, 0); break;
        case 1: hipLaunchKernelGGL(k_flux_y, gik(bd), dim3(TPB), 0, st, G->div, G->q, G->sig, gg, bd, gam, h, c->recon); break;
        case 2: hipLaunchKernelGGL(k_flux_z, gij(bd), dim3(TPB), 0, st, G->div, G->q, G->sig, gg, kp, bd, 1, gam, h, c->recon); break;
        case 3: hipLaunchKernelGGL(k_src, g3(bd), dim3(TPB), 0, st, G->b, G->q, gg, kp, zper, bd, alpha, h); break;
        case 4: hipLaunchKernelGGL(k_jac, g3(bd), dim3(TPB), 0, st, G->signew, G->sig, G->b, G->q, gg, kp, zper, bd, alpha, ih2); break;
        default: hipLaunchKernelGGL(k_comb, g3(bd), dim3(TPB), 0, st, G->scratch, G->q, G->q, G->div, gg, bd, (real)1, (real)0, (real)1e-4);
        }
      if (timed) {
        float ms;
        HIPOK(hipEventRecord(e1, st)); HIPOK(hipEventSynchronize(e1));
        HIPOK(hipEventElapsedTime(&ms, e0, e1));
        out[pass] = ms * 1e-3 / (double)reps;
      } else HIPOK(hipStreamSynchronize(st));
    }
  HIPOK(hipEventDestroy(e0)); HIPOK(hipEventDestroy(e1));
  return 0;
}

/* ---- memory --------------------------------------------------------------------------- */

/* The six large state buffers. SIGR_GPU_MEM picks where they live: hip (hipMalloc, default), huge2m/huge1g (hugetlb
 * pages), thp (MADV_HUGEPAGE), or file (a mapped file, paged by the kernel). Our own mappings are bound to the rank's
 * NUMA node, first-touched there, and registered with the GPU as coarse-grained. */
#include <sys/mman.h>
#include <fcntl.h>
#include <unistd.h>
#include <numaif.h>
#include "numamem.h"
#ifndef MAP_HUGE_SHIFT
#define MAP_HUGE_SHIFT 26
#endif
enum { MEM_HIP = 0, MEM_THP = 1, MEM_HUGE2M = 2, MEM_HUGE1G = 3, MEM_FILE = 4 };
static int mem_mode(void) {
  const char *e = getenv("SIGR_GPU_MEM");
  if (!e || !strcmp(e, "hip")) return MEM_HIP;
  if (!strcmp(e, "thp")) return MEM_THP;
  if (!strcmp(e, "huge2m")) return MEM_HUGE2M;
  if (!strcmp(e, "huge1g")) return MEM_HUGE1G;
  if (!strcmp(e, "file")) return MEM_FILE;
  fprintf(stderr, "gpu: SIGR_GPU_MEM=%s unknown (hip | thp | huge2m | huge1g | file); using hip\n", e);
  return MEM_HIP;
}
typedef struct { void *dev, *host; size_t len; int mode; } BigAlloc;
static BigAlloc big_tab[64];
static int big_last = MEM_HIP;
extern "C" int gpu_mem_last_mode(void) { return big_last; }
extern "C" long gpu_mem_pool_free(long page) {
  char path[128]; snprintf(path, sizeof path, "/sys/kernel/mm/hugepages/hugepages-%ldkB/free_hugepages", page >> 10);
  FILE *f = fopen(path, "r"); long n = 0;
  if (f) { if (fscanf(f, "%ld", &n) != 1) n = 0; fclose(f); }
  return n * page;
}
static int big_alloc(void **out, size_t n) {
  const int m = mem_mode();
  big_last = m;
  if (m == MEM_HIP) return hipMalloc(out, n) != hipSuccess;
  if (m == MEM_FILE) {   /* shared mapping of a file in SIGR_GPU_MEM_DIR, reached through page faults (HSA_XNACK=1) */
    static int seq = 0; char path[512]; const char *dir = getenv("SIGR_GPU_MEM_DIR");
    snprintf(path, sizeof path, "%s/sigr_mem.%d.%d", dir ? dir : ".", (int)getpid(), seq++);
    const int fd = open(path, O_RDWR | O_CREAT | O_TRUNC, 0600);
    if (fd < 0 || ftruncate(fd, (off_t)n)) { perror("gpu: file-backed state"); if (fd >= 0) close(fd); return 1; }
    void *p = mmap(NULL, n, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0); close(fd); unlink(path);
    if (p == MAP_FAILED) { perror("gpu: mmap of the file-backed state"); return 1; }
    for (int i = 0; i < 64; ++i) if (!big_tab[i].host) { big_tab[i] = (BigAlloc) { p, p, n, m }; break; }
    *out = p;
    return 0;
  }
  const size_t pg = m == MEM_HUGE1G ? (1UL << 30) : (2UL << 20), len = (n + pg - 1) / pg * pg;
  int fl = MAP_PRIVATE | MAP_ANONYMOUS;
  if (m == MEM_HUGE2M) fl |= MAP_HUGETLB | (21 << MAP_HUGE_SHIFT);
  if (m == MEM_HUGE1G) fl |= MAP_HUGETLB | (30 << MAP_HUGE_SHIFT);
  void *p = mmap(NULL, len, PROT_READ | PROT_WRITE, fl, -1, 0);
  if (p == MAP_FAILED) { perror("gpu: mmap of the state"); return 1; }
  if (m == MEM_THP) madvise(p, len, MADV_HUGEPAGE);
  const int nd = numa_local_node();
  unsigned long mask[4] = { 0, 0, 0, 0 }; mask[nd / 64] = 1UL << (nd % 64);
  if (mbind(p, len, MPOL_BIND, mask, 256, 0)) perror("gpu: mbind");
  memset(p, 0, len);                                    /* first touch on this socket */
  if (hipHostRegister(p, len, hipHostRegisterMapped | hipExtHostRegisterCoarseGrained) != hipSuccess) {
    fprintf(stderr, "gpu: hipHostRegister of %zu B failed\n", len); munmap(p, len); return 1;
  }
  void *d = NULL;
  if (hipHostGetDevicePointer(&d, p, 0) != hipSuccess || !d) d = p;
  for (int i = 0; i < 64; ++i) if (!big_tab[i].host) { big_tab[i] = (BigAlloc) { d, p, len, m }; break; }
  *out = d;
  return 0;
}
static void big_free(void *d) {
  if (!d) return;
  for (int i = 0; i < 64; ++i)
    if (big_tab[i].host && big_tab[i].dev == d) {
      if (big_tab[i].mode != MEM_FILE) (void)hipHostUnregister(big_tab[i].host);
      munmap(big_tab[i].host, big_tab[i].len);
      memset(&big_tab[i], 0, sizeof big_tab[i]); return;
    }
  (void)hipFree(d);
}


extern "C" int gpu_alloc(GpuState *G, const Grid *g, long kp) {
  memset(G, 0, sizeof *G);
  G->nc = (size_t)kp * (size_t)g->ay * (size_t)g->ax;
  G->nq = G->nc * NV;
  G->pc = (size_t)g->ay * (size_t)g->ax;
  hipStream_t st;
  HIPOK(hipStreamCreate(&st));
  G->s = (void *)st;
  int lo = 0, hi = 0; HIPOK(hipDeviceGetStreamPriorityRange(&lo, &hi));
  hipStream_t st2;
  HIPOK(hipStreamCreateWithPriority(&st2, hipStreamNonBlocking, hi));   /* high priority for the exchange */
  G->s2 = (void *)st2;
  real **q3[3] = { &G->q, &G->scratch, &G->div }, **c3[3] = { &G->sig, &G->signew, &G->b };
  for (int i = 0; i < 3; ++i)
    if (big_alloc((void **)q3[i], G->nq * sizeof(real)) ||
        big_alloc((void **)c3[i], G->nc * sizeof(real))) {
      fprintf(stderr, "gpu_alloc: out of memory\n");
      return 1;
    }
  /* face buffers allocated up front: allocating mid-run would synchronize the device */
  size_t need = 0;
  for (int axis = 0; axis < 2; ++axis) {
    const size_t one = (size_t)face_len(*g, axis);
    const size_t n = 2 * (2 * one * (size_t)kp * NV + 2 * one * (size_t)kp);
    if (n > need) need = n;
  }
  G->face_cap = need;
  if (hipMalloc(&G->face_d, need * sizeof(real)) != hipSuccess ||
      hipHostMalloc(&G->face_h, need * sizeof(real), hipHostMallocDefault) != hipSuccess) {
    fprintf(stderr, "gpu_alloc: face buffers\n");
    return 1;
  }
  return 0;
}

extern "C" void gpu_free(GpuState *G) {
  (void)hipFree(G->face_d); (void)hipHostFree(G->face_h);
  big_free(G->q); big_free(G->scratch); big_free(G->div);
  big_free(G->sig); big_free(G->signew); big_free(G->b);
  (void)hipStreamDestroy((hipStream_t)G->s);
  (void)hipStreamDestroy((hipStream_t)G->s2);
  (void)hipFree(G->stq); (void)hipFree(G->stsig);
  memset(G, 0, sizeof *G);
}

/* pinned host memory for O_DIRECT buffers that are also copy sources, so async copies are asynchronous */
extern "C" void *gpu_host_alloc(size_t n) {
  void *p = NULL;
  return hipHostMalloc(&p, n, hipHostMallocDefault) == hipSuccess ? p : NULL;
}
extern "C" void gpu_host_free(void *p) { if (p) (void)hipHostFree(p); }

extern "C" int gpu_present(void) { int n = 0; return hipGetDeviceCount(&n) == hipSuccess && n > 0; }
extern "C" int gpu_pci_bus(char *buf, int len) { int d = 0; return hipGetDevice(&d) != hipSuccess || hipDeviceGetPCIBusId(buf, len, d) != hipSuccess; }

extern "C" int gpu_put_state(GpuState *G, const real *q)
{ HIPOK(hipMemcpy(G->q, q, G->nq * sizeof(real), hipMemcpyHostToDevice)); return 0; }
extern "C" int gpu_get_state(GpuState *G, real *q)
{ HIPOK(hipMemcpy(q, G->q, G->nq * sizeof(real), hipMemcpyDeviceToHost)); return 0; }

extern "C" int gpu_put_slab(GpuState *G, const real *q, const real *sig) {
  hipStream_t st = (hipStream_t)G->s;
  HIPOK(hipMemcpyAsync(G->q, q, G->nq * sizeof(real), hipMemcpyHostToDevice, st));
  HIPOK(hipMemcpyAsync(G->sig, sig, G->nc * sizeof(real), hipMemcpyHostToDevice, st));
  HIPOK(hipStreamSynchronize(st));
  return 0;
}

extern "C" int gpu_sync(GpuState *G) { HIPOK(hipStreamSynchronize((hipStream_t)G->s)); return 0; }

extern "C" int gpu_get_slab(GpuState *G, real *q, real *sig) {
  hipStream_t st = (hipStream_t)G->s;
  HIPOK(hipMemcpyAsync(q, G->q, G->nq * sizeof(real), hipMemcpyDeviceToHost, st));
  HIPOK(hipMemcpyAsync(sig, G->sig, G->nc * sizeof(real), hipMemcpyDeviceToHost, st));
  HIPOK(hipStreamSynchronize(st));
  return 0;
}

extern "C" int gpu_stash_alloc(GpuState *G, long planes) {
  if (hipMalloc((void **)&G->stq, (size_t)planes * NV * G->pc * sizeof(real)) != hipSuccess ||
      hipMalloc((void **)&G->stsig, (size_t)planes * G->pc * sizeof(real)) != hipSuccess) {
    fprintf(stderr, "gpu_stash_alloc: out of memory (%ld planes)\n", planes);
    return 1;
  }
  G->st_planes = planes;
  return 0;
}

extern "C" int gpu_stash_copy(GpuState *G, int to_slab, long k, long s, long n) {
  hipStream_t st = (hipStream_t)G->s;
  const size_t pq = (size_t)NV * G->pc;
  real *sq = G->q + (size_t)k * pq, *ss = G->sig + (size_t)k * G->pc;
  real *tq = G->stq + (size_t)s * pq, *ts = G->stsig + (size_t)s * G->pc;
  HIPOK(hipMemcpyAsync(to_slab ? sq : tq, to_slab ? tq : sq, (size_t)n * pq * sizeof(real), hipMemcpyDeviceToDevice, st));
  HIPOK(hipMemcpyAsync(to_slab ? ss : ts, to_slab ? ts : ss, (size_t)n * G->pc * sizeof(real), hipMemcpyDeviceToDevice, st));
  return 0;
}

/* ---- halo ----------------------------------------------------------------------------- */

/* faces go through packed buffers and bulk copies; x-face runs are too short for strided copies */
static double ph_pack, ph_d2h, ph_mpi, ph_h2d, ph_unpack, ph_bytes, ph_wait;
static double ph_wait_by[8][2];   /* [step in block][axis] */
static int ph_step;
extern "C" void gpu_set_step(int t) { ph_step = t & 7; }
extern "C" void gpu_wait_by(double out[16]) { for (int i = 0; i < 8; ++i) for (int a = 0; a < 2; ++a) out[i * 2 + a] = ph_wait_by[i][a]; }
extern "C" void gpu_exchange_phases(double out[7]) {
  out[6] = ph_wait;
  out[0] = ph_pack; out[1] = ph_d2h; out[2] = ph_mpi; out[3] = ph_h2d; out[4] = ph_unpack; out[5] = ph_bytes;
}

/* planes [k0, k0 + kp) of the slab; the face kernels and sendrecv index planes from the base pointers */
static int exchange_axis(GpuState *G, const Grid *g, long k0, long kp, int axis, hipStream_t st) {
  real *bq = G->q + (size_t)k0 * NV * G->pc, *bs = G->sig + (size_t)k0 * G->pc;
  double t0 = wall();
  const long uq = kp * NV, us = kp;
  const size_t one = (size_t)face_len(*g, axis);
  const size_t nq_f = 2 * one * (size_t)uq, ns_f = 2 * one * (size_t)us;
  const size_t need = 2 * (nq_f + ns_f);                    /* send + recv */
  if (G->face_cap < need) {
    (void)hipFree(G->face_d); (void)hipHostFree(G->face_h);
    G->face_cap = need;
    if (hipMalloc(&G->face_d, need * sizeof(real)) != hipSuccess ||
        hipHostMalloc(&G->face_h, need * sizeof(real), hipHostMallocDefault) != hipSuccess) {
      fprintf(stderr, "gpu: face buffer allocation failed\n");
      return 1;
    }
  }
  real *sq = (real *)G->face_d, *ss = sq + nq_f, *rq = ss + ns_f, *rs = rq + nq_f;

  hipLaunchKernelGGL(k_face_copy, GRID(nq_f), sq, bq, *g, uq, axis, 0);
  hipLaunchKernelGGL(k_face_copy, GRID(ns_f), ss, bs, *g, us, axis, 0);
  HIPOK(hipStreamSynchronize(st));
  ph_pack += wall() - t0; t0 = wall(); ph_bytes += (double)(nq_f + ns_f) * sizeof(real);

  /* SIGR_HALO_BARRIER (diagnostic): barrier first, to separate rank skew from transfer time */
  static const int split = getenv("SIGR_HALO_BARRIER") != NULL;
  if (split && !halo_gpu_aware()) { /* host path: barrier after the D2H */ }
  else if (split) { double tb = wall(); halo_barrier(); const double dw = wall() - tb; ph_wait += dw; ph_wait_by[ph_step][axis] += dw; t0 = wall(); }
  if (halo_gpu_aware()) {
    RANGE("mpi_sendrecv");
    halo_sendrecv_axis(sq, rq, g, kp, NV, axis);
    halo_sendrecv_axis(ss, rs, g, kp, 1, axis);
    RANGE_END();
    ph_mpi += wall() - t0;
  } else {
    real *hs = (real *)G->face_h, *hr = hs + nq_f + ns_f;
    HIPOK(hipMemcpyAsync(hs, sq, (nq_f + ns_f) * sizeof(real), hipMemcpyDeviceToHost, st));
    HIPOK(hipStreamSynchronize(st));
    ph_d2h += wall() - t0; t0 = wall();
    if (split) { halo_barrier(); ph_wait += wall() - t0; t0 = wall(); }
    halo_sendrecv_axis(hs, hr, g, kp, NV, axis);
    halo_sendrecv_axis(hs + nq_f, hr + nq_f, g, kp, 1, axis);
    ph_mpi += wall() - t0; t0 = wall();
    HIPOK(hipMemcpyAsync(rq, hr, (nq_f + ns_f) * sizeof(real), hipMemcpyHostToDevice, st));
    HIPOK(hipStreamSynchronize(st));
    ph_h2d += wall() - t0;
  }
  t0 = wall();
  hipLaunchKernelGGL(k_face_copy, GRID(nq_f), rq, bq, *g, uq, axis, 1);
  hipLaunchKernelGGL(k_face_copy, GRID(ns_f), rs, bs, *g, us, axis, 1);
  HIPOK(hipStreamSynchronize(st));
  ph_unpack += wall() - t0;
  return 0;
}

static int exchange_on(GpuState *G, const Grid *g, long kp, hipStream_t st) {
  for (int axis = 0; axis < 2; ++axis)          /* x before y: y rows carry the x ghosts */
    if (exchange_axis(G, g, 0, kp, axis, st)) return 1;
  return hipStreamSynchronize(st) != hipSuccess;
}

extern "C" int gpu_exchange_faces_range(GpuState *G, const Grid *g, long k0, long kp) {
  hipStream_t st = (hipStream_t)G->s;
  real *bq = G->q + (size_t)k0 * NV * G->pc, *bs = G->sig + (size_t)k0 * G->pc;
  for (int axis = 0; axis < 2; ++axis) {        /* x before y: y rows carry the x ghosts */
    if (g->px * g->py == 1) {
      const long one = face_len(*g, axis);
      hipLaunchKernelGGL(k_wrap_self, GRID(one * kp * NV), bq, *g, kp * NV, axis);
      hipLaunchKernelGGL(k_wrap_self, GRID(one * kp), bs, *g, kp, axis);
    } else if (exchange_axis(G, g, k0, kp, axis, st)) return 1;
  }
  return hipStreamSynchronize(st) != hipSuccess;
}

extern "C" int gpu_exchange_faces(GpuState *G, const Grid *g, long kp) { return gpu_exchange_faces_range(G, g, 0, kp); }

extern "C" void gpu_profile(int on) {
#ifdef SIGR_ROCTX
  if (on) roctxProfilerResume(0);
  else roctxProfilerPause(0);
#else
  (void)on;
#endif
}
