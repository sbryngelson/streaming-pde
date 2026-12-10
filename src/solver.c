/* Host solver: flux and Sigma loops over kernels.h, the SSP-RK3 slab step, initial conditions and flow statistics. */
#include "solver.h"
#include "kernels.h"
#include <stdlib.h>
#include <string.h>

/* ---- flux ---- */

void visc_divergence(real *div, const real *q, const Grid *g, long kp, Band bd, real gam, real h, real mu, real kap) {
  const Grid gg = *g;
  for (long k = bd.k0; k < bd.k1; ++k)
    SIGR_FOR_BAND(bd, j, i) k_visc_at(div, q, gg, kp, k, j, i, gam, h, mu, kap);
}

/* Viscous terms are added between the y and z fluxes, the device's order, so host and device agree bitwise. */
void flux_divergence_visc(real *div, const real *q, const real *sig, const Grid *g, long kp,
                          Band bd, real gam, real h, Recon recon, real mu, real kap) {
  const Grid gg = *g;
  for (long k = bd.k0; k < bd.k1; ++k) {
    SIGR_FOR_BAND(bd, j, i) flux_cell_x(div, q, sig, gg, k, j, i, gam, h, recon);
    for (long i = bd.i0; i < bd.i1; ++i)
      flux_line_y(div, q, sig, gg, k, bd.j0, bd.j1, i, gam, h, recon);
  }
  if (mu > 0) visc_divergence(div, q, g, kp, bd, gam, h, mu, kap);
  SIGR_FOR_BAND(bd, j, i) flux_line_z(div, q, sig, gg, kp, bd.k0, bd.k1, j, i, gam, h, recon);
}

void flux_divergence(real *div, const real *q, const real *sig, const Grid *g, long kp,
                     Band bd, real gam, real h, Recon recon) {
  flux_divergence_visc(div, q, sig, g, kp, bd, gam, h, recon, (real)0, (real)0);
}

/* ---- Sigma ---- */

static int sigma_zper;
void sigma_set_zper(int on) { sigma_zper = on; }

void sigma_source(real *b, const real *q, const Grid *g, long kp, Band bd, real alpha, real h) {
  const Grid gg = *g;
  for (long k = bd.k0; k < bd.k1; ++k)
    SIGR_FOR_BAND(bd, j, i)
    b[KSI(gg, k, j, i)] = k_sigma_source_at(q, gg, kp, sigma_zper, k, j, i, alpha, h);
}

void sigma_apply(real *as, const real *sig, const real *q, const Grid *g, long kp,
                 Band bd, real alpha, real h) {
  const Grid gg = *g;
  const real ih2 = (real)1 / (h * h);
  for (long k = bd.k0; k < bd.k1; ++k)
    SIGR_FOR_BAND(bd, j, i) {
    const real sc = sig[KSI(gg, k, j, i)];
    as[KSI(gg, k, j, i)] =
      k_sigma_apply_at(sig, q, gg, kp, sigma_zper, k, j, i, sc, alpha, ih2);
  }
}

void sigma_seed_local(real *sig, const real *b, const real *q, const Grid *g, long kp, Band bd) {
  const Grid gg = *g;
  for (long k = bd.k0; k < bd.k1; ++k)
    SIGR_FOR_BAND(bd, j, i) {
    const size_t o = KSI(gg, k, j, i);
    sig[o] = b[o] * k_rho_at(q, gg, kp, sigma_zper, k, j, i);
  }
}

void sigma_jacobi(real *sig, real *work, const real *b, const real *q, const Grid *g, long kp,
                  Band bd, int nsweeps, real alpha, real h) {
  const Grid gg = *g;
  const real ih2 = (real)1 / (h * h);
  const size_t nc = (size_t)kp * (size_t)gg.ay * (size_t)gg.ax;
  for (int it = 0; it < nsweeps; ++it) {
    memcpy(work, sig, nc * sizeof *sig);
    for (long k = bd.k0; k < bd.k1; ++k)
      SIGR_FOR_BAND(bd, j, i)
      work[KSI(gg, k, j, i)] =
        k_sigma_jacobi_at(sig, b, q, gg, kp, sigma_zper, k, j, i, alpha, ih2);
    memcpy(sig, work, nc * sizeof *sig);
  }
}

double sigma_residual(const real *sig, const real *b, const real *q, const Grid *g, long kp,
                      Band bd, real alpha, real h) {
  const Grid gg = *g;
  const real ih2 = (real)1 / (h * h);
  long double acc = 0;
  for (long k = bd.k0; k < bd.k1; ++k)
    SIGR_FOR_BAND(bd, j, i) {
    const real sc = sig[KSI(gg, k, j, i)];
    const long double d =
      (long double)k_sigma_apply_at(sig, q, gg, kp, sigma_zper, k, j, i, sc, alpha, ih2)
      - (long double)b[KSI(gg, k, j, i)];
    acc += d * d;
  }
  return (double)sqrtl(acc);
}

/* ---- step ---- */

static Pool ic_pool;       /* shared by the IC fill and the wave-speed scan */
static int ic_pool_n;

typedef struct WaveJob { const real *q; const Grid *g; long k0, k1; real gam; real smax[64]; } WaveJob;

static double scan_visc_K;
static int scan_sum;
void step_scan_visc(double K) { scan_visc_K = K; }
void step_scan_sum(int on) { scan_sum = on; }
double step_scan_K(const Config *c, double h, double gam) {
  const double pr = c->pr > 0 ? c->pr : 0.71, D = gam / pr > 4.0 / 3.0 ? gam / pr : 4.0 / 3.0;
  return c->mu > 0 ? (c->cfl / c->cfl_visc) * D * c->mu / h : 0.0;
}

static int wave_shard(void *arg, int tid, int nt) {
  WaveJob *a = (WaveJob *)arg;
  const Grid *g = a->g;
  const size_t sv = (size_t)g->ay * (size_t)g->ax;
  real smax = 0;
  for (long k = a->k0 + tid; k < a->k1; k += nt)
    SIGR_FOR_INTERIOR(*g, j, i) {
    const size_t o = (size_t)k * NV * sv + (size_t)j * (size_t)g->ax + (size_t)i;
    real qq[NV], pr[NV];
    for (int v = 0; v < NV; ++v) qq[v] = a->q[o + (size_t)v * sv];
    prim_from_cons(qq, a->gam, pr);
    const real cs = (real)SIGR_SQRT(a->gam * pr[4] / pr[0]);
    if (scan_sum) {
      const real sp = (real)SIGR_FABS(pr[1]) + (real)SIGR_FABS(pr[2]) + (real)SIGR_FABS(pr[3]) + (real)3 * cs + (real)scan_visc_K / pr[0];
      if (sp > smax) smax = sp;
    } else for (int d = 1; d <= 3; ++d) {
        const real sp = (real)SIGR_FABS(pr[d]) + cs + (real)scan_visc_K / pr[0];
        if (sp > smax) smax = sp;
      }
  }
  a->smax[tid < 64 ? tid : 63] = smax;
  return 0;
}

/* Planes are dealt round-robin to the ic_threads pool. */
real step_wave_max(const real *q, const Grid *g, long k0, long k1, real gam) {
#ifdef SIGR_WAVE
  (void)q; (void)g; (void)k0; (void)k1; (void)gam; return 0;   /* fixed --dt */
#endif
  WaveJob a = { q, g, k0, k1, gam, { 0 } };
  int nt = 1;
  if (ic_pool_n > 1 && k1 - k0 > 1) { nt = ic_pool_n < 64 ? ic_pool_n : 64; (void)pool_run(&ic_pool, wave_shard, &a); }
  else (void)wave_shard(&a, 0, 1);
  real smax = 0;
  for (int t = 0; t < nt; ++t) if (a.smax[t] > smax) smax = a.smax[t];
  return smax;
}

/* Separate from the scan so a streamed run can take the max over all blocks */
real step_dt_from_wave(real smax, real h, real cfl) { return smax > 0 ? cfl * h / smax : (real)0; }

real step_cfl_dt(const real *q, const Grid *g, long k0, long k1, real gam, real h, real cfl) {
  return step_dt_from_wave(step_wave_max(q, g, k0, k1, gam), h, cfl);
}

static void combine(real *out, const real *qa, const real *qb, const real *div, const Grid *g,
                    Band bd, real ca, real cb, real cdt) {
  const Grid gg = *g;
  for (long k = bd.k0; k < bd.k1; ++k)
    for (int v = 0; v < NV; ++v)
      SIGR_FOR_BAND(bd, j, i) k_combine_at(out, qa, qb, div, gg, k, v, j, i, ca, cb, cdt);
#ifdef SIGR_POSFIX
  for (long k = bd.k0; k < bd.k1; ++k)
    SIGR_FOR_BAND(bd, j, i) cell_floor(out, (size_t)k * NV * ((size_t)gg.ay * (size_t)gg.ax) + (size_t)j * (size_t)gg.ax + (size_t)i, (size_t)gg.ay * (size_t)gg.ax,
                                       (real)1.4);
#endif
}

#define CLAMP(x, hi) ((x) < 0 ? 0 : ((x) > (hi) ? (hi) : (x)))

void step_slab(real *q, real *scratch, real *div, real *sig, real *signew, real *b,
               const Grid *g, const Config *c, long kp, long k0, long k1,
               real gam, real h, real dt, int njac) {
  const real alpha = (real)(c->acoef * (double)h * (double)h);
  const long R = 3;     /* reconstruction radius per RK stage */

  /* Stage s updates a band R*(2-s) wider than [k0,k1) on each side. Sigma needs 3R + njac:
   * each stage reads it at +/-R and each Jacobi sweep loses one cell. */
  /* scratch starts as a copy of q (--slab-trim: only the planes this step reads) */
  long la = 0, lb = kp;
  if (c->slab_trim && k1 > k0) slab_live(g, kp, k0, k1, &la, &lb);
  const size_t pq = (size_t)NV * (size_t)g->ay * (size_t)g->ax, pcs = (size_t)g->ay * (size_t)g->ax;
  memcpy(scratch + (size_t)la * pq, q + (size_t)la * pq, (size_t)(lb - la) * pq * sizeof *q);

  for (int stage = 0; stage < 3; ++stage) {
    const real *src = stage == 0 ? q : scratch;
    const long w = (2 - stage) * R;
    Band fb = { CLAMP(k0 - w, kp), CLAMP(k1 + w, kp),
                CLAMP(g->iy0 - w, g->ay), CLAMP(g->iy0 + g->nyi + w, g->ay),
                CLAMP(g->ix0 - w, g->ax), CLAMP(g->ix0 + g->nxi + w, g->ax)
              };
    if (fb.k1 <= fb.k0) continue;

    if (stage == 0 || !c->sigma_lag) {
      const long sw = 3 * R + njac;
      Band sb = { CLAMP(k0 - sw, kp), CLAMP(k1 + sw, kp),
                  CLAMP(g->iy0 - sw, g->ay), CLAMP(g->iy0 + g->nyi + sw, g->ay),
                  CLAMP(g->ix0 - sw, g->ax), CLAMP(g->ix0 + g->nxi + sw, g->ax)
                };
      /* zero start: Sigma depends only on this step's state */
      if (!c->sigma_warm && !c->sigma_guess)
        memset(sig + (size_t)la * pcs, 0, (size_t)(lb - la) * pcs * sizeof *sig);
      sigma_source(b, src, g, kp, sb, alpha, h);
      if (!c->sigma_warm && c->sigma_guess) sigma_seed_local(sig, b, src, g, kp, sb);
      sigma_jacobi(sig, signew, b, src, g, kp, sb, njac, alpha, h);
    }
    memset(div + (size_t)la * pq, 0, (size_t)(lb - la) * pq * sizeof *div);
    flux_divergence_visc(div, src, sig, g, kp, fb, gam, h, c->recon, (real)c->mu,
                         (real)(c->mu * (double)gam / (((double)gam - 1.0) * (c->pr > 0 ? c->pr : 0.71))));
    /* SSP-RK3 (Shu-Osher); q is overwritten only in the last stage */
    switch (stage) {
    case 0: combine(scratch, q, q, div, g, fb, (real)1, (real)0, dt); break;
    case 1: combine(scratch, scratch, q, div, g, fb, (real)0.25, (real)0.75, (real)0.25 * dt); break;
    default: combine(q, scratch, q, div, g, fb,
                       (real)(2.0 / 3.0), (real)(1.0 / 3.0), (real)(2.0 / 3.0) * dt);
    }
  }
}

/* ---- initial condition ---- */

#define PI_ 3.14159265358979323846
#define TGV_MACH 0.1
#define SOD_SMOOTH_CELLS 4.0   /* tanh width in cells */

double ic_h(const Grid *g) { return 2.0 * PI_ / (double)g->nx; }

/* Blast waves: rho = 1, u = 0, p = BLAST_P inside a sphere of radius BLAST_R * 2pi in each 2pi cube and 1 outside,
 * smoothed by tanh. Each center is offset from its cube's middle by up to 0.6 in a fixed pattern. */
#define BLAST_P 100.0
#define BLAST_R 0.1
#define BLAST_SMOOTH_CELLS 2.0

static void blast_prim(double x, double y, double z, double h, double pb, real pr[NV]) {
  const double L = 2.0 * PI_;
  const double mx = floor(x / L), my = floor(y / L), mz = floor(z / L);
  const double cx = mx * L + PI_ + 0.6 * sin(1.3 * mx + 2.1 * my + 0.7 * mz + 0.4);
  const double cy = my * L + PI_ + 0.6 * sin(0.9 * mx + 1.7 * my + 2.3 * mz + 1.9);
  const double cz = mz * L + PI_ + 0.6 * sin(2.2 * mx + 0.5 * my + 1.1 * mz + 3.0);
  const double r = sqrt((x - cx) * (x - cx) + (y - cy) * (y - cy) + (z - cz) * (z - cz));
  const double s = 0.5 * (1.0 - tanh((r - BLAST_R * L) / (BLAST_SMOOTH_CELLS * h)));
  pr[0] = (real)1;
  pr[1] = pr[2] = pr[3] = 0;
  pr[4] = (real)(1.0 + (pb - 1.0) * s);
}

static void sod_prim(double x, double h, real pr[NV]) {
  const double s = 0.5 * (1.0 + tanh((PI_ - x) / (SOD_SMOOTH_CELLS * h)));
  pr[0] = (real)(0.125 + (1.0 - 0.125) * s);
  pr[1] = pr[2] = pr[3] = 0;
  pr[4] = (real)(0.1 + (1.0 - 0.1) * s);
}

int ic_threads(int n) {
  if (n == ic_pool_n) return 0;
  if (ic_pool_n > 1) pool_stop(&ic_pool);
  ic_pool_n = 0;
  if (n > 1) {
    if (pool_start(&ic_pool, n)) return 1;
    ic_pool_n = n;
  }
  return 0;
}

typedef struct IcJob {
  real *q; const Grid *g; long p0g, k0, k1; real gam;
  const double *sx, *cx, *c2x, *sy, *cy, *c2y;   /* 1-D tables of the separable TGV field */
  double p0, h; int sod, blast;
} IcJob;

static int ic_shard(void *arg, int tid, int nt) {
  const IcJob *a = (const IcJob *)arg;
  const Grid *g = a->g;
  const size_t sv = (size_t)g->ay * (size_t)g->ax;
  real *row = (real *)malloc((size_t)g->nxi * NV * sizeof *row);
  if (!row) return 1;
  for (long k = a->k0 + tid; k < a->k1; k += nt) {
    const double z = (double)(a->p0g + (k - a->k0)) * a->h;
    const double cz = cos(z), c2z = cos(2.0 * z);
    for (long j = g->iy0; j < g->iy0 + g->nyi; ++j) {
      for (long i = g->ix0; i < g->ix0 + g->nxi; ++i) {
        real pr[NV], cv[NV];
        if (a->blast) {
          blast_prim((double)(g->rx * g->nxi + (i - g->ix0)) * a->h, (double)(g->ry * g->nyi + (j - g->iy0)) * a->h, z, a->h, g->blast_p > 0 ? g->blast_p : BLAST_P, pr);
        } else if (a->sod) {
          sod_prim((double)(g->rx * g->nxi + (i - g->ix0)) * a->h, a->h, pr);
        } else {
          pr[0] = (real)1;
          pr[1] = (real)(a->sx[i] * a->cy[j] * cz);
          pr[2] = (real)(-a->cx[i] * a->sy[j] * cz);
          pr[3] = (real)0;
          pr[4] = (real)(a->p0 + (a->c2x[i] + a->c2y[j]) * (c2z + 2.0) / 16.0);
        }
        cons_from_prim(pr, a->gam, cv);
        for (int v = 0; v < NV; ++v) row[(size_t)v * g->nxi + (size_t)(i - g->ix0)] = cv[v];
      }
      /* build a row, then copy each field contiguously */
      const size_t base = (size_t)k * NV * sv + (size_t)j * (size_t)g->ax + (size_t)g->ix0;
      for (int v = 0; v < NV; ++v)
        memcpy(a->q + base + (size_t)v * sv, row + (size_t)v * g->nxi,
               (size_t)g->nxi * sizeof *a->q);
    }
  }
  free(row);
  return 0;
}

#ifdef SIGR_WAVE
/* Wave build: c = 1 + 0.25 sin x sin y + 0.15 sin(z/2); u is a Gaussian pulse exp(-r^2 / 0.09) at the center of
 * each 2pi cube, with both time levels equal (start at rest). */
typedef struct WaveIc {
  real *q, *vel; const Grid *g; long p0g, k0, k1; double h;
  const double *ex, *ey, *sx, *sy;                    /* 1-D tables over ax and ay */
} WaveIc;
static int wave_ic_shard(void *arg, int tid, int nt) {
  const WaveIc *a = (const WaveIc *)arg; const Grid *g = a->g; const size_t sv = (size_t)g->ay * (size_t)g->ax;
  const double L = 2.0 * PI_;
  for (long k = a->k0 + tid; k < a->k1; k += nt) {
    const double z = (double)(a->p0g + (k - a->k0)) * a->h, dz = z - (floor(z / L) * L + PI_);
    const double ez = exp(-dz * dz / 0.09), cz = 0.15 * sin(0.5 * z);
    if (a->q) for (long j = g->iy0; j < g->iy0 + g->nyi; ++j) for (long i = g->ix0; i < g->ix0 + g->nxi; ++i) {
          const real u = (real)(a->ex[i] * a->ey[j] * ez);
          a->q[((size_t)k * NV + 0) * sv + (size_t)j * (size_t)g->ax + (size_t)i] = u;
          a->q[((size_t)k * NV + 1) * sv + (size_t)j * (size_t)g->ax + (size_t)i] = u;
        }
    if (a->vel) for (long j = 0; j < g->ay; ++j) for (long i = 0; i < g->ax; ++i) {
          const double cc = 1.0 + 0.25 * a->sx[i] * a->sy[j] + cz;
          a->vel[(size_t)k * sv + (size_t)j * (size_t)g->ax + (size_t)i] = (real)(cc * cc);
        }
  }
  return 0;
}
static void wave_ic(real *q, real *vel, const Grid *g, long p0g, long k1, long k0) {
  const double h = ic_h(g);
  double *t = (double *)malloc((size_t)(g->ax + g->ay) * 2 * sizeof *t);
  if (!t) return;
  double *ex = t, *sx = ex + g->ax, *ey = sx + g->ax, *sy = ey + g->ay;
  for (long i = 0; i < g->ax; ++i) { const double x = (double)(g->rx * g->nxi + (i - g->ix0)) * h; ex[i] = exp(-(x - PI_) * (x - PI_) / 0.09); sx[i] = sin(x); }
  for (long j = 0; j < g->ay; ++j) { const double y = (double)(g->ry * g->nyi + (j - g->iy0)) * h; ey[j] = exp(-(y - PI_) * (y - PI_) / 0.09); sy[j] = sin(y); }
  WaveIc a = { q, vel, g, p0g, k0, k1, h, ex, ey, sx, sy };
  if (ic_pool_n > 1) (void)pool_run(&ic_pool, wave_ic_shard, &a);
  else (void)wave_ic_shard(&a, 0, 1);
  free(t);
}
void ic_fill_vel(real *vel, const Grid *g, long p0g, long k1, long k0) { wave_ic(NULL, vel, g, p0g, k1, k0); }
void ic_fill(real *q, const Grid *g, long p0g, long k1, long k0, real gam) { (void)gam; wave_ic(q, NULL, g, p0g, k1, k0); }
#else
/* Decaying turbulence (--case turb): rho = 1, p = 1/(gam Mt^2), and a solenoidal velocity that sums modes A_m cos(k_m . x + phi_m)
 * with A_m normal to k_m. |k| is drawn in [0.75, 1.25] nx / turb_lambda in random directions (fixed seed) and rounded to a box
 * wavenumber, so the field is periodic over the whole box. Amplitudes are scaled to an rms velocity of 1. */
typedef struct TurbMode { double kx, ky, kz, ph, a[3]; } TurbMode;
static double turb_rand(unsigned long long *s) { /* splitmix64, in [0, 1) */
  unsigned long long z = (*s += 0x9E3779B97F4A7C15ULL);
  z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL; z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL; z ^= z >> 31;
  return (double)(z >> 11) / 9007199254740992.0;
}
static TurbMode *turb_make(const Grid *g, int *nm) {
  const int M = g->turb_modes > 0 ? g->turb_modes : 128;
  const double k0 = (double)g->nx / (g->turb_lambda > 0 ? g->turb_lambda : 256.0);
  const double fy = (double)g->nx / (double)g->ny, fz = (double)g->nx / (double)g->nz;   /* wavenumber spacing in y and z */
  TurbMode *t = (TurbMode *)malloc((size_t)M * sizeof *t);
  if (!t) return NULL;
  unsigned long long seed = 0x5EEDF10E5ULL;
  double e = 0;
  for (int m = 0; m < M;) {
    const double mu = 2.0 * turb_rand(&seed) - 1.0, az = 2.0 * PI_ * turb_rand(&seed), km = k0 * (0.75 + 0.5 * turb_rand(&seed));
    const double sn = sqrt(1.0 - mu * mu);
    TurbMode *q = &t[m];
    q->kx = floor(km * sn * cos(az) + 0.5);
    q->ky = floor(km * sn * sin(az) / fy + 0.5) * fy;
    q->kz = floor(km * mu / fz + 0.5) * fz;
    q->ph = 2.0 * PI_ * turb_rand(&seed);
    double r[3] = { 2.0 * turb_rand(&seed) - 1.0, 2.0 * turb_rand(&seed) - 1.0, 2.0 * turb_rand(&seed) - 1.0 };
    const double k2 = q->kx * q->kx + q->ky * q->ky + q->kz * q->kz;
    if (k2 <= 0) continue;
    int dup = 0;                                     /* reject repeated +/-k, which would break the rms scaling */
    for (int o = 0; o < m && !dup; ++o) {
      const double sg = t[o].kx * q->kx + t[o].ky * q->ky + t[o].kz * q->kz < 0 ? -1.0 : 1.0;
      dup = fabs(t[o].kx - sg * q->kx) + fabs(t[o].ky - sg * q->ky) + fabs(t[o].kz - sg * q->kz) < 1e-9;
    }
    if (dup) continue;
    const double d = (r[0] * q->kx + r[1] * q->ky + r[2] * q->kz) / k2;
    r[0] -= d * q->kx; r[1] -= d * q->ky; r[2] -= d * q->kz;
    const double n = sqrt(r[0] * r[0] + r[1] * r[1] + r[2] * r[2]);
    if (n < 1e-3) continue;
    for (int c = 0; c < 3; ++c) q->a[c] = r[c] / n;
    e += 0.5; ++m;                                   /* a unit-amplitude cosine has mean square 1/2 */
  }
  const double sc = 1.0 / sqrt(e);
  for (int m = 0; m < M; ++m) for (int c = 0; c < 3; ++c) t[m].a[c] *= sc;
  *nm = M;
  return t;
}
typedef struct TurbJob { real *q; const Grid *g; long p0g, k0, k1; real gam; double p0, h; const TurbMode *t; int nm; const double *cx, *sx, *cy, *sy; } TurbJob;
static int turb_shard(void *arg, int tid, int nt) {
  const TurbJob *a = (const TurbJob *)arg; const Grid *g = a->g; const int M = a->nm;
  const size_t sv = (size_t)g->ay * (size_t)g->ax, nxi = (size_t)g->nxi;
  double *u = (double *)malloc(nxi * 3 * sizeof *u), *cz = (double *)malloc((size_t)M * 2 * sizeof *cz);
  real *row = (real *)malloc(nxi * sizeof *row);
  if (!u || !cz || !row) { free(u); free(cz); free(row); return 1; }
  double *v = u + nxi, *w = v + nxi, *sz = cz + M;
  const real e0 = (real)(a->p0 / ((double)a->gam - 1.0));
  for (long k = a->k0 + tid; k < a->k1; k += nt) {
    const double z = (double)(a->p0g + (k - a->k0)) * a->h;
    for (int m = 0; m < M; ++m) { cz[m] = cos(a->t[m].kz * z + a->t[m].ph); sz[m] = sin(a->t[m].kz * z + a->t[m].ph); }
    for (long j = g->iy0; j < g->iy0 + g->nyi; ++j) {
      memset(u, 0, nxi * 3 * sizeof *u);
      for (int m = 0; m < M; ++m) {
        const double cyz = a->cy[(size_t)m * g->ay + j] * cz[m] - a->sy[(size_t)m * g->ay + j] * sz[m];
        const double syz = a->sy[(size_t)m * g->ay + j] * cz[m] + a->cy[(size_t)m * g->ay + j] * sz[m];
        const double *cx = a->cx + (size_t)m * g->ax + g->ix0, *sx = a->sx + (size_t)m * g->ax + g->ix0;
        const double ax = a->t[m].a[0], ay = a->t[m].a[1], az = a->t[m].a[2];
        for (size_t i = 0; i < nxi; ++i) {
          const double c = cx[i] * cyz - sx[i] * syz;   /* cos(kx x + ky y + kz z + phi) */
          u[i] += ax * c; v[i] += ay * c; w[i] += az * c;
        }
      }
      const size_t base = (size_t)k * NV * sv + (size_t)j * (size_t)g->ax + (size_t)g->ix0;
      for (size_t i = 0; i < nxi; ++i) row[i] = (real)1;
      memcpy(a->q + base, row, nxi * sizeof *row);
      for (size_t i = 0; i < nxi; ++i) row[i] = (real)u[i];
      memcpy(a->q + base + sv, row, nxi * sizeof *row);
      for (size_t i = 0; i < nxi; ++i) row[i] = (real)v[i];
      memcpy(a->q + base + 2 * sv, row, nxi * sizeof *row);
      for (size_t i = 0; i < nxi; ++i) row[i] = (real)w[i];
      memcpy(a->q + base + 3 * sv, row, nxi * sizeof *row);
      for (size_t i = 0; i < nxi; ++i) row[i] = e0 + (real)(0.5 * (u[i] * u[i] + v[i] * v[i] + w[i] * w[i]));
      memcpy(a->q + base + 4 * sv, row, nxi * sizeof *row);
    }
  }
  free(u); free(cz); free(row);
  return 0;
}
static void turb_ic(real *q, const Grid *g, long p0g, long k1, long k0, real gam) {
  int M = 0;
  TurbMode *t = turb_make(g, &M);
  if (!t) return;
  const double h = ic_h(g);
  double *tab = (double *)malloc((size_t)M * 2 * (size_t)(g->ax + g->ay) * sizeof *tab);
  if (!tab) { free(t); return; }
  double *cx = tab, *sx = cx + (size_t)M * g->ax, *cy = sx + (size_t)M * g->ax, *sy = cy + (size_t)M * g->ay;
  for (int m = 0; m < M; ++m) {
    for (long i = 0; i < g->ax; ++i) { const double x = (double)(g->rx * g->nxi + (i - g->ix0)) * h; cx[(size_t)m * g->ax + i] = cos(t[m].kx * x); sx[(size_t)m * g->ax + i] = sin(t[m].kx * x); }
    for (long j = 0; j < g->ay; ++j) { const double y = (double)(g->ry * g->nyi + (j - g->iy0)) * h; cy[(size_t)m * g->ay + j] = cos(t[m].ky * y); sy[(size_t)m * g->ay + j] = sin(t[m].ky * y); }
  }
  const double mt = g->mach > 0 ? g->mach : TGV_MACH;
  TurbJob a = { q, g, p0g, k0, k1, gam, 1.0 / ((double)gam * mt * mt), h, t, M, cx, sx, cy, sy };
  if (ic_pool_n > 1) (void)pool_run(&ic_pool, turb_shard, &a);
  else (void)turb_shard(&a, 0, 1);
  free(tab); free(t);
}

/* ---- flow statistics ---- */
void flow_stats_zero(FlowStats *f) { memset(f, 0, sizeof *f); for (int i = 0; i < 6; ++i) f->mx[i] = -1e300; f->bad[0] = f->bad[1] = f->bad[2] = -1; }
static void flow_stats_add(FlowStats *f, const FlowStats *o) {
  for (int i = 0; i < FS_NS; ++i) f->s[i] += o->s[i];
  for (int i = 0; i < 6; ++i) if (o->mx[i] > f->mx[i]) f->mx[i] = o->mx[i];
  if (f->bad[0] < 0 && o->bad[0] >= 0) for (int i = 0; i < 3; ++i) f->bad[i] = o->bad[i];
  for (int i = 0; i < FS_NB; ++i) { f->hd[i] += o->hd[i]; f->hr[i] += o->hr[i]; f->hm[i] += o->hm[i]; }
}
static inline int fs_bin(double x, double lo, double hi) {
  const double b = (x - lo) / (hi - lo) * FS_NB;
  return !(b >= 0) ? 0 : (b >= FS_NB ? FS_NB - 1 : (int)b);   /* NaN goes to bin 0 */
}
typedef struct StatJob { const real *q; const Grid *g; long k0, k1; real gam; double h, dscale; FlowStats *f; int nf; float *cw, *cn; } StatJob;
static int stat_shard(void *arg, int tid, int nt) {
  StatJob *a = (StatJob *)arg; const Grid *g = a->g; FlowStats *f = &a->f[tid < a->nf ? tid : a->nf - 1];
  const long sv = g->ay * g->ax, sk = NV * sv, sj = g->ax;   /* signed: neighbors are at negative offsets */
  const double i2h = 0.5 / a->h, gam = (double)a->gam;
  for (long k = a->k0 + tid; k < a->k1; k += nt)
    for (long j = g->iy0 + 1; j < g->iy0 + g->nyi - 1; ++j) {
      const real *r = a->q + k * sk + j * sj;   /* field v is at r + v * sv */
      for (long i = g->ix0 + 1; i < g->ix0 + g->nxi - 1; ++i) {
#define VEL(o, c) ((double)r[(o) + (c) * sv] / (double)r[(o)])
        const long o = i;
        const double rho = r[o], u = VEL(o, 1), v = VEL(o, 2), w = VEL(o, 3), E = r[o + 4 * sv];
        const double u2 = u * u + v * v + w * w, p = (gam - 1.0) * (E - 0.5 * rho * u2), c = sqrt(gam * p / rho);
        const double ux = (VEL(o + 1, 1) - VEL(o - 1, 1)) * i2h, vx = (VEL(o + 1, 2) - VEL(o - 1, 2)) * i2h, wx = (VEL(o + 1, 3) - VEL(o - 1, 3)) * i2h;
        const double uy = (VEL(o + sj, 1) - VEL(o - sj, 1)) * i2h, vy = (VEL(o + sj, 2) - VEL(o - sj, 2)) * i2h, wy = (VEL(o + sj, 3) - VEL(o - sj, 3)) * i2h;
        const double uz = (VEL(o + sk, 1) - VEL(o - sk, 1)) * i2h, vz = (VEL(o + sk, 2) - VEL(o - sk, 2)) * i2h, wz = (VEL(o + sk, 3) - VEL(o - sk, 3)) * i2h;
#undef VEL
        if (!(rho > 0 && p > 0 && u2 < 1e30 && ux + vy + wz + uy + uz + vx + vz + wx + wy < 1e30 && ux + vy + wz + uy + uz + vx + vz + wx + wy > -1e30)) { f->s[FS_BAD] += 1; if (f->bad[0] < 0) { f->bad[0] = k; f->bad[1] = j; f->bad[2] = i; } continue; }
        const double th = ux + vy + wz, w2 = (wy - vz) * (wy - vz) + (uz - wx) * (uz - wx) + (vx - uy) * (vx - uy), ml = sqrt(u2) / c;
        double *s = f->s;
        s[FS_N] += 1; s[FS_RHO] += rho; s[FS_RHO2] += rho * rho; s[FS_KE] += 0.5 * rho * u2; s[FS_U2] += u2; s[FS_P] += p; s[FS_P2] += p * p;
        s[FS_C] += c; s[FS_TH] += th; s[FS_TH2] += th * th; s[FS_TH3] += th * th * th; s[FS_TH4] += th * th * th * th; s[FS_W2] += w2;
        if (a->cw) {   /* each plane belongs to one thread, so no race */
          const size_t cb = (size_t)(k - a->k0) * (size_t)((g->nyi >> 3) * (g->nxi >> 3)) + (size_t)((j - g->iy0) >> 3) * (size_t)(g->nxi >> 3) + (size_t)((
              i - g->ix0) >> 3);
          a->cw[cb] += (float)w2; a->cn[cb] += 1;
        }
        if (rho < 1.01e-3 || p < 1.01e-4) s[FS_FLOOR] += 1;
        s[FS_M2] += ml * ml; s[FS_PTH] += p * th; s[FS_E] += E; s[FS_MX] += rho * u; s[FS_MY] += rho * v;
        if (rho > f->mx[0]) f->mx[0] = rho;
        if (-rho > f->mx[1]) f->mx[1] = -rho;
        if (p > f->mx[2]) f->mx[2] = p;
        if (-p > f->mx[3]) f->mx[3] = -p;
        if (-th > f->mx[4]) f->mx[4] = -th;
        if (ml > f->mx[5]) f->mx[5] = ml;
        f->hd[fs_bin(th / a->dscale, -40.0, 20.0)] += 1;
        f->hr[fs_bin(rho > 0 ? log10(rho) : -99.0, -2.0, 2.0)] += 1;
        f->hm[fs_bin(ml, 0.0, 5.0)] += 1;
      }
    }
  return 0;
}
void flow_stats_slab(const real *q, const Grid *g, long k0, long k1, real gam, real h, double dscale, FlowStats *f) { flow_stats_slab_coarse(q, g, k0, k1, gam, h, dscale, f, NULL, NULL); }
void flow_stats_slab_coarse(const real *q, const Grid *g, long k0, long k1, real gam, real h, double dscale, FlowStats *f, float *cw, float *cn) {
  const int nt = ic_pool_n > 1 ? ic_pool_n : 1;
  FlowStats *t = (FlowStats *)malloc((size_t)nt * sizeof *t);
  if (!t) return;
  for (int i = 0; i < nt; ++i) flow_stats_zero(&t[i]);
  StatJob a = { q, g, k0, k1, gam, (double)h, dscale, t, nt, cw, cn };
  if (nt > 1) (void)pool_run(&ic_pool, stat_shard, &a);
  else (void)stat_shard(&a, 0, 1);
  for (int i = 0; i < nt; ++i) flow_stats_add(f, &t[i]);
  free(t);
}
void flow_stats_reduce(FlowStats *f) {
  par_sum(f->s, FS_NS); par_max_d(f->mx, 6);
  par_sum(f->hd, FS_NB); par_sum(f->hr, FS_NB); par_sum(f->hm, FS_NB);
}

void ic_fill(real *q, const Grid *g, long p0g, long k1, long k0, real gam) {
  if (g->icase_turb) { turb_ic(q, g, p0g, k1, k0, gam); return; }
  const double h = ic_h(g);
  double *sx = (double *)malloc((size_t)g->ax * 3 * sizeof *sx);
  double *sy = (double *)malloc((size_t)g->ay * 3 * sizeof *sy);
  if (!sx || !sy) { free(sx); free(sy); return; }
  double *cx = sx + g->ax, *c2x = cx + g->ax, *cy = sy + g->ay, *c2y = cy + g->ay;
  for (long i = 0; i < g->ax; ++i) {
    const double x = (double)(g->rx * g->nxi + (i - g->ix0)) * h;
    sx[i] = sin(x); cx[i] = cos(x); c2x[i] = cos(2.0 * x);
  }
  for (long j = 0; j < g->ay; ++j) {
    const double y = (double)(g->ry * g->nyi + (j - g->iy0)) * h;
    sy[j] = sin(y); cy[j] = cos(y); c2y[j] = cos(2.0 * y);
  }
  IcJob a = { q, g, p0g, k0, k1, gam, sx, cx, c2x, sy, cy, c2y,
              1.0 / ((double)gam * (g->mach > 0 ? g->mach : TGV_MACH) * (g->mach > 0 ? g->mach : TGV_MACH)), h, g->icase_sod != 0, g->icase_blast != 0
            };
  if (ic_pool_n > 1) (void)pool_run(&ic_pool, ic_shard, &a);
  else               (void)ic_shard(&a, 0, 1);
  free(sx); free(sy);
}
#endif
