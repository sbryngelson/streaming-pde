#ifndef SIGR_SOLVER_H
#define SIGR_SOLVER_H
/* Host solver: flux, IGR Sigma, time step, initial condition and flow statistics. */
#include "core.h"
#ifdef __cplusplus
extern "C" {
#endif

/* ---- flux. q, div: [(k*NV+v)*ay+j]*ax+i; sig: (k*ay+j)*ax+i ---- */
void visc_divergence(real *div, const real *q, const Grid *g, long kp, Band bd, real gam, real h, real mu, real kap);
void flux_divergence_visc(real *div, const real *q, const real *sig, const Grid *g, long kp,
                          Band bd, real gam, real h, Recon recon, real mu, real kap);
void flux_divergence(real *div, const real *q, const real *sig, const Grid *g, long kp,
                     Band bd, real gam, real h, Recon recon);

/* ---- Sigma: IGR regularization, solved by local Jacobi sweeps ---- */
void sigma_set_zper(int on);   /* periodic z within a slab */
void sigma_source(real *b, const real *q, const Grid *g, long kp, Band bd, real alpha, real h);
void sigma_apply(real *as, const real *sig, const real *q, const Grid *g, long kp,
                 Band bd, real alpha, real h);
void sigma_jacobi(real *sig, real *work, const real *b, const real *q, const Grid *g, long kp,
                  Band bd, int nsweeps, real alpha, real h);
double sigma_residual(const real *sig, const real *b, const real *q, const Grid *g, long kp,
                      Band bd, real alpha, real h);
void sigma_seed_local(real *sig, const real *b, const real *q, const Grid *g, long kp, Band bd);

/* ---- step: one SSP-RK3 step on planes [k0,k1) of a kp-plane slab. Planes outside [k0,k1) are
 * never written, so temporal blocking can discard the halo. */
void step_slab(real *q, real *scratch, real *div, real *sig, real *signew, real *b,
               const Grid *g, const Config *c, long kp, long k0, long k1,
               real gam, real h, real dt, int njac);
real step_wave_max(const real *q, const Grid *g, long k0, long k1, real gam);
/* Add K / rho to the scanned speed so the time step also meets the viscous limit. K = 0: inviscid. */
void step_scan_visc(double K);
/* on: scanned speed is |u| + |v| + |w| + 3c instead of the per-direction maximum */
void step_scan_sum(int on);
double step_scan_K(const Config *c, double h, double gam);
real step_dt_from_wave(real smax, real h, real cfl);
real step_cfl_dt(const real *q, const Grid *g, long k0, long k1, real gam, real h, real cfl);

/* ---- initial condition: Taylor-Green or smoothed Sod on [0,2pi)^3 ---- */
double ic_h(const Grid *g);
/* Fill the interior of planes [k0,k1); plane p is global plane p0g + (p - k0). */
void ic_fill(real *q, const Grid *g, long p0g, long k1, long k0, real gam);
#ifdef SIGR_WAVE
/* Velocity model c^2 for planes [k0,k1), ghosts included */
void ic_fill_vel(real *vel, const Grid *g, long p0g, long k1, long k0);
#endif
int  ic_threads(int n);        /* 0 or 1: serial */

#ifndef SIGR_WAVE
/* ---- flow statistics over planes [k0,k1), one cell inside the interior in x and y. Planes k0-1 and k1
 * must be in the slab. Cells with nonpositive density or pressure, or such a neighbor, are counted in FS_BAD only. */
#define FS_NB 256
#define FS_NS 20
enum { FS_N, FS_RHO, FS_RHO2, FS_KE, FS_U2, FS_P, FS_P2, FS_C, FS_TH, FS_TH2, FS_TH3, FS_TH4, FS_W2, FS_M2, FS_PTH, FS_E, FS_MX, FS_MY, FS_BAD, FS_FLOOR };
typedef struct FlowStats {
  double s[FS_NS];                  /* sums indexed by the FS_ enum */
  double mx[6];                     /* max of rho, -rho, p, -p, -theta, Mach */
  double hd[FS_NB], hr[FS_NB], hm[FS_NB];   /* histograms: dilatation/dscale in [-40,20), log10(rho) in [-2,2), Mach in [0,5) */
  long bad[3];                      /* location of one bad cell, or -1 */
} FlowStats;
void flow_stats_zero(FlowStats *f);
void flow_stats_slab(const real *q, const Grid *g, long k0, long k1, real gam, real h, double dscale, FlowStats *f);
/* Also per-plane sums of |omega|^2 and cell counts in 8 x 8 blocks, (k1 - k0) x (nyi / 8) x (nxi / 8) each */
void flow_stats_slab_coarse(const real *q, const Grid *g, long k0, long k1, real gam, real h, double dscale, FlowStats *f, float *cw, float *cn);
void flow_stats_reduce(FlowStats *f);   /* across ranks */
#endif

#ifdef __cplusplus
}
#endif
#endif
