#ifndef SIGR_KERNELS_H
#define SIGR_KERNELS_H
/* Per-cell solver arithmetic, shared by the host loops (solver.c) and the GPU kernels (gpu.hip).
 * Layout: state [(k*NV + v)*ay + j]*ax + i, scalar [(k*ay + j)*ax + i]; ax,ay include ghosts. */
#include "core.h"

#define NW (NV + 1)   /* reconstructed set: state + Sigma */

/* ---- primitives ---- */

#define SIGR_INV60 ((real)(1.0 / 60.0))

/* Fifth-order face value from cells -2..+2 (WENO5 optimal linear weights) */
SIGR_HD static inline real lin5(real a, real b, real c, real d, real e) {
  return ((real)2 * a - (real)13 * b + (real)47 * c + (real)27 * d - (real)3 * e) * SIGR_INV60;
}

SIGR_HD static inline void prim_from_cons(const real q[NV], real gam, real pr[NV]) {
  const real ir = (real)1 / q[0];
  pr[0] = q[0];
  pr[1] = q[1] * ir;
  pr[2] = q[2] * ir;
  pr[3] = q[3] * ir;
  pr[4] = (gam - (real)1) *
          (q[4] - (real)0.5 * q[0] * (pr[1] * pr[1] + pr[2] * pr[2] + pr[3] * pr[3]));
}

SIGR_HD static inline void cons_from_prim(const real pr[NV], real gam, real q[NV]) {
  q[0] = pr[0];
  q[1] = pr[0] * pr[1];
  q[2] = pr[0] * pr[2];
  q[3] = pr[0] * pr[3];
  q[4] = pr[4] / (gam - (real)1) +
         (real)0.5 * pr[0] * (pr[1] * pr[1] + pr[2] * pr[2] + pr[3] * pr[3]);
}

/* ---- indexing ---- */

/* z index: wraps when the slab is the whole periodic domain, else clamps. x,y never wrap (ghosts). */
SIGR_HD static inline long zclamp(long kk, long kp, int wrap) {
  /* conditional add, not modulo: 64-bit modulo is slow on the GPU */
  if (wrap) return kk < 0 ? kk + kp : (kk >= kp ? kk - kp : kk);
  return kk < 0 ? 0 : (kk >= kp ? kp - 1 : kk);
}

SIGR_HD static inline size_t KSI(Grid g, long k, long j, long i)
{ return (size_t)(k * g.ay + j) * (size_t)g.ax + (size_t)i; }

/* Elements in one face strip of `axis` (0: x, gx columns x ay rows; 1: y, gx rows x ax cols) */
SIGR_HD static inline long face_len(Grid g, int axis)
{ return g.gx * (axis == 0 ? g.ay : g.ax); }

/* Slab index of element r of a face strip in plane-field u (= k*nf + v). side 0/1 = lo/hi;
 * ghost=1 is the ghost strip, 0 the interior edge strip a neighbour needs. */
SIGR_HD static inline size_t face_at(Grid g, int axis, int side, int ghost, long u, long r) {
  long j, i;
  if (axis == 0) {
    j = r / g.gx;
    const long c0 = side == 0 ? (ghost ? g.ix0 - g.gx : g.ix0)
                    : (ghost ? g.ix0 + g.nxi : g.ix0 + g.nxi - g.gx);
    i = c0 + r % g.gx;
  } else {
    i = r % g.ax;
    const long r0 = side == 0 ? (ghost ? g.iy0 - g.gx : g.iy0)
                    : (ghost ? g.iy0 + g.nyi : g.iy0 + g.nyi - g.gx);
    j = r0 + r / g.ax;
  }
  return ((size_t)u * (size_t)g.ay + (size_t)j) * (size_t)g.ax + (size_t)i;
}

/* ---- flux ---- */

/* Local Lax-Friedrichs flux from face states {rho,u,v,w,p,Sigma}; an = normal velocity index (1,2,3).
 * Pressure is p + Sigma; the wave speed uses max(p, p + Sigma). */
SIGR_HD static inline void llf_face(const real L[NW], const real R[NW], int an, real gam,
                                    real out[NV]) {
  const real igm1 = (real)1 / (gam - (real)1);
  real f[2][NV], U[2][NV], smax = 0;
  for (int s = 0; s < 2; ++s) {
    const real *x = s ? R : L;
    const real irho = (real)1 / x[0];
    const real pb = x[4] + x[5];
    const real un = x[an];
    const real E = x[4] * igm1 +
                   (real)0.5 * x[0] * (x[1] * x[1] + x[2] * x[2] + x[3] * x[3]);
    const real pw = x[4] > pb ? x[4] : pb;
    const real cs = (real)SIGR_SQRT(gam * pw * irho);
    const real sp = (real)SIGR_FABS(un) + cs;
    if (sp > smax) smax = sp;
    f[s][0] = x[0] * un;
    U[s][0] = x[0];
    for (int d = 1; d <= 3; ++d) {
      f[s][d] = x[0] * x[d] * un + (d == an ? pb : (real)0);
      U[s][d] = x[0] * x[d];
    }
    f[s][4] = (E + pb) * un;
    U[s][4] = E;
  }
  for (int v = 0; v < NV; ++v)
    out[v] = (real)0.5 * (f[0][v] + f[1][v]) - (real)0.5 * smax * (U[1][v] - U[0][v]);
}

/* Left and right states at the face between cells 2 and 3 of a six-cell window, as primitives. */
SIGR_HD static inline void faces_from_window(const real w[6][NW], Recon recon, real gam,
    real L[NW], real R[NW]) {
  for (int v = 0; v < NW; ++v) {
    L[v] = lin5(w[0][v], w[1][v], w[2][v], w[3][v], w[4][v]);
    R[v] = lin5(w[5][v], w[4][v], w[3][v], w[2][v], w[1][v]);
  }
  if (recon == RECON_CONS) {
    real tmp[NV];
    prim_from_cons(L, gam, tmp);
    for (int v = 0; v < NV; ++v) L[v] = tmp[v];
    prim_from_cons(R, gam, tmp);
    for (int v = 0; v < NV; ++v) R[v] = tmp[v];
  }
#ifdef SIGR_POSFIX
  /* Positivity fix: where a face density or pressure is below a tenth of its cell's (or NaN),
   * use the cell's state there (first order at that face). */
  for (int s = 0; s < 2; ++s) {
    real c[NW], *x = s ? R : L;
    if (recon == RECON_CONS) prim_from_cons(w[2 + s], gam, c);
    else for (int v = 0; v < NV; ++v) c[v] = w[2 + s][v];
    c[NV] = w[2 + s][NV];
    if (!(x[0] > (real)0.1 * c[0] && x[4] > (real)0.1 * c[4])) for (int v = 0; v < NW; ++v) x[v] = c[v];
  }
#endif
}

SIGR_HD static inline void win_load(real ws[NW], const real *q, const real *sig, Grid g,
                                    long k, long j, long i, Recon recon, real gam) {
  const size_t sv = (size_t)g.ay * (size_t)g.ax;
  const size_t c = (size_t)k * NV * sv + (size_t)j * (size_t)g.ax + (size_t)i;
  real qq[NV];
  for (int v = 0; v < NV; ++v) qq[v] = q[c + (size_t)v * sv];
  if (recon == RECON_PRIM) prim_from_cons(qq, gam, ws);
  else for (int v = 0; v < NV; ++v) ws[v] = qq[v];
  ws[NV] = sig[KSI(g, k, j, i)];
}

SIGR_HD static inline void win_shift(real w[6][NW]) {
  for (int s = 0; s < 5; ++s)
    for (int v = 0; v < NW; ++v) w[s][v] = w[s + 1][v];
}

/* div -= flux difference over the face pair around one cell */
SIGR_HD static inline void div_update(real *div, Grid g, long k, long j, long i,
                                      const real fl[NV], const real fr[NV], real inv_h) {
  const size_t sv = (size_t)g.ay * (size_t)g.ax;
  const size_t cc = (size_t)k * NV * sv + (size_t)j * (size_t)g.ax + (size_t)i;
  for (int v = 0; v < NV; ++v) div[cc + (size_t)v * sv] -= (fr[v] - fl[v]) * inv_h;
}

/* Flux through the face between cells 2 and 3 of a six-cell window */
SIGR_HD static inline void face_flux(const real w[6][NW], Recon recon, int an, real gam, real L[NW], real R[NW], real out[NV]) {
  faces_from_window(w, recon, gam, L, R);
  llf_face(L, R, an, gam, out);
}

/* x flux for one cell from i-3..i+3. Per cell, not a line sweep, so adjacent GPU lanes load
 * adjacent i (coalesced). */
SIGR_HD static inline void flux_cell_x(real *div, const real *q, const real *sig, Grid g,
                                       long k, long j, long i, real gam, real h, Recon recon) {
  const real inv_h = (real)1 / h;
  real w7[7][NW], wl[6][NW], wr[6][NW], L[NW], R[NW], fl[NV], fr[NV];
  for (int s = 0; s < 7; ++s) win_load(w7[s], q, sig, g, k, j, i + s - 3, recon, gam);
  for (int s = 0; s < 6; ++s)
    for (int v = 0; v < NW; ++v) { wl[s][v] = w7[s][v]; wr[s][v] = w7[s + 1][v]; }
  face_flux((const real (*)[NW])wl, recon, 1, gam, L, R, fl);
  face_flux((const real (*)[NW])wr, recon, 1, gam, L, R, fr);
  div_update(div, g, k, j, i, fl, fr, inv_h);
}

/* y flux along line (i,k) over rows [j0,j1): sliding window, each face computed once. */
SIGR_HD static inline void flux_line_y(real *div, const real *q, const real *sig, Grid g,
                                       long k, long j0, long j1, long i,
                                       real gam, real h, Recon recon) {
  const real inv_h = (real)1 / h;
  real w[6][NW], L[NW], R[NW], fl[NV], fr[NV];
  for (int s = 0; s < 6; ++s) win_load(w[s], q, sig, g, k, j0 + (long)s - 3, i, recon, gam);
  face_flux((const real (*)[NW])w, recon, 2, gam, L, R, fl);
  for (long j = j0; j < j1; ++j) {
    win_shift(w);
    win_load(w[5], q, sig, g, k, j + 3, i, recon, gam);
    face_flux((const real (*)[NW])w, recon, 2, gam, L, R, fr);
    div_update(div, g, k, j, i, fl, fr, inv_h);
    for (int v = 0; v < NV; ++v) fl[v] = fr[v];
  }
}

/* z flux along line (i,j) over planes [k0,k1) */
SIGR_HD static inline void flux_line_z(real *div, const real *q, const real *sig, Grid g,
                                       long kp, long k0, long k1, long j, long i,
                                       real gam, real h, Recon recon) {
  const real inv_h = (real)1 / h;
  real w[6][NW], L[NW], R[NW], fl[NV], fr[NV];
  for (int s = 0; s < 6; ++s)
    win_load(w[s], q, sig, g, zclamp(k0 + (long)s - 3, kp, g.zslab_wrap), j, i, recon, gam);
  face_flux((const real (*)[NW])w, recon, 3, gam, L, R, fl);
  for (long k = k0; k < k1; ++k) {
    win_shift(w);
    win_load(w[5], q, sig, g, zclamp(k + 3, kp, g.zslab_wrap), j, i, recon, gam);
    face_flux((const real (*)[NW])w, recon, 3, gam, L, R, fr);
    div_update(div, g, k, j, i, fl, fr, inv_h);
    for (int v = 0; v < NV; ++v) fl[v] = fr[v];
  }
}

/* ---- Sigma: IGR elliptic solve by weighted Jacobi ---- */

SIGR_HD static inline real k_rho_at(const real *q, Grid g, long kp, int zper,
                                    long k, long j, long i) {
  const size_t sv = (size_t)g.ay * (size_t)g.ax;
  return q[(size_t)zclamp(k, kp, zper) * NV * sv + (size_t)j * (size_t)g.ax + (size_t)i];
}

/* Velocity component d from the conserved state */
SIGR_HD static inline real k_vel_at(const real *q, Grid g, long kp, int zper,
                                    long k, long j, long i, int d) {
  const size_t sv = (size_t)g.ay * (size_t)g.ax;
  const size_t o = (size_t)zclamp(k, kp, zper) * NV * sv + (size_t)j * (size_t)g.ax + (size_t)i;
  return q[o + (size_t)d * sv] / q[o];
}

/* Source b = alpha * ((div u)^2 + tr((grad u)^2)), second-order central differences. */
SIGR_HD static inline real k_sigma_source_at(const real *q, Grid g, long kp, int zper,
    long k, long j, long i, real alpha, real h) {
  const real c1 = (real)1 / ((real)2 * h);
  real gr[3][3];
  for (int d = 1; d <= 3; ++d) {
    gr[d - 1][0] = (k_vel_at(q, g, kp, zper, k, j, i + 1, d) -
                    k_vel_at(q, g, kp, zper, k, j, i - 1, d)) * c1;
    gr[d - 1][1] = (k_vel_at(q, g, kp, zper, k, j + 1, i, d) -
                    k_vel_at(q, g, kp, zper, k, j - 1, i, d)) * c1;
    gr[d - 1][2] = (k_vel_at(q, g, kp, zper, k + 1, j, i, d) -
                    k_vel_at(q, g, kp, zper, k - 1, j, i, d)) * c1;
  }
  const real xx = gr[0][0], xy = gr[0][1], xz = gr[0][2];
  const real yx = gr[1][0], yy = gr[1][1], yz = gr[1][2];
  const real zx = gr[2][0], zy = gr[2][1], zz = gr[2][2];
  const real dv = xx + yy + zz;
  return alpha * (dv * dv + xx * xx + yy * yy + zz * zz +
                  (real)2 * (yx * xy + zx * xz + zy * yz));
}

/* Face coefficients 0.5*(1/rho + 1/rho_nbr), order xp,xm,yp,ym,zp,zm; shared by the operator
 * and its Jacobi diagonal. */
SIGR_HD static inline void k_face_coef(const real *q, Grid g, long kp, int zper,
                                       long k, long j, long i, real fc[6], real *out_ir0) {
  const real ir0 = (real)1 / k_rho_at(q, g, kp, zper, k, j, i);
  fc[0] = (real)0.5 * (ir0 + (real)1 / k_rho_at(q, g, kp, zper, k, j, i + 1));
  fc[1] = (real)0.5 * (ir0 + (real)1 / k_rho_at(q, g, kp, zper, k, j, i - 1));
  fc[2] = (real)0.5 * (ir0 + (real)1 / k_rho_at(q, g, kp, zper, k, j + 1, i));
  fc[3] = (real)0.5 * (ir0 + (real)1 / k_rho_at(q, g, kp, zper, k, j - 1, i));
  fc[4] = (real)0.5 * (ir0 + (real)1 / k_rho_at(q, g, kp, zper, k + 1, j, i));
  fc[5] = (real)0.5 * (ir0 + (real)1 / k_rho_at(q, g, kp, zper, k - 1, j, i));
  *out_ir0 = ir0;
}

/* A*Sigma = Sigma/rho - alpha * div((1/rho) grad Sigma) */
SIGR_HD static inline real k_sigma_apply_at(const real *sig, const real *q, Grid g, long kp,
    int zper, long k, long j, long i, real sc,
    real alpha, real ih2) {
  real fc[6], ir0;
  k_face_coef(q, g, kp, zper, k, j, i, fc, &ir0);
  const long kc = zclamp(k, kp, zper);
  const real axp = fc[0] * (sig[KSI(g, kc, j, i + 1)] - sc);
  const real axm = fc[1] * (sc - sig[KSI(g, kc, j, i - 1)]);
  const real ayp = fc[2] * (sig[KSI(g, kc, j + 1, i)] - sc);
  const real aym = fc[3] * (sc - sig[KSI(g, kc, j - 1, i)]);
  const real azp = fc[4] * (sig[KSI(g, zclamp(k + 1, kp, zper), j, i)] - sc);
  const real azm = fc[5] * (sc - sig[KSI(g, zclamp(k - 1, kp, zper), j, i)]);
  return ir0 * sc - alpha * ((axp - axm) + (ayp - aym) + (azp - azm)) * ih2;
}

#define SIGR_JAC_OMEGA ((real)(2.0 / 3.0))
/* Sigma += omega * (b - A*Sigma) / diag */
SIGR_HD static inline real k_sigma_jacobi_at(const real *sig, const real *b, const real *q,
    Grid g, long kp, int zper, long k, long j, long i,
    real alpha, real ih2) {
  const real sc = sig[KSI(g, k, j, i)];
  const real as = k_sigma_apply_at(sig, q, g, kp, zper, k, j, i, sc, alpha, ih2);
  real fc[6], ir0;
  k_face_coef(q, g, kp, zper, k, j, i, fc, &ir0);
  real fsum = 0;
  for (int f = 0; f < 6; ++f) fsum += fc[f];
  return sc + SIGR_JAC_OMEGA * (b[KSI(g, k, j, i)] - as) / (ir0 + alpha * ih2 * fsum);
}

/* ---- Navier-Stokes viscous and heat-conduction terms ----
 * tau_ij = mu (du_i/dx_j + du_j/dx_i - (2/3) delta_ij div u), heat flux -kap grad T, T = p / rho,
 * kap = mu gam / ((gam - 1) Pr). Second-order flux form on the 3^3 stencil, conservative to rounding. */

/* One face with normal n and tangents a, b. A: cell before, B: cell after; dna = d(u_n)/da etc. at
 * the face. F: tau_nn, tau_na, tau_nb and the energy flux u . tau + kap dT/dn. */
SIGR_HD static inline void visc_face(real ih, real mu, real kap, real nA, real aA, real bA, real TA, real nB, real aB, real bB, real TB,
                                     real dna, real daa, real dnb, real dbb, real F[4]) {
  const real dnn = (nB - nA) * ih, dv = dnn + daa + dbb;
  F[0] = mu * ((real)2 * dnn - (real)(2.0 / 3.0) * dv);
  F[1] = mu * ((aB - aA) * ih + dna);
  F[2] = mu * ((bB - bA) * ih + dnb);
  F[3] = kap * (TB - TA) * ih + (real)0.5 * ((nA + nB) * F[0] + (aA + aB) * F[1] + (bA + bB) * F[2]);
}
/* u, v, w and T = p / rho of the cell at o */
SIGR_HD static inline void visc_prim(const real *q, size_t o, size_t sv, real gm1, real P[4]) {
  const real r = (real)1 / q[o], u = q[o + sv] * r, v = q[o + 2 * sv] * r, w = q[o + 3 * sv] * r;
  P[0] = u; P[1] = v; P[2] = w; P[3] = gm1 * (q[o + 4 * sv] * r - (real)0.5 * (u * u + v * v + w * w));
}
/* Viscous stencil: u, v, w, T of the cell and its six face neighbours; the two in-plane velocity
 * components of its twelve edge neighbours. */
typedef struct {
  real c[4], xm[4], xp[4], ym[4], yp[4], zm[4], zp[4];
  real xmym[2], xpym[2], xmyp[2], xpyp[2], xmzm[2], xpzm[2], xmzp[2], xpzp[2], ymzm[2], ypzm[2], ymzp[2], ypzp[2];
} ViscSt;
/* Viscous divergence of the cell (three momenta, energy). Tangential differences are formed so that
 * a face's flux is bitwise the same from both its cells. */
SIGR_HD static inline void visc_from(const ViscSt *s, real ih, real mu, real kap, real acc[4]) {
  const real q4 = (real)0.25 * ih;
#define SIGR_U4(n) const real u##n = s->n[0], v##n = s->n[1], w##n = s->n[2], T##n = s->n[3]
#define SIGR_U2(n, a, b) const real a##n = s->n[0], b##n = s->n[1]
  SIGR_U4(c); SIGR_U4(xm); SIGR_U4(xp); SIGR_U4(ym); SIGR_U4(yp); SIGR_U4(zm); SIGR_U4(zp);
  SIGR_U2(xmym, u, v); SIGR_U2(xpym, u, v); SIGR_U2(xmyp, u, v); SIGR_U2(xpyp, u, v);
  SIGR_U2(xmzm, u, w); SIGR_U2(xpzm, u, w); SIGR_U2(xmzp, u, w); SIGR_U2(xpzp, u, w);
  SIGR_U2(ymzm, v, w); SIGR_U2(ypzm, v, w); SIGR_U2(ymzp, v, w); SIGR_U2(ypzp, v, w);
#undef SIGR_U4
#undef SIGR_U2
  /* D<tangent><component>_<column> */
  const real Dxu_c = uxp - uxm, Dxv_c = vxp - vxm, Dxw_c = wxp - wxm;
  const real Dyu_c = uyp - uym, Dyv_c = vyp - vym, Dyw_c = wyp - wym;
  const real Dzu_c = uzp - uzm, Dzv_c = vzp - vzm, Dzw_c = wzp - wzm;
  const real Dyu_xm = uxmyp - uxmym, Dyv_xm = vxmyp - vxmym, Dyu_xp = uxpyp - uxpym, Dyv_xp = vxpyp - vxpym;
  const real Dzu_xm = uxmzp - uxmzm, Dzw_xm = wxmzp - wxmzm, Dzu_xp = uxpzp - uxpzm, Dzw_xp = wxpzp - wxpzm;
  const real Dxu_ym = uxpym - uxmym, Dxv_ym = vxpym - vxmym, Dxu_yp = uxpyp - uxmyp, Dxv_yp = vxpyp - vxmyp;
  const real Dzv_ym = vymzp - vymzm, Dzw_ym = wymzp - wymzm, Dzv_yp = vypzp - vypzm, Dzw_yp = wypzp - wypzm;
  const real Dxu_zm = uxpzm - uxmzm, Dxw_zm = wxpzm - wxmzm, Dxu_zp = uxpzp - uxmzp, Dxw_zp = wxpzp - wxmzp;
  const real Dyv_zm = vypzm - vymzm, Dyw_zm = wypzm - wymzm, Dyv_zp = vypzp - vymzp, Dyw_zp = wypzp - wymzp;
  real Fxm[4], Fxp[4], Fym[4], Fyp[4], Fzm[4], Fzp[4];
  /* x faces: normal u, tangents y (v) and z (w) */
  visc_face(ih, mu, kap, uxm, vxm, wxm, Txm, uc, vc, wc, Tc, (Dyu_xm + Dyu_c) * q4, (Dyv_xm + Dyv_c) * q4, (Dzu_xm + Dzu_c) * q4, (Dzw_xm + Dzw_c) * q4, Fxm);
  visc_face(ih, mu, kap, uc, vc, wc, Tc, uxp, vxp, wxp, Txp, (Dyu_c + Dyu_xp) * q4, (Dyv_c + Dyv_xp) * q4, (Dzu_c + Dzu_xp) * q4, (Dzw_c + Dzw_xp) * q4, Fxp);
  /* y faces: normal v, tangents x (u) and z (w) */
  visc_face(ih, mu, kap, vym, uym, wym, Tym, vc, uc, wc, Tc, (Dxv_ym + Dxv_c) * q4, (Dxu_ym + Dxu_c) * q4, (Dzv_ym + Dzv_c) * q4, (Dzw_ym + Dzw_c) * q4, Fym);
  visc_face(ih, mu, kap, vc, uc, wc, Tc, vyp, uyp, wyp, Typ, (Dxv_c + Dxv_yp) * q4, (Dxu_c + Dxu_yp) * q4, (Dzv_c + Dzv_yp) * q4, (Dzw_c + Dzw_yp) * q4, Fyp);
  /* z faces: normal w, tangents x (u) and y (v) */
  visc_face(ih, mu, kap, wzm, uzm, vzm, Tzm, wc, uc, vc, Tc, (Dxw_zm + Dxw_c) * q4, (Dxu_zm + Dxu_c) * q4, (Dyw_zm + Dyw_c) * q4, (Dyv_zm + Dyv_c) * q4, Fzm);
  visc_face(ih, mu, kap, wc, uc, vc, Tc, wzp, uzp, vzp, Tzp, (Dxw_c + Dxw_zp) * q4, (Dxu_c + Dxu_zp) * q4, (Dyw_c + Dyw_zp) * q4, (Dyv_c + Dyv_zp) * q4, Fzp);
  acc[0] = (Fxp[0] - Fxm[0] + Fyp[1] - Fym[1] + Fzp[1] - Fzm[1]) * ih;
  acc[1] = (Fxp[1] - Fxm[1] + Fyp[0] - Fym[0] + Fzp[2] - Fzm[2]) * ih;
  acc[2] = (Fxp[2] - Fxm[2] + Fyp[2] - Fym[2] + Fzp[0] - Fzm[0]) * ih;
  acc[3] = (Fxp[3] - Fxm[3] + Fyp[3] - Fym[3] + Fzp[3] - Fzm[3]) * ih;
}
/* Adds the viscous terms of one cell to div, loading its stencil from the state array. */
SIGR_HD static inline void k_visc_at(real *div, const real *q, Grid g, long kp, long k, long j, long i, real gam, real h, real mu, real kap) {
  const size_t sv = (size_t)g.ay * (size_t)g.ax, ax = (size_t)g.ax;
  const size_t o = (size_t)k * NV * sv + (size_t)j * ax + (size_t)i;
  const size_t om = (size_t)zclamp(k - 1, kp, g.zslab_wrap) * NV * sv + (size_t)j * ax + (size_t)i;
  const size_t op = (size_t)zclamp(k + 1, kp, g.zslab_wrap) * NV * sv + (size_t)j * ax + (size_t)i;
  const real gm1 = gam - (real)1;
  ViscSt s; real P[4], acc[4];
  visc_prim(q, o, sv, gm1, s.c);
  visc_prim(q, o - 1, sv, gm1, s.xm); visc_prim(q, o + 1, sv, gm1, s.xp); visc_prim(q, o - ax, sv, gm1, s.ym); visc_prim(q, o + ax, sv, gm1, s.yp);
  visc_prim(q, om, sv, gm1, s.zm); visc_prim(q, op, sv, gm1, s.zp);
#define SIGR_E(n, O, a, b) visc_prim(q, O, sv, gm1, P); s.n[0] = P[a]; s.n[1] = P[b]
  SIGR_E(xmym, o - 1 - ax, 0, 1); SIGR_E(xpym, o + 1 - ax, 0, 1); SIGR_E(xmyp, o - 1 + ax, 0, 1); SIGR_E(xpyp, o + 1 + ax, 0, 1);
  SIGR_E(xmzm, om - 1, 0, 2); SIGR_E(xpzm, om + 1, 0, 2); SIGR_E(xmzp, op - 1, 0, 2); SIGR_E(xpzp, op + 1, 0, 2);
  SIGR_E(ymzm, om - ax, 1, 2); SIGR_E(ypzm, om + ax, 1, 2); SIGR_E(ymzp, op - ax, 1, 2); SIGR_E(ypzp, op + ax, 1, 2);
#undef SIGR_E
  visc_from(&s, (real)1 / h, mu, kap, acc);
  for (int c = 0; c < 4; ++c) div[o + (size_t)(c + 1) * sv] += acc[c];
}

#ifdef SIGR_POSFIX
/* Positivity floor on a freshly written cell: density raised at fixed velocity, pressure raised at
 * fixed momentum. NaN is left alone so faults still show. */
#define SIGR_RHO_FLOOR ((real)1e-3)
#define SIGR_P_FLOOR ((real)1e-4)
SIGR_HD static inline void cell_floor(real *out, size_t cc, size_t sv, real gam) {
  real rho = out[cc];
  if (rho < SIGR_RHO_FLOOR) {
    const real sc = rho > 0 ? SIGR_RHO_FLOOR / rho : (real)0;
    out[cc + sv] *= sc; out[cc + 2 * sv] *= sc; out[cc + 3 * sv] *= sc; out[cc] = rho = SIGR_RHO_FLOOR;
  }
  const real ke = (real)0.5 * (out[cc + sv] * out[cc + sv] + out[cc + 2 * sv] * out[cc + 2 * sv] + out[cc + 3 * sv] * out[cc + 3 * sv]) / rho;
  if ((gam - (real)1) * (out[cc + 4 * sv] - ke) < SIGR_P_FLOOR) out[cc + 4 * sv] = SIGR_P_FLOOR / (gam - (real)1) + ke;
}
#endif
/* out = ca*qa + cb*qb + cdt*div at one cell-field */
SIGR_HD static inline void k_combine_at(real *out, const real *qa, const real *qb,
                                        const real *div, Grid g, long k, int v, long j, long i,
                                        real ca, real cb, real cdt) {
  const size_t o = (size_t)((k * NV + v) * g.ay + j) * (size_t)g.ax + (size_t)i;
  out[o] = ca * qa[o] + cb * qb[o] + cdt * div[o];
}
#endif
