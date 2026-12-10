/* Streaming sweep: z-blocks of the state are read from the store, advanced tsteps steps with
 * temporal blocking on the CPU or GPU, and written back, with I/O overlapped with the solve. */
#include "pipeline.h"
#include "numamem.h"
#include "kernels.h"
#include "solver.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/resource.h>
#include <unistd.h>
#ifdef USE_MPI
#include <mpi.h>
#endif

/* ---- halo ---- */

#ifdef USE_MPI
static MPI_Comm halo_comm = MPI_COMM_NULL;
static int nbr[4];                  /* x-, x+, y-, y+ */
#endif
static real *scratch;               /* host pack buffers, multi-rank CPU path */
static size_t scratch_cap;

int halo_check(const Grid *g, const Config *c, int nranks) {
  if (g->px * g->py != nranks) {
    fprintf(stderr, "grid: --px %d * --py %d is %d, but there are %d ranks\n",
            g->px, g->py, g->px * g->py, nranks);
    return 1;
  }
#ifndef USE_MPI
  if (nranks > 1) {
    fprintf(stderr, "halo: %d ranks but this binary has no MPI (make mpi)\n", nranks);
    return 1;
  }
#endif
  /* the single-rank device wrap cannot wrap more than once */
  if (c->use_gpu && nranks == 1 && (g->gx > g->nxi || g->gx > g->nyi)) {
    fprintf(stderr, "halo: ghost depth %ld exceeds the %ldx%ld interior; the device path "
            "needs depth <= interior (lower --njac/--njac-warm)\n",
            g->gx, g->nxi, g->nyi);
    return 1;
  }
  return 0;
}

int halo_init(const Grid *g) {
#ifdef USE_MPI
  if (g->px * g->py > 1 && halo_comm == MPI_COMM_NULL) {
    int dims[2] = { g->px, g->py }, per[2] = { 1, 1 };
    if (MPI_Cart_create(MPI_COMM_WORLD, 2, dims, per, 0, &halo_comm) != MPI_SUCCESS) {
      fprintf(stderr, "halo: MPI_Cart_create failed\n");
      return 1;
    }
    MPI_Cart_shift(halo_comm, 0, 1, &nbr[0], &nbr[1]);
    MPI_Cart_shift(halo_comm, 1, 1, &nbr[2], &nbr[3]);
  }
#else
  (void)g;
#endif
  return 0;
}

void halo_finalize(void) {
  free(scratch); scratch = NULL; scratch_cap = 0;
#ifdef USE_MPI
  if (halo_comm != MPI_COMM_NULL) { MPI_Comm_free(&halo_comm); halo_comm = MPI_COMM_NULL; }
#endif
}

int halo_gpu_aware(void) {
#if defined(USE_MPI) && defined(SIGR_GPU_AWARE_MPI)
  const char *e = getenv("MPICH_GPU_SUPPORT_ENABLED");
  return e && e[0] == '1';
#else
  return 0;
#endif
}

void halo_barrier(void) {
#ifdef USE_MPI
  MPI_Barrier(halo_comm);
#endif
}

void halo_sendrecv_axis(const real *send, real *recv, const Grid *g, long kp, int nf, int axis) {
#ifdef USE_MPI
  const size_t half = (size_t)face_len(*g, axis) * (size_t)kp * (size_t)nf;
  const int lo = nbr[axis * 2], hi = nbr[axis * 2 + 1];
  const size_t CH = (size_t)1 << 28;      /* MPI counts are int */
  MPI_Status st;
  for (size_t off = 0; off < half; off += CH) {
    const int m = (int)(half - off < CH ? half - off : CH);
    /* lo edge -> lo neighbour's hi ghost, and the mirror */
    MPI_Sendrecv(send + off, m, SIGR_MPI_REAL, lo, 30 + axis,
                 recv + half + off, m, SIGR_MPI_REAL, hi, 30 + axis, halo_comm, &st);
    MPI_Sendrecv(send + half + off, m, SIGR_MPI_REAL, hi, 40 + axis,
                 recv + off, m, SIGR_MPI_REAL, lo, 40 + axis, halo_comm, &st);
  }
#else
  (void)send; (void)recv; (void)g; (void)kp; (void)nf; (void)axis;
#endif
}

#ifdef USE_MPI
/* copy edges (ghost=0) or ghosts (ghost=1) to or from a packed buffer */
static void host_pack(real *slab, real *buf, const Grid *g, long kp, int nf, int axis,
                      int ghost, int to_buf) {
  const long one = face_len(*g, axis), units = (long)kp * nf;
  for (int side = 0; side < 2; ++side)
    for (long u = 0; u < units; ++u)
      for (long r = 0; r < one; ++r) {
        real *b = buf + ((size_t)side * (size_t)units + (size_t)u) * (size_t)one + (size_t)r;
        real *s = slab + face_at(*g, axis, side, ghost, u, r);
        if (to_buf) *b = *s;
        else *s = *b;
      }
}
#endif

/* One rank: the ghosts are the opposite edge, taken modulo the interior so any depth works. */
static void wrap_self(real *slab, const Grid *g, long kp, int nf) {
  const long d = g->gx;
#define AT(u, j, i) slab[(((size_t)(u) * (size_t)g->ay + (size_t)(j)) * (size_t)g->ax) + (size_t)(i)]
  for (long u = 0; u < (long)kp * nf; ++u) {
    for (long j = 0; j < g->ay; ++j)
      for (long t = 0; t < d; ++t) {
        AT(u, j, g->ix0 - d + t) = AT(u, j, g->ix0 + ((-d + t) % g->nxi + g->nxi) % g->nxi);
        AT(u, j, g->ix0 + g->nxi + t) = AT(u, j, g->ix0 + (g->nxi + t) % g->nxi);
      }
    /* y after x: whole rows carry the x ghosts, so corners are filled */
    for (long t = 0; t < d; ++t) {
      memcpy(&AT(u, g->iy0 - d + t, 0),
             &AT(u, g->iy0 + ((-d + t) % g->nyi + g->nyi) % g->nyi, 0),
             (size_t)g->ax * sizeof *slab);
      memcpy(&AT(u, g->iy0 + g->nyi + t, 0),
             &AT(u, g->iy0 + (g->nyi + t) % g->nyi, 0), (size_t)g->ax * sizeof *slab);
    }
  }
#undef AT
}

void halo_exchange(real *slab, const Grid *g, long kp, int nf) {
#ifdef USE_MPI
  if (g->px * g->py > 1) {
    for (int axis = 0; axis < 2; ++axis) {      /* x before y */
      const size_t n = (size_t)face_len(*g, axis) * (size_t)kp * (size_t)nf * 2;
      if (2 * n > scratch_cap) {
        free(scratch);
        scratch = (real *)malloc(2 * n * sizeof *scratch);
        scratch_cap = scratch ? 2 * n : 0;
        if (!scratch) { fprintf(stderr, "halo: scratch alloc failed\n"); return; }
      }
      host_pack(slab, scratch, g, kp, nf, axis, 0, 1);
      halo_sendrecv_axis(scratch, scratch + n, g, kp, nf, axis);
      host_pack(slab, scratch + n, g, kp, nf, axis, 1, 0);
    }
    return;
  }
#endif
  wrap_self(slab, g, kp, nf);
}

/* ---- sweep ---- */

static int sweep_alloc_host(Sweep *w, const Grid *g);
int sweep_alloc(Sweep *w, const Grid *g) {
  memset(w, 0, sizeof *w);
  return sweep_alloc_host(w, g);
}

/* Allocate device state before host buffers, so the device gets the 2 MiB pages first. */
int sweep_alloc_gpu_first(Sweep *w, const Grid *g, const Config *c) {
  memset(w, 0, sizeof *w);
#ifdef SIGR_USE_GPU
  if (c->use_gpu) {
    if (!gpu_present()) { fprintf(stderr, "sweep: --gpu but no device is visible\n"); return 1; }
    if (gpu_alloc(&w->gpu, g, g->kp)) return 1;
    w->gpu_on = 1;
  }
#else
  (void)c;
#endif
  return sweep_alloc_host(w, g);
}

static int sweep_alloc_host(Sweep *w, const Grid *g) {
  w->kp = g->kp;
  const size_t nc = (size_t)w->kp * (size_t)grid_plane_cells(g), nq = nc * NV;
  for (int i = 0; i < BLOCK_BUFFERS; ++i)
    if (!(w->buf[i] = (real *)io_alloc(nq * sizeof(real)))) { sweep_free(w); return 1; }
  for (int i = 0; i < SIGMA_BUFFERS; ++i)
    if (!(w->sbuf[i] = (real *)io_alloc(nc * sizeof(real)))) { sweep_free(w); return 1; }
  w->wrap_n = g->skew ? 0 : (g->kp - g->tz) / 2;   /* skewed blocking uses the stash instead */
  if (w->wrap_n > 0) {
    const size_t pc = (size_t)grid_plane_cells(g) * (size_t)w->wrap_n;
    w->wrap = (real *)io_alloc(pc * NV * sizeof(real));
    w->wrapsig = (real *)io_alloc(pc * sizeof(real));
    if (!w->wrap || !w->wrapsig) { sweep_free(w); return 1; }
  }
  w->div = (real *)calloc(nq, sizeof(real));
  w->signew = (real *)calloc(nc, sizeof(real));
  w->b = (real *)calloc(nc, sizeof(real));
  if (!w->div || !w->signew || !w->b) { sweep_free(w); return 1; }
  return 0;
}

void sweep_free(Sweep *w) {
  if (w->threads_on) {
    worker_stop(&w->wr_worker); worker_stop(&w->rd_worker);
    store_io_free(&w->wr_io); store_io_free(&w->rd_io);
    w->threads_on = 0;
  }
#ifdef SIGR_USE_GPU
  if (w->gpu_on) { gpu_free(&w->gpu); w->gpu_on = 0; }
#endif
  for (int i = 0; i < BLOCK_BUFFERS; ++i) { io_free(w->buf[i]); w->buf[i] = NULL; }
  for (int i = 0; i < SIGMA_BUFFERS; ++i) { io_free(w->sbuf[i]); w->sbuf[i] = NULL; }
  io_free(w->wrap); io_free(w->wrapsig);
  io_free(w->stq); io_free(w->stsig); w->stq = w->stsig = NULL;
  free(w->div); free(w->signew); free(w->b);
  w->wrap = w->wrapsig = w->div = w->signew = w->b = NULL;
}

long sweep_wave_scans = 0;

long checksum_chunk(const Grid *g, int gdims) {
  return gdims == 3 && g->kp >= 4 ? g->kp / 4 * 4 : g->kp;
}

/* Planes per layout write: enough to keep every I/O thread busy, in whole pieces of 8, at most the window. */
long layout_chunk(const Sweep *w, const Store *s) {
  const long piece = w->kp < 8 ? w->kp : 8;
  long want = (long)(s->merge > 1 ? s->merge : 1) * (long)(s->main.nt > 1 ? s->main.nt : 1);
  want = (want + piece - 1) / piece * piece;
  const long cap = w->kp / piece * piece;
  return want < cap ? want : cap;
}

/* Report ranks whose layout write time is above 1.5x the median; with --io-check-max F, stop all
 * ranks if the slowest is above F times the median. */
static int io_check(double t_write, const Config *c) {
  const int n = par_nranks(), rk = par_rank();
  if (n < 2) return 0;
  double *t = (double *)calloc((size_t)n, sizeof *t); int *flag = (int *)calloc((size_t)n, sizeof *flag);
  if (!t || !flag) { free(t); free(flag); return 1; }
  t[rk] = t_write;
  par_sum(t, n);
  double med = 0, worst = 0; const int nslow = slow_ranks(t, n, 1.5, &med, flag);
  for (int i = 0; i < n; ++i) if (t[i] > worst) worst = t[i];
  if (med <= 0) med = 1e-30;
  if (rk == 0) printf("iocheck     layout write: median %.1f s a rank, slowest %.2fx the median, %d of %d ranks above 1.5x\n",
                        med, worst / med, nslow, n);
  if (flag[rk]) {
    char host[64] = "?"; gethostname(host, sizeof host);
    printf("iocheck     rank %d %s SLOW: write %.1f s, %.2fx the median\n", rk, host, t[rk], t[rk] / med);
  }
  fflush(stdout);
  const int stop = c->io_check_max > 0 && worst > c->io_check_max * med;
  if (stop && rk == 0) fprintf(stderr, "layout: --io-check-max %.2f: the slowest rank wrote %.2fx the median; stopping\n", c->io_check_max, worst / med);
  free(t); free(flag);
  return stop;
}

int sweep_layout(Sweep *w, Store *s, const Grid *g, const Config *c, real gam) {
  if (halo_init(g)) return 1;
  if (codec_background_from_ic(&s->k, g, c, gam)) return 1;   /* before the first write */
  (void)ic_threads(config_threads(c, 1));
  const long piece = w->kp < 8 ? w->kp : 8, chunk = layout_chunk(w, s);
  const size_t gpc = (size_t)grid_plane_cells(g);
  const real h = (real)ic_h(g), alpha = (real)(c->acoef * (double)h * (double)h);
  step_scan_visc(step_scan_K(c, (double)h, (double)gam)); step_scan_sum(c->cfl_sum);
  w->wave_max = 0;
  double t_ic = 0, t_wave = 0, t_halo = 0, t_write = 0, tt;
  const double t_begin = wall();
  for (long p = 0; p < g->nz; p += chunk) {
    const long np = g->nz - p < chunk ? g->nz - p : chunk;
    for (long u = 0; u < np; u += piece) {
      const long nu = np - u < piece ? np - u : piece;
      real *tmp = w->buf[0] + (size_t)u * NV * gpc, *tsig = w->sbuf[0] + (size_t)u * gpc;
      tt = wall();
      ic_fill(tmp, g, p + u, nu, 0, gam);
      t_ic += wall() - tt; tt = wall();
      const real sm = step_wave_max(tmp, g, 0, nu, gam);
      t_wave += wall() - tt;
      if (sm > w->wave_max) w->wave_max = sm;
#ifdef SIGR_WAVE
      ic_fill_vel(tsig, g, p + u, nu, 0);
#else
      memset(tsig, 0, (size_t)nu * gpc * sizeof *tsig);
#endif
      tt = wall();
      halo_exchange(tmp, g, nu, NV);      /* ic_fill leaves rho = 0 in the ghosts */
      t_halo += wall() - tt;
      if (c->sigma_burnin > 0) {
        /* seed Sigma by converging it on the initial state */
        Band bb = { 0, nu, g->iy0, g->iy0 + g->nyi, g->ix0, g->ix0 + g->nxi };
        sigma_source(w->b, tmp, g, nu, bb, alpha, h);
        sigma_jacobi(tsig, w->signew, w->b, tmp, g, nu, bb, c->sigma_burnin, alpha, h);
      }
    }
    tt = wall();
    if (store_write(s, NULL, w->buf[0], w->sbuf[0], p, np, g)) return 1;
    t_write += wall() - tt;
    if (par_rank() == 0 && (p / chunk) % ((g->nz / chunk) / 20 + 1) == 0) {
      printf("layout      plane %ld/%ld  %.0f s\n", p, g->nz, wall() - t_begin); fflush(stdout);
    }
  }
  par_max(&w->wave_max);   /* global max wave speed for the first dt */
  if (par_rank() == 0)
    printf("layout      %.1f s: ic %.1f, wave %.1f, halo %.1f, write %.1f\n", wall() - t_begin, t_ic,
           t_wave, t_halo, t_write);
  const int stop = io_check(t_write, c);
  store_reset_counters(s);
  return stop;
}

/* Read block b's interior plus `half` halo planes each side. With periodic z the end blocks'
 * halo wraps to the other end of the file. *lo = halo planes before the interior. */
static int block_read(Store *s, StoreIO *io, const Grid *g, const Sweep *w,
                      real *slab, real *sig, long b, long *lo, long *np) {
  long i0;
  const long nint = grid_block_interior(g, b, &i0);
  const long half = (g->kp - g->tz) / 2;
  const size_t pc = (size_t)grid_plane_cells(g), ps = pc * NV;

  if (!g->zper) {
    const long p0 = i0 - half < 0 ? 0 : i0 - half;
    const long p1 = i0 + nint + half > g->nz ? g->nz : i0 + nint + half;
    *lo = i0 - p0;
    *np = p1 - p0;
    return store_read(s, io, slab, sig, p0, p1 - p0, g);
  }
  const long first = i0 - half, total = nint + 2 * half;
  *lo = half;
  *np = total;
  for (long done = 0; done < total;) {
    const long src = ((first + done) % g->nz + g->nz) % g->nz;
    long run = g->nz - src;
    if (run > total - done) run = total - done;
    /* planes [0,wrap_n) come from the saved copy once block 0 has overwritten them */
    if (b > 0 && src < w->wrap_n) {
      long m = w->wrap_n - src;
      if (m > run) m = run;
      memcpy(slab + (size_t)done * ps, w->wrap + (size_t)src * ps, (size_t)m * ps * sizeof *slab);
      memcpy(sig + (size_t)done * pc, w->wrapsig + (size_t)src * pc, (size_t)m * pc * sizeof *sig);
      done += m;
      continue;
    }
    if (store_read(s, io, slab + (size_t)done * ps, sig + (size_t)done * pc, src, run, g))
      return 1;
    done += run;
  }
  return 0;
}

/* Rotating slabs of one sweep: cur is solved, wr written, pre prefetched. */
typedef struct Rot {
  real *cur, *scr, *pre, *wr, *csig, *psig, *wsig;
  long cur_lo, cur_np, wr_lo, wr_n, wr_i0;
  int have_prev;
} Rot;

typedef struct IoJob {
  Store *s; StoreIO *io; const Grid *g; const Sweep *w;
  real *slab, *sig;
  long i0, n, blk, lo, np;
  double t0, t1;   /* job start and end wall time, for the block trace */
} IoJob;

static int do_write(void *p) {
  IoJob *j = (IoJob *)p;
  j->t0 = wall();
  const int rc = store_write(j->s, j->io, j->slab, j->sig, j->i0, j->n, j->g);
  j->t1 = wall();
  return rc;
}

static int do_read(void *p) {
  IoJob *j = (IoJob *)p;
  j->t0 = wall();
  const int rc = block_read(j->s, j->io, j->g, j->w, j->slab, j->sig, j->blk, &j->lo, &j->np);
  j->t1 = wall();
  return rc;
}

/* Skewed blocking: read only the interior, at slab plane (ts+1)R. Block 0 also reads its left halo
 * (ts R planes) from the end of the file. */
static int block_read_skew(Store *s, StoreIO *io, const Grid *g, real *slab, real *sig, long b) {
  const size_t pc = (size_t)grid_plane_cells(g), ps = pc * NV;
  const long lo = (long)(g->ts + 1) * g->reach, lh = (long)g->ts * g->reach;
  long i0;
  const long nint = grid_block_interior(g, b, &i0);
  if (b == 0 && store_read(s, io, slab + (size_t)(lo - lh) * ps, sig + (size_t)(lo - lh) * pc, g->nz - lh, lh, g)) return 1;
  return store_read(s, io, slab + (size_t)lo * ps, sig + (size_t)lo * pc, i0, nint, g);
}

static int do_read_skew(void *p) {
  IoJob *j = (IoJob *)p;
  j->t0 = wall();
  const int rc = block_read_skew(j->s, j->io, j->g, j->slab, j->sig, j->blk);
  j->t1 = wall();
  return rc;
}

static int bringup(Sweep *w, Store *s, const Grid *g, const Config *c) {
  sigma_set_zper(g->zslab_wrap);   /* z wrap is done in block_read */
#ifdef SIGR_USE_GPU
  if (c->use_gpu && !w->gpu_on) {
    if (!gpu_present()) { fprintf(stderr, "sweep: --gpu but no device is visible\n"); return 1; }
    if (gpu_alloc(&w->gpu, g, w->kp)) return 1;
    w->gpu_on = 1;
  }
#else
  if (c->use_gpu) { fprintf(stderr, "sweep: --gpu needs a GPU build (make gpu)\n"); return 1; }
#endif
  if (halo_init(g)) return 1;
  const int want = config_io_overlap(c);
  if (want && !w->threads_on) {
    const int ct = config_threads(c, 2);
    if (store_io_init(&w->wr_io, s, g, ct) || store_io_init(&w->rd_io, s, g, ct) ||
        worker_start(&w->wr_worker) || worker_start(&w->rd_worker)) {
      fprintf(stderr, "sweep: could not start the I/O workers\n");
      return 1;
    }
    w->threads_on = 1;
  }
  return 0;
}

/* Skewed-blocking stash. Planes [0, 2R(ts+1)) are a ring of ts+1 slots of 2R planes: a block's right edge
 * at each time level, for the next block. Planes [2R(ts+1), 2R(ts+1) + R ts) are block 0's first R planes
 * at levels 0..ts-1, for the last block. */
static int stash_ready(Sweep *w, const Grid *g) {
#ifdef SIGR_USE_GPU
  if (w->gpu_on) return w->gpu.stq ? 0 : gpu_stash_alloc(&w->gpu, g->stash_planes);
#endif
  if (w->stq) return 0;
  const size_t pc = (size_t)grid_plane_cells(g);
  w->stq = (real *)io_alloc((size_t)g->stash_planes * pc * NV * sizeof(real));
  w->stsig = (real *)io_alloc((size_t)g->stash_planes * pc * sizeof(real));
  if (!w->stq || !w->stsig) { fprintf(stderr, "sweep: could not allocate the skew stash\n"); return 1; }
  return 0;
}

static int stash_copy(Sweep *w, const Grid *g, real *slab, real *sig, int to_slab, long k, long s, long n) {
#ifdef SIGR_USE_GPU
  if (w->gpu_on) return gpu_stash_copy(&w->gpu, to_slab, k, s, n);
#endif
  const size_t pc = (size_t)grid_plane_cells(g), ps = pc * NV;
  real *a = slab + (size_t)k * ps, *as = sig + (size_t)k * pc;
  real *b = w->stq + (size_t)s * ps, *bs = w->stsig + (size_t)s * pc;
  memcpy(to_slab ? a : b, to_slab ? b : a, (size_t)n * ps * sizeof *a);
  memcpy(to_slab ? as : bs, to_slab ? bs : as, (size_t)n * pc * sizeof *as);
  return 0;
}

/* x-y ghost exchange of slab planes [a, b) */
static int exchange_range(Sweep *w, const Grid *g, Rot *r, long a, long b) {
  if (b <= a) return 0;
#ifdef SIGR_USE_GPU
  if (w->gpu_on) return gpu_exchange_faces_range(&w->gpu, g, a, b - a);
#else
  (void)w;
#endif
  const size_t pc = (size_t)grid_plane_cells(g);
  halo_exchange(r->cur + (size_t)a * pc * NV, g, b - a, NV);
  halo_exchange(r->csig + (size_t)a * pc, g, b - a, 1);
  return 0;
}

int sweep_stash_roundtrip(Sweep *w, const Grid *g, real *slab, real *sig, long k, long s, long n) {
  if (stash_ready(w, g)) return 1;
  if (stash_copy(w, g, slab, sig, 0, k, s, n)) return 1;
  return stash_copy(w, g, slab, sig, 1, 100, s, n);
}

static double sb_put, sb_exch, sb_step, sb_get;   /* solve_block phase seconds */

/* Advance the current slab tsteps steps. x,y ghosts refill every step; the valid z band
 * shrinks by reach per step. */

static int solve_block(Sweep *w, const Grid *g, const Config *c, Rot *r, long nint,
                       real gam, real h, real dt, int njac) {
  double tp = wall();
  RANGE("put_slab");
#ifdef SIGR_USE_GPU
  if (w->gpu_on && gpu_put_slab(&w->gpu, r->cur, r->csig)) return 1;
#endif
  RANGE_END();
  sb_put += wall() - tp;
  int ghosts_ok = 0;   /* ghosts already exchanged by the previous step */
  for (int t = 0; t < c->tsteps; ++t) {
#ifdef SIGR_USE_GPU
    tp = wall();
    if (w->gpu_on) gpu_set_step(t);
#endif
    long k0 = r->cur_lo - (long)(c->tsteps - 1 - t) * g->reach;
    long k1 = r->cur_lo + nint + (long)(c->tsteps - 1 - t) * g->reach;
    if (k0 < 0) k0 = 0;
    if (k1 > r->cur_np) k1 = r->cur_np;
    /* --halo-overlap exchanges the whole slab */
    long ea = 0, eb = r->cur_np;
    if (c->slab_trim && !c->halo_overlap && k1 > k0) slab_live(g, r->cur_np, k0, k1, &ea, &eb);
    RANGE("exchange");
#ifdef SIGR_USE_GPU
    if (w->gpu_on) { if (!ghosts_ok && exchange_range(w, g, r, ea, eb)) return 1; ghosts_ok = 0; }
    else
#endif
      if (exchange_range(w, g, r, ea, eb)) return 1;
    RANGE_END();
    sb_exch += wall() - tp; tp = wall();
    RANGE("step");
    if (k1 <= k0) { RANGE_END(); continue; }
#ifdef SIGR_USE_GPU
    if (w->gpu_on) {
      if (gpu_step_slab_ex(&w->gpu, g, c, r->cur_np, k0, k1, gam, h, dt, njac,
                           c->halo_overlap && t + 1 < c->tsteps, &ghosts_ok)) return 1;
      RANGE_END();
      sb_step += wall() - tp;
      continue;
    }
#endif
    step_slab(r->cur, r->scr, w->div, r->csig, w->signew, w->b, g, c, r->cur_np, k0, k1,
              gam, h, dt, njac);
    RANGE_END();
    sb_step += wall() - tp;
  }
  tp = wall();
  RANGE("get_slab");
#ifdef SIGR_USE_GPU
  if (w->gpu_on && gpu_get_slab(&w->gpu, r->cur, r->csig)) return 1;
#endif
  RANGE_END();
  sb_get += wall() - tp;
  return 0;
}

static int trace_steps(void) {
  static int on = -1;
  if (on < 0) { const char *e = getenv("SIGR_TRACE_BLOCKS"); on = e && atoi(e) >= 2; }
  return on;
}

/* Skewed block: step t computes [lo - tR, lo + nint - tR); block 0 keeps its left edge at lo - (ts-t)R
 * and the last block its right edge at lo + nint. sp[l]: ring slot of the previous block's right edge
 * at level l; sn[l]: slot of this block's; *fr: the free slot. */
static int solve_block_skew(Sweep *w, const Grid *g, const Config *c, Rot *r, long blk, long nint,
                            int *sp, int *sn, int *fr, real gam, real h, real dt, int njac) {
  const long R = g->reach, ts = c->tsteps, lo = (ts + 1) * R, W2 = (ts + 1) * 2 * R;
  const int first = blk == 0, last = blk == g->nblk - 1;
  double tp = wall();
#ifdef SIGR_USE_GPU
  if (w->gpu_on && gpu_put_slab(&w->gpu, r->cur, r->csig)) return 1;
#endif
  sb_put += wall() - tp;
  if (!last) {
    sn[0] = first ? 0 : *fr;
    if (stash_copy(w, g, r->cur, r->csig, 0, lo + nint - 2 * R, (long)sn[0] * 2 * R, 2 * R)) return 1;
  }
  if (first && stash_copy(w, g, r->cur, r->csig, 0, lo, W2, R)) return 1;
  for (long t = 1; t <= ts; ++t) {
    /* restore the left neighbour's edge and, for the last block, the wrapped right neighbours */
    if (!first && stash_copy(w, g, r->cur, r->csig, 1, lo - (t + 1) * R, (long)sp[t - 1] * 2 * R, 2 * R)) return 1;
    if (last && stash_copy(w, g, r->cur, r->csig, 1, lo + nint, W2 + (t - 1) * R, R)) return 1;
    tp = wall();
    const long k0 = first ? lo - (ts - t) * R : lo - t * R, k1 = last ? lo + nint : lo + nint - t * R;
    long ea = 0, eb = r->cur_np;
    if (c->slab_trim) slab_live(g, r->cur_np, k0, k1, &ea, &eb);
#ifdef SIGR_USE_GPU
    if (w->gpu_on) gpu_set_step((int)t - 1);
#endif
    if (exchange_range(w, g, r, ea, eb)) return 1;
    sb_exch += wall() - tp; tp = wall();
#ifdef SIGR_USE_GPU
    if (w->gpu_on) {
      int dummy = 0;
      if (gpu_step_slab_ex(&w->gpu, g, c, r->cur_np, k0, k1, gam, h, dt, njac, 0, &dummy)) return 1;
    } else
#endif
      step_slab(r->cur, r->scr, w->div, r->csig, w->signew, w->b, g, c, r->cur_np, k0, k1, gam, h, dt, njac);
    sb_step += wall() - tp;
    if (trace_steps()) printf("trace_step rank %d block %ld t %ld planes %ld s %.6f\n", par_rank(), blk, t, k1 - k0, wall() - tp);
    if (t < ts) {
      if (!last) {
        sn[t] = first ? (int)t : sp[t - 1];      /* the slot just emptied */
        if (stash_copy(w, g, r->cur, r->csig, 0, k1 - 2 * R, (long)sn[t] * 2 * R, 2 * R)) return 1;
      }
      if (first && stash_copy(w, g, r->cur, r->csig, 0, lo, W2 + t * R, R)) return 1;
    }
  }
  *fr = first ? (int)ts : sp[ts - 1];
  tp = wall();
#ifdef SIGR_USE_GPU
  if (w->gpu_on && gpu_get_slab(&w->gpu, r->cur, r->csig)) return 1;
#endif
  sb_get += wall() - tp;
  return 0;
}

typedef struct SweepStats { double solver_s, stall_s, io_gib; } SweepStats;
static double sim_dt, sim_time;   /* dt of the current sweep; time of the stored state */
static long sim_steps;

/* SIGR_TRACE_BLOCKS=1: one line per block and rank with solve time, I/O stall, and each I/O job's
 * duration and start relative to the solve. */
static int trace_blocks(void) {
  static int on = -1;
  if (on < 0) { const char *e = getenv("SIGR_TRACE_BLOCKS"); on = e && *e && *e != '0'; }
  return on;
}

static void trace_block(int sw, long blk, double t_solve, double solve_s, double join_s,
                        const IoJob *rj, int do_rd, const IoJob *wj, int do_wr) {
  printf("trace sweep %d rank %d block %ld solve %.4f join %.4f read %.4f read_start %+.4f write %.4f write_start %+.4f\n",
         sw, par_rank(), blk, solve_s, join_s,
         do_rd ? rj->t1 - rj->t0 : -1.0, do_rd ? rj->t0 - t_solve : 0.0,
         do_wr ? wj->t1 - wj->t0 : -1.0, do_wr ? wj->t0 - t_solve : 0.0);
}

#ifdef SIGR_USE_GPU
#define PROFILE(on) gpu_profile(on)
#else
#define PROFILE(on) ((void)0)
#endif

static int run_sweep(Sweep *w, Store *s, const Grid *g, const Config *c, real gam, real h,
                     int sw, SweepStats *st) {
  const size_t pc = (size_t)grid_plane_cells(g), ps = pc * NV;
  Rot r = { w->buf[0], w->buf[1], w->buf[2], w->buf[3], w->sbuf[0], w->sbuf[1], w->sbuf[2],
            0, 0, 0, 0, 0, 0
          };
  real dt = 0, wave_next = 0;
  memset(st, 0, sizeof *st);
  store_reset_counters(s);
  if (block_read(s, &s->main, g, w, r.cur, r.csig, 0, &r.cur_lo, &r.cur_np)) return 1;
  /* stash block 0's leading planes before block 0 overwrites them */
  if (g->zper && w->wrap_n > 0 &&
      store_read(s, NULL, w->wrap, w->wrapsig, 0, w->wrap_n, g)) return 1;

  for (long blk = 0; blk < g->nblk; ++blk) {
    long i0;
    const long nint = grid_block_interior(g, blk, &i0);
    if (nint <= 0) continue;

    /* One dt per sweep, from the global max wave speed of the previous sweep (or layout);
     * without one, from this block. */
    if (blk == 0) {
      real sm = w->wave_max;
      if (c->dt > 0) dt = (real)c->dt;
      else {
        if (sm <= 0) sm = step_wave_max(r.cur, g, r.cur_lo, r.cur_lo + nint, gam);
        dt = step_dt_from_wave(sm, h, (real)c->cfl);
      }
      sim_dt = (double)dt;
    }
    if (c->profile_blocks) PROFILE(1);
    RANGE("block");
    if (c->dt <= 0) {   /* scan for the next sweep's dt */
      RANGE("wave_scan");
      const real sm = step_wave_max(r.cur, g, r.cur_lo, r.cur_lo + nint, gam);
      ++sweep_wave_scans;
      RANGE_END();
      if (sm > wave_next) wave_next = sm;
    }

    /* Write the previous block and read the next, overlapped with the solve. The file ranges
     * are disjoint because tz >= reach*tsteps. */
    const int do_wr = r.have_prev && !c->profile_blocks, do_rd = blk + 1 < g->nblk;
    IoJob wj = { s, &w->wr_io, g, w, r.wr + (size_t)r.wr_lo * ps, r.wsig + (size_t)r.wr_lo * pc,
                 r.wr_i0, r.wr_n, 0, 0, 0
               };
    IoJob rj = { s, &w->rd_io, g, w, r.pre, r.psig, 0, 0, blk + 1, 0, 0 };
    if (w->threads_on) {
      if (do_wr) worker_submit(&w->wr_worker, do_write, &wj);
      if (do_rd) worker_submit(&w->rd_worker, do_read, &rj);
    } else {
      wj.io = rj.io = NULL;
      if (do_wr && do_write(&wj)) return 1;
      if (do_rd && do_read(&rj)) return 1;
    }

    const double t_solve = wall();
    if (solve_block(w, g, c, &r, nint, gam, h, dt, sw < c->nwarm ? c->njac_warm : c->njac))
      return 1;
    const double solve_s = wall() - t_solve;
    st->solver_s += solve_s;
    double join_s = 0;

    if (w->threads_on) {      /* I/O not hidden by the solve */
      RANGE("io_wait");
      const double t_join = wall();
      int rc = 0;
      if (do_wr) rc |= worker_wait(&w->wr_worker);
      if (do_rd) rc |= worker_wait(&w->rd_worker);
      join_s = wall() - t_join;
      st->stall_s += join_s;
      RANGE_END();
      if (rc) return 1;
    }
    if (trace_blocks()) trace_block(sw, blk, t_solve, solve_s, join_s, &rj, do_rd, &wj, do_wr);
    st->io_gib += (double)(r.cur_np + nint) * (double)s->slot / (double)(1 << 30);

    /* rotate: result -> writer, prefetch -> current, written -> prefetch */
    real *fr = r.wr, *fs = r.wsig;
    r.wr = r.cur; r.wsig = r.csig;
    r.wr_lo = r.cur_lo; r.wr_i0 = i0; r.wr_n = nint; r.have_prev = 1;
    r.cur = r.pre; r.csig = r.psig;
    r.pre = fr; r.psig = fs;
    r.cur_lo = rj.lo; r.cur_np = rj.np;
    RANGE_END();   /* block */
    if (c->profile_blocks) PROFILE(0);
    if (c->profile_blocks && blk + 1 >= c->profile_blocks) return 0;   /* profiling window done */
    if (par_rank() == 0 && (blk % (g->nblk / 20 + 1) == 0)) {
      printf("sweep %d     block %ld/%ld  solver %.0f s  stall %.0f s\n", sw, blk + 1, g->nblk,
             st->solver_s, st->stall_s);
      fflush(stdout);
    }
  }
  if (r.have_prev) {
    IoJob wj = { s, NULL, g, w, r.wr + (size_t)r.wr_lo * ps, r.wsig + (size_t)r.wr_lo * pc,
                 r.wr_i0, r.wr_n, 0, 0, 0
               };
    if (do_write(&wj)) return 1;
  }
  par_max(&wave_next);
  if (wave_next > 0) w->wave_max = wave_next;
  return 0;
}

/* Skewed sweep. A block reads its interior at level 0 and writes the band it reached at level ts,
 * shifted left by ts R; every plane written has already been read by an earlier block. */
static int run_sweep_skew(Sweep *w, Store *s, const Grid *g, const Config *c, real gam, real h,
                          int sw, SweepStats *st) {
  const size_t pc = (size_t)grid_plane_cells(g), ps = pc * NV;
  const long R = g->reach, ts = c->tsteps, lo = (ts + 1) * R;
  if (stash_ready(w, g)) return 1;
  Rot r = { w->buf[0], w->buf[1], w->buf[2], w->buf[3], w->sbuf[0], w->sbuf[1], w->sbuf[2],
            0, 0, 0, 0, 0, 0
          };
  int sp[260], sn[260], fr = 0;   /* stash ring slots, tsteps + 1 <= 256 */
  real dt = 0, wave_next = 0;
  memset(st, 0, sizeof *st);
  store_reset_counters(s);
  if (block_read_skew(s, &s->main, g, r.cur, r.csig, 0)) return 1;
  r.cur_lo = lo; r.cur_np = g->kp;
  for (long blk = 0; blk < g->nblk; ++blk) {
    long i0;
    const long nint = grid_block_interior(g, blk, &i0);
    if (blk == 0) {
      real sm = w->wave_max;
      if (c->dt > 0) dt = (real)c->dt;
      else {
        if (sm <= 0) sm = step_wave_max(r.cur, g, lo, lo + nint, gam);
        dt = step_dt_from_wave(sm, h, (real)c->cfl);
      }
      sim_dt = (double)dt;
    }
    RANGE("block");
    if (c->dt <= 0) {
      const real sm = step_wave_max(r.cur, g, lo, lo + nint, gam);
      ++sweep_wave_scans;
      if (sm > wave_next) wave_next = sm;
    }
    const int do_wr = r.have_prev, do_rd = blk + 1 < g->nblk;
    IoJob wj = { s, &w->wr_io, g, w, r.wr + (size_t)r.wr_lo * ps, r.wsig + (size_t)r.wr_lo * pc,
                 r.wr_i0, r.wr_n, 0, 0, 0
               };
    IoJob rj = { s, &w->rd_io, g, w, r.pre, r.psig, 0, 0, blk + 1, 0, 0 };
    if (w->threads_on) {
      if (do_wr) worker_submit(&w->wr_worker, do_write, &wj);
      if (do_rd) worker_submit(&w->rd_worker, do_read_skew, &rj);
    } else {
      wj.io = rj.io = NULL;
      if (do_wr && do_write(&wj)) return 1;
      if (do_rd && do_read_skew(&rj)) return 1;
    }
    const double t_solve = wall();
    if (solve_block_skew(w, g, c, &r, blk, nint, sp, sn, &fr, gam, h, dt, sw < c->nwarm ? c->njac_warm : c->njac))
      return 1;
    const double solve_s = wall() - t_solve;
    st->solver_s += solve_s;
    double join_s = 0;
    if (w->threads_on) {
      RANGE("io_wait");
      const double t_join = wall();
      int rc = 0;
      if (do_wr) rc |= worker_wait(&w->wr_worker);
      if (do_rd) rc |= worker_wait(&w->rd_worker);
      join_s = wall() - t_join;
      st->stall_s += join_s;
      RANGE_END();
      if (rc) return 1;
    }
    if (trace_blocks()) trace_block(sw, blk, t_solve, solve_s, join_s, &rj, do_rd, &wj, do_wr);
    st->io_gib += (double)(nint + (blk == 0 ? ts * R : 0) + (do_wr ? r.wr_n : 0)) * (double)s->slot / (double)(1 << 30);
    const long k0 = blk == 0 ? lo : lo - ts * R, k1 = blk == g->nblk - 1 ? lo + nint : lo + nint - ts * R;
    real *fb = r.wr, *fs = r.wsig;
    r.wr = r.cur; r.wsig = r.csig;
    r.wr_lo = k0; r.wr_i0 = i0 + (k0 - lo); r.wr_n = k1 - k0; r.have_prev = 1;
    r.cur = r.pre; r.csig = r.psig;
    r.pre = fb; r.psig = fs;
    r.cur_lo = lo; r.cur_np = g->kp;
    memcpy(sp, sn, sizeof sp);
    RANGE_END();
    if (par_rank() == 0 && (blk % (g->nblk / 20 + 1) == 0)) {
      printf("sweep %d     block %ld/%ld  solver %.0f s  stall %.0f s\n", sw, blk + 1, g->nblk, st->solver_s, st->stall_s);
      fflush(stdout);
    }
  }
  if (r.have_prev) {
    IoJob wj = { s, NULL, g, w, r.wr + (size_t)r.wr_lo * ps, r.wsig + (size_t)r.wr_lo * pc, r.wr_i0, r.wr_n, 0, 0, 0 };
    if (do_write(&wj)) return 1;
  }
  par_max(&wave_next);
  if (wave_next > 0) w->wave_max = wave_next;
  return 0;
}

static void report(const Store *s, const Grid *g, const Config *c, int sw,
                   double wall_s, const SweepStats *st) {
  const double cs = (double)g->nx * (double)g->ny * (double)g->nz * (double)c->tsteps;
  double occ = 0;
  for (long p = 0; p < g->nz; ++p) occ += (double)s->used[p];
  printf("%-6d %9.2f %10.1f %10.2f %9.2f %11.2f %7.0f%% %8.2f\n", sw, wall_s, st->io_gib,
         st->io_gib / wall_s, st->solver_s, st->solver_s / cs * 1e9,
         100.0 * st->solver_s / wall_s, st->stall_s);
  if (c->codec != CODEC_NONE)
    printf("       fallback %ld/%ld coarsened (%ld to rate mode), worst tol %.1e, "
           "slots %.1f%% full\n", s->coarsened, g->nz, s->rate_fallback, s->worst_tol,
           100.0 * occ / ((double)g->nz * (double)s->slot));
  fflush(stdout);
}

#ifdef SIGR_USE_GPU
/* --gpu-check: time each rank's step kernels alone on a uniform state and report ranks above 1.15x
 * the median. With --gpu-check-max F, stop all ranks if the slowest is above F times the median. */
static int gpu_check(Sweep *w, const Grid *g, const Config *c, real gam) {
  const long pc = grid_plane_cells(g), k0 = g->reach, k1 = w->kp - g->reach;
  if (k1 <= k0) return 0;
  static const double u[NV] = { 1, 0, 0, 0, 2.5 };   /* rho = 1 at rest, p = 1 */
  for (long k = 0; k < w->kp; ++k)
    for (int f = 0; f < NV; ++f) {
      real *q = w->buf[0] + ((size_t)k * NV + (size_t)f) * (size_t)pc;
      for (long i = 0; i < pc; ++i) q[i] = (real)u[f];
    }
  memset(w->sbuf[0], 0, (size_t)w->kp * (size_t)pc * sizeof(real));
  if (gpu_put_slab(&w->gpu, w->buf[0], w->sbuf[0])) return 1;
  const real h = (real)ic_h(g), dt = (real)1e-6;
  if (gpu_step_slab(&w->gpu, g, c, w->kp, k0, k1, gam, h, dt, c->njac) || gpu_sync(&w->gpu)) return 1;   /* warm */
  const double t0 = wall();
  for (int t = 0; t < c->gpu_check; ++t)
    if (gpu_step_slab(&w->gpu, g, c, w->kp, k0, k1, gam, h, dt, c->njac)) return 1;
  if (gpu_sync(&w->gpu)) return 1;
  const int n = par_nranks(), rk = par_rank();
  double *ns = (double *)calloc((size_t)n, sizeof *ns); int *flag = (int *)calloc((size_t)n, sizeof *flag);
  if (!ns || !flag) { free(ns); free(flag); return 1; }
  ns[rk] = (wall() - t0) / c->gpu_check / ((double)(k1 - k0) * (double)g->nxi * (double)g->nyi) * 1e9;
  par_sum(ns, n);
  double med = 0, worst = 0; const int nslow = slow_ranks(ns, n, 1.15, &med, flag);
  for (int i = 0; i < n; ++i) if (ns[i] > worst) worst = ns[i];
  if (rk == 0) printf("gpucheck    %d steps a rank, kernels alone: median %.3f ns/cell-step, slowest %.2fx the median, %d of %d ranks above 1.15x\n",
                        c->gpu_check, med, worst / med, nslow, n);
  if (flag[rk]) {
    char host[64] = "?"; gethostname(host, sizeof host); const int nd = numa_local_node();
    printf("gpucheck    rank %d %s node %d SLOW: %.3f ns/cell-step, %.2fx the median; window %ld planes, node has %.1f GiB in 2 MiB blocks\n",
           rk, host, nd, ns[rk], ns[rk] / med, w->kp, (double)node_free_2m(nd) / (1 << 30));
  }
  fflush(stdout);
  const int stop = c->gpu_check_max > 0 && worst > c->gpu_check_max * med;
  if (stop && rk == 0) fprintf(stderr, "sweep: --gpu-check-max %.2f: the slowest rank is %.2fx the median; stopping\n", c->gpu_check_max, worst / med);
  free(ns); free(flag);
  return stop;
}
#endif

#ifndef SIGR_WAVE
/* Flow statistics of the stored state (--stats-every), read in chunks that overlap by the planes the
 * z differences need. Rank 0 appends to PREFIX.csv and writes histograms to PREFIX.h<sample>.txt;
 * optional x-z slices, boxes and coarse fields go to per-rank .f32 files. */
static int stats_pass(Sweep *w, Store *s, const Grid *g, const Config *c, real gam, int done) {
  const double t0 = wall();
  const real h = (real)ic_h(g);
  const size_t pc = (size_t)grid_plane_cells(g);
  real *slab = w->buf[0], *sig = w->sbuf[0];
  const double dscale = (double)g->nx / (g->turb_lambda > 0 ? g->turb_lambda : 256.0);   /* velocity gradient scale */
  FlowStats f; flow_stats_zero(&f);
  const long ch = checksum_chunk(g, s->gdims), back = s->gdims == 3 ? 4 : 2;
  int nbad_lines = 0;
  FILE *xz = NULL;
  if (c->stats_xz > 0 && c->stats_out && g->ry == g->py / 2) {
    char path[4200]; snprintf(path, sizeof path, "%s.xz%04d.r%05d.f32", c->stats_out, done, par_rank());
    xz = fopen(path, "wb");
    if (!xz) perror(path);
  }
  /* --stats-box: conserved variables of a range of planes, at the steps in --stats-box-steps */
  FILE *bx = NULL; const long b0 = g->nz >= 4096 + c->stats_box ? 4096 : 0, b1 = b0 + c->stats_box < g->nz ? b0 + c->stats_box : g->nz;
  if (c->stats_box > 0 && c->stats_out && c->stats_box_steps && (c->stats_box_ranks <= 0 || (g->rx < c->stats_box_ranks && g->ry < c->stats_box_ranks))) {
    int hit = 0;
    for (const char *q = c->stats_box_steps; q && *q; q = strchr(q, ',') ? strchr(q, ',') + 1 : NULL) if (atol(q) == sim_steps) hit = 1;
    if (hit) { char path[4200]; snprintf(path, sizeof path, "%s.box%04d.r%05d.f32", c->stats_out, done, par_rank()); bx = fopen(path, "wb"); if (!bx) perror(path); }
  }
  /* at a box step, also the mean |omega|^2 over 8^3-cell blocks of the whole domain */
  const size_t cpl = (size_t)(g->nyi >> 3) * (size_t)(g->nxi >> 3); const long cnz = g->nz >> 3;
  float *cws = NULL, *cns = NULL, *cwp = NULL, *cnp = NULL;
  if (c->stats_box > 0 && c->stats_out && c->stats_box_steps && cpl > 0 && cnz > 0) {
    int hit = 0;
    for (const char *q = c->stats_box_steps; q && *q; q = strchr(q, ',') ? strchr(q, ',') + 1 : NULL) if (atol(q) == sim_steps) hit = 1;
    if (hit) {
      cws = (float *)calloc((size_t)cnz * cpl, sizeof *cws); cns = (float *)calloc((size_t)cnz * cpl, sizeof *cns);
      cwp = (float *)malloc((size_t)ch * cpl * sizeof *cwp); cnp = (float *)malloc((size_t)ch * cpl * sizeof *cnp);
      if (!cws || !cns || !cwp || !cnp) { free(cws); free(cns); free(cwp); free(cnp); cws = cns = cwp = cnp = NULL; }
    }
  }
  for (long p = 0; p < g->nz;) {
    const long np = g->nz - p < ch ? g->nz - p : ch;
    const int last = p + np >= g->nz;
    const long adv = last || np <= back ? np : np - back;
    if (store_read(s, NULL, slab, sig, p, np, g)) { if (xz) fclose(xz); if (bx) fclose(bx); return 1; }
    for (long q = 0; bx && q < adv; ++q) if (p + q >= b0 && p + q < b1)
        for (int v = 0; v < NV; ++v) for (long j = g->iy0; j < g->iy0 + g->nyi; ++j)
            fwrite(slab + ((size_t)q * NV + (size_t)v) * pc + (size_t)j * (size_t)g->ax + (size_t)g->ix0, sizeof(real), (size_t)g->nxi, bx);
    const double nb0 = f.s[FS_BAD]; f.bad[0] = -1;
    const long sk1 = last ? np - 1 : adv + 1;
    if (cws && sk1 > 1) {
      memset(cwp, 0, (size_t)(sk1 - 1) * cpl * sizeof *cwp); memset(cnp, 0, (size_t)(sk1 - 1) * cpl * sizeof *cnp);
      flow_stats_slab_coarse(slab, g, 1, sk1, gam, h, dscale, &f, cwp, cnp);
      for (long q = 1; q < sk1; ++q) {
        const long cz = (p + q) >> 3;
        if (cz >= cnz) continue;
        for (size_t e = 0; e < cpl; ++e) { cws[(size_t)cz * cpl + e] += cwp[(size_t)(q - 1) * cpl + e]; cns[(size_t)cz * cpl + e] += cnp[(size_t)(q - 1) * cpl + e]; }
      }
    } else
      flow_stats_slab(slab, g, 1, sk1, gam, h, dscale, &f);
    if (f.s[FS_BAD] > nb0 && f.bad[0] >= 0 && nbad_lines++ < 4) {   /* report a few locations */
      const size_t o = ((size_t)f.bad[0] * NV) * pc + (size_t)f.bad[1] * (size_t)g->ax + (size_t)f.bad[2];
      printf("stats       sample %d rank %d: %.0f cells left out in planes %ld-%ld, one at x %ld y %ld z %ld (rho %.4g, E %.4g)\n", done, par_rank(),
             f.s[FS_BAD] - nb0,
             p, p + np - 1, (long)g->rx * g->nxi + f.bad[2] - g->ix0, (long)g->ry * g->nyi + f.bad[1] - g->iy0, p + f.bad[0], (double)slab[o], (double)slab[o + 4 * pc]);
      fflush(stdout);
    }
    for (long q = 0; xz && q < adv && p + q < c->stats_xz; ++q)
      for (int v = 0; v < NV; ++v)
        fwrite(slab + ((size_t)q * NV + (size_t)v) * pc + (size_t)g->iy0 * (size_t)g->ax + (size_t)g->ix0, sizeof(real), (size_t)g->nxi, xz);
    p += adv;
  }
  if (xz) fclose(xz);
  if (bx) fclose(bx);
  if (cws) {
    for (size_t e = 0; e < (size_t)cnz * cpl; ++e) cws[e] = cns[e] > 0 ? cws[e] / cns[e] : 0;
    char path[4200]; snprintf(path, sizeof path, "%s.coarse%04d.r%05d.f32", c->stats_out, done, par_rank()); FILE *cf = fopen(path, "wb");
    if (cf) { fwrite(cws, sizeof *cws, (size_t)cnz * cpl, cf); fclose(cf); } else perror(path);
    free(cws); free(cns); free(cwp); free(cnp);
  }
  flow_stats_reduce(&f);
  if (!(f.s[FS_N] > 0)) {
    if (!par_rank()) { printf("stats       sample %d step %ld: no cell with positive density and pressure (%.0f left out); stopping\n", done, sim_steps, f.s[FS_BAD]); fflush(stdout); }
    return 1;
  }
  if (par_rank()) return 0;
  const double n = f.s[FS_N], *a = f.s;
  const double rho = a[FS_RHO] / n, p = a[FS_P] / n, th = a[FS_TH] / n, th2 = a[FS_TH2] / n, u2 = a[FS_U2] / n, cm = a[FS_C] / n;
  /* with --mu: dissipation eps = mu (|omega|^2 + (4/3) theta^2) / rho, Re_lambda = u' lambda / nu with
   * u'^2 = |u|^2 / 3 and lambda^2 = 15 nu u'^2 / eps, and Kolmogorov length (nu^3 / eps)^(1/4) */
  const double nuv = c->mu / rho, epsv = c->mu > 0 ? c->mu * (a[FS_W2] / n + 4.0 / 3.0 * th2) / rho : 0, up2 = u2 / 3;
  const double rel = epsv > 0 ? sqrt(up2) * sqrt(15 * nuv * up2 / epsv) / nuv : 0, eta = epsv > 0 ? pow(nuv * nuv * nuv / epsv, 0.25) : 0;
  const double v[] = { (double)done, (double)sim_steps, sim_time, n, rho, sqrt(fabs(a[FS_RHO2] / n - rho * rho)), f.mx[0], -f.mx[1],
                       a[FS_KE] / n, sqrt(u2), sqrt(u2) / cm, sqrt(a[FS_M2] / n), f.mx[5], p, sqrt(fabs(a[FS_P2] / n - p * p)), f.mx[2], -f.mx[3],
                       th, sqrt(th2), a[FS_TH3] / n / pow(th2 > 0 ? th2 : 1, 1.5), a[FS_TH4] / n / (th2 > 0 ? th2 * th2 : 1), -f.mx[4],
                       a[FS_W2] / n, a[FS_PTH] / n, a[FS_E] / n, a[FS_MX] / n, a[FS_MY] / n, a[FS_BAD], a[FS_FLOOR], rel, eta / (double)h, epsv
                     };
  static const char *name = "sample,step,time,cells,rho_mean,rho_rms,rho_max,rho_min,ke,u_rms,mach_t,mach_rms,mach_max,p_mean,p_rms,p_max,p_min,"
                            "dil_mean,dil_rms,dil_skew,dil_flat,dil_min,enstrophy,p_dil,energy,mom_x,mom_y,bad_cells,floor_cells,re_lambda,eta_over_h,eps_visc";
  const int nv = (int)(sizeof v / sizeof *v);
  printf("stats       sample %d step %ld t %.5f: ke %.6f, Mt %.4f, M max %.3f, rho [%.4f, %.4f] rms %.4f, p [%.4f, %.4f], dilatation rms %.4f min %.3f skew %.3f, "
         "enstrophy %.4f, energy %.8f, bad cells %.0f, on a floor %.0f (%.1f s)\n", done, sim_steps, sim_time, v[8], v[10], v[12], v[7], v[6], v[5], v[16], v[15], v[18],
         v[21], v[19], v[22], v[24], a[FS_BAD], a[FS_FLOOR], wall() - t0);
  if (c->mu > 0) printf("stats       sample %d: Re_lambda %.1f, Kolmogorov length %.3f cells (k_max eta %.2f), viscous dissipation %.5f\n", done, rel,
                          eta / (double)h, 3.14159265 * eta / (double)h, epsv);
  fflush(stdout);
  if (c->stats_out) {
    char path[4200]; snprintf(path, sizeof path, "%s.csv", c->stats_out);
    FILE *o = fopen(path, done ? "a" : "w");
    if (o) {
      if (!done) fprintf(o, "%s\n", name);
      for (int i = 0; i < nv; ++i) fprintf(o, "%.10g%c", v[i], i + 1 < nv ? ',' : '\n');
      fclose(o);
    } else perror(path);
    snprintf(path, sizeof path, "%s.h%04d.txt", c->stats_out, done);
    o = fopen(path, "w");
    if (o) {
      fprintf(o, "# sample %d step %ld time %.8g; bin, dilatation/%g lower edge, count, log10(rho) lower edge, count, local Mach lower edge, count\n", done,
              sim_steps, sim_time, dscale);
      for (int i = 0; i < FS_NB; ++i)
        fprintf(o, "%d %.6g %.0f %.6g %.0f %.6g %.0f\n", i, -40.0 + 60.0 * i / FS_NB, f.hd[i], -2.0 + 4.0 * i / FS_NB, f.hr[i], 5.0 * i / FS_NB, f.hm[i]);
      fclose(o);
    } else perror(path);
  }
  return 0;
}
#endif

int sweep_run(Sweep *w, Store *s, const Grid *g, const Config *c, real gam, int nsweeps,
              double *out_checksum, double *out_l2, int verbose) {
  (void)ic_threads(config_threads(c, 1));
  step_scan_visc(step_scan_K(c, ic_h(g), (double)gam)); step_scan_sum(c->cfl_sum);
  if (c->profile_blocks) PROFILE(0);
  if (bringup(w, s, g, c)) return 1;
  if (c->placement) {   /* report the NUMA placement of the buffers */
    const int nd = numa_local_node(), rk = par_rank();
    char host[64] = "?"; gethostname(host, sizeof host);
    char line[640];
    if (rk % 4 == 0) { node_mem_line(line, sizeof line); printf("mem %s after:%s\n", host, line); }
    const double fh = pages_on_node(w->buf[0], (long)w->kp * NV * grid_plane_cells(g) * (long)sizeof(real), nd, 512);
#ifdef SIGR_USE_GPU
    const double fd = w->gpu_on ? pages_on_node(w->gpu.q, (long)w->gpu.nq * (long)sizeof(real), nd, 512) : -1;
#else
    const double fd = -1;
#endif
    printf("placement   rank %d %s node %d: host slab %s local, device state %s local\n", rk, host, nd,
           fh < 0 ? "?" : (fh > 0.995 ? "100%" : "<100%"), fd < 0 ? "?" : (fd > 0.995 ? "100%" : "<100%"));
    if (fh >= 0 && fh <= 0.995) printf("placement   rank %d: host slab %.1f%% local\n", rk, 100 * fh);
    if (fd >= 0 && fd <= 0.995) printf("placement   rank %d: device state %.1f%% local\n", rk, 100 * fd);
    fflush(stdout);
  }
#ifdef SIGR_USE_GPU
  if (w->gpu_on && c->gpu_check > 0 && gpu_check(w, g, c, gam)) return 1;
#endif
  const real h = (real)ic_h(g);
  if (verbose) {
    printf("\nio: %s, slot %ld B, %s\n", s->direct ? "O_DIRECT" : "buffered", s->slot,
           w->threads_on ? "overlapped" : "serial");
    printf("%-6s %9s %10s %10s %9s %11s %8s %8s\n", "sweep", "wall_s", "io_GiB",
           "io_GiB/s", "solver_s", "ns/cell/st", "overlap", "io_stall");
  }
  struct rusage ru0, ru1;
#ifndef SIGR_WAVE
  if (c->stats_every > 0 && !c->profile_blocks && stats_pass(w, s, g, c, gam, 0)) return 1;
#endif
  for (int sw = 0; sw < nsweeps; ++sw) {
    SweepStats st;
    getrusage(RUSAGE_SELF, &ru0);
    const double t0 = wall();
    if ((g->skew ? run_sweep_skew : run_sweep)(w, s, g, c, gam, h, sw, &st)) return 1;
    sim_time += sim_dt * (double)c->tsteps; sim_steps += c->tsteps;
    getrusage(RUSAGE_SELF, &ru1);
    if (verbose) report(s, g, c, sw, wall() - t0, &st);
    if (verbose)
      printf("faults      minor %ld, major %ld, ctx-switches vol %ld invol %ld, max RSS %.1f GiB\n",
             ru1.ru_minflt - ru0.ru_minflt, ru1.ru_majflt - ru0.ru_majflt, ru1.ru_nvcsw - ru0.ru_nvcsw,
             ru1.ru_nivcsw - ru0.ru_nivcsw, (double)ru1.ru_maxrss / (1 << 20));
#ifdef SIGR_USE_GPU
    if (w->gpu_on) {
      double ss[2]; gpu_step_stats(ss);
      printf("rank%d       put %.1f exch %.1f step %.1f get %.1f | gpu span %.1f s, host enqueue %.1f s, io_wait %.1f s\n",
             par_rank(), sb_put, sb_exch, sb_step, sb_get, ss[1], ss[0], st.stall_s);
      fflush(stdout);
    }
#endif
    if (verbose) {
      printf("phases      solve_block: put %.1f, exchange %.1f, step %.1f, get %.1f s", sb_put, sb_exch, sb_step, sb_get);
#ifdef SIGR_USE_GPU
      if (w->gpu_on) {
        double e[7]; gpu_exchange_phases(e);
        printf("\n            exchange: pack %.1f, d2h %.1f, wait %.1f, mpi %.1f, h2d %.1f, unpack %.1f s, %.1f GB packed",
               e[0], e[1], e[6], e[2], e[3], e[4], e[5] / 1e9);
        double ov[2]; gpu_overlap_stats(ov);
        printf("\n            overlapped exchange: %.1f s alongside %.1f s of core compute", ov[0], ov[1]);
        double wb[16]; gpu_wait_by(wb);
        printf("\n            wait by step (x,y):");
        for (int i = 0; i < c->tsteps && i < 8; ++i) printf("  t%d %.2f,%.2f", i, wb[i * 2], wb[i * 2 + 1]);
      }
#endif
      printf("\n"); fflush(stdout);
    }
#ifndef SIGR_WAVE
    if (c->stats_every > 0 && !c->profile_blocks && ((sw + 1) % c->stats_every == 0 || sw + 1 == nsweeps)) {
      const double ts = wall();
      if (stats_pass(w, s, g, c, gam, sw + 1)) return 1;
      if (verbose) { printf("stats       pass %.1f s\n", wall() - ts); fflush(stdout); }
    }
#endif
    sb_put = sb_exch = sb_step = sb_get = 0;
    if (c->profile_blocks) return 0;
  }

  /* Checksum and L2 of the interior; skipped above 2e10 points unless --checksum is given. */
  const double total_pts = (double)g->nz * (double)g->nxi * (double)g->nyi * (double)par_nranks();
  if (c->checksum == 0 || (c->checksum < 0 && total_pts > 2e10)) {
    if (out_checksum) *out_checksum = NAN;
    if (out_l2) *out_l2 = NAN;
    return 0;
  }
  const size_t pc = (size_t)grid_plane_cells(g);
  real *slab = w->buf[0], *sig = w->sbuf[0];
  long double sum = 0, sq = 0;
  for (long p = 0; p < g->nz;) {
    const long ch = checksum_chunk(g, s->gdims), np = g->nz - p < ch ? g->nz - p : ch;
    if (store_read(s, NULL, slab, sig, p, np, g)) return 1;
    for (long q = 0; q < np; ++q)
      for (int v = 0; v < NV; ++v)
        SIGR_FOR_INTERIOR(*g, j, i) {
        const long double x = slab[((size_t)q * NV + (size_t)v) * pc + (size_t)j * (size_t)g->ax + (size_t)i];
        sum += x; sq += x * x;
      }
    p += np;
  }
  double agg[2] = { (double)sum, (double)sq };
  par_sum(agg, 2);
  if (out_checksum) *out_checksum = agg[0];
  if (out_l2) *out_l2 = sqrt(agg[1]);
  return 0;
}
