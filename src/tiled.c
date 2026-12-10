/* x-y tiled streaming. The file holds two generations of [subtile column][z] slots of q x q subtile planes;
 * each tile visit reads generation g with its halo, advances tsteps steps on a shrinking valid region,
 * and writes its interior to generation g^1, so neighbouring tiles always read old data. */
#define _GNU_SOURCE
#include "tiled.h"
#include "io.h"
#include "kernels.h"
#include "solver.h"
#include <errno.h>
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>
#ifdef SIGR_USE_GPU
#include "gpu.h"
#endif

#define BATCH 16

/* codec worker thread-seconds per phase, summed over threads */
static double ph_pread, ph_decode, ph_scatter, ph_gather, ph_encode, ph_pwrite;
static pthread_mutex_t ph_mx = PTHREAD_MUTEX_INITIALIZER;
static void ph_add(double *a, double dt) { pthread_mutex_lock(&ph_mx); *a += dt; pthread_mutex_unlock(&ph_mx); }

typedef struct TStore {
  int fd, gen;                 /* gen holds the current state */
  long q, nsx, nsy, ncol, nz, slot;
  CodecState k;
  float *tol; unsigned *sizes; /* [2][ncol][nz], sizes also x NSTORE */
} TStore;

/* Codec staging buffers for one reader or one writer. */
typedef struct TIO { int nt; char **cbuf; real **pack; Pool pool; } TIO;

static size_t tidx(const TStore *s, int gen, long col, long z) { return ((size_t)gen * (size_t)s->ncol + (size_t)col) * (size_t)s->nz + (size_t)z; }

static int io_at(int fd, void *buf, size_t n, off_t off, int write) {
  char *p = (char *)buf;
  while (n) {
    const ssize_t r = write ? pwrite(fd, p, n, off) : pread(fd, p, n, off);
    if (r <= 0) { fprintf(stderr, "tiled: %s at %lld (%zu B): %s\n", write ? "pwrite" : "pread", (long long)off, n, strerror(errno)); return 1; }
    p += r; off += r; n -= (size_t)r;
  }
  return 0;
}

static void tio_close(TIO *io) {
  pool_stop(&io->pool);
  for (int i = 0; i < io->nt; ++i) { if (io->cbuf) io_free(io->cbuf[i]); if (io->pack) io_free(io->pack[i]); }
  free(io->cbuf); free(io->pack);
  memset(io, 0, sizeof *io);
}

static int tio_open(TIO *io, const TStore *s, int nt) {
  memset(io, 0, sizeof *io);
  io->nt = nt < 1 ? 1 : nt; io->cbuf = (char **)calloc((size_t)io->nt, sizeof *io->cbuf); io->pack = (real **)calloc((size_t)io->nt, sizeof *io->pack);
  if (!io->cbuf || !io->pack) return 1;
  for (int i = 0; i < io->nt; ++i) {
    io->cbuf[i] = (char *)io_alloc((size_t)s->slot * BATCH);
    io->pack[i] = (real *)io_alloc((size_t)s->q * (size_t)s->q * NSTORE * sizeof(real));
    if (!io->cbuf[i] || !io->pack[i]) { tio_close(io); return 1; }
  }
  if (io->nt > 1 && pool_start(&io->pool, io->nt)) fprintf(stderr, "tiled: codec pool failed, single-threaded\n");
  return 0;
}

static void ts_close(TStore *s) {
  if (s->fd > 0) close(s->fd);
  free(s->tol); free(s->sizes);
  memset(s, 0, sizeof *s);
}

static int ts_open(TStore *s, const Config *c, long nxi, long nyi, long nz, long q) {
  memset(s, 0, sizeof *s);
  s->q = q; s->nsx = nxi / q; s->nsy = nyi / q; s->ncol = s->nsx * s->nsy; s->nz = nz;
  {
    Config c6 = *c; c6.store_sigma = 1;          /* all six fields are stored */
    if (codec_init(&s->k, &c6, q * q * NSTORE * (long)sizeof(real))) return 1;
  }
  s->slot = s->k.slot;
  const double bytes = 2.0 * (double)s->ncol * (double)nz * (double)s->slot;
  s->fd = open(c->path, O_RDWR | O_CREAT | O_TRUNC | (c->direct ? O_DIRECT : 0), 0644);
  if (s->fd < 0) { fprintf(stderr, "tiled: open %s: %s\n", c->path, strerror(errno)); return 1; }
  if (ftruncate(s->fd, (off_t)bytes) != 0) { fprintf(stderr, "tiled: ftruncate %.1f GiB: %s\n", bytes / (1 << 30), strerror(errno)); ts_close(s); return 1; }
  const size_t nidx = (size_t)2 * (size_t)s->ncol * (size_t)nz;
  s->tol = (float *)calloc(nidx, sizeof *s->tol); s->sizes = (unsigned *)calloc(nidx * NSTORE, sizeof *s->sizes);
  if (!s->tol || !s->sizes) { ts_close(s); return 1; }
  return 0;
}

typedef struct Seg { long col, z0, n, kb, oy, ox; } Seg;   /* n planes of column col from z0, to slab plane kb at (oy,ox) */
typedef struct Task { TStore *s; TIO *io; int write, gen; real *slab, *sig; long P; const Seg *seg; long nseg; } Task;

static void scatter(real *slab, real *sig, long P, long kk, long oy, long ox, const real *pack, long q) {
  const size_t gpc = (size_t)P * (size_t)P;
  for (int f = 0; f < NSTORE; ++f) {
    real *d = f < NV ? slab + ((size_t)kk * NV + (size_t)f) * gpc : sig + (size_t)kk * gpc;
    for (long j = 0; j < q;
         ++j) memcpy(d + (size_t)(oy + j) * (size_t)P + (size_t)ox, pack + ((size_t)f * (size_t)q + (size_t)j) * (size_t)q, (size_t)q * sizeof(real));
  }
}

static void gather(const real *slab, const real *sig, long P, long kk, long oy, long ox, real *pack, long q) {
  const size_t gpc = (size_t)P * (size_t)P;
  for (int f = 0; f < NSTORE; ++f) {
    const real *d = f < NV ? slab + ((size_t)kk * NV + (size_t)f) * gpc : sig + (size_t)kk * gpc;
    for (long j = 0; j < q;
         ++j) memcpy(pack + ((size_t)f * (size_t)q + (size_t)j) * (size_t)q, d + (size_t)(oy + j) * (size_t)P + (size_t)ox, (size_t)q * sizeof(real));
  }
}

static int seg_shard(void *p, int tid, int nt) {
  Task *t = (Task *)p; TStore *s = t->s; const long q = s->q;
  char *cb = t->io->cbuf[tid]; real *pack = t->io->pack[tid];
  for (long si = tid; si < t->nseg; si += nt) {
    const Seg *g = &t->seg[si];
    for (long d = 0; d < g->n; d += BATCH) {
      const long m = g->n - d < BATCH ? g->n - d : BATCH;
      const off_t off = (off_t)tidx(s, t->gen, g->col, g->z0 + d) * (off_t)s->slot;
      double tp = wall();
      if (!t->write && io_at(s->fd, cb, (size_t)m * (size_t)s->slot, off, 0)) return 1;
      if (!t->write) ph_add(&ph_pread, wall() - tp);
      for (long i = 0; i < m; ++i) {
        const size_t ix = tidx(s, t->gen, g->col, g->z0 + d + i);
        char *slot = cb + (size_t)i * (size_t)s->slot;
        if (!t->write) {
          double t1 = wall();
          if (codec_decode_plane(&s->k, pack, slot, q, q, &s->sizes[ix * NSTORE], s->tol[ix])) return 1;
          double t2 = wall(); ph_add(&ph_decode, t2 - t1);
          scatter(t->slab, t->sig, t->P, g->kb + d + i, g->oy, g->ox, pack, q); ph_add(&ph_scatter, wall() - t2);
        } else {
          float tu = 0; unsigned *sz = &s->sizes[ix * NSTORE];
          double t1 = wall();
          gather(t->slab, t->sig, t->P, g->kb + d + i, g->oy, g->ox, pack, q);
          double t2 = wall(); ph_add(&ph_gather, t2 - t1);
          if (codec_encode_plane(&s->k, pack, slot, q, q, sz, &tu)) return 1;
          ph_add(&ph_encode, wall() - t2);
          long total = 0;
          for (int v = 0; v < NSTORE; ++v) total += sz[v];
          if (s->k.mode == CODEC_NONE) total = s->slot;
          if (total > s->slot) { fprintf(stderr, "tiled: subtile plane wrote %ld > slot %ld\n", total, s->slot); return 1; }
          memset(slot + total, 0, (size_t)(s->slot - total));
          s->tol[ix] = tu;
        }
      }
      if (t->write) { tp = wall(); if (io_at(s->fd, cb, (size_t)m * (size_t)s->slot, off, 1)) return 1; ph_add(&ph_pwrite, wall() - tp); }
    }
  }
  return 0;
}

static int ts_run(TStore *s, TIO *io, int write, int gen, real *slab, real *sig, long P, const Seg *seg, long nseg) {
  Task t = { s, io, write, gen, slab, sig, P, seg, nseg };
  return io->nt > 1 ? pool_run(&io->pool, seg_shard, &t) : seg_shard(&t, 0, 1);
}

static long pmod(long a, long n) { return ((a % n) + n) % n; }

typedef struct IoJob { TStore *s; TIO *io; int write, gen; real *slab, *sig; long P; const Seg *seg; long nseg; } IoJob;
static int do_job(void *p) { IoJob *j = (IoJob *)p; return ts_run(j->s, j->io, j->write, j->gen, j->slab, j->sig, j->P, j->seg, j->nseg); }

/* File segments of visit v = (z-block, tile): its padded read and its interior write. */
static long visit_read_segs(const TStore *s, long v, long nz, long tzu, long half, long nr, long nb, long np, long q, long ntile, long tpx, Seg *seg) {
  const long blk = v / ntile, tl = v % ntile, ty = tl / tpx, tx = tl % tpx, i0 = blk * tzu, nint = nz - i0 < tzu ? nz - i0 : tzu, npz = nint + 2 * half;
  long ns = 0;
  for (long iy = 0; iy < np; ++iy) for (long ix = 0; ix < np; ++ix) {
      const long col = pmod(ty * nb - nr + iy, s->nsy) * s->nsx + pmod(tx * nb - nr + ix, s->nsx);
      for (long done = 0; done < npz;) {
        const long src = pmod(i0 - half + done, nz); long run = nz - src;
        if (run > npz - done) run = npz - done;
        seg[ns++] = (Seg) { col, src, run, done, iy * q, ix * q }; done += run;
      }
    }
  return ns;
}

static long visit_write_segs(const TStore *s, long v, long nz, long tzu, long half, long nr, long nb, long q, long ntile, long tpx, Seg *seg) {
  const long blk = v / ntile, tl = v % ntile, ty = tl / tpx, tx = tl % tpx, i0 = blk * tzu, nint = nz - i0 < tzu ? nz - i0 : tzu;
  long ns = 0;
  for (long iy = nr; iy < nr + nb; ++iy) for (long ix = nr; ix < nr + nb; ++ix)
      seg[ns++] = (Seg) { (ty * nb + iy - nr) * s->nsx + (tx * nb + ix - nr), i0, nint, half, iy * q, ix * q };
  return ns;
}

int tiled_run(const Config *c, int nranks, int rank) {
  const real gam = (real)1.4;
  if (nranks != 1) { fprintf(stderr, "tiled: single rank only for now\n"); return 1; }
  if (!(c->dt > 0)) { fprintf(stderr, "tiled: needs a fixed --dt\n"); return 1; }
  if (c->sigma_burnin > 0) { fprintf(stderr, "tiled: --sigma-burnin is not supported\n"); return 1; }
  if (c->reuse) { fprintf(stderr, "tiled: --reuse is not supported yet\n"); return 1; }
  if (!c->path) { fprintf(stderr, "tiled: --path is required\n"); return 1; }
  Grid g;
  if (grid_init_incore(&g, c, 1, 0)) return 1;
  const long q = c->tile_q > 0 ? c->tile_q : 128, b = c->tile, nx = g.nxi, ny = g.nyi, nz = c->nz;
  if (q % 4 || b % q || nx % q || ny % q || nx != ny || nx % b) {
    fprintf(stderr, "tiled: need q %% 4 == 0, tile %% q == 0, a square rank cross-section a multiple of q and of the tile (nx %ld ny %ld q %ld tile %ld)\n", nx, ny,
            q, b);
    return 1;
  }
  const int reach = g.reach, ts = c->tsteps;
  const long R = (long)reach * ts, half = R, nr = (R + q - 1) / q, nb = b / q, np = nb + 2 * nr, P = np * q;
  const long per_cell = WINDOW_REALS_PER_CELL + (c->use_gpu ? DEVICE_REALS_PER_CELL : 0);
  const long window = ((long)c->hbm_mib * (1L << 20)) / (P * P * per_cell * (long)sizeof(real));
  const long tz = window - 2 * half;
  if (nz < 2 * half + 1) { fprintf(stderr, "tiled: nz=%ld thinner than the %ld-plane z halo\n", nz, 2 * half); return 1; }
  if (tz < half) { fprintf(stderr, "tiled: window %ld planes of %ld^2 is below the exactness bound tz >= reach*tsteps = %ld (raise --hbm-mib or lower --tile/--tsteps)\n", window, P, half); return 1; }
  const long tzu = tz < nz ? tz : nz, nblk = (nz + tzu - 1) / tzu, kp = tzu + 2 * half;
  const int nt = config_threads(c, 2);
  TStore s; TIO rio, wio;
  if (ts_open(&s, c, nx, ny, nz, q) || tio_open(&rio, &s, nt) || tio_open(&wio, &s, nt)) return 1;
  if (codec_background_from_ic(&s.k, &g, c, gam)) return 1;
  sigma_set_zper(0);   /* z periodicity comes from the reads */
  const double hcell = ic_h(&g); const real h = (real)hcell, dt = (real)c->dt;

  printf("grid        %ld x %ld x %ld = %.3f G cells (1 rank, %s)\n", nx, ny, nz, (double)nx * (double)ny * (double)nz / 1e9, c->use_gpu ? "gpu" : "cpu");
  printf("tiling      tile %ld^2 (%ld x %ld subtiles of %ld^2), pad %ld^2, %ld planes a slab (tz %ld + 2x%ld), %ld z-blocks, %ld tiles, %d steps a trip\n",
         b, nb, nb, q, P, kp, tzu, half, nblk, (nx / b) * (ny / b), ts);
  printf("store       2 generations, slot %ld B a subtile plane (%.2f B/cell), %.1f GiB\n", s.slot, (double)s.slot / (double)(q * q),
         2.0 * (double)s.ncol * (double)nz * (double)s.slot / (1 << 30));
  printf("redundancy  x-y %.3fx read, trip z %.3fx\n", (double)(P * P) / (double)(b * b), (double)kp / (double)tzu);
  fflush(stdout);

  /* layout: initial condition into generation 0 */
  {
    Grid gl = g; gl.ax = nx; gl.ay = ny; gl.ix0 = gl.iy0 = 0; gl.gx = 0;
    const long chunk = 16;
    real *tmp = (real *)io_alloc((size_t)chunk * NV * (size_t)nx * (size_t)ny * sizeof(real));
    real *tsg = (real *)io_alloc((size_t)chunk * (size_t)nx * (size_t)ny * sizeof(real));
    Seg *seg = (Seg *)malloc(sizeof(Seg) * (size_t)s.ncol);
    if (!tmp || !tsg || !seg) { fprintf(stderr, "tiled: layout out of memory\n"); return 1; }
    (void)ic_threads(config_threads(c, 1));
    const double t0 = wall();
    for (long p = 0; p < nz; p += chunk) {
      const long n = nz - p < chunk ? nz - p : chunk;
      ic_fill(tmp, &gl, p, n, 0, gam);
      memset(tsg, 0, (size_t)n * (size_t)nx * (size_t)ny * sizeof(real));
      for (long sy = 0; sy < s.nsy; ++sy) for (long sx = 0; sx < s.nsx; ++sx) seg[sy * s.nsx + sx] = (Seg) { sy * s.nsx + sx, p, n, 0, sy * q, sx * q };
      if (ts_run(&s, &wio, 1, 0, tmp, tsg, nx, seg, s.ncol)) return 1;
    }
    printf("layout      %.1f s\n", wall() - t0); fflush(stdout);
    io_free(tmp); io_free(tsg); free(seg);
  }
  s.gen = 0;

  /* sweeps: read the next tile and write the previous one while the current one solves */
  Grid gt = g; gt.ax = gt.ay = P; gt.ix0 = gt.iy0 = 0; gt.nxi = gt.nyi = P; gt.gx = 0; gt.px = gt.py = 1; gt.zper = 1; gt.zslab_wrap = 0; gt.tz = tzu; gt.kp = kp;
  gt.nblk = nblk;
  const size_t pc = (size_t)P * (size_t)P, nq = (size_t)kp * NV * pc, ncell = (size_t)kp * pc;
  real *bs[3], *bg[3];
  for (int i = 0; i < 3; ++i) { bs[i] = (real *)io_alloc(nq * sizeof(real)); bg[i] = (real *)io_alloc(ncell * sizeof(real)); if (!bs[i] || !bg[i]) { fprintf(stderr, "tiled: out of memory for the slab buffers\n"); return 1; } }
  real *scr = NULL, *div = NULL, *sgn = NULL, *bb = NULL;
#ifdef SIGR_USE_GPU
  GpuState G;
  if (c->use_gpu) { if (!gpu_present() || gpu_alloc(&G, &gt, kp)) { fprintf(stderr, "tiled: no usable device\n"); return 1; } }
  else
#endif
  {
    scr = (real *)calloc(nq, sizeof(real)); div = (real *)calloc(nq, sizeof(real)); sgn = (real *)calloc(ncell, sizeof(real));
    bb = (real *)calloc(ncell, sizeof(real));
    if (!scr || !div || !sgn || !bb) { fprintf(stderr, "tiled: out of memory\n"); return 1; }
  }
  const size_t nsegmax = (size_t)np * (size_t)np * (size_t)((kp + nz - 1) / nz + 2);
  Seg *rseg = (Seg *)malloc(sizeof(Seg) * nsegmax), *wseg = (Seg *)malloc(sizeof(Seg) * nsegmax);
  if (!rseg || !wseg) return 1;
  const long tpx = nx / b, ntile = tpx * (ny / b), nvisit = nblk * ntile;
  Worker rdw, wrw; int threads_on = config_io_overlap(c);
  if (threads_on && (worker_start(&rdw) || worker_start(&wrw))) { fprintf(stderr, "tiled: could not start the I/O workers\n"); return 1; }
  int rc = 0;
  for (int sw = 0; sw < c->sweeps && !rc; ++sw) {
    const int njac = sw < c->nwarm ? c->njac_warm : c->njac;
    double t_sv = 0, t_stall = 0, t_first = 0; const double t_sw = wall();
    real *cur = bs[0], *csg = bg[0], *pre = bs[1], *psg = bg[1], *wr = bs[2], *wsg = bg[2];
    long wr_v = -1;
    {
      const long ns = visit_read_segs(&s, 0, nz, tzu, half, nr, nb, np, q, ntile, tpx, rseg);
      const double t0 = wall();
      if (ts_run(&s, &rio, 0, s.gen, cur, csg, P, rseg, ns)) rc = 1; t_first = wall() - t0;
    }
    for (long v = 0; v < nvisit && !rc; ++v) {
      const long blk = v / ntile, i0 = blk * tzu, nint = nz - i0 < tzu ? nz - i0 : tzu, npz = nint + 2 * half;
      IoJob rj = { &s, &rio, 0, s.gen, pre, psg, P, rseg, 0 }, wj = { &s, &wio, 1, s.gen ^ 1, wr, wsg, P, wseg, 0 };
      const int do_rd = v + 1 < nvisit, do_wr = wr_v >= 0;
      if (do_rd) rj.nseg = visit_read_segs(&s, v + 1, nz, tzu, half, nr, nb, np, q, ntile, tpx, rseg);
      if (do_wr) wj.nseg = visit_write_segs(&s, wr_v, nz, tzu, half, nr, nb, q, ntile, tpx, wseg);
      if (threads_on) { if (do_rd) worker_submit(&rdw, do_job, &rj); if (do_wr) worker_submit(&wrw, do_job, &wj); }
      else { if (do_rd && do_job(&rj)) rc = 1; if (do_wr && do_job(&wj)) rc = 1; }
      double t = wall();
#ifdef SIGR_USE_GPU
      if (c->use_gpu && gpu_put_slab(&G, cur, csg)) rc = 1;
#endif
      for (int st = 0; st < ts && !rc; ++st) {
        Grid gs = gt; const long m = (long)reach * (st + 1); gs.ix0 = gs.iy0 = m; gs.nxi = gs.nyi = P - 2 * m;
        long k0 = half - (long)(ts - 1 - st) * reach, k1 = half + nint + (long)(ts - 1 - st) * reach;
        if (k0 < 0) k0 = 0;
        if (k1 > npz) k1 = npz;
        if (k1 <= k0) continue;
#ifdef SIGR_USE_GPU
        if (c->use_gpu) { int ex = 0; gpu_set_step(st); if (gpu_step_slab_ex(&G, &gs, c, npz, k0, k1, gam, h, dt, njac, 0, &ex)) rc = 1; continue; }
#endif
        step_slab(cur, scr, div, csg, sgn, bb, &gs, c, npz, k0, k1, gam, h, dt, njac);
      }
#ifdef SIGR_USE_GPU
      if (c->use_gpu && !rc && gpu_get_slab(&G, cur, csg)) rc = 1;
#endif
      t_sv += wall() - t; t = wall();
      if (threads_on) { if (do_rd) rc |= worker_wait(&rdw); if (do_wr) rc |= worker_wait(&wrw); }
      t_stall += wall() - t;
      /* rotate: result -> writer, prefetch -> current, written -> prefetch */
      real *fs = wr, *fg = wsg; wr = cur; wsg = csg; wr_v = v; cur = pre; csg = psg; pre = fs; psg = fg;
    }
    if (!rc && wr_v >= 0) {
      const long ns = visit_write_segs(&s, wr_v, nz, tzu, half, nr, nb, q, ntile, tpx, wseg);
      const double t0 = wall();
      if (ts_run(&s, &wio, 1, s.gen ^ 1, wr, wsg, P, wseg, ns)) rc = 1; t_stall += wall() - t0;
    }
    s.gen ^= 1;
    const double el = wall() - t_sw;
    printf("  io threads %d+%d: thread-seconds  pread %.1f  decode %.1f  scatter %.1f | gather %.1f  encode %.1f  pwrite %.1f\n", rio.nt, wio.nt, ph_pread,
           ph_decode, ph_scatter, ph_gather, ph_encode, ph_pwrite);
    ph_pread = ph_decode = ph_scatter = ph_gather = ph_encode = ph_pwrite = 0;
    printf("sweep %-4d  %.2f s  solve %.2f  io stall %.2f (first read %.2f)   %.3f ns/cell/step, %.3f Gpts/s\n", sw, el, t_sv, t_stall, t_first,
           el * 1e9 / ((double)nx * (double)ny * (double)nz * ts), (double)nx * (double)ny * (double)nz * ts / el / 1e9);
    fflush(stdout);
  }
  if (threads_on) { worker_stop(&rdw); worker_stop(&wrw); }

  /* dump: raw fp64 primitives, as the other paths */
  if (!rc && c->dump) {
    const size_t gp = (size_t)nx * (size_t)ny; const long chunk = 16;
    real *tmp = (real *)io_alloc((size_t)chunk * NV * gp * sizeof(real)), *tsg = (real *)io_alloc((size_t)chunk * gp * sizeof(real));
    double *all = (double *)malloc((size_t)NV * (size_t)nz * gp * sizeof(double)); Seg *sg = (Seg *)malloc(sizeof(Seg) * (size_t)s.ncol);
    if (!tmp || !tsg || !all || !sg) { fprintf(stderr, "tiled: dump out of memory\n"); rc = 1; }
    for (long p = 0; p < nz && !rc; p += chunk) {
      const long n = nz - p < chunk ? nz - p : chunk;
      for (long sy = 0; sy < s.nsy; ++sy) for (long sx = 0; sx < s.nsx; ++sx) sg[sy * s.nsx + sx] = (Seg) { sy * s.nsx + sx, p, n, 0, sy * q, sx * q };
      if (ts_run(&s, &rio, 0, s.gen, tmp, tsg, nx, sg, s.ncol)) { rc = 1; break; }
      for (long k = 0; k < n; ++k) for (size_t cell = 0; cell < gp; ++cell) {
          real qq[NV], pr[NV];
          for (int w = 0; w < NV; ++w) qq[w] = tmp[((size_t)k * NV + (size_t)w) * gp + cell];
          prim_from_cons(qq, gam, pr);
          for (int w = 0; w < NV; ++w) all[((size_t)w * (size_t)nz + (size_t)(p + k)) * gp + cell] = (double)pr[w];
        }
    }
    if (!rc) { FILE *f = fopen(c->dump, "wb"); if (!f || fwrite(all, sizeof(double), (size_t)NV * (size_t)nz * gp, f) != (size_t)NV * (size_t)nz * gp) { perror("dump"); rc = 1; } if (f) fclose(f); }
    io_free(tmp); io_free(tsg); free(all); free(sg);
  }
#ifdef SIGR_USE_GPU
  if (c->use_gpu) gpu_free(&G);
#endif
  for (int i = 0; i < 3; ++i) { io_free(bs[i]); io_free(bg[i]); }
  free(scr); free(div); free(sgn); free(bb); free(rseg); free(wseg);
  tio_close(&rio); tio_close(&wio); ts_close(&s);
  (void)rank;
  return rc;
}
