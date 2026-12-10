/* Driver. Runs the in-memory reference, the streamed solver (--stream: state on flash, slabs
 * through memory), the tiled path (--tile) or the GPU-resident path (--resident). */
#include "core.h"
#include "numamem.h"
#include <unistd.h>
#include "kernels.h"
#include "solver.h"
#include "io.h"
#include "pipeline.h"
#include "tiled.h"
#include "power.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#ifdef USE_MPI
#include <mpi.h>
#endif
#ifdef SIGR_USE_GPU
#include "gpu.h"
#include "gpu_zfp.h"
#endif

static const real GAM = (real)1.4;

/* Writes field v of one plane, interior only, as fp64 primitives (file layout [v][k][j][i]).
 * The pressure excludes Sigma. */
static int dump_plane(FILE *f, const real *plane, const Grid *g, int v, double *row) {
  const size_t pc = (size_t)g->ay * (size_t)g->ax;
  size_t o = 0;
  SIGR_FOR_INTERIOR(*g, j, i) {
    real qq[NV], pr[NV];
    for (int w = 0; w < NV; ++w) qq[w] = plane[(size_t)w * pc + (size_t)j * (size_t)g->ax + (size_t)i];
#ifdef SIGR_WAVE
    for (int w = 0; w < NV; ++w) pr[w] = qq[w];
#else
    prim_from_cons(qq, GAM, pr);
#endif
    row[o++] = (double)pr[v];
  }
  return fwrite(row, sizeof *row, o, f) != o;
}

/* Memory placement before allocation: --numa-reclaim evicts page cache from the local NUMA node,
 * --hbm-auto lowers --hbm-mib to the free memory (minimum over ranks), --placement-report logs it. */
static int numa_prepare(Config *cfgp, int rank) {
#define cfg (*cfgp)

  const int nd = numa_local_node();
  char host[64] = "?"; gethostname(host, sizeof host);
  char line[640];
  if (cfg.placement && rank % 4 == 0) { node_mem_line(line, sizeof line); printf("mem %s before:%s\n", host, line); fflush(stdout); }
  if (cfg.numa_reclaim) {
    NodeMem m0, m1; node_meminfo(nd, &m0);
    const double t0 = wall();
    const long got = numa_reclaim(nd, cfg.hbm_mib * (1L << 20) + (8L << 30));
    node_meminfo(nd, &m1);
    printf("reclaim     rank %d %s node %d: touched %.1f GiB in %.1f s; free %.1f -> %.1f GiB, page cache %.1f -> %.1f GiB\n",
           rank, host, nd, (double)got / (1 << 30), wall() - t0, (double)m0.free / (1 << 30), (double)m1.free / (1 << 30),
           (double)m0.file / (1 << 30), (double)m1.file / (1 << 30));
    fflush(stdout);
  }
  if (cfg.hbm_auto) {
    NodeMem m; node_meminfo(nd, &m);
    const long f2 = node_free_2m(nd);
    long mib = hbm_auto2m_mib(cfg.hbm_mib, m.free, f2 < 0 ? m.free : f2, 6L << 30, 2L << 30,
                              WINDOW_REALS_PER_CELL + (cfg.use_gpu ? DEVICE_REALS_PER_CELL : 0),
                              cfg.use_gpu ? DEVICE_REALS_PER_CELL : WINDOW_REALS_PER_CELL), mine = mib;
    par_min_long(&mib);
    if (mine == mib && mib < cfg.hbm_mib)
      printf("hbm-auto    rank %d %s node %d has %.1f GiB free, %.1f GiB in 2 MiB blocks: --hbm-mib %ld -> %ld for every rank\n",
             rank, host, nd, (double)m.free / (1 << 30), (double)f2 / (1 << 30), cfg.hbm_mib, mib);
    if (mib < 1) { fprintf(stderr, "main: --hbm-auto found no free memory on some rank's node\n"); return 1; }
    const char *fc = getenv("SIGR_HBM_CAP_MIB");     /* testing: force a lower cap */
    if (fc && atol(fc) > 0 && atol(fc) < mib) {
      mib = atol(fc);
      if (!rank) printf("hbm-auto    SIGR_HBM_CAP_MIB: --hbm-mib %ld -> %ld for every rank (forced)\n", cfg.hbm_mib, mib);
    }
    cfg.hbm_mib = mib;
  }

#undef cfg
  return 0;
}

/* Opens this rank's GPU power counter (amdgpu hwmon, by PCI address). */
static int meter_open(PowerMeter *m) {
#ifdef SIGR_USE_GPU
  char pci[64];
  return !gpu_pci_bus(pci, sizeof pci) && !power_open_pci(m, pci);
#else
  (void)m; return 0;
#endif
}

/* Reports the APU package energy of the timed region, summed over ranks, and per cell-step. */
static void energy_report(const PowerMeter *m, double cell_steps, int rank, int nranks) {
  double v[3] = { m ? m->joules : 0, m ? m->seconds : 0, m ? 1 : 0 };
  par_sum(v, 3);
  if (rank) return;
  if (v[2] < nranks) { printf("energy      %.0f of %d ranks found their APU's power counter; not reported\n", v[2], nranks); fflush(stdout); return; }
  printf("energy      timed region: %.1f kJ over %d APUs, %.0f W an APU mean, %.3f uJ per cell-step\n",
         v[0] / 1e3, nranks, v[0] / (v[1] / nranks) / nranks, v[0] / cell_steps * 1e6);
  fflush(stdout);
}

static int run_stream(const Config *cin, int nranks, int rank) {
  Config cfg = *cin;
  const Config *c = &cfg;
  Grid g;

  /* Without --nz, derive nz from the storage budget --cap-gib and the per-plane slot size. */
  if (!cfg.nz_given) {
    Config probe = cfg;
    probe.nz = 1;
    Grid pg;
    CodecState pk;
    if (grid_init_incore(&pg, &probe, nranks, rank) ||
        codec_init(&pk, &cfg, grid_store_cells(&pg) * NSTORE * (long)sizeof(real))) return 1;
    cfg.nz = (long)cfg.cap_gib * (1L << 30) / pk.slot;
    if (cfg.nz < 1) {
      fprintf(stderr, "main: --cap-gib %ld is less than one %ld B slot\n", cfg.cap_gib, pk.slot);
      return 1;
    }
  }
  if (numa_prepare(&cfg, rank)) return 1;
  if (grid_init(&g, &cfg, nranks, rank, (long)cfg.hbm_mib * (1L << 20)) ||
      halo_check(&g, c, nranks) || halo_init(&g)) return 1;
  /* --resident-auto: each rank keeps resident planes in the memory left beyond the common window.
   * Raw storage only. */
  if (cfg.resident_auto) {
    if (cfg.codec != CODEC_NONE) { if (!rank) printf("resident-auto: needs raw storage (--codec none); off\n"); }
    else {
      NodeMem m; const int nd = numa_local_node(); node_meminfo(nd, &m);
      long own = cin->hbm_mib * (1L << 20);
      if (m.free - (6L << 30) < own) own = m.free - (6L << 30);
      const long plane = grid_store_cells(&g) * NSTORE * (long)sizeof(real);
      long q = resident_auto_planes(own, (long)cfg.hbm_mib << 20, 2L << 30, plane, g.nz);
      const char *sp = getenv("SIGR_RESIDENT_SPREAD");   /* testing: vary the count by rank */
      if (sp) { q = (long)(rank % 4) * atol(sp); if (q > g.nz - 1) q = g.nz - 1; }
      cfg.resident_planes = q; cfg.resident_uncharged = 1;
      printf("resident-auto rank %d node %d: own budget %.1f GiB, window %.1f GiB: %ld resident planes (%.1f GiB)\n", rank, nd,
             (double)own / (1 << 30), (double)cfg.hbm_mib / 1024, q, (double)q * (double)plane / (1 << 30));
      fflush(stdout);
    }
  }

  Store s;
  Sweep w;
  if (c->gpu_first && sweep_alloc_gpu_first(&w, &g, c)) return 1;
  if (store_open(&s, c, &g, c->reuse)) { if (c->gpu_first) sweep_free(&w); return 1; }
  if (c->codec_gpu) {                       /* encode and decode on the GPU */
#ifdef SIGR_USE_GPU
    gzfp_set_round_last(c->zfp_round); gpu_codec_set_rd(c->zfp_rd, c->zfp_rd_min, c->rate_sigma);
    if (!rank) printf("codec       zfp fixed rate %g on the GPU, %s, decoded %s\n", c->rate,
                        c->zfp3d ? (c->zfp_rd ? "3D (groups of 4 planes), rate-distortion classes" : "3D (groups of 4 planes)") : "2D (plane by plane)",
                        c->zfp_round ? "with the ZFP_ROUND_LAST bias correction" : "truncating, as the CPU libzfp");
    if (!rank && c->zfp_rd) printf("codec       rate-distortion classes of at least %g bits a value%s\n", c->zfp_rd_min,
                                     c->rate_sigma > 0 ? ", Sigma at --rate-sigma, the state at the rest of the slot" : "");
    if (store_set_gpu_codec(&s, gpu_codec_ops(), &g, c->zfp3d ? 3 : 2)) { if (c->gpu_first) sweep_free(&w); store_close(&s); return 1; }
#else
    fprintf(stderr, "main: --codec-gpu needs a GPU build\n"); store_close(&s); return 1;
#endif
  }
  if (store_set_resident(&s, &g, c->resident_planes, c->reuse)) { if (c->gpu_first) sweep_free(&w); store_close(&s); return 1; }
  if (!c->gpu_first && sweep_alloc(&w, &g)) { store_close(&s); return 1; }

  if (!rank) {
    printf("grid        %ld x %ld x %ld = %.3f G cells\n", g.nx, g.ny, g.nz,
           (double)g.nx * (double)g.ny * (double)g.nz / 1e9);
    printf("ranks       %dx%d, interior %ld x %ld a rank (+%ld ghosts)\n",
           g.px, g.py, g.nxi, g.nyi, g.gx);
    if (g.skew)
      printf("blocking    skewed: tz=%ld + %ld left + %d right = %ld planes a slab, %ld blocks, %d steps a trip, stash %ld planes\n",
             g.tz, (long)(c->tsteps + 1) * g.reach, g.reach, g.kp, g.nblk, c->tsteps, g.stash_planes);
    else
      printf("blocking    tz=%ld + 2x%d halo = %ld planes a slab, %ld blocks, %d steps a trip\n",
             g.tz, g.reach * c->tsteps, g.kp, g.nblk, c->tsteps);
    printf("redundancy  %.3fx compute, I/O %.2f state-volumes a step\n",
           grid_redundancy(&g, c->tsteps),
           g.skew ? 2.0 / (double)c->tsteps : ((double)g.kp / (double)g.tz + 1.0) / (double)c->tsteps);
    printf("state       %.1f GiB a rank on disk, %d fields stored\n",
           (double)g.nz * (double)s.slot / (1 << 30), s.k.nf);
    if (c->resident_planes > 0)
      printf("resident    last %ld of %ld planes in memory (%.1f GiB a rank, never on flash)\n", c->resident_planes, g.nz,
             (double)c->resident_planes * (double)grid_store_cells(&g) * NSTORE * sizeof(real) / (1 << 30));
    fflush(stdout);
  }

  int rc = 0;
  double ck = 0, l2 = 0;
  if (!c->reuse) rc = sweep_layout(&w, &s, &g, c, GAM);
  PowerMeter pm; const int metered = c->power && meter_open(&pm);
  if (metered) power_start(&pm);
  if (!rc) rc = sweep_run(&w, &s, &g, c, GAM, c->sweeps, &ck, &l2, !rank);
  if (metered) power_stop(&pm);
  if (!rc && c->power) energy_report(metered ? &pm : NULL, (double)g.nx * (double)g.ny * (double)g.nz * (double)c->sweeps * (double)c->tsteps, rank, nranks);
  if (!rc && !rank && !c->profile_blocks) {
    if (isnan(ck) && c->checksum > 0) printf("checksum    NaN: the state is not finite\n");
    else if (isnan(ck)) printf("checksum    skipped (above 2e10 points; --checksum to force)\n");
    else printf("checksum    %.10e   l2 %.10e\n", ck, l2);
  }

  if (!rc && c->dump) {     /* same format as in-core; one file per rank */
    char dpath[4200];
    if (nranks > 1) snprintf(dpath, sizeof dpath, "%s.r%05d", c->dump, rank);
    else snprintf(dpath, sizeof dpath, "%s", c->dump);
    FILE *f = fopen(dpath, "wb");
    double *row = (double *)malloc((size_t)grid_store_cells(&g) * sizeof *row);
    if (!f || !row) { perror("dump"); rc = 1; }
    /* --zfp-3d stores groups of 4 planes */
    const long gp = c->zfp3d ? 4 : 1;
    const size_t ps = (size_t)grid_plane_cells(&g) * NV;
    for (int v = 0; v < NV && !rc; ++v)
      for (long p = 0; p < g.nz && !rc; ++p)
        rc = (p % gp == 0 && store_read(&s, NULL, w.buf[0], w.sbuf[0], p, gp, &g)) ||
             dump_plane(f, w.buf[0] + (size_t)(p % gp) * ps, &g, v, row);
    free(row);
    if (f) fclose(f);
  }
  if (!rc) rc = store_flush_resident(&s, &g);
  if (!rc && !c->profile_blocks) rc = store_save_index(&s, c);
  sweep_free(&w);
  store_close(&s);
  halo_finalize();
  return rc;
}

static int run_incore(const Config *c) {
  Grid g;
  if (grid_init_incore(&g, c, 1, 0)) return 1;
  sigma_set_zper(1);

  const long kp = c->nz;
  const size_t pc = (size_t)g.ay * (size_t)g.ax, nq = (size_t)kp * NV * pc, nc = (size_t)kp * pc;
  real *q = (real *)calloc(nq, sizeof *q), *scratch = (real *)calloc(nq, sizeof *scratch);
  real *div = (real *)calloc(nq, sizeof *div), *sig = (real *)calloc(nc, sizeof *sig);
  real *signew = (real *)calloc(nc, sizeof *signew), *b = (real *)calloc(nc, sizeof *b);
  if (!q || !scratch || !div || !sig || !signew || !b) {
    fprintf(stderr, "main: out of memory for %ld^2 x %ld\n", g.ax, kp);
    return 1;
  }

  const real h = (real)ic_h(&g), cfl = (real)c->cfl;
  step_scan_visc(step_scan_K(c, (double)h, (double)GAM)); step_scan_sum(c->cfl_sum);
  (void)ic_threads(config_threads(c, 1));
  ic_fill(q, &g, 0, kp, 0, GAM);
  halo_exchange(q, &g, kp, NV);

  const double cells = (double)g.nx * (double)g.ny * (double)c->nz;
  printf("grid        %ld x %ld x %ld = %.3f G cells, h = %.6e\n", g.nx, g.ny, c->nz,
         cells / 1e9, (double)h);
  printf("scheme      LLF, 5th-order %s reconstruction, njac=%d, sigma_lag=%d, reach=%d\n",
         c->recon == RECON_CONS ? "conserved" : "primitive", c->njac, c->sigma_lag, g.reach);
  fflush(stdout);

  /* cost printed per interval, not cumulative */
  double t_prev = wall();
  long steps_prev = 0;
  for (int s = 0; s < c->sweeps; ++s) {
    const real dt = c->dt > 0 ? (real)c->dt : step_cfl_dt(q, &g, 0, kp, GAM, h, cfl);
    halo_exchange(q, &g, kp, NV);
    halo_exchange(sig, &g, kp, 1);
    step_slab(q, scratch, div, sig, signew, b, &g, c, kp, 0, kp, GAM, h, dt,
              s < c->nwarm ? c->njac_warm : c->njac);
    if ((s + 1) % 10 == 0 || s + 1 == c->sweeps) {
      const double now = wall();
      printf("%-6d dt=%.4e  %.4f ns/cell/step (marginal)\n", s + 1, (double)dt,
             (now - t_prev) * 1e9 / (cells * (double)(s + 1 - steps_prev)));
      fflush(stdout);
      t_prev = now; steps_prev = s + 1;
    }
  }

  int rc = 0;
  if (c->dump) {
    FILE *f = fopen(c->dump, "wb");
    double *row = (double *)malloc((size_t)grid_store_cells(&g) * sizeof *row);
    if (!f || !row) { perror("dump"); rc = 1; }
    for (int v = 0; v < NV && !rc; ++v)
      for (long k = 0; k < kp && !rc; ++k)
        rc = dump_plane(f, q + (size_t)k * NV * pc, &g, v, row);
    free(row);
    if (f) fclose(f);
  }
  free(q); free(scratch); free(div); free(sig); free(signew); free(b);
  return rc;
}

#ifdef SIGR_USE_GPU
/* --resident: each rank's whole domain stays on the GPU (no store, no I/O); z wraps in the slab and
 * x,y ghosts use the streamed path's device exchange. Requires a fixed --dt. */
static int run_resident(const Config *cin, int nranks, int rank) {
  Config cfg = *cin;
  const Config *c = &cfg;
  if (!c->use_gpu) { fprintf(stderr, "main: --resident needs --gpu\n"); return 1; }
  if (!(c->dt > 0)) { fprintf(stderr, "main: --resident needs a fixed --dt\n"); return 1; }
  if (c->sigma_burnin > 0) { fprintf(stderr, "main: --resident starts Sigma at zero; --sigma-burnin is not supported\n"); return 1; }
  if (!gpu_present()) { fprintf(stderr, "main: --resident but no device is visible\n"); return 1; }
  if (numa_prepare(&cfg, rank)) return 1;
  Grid g;
  if (grid_init_incore(&g, c, nranks, rank) || halo_check(&g, c, nranks) || halo_init(&g)) return 1;
  sigma_set_zper(1);

  const long kp = g.nz;
  const size_t pc = (size_t)grid_plane_cells(&g), nc = (size_t)kp * pc, nq = nc * NV;
  real *q = (real *)calloc(nq, sizeof *q), *sig = (real *)calloc(nc, sizeof *sig);
  GpuState G;
  if (!q || !sig) { fprintf(stderr, "main: out of host memory for %ld^2 x %ld\n", g.nxi, kp); return 1; }
  if (gpu_alloc(&G, &g, kp)) return 1;
  const real h = (real)ic_h(&g), dt = (real)c->dt;
  (void)ic_threads(config_threads(c, 1));
  ic_fill(q, &g, 0, kp, 0, GAM);
#ifdef SIGR_WAVE
  ic_fill_vel(sig, &g, 0, kp, 0);
#endif
  if (gpu_put_slab(&G, q, sig)) return 1;

  const double cells = (double)g.nxi * (double)g.nyi * (double)kp;
  if (!rank) {
    printf("grid        %ld x %ld x %ld = %.3f G cells, resident on %d device%s\n", g.nx, g.ny, g.nz,
           (double)g.nx * (double)g.ny * (double)g.nz / 1e9, nranks, nranks > 1 ? "s" : "");
    printf("ranks       %dx%d, interior %ld x %ld a rank (+%ld ghosts)\n", g.px, g.py, g.nxi, g.nyi, g.gx);
    fflush(stdout);
  }
  int ghosts_ok = 0, rc = 0;
  double t0 = 0;
  PowerMeter pm; const int metered = c->power && meter_open(&pm);
  for (int s = 0; s < c->sweeps && !rc; ++s) {
    if (s == 2) { rc = gpu_sync(&G); t0 = wall(); if (metered) power_start(&pm); }      /* time from step 2 */
    gpu_set_step(0);
    if (!ghosts_ok && gpu_exchange_faces(&G, &g, kp)) { rc = 1; break; }
    ghosts_ok = 0;
    rc = gpu_step_slab_ex(&G, &g, c, kp, 0, kp, GAM, h, dt, s < c->nwarm ? c->njac_warm : c->njac,
                          c->halo_overlap && s + 1 < c->sweeps, &ghosts_ok);
  }
  if (!rc) rc = gpu_sync(&G);
  const double el = wall() - t0;
  if (metered) power_stop(&pm);
  if (!rc && c->power && c->sweeps > 2) energy_report(metered ? &pm : NULL, (double)g.nx * (double)g.ny * (double)g.nz * (double)(c->sweeps - 2), rank, nranks);
  /* per-rank GPU kernel time; flags ranks well above the median */
  double gs[2]; gpu_step_stats(gs);
  {
    const int np = nranks;
    double *all = (double *)malloc((size_t)np * sizeof *all);
    if (all) {
      all[0] = gs[1];
#ifdef USE_MPI
      MPI_Gather(&gs[1], 1, MPI_DOUBLE, all, 1, MPI_DOUBLE, 0, MPI_COMM_WORLD);
#endif
      if (!rank) {
        double *srt = (double *)malloc((size_t)np * sizeof *srt);
        if (srt) {
          memcpy(srt, all, (size_t)np * sizeof *srt);
          for (int i = 1; i < np; ++i) { double v = srt[i]; int j = i - 1; while (j >= 0 && srt[j] > v) { srt[j + 1] = srt[j]; --j; } srt[j + 1] = v; }
          const double med = srt[np / 2];
          printf("gpu time    step kernels a rank: min %.3f  median %.3f  max %.3f s", srt[0], med, srt[np - 1]);
          int nslow = 0;
          for (int r = 0; r < np; ++r) if (all[r] > 1.12 * med) { printf("%s rank %d %.2f s (%.2fx)", nslow ? "," : "   SLOW:", r, all[r], all[r] / med); ++nslow; }
          printf("\n"); fflush(stdout);
          free(srt);
        }
      }
      free(all);
    }
  }
  if (!rc && c->sweeps > 2) {
    double worst = el;
#ifdef USE_MPI
    MPI_Allreduce(&el, &worst, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
#endif
    if (!rank) {
      const double ns = worst * 1e9 / (cells * (double)(c->sweeps - 2));
      printf("resident    %d steps (after 2 warm-up): %.4f ns/cell/step a rank, %.3f s/step, %.3f Gpts/s a rank\n",
             c->sweeps - 2, ns, worst / (double)(c->sweeps - 2), 1.0 / ns);
      fflush(stdout);
    }
  }
  if (!rc && c->dump && !gpu_get_slab(&G, q, sig)) {
    char dpath[4200];
    if (nranks > 1) snprintf(dpath, sizeof dpath, "%s.r%05d", c->dump, rank);
    else snprintf(dpath, sizeof dpath, "%s", c->dump);
    FILE *f = fopen(dpath, "wb");
    double *row = (double *)malloc((size_t)grid_store_cells(&g) * sizeof *row);
    if (!f || !row) { perror("dump"); rc = 1; }
    for (int v = 0; v < NV && !rc; ++v)
      for (long k = 0; k < kp && !rc; ++k) rc = dump_plane(f, q + (size_t)k * NV * pc, &g, v, row);
    free(row);
    if (f) fclose(f);
  }
  gpu_free(&G);
  free(q); free(sig);
  halo_finalize();
  return rc;
}
#endif

int main(int argc, char **argv) {
  int rc = 1;
#ifdef USE_MPI
  MPI_Init(&argc, &argv);
#endif
  Config c;
  int nranks = par_nranks(), rank = par_rank();
  char ipath[4200];
  if (!config_parse(&c, argc, argv)) {
    if (c.independent) {
      if (c.path) { snprintf(ipath, sizeof ipath, "%s.i%05d", c.path, rank); c.path = ipath; }
      if (c.dump) { char *d = (char *)malloc(4200); snprintf(d, 4200, "%s.i%05d", c.dump, rank); c.dump = d; }
      nranks = 1; rank = 0;
    }
#ifdef SIGR_USE_GPU
    if (c.resident) rc = run_resident(&c, nranks, rank);
    else
#else
    if (c.resident) fprintf(stderr, "main: --resident needs a GPU build\n");
    else
#endif
      if (c.tile > 0) rc = tiled_run(&c, nranks, rank);
      else if (c.stream) rc = run_stream(&c, nranks, rank);
      else if (nranks == 1) rc = run_incore(&c);
      else if (!rank) fprintf(stderr, "main: the in-core path is single-rank; pass --stream\n");
  }
#ifdef USE_MPI
  /* a failed rank aborts the job so the others do not hang in an exchange */
  if (rc && nranks > 1) { fprintf(stderr, "main: rank %d failed (%d); aborting the job\n", rank, rc); fflush(stderr); MPI_Abort(MPI_COMM_WORLD, rc); }
  MPI_Finalize();
#endif
  return rc;
}
