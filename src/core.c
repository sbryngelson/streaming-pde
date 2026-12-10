/* Configuration parsing, grid decomposition and z-window sizing, worker threads, aligned
 * allocation and MPI reductions. */
#include "core.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>
#ifdef USE_MPI
#include <mpi.h>
#endif
#ifdef SIGR_USE_GPU
void *gpu_host_alloc(size_t n);     /* gpu.hip */
void  gpu_host_free(void *p);
#endif

/* ---- config ---- */

int config_reach(const Config *c) {
#ifdef SIGR_WAVE
  (void)c; return 4;                 /* 8th-order Laplacian: 4 planes each side */
#endif
  const int stages = 3, radius = 3, source = 1;
  const int nj = c->njac_warm > c->njac ? c->njac_warm : c->njac;
  return c->sigma_lag ? stages * radius + nj + source
         : stages * (radius + nj) + source;
}

/* A quarter of the node's cores (one rank per GPU, four GPUs), split among the users, at most 32. */
int config_threads(const Config *c, int nsets) {
  if (c->codec_threads > 0) return c->codec_threads;
  long ncpu = sysconf(_SC_NPROCESSORS_ONLN);
  long n = (ncpu / 4) / (nsets < 1 ? 1 : nsets);
  return (int)(n < 1 ? 1 : (n > 32 ? 32 : n));
}

int config_io_overlap(const Config *c) {
  return c->iothreads != 0;
}

/* Jacobi sweeps enough for a warm start; more only enlarges reach. */
#define NJAC_PRODUCTION_MAX 3

static int bad(const char *msg, const char *val) {
  fprintf(stderr, "config: %s '%s'\n", msg, val ? val : "(missing)");
  return 1;
}

int config_parse(Config *c, int argc, char **argv) {
  memset(c, 0, sizeof *c);
  c->codec = CODEC_LOSSLESS; c->recon = RECON_CONS;
  c->tol = 1e-4; c->rate = 8.0; c->expect = 4.0;
  c->store_prec = 16; c->compute_prec = (int)(sizeof(real) * 8);
  c->cfl = 0.3; c->cfl_visc = 0.15; c->tsteps = 8; c->njac = 2; c->njac_warm = 8; c->nwarm = 5; c->acoef = 2.0;
  c->sigma_lag = 1; c->sigma_warm = 1; c->sigma_burnin = 16;
  c->nx = 512; c->cap_gib = 64; c->hbm_mib = 110 * 1024;
  c->sweeps = 1; c->checksum = -1; c->halo_overlap = 0; c->icase = "tgv"; c->iothreads = -1; c->blocking = 0; c->slab_trim = 1; c->resident_planes = 0;
  c->io_merge = 1; c->numa_reclaim = 0; c->hbm_auto = 1; c->placement = 0; c->gpu_first = 1; c->resident_auto = 0; c->resident_uncharged = 0; c->codec_gpu = 0;
  c->zfp_round = 1; c->zfp3d = 0; c->zfp_rd = 0; c->zfp_rd_min = 4; c->rate_sigma = 0; c->store_sigma = -1; c->gpu_check = 4; c->gpu_check_max = 0;
  c->io_check_max = 0; c->power = 1; c->io_cap_mbs = 0;

  for (int i = 1; i < argc; ++i) {
    const char *a = argv[i], *v = (i + 1 < argc) ? argv[i + 1] : NULL;
#define IS(s) (!strcmp(a, s))
#define NEED() do { if (!v) return bad("missing value for", a); ++i; } while (0)
#define CHECK(cond, msg) do { if (!(cond)) return bad(msg, v); } while (0)
    if (IS("--path")) { NEED(); c->path = v; }
    else if (IS("--codec")) {
      NEED();
      if (!strcmp(v, "none")) c->codec = CODEC_NONE;
      else if (!strcmp(v, "lossless")) c->codec = CODEC_LOSSLESS;
      else if (!strcmp(v, "accuracy")) c->codec = CODEC_ACCURACY;
      else if (!strcmp(v, "rate")) c->codec = CODEC_RATE;
      else if (!strcmp(v, "half")) c->codec = CODEC_HALF;
      else return bad("unknown codec", v);
    } else if (IS("--recon")) {
      NEED();
      if (!strcmp(v, "cons")) c->recon = RECON_CONS;
      else if (!strcmp(v, "prim")) c->recon = RECON_PRIM;
      else return bad("recon must be cons|prim", v);
    } else if (IS("--tol")) { NEED(); c->tol = atof(v); CHECK(c->tol > 0, "tol must be > 0"); }
    else if (IS("--rate")) { NEED(); c->rate = atof(v); CHECK(c->rate > 0, "rate must be > 0"); }
    else if (IS("--expect")) { NEED(); c->expect = atof(v); CHECK(c->expect >= 1, "expect must be >= 1"); }
    else if (IS("--store-prec")) {
      NEED(); c->store_prec = atoi(v);
      CHECK(c->store_prec == 16 || c->store_prec == 32 || c->store_prec == 64,
            "store-prec must be 16|32|64");
    } else if (IS("--compute-prec")) {
      NEED(); c->compute_prec = atoi(v);
      CHECK(c->compute_prec == 32 || c->compute_prec == 64, "compute-prec must be 32|64");
      CHECK(c->compute_prec == (int)(sizeof(real) * 8),
            "compute-prec does not match this binary; build the other one for");
    } else if (IS("--tsteps")) { NEED(); c->tsteps = atoi(v); CHECK(c->tsteps >= 1, "tsteps must be >= 1"); }
    else if (IS("--njac")) { NEED(); c->njac = atoi(v); CHECK(c->njac >= 1, "njac must be >= 1"); }
    else if (IS("--njac-warm")) { NEED(); c->njac_warm = atoi(v); CHECK(c->njac_warm >= 1, "njac-warm must be >= 1"); }
    else if (IS("--nwarm")) { NEED(); c->nwarm = atoi(v); CHECK(c->nwarm >= 0, "nwarm must be >= 0"); }
    else if (IS("--sigma-burnin")) {
      NEED(); c->sigma_burnin = atoi(v);
      CHECK(c->sigma_burnin >= 0, "sigma-burnin must be >= 0");
    } else if (IS("--sigma-lag")) {
      NEED(); c->sigma_lag = atoi(v);
      CHECK(c->sigma_lag == 0 || c->sigma_lag == 1, "sigma-lag must be 0|1");
    } else if (IS("--sigma-guess")) {
      NEED(); c->sigma_guess = atoi(v);
      CHECK(c->sigma_guess == 0 || c->sigma_guess == 1, "sigma-guess must be 0|1");
    } else if (IS("--sigma-warm")) {
      NEED(); c->sigma_warm = atoi(v);
      CHECK(c->sigma_warm == 0 || c->sigma_warm == 1, "sigma-warm must be 0|1");
    } else if (IS("--dt")) { NEED(); c->dt = atof(v); CHECK(c->dt >= 0, "dt must be >= 0"); }
    else if (IS("--acoef")) { NEED(); c->acoef = atof(v); CHECK(c->acoef > 0, "acoef must be > 0"); }
    else if (IS("--sweeps")) { NEED(); c->sweeps = atoi(v); CHECK(c->sweeps >= 1, "sweeps must be >= 1"); }
    else if (IS("--hbm-mib")) { NEED(); c->hbm_mib = atol(v); CHECK(c->hbm_mib >= 1, "hbm-mib must be >= 1"); }
    else if (IS("--nx")) { NEED(); c->nx = atol(v); }
    else if (IS("--ny")) { NEED(); c->ny = atol(v); }
    else if (IS("--nz")) { NEED(); c->nz = atol(v); c->nz_given = 1; }
    else if (IS("--cap-gib")) { NEED(); c->cap_gib = atol(v); }
    else if (IS("--px")) { NEED(); c->px = atoi(v); }
    else if (IS("--py")) { NEED(); c->py = atoi(v); }
    else if (IS("--case")) { NEED(); c->icase = v; if (strcmp(v, "tgv") && strcmp(v, "sod") && strcmp(v, "blast") && strcmp(v, "turb")) return bad("--case is tgv, sod, blast or turb", v); }
    else if (IS("--turb-lambda")) { NEED(); c->turb_lambda = atof(v); CHECK(c->turb_lambda >= 8, "turb-lambda must be >= 8 cells"); }
    else if (IS("--turb-modes")) { NEED(); c->turb_modes = atoi(v); CHECK(c->turb_modes >= 1 && c->turb_modes <= 4096, "turb-modes must be in 1..4096"); }
    else if (IS("--stats-every")) { NEED(); c->stats_every = atoi(v); CHECK(c->stats_every >= 0, "stats-every must be >= 0"); }
    else if (IS("--stats-xz")) { NEED(); c->stats_xz = atoi(v); CHECK(c->stats_xz >= 0, "stats-xz must be >= 0"); }
    else if (IS("--stats-out")) { NEED(); c->stats_out = v; }
    else if (IS("--cfl")) { NEED(); c->cfl = atof(v); CHECK(c->cfl > 0 && c->cfl <= 2, "cfl must be in (0, 2]"); }
    else if (IS("--cfl-sum")) c->cfl_sum = 1;
    else if (IS("--cfl-visc")) { NEED(); c->cfl_visc = atof(v); CHECK(c->cfl_visc > 0 && c->cfl_visc <= 1, "cfl-visc must be in (0, 1]"); }
    else if (IS("--mu")) { NEED(); c->mu = atof(v); CHECK(c->mu >= 0, "mu must be >= 0"); }
    else if (IS("--pr")) { NEED(); c->pr = atof(v); CHECK(c->pr > 0, "pr must be > 0"); }
    else if (IS("--stats-box")) { NEED(); c->stats_box = atoi(v); CHECK(c->stats_box >= 0, "stats-box must be >= 0"); }
    else if (IS("--stats-box-steps")) { NEED(); c->stats_box_steps = v; }
    else if (IS("--stats-box-ranks")) { NEED(); c->stats_box_ranks = atoi(v); CHECK(c->stats_box_ranks >= 0, "stats-box-ranks must be >= 0"); }
    else if (IS("--dump")) { NEED(); c->dump = v; }
    else if (IS("--direct")) { NEED(); c->direct = atoi(v); }
    else if (IS("--iothreads")) { NEED(); c->iothreads = atoi(v); }
    else if (IS("--codec-threads")) { NEED(); c->codec_threads = atoi(v); }
    else if (IS("--reuse")) c->reuse = 1;
    else if (IS("--halo-overlap")) { NEED(); c->halo_overlap = atoi(v); }
    else if (IS("--checksum")) c->checksum = 1;
    else if (IS("--no-checksum")) c->checksum = 0;
    else if (IS("--profile-blocks")) {
      NEED(); c->profile_blocks = atoi(v);
      CHECK(c->profile_blocks >= 0, "profile-blocks must be >= 0");
    } else if (IS("--gpu")) c->use_gpu = 1;
    else if (IS("--stream")) c->stream = 1;
    else if (IS("--resident")) c->resident = 1;
    else if (IS("--independent")) c->independent = 1;
    else if (IS("--store-bg")) { NEED(); c->store_bg = atoi(v); }
    else if (IS("--blast-p")) { NEED(); c->blast_p = atof(v); CHECK(c->blast_p > 1, "blast-p must be > 1 (the ambient pressure)"); }
    else if (IS("--mach")) { NEED(); c->mach = atof(v); CHECK(c->mach > 0, "mach must be > 0"); }
    else if (IS("--resident-planes")) { NEED(); c->resident_planes = atol(v); CHECK(c->resident_planes >= 0, "resident-planes must be >= 0"); }
    else if (IS("--slab-trim")) { NEED(); c->slab_trim = atoi(v) != 0; }
    else if (IS("--numa-reclaim")) { NEED(); c->numa_reclaim = atoi(v) != 0; }
    else if (IS("--hbm-auto")) { NEED(); c->hbm_auto = atoi(v) != 0; }
    else if (IS("--io-cap")) { NEED(); c->io_cap_mbs = atof(v); CHECK(c->io_cap_mbs >= 0, "io-cap must be >= 0"); }
    else if (IS("--gpu-first")) { NEED(); c->gpu_first = atoi(v) != 0; }
    else if (IS("--placement-report")) { NEED(); c->placement = atoi(v) != 0; }
    else if (IS("--store-sigma")) { NEED(); c->store_sigma = atoi(v) != 0; }
    else if (IS("--zfp-3d")) { NEED(); c->zfp3d = atoi(v); CHECK(c->zfp3d == 0 || c->zfp3d == 1, "zfp-3d must be 0 or 1"); }
    else if (IS("--zfp-rd")) { NEED(); c->zfp_rd = atoi(v); CHECK(c->zfp_rd == 0 || c->zfp_rd == 1, "zfp-rd must be 0 or 1"); }
    else if (IS("--zfp-rd-min")) { NEED(); c->zfp_rd_min = atof(v); CHECK(c->zfp_rd_min >= 0, "zfp-rd-min must be >= 0"); }
    else if (IS("--rate-sigma")) { NEED(); c->rate_sigma = atof(v); CHECK(c->rate_sigma >= 0, "rate-sigma must be >= 0"); }
    else if (IS("--zfp-round")) { NEED(); c->zfp_round = atoi(v); CHECK(c->zfp_round == 0 || c->zfp_round == 1, "zfp-round must be 0 or 1"); }
    else if (IS("--codec-gpu")) { NEED(); c->codec_gpu = atoi(v) != 0; }
    else if (IS("--resident-auto")) { NEED(); c->resident_auto = atoi(v) != 0; }
    else if (IS("--gpu-check")) { NEED(); c->gpu_check = atoi(v); if (c->gpu_check < 0) return bad("--gpu-check needs >= 0 steps", v); }
    else if (IS("--power")) { NEED(); c->power = atoi(v) != 0; }
    else if (IS("--io-check-max")) {
      NEED(); c->io_check_max = atof(v);
      if (c->io_check_max != 0 && c->io_check_max < 1) return bad("--io-check-max is 0 (report only) or a factor >= 1", v);
    } else if (IS("--gpu-check-max")) {
      NEED(); c->gpu_check_max = atof(v);
      if (c->gpu_check_max != 0 && c->gpu_check_max < 1) return bad("--gpu-check-max is 0 (report only) or a factor >= 1", v);
    } else if (IS("--io-merge")) { NEED(); c->io_merge = atoi(v); CHECK(c->io_merge >= 1 && c->io_merge <= 64, "io-merge must be 1..64"); }
    else if (IS("--blocking")) {
      NEED();
      if (!strcmp(v, "overlap")) c->blocking = 0;
      else if (!strcmp(v, "skew")) c->blocking = 1;
      else return bad("unknown blocking (overlap | skew)", v);
    } else if (IS("--tile")) { NEED(); c->tile = atoi(v); CHECK(c->tile >= 0, "tile must be >= 0"); }
    else if (IS("--tile-q")) { NEED(); c->tile_q = atoi(v); CHECK(c->tile_q >= 4, "tile-q must be >= 4"); }
    else return bad("unknown argument", a);
#undef IS
#undef NEED
#undef CHECK
  }
  if (!c->path && !c->resident) { fprintf(stderr, "config: --path is required\n"); return 1; }
  if (c->nx <= 0) { fprintf(stderr, "config: --nx must be > 0\n"); return 1; }
  if (c->ny <= 0) c->ny = c->nx;
  if (c->nz <= 0) c->nz = c->nx;
  if (c->blocking == 1) {
    if (c->halo_overlap) return bad("--blocking skew inserts stash planes before each exchange; --halo-overlap", "1");
    if (c->tile) return bad("--blocking skew is not built for the tiled path; --tile", "set");
    /* the stash ring holds at most 260 levels (pipeline.c) */
    if (c->tsteps > 256) return bad("--blocking skew supports --tsteps <= 256; got", "more");
    if (c->profile_blocks) return bad("--blocking skew does not support", "--profile-blocks");
  }
  if (c->store_sigma < 0) c->store_sigma = c->sigma_warm != 0;
#ifdef SIGR_WAVE
  c->store_sigma = 1;                                             /* c^2 is stored in the Sigma slot */
  c->sigma_burnin = 0; c->sigma_warm = 0;
  if (!(c->dt > 0)) return bad("the wave build needs a fixed", "--dt");
  if (!c->use_gpu) return bad("the wave build runs on the GPU only; add", "--gpu");
#endif
  if (c->zfp_rd && c->rate != (double)(long)c->rate) return bad("--zfp-rd codes whole bits a value; got", "a fractional --rate");
  if (c->rate_sigma > 0) {   /* the state gets ((NV + 1) rate - rate_sigma) / NV bits */
    const double qr = ((NV + 1) * c->rate - c->rate_sigma) / NV;
    if (!c->zfp_rd) return bad("--rate-sigma splits the slot of", "--zfp-rd 1");
    if (c->rate_sigma != (double)(long)c->rate_sigma || qr != (double)(long)qr || qr < c->rate_sigma)
      return bad("--rate-sigma must leave the state a whole rate, at least Sigma's ((NV + 1) rate - rate-sigma) / NV; got", "another");
  }
  if (c->zfp_rd && !c->zfp3d) return bad("--zfp-rd codes groups of 4 planes and needs", "--zfp-3d 1");
  if (c->zfp3d) {
    if (c->codec != CODEC_RATE || !c->codec_gpu) return bad("--zfp-3d needs --codec rate --codec-gpu 1; got", "another codec");
    if (c->resident_planes > 0
        || c->resident_auto) return bad("--zfp-3d codes groups of 4 planes, which resident planes would split;", "--resident-planes/--resident-auto");
  }
  if (c->resident_planes > 0 && c->codec != CODEC_NONE)
    return bad("--resident-planes keeps planes uncompressed, which changes a codec run's answer; use --codec none, got", "a codec");
  if (c->njac > NJAC_PRODUCTION_MAX && c->sigma_warm)
    fprintf(stderr, "config: --njac %d with a warm start; %d suffices and reach (=%d) sets "
            "the halo and ghost depth\n",
            c->njac, NJAC_PRODUCTION_MAX, config_reach(c));
  return 0;
}

/* ---- grid ---- */

static int grid_ranks(Grid *g, const Config *c, int nranks, int rank) {
  g->nx = c->nx; g->ny = c->ny; g->nz = c->nz;
  g->icase_sod = c->icase && !strcmp(c->icase, "sod");
  g->icase_blast = c->icase && !strcmp(c->icase, "blast");
  if (g->icase_blast && (g->ny % g->nx || g->nz % g->nx)) {
    fprintf(stderr, "grid: --case blast needs ny and nz multiples of nx (whole 2pi cubes), got %ld x %ld x %ld\n", g->nx, g->ny, g->nz);
    return 1;
  }
  g->blast_p = c->blast_p;
  g->icase_turb = c->icase && !strcmp(c->icase, "turb");
  g->turb_lambda = c->turb_lambda > 0 ? c->turb_lambda : 256.0;
  g->turb_modes = c->turb_modes > 0 ? c->turb_modes : 128;
  g->mach = c->mach > 0 ? c->mach : 0.1;
  if (c->px && c->py) {
    if (c->px * c->py != nranks) {
      fprintf(stderr, "grid: --px %d * --py %d is %d, but there are %d ranks\n",
              c->px, c->py, c->px * c->py, nranks);
      return 1;
    }
    g->px = c->px; g->py = c->py;
  } else {
    int best = 1;
    for (int d = 1; d * d <= nranks; ++d) if (nranks % d == 0) best = d;
    g->px = best; g->py = nranks / best;
  }
  if (g->nx % g->px || g->ny % g->py) {
    fprintf(stderr, "grid: %ldx%ld does not divide over a %dx%d rank grid\n",
            g->nx, g->ny, g->px, g->py);
    return 1;
  }
  g->nxi = g->nx / g->px;
  g->nyi = g->ny / g->py;
  g->reach = config_reach(c);
  g->gx = g->reach;
  g->ix0 = g->iy0 = g->gx;
  g->ax = g->nxi + 2 * g->gx;
  g->ay = g->nyi + 2 * g->gx;
  g->rx = rank / g->py;
  g->ry = rank % g->py;
  /* One exchange per face cannot supply more than the neighbour's interior. */
  if (g->px * g->py > 1 && (g->gx > g->nxi || g->gx > g->nyi)) {
    fprintf(stderr, "grid: ghost depth %ld exceeds a rank's interior %ldx%ld; use fewer "
            "ranks or a larger cross-section\n", g->gx, g->nxi, g->nyi);
    return 1;
  }
  return 0;
}

int grid_init_incore(Grid *g, const Config *c, int nranks, int rank) {
  if (grid_ranks(g, c, nranks, rank)) return 1;
  g->tz = g->kp = g->nz;
  g->skew = 0; g->ts = c->tsteps; g->stash_planes = 0;
  g->nblk = 1;
  g->zper = g->zslab_wrap = 1;
  return 0;
}

long grid_plane_cells(const Grid *g) { return g->ax * g->ay; }
long grid_store_cells(const Grid *g) { return g->nxi * g->nyi; }

double grid_redundancy(const Grid *g, int ts) {
  if (g->skew) return 1.0 + (double)g->reach * (ts - 1) / (2.0 * (double)g->nz);
  return (double)g->kp / (double)g->tz;
}

long grid_block_interior(const Grid *g, long b, long *i0) {
  const long start = b * g->tz;
  long n = g->nz - start;
  if (n > g->tz) n = g->tz;
  if (n < 0) n = 0;
  if (i0) *i0 = start;
  return n;
}

int grid_init(Grid *g, const Config *c, int nranks, int rank, long hbm_bytes) {
  if (grid_ranks(g, c, nranks, rank)) return 1;
  if (c->zfp3d && g->nz % 4) { fprintf(stderr, "grid: --zfp-3d codes groups of 4 planes; nz=%ld is not a multiple of 4\n", g->nz); return 1; }
  if (c->zfp3d && ((long)g->reach * c->tsteps) % 4) {
    fprintf(stderr, "grid: --zfp-3d needs reach * tsteps = %d * %d a multiple of 4 so block ranges keep whole 4-plane groups\n", g->reach, c->tsteps);
    return 1;
  }
  g->zper = 1;
  g->zslab_wrap = 0;

  /* on an APU the device buffers share the same HBM */
  const long per_cell = WINDOW_REALS_PER_CELL + (c->use_gpu ? DEVICE_REALS_PER_CELL : 0);
  const long plane_bytes = grid_plane_cells(g) * per_cell * (long)sizeof(real);
  /* subtract the extra --io-merge staging slots and the resident planes from the budget */
  {
    const long store_plane = grid_store_cells(g) * NSTORE * (long)sizeof(real);
    const long slot = (store_plane + 4095) / 4096 * 4096;
    const long nthr = config_threads(c, 1) + 2L * config_threads(c, 2);
    const long charge = (long)(c->io_merge > 1 ? c->io_merge - 1 : 0) * slot * nthr +
                        (c->resident_uncharged ? 0 : (long)c->resident_planes * store_plane);
    if (charge >= hbm_bytes) {
      fprintf(stderr, "grid: --io-merge %d staging and %ld resident planes need %.1f GiB of the %.1f GiB HBM budget; "
              "lower --io-merge or --resident-planes, or raise --hbm-mib\n",
              c->io_merge, c->resident_planes, (double)charge / (1 << 30), (double)hbm_bytes / (1 << 30));
      return 1;
    }
    hbm_bytes -= charge;
  }
  const long window = plane_bytes ? hbm_bytes / plane_bytes : 0;
  const long halo = 2L * g->reach * c->tsteps;

  g->ts = c->tsteps; g->skew = 0; g->stash_planes = 0;
  if (c->blocking == 1) {
    /* Skewed slab: (ts+1) R planes left of the interior, R right. The stash (ring of ts+1 levels x 2R
     * planes, plus block 0's ts x R wrap levels) is charged in window-plane units. */
    const long R = g->reach, ts = c->tsteps, ext = (ts + 2) * R;
    const long stash = (ts + 1) * 2 * R + ts * R;
    const long stash_eq = (stash * NSTORE + per_cell - 1) / per_cell;
    long tz = window - ext - stash_eq;
    const long need = R * ts > 2 * R ? R * ts : 2 * R;
    /* the domain fits a skewed window but not an overlapped one: use two skewed blocks */
    if (tz >= g->nz && window - halo < g->nz && (g->nz + 1) / 2 >= need) tz = (g->nz + 1) / 2;
    if (tz < g->nz) {
      if (c->zfp3d) tz = tz / 4 * 4;
      if (tz < need) {
        fprintf(stderr, "grid: --blocking skew leaves %ld interior planes, below max(reach*tsteps, 2*reach)=%ld; "
                "raise --hbm-mib or lower --tsteps\n", tz, need);
        return 1;
      }
      g->tz = tz; g->kp = tz + ext; g->nblk = (g->nz + tz - 1) / tz;
      g->skew = 1; g->stash_planes = stash;
      return 0;
    }
    /* the domain fits one block: size it as overlapped */
  }

  if (g->nz < halo + 1) {
    fprintf(stderr, "grid: nz=%ld is thinner than the %ld-plane halo "
            "(2 * reach %d * tsteps %d)\n", g->nz, halo, g->reach, c->tsteps);
    return 1;
  }
  g->tz = window - halo;
  if (g->tz < 1) {
    fprintf(stderr, "grid: the window holds %ld planes and the halo alone needs %ld; "
            "lower --tsteps or shrink the cross-section\n", window, halo);
    return 1;
  }
  if (g->tz > g->nz) g->tz = g->nz;
  if (c->zfp3d && g->tz < g->nz) g->tz = g->tz / 4 * 4;
  if (g->tz < 1) { fprintf(stderr, "grid: --zfp-3d leaves no whole 4-plane group in the window\n"); return 1; }
  g->kp = g->tz + halo;
  g->nblk = (g->nz + g->tz - 1) / g->tz;

  /* Block b+1's lower halo starts at (b+1)*tz - reach*tsteps, and planes below b*tz are already
   * advanced, so it reads old-time data only if tz >= reach*tsteps. */
  const long need = (long)g->reach * c->tsteps;
  if (g->nblk > 1 && g->tz < need) {
    fprintf(stderr, "grid: tz=%ld is below reach*tsteps=%ld, so a block's halo would read "
            "planes an earlier block already advanced; raise --hbm-mib or lower "
            "--tsteps\n", g->tz, need);
    return 1;
  }
  return 0;
}

/* ---- threads ---- */

static void *worker_loop(void *p) {
  Worker *w = (Worker *)p;
  pthread_mutex_lock(&w->m);
  for (;;) {
    while (!w->pending && !w->stop) pthread_cond_wait(&w->cv, &w->m);
    if (w->stop && !w->pending) break;
    int (*fn)(void *) = w->fn;
    void *arg = w->arg;
    pthread_mutex_unlock(&w->m);
    const int rc = fn ? fn(arg) : 0;
    pthread_mutex_lock(&w->m);
    w->rc = rc;
    w->pending = 0;
    w->fn = NULL;
    pthread_cond_broadcast(&w->cv);
  }
  pthread_mutex_unlock(&w->m);
  return NULL;
}

int worker_start(Worker *w) {
  memset(w, 0, sizeof *w);
  if (pthread_mutex_init(&w->m, NULL)) return 1;
  if (pthread_cond_init(&w->cv, NULL)) { pthread_mutex_destroy(&w->m); return 1; }
  if (pthread_create(&w->th, NULL, worker_loop, w)) {
    pthread_cond_destroy(&w->cv); pthread_mutex_destroy(&w->m); return 1;
  }
  w->started = 1;
  return 0;
}

void worker_submit(Worker *w, int (*fn)(void *), void *arg) {
  pthread_mutex_lock(&w->m);
  w->fn = fn; w->arg = arg; w->pending = 1; w->rc = 0;
  pthread_cond_broadcast(&w->cv);
  pthread_mutex_unlock(&w->m);
}

int worker_wait(Worker *w) {
  pthread_mutex_lock(&w->m);
  while (w->pending) pthread_cond_wait(&w->cv, &w->m);
  const int rc = w->rc;
  pthread_mutex_unlock(&w->m);
  return rc;
}

void worker_stop(Worker *w) {
  if (!w->started) return;
  pthread_mutex_lock(&w->m);
  w->stop = 1;
  pthread_cond_broadcast(&w->cv);
  pthread_mutex_unlock(&w->m);
  pthread_join(w->th, NULL);
  pthread_cond_destroy(&w->cv);
  pthread_mutex_destroy(&w->m);
  w->started = 0;
}

typedef struct Shard { int (*fn)(void *, int, int); void *arg; int tid, n; } Shard;
static int shard_run(void *p) { Shard *s = (Shard *)p; return s->fn(s->arg, s->tid, s->n); }

int pool_start(Pool *p, int n) {
  memset(p, 0, sizeof *p);
  p->n = n < 1 ? 1 : n;
  if (p->n == 1) return 0;
  p->w = (Worker *)calloc((size_t)(p->n - 1), sizeof *p->w);
  if (!p->w) { p->n = 1; return 1; }
  for (int i = 0; i < p->n - 1; ++i)
    if (worker_start(&p->w[i])) {      /* fall back to one thread */
      for (int j = 0; j < i; ++j) worker_stop(&p->w[j]);
      free(p->w); p->w = NULL; p->n = 1;
      return 1;
    }
  return 0;
}

void pool_stop(Pool *p) {
  for (int i = 0; i < p->n - 1; ++i) worker_stop(&p->w[i]);
  free(p->w);
  p->w = NULL;
  p->n = 0;
}

int pool_run(Pool *p, int (*fn)(void *, int, int), void *arg) {
  const int n = p->n < 1 ? 1 : p->n;
  if (n == 1) return fn(arg, 0, 1);
  Shard *sh = (Shard *)calloc((size_t)n, sizeof *sh);
  if (!sh) return fn(arg, 0, 1);
  for (int i = 0; i < n; ++i) { sh[i].fn = fn; sh[i].arg = arg; sh[i].tid = i; sh[i].n = n; }
  for (int i = 1; i < n; ++i) worker_submit(&p->w[i - 1], shard_run, &sh[i]);
  int rc = fn(arg, 0, n);
  for (int i = 1; i < n; ++i) rc |= worker_wait(&p->w[i - 1]);
  free(sh);
  return rc;
}

/* ---- memory ---- */

void *io_alloc(size_t n) {
  if (n == 0) return NULL;
  n = (n + IO_ALIGN - 1) / IO_ALIGN * IO_ALIGN;
  void *p = NULL;
#ifdef SIGR_USE_GPU
  p = gpu_host_alloc(n);
#else
  if (posix_memalign(&p, IO_ALIGN, n) != 0) p = NULL;
#endif
  if (p) memset(p, 0, n);
  return p;
}

void io_free(void *p) {
  if (!p) return;
#ifdef SIGR_USE_GPU
  gpu_host_free(p);
#else
  free(p);
#endif
}

double wall(void) {
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return (double)ts.tv_sec + 1e-9 * (double)ts.tv_nsec;
}

/* ---- MPI ---- */

int par_rank(void) {
  int r = 0;
#ifdef USE_MPI
  MPI_Comm_rank(MPI_COMM_WORLD, &r);
#endif
  return r;
}

int par_nranks(void) {
  int n = 1;
#ifdef USE_MPI
  MPI_Comm_size(MPI_COMM_WORLD, &n);
#endif
  return n;
}

void par_max_d(double *v, int n) {
#ifdef USE_MPI
  if (par_nranks() > 1) {
    double *t = (double *)malloc((size_t)n * sizeof *t);
    if (t && MPI_Allreduce(v, t, n, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD) == MPI_SUCCESS)
      memcpy(v, t, (size_t)n * sizeof *v);
    free(t);
  }
#else
  (void)v; (void)n;
#endif
}

void par_sum(double *v, int n) {
#ifdef USE_MPI
  if (par_nranks() > 1) {
    double *t = (double *)malloc((size_t)n * sizeof *t);
    if (t && MPI_Allreduce(v, t, n, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD) == MPI_SUCCESS)
      memcpy(v, t, (size_t)n * sizeof *v);
    free(t);
  }
#else
  (void)v; (void)n;
#endif
}

void par_min_long(long *v) {
#ifdef USE_MPI
  if (par_nranks() > 1) {
    long t = *v;
    if (MPI_Allreduce(&t, v, 1, MPI_LONG, MPI_MIN, MPI_COMM_WORLD) != MPI_SUCCESS) *v = t;
  }
#else
  (void)v;
#endif
}

long resident_auto_planes(long own_bytes, long window_bytes, long margin, long store_plane, long nz) {
  const long left = own_bytes - window_bytes - margin;
  if (left <= 0 || store_plane <= 0 || nz <= 1) return 0;
  const long q = left / store_plane;
  return q < nz - 1 ? q : nz - 1;
}

static int cmp_double(const void *a, const void *b) {
  const double x = *(const double *)a, y = *(const double *)b;
  return (x > y) - (x < y);
}

int slow_ranks(const double *v, int n, double factor, double *median, int *flag) {
  double *t = (double *)malloc((size_t)n * sizeof *t);
  if (!t) return -1;
  memcpy(t, v, (size_t)n * sizeof *t); qsort(t, (size_t)n, sizeof *t, cmp_double);
  *median = n % 2 ? t[n / 2] : 0.5 * (t[n / 2 - 1] + t[n / 2]);
  free(t);
  int k = 0;
  for (int i = 0; i < n; ++i) k += (flag[i] = v[i] > factor * *median);
  return k;
}

void par_max(real *v) {
#ifdef USE_MPI
  if (par_nranks() > 1) {
    real t = *v;
    if (MPI_Allreduce(&t, v, 1, SIGR_MPI_REAL, MPI_MAX, MPI_COMM_WORLD) != MPI_SUCCESS) *v = t;
  }
#else
  (void)v;
#endif
}
