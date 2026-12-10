#ifndef SIGR_CORE_H
#define SIGR_CORE_H
/* Shared definitions: precision, run configuration, grid decomposition, aligned allocation,
 * worker threads and MPI helpers. */
#include <math.h>
#include <pthread.h>
#include <stddef.h>

/* Arithmetic compiled for both host loops and device kernels. */
#ifdef __HIPCC__
#define SIGR_HD __host__ __device__
#else
#define SIGR_HD
#endif

/* Precision is fixed at build time (-DSIGR_REAL32). */
#ifdef SIGR_REAL32
typedef float real;
#define SIGR_MPI_REAL MPI_FLOAT
#define SIGR_SQRT(x) sqrtf(x)
#define SIGR_FABS(x) fabsf(x)
#else
typedef double real;
#define SIGR_MPI_REAL MPI_DOUBLE
#define SIGR_SQRT(x) sqrt(x)
#define SIGR_FABS(x) fabs(x)
#endif

#ifdef __cplusplus
extern "C" {
#endif

/* ---- config ---- */

typedef enum { CODEC_NONE = 0, CODEC_LOSSLESS, CODEC_ACCURACY, CODEC_RATE, CODEC_HALF } Codec;   /* HALF: IEEE binary16 */

/* Variables the fifth-order reconstruction acts on. CONS: conserved variables (fifth order).
 * PRIM: primitives (second order), matching a reference finite-volume IGR solver. */
typedef enum { RECON_CONS = 0, RECON_PRIM } Recon;

typedef struct Config {
  Codec codec;
  Recon recon;
  double tol;          /* CODEC_ACCURACY: absolute tolerance */
  double rate;         /* CODEC_RATE: bits per value */
  double expect;       /* compression ratio the store slot is sized for */
  int store_prec;      /* 16 | 32 | 64: stored precision before coding */
  int compute_prec;    /* 32 | 64: must match the compiled `real` */
  int tsteps;          /* time steps per pass over the store (temporal blocking depth) */
  int njac, njac_warm; /* Jacobi sweeps per Sigma solve, and during the warm-up steps */
  int nwarm;
  double acoef;        /* alpha = acoef * h^2 */
  double cfl;          /* dt = cfl * h / max(|u| + c) */
  int cfl_sum;         /* use h / max(|u| + |v| + |w| + 3c) in the CFL condition */
  double cfl_visc;     /* viscous limit: max(4/3, gam/Pr) (mu / rho) dt / h^2 <= cfl_visc */
  double mu;           /* dynamic viscosity (0: Euler); heat conductivity mu gam / ((gam - 1) Pr), T = p / rho */
  double pr;           /* Prandtl number */
  double dt;           /* fixed time step; 0 = CFL-adaptive */
  int sigma_lag;       /* solve Sigma once per step (1) or per RK stage (0) */
  int sigma_warm;      /* start each solve from the stored Sigma; 0 zeroes it */
  int sigma_guess;     /* with !sigma_warm: initial guess rho*b instead of 0 */
  int sigma_burnin;    /* Jacobi sweeps at layout to seed the warm start */
  long nx, ny, nz;     /* global cells */
  int  nz_given;       /* nz set explicitly; else derived from cap_gib */
  long cap_gib;        /* storage a rank may occupy */
  long hbm_mib;        /* memory a rank may spend on slab buffers */
  int px, py;          /* rank grid; 0 = choose */
  int sweeps;
  int iothreads;       /* overlap I/O with compute: -1 auto, 0 serial, 1 on */
  int codec_threads;   /* per-plane codec threads; 0 = from the core count */
  int use_gpu;
  int direct;          /* use O_DIRECT */
  int reuse;           /* skip layout, the state file exists */
  int halo_overlap;    /* overlap the halo exchange with the last RK stage */
  int checksum;        /* -1 auto (skipped above 2e10 points), 0 never, 1 always */
  int profile_blocks;  /* >0: profile the first N block visits of a --reuse sweep, then exit */
  int stream;          /* state in storage, streamed in slabs; else in memory */
  int tile, tile_q;    /* x-y tiling: tile edge in cells (0 = off) and subtile edge (0 = 128) */
  double blast_p;      /* pressure inside the blast spheres (ambient 1) */
  double turb_lambda;  /* wavelength, in cells, of the energy-containing modes of --case turb */
  int turb_modes;      /* Fourier modes of --case turb */
  int stats_every;     /* flow statistics every N sweeps (0 = off) */
  int stats_xz;        /* with the statistics, write the mid-y x-z slice of the first N planes */
  int stats_box;       /* write N planes of the rank's cross-section for 3-D visualization */
  int stats_box_ranks; /* only the R x R ranks at the low corner write the box (0 = all) */
  const char *stats_box_steps; /* comma-separated step counts at which the box is written */
  const char *stats_out; /* output prefix of the statistics files */
  double mach;         /* Taylor-Green Mach number */
  int store_bg;        /* lossy codecs: store q minus its global mean */
  int independent;     /* each rank runs its own single-rank problem, no exchange */
  int resident;        /* GPU: whole domain stays on the device, no store (needs a fixed dt) */
  int blocking;        /* 0 overlapped tiling (halo recomputed), 1 time-skewed (each cell-step once) */
  int numa_reclaim;    /* evict page cache from the rank's NUMA node before allocating */
  int hbm_auto;        /* cap hbm_mib by the node's free memory, minimum over ranks */
  double io_cap_mbs;   /* cap this rank's I/O bandwidth in MB/s; 0 off */
  int gpu_first;       /* allocate GPU state before the host buffers */
  int placement;       /* report per-node memory and page placement */
  int store_sigma;     /* store Sigma as a sixth field (needed for the warm start) */
  int zfp3d;           /* GPU rate codec codes groups of 4 planes in 4x4x4 blocks */
  int zfp_rd;          /* with zfp3d: rate-distortion classes within the fixed-rate budget */
  double zfp_rd_min;   /* minimum bits per value of a block */
  double rate_sigma;   /* bits per value for Sigma (0: same as the state) */
  int zfp_round;       /* GPU decoder applies zfp's ZFP_ROUND_LAST bias correction */
  int codec_gpu;       /* run the fixed-rate codec on the GPU */
  int resident_auto;   /* keep as many planes resident as each rank's budget allows */
  int resident_uncharged; /* resident planes are outside the window budget */
  int gpu_check;       /* time N steps of each rank's kernels after allocation; 0 off */
  double gpu_check_max;/* stop if the slowest rank exceeds F x the median (0: report only) */
  int power;           /* report the GPU energy over the timed region */
  double io_check_max; /* stop after layout if a rank wrote F x slower than the median (0: report only) */
  int io_merge;        /* plane slots per pread/pwrite */
  int slab_trim;       /* 1: per-step copies and exchange cover only [k0 - reach, k1 + reach) */
  long resident_planes; /* keep the last Q z planes of each rank in memory; 0 off */
  const char *icase;   /* initial condition */
  const char *dump;    /* raw fp64 primitive dump */
  const char *path;
} Config;

int config_parse(Config *c, int argc, char **argv);
/* Per-step dependency radius: 3 RK stages x stencil radius 3 + max(njac, njac_warm) + 1.
 * Sets both the z halo and the x,y ghost depth. */
int config_reach(const Config *c);
/* Codec/IC threads for one of `nsets` concurrent users. */
int config_threads(const Config *c, int nsets);
/* 1 if store I/O overlaps compute, 0 if serial. */
int config_io_overlap(const Config *c);

/* ---- grid ---- */

#ifdef SIGR_WAVE
/* Acoustic wave equation u_tt = c^2 lap u: leapfrog in time, 8th-order Laplacian. The stored state
 * is u at levels n and n-1, plus the static c^2 in the slot that holds Sigma in the IGR build. */
#define NV 2                /* evolved: u^n, u^(n-1) */
#define NSTORE (NV + 1)     /* + c^2, static */
#else
#define NV 5                /* evolved: rho, rho*u, rho*v, rho*w, E */
#define NSTORE (NV + 1)     /* + Sigma */
#endif
#define BLOCK_BUFFERS 4     /* state slabs: current, scratch/RK register, prefetch, writing */
#define SIGMA_BUFFERS 3     /* Sigma slabs: current, prefetch, writing */

/* Reals per cell of host window memory and of device solver memory, shared with the allocators. */
#define WINDOW_REALS_PER_CELL (BLOCK_BUFFERS * NV + SIGMA_BUFFERS + NV + 2)
#define DEVICE_REALS_PER_CELL (3 * NV + 3)

typedef struct Grid {
  long nx, ny, nz;    /* global cells */
  /* ax,ay: allocated extents and strides. The rank owns nxi x nyi from (ix0,iy0), ax = nxi + 2*gx,
   * ghost depth gx = reach, refilled every step. A single rank fills its ghosts periodically,
   * so kernels never wrap. */
  long ax, ay, nxi, nyi, gx, ix0, iy0;
  int  px, py, rx, ry;  /* rank grid; (rx,ry) = (r/py, r%py) matches MPI_Cart_create */
  int  reach;
  long tz;            /* interior planes per block */
  long kp;            /* planes per slab: tz + 2*reach*tsteps */
  long nblk;
  double blast_p;     /* blast sphere pressure; 0 = default 100 */
  double mach;        /* TGV Mach number (p0 = 1/(gam M^2)); 0 = default 0.1 */
  int  icase_sod;
  int  icase_blast;   /* one high-pressure sphere in each 2pi cube */
  int  icase_turb;    /* random solenoidal modes, periodic over the whole box */
  double turb_lambda; /* wavelength of the modes in cells */
  int  turb_modes;
  int  zper;          /* z periodic: block_read wraps across the file ends */
  int  zslab_wrap;    /* in-slab z stencil wraps (in memory only); streamed slabs clamp */
  int  skew;          /* time-skewed blocking with more than one block */
  int  ts;            /* steps per pass */
  long stash_planes;  /* skewed: (ts+1) x 2R ring + ts x R block-0 wrap levels; 0 otherwise */
} Grid;

/* A computed region. x,y shrink across a step as z does: earlier stages compute wider. */
typedef struct Band { long k0, k1, j0, j1, i0, i1; } Band;

#define SIGR_FOR_BAND(b, j, i)                                      \
  for (long j = (b).j0; j < (b).j1; ++j)                           \
    for (long i = (b).i0; i < (b).i1; ++i)
/* The cells a rank owns. */
#define SIGR_FOR_INTERIOR(g, j, i)                                  \
  for (long j = (g).iy0; j < (g).iy0 + (g).nyi; ++j)              \
    for (long i = (g).ix0; i < (g).ix0 + (g).nxi; ++i)

/* Streamed: z window sized from hbm_bytes, requires tz >= reach*tsteps. */
int  grid_init(Grid *g, const Config *c, int nranks, int rank, long hbm_bytes);
/* In memory: whole domain resident, z wraps, one block. */
int  grid_init_incore(Grid *g, const Config *c, int nranks, int rank);
long grid_plane_cells(const Grid *g);   /* allocated, ghosts included */
long grid_store_cells(const Grid *g);   /* stored: interior only */
long grid_block_interior(const Grid *g, long b, long *i0);
/* Computed over useful cell-steps per sweep: skewed 1 + R (ts-1) / (2 nz), overlapped kp / tz. */
double grid_redundancy(const Grid *g, int ts);
/* Planes a step producing [k0,k1) can read: within reach of the band, clamped to the slab. */
static inline void slab_live(const Grid *g, long kp, long k0, long k1, long *a, long *b) {
  *a = k0 - g->reach < 0 ? 0 : k0 - g->reach;
  *b = k1 + g->reach > kp ? kp : k1 + g->reach;
}

/* ---- threads ---- */

/* One job slot: submit, do other work, wait. */
typedef struct Worker {
  pthread_t th; pthread_mutex_t m; pthread_cond_t cv;
  int (*fn)(void *); void *arg;
  int pending, stop, rc, started;
} Worker;

int  worker_start(Worker *w);
void worker_submit(Worker *w, int (*fn)(void *), void *arg);
int  worker_wait(Worker *w);        /* returns the job's rc */
void worker_stop(Worker *w);        /* idempotent */

/* Fork-join over n threads; the caller is thread 0. */
typedef struct Pool { int n; Worker *w; } Pool;

int  pool_start(Pool *p, int n);
void pool_stop(Pool *p);
/* fn(arg, tid, n) runs once per thread and partitions its own work; any nonzero rc propagates. */
int  pool_run(Pool *p, int (*fn)(void *, int, int), void *arg);

/* ---- memory ---- */

#define IO_ALIGN 4096
/* Zeroed, 4096-aligned (O_DIRECT), pinned in a GPU build. Host memory only. */
void *io_alloc(size_t n);
void  io_free(void *p);

double wall(void);   /* monotonic seconds */

/* ---- MPI (no-ops without USE_MPI or at one rank) ---- */

int  par_rank(void);
int  par_nranks(void);
void par_sum(double *v, int n);
void par_max_d(double *v, int n);
void par_max(real *v);
void par_min_long(long *v);
/* Ranks with v above factor x the median: sets flag[i] and *median, returns the count. */
int  slow_ranks(const double *v, int n, double factor, double *median, int *flag);
/* Stored planes a rank can keep in host memory given its budget, the window and a margin; at most nz - 1. */
long resident_auto_planes(long own_bytes, long window_bytes, long margin, long store_plane, long nz);

#ifdef __cplusplus
}
#endif

/* rocprofv3 marker ranges, enabled with -DSIGR_ROCTX. */
#ifdef SIGR_ROCTX
#include <rocprofiler-sdk-roctx/roctx.h>
#define RANGE(name) roctxRangePush(name)
#define RANGE_END() roctxRangePop()
#else
#define RANGE(name) ((void)0)
#define RANGE_END() ((void)0)
#endif

#endif
