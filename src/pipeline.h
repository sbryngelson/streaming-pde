#ifndef SIGR_PIPELINE_H
#define SIGR_PIPELINE_H
/* x,y halo exchange and the streaming sweep (overlapped temporal blocking over z-slabs). */
#include "core.h"
#include "io.h"
#include "gpu.h"
#ifdef __cplusplus
extern "C" {
#endif

/* Halo: x,y ghost fill of depth reach, every step. z is never exchanged; it streams. */
int  halo_init(const Grid *g);          /* idempotent; builds the Cartesian communicator */
void halo_finalize(void);
/* Reject decompositions the exchange cannot serve. */
int  halo_check(const Grid *g, const Config *c, int nranks);
/* Fill the ghosts of nf fields, x then y so the corners are correct. */
void halo_exchange(real *slab, const Grid *g, long kp, int nf);
void halo_barrier(void);
/* One axis between packed buffers laid out [side][plane-field][element]; may be device pointers under GPU-aware MPI. */
void halo_sendrecv_axis(const real *send, real *recv, const Grid *g, long kp, int nf, int axis);
int  halo_gpu_aware(void);

/* Sweep: each block of tz interior planes advances tsteps steps from tz + 2*reach*tsteps planes,
 * bit-identical to unblocked stepping. Four rotating slabs (current, scratch, prefetch, writing)
 * avoid copies between stages. */
typedef struct Sweep {
  real *buf[BLOCK_BUFFERS], *sbuf[SIGMA_BUFFERS];
  real *div, *signew, *b;      /* host solver workspace */
  /* first planes of the file, saved before block 0 overwrites them: the last block's wrapped z halo */
  real *wrap, *wrapsig;
  long  wrap_n, kp;
  real *stq, *stsig;           /* skewed-blocking stash (state, Sigma), CPU path */
  real  wave_max;              /* global max wave speed, for the CFL dt */
  GpuState gpu; int gpu_on;
  Worker wr_worker, rd_worker; /* write the finished block / read the one after next */
  StoreIO wr_io, rd_io;
  int threads_on;
} Sweep;

int  sweep_alloc(Sweep *w, const Grid *g);
void sweep_free(Sweep *w);
/* Write the initial condition to every slot, seed Sigma, and find the global wave speed. */
int  sweep_alloc_gpu_first(Sweep *w, const Grid *g, const Config *c);
int  sweep_layout(Sweep *w, Store *s, const Grid *g, const Config *c, real gam);
long layout_chunk(const Sweep *w, const Store *s);   /* planes per layout write */
/* planes per checksum read: kp, rounded down to whole 4-plane groups for 3D ZFP */
long checksum_chunk(const Grid *g, int gdims);
extern long sweep_wave_scans;   /* test counter */
/* checksum and l2 are global over ranks, interior only */
int  sweep_run(Sweep *w, Store *s, const Grid *g, const Config *c, real gam, int nsweeps,
               double *out_checksum, double *out_l2, int verbose);
/* test hook: round-trip planes [k, k+n) through the stash at plane s; 0 on success */
int sweep_stash_roundtrip(Sweep *w, const Grid *g, real *slab, real *sig, long k, long s, long n);

#ifdef __cplusplus
}
#endif
#endif
