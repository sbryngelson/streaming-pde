#ifndef SIGR_IO_H
#define SIGR_IO_H
/* Per-plane zfp compression and the slotted state file. */
#include <sys/types.h>
#include "core.h"
#ifdef __cplusplus
extern "C" {
#endif

/* ---- codec ---- */

/* Each plane gets a fixed-size slot; in accuracy mode the tolerance is coarsened until the plane fits,
 * so a write never overflows its slot. */
typedef struct CodecState {
  Codec  mode;
  double tol0, rate;
  int    store_prec;
  long   slot;        /* bytes per plane on disk, 4096-aligned */
  int    use_bg;      /* planes are coded as q - bg[field] */
  double bg[NSTORE];
  int    nf;          /* fields stored per plane: NSTORE, or NV without Sigma */
} CodecState;

/* plane_bytes: size of one NSTORE-field plane */
int  codec_init(CodecState *k, const Config *c, long plane_bytes);
/* Set bg to the per-field mean of the initial condition. Call before the first write. */
int  codec_background_from_ic(CodecState *k, const Grid *g, const Config *c, real gam);
/* Encode the fields of a dense ax x ay plane into dst (at most k->slot bytes). tol_used records the
 * mode used: 0 reversible, >0 accuracy, <0 fixed rate. */
int  codec_encode_plane(const CodecState *k, const real *src, char *dst, long ax, long ay,
                        unsigned sizes[NSTORE], float *tol_used);
int  codec_decode_plane(const CodecState *k, real *dst, const char *src, long ax, long ay,
                        const unsigned sizes[NSTORE], float tol_used);
/* Round in place to `bits` of float precision */
void codec_round_store_prec(real *v, long n, int bits);

/* ---- store ---- */

/* Staging buffers and a thread pool for one reader or writer. Concurrent readers and writers need separate ones. */
struct GCodecOps;
typedef struct StoreIO {
  int    nt;
  char **cbuf;     /* nt O_DIRECT slot buffers */
  real **pack;     /* nt dense interior planes */
  Pool   pool;
  void  *gctx;     /* GPU codec context, or NULL */
  const struct GCodecOps *gops;
} StoreIO;

/* GPU fixed-rate codec hooks (gpu_codec.hip). Output matches the CPU rate codec byte for byte. */
typedef struct GCodecOps {
  void *(*create)(const Grid *g, double rate, long slot, int nf, int dims);   /* dims 3: groups of 4 planes in 4x4x4 blocks */
  long  (*chunk)(void *ctx);                                                  /* planes per call */
  char *(*stage)(void *ctx);                                                  /* host staging for chunk slots */
  int   (*encode)(void *ctx, const real *slab, const real *sig, long np);
  int   (*decode)(void *ctx, real *slab, real *sig, long np);
  unsigned (*field_bytes)(void *ctx);
  void  (*destroy)(void *ctx);
} GCodecOps;

/* State file: one fixed slot per plane, interior only (ghosts come from exchange). A sidecar index
 * holds each plane's tolerance and per-field sizes. */
typedef struct Store {
  int        fd;
  long       slot, nz;
  CodecState k;
  float     *tol;
  unsigned  *sizes;     /* nz * NSTORE */
  unsigned  *used;      /* nz: occupied bytes; only these are transferred */
  long       coarsened, rate_fallback;
  double     worst_tol;
  char       idxpath[4096];
  StoreIO    main;
  int        direct;    /* O_DIRECT in effect */
  real      *rq, *rsig;  /* resident planes held in memory, interior only */
  long       r0;         /* rgroup == 0: resident planes are [r0, nz) */
  int        rgroup;     /* > 0: the last rkeep planes of each group of rgroup are resident */
  long       rkeep, rcount;
  int        merge;     /* slots per I/O request */
  const GCodecOps *gops; /* non-NULL: GPU codec */
  const Grid *gg;
  int gdims;            /* 3: transfers cover whole groups of 4 planes */
  long       nreq;      /* I/O requests issued */
} Store;

/* Open the per-rank file ("<path>.rNNNNN" when multi-rank) and check free space. */
int  store_open(Store *s, const Config *c, const Grid *g, int reuse);
int  store_io_init(StoreIO *io, const Store *s, const Grid *g, int nthreads);
void store_io_free(StoreIO *io);
/* slab: NV fields per plane; sig: one. io NULL uses the store's own staging. A reader and a writer
 * may run concurrently on disjoint plane ranges. */
int  store_write(Store *s, StoreIO *io, const real *slab, const real *sig, long p0, long np,
                 const Grid *g);
int  store_read(Store *s, StoreIO *io, real *slab, real *sig, long p0, long np, const Grid *g);
/* Keep about q planes in memory. load: fill them from the file. */
int  store_set_resident(Store *s, const Grid *g, long q, int load);
/* Use the GPU fixed-rate codec (needs --codec rate and fp32). */
int  store_set_gpu_codec(Store *s, const GCodecOps *ops, const Grid *g, int dims);
/* Index of plane p among resident planes, or -1 */
long store_resident_index(const Store *s, long p);
/* Write resident planes to their slots so the file is complete */
int  store_flush_resident(Store *s, const Grid *g);
int  store_save_index(Store *s, const Config *c);
/* Throttle all transfers to bytes_per_s (0: off) */
void io_set_cap(double bytes_per_s);
void store_reset_counters(Store *s);
long long store_bytes(const Store *s);
void store_close(Store *s);
/* pread/pwrite all n bytes at off. 0 on success */
int store_io_at(int fd, void *buf, size_t n, off_t off, int write);

#ifdef __cplusplus
}
#endif
#endif
