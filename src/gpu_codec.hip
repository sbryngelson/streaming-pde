/* The store's fixed-rate codec on the GPU (gpu_zfp.hip, gpu_rd.hip), behind the GCodecOps hooks of io.h.
 * A slot holds the state fields' streams, then Sigma's, then zeros, as in the CPU codec. With dims 3, each group
 * of 4 planes is coded in 4x4x4 blocks and its 4 slots hold the group's 3D streams in the same order. */
#include <hip/hip_runtime.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "io.h"
#include "gpu.h"
#include "gpu_zfp.h"
#include "gpu_rd.h"

#define HOK(call) do { hipError_t e_ = (call); if (e_ != hipSuccess) { \
      fprintf(stderr, "gpu_codec: %s at %s:%d\n", hipGetErrorString(e_), __FILE__, __LINE__); return 1; } } while (0)

typedef struct {
  hipStream_t st;
  long C, ax, ay, ix0, iy0, nxi, nyi, pc, slot;
  int nf;                    /* fields a plane: NV, or NV + Sigma */
  int dims;                  /* 2, or 3: groups of 4 planes */
  double rate;
  size_t fb;                 /* one field's stream: a plane's (2D) or a 4-plane group's (3D) */
  size_t fq, fs;             /* a state field's and Sigma's stream: fb, or their own rates */
  float *dq, *ds;            /* C ghosted planes: NV state fields, and Sigma */
  char *cq, *cs;             /* their streams: C x NV x fb, C x fb */
  char *hst;                 /* C slots, pinned */
  void *rq, *rs;             /* rate-distortion contexts of state and Sigma, or NULL */
} GCtx;

static int g_rd = 0;
static double g_rd_min = 4, g_rate_sigma = 0;
extern "C" void gpu_codec_set_rd(int on, double min_bits, double rate_sigma) { g_rd = on != 0; g_rd_min = min_bits; g_rate_sigma = rate_sigma; }

static void *gc_create(const Grid *g, double rate, long slot, int nf, int dims) {
  GCtx *x = (GCtx *)calloc(1, sizeof *x);
  if (!x) return NULL;
  x->ax = g->ax; x->ay = g->ay; x->ix0 = g->ix0; x->iy0 = g->iy0; x->nxi = g->nxi; x->nyi = g->nyi;
  x->pc = g->ax * g->ay; x->slot = slot; x->rate = rate; x->nf = nf; x->dims = dims;
  x->fb = dims == 3 ? gzfp_field_bytes3((int)g->nxi, (int)g->nyi, rate) : gzfp_field_bytes((int)g->nxi, (int)g->nyi, rate);
  const char *e = getenv("SIGR_GC_CHUNK");
  x->C = e && atol(e) > 0 ? atol(e) : 16;
  /* Sigma at its own rate, the state at the rest of the slot: NV qr + sr = (NV + 1) rate */
  double qr = rate, sr = rate;
  if (dims == 3 && g_rd && g_rate_sigma > 0 && nf > NV) { sr = g_rate_sigma; qr = ((NV + 1) * rate - sr) / NV; }
  x->fq = dims == 3 ? gzfp_field_bytes3((int)g->nxi, (int)g->nyi, qr) : x->fb;
  x->fs = dims == 3 ? gzfp_field_bytes3((int)g->nxi, (int)g->nyi, sr) : x->fb;
  if (dims == 3) x->C = x->C < 4 ? 4 : x->C / 4 * 4;    /* whole groups a call */
  const size_t pb = (size_t)x->pc * sizeof(float);
  const long ns = dims == 3 ? x->C / 4 : x->C;    /* streams a call: planes, or groups */
  if (hipStreamCreateWithFlags(&x->st, hipStreamNonBlocking) != hipSuccess ||
      hipMalloc(&x->dq, (size_t)x->C * NV * pb) != hipSuccess || hipMalloc(&x->ds, (size_t)x->C * pb) != hipSuccess ||
      hipMalloc(&x->cq, (size_t)ns * NV * (x->fq > x->fb ? x->fq : x->fb)) != hipSuccess ||
      hipMalloc(&x->cs, (size_t)ns * (x->fs > x->fb ? x->fs : x->fb)) != hipSuccess ||
      hipHostMalloc(&x->hst, (size_t)x->C * (size_t)slot, hipHostMallocDefault) != hipSuccess) {
    fprintf(stderr, "gpu_codec: cannot allocate a context of %ld planes\n", x->C);
    return NULL;
  }
  memset(x->hst, 0, (size_t)x->C * (size_t)slot);    /* slot tails stay zero */
  if (dims == 3 && g_rd) {    /* state: slot (group, field) at group 4 NV pc, field pc, plane NV pc; Sigma: group 4 pc, plane pc */
    x->rq = grd_create((int)x->nxi, (int)x->nyi, 1, x->ax, (long)NV * x->pc, x->pc, 4L * NV * x->pc, NV, (unsigned)(ns * NV), qr, g_rd_min);
    x->rs = grd_create((int)x->nxi, (int)x->nyi, 1, x->ax, x->pc, 0, 4L * x->pc, 1, (unsigned)ns, sr, g_rd_min);
    if (!x->rq || !x->rs) return NULL;
  }
  return x;
}

static long gc_chunk(void *c) { return ((GCtx *)c)->C; }
static char *gc_stage(void *c) { return ((GCtx *)c)->hst; }
static unsigned gc_fb(void *c) { const GCtx *x = (const GCtx *)c; return (unsigned)(x->dims == 3 ? x->fb / 4 : x->fb); }

/* 3D: group gi's state streams at cq + gi NV fb, Sigma's at cs + gi fb; field v of plane k is (k NV + v) planes into the slab */
static int gc_encode3(GCtx *x, long np) {
  const size_t in0 = (size_t)x->iy0 * x->ax + x->ix0, ng = (size_t)np / 4, gs = 4 * (size_t)x->slot;
  if (x->rq) {
    if (grd_encode(x->rq, x->dq + in0, (unsigned)(ng * NV), x->cq, x->st) ||
        (x->nf > NV && grd_encode(x->rs, x->ds + in0, (unsigned)ng, x->cs, x->st))) return 1;
  } else
    for (size_t gi = 0; gi < ng; ++gi)
      if (gzfp_encode3f_uniform(x->dq + gi * 4 * NV * x->pc + in0, x->pc, (long)NV * x->pc, NV, (int)x->nxi, (int)x->nyi, 1, x->ax,
                                x->rate, x->cq + gi * NV * x->fb, x->st) ||
          (x->nf > NV && gzfp_encode3f_uniform(x->ds + gi * 4 * x->pc + in0, 4 * x->pc, x->pc, 1, (int)x->nxi, (int)x->nyi, 1, x->ax,
            x->rate, x->cs + gi * x->fb, x->st))) return 1;
  HOK(hipMemcpy2DAsync(x->hst, gs, x->cq, NV * x->fq, NV * x->fq, ng, hipMemcpyDeviceToHost, x->st));
  if (x->nf > NV) HOK(hipMemcpy2DAsync(x->hst + NV * x->fq, gs, x->cs, x->fs, x->fs, ng, hipMemcpyDeviceToHost, x->st));
  HOK(hipStreamSynchronize(x->st));
  return 0;
}

static int gc_encode(void *c, const real *slab, const real *sig, long np) {
  GCtx *x = (GCtx *)c;
  const size_t pb = (size_t)x->pc * sizeof(float), in0 = (size_t)x->iy0 * x->ax + x->ix0;
  if (x->dims == 3 && np % 4) { fprintf(stderr, "gpu_codec: --zfp-3d codes whole groups of 4 planes, got %ld\n", np); return 1; }
  HOK(hipMemcpyAsync(x->dq, slab, (size_t)np * NV * pb, hipMemcpyHostToDevice, x->st));
  HOK(hipMemcpyAsync(x->ds, sig, (size_t)np * pb, hipMemcpyHostToDevice, x->st));
  if (x->dims == 3) return gc_encode3(x, np);
  if (gzfp_encode2f_uniform(x->dq + in0, x->pc, (int)(np * NV), (int)x->nxi, (int)x->nyi, 1, x->ax, x->rate, x->cq, x->st) ||
      (x->nf > NV && gzfp_encode2f_uniform(x->ds + in0, x->pc, (int)np, (int)x->nxi, (int)x->nyi, 1, x->ax, x->rate, x->cs, x->st))) return 1;
  HOK(hipMemcpy2DAsync(x->hst, (size_t)x->slot, x->cq, NV * x->fb, NV * x->fb, (size_t)np, hipMemcpyDeviceToHost, x->st));
  if (x->nf > NV)
    HOK(hipMemcpy2DAsync(x->hst + NV * x->fb, (size_t)x->slot, x->cs, x->fb, x->fb, (size_t)np, hipMemcpyDeviceToHost, x->st));
  HOK(hipStreamSynchronize(x->st));
  return 0;
}

static int gc_decode(void *c, real *slab, real *sig, long np) {
  GCtx *x = (GCtx *)c;
  const size_t pb = (size_t)x->pc * sizeof(float), in0 = (size_t)x->iy0 * x->ax + x->ix0;
  if (x->dims == 3) {
    if (np % 4) { fprintf(stderr, "gpu_codec: --zfp-3d codes whole groups of 4 planes, got %ld\n", np); return 1; }
    const size_t ng = (size_t)np / 4, gs = 4 * (size_t)x->slot;
    HOK(hipMemcpy2DAsync(x->cq, NV * x->fq, x->hst, gs, NV * x->fq, ng, hipMemcpyHostToDevice, x->st));
    if (x->nf > NV) HOK(hipMemcpy2DAsync(x->cs, x->fs, x->hst + NV * x->fq, gs, x->fs, ng, hipMemcpyHostToDevice, x->st));
    else HOK(hipMemsetAsync(x->ds, 0, (size_t)np * pb, x->st));
    if (x->rq) {
      if (grd_decode(x->rq, x->cq, (unsigned)(ng * NV), x->dq + in0, x->st) ||
          (x->nf > NV && grd_decode(x->rs, x->cs, (unsigned)ng, x->ds + in0, x->st))) return 1;
    } else
      for (size_t gi = 0; gi < ng; ++gi)
        if (gzfp_decode3f_uniform(x->cq + gi * NV * x->fb, NV, (int)x->nxi, (int)x->nyi, 1, x->ax, x->rate,
                                  x->dq + gi * 4 * NV * x->pc + in0, x->pc, (long)NV * x->pc, x->st) ||
            (x->nf > NV && gzfp_decode3f_uniform(x->cs + gi * x->fb, 1, (int)x->nxi, (int)x->nyi, 1, x->ax, x->rate,
              x->ds + gi * 4 * x->pc + in0, 4 * x->pc, x->pc, x->st))) return 1;
  } else {
    HOK(hipMemcpy2DAsync(x->cq, NV * x->fb, x->hst, (size_t)x->slot, NV * x->fb, (size_t)np, hipMemcpyHostToDevice, x->st));
    if (x->nf > NV)
      HOK(hipMemcpy2DAsync(x->cs, x->fb, x->hst + NV * x->fb, (size_t)x->slot, x->fb, (size_t)np, hipMemcpyHostToDevice, x->st));
    else HOK(hipMemsetAsync(x->ds, 0, (size_t)np * pb, x->st));    /* Sigma not stored: reads back as 0 */
    if (gzfp_decode2f_uniform(x->cq, (int)(np * NV), (int)x->nxi, (int)x->nyi, 1, x->ax, x->rate, x->dq + in0, x->pc, x->st) ||
        (x->nf > NV && gzfp_decode2f_uniform(x->cs, (int)np, (int)x->nxi, (int)x->nyi, 1, x->ax, x->rate, x->ds + in0, x->pc, x->st))) return 1;
  }
  /* interior rows only; the exchange refills the ghosts */
  const size_t row = (size_t)x->ax * sizeof(float), w = (size_t)x->nxi * sizeof(float);
  for (long f = 0; f < np * NV; ++f)
    HOK(hipMemcpy2DAsync(slab + (size_t)f * x->pc + in0, row, x->dq + (size_t)f * x->pc + in0, row, w, (size_t)x->nyi,
                         hipMemcpyDeviceToHost, x->st));
  for (long f = 0; f < np; ++f)
    HOK(hipMemcpy2DAsync(sig + (size_t)f * x->pc + in0, row, x->ds + (size_t)f * x->pc + in0, row, w, (size_t)x->nyi,
                         hipMemcpyDeviceToHost, x->st));
  HOK(hipStreamSynchronize(x->st));
  return 0;
}

static void gc_destroy(void *c) {
  GCtx *x = (GCtx *)c;
  if (!x) return;
  grd_destroy(x->rq); grd_destroy(x->rs);
  hipFree(x->dq); hipFree(x->ds); hipFree(x->cq); hipFree(x->cs); hipHostFree(x->hst); hipStreamDestroy(x->st);
  free(x);
}

static const GCodecOps OPS = { gc_create, gc_chunk, gc_stage, gc_encode, gc_decode, gc_fb, gc_destroy };
extern "C" const GCodecOps *gpu_codec_ops(void) { return &OPS; }
