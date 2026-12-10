#ifndef SIGR_GPU_H
#define SIGR_GPU_H
/* Device solver: RK3 steps of a slab held in device memory, and the x,y halo exchange. */
#include "core.h"

typedef struct GpuState {
  void  *s;                       /* hipStream_t, void* so plain C can include this */
  void  *s2;                      /* high-priority stream for the halo exchange */
  real  *q, *scratch, *div, *sig, *signew, *b;
  size_t nq, nc;
  void  *face_d, *face_h;         /* packed halo faces: device, pinned host */
  size_t face_cap;
  size_t pc; real *stq, *stsig; long st_planes;   /* plane cells; skewed-blocking stash */
} GpuState;

#ifdef __cplusplus
extern "C" {
#endif
/* store hooks of the GPU codec (gpu_codec.hip) */
struct GCodecOps;
const struct GCodecOps *gpu_codec_ops(void);
/* rate-distortion coding of 3D groups (gpu_rd.hip); rate_sigma > 0 codes Sigma at that rate. Call before store_set_gpu_codec */
void gpu_codec_set_rd(int on, double min_bits, double rate_sigma);
int  gpu_present(void);
int  gpu_pci_bus(char *buf, int len);   /* this rank's device, e.g. 0000:02:00.0; 0 on success */
void gpu_profile(int on);              /* resume/pause rocprofv3 collection */
void gpu_exchange_phases(double out[7]);   /* cumulative s: pack, d2h, mpi, h2d, unpack; bytes; barrier wait */
void gpu_set_step(int t);
void gpu_overlap_stats(double out[2]);   /* overlapped steps: exchange wall s, core GPU s */
void gpu_step_stats(double out[2]);   /* cumulative: host launch s, GPU-event span s of gpu_step_slab */
void gpu_wait_by(double out[16]);   /* barrier wait s by [step in block][axis] */
int  gpu_alloc(GpuState *G, const Grid *g, long kp);
int  gpu_mem_last_mode(void);          /* SIGR_GPU_MEM of the last state allocation: 0 hip, 1 thp, 2 huge2m, 3 huge1g */
long gpu_mem_pool_free(long page);     /* bytes free in the hugetlb pool of that page size */
void gpu_free(GpuState *G);
int  gpu_put_state(GpuState *G, const real *q);
int  gpu_get_state(GpuState *G, real *q);
int  gpu_put_slab(GpuState *G, const real *q, const real *sig);   /* state + Sigma */
int  gpu_get_slab(GpuState *G, real *q, real *sig);
int  gpu_stash_alloc(GpuState *G, long planes);
/* skewed blocking: stash planes [s, s+n) -> slab planes [k, k+n) when to_slab, else the reverse */
int  gpu_stash_copy(GpuState *G, int to_slab, long k, long s, long n);
int  gpu_sync(GpuState *G);
/* one RK3 step producing planes [k0,k1); mirrors step_slab */
int  gpu_step_slab(GpuState *G, const Grid *g, const Config *c, long kp,
                   long k0, long k1, real gam, real h, real dt, int njac);
/* x,y ghost fill. One rank: device-to-device wrap. Several: pack, MPI (GPU-aware or via pinned host), unpack. */
int  gpu_exchange_faces(GpuState *G, const Grid *g, long kp);
/* as gpu_exchange_faces, for slab planes [k0, k0 + n) only */
int  gpu_exchange_faces_range(GpuState *G, const Grid *g, long k0, long n);
/* as gpu_step_slab; with exch_next, also exchanges the next step's faces on s2 while the last stage's core
 * computes. *exchanged reports whether the next step's ghosts are already valid. */
int  gpu_step_slab_ex(GpuState *G, const Grid *g, const Config *c, long kp, long k0, long k1, real gam, real h,
                      real dt, int njac, int exch_next, int *exchanged);
/* seconds per launch of: flux x, y, z, source, one Jacobi sweep, one RK combine */
int  gpu_breakdown(GpuState *G, const Grid *g, const Config *c, long kp, long k0, long k1,
                   real gam, real h, int reps, double out[6]);
#ifdef __cplusplus
}
#endif
#endif
