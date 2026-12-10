#ifndef SIGR_TILED_H
#define SIGR_TILED_H
/* x-y tiling: the cross-section is split into b x b tiles that each stream in z, so GPU memory
 * holds (b + 2R)^2-point planes (R = reach * tsteps) instead of whole cross-sections. */
#include "core.h"
#ifdef __cplusplus
extern "C" {
#endif
/* Single rank only; needs a fixed --dt and --sigma-burnin 0. */
int tiled_run(const Config *c, int nranks, int rank);
#ifdef __cplusplus
}
#endif
#endif
