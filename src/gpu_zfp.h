/* gpu_zfp: zfp fixed-rate compression of float fields on the GPU, bit-identical to CPU libzfp 1.0.1
 * (aligned fixed rate, no header). Every block takes gzfp_maxbits(rate) bits, so one thread codes one block.
 * Element (i, j) of a field is at field[i*sx + j*sy]; field f's stream is at out + f*gzfp_field_bytes(nx, ny, rate),
 * 8-byte aligned. Device pointers; calls are asynchronous on `stream` (NULL: default). Return 0 on success. */
#ifndef SIGR_GPU_ZFP_H
#define SIGR_GPU_ZFP_H
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

/* 1 (default): decode with zfp's ZFP_ROUND_LAST bias correction; 0: as default libzfp (ZFP_ROUND_NEVER) */
void   gzfp_set_round_last(int on);
int    gzfp_maxbits(double rate);   /* bits per 4x4 block */
size_t gzfp_field_bytes(int nx, int ny, double rate);   /* bytes of one field's stream */

/* field f at in[f]; `in` is a device array of device pointers */
int gzfp_encode2f(const float *const *in, int nfields, int nx, int ny, long sx, long sy,
                  double rate, void *out, void *stream);
int gzfp_decode2f(const void *in, int nfields, int nx, int ny, long sx, long sy,
                  double rate, float *const *out, void *stream);

/* field f at in + f*sf */
int gzfp_encode2f_uniform(const float *in, long sf, int nfields, int nx, int ny, long sx, long sy,
                          double rate, void *out, void *stream);
int gzfp_decode2f_uniform(const void *in, int nfields, int nx, int ny, long sx, long sy,
                          double rate, float *out, long sf, void *stream);

/* 3D: per field a group of 4 planes coded in 4x4x4 blocks; field f at in + f*sf, plane z at + z*sz,
 * stream at out + f*gzfp_field_bytes3(nx, ny, rate). Decoding writes only the interior. */
int    gzfp_maxbits3(double rate);
size_t gzfp_field_bytes3(int nx, int ny, double rate);
int gzfp_encode3f_uniform(const float *in, long sf, long sz, int nfields, int nx, int ny, long sx, long sy,
                          double rate, void *out, void *stream);
int gzfp_decode3f_uniform(const void *in, int nfields, int nx, int ny, long sx, long sy, double rate,
                          float *out, long sf, long sz, void *stream);

#ifdef __cplusplus
}
#endif
#endif
