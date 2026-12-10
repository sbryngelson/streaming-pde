/* gpu_rd: zfp fixed-rate classes chosen per block by rate and distortion within a fixed-size slot.
 * Slot s is field s % nf of group s / nf: its 4 planes at in + (s / nf) sg + (s % nf) sf, plane z at + z sz,
 * element (i, j) at + i sx + j sy; its stream at out + s gzfp_field_bytes3(nx, ny, rate). Device pointers, async on `stream`. */
#ifndef SIGR_GPU_RD_H
#define SIGR_GPU_RD_H
#ifdef __cplusplus
extern "C" {
#endif
/* minbits: the lowest class a block may take, in bits per value */
void *grd_create(int nx, int ny, long sx, long sy, long sz, long sf, long sg, int nf, unsigned maxslot, double rate, double minbits);
int   grd_encode(void *c, const float *in, unsigned nslot, void *out, void *stream);
int   grd_decode(void *c, const void *in, unsigned nslot, float *out, void *stream);
void  grd_destroy(void *c);
#ifdef __cplusplus
}
#endif
#endif
