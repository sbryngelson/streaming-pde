/* Slotted state file: per-plane zfp coding, O_DIRECT reads and writes on a thread pool, and resident planes. */
#define _GNU_SOURCE   /* O_DIRECT */
#include <math.h>
#include "io.h"
#include <time.h>
#include <pthread.h>
#include <errno.h>
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/statvfs.h>
#include <unistd.h>
#include <zfp.h>

/* ---- codec ---- */

#define CODEC_MAX_COARSEN 10

/* Round to nearest, zeroing low mantissa bits, so a lossless pass compresses better. */
void codec_round_store_prec(real *v, long n, int bits) {
  if (bits >= (int)(sizeof(real) * 8)) return;
  if (sizeof(real) == 4) {
    const unsigned keep = bits == 16 ? 13u : 0u;
    if (!keep) return;
    const unsigned mask = ~((1u << keep) - 1u), half = 1u << (keep - 1);
    for (long i = 0; i < n; ++i) {
      unsigned b;
      memcpy(&b, &v[i], 4);
      const unsigned lo = b & ~mask;
      b &= mask;
      if (lo > half) b += 1u << keep;
      memcpy(&v[i], &b, 4);
    }
  } else {
    const unsigned keep = bits == 16 ? 42u : (bits == 32 ? 29u : 0u);
    if (!keep) return;
    const unsigned long long mask = ~((1ULL << keep) - 1ULL), half = 1ULL << (keep - 1);
    for (long i = 0; i < n; ++i) {
      unsigned long long b;
      memcpy(&b, &v[i], 8);
      const unsigned long long lo = b & ~mask;
      b &= mask;
      if (lo > half) b += 1ULL << keep;
      memcpy(&v[i], &b, 8);
    }
  }
}

static zfp_type zt(void) { return sizeof(real) == 4 ? zfp_type_float : zfp_type_double; }

/* The mode follows from tol alone: 0 reversible, >0 accuracy, <0 fixed rate of -tol bits/value. */
static void cfg_stream(zfp_stream *s, double tol) {
  if (tol == 0)     zfp_stream_set_reversible(s);
  else if (tol > 0) zfp_stream_set_accuracy(s, tol);
  else              zfp_stream_set_rate(s, -tol, zt(), 2, zfp_true);
}

static size_t field_max_size(const CodecState *k, long ax, long ay) {
  zfp_field *f = zfp_field_2d(NULL, zt(), (uint)ax, (uint)ay);
  zfp_stream *s = zfp_stream_open(NULL);
  cfg_stream(s, k->mode == CODEC_LOSSLESS ? 0.0 : (k->mode == CODEC_RATE ? -k->rate : k->tol0));
  const size_t n = zfp_stream_maximum_size(s, f);
  zfp_stream_close(s);
  zfp_field_free(f);
  return n + 4096;
}

int codec_init(CodecState *k, const Config *c, long plane_bytes) {
  memset(k, 0, sizeof *k);
  k->mode = c->codec; k->tol0 = c->tol; k->rate = c->rate; k->store_prec = c->store_prec;
  k->nf = c->store_sigma == 0 ? NV : NSTORE;
  plane_bytes = plane_bytes / NSTORE * k->nf;
  if (c->codec == CODEC_NONE) {
    k->slot = (plane_bytes + 4095) / 4096 * 4096;
    return 0;
  }
  if (c->codec == CODEC_HALF) {                 /* raw binary16, no zfp */
    k->slot = (plane_bytes / (long)sizeof(real) * 2 + 4095) / 4096 * 4096;
    return 0;
  }
  /* zfp needs at least 4 bits/value (one 64-bit word per 4x4 block), which caps the ratio. */
  const double max_expect = (double)(sizeof(real) * 8) / 4.0;
  if (c->expect > max_expect) {
    fprintf(stderr, "codec: --expect %.1f exceeds the %.0fx ceiling of zfp's 4 bits/value "
            "floor on %zu-bit data\n", c->expect, max_expect, sizeof(real) * 8);
    return 1;
  }
  /* headroom for per-field zfp headers */
  k->slot = (long)((double)plane_bytes / c->expect) + NV * 1024;
  k->slot = (k->slot + 4095) / 4096 * 4096;
  if (k->slot < 4096) k->slot = 4096;
  return 0;
}

/* Code one field. zfp does not bounds-check its stream, so buf must be sized by zfp_stream_maximum_size. */
static size_t zfp_one(real *data, void *buf, size_t bufsz, long ax, long ay, double tol,
                      int compress) {
  zfp_field *f = zfp_field_2d(data, zt(), (uint)ax, (uint)ay);
  zfp_stream *s = zfp_stream_open(NULL);
  cfg_stream(s, tol);
  bitstream *bs = stream_open(buf, bufsz);
  zfp_stream_set_bit_stream(s, bs);
  zfp_stream_rewind(s);
  const size_t n = compress ? zfp_compress(s, f) : zfp_decompress(s, f);
  zfp_stream_close(s);
  stream_close(bs);
  zfp_field_free(f);
  return n;
}

int codec_encode_plane(const CodecState *k, const real *src, char *dst, long ax, long ay,
                       unsigned sizes[NSTORE], float *tol_used) {
  const long fc = ax * ay;
  if (k->mode == CODEC_NONE) {
    memcpy(dst, src, (size_t)fc * k->nf * sizeof *src);
    for (int v = 0; v < NSTORE; ++v) sizes[v] = v < k->nf ? (unsigned)(fc * (long)sizeof *src) : 0;
    *tol_used = 0;
    return 0;
  }
  if (k->mode == CODEC_HALF) {                  /* values outside the binary16 range are refused */
    _Float16 *h = (_Float16 *)dst;
    for (long i = 0; i < fc * k->nf; ++i) {
      h[i] = (_Float16)src[i];
      if (!isfinite((double)h[i]) && isfinite((double)src[i])) {
        fprintf(stderr, "codec: %g is beyond the binary16 range of --codec half\n", (double)src[i]);
        return 1;
      }
    }
    for (int v = 0; v < NSTORE; ++v) sizes[v] = v < k->nf ? (unsigned)(fc * 2) : 0;
    *tol_used = 0;
    return 0;
  }
  const size_t sn = field_max_size(k, ax, ay);
  char *scratch = (char *)malloc(sn);
  real *work = (real *)malloc((size_t)fc * sizeof *work);
  if (!scratch || !work) { free(scratch); free(work); return 1; }

  double tol = k->mode == CODEC_LOSSLESS ? 0.0 : (k->mode == CODEC_RATE ? -k->rate : k->tol0);
  /* Until the plane fits: reversible -> accuracy, tolerance x4 up to CODEC_MAX_COARSEN times -> fixed rate. */
  int tries = 0, fits = 0;
  for (;;) {
    long total = 0;
    fits = 1;
    for (int v = k->nf; v < NSTORE; ++v) sizes[v] = 0;
    for (int v = 0; v < k->nf && fits; ++v) {
      memcpy(work, src + (size_t)v * fc, (size_t)fc * sizeof *work);
      if (k->use_bg) { const real b = (real)k->bg[v]; for (long i = 0; i < fc; ++i) work[i] -= b; }
      if (k->store_prec < (int)(sizeof(real) * 8))
        codec_round_store_prec(work, fc, k->store_prec);
      const size_t n = zfp_one(work, scratch, sn, ax, ay, tol, 1);
      if (n == 0 || total + (long)n > k->slot) { fits = 0; break; }
      memcpy(dst + total, scratch, n);
      sizes[v] = (unsigned)n;
      total += (long)n;
    }
    if (fits || tol < 0) break;
    if (tol == 0) { tol = k->tol0; ++tries; continue; }
    if (tries < CODEC_MAX_COARSEN) { tol *= 4.0; ++tries; continue; }
    /* Fixed rate that fits the slot: zfp rounds each 4x4 block up to a 64-bit word, so round the rate down to a multiple of 4. */
    const long nb = ((ax + 3) / 4) * ((ay + 3) / 4);
    const long words = ((long)(k->slot / k->nf) * 8) / 64 / nb;
    tol = -(double)(words * 4);
    if (words < 1) break;
    ++tries;
  }
  free(scratch); free(work);
  if (!fits) {
    fprintf(stderr, "codec: a plane will not fit slot %ld even in rate mode "
            "(--expect %.1f too aggressive)\n", k->slot,
            (double)(ax * ay * k->nf * (long)sizeof(real)) / (double)k->slot);
    return 1;
  }
  *tol_used = (float)tol;
  return 0;
}

int codec_decode_plane(const CodecState *k, real *dst, const char *src, long ax, long ay,
                       const unsigned sizes[NSTORE], float tol_used) {
  const long fc = ax * ay;
  if (k->mode == CODEC_NONE) {
    memcpy(dst, src, (size_t)fc * k->nf * sizeof *dst);
    return 0;
  }
  if (k->mode == CODEC_HALF) {
    const _Float16 *h = (const _Float16 *)src;
    for (long i = 0; i < fc * k->nf; ++i) dst[i] = (real)h[i];
    return 0;
  }
  long off = 0;
  for (int v = 0; v < k->nf; ++v) {
    const size_t n = sizes[v] ? sizes[v] : (size_t)k->slot;
    if (zfp_one(dst + (size_t)v * fc, (void *)(src + off), n, ax, ay, (double)tol_used, 0) == 0)
      return 1;
    if (k->use_bg) { const real b = (real)k->bg[v]; real *d = dst + (size_t)v * fc; for (long i = 0; i < fc; ++i) d[i] += b; }
    off += (long)sizes[v];
  }
  return 0;
}

/* ---- store ---- */

#define STORE_MAGIC 0x53494752u   /* "SIGR" */
/* Index file header. The codec settings are checked on --reuse, since a mismatch would decode silently to garbage. */
typedef struct { unsigned magic, version; int codec, store_prec; long nz, slot; double tol0, rate; int use_bg; double bg[NSTORE]; } IdxHeader;
typedef struct { double rd_min, rate_sigma; } IdxRd;    /* follows the header in version 4 (--zfp-rd) */

static long align_up(long n) { return (n + 4095) / 4096 * 4096; }

long long store_bytes(const Store *s) {
  struct stat st;
  return fstat(s->fd, &st) == 0 ? (long long)st.st_size : -1;
}

void store_reset_counters(Store *s) { s->coarsened = 0; s->rate_fallback = 0; s->worst_tol = 0; }

int store_io_init(StoreIO *io, const Store *s, const Grid *g, int nthreads) {
  memset(io, 0, sizeof *io);
  io->nt = nthreads < 1 ? 1 : nthreads;
  io->cbuf = (char **)calloc((size_t)io->nt, sizeof *io->cbuf);
  io->pack = (real **)calloc((size_t)io->nt, sizeof *io->pack);
  if (!io->cbuf || !io->pack) { store_io_free(io); return 1; }
  for (int i = 0; i < io->nt; ++i) {
    io->cbuf[i] = (char *)io_alloc((size_t)s->slot * (size_t)(s->merge > 1 ? s->merge : 1));
    io->pack[i] = (real *)io_alloc((size_t)grid_store_cells(g) * NSTORE * sizeof **io->pack);
    if (!io->cbuf[i] || !io->pack[i]) { store_io_free(io); return 1; }
  }
  if (io->nt > 1 && pool_start(&io->pool, io->nt))
    fprintf(stderr, "store: codec pool failed to start, running single-threaded\n");
  if (s->gops) {
    io->gops = s->gops;
    if (!(io->gctx = s->gops->create(s->gg, s->k.rate, s->slot, s->k.nf, s->gdims))) { store_io_free(io); return 1; }
  }
  return 0;
}

void store_io_free(StoreIO *io) {
  pool_stop(&io->pool);
  for (int i = 0; i < io->nt; ++i) {
    if (io->cbuf) io_free(io->cbuf[i]);
    if (io->pack) io_free(io->pack[i]);
  }
  free(io->cbuf); free(io->pack);
  io->cbuf = NULL; io->pack = NULL; io->nt = 0;
  if (io->gctx && io->gops) io->gops->destroy(io->gctx);
  io->gctx = NULL; io->gops = NULL;
}

int store_set_gpu_codec(Store *s, const GCodecOps *ops, const Grid *g, int dims) {
  if (s->k.mode != CODEC_RATE || sizeof(real) != 4) {
    fprintf(stderr, "store: the GPU codec needs --codec rate and an fp32 build\n");
    return 1;
  }
  s->gops = ops; s->gg = g; s->gdims = dims;
  if (!(s->main.gctx = ops->create(g, s->k.rate, s->slot, s->k.nf, dims))) return 1;
  s->main.gops = ops;
  if ((long)ops->field_bytes(s->main.gctx) * s->k.nf > s->slot) {
    fprintf(stderr, "store: a plane's %d x %u B of fixed-rate streams exceed the %ld B slot (raise --expect to 32/rate)\n",
            s->k.nf, ops->field_bytes(s->main.gctx), s->slot);
    return 1;
  }
  return 0;
}

/* GPU codec path: whole slots, one request per chunk of planes; the index is filled as the CPU rate codec would. */
static int gpu_file_io(Store *s, StoreIO *io, real *slab, real *sig, long p0, long np, const Grid *g, int write) {
  StoreIO *u = io && io->gctx ? io : &s->main;
  const GCodecOps *o = s->gops;
  const long C = o->chunk(u->gctx);
  char *st = o->stage(u->gctx);
  const unsigned fb = o->field_bytes(u->gctx);
  const size_t pc = (size_t)grid_plane_cells(g), ps = pc * NV;
  if (s->gdims == 3 && (p0 % 4 || np % 4)) {
    fprintf(stderr, "store: --zfp-3d needs reads and writes of whole 4-plane groups, got planes [%ld, %ld)\n", p0, p0 + np);
    return 1;
  }
  for (long q0 = 0; q0 < np; q0 += C) {
    const long n = np - q0 < C ? np - q0 : C;
    const off_t off = (off_t)(p0 + q0) * s->slot;
    if (write) {
      if (o->encode(u->gctx, slab + (size_t)q0 * ps, sig + (size_t)q0 * pc, n)) return 1;
      for (long q = 0; q < n; ++q) {
        const long pl = p0 + q0 + q;
        for (int v = 0; v < NSTORE; ++v) s->sizes[(size_t)pl * NSTORE + v] = v < s->k.nf ? fb : 0;
        s->used[pl] = (unsigned)(fb * s->k.nf);
        s->tol[pl] = (float)-s->k.rate;
      }
      if (store_io_at(s->fd, st, (size_t)n * (size_t)s->slot, off, 1)) return 1;
    } else {
      if (store_io_at(s->fd, st, (size_t)n * (size_t)s->slot, off, 0)) return 1;
      if (o->decode(u->gctx, slab + (size_t)q0 * ps, sig + (size_t)q0 * pc, n)) return 1;
    }
    ++s->nreq;
  }
  return 0;
}

void store_close(Store *s) {
  if (s->fd > 0) close(s->fd);
  free(s->tol); free(s->sizes); free(s->used);
  store_io_free(&s->main);
  free(s->rq); free(s->rsig); s->rq = s->rsig = NULL;
  s->fd = -1; s->tol = NULL; s->sizes = NULL; s->used = NULL;
}

int store_open(Store *s, const Config *c, const Grid *g, int reuse) {
  memset(s, 0, sizeof *s);
  s->nz = g->nz;
  if (codec_init(&s->k, c, grid_store_cells(g) * NSTORE * (long)sizeof(real))) return 1;
  s->slot = s->k.slot;
  s->merge = c->io_merge > 1 ? c->io_merge : 1;
  s->gops = NULL; s->gg = NULL;
  if (c->io_cap_mbs > 0) io_set_cap(c->io_cap_mbs * 1e6);

  char path[4096];
  if (par_nranks() > 1) snprintf(path, sizeof path, "%s.r%05d", c->path, par_rank());
  else                  snprintf(path, sizeof path, "%s", c->path);

  s->fd = -1;
  if (c->direct > 0) {
    s->fd = open(path, O_RDWR | O_CREAT | O_DIRECT, 0644);
    if (s->fd >= 0) s->direct = 1;
    else if (errno != EINVAL)   /* e.g. tmpfs */
      fprintf(stderr, "store: O_DIRECT open failed (%s), retrying buffered\n", strerror(errno));
  }
  if (s->fd < 0) s->fd = open(path, O_RDWR | O_CREAT, 0644);
  if (s->fd < 0) { perror("store: open"); return 1; }

  /* Check free space, counting only blocks the file does not already hold. */
  struct statvfs vfs;
  if (fstatvfs(s->fd, &vfs) == 0) {
    const long long avail = (long long)((double)vfs.f_bavail * (double)vfs.f_frsize * 0.97);
    struct stat sb;
    const long long have = fstat(s->fd, &sb) == 0 ? (long long)sb.st_blocks * 512 : 0;
    long long want = (long long)s->nz * s->slot - have;
    if (want < 0) want = 0;
    if (want > avail) {
      fprintf(stderr, "store: %lld slots of %ld B need %.1f GiB but only %.1f GiB is "
              "available (0.97 of free)\n", (long long)s->nz, s->slot,
              (double)want / (1 << 30), (double)avail / (1 << 30));
      close(s->fd);
      return 1;
    }
  }
  if (ftruncate(s->fd, (off_t)s->nz * s->slot) != 0) {
    perror("store: ftruncate"); close(s->fd); return 1;
  }

  s->tol = (float *)calloc((size_t)s->nz, sizeof *s->tol);
  s->sizes = (unsigned *)calloc((size_t)s->nz * NSTORE, sizeof *s->sizes);
  s->used = (unsigned *)calloc((size_t)s->nz, sizeof *s->used);
  if (!s->tol || !s->sizes || !s->used) { store_close(s); return 1; }

  snprintf(s->idxpath, sizeof s->idxpath, "%s.idx", path);
  if (reuse) {
    FILE *f = fopen(s->idxpath, "rb");
    if (!f) { fprintf(stderr, "store: --reuse needs %s\n", s->idxpath); store_close(s); return 1; }
    IdxHeader h;
    /* version 2: 2D planes; 3: --zfp-3d groups of 4 planes; 4: 3 plus --zfp-rd */
    int bad = fread(&h, sizeof h, 1, f) != 1 || h.magic != STORE_MAGIC || (h.version < 2 || h.version > 4);
    if (!bad && ((h.version >= 3) != (c->zfp3d != 0) || (h.version == 4) != (c->zfp_rd != 0))) {
      fprintf(stderr, "store: %s was written with --zfp-3d %d --zfp-rd %d; this run asks for --zfp-3d %d --zfp-rd %d\n", s->idxpath,
              h.version >= 3, h.version == 4, c->zfp3d, c->zfp_rd);
      bad = 1;
    }
    if (!bad && h.version == 4) {
      IdxRd r;
      bad = fread(&r, sizeof r, 1, f) != 1;
      if (!bad && (r.rd_min != c->zfp_rd_min || r.rate_sigma != c->rate_sigma)) {
        fprintf(stderr, "store: %s was written with --zfp-rd-min %g --rate-sigma %g; this run asks for %g, %g\n", s->idxpath,
                r.rd_min, r.rate_sigma, c->zfp_rd_min, c->rate_sigma);
        bad = 1;
      }
    }
    if (!bad) { s->k.use_bg = h.use_bg; memcpy(s->k.bg, h.bg, sizeof h.bg); }
    if (!bad && (h.codec != (int)c->codec || h.store_prec != c->store_prec ||
                 h.nz != s->nz || h.slot != s->slot)) {
      fprintf(stderr, "store: %s was written with codec %d store_prec %d nz %ld slot %ld; "
              "this run asks for codec %d store_prec %d nz %ld slot %ld\n",
              s->idxpath, h.codec, h.store_prec, h.nz, h.slot,
              (int)c->codec, c->store_prec, s->nz, s->slot);
      bad = 1;
    }
    /* NSTORE sizes per plane, as store_save_index writes them */
    if (!bad) bad = fread(s->tol, sizeof *s->tol, (size_t)s->nz, f) != (size_t)s->nz ||
                      fread(s->sizes, sizeof *s->sizes, (size_t)s->nz * NSTORE, f)
                      != (size_t)s->nz * NSTORE ||
                      fread(s->used, sizeof *s->used, (size_t)s->nz, f) != (size_t)s->nz;
    fclose(f);
    if (bad) { store_close(s); return 1; }
  }
  if (store_io_init(&s->main, s, g, config_threads(c, 1))) {
    fprintf(stderr, "store: staging allocation failed (%ld B slot)\n", s->slot);
    store_close(s);
    return 1;
  }
  s->r0 = s->nz;
  s->rgroup = getenv("SIGR_RES_GROUP") ? atoi(getenv("SIGR_RES_GROUP")) : 64; s->rkeep = s->rcount = 0;
  return 0;
}

int store_save_index(Store *s, const Config *c) {
  FILE *f = fopen(s->idxpath, "wb");
  if (!f) { perror("store: index"); return 1; }
  IdxHeader h = { STORE_MAGIC, c->zfp_rd ? 4u : c->zfp3d ? 3u : 2u, (int)c->codec, c->store_prec, s->nz, s->slot, c->tol, c->rate, s->k.use_bg, { 0 } };
  memcpy(h.bg, s->k.bg, sizeof h.bg);
  const IdxRd r = { c->zfp_rd_min, c->rate_sigma };
  const int ok = fwrite(&h, sizeof h, 1, f) == 1 && (!c->zfp_rd || fwrite(&r, sizeof r, 1, f) == 1) &&
                 fwrite(s->tol, sizeof *s->tol, (size_t)s->nz, f) == (size_t)s->nz &&
                 fwrite(s->sizes, sizeof *s->sizes, (size_t)s->nz * NSTORE, f)
                 == (size_t)s->nz * NSTORE &&
                 fwrite(s->used, sizeof *s->used, (size_t)s->nz, f) == (size_t)s->nz;
  fclose(f);
  return !ok;
}

/* --io-cap: one bandwidth budget shared by all transfers. Each request books the next n / cap seconds and waits until their end. */
static pthread_mutex_t cap_mu = PTHREAD_MUTEX_INITIALIZER;
static double cap_rate = 0, cap_next = 0;
void io_set_cap(double bytes_per_s) { pthread_mutex_lock(&cap_mu); cap_rate = bytes_per_s > 0 ? bytes_per_s : 0; cap_next = 0; pthread_mutex_unlock(&cap_mu); }
static void cap_wait(size_t n) {
  if (cap_rate <= 0) return;
  pthread_mutex_lock(&cap_mu);
  const double now = wall(), start = cap_next > now ? cap_next : now, end = start + (double)n / cap_rate;
  cap_next = end;
  pthread_mutex_unlock(&cap_mu);
  const double d = end - wall();
  if (d > 0) { struct timespec ts = { (time_t)d, (long)((d - (double)(time_t)d) * 1e9) }; nanosleep(&ts, NULL); }
}

/* A read that hits end of file is retried with backoff: on Lustre with concurrent O_DIRECT writers, pread can
 * return 0 inside a file that ftruncate extended. fstat refreshes the size before each retry. */
int store_io_at(int fd, void *buf, size_t n, off_t off, int write) {
  /* SIGR_NULL_IO=1 skips all transfers (for timing without storage; results are meaningless) */
  const char *nio = getenv("SIGR_NULL_IO");
  if (nio && atoi(nio) != 0) return 0;
  cap_wait(n);
  char *p = (char *)buf;
  int eof = 0;
  while (n) {
    const ssize_t r = write ? pwrite(fd, p, n, off) : pread(fd, p, n, off);
    if (r == 0 && !write && eof < 8) {
      struct stat sb;
      fstat(fd, &sb);
      struct timespec ts = { 0, (1L << eof) * 1000000L };   /* 1, 2, ..., 128 ms */
      nanosleep(&ts, NULL);
      if (++eof == 1) fprintf(stderr, "store: pread at %lld met the end of the file (size %lld); retrying\n",
                                (long long)off, (long long)sb.st_size);
      continue;
    }
    if (r <= 0) {
      struct stat sb;
      const long long size = fstat(fd, &sb) == 0 ? (long long)sb.st_size : -1;
      fprintf(stderr, "store: %s at %lld (%zu B): %s (file size %lld)\n", write ? "pwrite" : "pread",
              (long long)off, n, r == 0 ? "end of file" : strerror(errno), size);
      return 1;
    }
    if (eof) { fprintf(stderr, "store: pread at %lld succeeded after %d retries\n", (long long)off, eof); eof = 0; }
    p += r; off += r; n -= (size_t)r;
  }
  return 0;
}

/* Copy plane q of a ghosted slab to or from a dense interior pack (NV fields, then Sigma).
 * If Sigma is not stored, a read sets it to 0. */
static void plane_copy(const Grid *g, real *slab, real *sig, long q, real *pack, int to_pack, int nf) {
  const size_t gpc = (size_t)g->ax * (size_t)g->ay, fc = (size_t)(g->nxi * g->nyi);
  for (int f = 0; f < NSTORE; ++f) {
    real *fld = f < NV ? slab + ((size_t)q * NV + (size_t)f) * gpc : sig + (size_t)q * gpc;
    for (long jj = 0; jj < g->nyi; ++jj) {
      real *a = fld + (size_t)(g->iy0 + jj) * (size_t)g->ax + (size_t)g->ix0;
      real *b = pack + (size_t)f * fc + (size_t)jj * (size_t)g->nxi;
      if (to_pack) { if (f < nf) memcpy(b, a, (size_t)g->nxi * sizeof *a); }
      else if (f < nf) memcpy(a, b, (size_t)g->nxi * sizeof *a);
      else memset(a, 0, (size_t)g->nxi * sizeof *a);
    }
  }
}

typedef struct Job {
  Store *s; StoreIO *io; const Grid *g;
  real *slab, *sig;
  long p0, np;
  /* per-thread counters, summed after the join */
  long coarsened[64], rate_fallback[64], nreq[64];
  double worst_tol[64];
} Job;

/* Groups of K = merge adjacent planes are strided across threads; each group is one request. All planes but the last
 * send their whole slot, with the unused tail zeroed. */
static int write_shard(void *p, int tid, int nt) {
  Job *a = (Job *)p;
  Store *s = a->s;
  char *cbuf = a->io->cbuf[tid];
  real *pack = a->io->pack[tid];
  const int slot = tid < 64 ? tid : 63;
  const long ax = a->g->nxi, ay = a->g->nyi, K = s->merge > 1 ? s->merge : 1;
  for (long q0 = (long)tid * K; q0 < a->np; q0 += (long)nt * K) {
    const long q1 = q0 + K < a->np ? q0 + K : a->np;
    long n = 0;
    for (long q = q0; q < q1; ++q) {
      const long pl = a->p0 + q;
      char *dst = cbuf + (size_t)(q - q0) * (size_t)s->slot;
      float tu = 0;
      unsigned *sz = &s->sizes[(size_t)pl * NSTORE];
      plane_copy(a->g, a->slab, a->sig, q, pack, 1, s->k.nf);
      if (codec_encode_plane(&s->k, pack, dst, ax, ay, sz, &tu)) return 1;
      long total = 0;
      for (int v = 0; v < NSTORE; ++v) total += sz[v];
      if (total > s->slot) {
        fprintf(stderr, "store: plane %ld wrote %ld > slot %ld\n", pl, total, s->slot);
        return 1;
      }
      const float want = s->k.mode == CODEC_LOSSLESS ? 0.0f
                         : (s->k.mode == CODEC_RATE ? (float)-s->k.rate : (float)s->k.tol0);
      if (tu != want) {
        ++a->coarsened[slot];
        if (tu < 0) ++a->rate_fallback[slot];
        if ((double)tu > a->worst_tol[slot]) a->worst_tol[slot] = (double)tu;
      }
      s->tol[pl] = tu;
      s->used[pl] = (unsigned)total;
      const long end = q + 1 < q1 ? s->slot : align_up(total);
      memset(dst + total, 0, (size_t)(end - total));
      n = (q - q0) * s->slot + end;
    }
    ++a->nreq[slot];
    if (store_io_at(s->fd, cbuf, (size_t)n, (off_t)(a->p0 + q0) * s->slot, 1)) return 1;
  }
  return 0;
}

static int read_shard(void *p, int tid, int nt) {
  Job *a = (Job *)p;
  Store *s = a->s;
  char *cbuf = a->io->cbuf[tid];
  real *pack = a->io->pack[tid];
  const int slot = tid < 64 ? tid : 63;
  const long K = s->merge > 1 ? s->merge : 1;
  for (long q0 = (long)tid * K; q0 < a->np; q0 += (long)nt * K) {
    const long q1 = q0 + K < a->np ? q0 + K : a->np;
    const long last = a->p0 + q1 - 1;
    long tail = align_up(s->used[last] ? (long)s->used[last] : s->slot);
    if (tail > s->slot) tail = s->slot;
    ++a->nreq[slot];
    if (store_io_at(s->fd, cbuf, (size_t)((q1 - 1 - q0) * s->slot + tail), (off_t)(a->p0 + q0) * s->slot, 0))
      return 1;
    for (long q = q0; q < q1; ++q) {
      const long pl = a->p0 + q;
      if (codec_decode_plane(&s->k, pack, cbuf + (size_t)(q - q0) * (size_t)s->slot, a->g->nxi, a->g->nyi,
                             &s->sizes[(size_t)pl * NSTORE], s->tol[pl]))
        return 1;
      plane_copy(a->g, a->slab, a->sig, q, pack, 0, s->k.nf);
    }
  }
  return 0;
}

static int file_write(Store *s, StoreIO *io, const real *slab, const real *sig, long p0, long np,
                      const Grid *g) {
  if (s->gops) return gpu_file_io(s, io, (real *)slab, (real *)sig, p0, np, g, 1);
  Job a;
  memset(&a, 0, sizeof a);
  a.s = s; a.io = io ? io : &s->main; a.g = g;
  a.slab = (real *)slab; a.sig = (real *)sig;   /* not modified */
  a.p0 = p0; a.np = np;
  const int rc = pool_run(&a.io->pool, write_shard, &a);
  for (int i = 0; i < 64; ++i) {
    s->coarsened += a.coarsened[i];
    s->rate_fallback += a.rate_fallback[i];
    if (a.worst_tol[i] > s->worst_tol) s->worst_tol = a.worst_tol[i];
    s->nreq += a.nreq[i];
  }
  return rc;
}

static int file_read(Store *s, StoreIO *io, real *slab, real *sig, long p0, long np, const Grid *g) {
  if (s->gops) return gpu_file_io(s, io, slab, sig, p0, np, g, 0);
  Job a;
  memset(&a, 0, sizeof a);
  a.s = s; a.io = io ? io : &s->main; a.g = g;
  a.slab = slab; a.sig = sig; a.p0 = p0; a.np = np;
  const int rc = pool_run(&a.io->pool, read_shard, &a);
  for (int i = 0; i < 64; ++i) s->nreq += a.nreq[i];
  return rc;
}

long store_resident_index(const Store *s, long p) {
  if (!s->rq || p < 0 || p >= s->nz) return -1;
  if (s->rgroup <= 0) return p >= s->r0 ? p - s->r0 : -1;
  const long C = s->rgroup, gi = p / C, o = p % C, glen = s->nz - gi * C < C ? s->nz - gi * C : C;
  const long keep = glen == C ? s->rkeep : glen * s->rkeep / C;      /* the last group may be short */
  return o < glen - keep ? -1 : gi * s->rkeep + (o - (glen - keep));
}

/* Copy resident plane p to or from slab plane k (interior cells only) */
static void res_copy(Store *s, const Grid *g, real *slab, real *sig, long k, long p, int to_slab) {
  const size_t pc = (size_t)grid_plane_cells(g), ic = (size_t)grid_store_cells(g);
  const long ri = store_resident_index(s, p);
  real *rq = s->rq + (size_t)ri * ic * NV, *rs = s->rsig + (size_t)ri * ic;
  size_t o = 0;
  SIGR_FOR_INTERIOR(*g, j, i) {
    const size_t c = (size_t)j * (size_t)g->ax + (size_t)i;
    for (int v = 0; v < NV; ++v) {
      real *a = slab + ((size_t)k * NV + (size_t)v) * pc + c, *b = rq + (size_t)v * ic + o;
      if (to_slab) *a = *b;
      else *b = *a;
    }
    if (to_slab) sig[(size_t)k * pc + c] = rs[o];
    else rs[o] = sig[(size_t)k * pc + c];
    ++o;
  }
}

/* Transfer planes [p0, p0 + np): resident planes from memory, each run of the others from the file */
static int store_io(Store *s, StoreIO *io, real *slab, real *sig, long p0, long np, const Grid *g, int write) {
  if (!s->rq) return write ? file_write(s, io, slab, sig, p0, np, g) : file_read(s, io, slab, sig, p0, np, g);
  const size_t pc = (size_t)grid_plane_cells(g);
  for (long k = 0; k < np;) {
    const int res = store_resident_index(s, p0 + k) >= 0;
    long e = k + 1;
    while (e < np && (store_resident_index(s, p0 + e) >= 0) == res) ++e;
    if (res) for (; k < e; ++k) res_copy(s, g, slab, sig, k, p0 + k, !write);
    else {
      real *a = slab + (size_t)k * NV * pc, *b = sig + (size_t)k * pc;
      if (write ? file_write(s, io, a, b, p0 + k, e - k, g) : file_read(s, io, a, b, p0 + k, e - k, g)) return 1;
      k = e;
    }
  }
  return 0;
}

int store_write(Store *s, StoreIO *io, const real *slab, const real *sig, long p0, long np, const Grid *g) {
  return store_io(s, io, (real *)slab, (real *)sig, p0, np, g, 1);
}

int store_read(Store *s, StoreIO *io, real *slab, real *sig, long p0, long np, const Grid *g) {
  return store_io(s, io, slab, sig, p0, np, g, 0);
}

int store_set_resident(Store *s, const Grid *g, long q, int load) {
  if (q <= 0) return 0;
  if (q >= s->nz) { fprintf(stderr, "store: --resident-planes %ld >= nz %ld; use --resident\n", q, s->nz); return 1; }
  long n = q;
  if (s->rgroup > 0) {                 /* keep at least one streamed plane per group */
    const long C = s->rgroup, full = s->nz / C, rem = s->nz % C;
    s->rkeep = C * q / s->nz < C - 1 ? C * q / s->nz : C - 1;
    n = full * s->rkeep + rem * s->rkeep / C;
    if (n <= 0) { s->rkeep = 0; return 0; }
  }
  const size_t ic = (size_t)grid_store_cells(g), pc = (size_t)grid_plane_cells(g);
  s->rq = (real *)malloc((size_t)n * ic * NV * sizeof(real));
  s->rsig = (real *)malloc((size_t)n * ic * sizeof(real));
  if (!s->rq || !s->rsig) { fprintf(stderr, "store: cannot hold %ld resident planes\n", n); return 1; }
  s->rcount = n;
  s->r0 = s->rgroup > 0 ? s->nz : s->nz - q;
  if (load) {
    real *tq = (real *)io_alloc(pc * NV * sizeof(real)), *ts = (real *)io_alloc(pc * sizeof(real));
    if (!tq || !ts) return 1;
    for (long p = 0; p < s->nz; ++p) {
      if (store_resident_index(s, p) < 0) continue;
      if (file_read(s, NULL, tq, ts, p, 1, g)) return 1;
      res_copy(s, g, tq, ts, 0, p, 0);
    }
    io_free(tq); io_free(ts);
  }
  return 0;
}

int store_flush_resident(Store *s, const Grid *g) {
  if (!s->rq) return 0;
  const size_t pc = (size_t)grid_plane_cells(g);
  real *tq = (real *)io_alloc(pc * NV * sizeof(real)), *ts = (real *)io_alloc(pc * sizeof(real));
  if (!tq || !ts) return 1;
  for (long p = 0; p < s->nz; ++p) {
    if (store_resident_index(s, p) < 0) continue;
    res_copy(s, g, tq, ts, 0, p, 1);
    if (file_write(s, NULL, tq, ts, p, 1, g)) return 1;
  }
  io_free(tq); io_free(ts);
  return 0;
}

/* Background = per-field mean of the initial condition over min(nz, nx) planes. In a periodic box the conserved means
 * stay fixed for the whole run. Sigma's background is 0. */
#include "solver.h"
int codec_background_from_ic(CodecState *k, const Grid *g, const Config *c, real gam) {
  k->use_bg = 0; memset(k->bg, 0, sizeof k->bg);
  if (!c->store_bg || c->codec == CODEC_NONE) return 0;
  const long np = g->nz < g->nx ? g->nz : g->nx, chunk = 8;
  const size_t pc = (size_t)grid_plane_cells(g);
  real *tmp = (real *)io_alloc((size_t)chunk * NV * pc * sizeof(real));
  if (!tmp) return 1;
  double sum[NV + 1] = { 0 };
  for (long p = 0; p < np; p += chunk) {
    const long n = np - p < chunk ? np - p : chunk;
    ic_fill(tmp, g, p, n, 0, gam);
    for (long kk = 0; kk < n; ++kk) for (int f = 0; f < NV; ++f) {
        const real *pl = tmp + ((size_t)kk * NV + (size_t)f) * pc; double a = 0;
        SIGR_FOR_INTERIOR(*g, j, i) a += (double)pl[(size_t)j * (size_t)g->ax + (size_t)i];
        sum[f] += a;
      }
  }
  sum[NV] = (double)np * (double)g->nxi * (double)g->nyi;
  par_sum(sum, NV + 1);
  for (int f = 0; f < NV; ++f) k->bg[f] = sum[f] / sum[NV];
  k->use_bg = 1; io_free(tmp);
  return 0;
}
