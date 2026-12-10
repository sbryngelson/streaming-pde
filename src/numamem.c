/* NUMA node memory queries and page-cache reclaim. */
#define _GNU_SOURCE
#include "numamem.h"
#include <numa.h>
#include <numaif.h>
#include <sys/mman.h>
#include <sched.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

int node_meminfo(int node, NodeMem *m) {
  char path[128], line[256];
  memset(m, 0, sizeof *m);
  snprintf(path, sizeof path, "/sys/devices/system/node/node%d/meminfo", node);
  FILE *f = fopen(path, "r");
  if (!f) return 1;
  while (fgets(line, sizeof line, f)) {
    long v; char key[64];
    if (sscanf(line, "Node %*d %63[^:]: %ld", key, &v) != 2) continue;
    if (!strcmp(key, "MemTotal")) m->total = v * 1024;
    else if (!strcmp(key, "MemFree")) m->free = v * 1024;
    else if (!strcmp(key, "FilePages")) m->file = v * 1024;
    else if (!strcmp(key, "Shmem")) m->shmem = v * 1024;
  }
  fclose(f);
  return m->total > 0 ? 0 : 1;
}

int numa_local_node(void) {
  if (numa_available() < 0) return 0;
  const int cpu = sched_getcpu();
  const int n = cpu >= 0 ? numa_node_of_cpu(cpu) : 0;
  return n < 0 ? 0 : n;
}

long numa_reclaim(int node, long bytes) {
  NodeMem m;
  if (numa_available() < 0 || node_meminfo(node, &m)) return -1;
  const long cap = m.free + (m.file - m.shmem) - (4L << 30);
  if (bytes > cap) bytes = cap;
  if (bytes <= 0) return 0;
  char *p = (char *)numa_alloc_onnode((size_t)bytes, node);   /* strict binding: reclaims on `node` instead of spilling */
  if (!p) return -1;
  madvise(p, (size_t)bytes, MADV_HUGEPAGE);
  const long page = sysconf(_SC_PAGESIZE);
  for (long o = 0; o < bytes; o += page) p[o] = 1;
  numa_free(p, (size_t)bytes);
  return bytes;
}

long hbm_auto_mib(long want_mib, long free_bytes, long margin) {
  const long avail = (free_bytes - margin) / (1L << 20);
  if (avail <= 0) return 0;
  return want_mib < avail ? want_mib : avail;
}

long node_free_2m(int node) {
  FILE *f = fopen("/proc/buddyinfo", "r");
  if (!f) return -1;
  char line[512]; long tot = 0; int seen = 0;
  while (fgets(line, sizeof line, f)) {
    int nd, off = 0; char zone[32];
    if (sscanf(line, "Node %d, zone %31s %n", &nd, zone, &off) != 2 || nd != node) continue;
    seen = 1;
    const char *q = line + off; long cnt; int order = 0, k;
    while (sscanf(q, "%ld%n", &cnt, &k) == 1) { if (order >= 9) tot += cnt << order; q += k; ++order; }
  }
  fclose(f);
  return seen ? tot * sysconf(_SC_PAGESIZE) : -1;
}

long hbm_auto2m_mib(long want_mib, long free_bytes, long free2m, long margin, long margin2m, int tot, int dev) {
  long cap = (free_bytes - margin) / (1L << 20);
  const long cap2 = (long)((double)(free2m - margin2m) * tot / dev / (1L << 20));
  if (cap2 < cap) cap = cap2;
  if (cap <= 0) return 0;
  return want_mib < cap ? want_mib : cap;
}

void node_mem_line(char *buf, int n) {
  int o = 0;
  for (int k = 0; k < 8 && o < n; ++k) {
    NodeMem m;
    if (node_meminfo(k, &m)) break;
    o += snprintf(buf + o, (size_t)(n - o), "  node%d used %.1f cache %.1f free %.1f (in 2M blocks %.1f) GiB", k,
                  (double)(m.total - m.free) / (1 << 30), (double)m.file / (1 << 30), (double)m.free / (1 << 30),
                  (double)node_free_2m(k) / (1 << 30));
  }
}

double pages_on_node(const void *p, long n, int node, long stride) {
  const long page = sysconf(_SC_PAGESIZE);
  if (!p || n <= 0) return -1;
  if (stride < 1) stride = 1;
  const long np = (n + page * stride - 1) / (page * stride);
  void **pages = (void **)malloc((size_t)np * sizeof *pages);
  int *st = (int *)malloc((size_t)np * sizeof *st);
  if (!pages || !st) { free(pages); free(st); return -1; }
  const char *b = (const char *)((unsigned long)p & ~(unsigned long)(page - 1));
  for (long i = 0; i < np; ++i) pages[i] = (void *)(b + (size_t)i * (size_t)page * (size_t)stride);
  long on = 0, known = 0;
  if (move_pages(0, (unsigned long)np, pages, NULL, st, 0) == 0)
    for (long i = 0; i < np; ++i) if (st[i] >= 0) { ++known; on += st[i] == node; }
  free(pages); free(st);
  return known ? (double)on / (double)known : -1;
}
