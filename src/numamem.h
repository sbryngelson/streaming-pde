/* NUMA-local memory on an APU node. GPU allocations are system memory and can land on another
 * socket's HBM when the local node is full of page cache (ROCm/amdgpu#186). */
#ifndef SIGR_NUMAMEM_H
#define SIGR_NUMAMEM_H
#ifdef __cplusplus
extern "C" {
#endif
typedef struct NodeMem { long total, free, file, shmem; } NodeMem;   /* bytes; file includes shmem */
int  node_meminfo(int node, NodeMem *m);
int  numa_local_node(void);                       /* node of the calling thread's CPU */
/* Touch up to `bytes` bound to `node`, then free it, so the kernel evicts page cache there.
 * Returns the bytes touched, -1 on error. */
long numa_reclaim(int node, long bytes);
/* GPU memory budget in MiB: the request, capped at free_bytes - margin. */
long hbm_auto_mib(long want_mib, long free_bytes, long margin);
/* Free memory of `node` in contiguous blocks of 2 MiB or more; -1 if unknown. */
long node_free_2m(int node);
/* As hbm_auto_mib, also capped so the device part (dev of tot reals per cell) fits in free2m - margin2m. */
long hbm_auto2m_mib(long want_mib, long free_bytes, long free2m, long margin, long margin2m, int tot, int dev);
void node_mem_line(char *buf, int n);   /* per-node memory summary for logs */
/* Fraction of the pages of [p, p + n) on `node`, sampling one page in `stride`; -1 if unknown. */
double pages_on_node(const void *p, long n, int node, long stride);
#ifdef __cplusplus
}
#endif
#endif
