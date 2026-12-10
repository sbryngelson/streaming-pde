# streaming-pde: build the solver.
#   third_party/get_zfp.sh   (once: builds zfp 1.0.1, which every target links)
#   make                     bin/sigr-gpu-mpi32: compressible flow, fp32, multi-GPU (the paper's solver)
#   make wave                bin/sigr-wave-mpi32: the acoustic wave equation, same streaming machinery
#   make cpu                 bin/sigr-cpu: host-only, one process (no GPU or MPI needed)
# Override for your system: ROCM, ARCH (GPU target), MPI_ROCM and GTL (an MPI built for ROCm, and Cray's GPU transfer library), CC.

ROCM     ?= /opt/rocm-6.4.3
ARCH     ?= gfx942
MPI_ROCM ?= /opt/cray/pe/mpich/9.0.1/ofi/rocm-compiler/6.0
GTL      ?= /opt/cray/pe/mpich/9.0.1/gtl/lib
HIPCC    := $(ROCM)/bin/hipcc
ZFP      := $(CURDIR)/third_party/zfp-install

# src/io.c uses _Float16 (fp16 storage), which needs gcc >= 12 or clang: make CC=...
ifeq ($(shell printf 'int main(void){_Float16 h = 1; return (int)h - 1;}' | $(CC) -x c - -o /dev/null 2>/dev/null && echo ok),)
  $(error host compiler '$(CC)' lacks _Float16 (src/io.c); use gcc >= 12 or clang: make CC=...)
endif

# zfp's library directory: lib64 on RHEL-like systems, lib on Debian-like ones
ZFPLIBDIR = $(dir $(firstword $(wildcard $(ZFP)/lib64/libzfp.so) $(wildcard $(ZFP)/lib/libzfp.so) $(ZFP)/lib64/))
ZFPLIBS   = -L$(ZFPLIBDIR) -lzfp -Wl,-rpath,$(ZFPLIBDIR)

CFLAGS   := -O2 -std=c11 -D_POSIX_C_SOURCE=200809L -Wall -Wextra -I$(ZFP)/include
LDLIBS   := -lm -pthread -lnuma
HIPFLAGS := -O3 --offload-arch=$(ARCH) -I. -I$(ZFP)/include
# device-pointer MPI through the GTL; enable it at run time with MPICH_GPU_SUPPORT_ENABLED=1. rpath: no modules needed at run time.
MPIFLAGS := -I$(MPI_ROCM)/include -L$(MPI_ROCM)/lib -lmpi -DSIGR_GPU_AWARE_MPI \
            -L$(GTL) -lmpi_gtl_hsa -Wl,-rpath,$(GTL) -Wl,-rpath,$(MPI_ROCM)/lib

SRC := src/core.c src/solver.c src/io.c src/pipeline.c src/tiled.c src/numamem.c src/power.c
HDR := $(wildcard src/*.h)
GPU := src/gpu.hip src/gpu_codec.hip src/gpu_rd.hip $(SRC) src/main.c

.PHONY: all gpu wave cpu clean
all gpu: bin/sigr-gpu-mpi32
wave: bin/sigr-wave-mpi32
cpu: bin/sigr-cpu
bin: ; @mkdir -p bin

bin/sigr-gpu-mpi32: $(GPU) $(HDR) | bin
	$(HIPCC) $(HIPFLAGS) -DSIGR_USE_GPU -DUSE_MPI -DSIGR_REAL32 -o $@ $(GPU) $(MPIFLAGS) $(ZFPLIBS) $(LDLIBS)
bin/sigr-wave-mpi32: $(GPU) $(HDR) | bin
	$(HIPCC) $(HIPFLAGS) -DSIGR_USE_GPU -DUSE_MPI -DSIGR_REAL32 -DSIGR_WAVE -o $@ $(GPU) $(MPIFLAGS) $(ZFPLIBS) $(LDLIBS)
bin/sigr-cpu: $(SRC) src/main.c $(HDR) | bin
	$(CC) $(CFLAGS) -o $@ $(SRC) src/main.c $(ZFPLIBS) $(LDLIBS)

clean: ; rm -rf bin
