#!/bin/bash
# A streamed run as in the paper, from inside a Flux allocation: 4 ranks a node, a 512 x 512 cross-section a rank, the state on flash.
# The first run lays the state out on flash and the second, timed, streams it (--reuse). With INCORE=1 it runs the in-core reference
# instead: the same ranks with 2048 planes each, all in GPU memory.
#
#   N=1 PX=2 PY=2 NZ=139264 TS=48 STORAGE=fp32 STORE=/flash/state.bin bash run/stream.sh
#
# N nodes, PX x PY ranks (PX * PY = 4 N), NZ planes a rank, TS time steps per flash read, STORAGE fp32 or zfp (8 bits a value,
# rate-allocated), STORE the state file (default: the job's Rabbit allocation), HBM_MIB the GPU memory budget a rank, and BIN the
# solver (./bin/sigr-wave-mpi32 for the wave equation).
# On LLNL Tuolumne or El Capitan, allocate a Rabbit with the job, e.g.:
#   flux batch -N1 -x -t 2h -S dw="#DW jobdw type=xfs capacity=4000GiB name=rs" --env=NZ=139264 --env=TS=48 run/stream.sh
set -eu
N=${N:-1} PX=${PX:-2} PY=${PY:-2} NZ=${NZ:-34816} TS=${TS:-64}
BIN=${BIN:-./bin/sigr-gpu-mpi32}
[ -z "${STORE:-}" ] && { [ -n "${DW_JOBS:-}" ] || { echo "set STORE or allocate a Rabbit" >&2; exit 1; }; STORE=${DW_JOBS#*:}/state.bin; }
export MPICH_GPU_SUPPORT_ENABLED=1 HSA_ENABLE_SDMA=0     # device-pointer MPI; host-device copies by blit kernels
RUN="flux run -N$N -n$((4 * N)) -x $BIN --nx $((PX * 512)) --ny $((PY * 512)) --px $PX --py $PY --gpu --gpu-first 1 --no-checksum
     --case tgv --dt 1e-5 --nwarm 0 --sigma-burnin 0 --sigma-warm 0 --njac 2 --njac-warm 2"

if [ "${INCORE:-0}" = 1 ]; then
  $RUN --nz 2048 --resident --sweeps 22          # 2 warm-up and 20 timed steps
  exit
fi

case ${STORAGE:-fp32} in
  fp32) S="--codec none --store-prec 32 --iothreads 1";;
  zfp)  S="--codec rate --rate 8 --expect 4 --store-prec 32 --codec-gpu 1 --zfp-3d 1 --zfp-rd 1 --rate-sigma 3 --io-merge 8 --store-sigma 1";;
  *)    echo "STORAGE is fp32 or zfp" >&2; exit 1;;
esac
OPTS="--nz $NZ --stream --direct 1 --path $STORE --hbm-mib ${HBM_MIB:-107520} --hbm-auto 1 --blocking skew --tsteps $TS --sweeps 1 $S"
flux run -N$N --tasks-per-node=1 -x bash -c "rm -f $STORE*"    # one state file a rank
$RUN $OPTS                 # lay the state out on flash
$RUN $OPTS --reuse         # timed: one sweep of TS steps over the whole state
