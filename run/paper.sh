#!/bin/bash
# The main runs of the paper, as calls to run/stream.sh. Each line is one job; run the lines a job allocation fits.
# One node holds 4 ranks; a rank of 512 x 512 x 2048 cells (NZ=2048) fills its GPU memory, so NZ / 2048 is the oversubscription.
S=run/stream.sh

# In-core reference, one node
INCORE=1 bash $S

# One node, 5.4x: fp32 state, then zfp-compressed state
NZ=34816 TS=64 bash $S
NZ=34816 TS=64 STORAGE=zfp bash $S

# One node, 10.9x and 21.8x, fp32 state, trip depths 32 to 64
for nz in 69632 139264; do for ts in 32 48 64; do NZ=$nz TS=$ts bash $S; done; done

# One node, 50x and 100x, compressed state
NZ=319488 STORAGE=zfp bash $S
NZ=638976 STORAGE=zfp bash $S

# Weak scaling on one Rabbit (16 nodes of one chassis): 512 x 512 x 17408 a rank
for g in 1:2:2 2:2:4 4:4:4 8:4:8 16:8:8; do IFS=: read n px py <<< $g
  N=$n PX=$px PY=$py NZ=17408 bash $S
  N=$n PX=$px PY=$py NZ=17408 STORAGE=zfp bash $S
done

# Scaling to 128 nodes, compressed, 24 steps a trip, the window held at the memory every node can give
for g in 1:2:2 16:8:8 32:8:16 64:16:16 128:16:32; do IFS=: read n px py <<< $g
  N=$n PX=$px PY=$py NZ=230000 TS=24 HBM_MIB=46694 STORAGE=zfp bash $S
done

# The acoustic wave equation (make wave), one node at 5.4x
for ts in 16 32 64 128 192 256; do BIN=./bin/sigr-wave-mpi32 NZ=69274 TS=$ts bash $S; done
