#!/bin/bash
# Build zfp 1.0.1 into third_party/zfp-install (shared library, no OpenMP), which the Makefile links.
# gcc is named explicitly: on Cray systems the default compiler wrapper would pull in libcraymp, which compute nodes may lack.
set -eu
cd "$(dirname "$0")"
[ -d zfp-src ] || git clone -q --depth 1 --branch 1.0.1 https://github.com/LLNL/zfp.git zfp-src
mkdir -p zfp-build && cd zfp-build
cmake ../zfp-src -DCMAKE_INSTALL_PREFIX="$PWD/../zfp-install" \
  -DCMAKE_C_COMPILER=gcc -DCMAKE_CXX_COMPILER=g++ \
  -DBUILD_SHARED_LIBS=ON -DZFP_WITH_OPENMP=OFF \
  -DBUILD_TESTING=OFF -DBUILD_EXAMPLES=OFF > cmake.log 2>&1
make -j16 install > build.log 2>&1
echo "zfp installed to third_party/zfp-install"
