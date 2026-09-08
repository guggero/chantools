#!/bin/bash
# Builds the CUDA vanitygen inside the official CUDA container, so no local
# CUDA toolkit installation is needed. Compiling does not need a GPU, so the
# container runs without access to one.
#
#   CUDA_ARCH    compute_NN emits PTX only, which the driver compiles for
#                whatever GPU is present when the program first runs. That
#                keeps the binary portable across cards at the cost of a one-off
#                pause on the first launch, after which the driver has the
#                result cached. An sm_NN value builds for that one architecture
#                ahead of time instead. See README.md for how the two compare.
#   WINDOW_BITS  digit size of the base point table. Every extra bit doubles
#                the table and every bit less halves it; a wider window means
#                fewer point additions per public key. See README.md.
#   NVCC_FLAGS   further compiler flags, for example -DPUBKEY_WARPS=8.
#   CUDA_IMAGE   the container image to build in.
set -e
DIR="$(cd "$(dirname "$0")" && pwd)"
IMAGE=${CUDA_IMAGE:-nvidia/cuda:13.0.1-devel-ubuntu24.04}
ARCH=${CUDA_ARCH:-compute_86}
WINDOW_BITS=${WINDOW_BITS:-22}

docker run --rm --user "$(id -u):$(id -g)" -e HOME=/tmp -v "$DIR":/w -w /w \
    --entrypoint nvcc "$IMAGE" \
    -O3 -arch="$ARCH" -DWINDOW_BITS="$WINDOW_BITS" $NVCC_FLAGS \
    -o vanitygen-cuda vanitygen.cu

echo "built $DIR/vanitygen-cuda (arch=$ARCH window=$WINDOW_BITS)"
