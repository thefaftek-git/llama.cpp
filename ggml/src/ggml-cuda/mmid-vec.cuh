#pragma once
#include "common.cuh"
#include "mm.cuh"

// Expert-indexed (MUL_MAT_ID) matrix x vector for ONE token, opt-in at run time with GGML_CUDA_MMID_VEC=1.
// NVFP4 weights, rows of 512..4096 values (8..64 items of 64 weights per row), optional gate matrix with GLU
// (gate/up fusion), the per-expert NVFP4 weight scales and the shared-expert slot of upstream's fusion.

bool ggml_cuda_mmid_vec_enabled();

// true when the kernel has a body for this weight type and row length
bool ggml_cuda_mmid_vec_supports(ggml_type type, int64_t ncols_x);

// true when the switch is on and the kernel has a body for this type and row length
bool ggml_cuda_mmid_vec_takes(ggml_type type, int64_t ncols_x);

// dst[slot] = W[ids[slot]] y[slot % nchannels_y] for slot < nslots (one token), and the shared slot when
// fusion.shared_up is set. Strides: stride_row_x and stride_expert_x in bytes, stride_channel_y in block_q8_1,
// stride_channel_dst in floats.
void ggml_cuda_mmid_vec(
    ggml_type type, const void * vx, const ggml_cuda_mm_fusion_args_device & fusion, const void * vy, const int32_t * ids,
    float * dst, int64_t ncols_x, int64_t nrows_x, int64_t nslots, int64_t nchannels_y,
    int64_t stride_row_x, int64_t stride_expert_x, int64_t stride_channel_y, int64_t stride_channel_dst, cudaStream_t stream);
