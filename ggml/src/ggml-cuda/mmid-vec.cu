#include "common-arch.cuh"
#include "common-launch.cuh"
#include "common-reduce.cuh"
#include "common-math.cuh"
#include "mmid-vec.cuh"
#include "unary.cuh"
#include "vecdotq.cuh"

#include <algorithm>
#include <cstdlib>

// Layout
// ------
// Upstream's vector kernel gives an expert row a thread block of its own and every thread a fixed piece of the row.
// The expert matrices of a MoE model have short rows (Qwen3.6-35B-A3B: 2048 values for gate/up, 512 for down), so
// with NVFP4 (2 threads per 64-weight block) half the threads of a block have no work, and every thread only issues
// one or two loads before the block-wide reduction.
//
// Here a warp owns R consecutive rows of one expert and walks them as a flat
// list of items of 64 weights (one NVFP4 block). Every lane takes TRIPS items, all
// loads are issued before the arithmetic, and lanes that worked on the same row are summed with a segmented
// shuffle. IPR (items per row) and TRIPS are compile-time, so R = 32*TRIPS/IPR is too.
// Warps of a block are independent (no shared memory). blockIdx.y is the expert slot (the last one is the shared
// expert when upstream's shared-expert fusion is in use).

#ifndef MMID_VEC_NWARPS
#define MMID_VEC_NWARPS 4
#endif

// GGML_CUDA_MMID_VEC=1 (off by default): expert products of one token with NVFP4 weights
bool ggml_cuda_mmid_vec_enabled() {
    static const bool on = getenv("GGML_CUDA_MMID_VEC") != nullptr;
    return on;
}

bool ggml_cuda_mmid_vec_takes(ggml_type type, int64_t ncols_x) {
    return ggml_cuda_mmid_vec_enabled() && ggml_cuda_mmid_vec_supports(type, ncols_x);
}

bool ggml_cuda_mmid_vec_supports(ggml_type type, int64_t ncols_x) {
    if (type != GGML_TYPE_NVFP4) {
        return false;
    }
    if (ncols_x % 64 != 0) {
        return false;
    }
    const int64_t ipr = ncols_x / 64;
    return ipr == 8 || ipr == 16 || ipr == 32 || ipr == 64;
}

// ---- NVFP4 item: one block of 64 weights (4 UE4M3 scales, 32 bytes of E2M1 pairs) ----
struct mmid_nvfp4_item {
    int      q[8];
    uint32_t d4;
};

static __device__ __forceinline__ void mmid_load(mmid_nvfp4_item & it, const char * GGML_CUDA_RESTRICT row, const int c) {
    const block_nvfp4 * b = (const block_nvfp4 *) row + c;
    const int * q = (const int *) b->qs;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        it.q[k] = q[k];
    }
    it.d4 = *(const uint32_t *) b->d;
}

// the item against q8_1 blocks y[0] and y[1] (64 activations)
static __device__ __forceinline__ float mmid_dot(const mmid_nvfp4_item & it, const int * u, const float d8_0, const float d8_1) {
    float sum = 0.0f;
#pragma unroll
    for (int s = 0; s < 4; ++s) {
        const int2 v0 = get_int_from_table_16(it.q[2*s + 0], kvalues_mxfp4);
        const int2 v1 = get_int_from_table_16(it.q[2*s + 1], kvalues_mxfp4);
        const int * uu = u + 8*(s >> 1) + 4*(s & 1);
        int sumi = ggml_cuda_dp4a(v0.x, uu[0], 0);
        sumi = ggml_cuda_dp4a(v0.y, uu[2], sumi);
        sumi = ggml_cuda_dp4a(v1.x, uu[1], sumi);
        sumi = ggml_cuda_dp4a(v1.y, uu[3], sumi);
        const float d = ggml_cuda_ue4m3_to_fp32((uint8_t) (it.d4 >> (8*s))) * (s < 2 ? d8_0 : d8_1);
        sum += d * float(sumi);
    }
    return sum;
}

// ---- the dot products of one item with its activations (q8_1 blocks of the row's column) ----
static __device__ __forceinline__ float mmid_dot_y(const mmid_nvfp4_item & it, const block_q8_1 * GGML_CUDA_RESTRICT y, const int c) {
    const block_q8_1 * yb = y + 2*c;
    int u[16];
    const int * yq0 = (const int *) yb[0].qs;
    const int * yq1 = (const int *) yb[1].qs;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        u[k]     = yq0[k];
        u[8 + k] = yq1[k];
    }
    return mmid_dot(it, u, __low2float(yb[0].ds), __low2float(yb[1].ds));
}

template <ggml_type type> struct mmid_item_of;
template <> struct mmid_item_of<GGML_TYPE_NVFP4> { using t = mmid_nvfp4_item; };

template <ggml_type type, int IPR, int TRIPS, bool has_gate>
__launch_bounds__(MMID_VEC_NWARPS*WARP_SIZE, 1)
static __global__ void mmid_vec_kernel(
        const char * x_ptr, const char * g_ptr, const block_q8_1 * y_ptr, const int32_t * ids_ptr, float * dst_ptr,
        const float * x_scale, const float * g_scale,
        const char * sx_ptr, const char * sg_ptr, float * sdst_ptr,
        const int nrows, const int64_t stride_row_x, const int64_t stride_expert_x,
        const int nslots, const int nchannels_y, const int stride_channel_y, const int stride_channel_dst,
        const int glu_op, const float glu_limit) {
    using item_t = typename mmid_item_of<type>::t;

    constexpr int R = WARP_SIZE*TRIPS/IPR; // rows per warp
    static_assert(R >= 1 && (IPR <= WARP_SIZE || IPR % WARP_SIZE == 0), "bad layout");

    const int lane = threadIdx.x;
    const int slot = blockIdx.y;
    const int row0 = (blockIdx.x*blockDim.y + threadIdx.y)*R;

    const char * GGML_CUDA_RESTRICT x;
    const char * GGML_CUDA_RESTRICT g = nullptr;
    const block_q8_1 * GGML_CUDA_RESTRICT y;
    float * GGML_CUDA_RESTRICT dst;
    float xs = 1.0f;
    float gs = 1.0f;

    if (slot == nslots) {
        // shared expert: a plain matrix, the token's only column, its own destination
        x   = sx_ptr;
        g   = sg_ptr;
        y   = y_ptr;
        dst = sdst_ptr;
    } else {
        const int id = ids_ptr[slot];
        dst = dst_ptr + (int64_t) slot*stride_channel_dst;
        if (id < 0) {
            // a negative id skips the expert, its rows of the result are zero
            if (lane < R && row0 + lane < nrows) {
                dst[row0 + lane] = 0.0f;
            }
            return;
        }
        x = x_ptr + id*stride_expert_x;
        if constexpr (has_gate) {
            g = g_ptr + id*stride_expert_x;
        }
        y = y_ptr + (int64_t) (slot % nchannels_y)*stride_channel_y;
        if (x_scale) {
            xs = x_scale[id];
        }
        if (has_gate && g_scale) {
            gs = g_scale[id];
        }
    }

    // load phase: every item of this lane
    item_t it[TRIPS];
    item_t itg[has_gate ? TRIPS : 1];
#pragma unroll
    for (int t = 0; t < TRIPS; ++t) {
        const int idx = lane + WARP_SIZE*t;
        const int r   = idx / IPR;
        const int c   = idx % IPR;
        const int row = min(row0 + r, nrows - 1); // out-of-range rows read a valid row, their result is dropped
        mmid_load(it[t], x + row*stride_row_x, c);
        if constexpr (has_gate) {
            mmid_load(itg[t], g + row*stride_row_x, c);
        }
    }

    float acc[TRIPS];
    float accg[has_gate ? TRIPS : 1];
#pragma unroll
    for (int t = 0; t < TRIPS; ++t) {
        const int c = (lane + WARP_SIZE*t) % IPR;
        acc[t] = mmid_dot_y(it[t], y, c);
        if constexpr (has_gate) {
            accg[t] = mmid_dot_y(itg[t], y, c);
        }
    }

    const auto finish = [&](const int row, float v, float vg) {
        if (row < nrows) {
            v *= xs;
            if constexpr (has_gate) {
                v = ggml_cuda_op_glu_single((ggml_glu_op) glu_op, vg*gs, v, glu_limit);
            }
            dst[row] = v;
        }
    };

    if constexpr (IPR <= WARP_SIZE) {
        // trip t covers rows row0 + t*32/IPR ...: segmented sum over groups of IPR lanes
#pragma unroll
        for (int t = 0; t < TRIPS; ++t) {
            float v  = acc[t];
            float vg = has_gate ? accg[t] : 0.0f;
#pragma unroll
            for (int off = IPR/2; off > 0; off >>= 1) {
                v += __shfl_xor_sync(0xFFFFFFFF, v, off, WARP_SIZE);
                if constexpr (has_gate) {
                    vg += __shfl_xor_sync(0xFFFFFFFF, vg, off, WARP_SIZE);
                }
            }
            if (lane % IPR == 0) {
                finish(row0 + (lane + WARP_SIZE*t)/IPR, v, vg);
            }
        }
    } else {
        constexpr int TPR = IPR/WARP_SIZE; // trips per row
#pragma unroll
        for (int rr = 0; rr < R; ++rr) {
            float v  = 0.0f;
            float vg = 0.0f;
#pragma unroll
            for (int k = 0; k < TPR; ++k) {
                v += acc[rr*TPR + k];
                if constexpr (has_gate) {
                    vg += accg[rr*TPR + k];
                }
            }
            v = warp_reduce_sum<WARP_SIZE>(v);
            if constexpr (has_gate) {
                vg = warp_reduce_sum<WARP_SIZE>(vg);
            }
            if (lane == 0) {
                finish(row0 + rr, v, vg);
            }
        }
    }

    if constexpr (!has_gate) {
        GGML_UNUSED_VARS(g, gs, itg, accg, glu_op, glu_limit, g_scale, sg_ptr);
    }
}

static int mmid_vec_env(const char * name, int def) {
    const char * s = getenv(name);
    return s ? atoi(s) : def;
}

template <ggml_type type, int IPR, int TRIPS>
static void mmid_vec_launch_t(
        const void * vx, const ggml_cuda_mm_fusion_args_device & fusion, const void * vy, const int32_t * ids, float * dst,
        int64_t nrows_x, int64_t nslots, int64_t nchannels_y,
        int64_t stride_row_x, int64_t stride_expert_x, int64_t stride_channel_y, int64_t stride_channel_dst, int nwarps,
        cudaStream_t stream) {
    constexpr int R = WARP_SIZE*TRIPS/IPR;
    const int rows_per_block = R*nwarps;
    const bool shared = fusion.shared_up != nullptr;
    const dim3 block_nums((nrows_x + rows_per_block - 1)/rows_per_block, nslots + (shared ? 1 : 0), 1);
    const dim3 block_dims(WARP_SIZE, nwarps, 1);
    if (fusion.gate) {
        mmid_vec_kernel<type, IPR, TRIPS, true><<<block_nums, block_dims, 0, stream>>>(
            (const char *) vx, (const char *) fusion.gate, (const block_q8_1 *) vy, ids, dst,
            (const float *) fusion.x_scale, (const float *) fusion.gate_scale,
            (const char *) fusion.shared_up, (const char *) fusion.shared_gate, (float *) fusion.shared_dst,
            (int) nrows_x, stride_row_x, stride_expert_x, (int) nslots, (int) nchannels_y, (int) stride_channel_y,
            (int) stride_channel_dst, (int) fusion.glu_op, fusion.glu_limit);
    } else {
        mmid_vec_kernel<type, IPR, TRIPS, false><<<block_nums, block_dims, 0, stream>>>(
            (const char *) vx, nullptr, (const block_q8_1 *) vy, ids, dst,
            (const float *) fusion.x_scale, nullptr,
            (const char *) fusion.shared_up, nullptr, (float *) fusion.shared_dst,
            (int) nrows_x, stride_row_x, stride_expert_x, (int) nslots, (int) nchannels_y, (int) stride_channel_y,
            (int) stride_channel_dst, 0, 0.0f);
    }
    CUDA_CHECK(cudaGetLastError());
}

// TRIPS per lane, chosen at run time from {1, 2, 4} (GGML_CUDA_MMID_TRIPS for plain, GGML_CUDA_MMID_TRIPS_G for the
// gate/up kernel, measurement aids); an IPR of 64 needs at least 2
template <ggml_type type, int IPR>
static void mmid_vec_launch_ipr(
        const void * vx, const ggml_cuda_mm_fusion_args_device & fusion, const void * vy, const int32_t * ids, float * dst,
        int64_t nrows_x, int64_t nslots, int64_t nchannels_y,
        int64_t stride_row_x, int64_t stride_expert_x, int64_t stride_channel_y, int64_t stride_channel_dst, cudaStream_t stream) {
    static const int trips_plain = mmid_vec_env("GGML_CUDA_MMID_TRIPS", 1);
    static const int trips_gate  = mmid_vec_env("GGML_CUDA_MMID_TRIPS_G", 1);
    static const int nwarps      = std::max(1, std::min(MMID_VEC_NWARPS, mmid_vec_env("GGML_CUDA_MMID_NWARPS", MMID_VEC_NWARPS)));
    int trips = fusion.gate ? trips_gate : trips_plain;
    if (IPR > WARP_SIZE*trips) {
        trips = IPR/WARP_SIZE;
    }
#define MMID_ARGS vx, fusion, vy, ids, dst, nrows_x, nslots, nchannels_y, stride_row_x, stride_expert_x, stride_channel_y, stride_channel_dst, nwarps, stream
    if constexpr (IPR <= WARP_SIZE) {
        if (trips <= 1) {
            mmid_vec_launch_t<type, IPR, 1>(MMID_ARGS);
            return;
        }
    }
    if (trips <= 2) {
        mmid_vec_launch_t<type, IPR, 2>(MMID_ARGS);
    } else {
        mmid_vec_launch_t<type, IPR, 4>(MMID_ARGS);
    }
#undef MMID_ARGS
}

template <ggml_type type>
static void mmid_vec_launch_type(
        const void * vx, const ggml_cuda_mm_fusion_args_device & fusion, const void * vy, const int32_t * ids, float * dst,
        int64_t ncols_x, int64_t nrows_x, int64_t nslots, int64_t nchannels_y,
        int64_t stride_row_x, int64_t stride_expert_x, int64_t stride_channel_y, int64_t stride_channel_dst, cudaStream_t stream) {
#define MMID_ARGS vx, fusion, vy, ids, dst, nrows_x, nslots, nchannels_y, stride_row_x, stride_expert_x, stride_channel_y, stride_channel_dst, stream
    switch (ncols_x/64) {
        case  8: mmid_vec_launch_ipr<type,  8>(MMID_ARGS); break;
        case 16: mmid_vec_launch_ipr<type, 16>(MMID_ARGS); break;
        case 32: mmid_vec_launch_ipr<type, 32>(MMID_ARGS); break;
        case 64: mmid_vec_launch_ipr<type, 64>(MMID_ARGS); break;
        default: GGML_ABORT("unsupported row length");
    }
#undef MMID_ARGS
}

void ggml_cuda_mmid_vec(
        ggml_type type, const void * vx, const ggml_cuda_mm_fusion_args_device & fusion, const void * vy, const int32_t * ids,
        float * dst, int64_t ncols_x, int64_t nrows_x, int64_t nslots, int64_t nchannels_y,
        int64_t stride_row_x, int64_t stride_expert_x, int64_t stride_channel_y, int64_t stride_channel_dst, cudaStream_t stream) {
    GGML_ASSERT(ggml_cuda_mmid_vec_supports(type, ncols_x));
    GGML_ASSERT(fusion.x_bias == nullptr && fusion.gate_bias == nullptr);
    GGML_ASSERT(!fusion.shared_up || ((float *) fusion.shared_dst && (fusion.gate == nullptr) == (fusion.shared_gate == nullptr)));
    switch (type) {
        case GGML_TYPE_NVFP4:
            mmid_vec_launch_type<GGML_TYPE_NVFP4>(vx, fusion, vy, ids, dst, ncols_x, nrows_x, nslots, nchannels_y,
                stride_row_x, stride_expert_x, stride_channel_y, stride_channel_dst, stream);
            break;
        default:
            GGML_ABORT("unsupported type");
    }
}
