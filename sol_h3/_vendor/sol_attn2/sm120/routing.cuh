// Sol-H3: stateless minimum video density for one head, Q128 and K group.
// Shared with the host-side routing oracle tests.
#pragma once
#ifdef __CUDACC__
#define SOL_ROUTE_INLINE __host__ __device__ __forceinline__
#else
#define SOL_ROUTE_INLINE inline
#endif
namespace sol120 {
SOL_ROUTE_INLINE int minimum_blocks(int first, int end, int percent) {
    return end > first ? ((end - first) * percent + 99) / 100 : 0;
}

// Existing hits are immutable. Only rank the omitted blocks when the group
// is underfilled. Ties go to the earlier K block, including all-zero tiles.
SOL_ROUTE_INLINE bool promote(const float *scores, const int *hits, int id,
                             int first, int end, int needed) {
    if (needed <= 0 || id < first || id >= end || hits[id]) return false;
    int rank = 0;
    const float score = scores[id];
#ifdef __CUDACC__
#pragma unroll 8
#endif
    for (int j = first; j < end; ++j) {
        float other = scores[j];
        rank += !hits[j] && (other > score || (other == score && j < id));
    }
    return rank < needed;
}
}
#undef SOL_ROUTE_INLINE
