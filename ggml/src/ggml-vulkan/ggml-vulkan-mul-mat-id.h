#pragma once

#include "ggml.h"

#include <cstdint>

#ifndef VK_VENDOR_ID_NVIDIA
#    define VK_VENDOR_ID_NVIDIA 0x10de
#endif

static inline bool ggml_vk_use_mul_mat_vec_id_for_device(bool coopmat2, uint32_t vendor_id, const ggml_tensor * dst) {
    const ggml_tensor * src0       = dst->src[0];
    const ggml_tensor * ids        = dst->src[2];
    const int64_t       n_tokens   = ids->ne[1];
    bool                use_vec_id = n_tokens <= 8;
    if (!coopmat2 && !use_vec_id) {
        // Tiled mul_mat_id is slow at low batch without coopmat2; keep the
        // vector path while the routed density is low.
        const int64_t n_per_tok  = ids->ne[0];
        const int64_t n_experts  = src0->ne[2];
        // With coopmat2 off, NVIDIA crosses to the tiled path earlier than AMD/Intel does.
        const int64_t max_tokens = vendor_id == VK_VENDOR_ID_NVIDIA ? 32 : 64;
        if (n_tokens <= max_tokens && n_per_tok >= 0 && n_experts >= 0) {
            // Check n_tokens * n_per_tok <= 2 * n_experts without signed overflow:
            // 2 * uint64_t(n_experts) <= 2^64 - 2 for all non-negative int64_t,
            // and for positive integers a * b <= c iff b <= floor(c / a).
            const uint64_t max_assignments = uint64_t(2) * static_cast<uint64_t>(n_experts);
            use_vec_id = static_cast<uint64_t>(n_per_tok) <= max_assignments / static_cast<uint64_t>(n_tokens);
        }
    }

    return use_vec_id && (src0->type == GGML_TYPE_F32 || src0->type == GGML_TYPE_F16 ||
                          src0->type == GGML_TYPE_F8_E4M3 || ggml_is_quantized(src0->type));
}

static inline bool ggml_vk_use_mul_mat_vec_id_legacy(const ggml_tensor * dst, int64_t max_batch) {
    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * ids  = dst->src[2];
    // For large-M / small-K Q5_0 MoE Down_Proj, narrow BM=64, BN=16 mul_mmq_cm1_id beats
    // ungrouped MMVID once batch >= 8 by sharing expert weights across tokens.
    if (src0->type == GGML_TYPE_Q5_0 && src0->ne[1] >= 2048 && src0->ne[0] <= 1024 && ids->ne[1] >= 8) {
        return false;
    }
    return ids->ne[1] <= max_batch && (src0->type == GGML_TYPE_F32 || src0->type == GGML_TYPE_F16 ||
                                       (src0->type == GGML_TYPE_BF16 && dst->src[1]->type == GGML_TYPE_F32) ||
                                       src0->type == GGML_TYPE_F8_E4M3 || ggml_is_quantized(src0->type));
}
