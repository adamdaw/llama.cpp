// Focused selection and runtime correctness tests for the Vulkan MUL_MAT_ID
// density gate (ggml_vk_use_mul_mat_vec_id_for_device).

#include "ggml-backend.h"
#include "ggml-cpp.h"
#include "ggml-vulkan-mul-mat-id.h"
#include "ggml.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>
#include <string>
#include <vector>

namespace {

constexpr uint32_t kVendorAMD    = 0x1002;
constexpr uint32_t kVendorIntel  = 0x8086;
constexpr uint32_t kVendorARM    = 0x13b5;
constexpr uint32_t kVendorNVIDIA = VK_VENDOR_ID_NVIDIA;

int g_n_pass = 0;
int g_n_fail = 0;

void check_bool(bool actual, bool expected, const std::string & desc) {
    if (actual == expected) {
        g_n_pass++;
        return;
    }
    fprintf(stderr, "FAIL: %s (expected=%d, actual=%d)\n", desc.c_str(), int(expected), int(actual));
    g_n_fail++;
}

bool eval_selector(bool      coopmat2,
                   uint32_t  vendor_id,
                   ggml_type src0_type,
                   int64_t   n_experts,
                   int64_t   n_per_tok,
                   int64_t   n_tokens) {
    // Construct a real GGML_OP_MUL_MAT_ID tensor graph so dimension mapping
    // (ids->ne[0]=n_per_tok, ids->ne[1]=n_tokens, src0->ne[2]=n_experts) is
    // exercised directly through ggml_mul_mat_id.
    const int64_t k = std::max<int64_t>(256, ggml_blck_size(src0_type));
    const int64_t m = 64;

    ggml_init_params params = { 64 * ggml_tensor_overhead(), nullptr, true };
    ggml_context_ptr ctx(ggml_init(params));

    ggml_tensor * src0 = ggml_new_tensor_3d(ctx.get(), src0_type, k, m, n_experts);
    ggml_tensor * src1 = ggml_new_tensor_3d(ctx.get(), GGML_TYPE_F32, k, 1, n_tokens);
    ggml_tensor * ids  = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_I32, n_per_tok, n_tokens);
    ggml_tensor * scale =
        ggml_needs_scale(src0_type) ? ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, n_experts) : nullptr;
    ggml_tensor * dst = ggml_mul_mat_id_ext(ctx.get(), src0, src1, ids, scale, nullptr);

    return ggml_vk_use_mul_mat_vec_id_for_device(coopmat2, vendor_id, dst);
}

void test_selector_unit() {
    printf("== Selector predicate unit tests ==\n");

    const std::array<int64_t, 12> batches = { 1, 6, 8, 9, 12, 16, 24, 32, 33, 48, 64, 65 };

    struct shape_case {
        const char * name;
        int64_t      n_experts;
        int64_t      n_per_tok;
    };

    const std::array<shape_case, 4> shapes = {
        {
         { "E8/k2", 8, 2 },
         { "E128/k8", 128, 8 },
         { "E512/k10", 512, 10 },
         { "E4/k4", 4, 4 },  // dense-at-small-B control: density fails for B>=3, <=8 must remain true
        }
    };

    struct device_case {
        const char * name;
        bool         coopmat2;
        uint32_t     vendor_id;
        int64_t      max_tokens;
    };

    const std::array<device_case, 6> devices = {
        {
         { "AMD/no-cm2", false, kVendorAMD, 64 },
         { "Intel/no-cm2", false, kVendorIntel, 64 },
         { "ARM/no-cm2", false, kVendorARM, 64 },
         { "NVIDIA/no-cm2", false, kVendorNVIDIA, 32 },
         { "NVIDIA/cm2", true, kVendorNVIDIA, 8 },
         { "AMD/cm2", true, kVendorAMD, 8 },
         }
    };

    for (const auto & dev : devices) {
        for (const auto & shape : shapes) {
            for (int64_t b : batches) {
                const bool density_ok =
                    !dev.coopmat2 && (b <= dev.max_tokens) && (b * shape.n_per_tok <= 2 * shape.n_experts);
                const bool expected = (b <= 8) || density_ok;
                const bool actual =
                    eval_selector(dev.coopmat2, dev.vendor_id, GGML_TYPE_Q4_K, shape.n_experts, shape.n_per_tok, b);
                char buf[160];
                snprintf(buf, sizeof(buf), "%s %s B=%lld", dev.name, shape.name, (long long) b);
                check_bool(actual, expected, buf);
            }
        }
    }

    // Explicit dense-at-small-B control checks: B=2..8 stay on vector path even when B*k > 2*E.
    for (int64_t b : { int64_t(1), int64_t(2), int64_t(3), int64_t(6), int64_t(8) }) {
        check_bool(eval_selector(false, kVendorAMD, GGML_TYPE_F16, 4, 4, b), true, "dense-control AMD B<=8");
        check_bool(eval_selector(false, kVendorNVIDIA, GGML_TYPE_F16, 4, 4, b), true, "dense-control NVIDIA B<=8");
        check_bool(eval_selector(true, kVendorNVIDIA, GGML_TYPE_F16, 4, 4, b), true, "dense-control cm2 B<=8");
    }
    check_bool(eval_selector(false, kVendorAMD, GGML_TYPE_F16, 4, 4, 9), false, "dense-control AMD B=9");
    check_bool(eval_selector(false, kVendorNVIDIA, GGML_TYPE_F16, 4, 4, 9), false, "dense-control NVIDIA B=9");

    // Explicit 8/9, 32/33, 64/65 boundary checks for sparse MoE shapes.
    // E=128, top-8: density equality at B=32 (256 == 256), just-over at B=33 (264 > 256).
    check_bool(eval_selector(false, kVendorAMD, GGML_TYPE_Q4_K, 128, 8, 8), true, "8/9 AMD E128/k8 B=8");
    check_bool(eval_selector(false, kVendorAMD, GGML_TYPE_Q4_K, 128, 8, 9), true, "8/9 AMD E128/k8 B=9");
    check_bool(eval_selector(true, kVendorNVIDIA, GGML_TYPE_Q4_K, 128, 8, 8), true, "8/9 cm2 E128/k8 B=8");
    check_bool(eval_selector(true, kVendorNVIDIA, GGML_TYPE_Q4_K, 128, 8, 9), false, "8/9 cm2 E128/k8 B=9");
    check_bool(eval_selector(false, kVendorAMD, GGML_TYPE_Q4_K, 128, 8, 32), true, "32/33 density eq AMD E128/k8 B=32");
    check_bool(eval_selector(false, kVendorAMD, GGML_TYPE_Q4_K, 128, 8, 33), false,
               "32/33 density over AMD E128/k8 B=33");

    // E=512, top-10: density holds up to B=102, so vendor caps decide 32/33 (NVIDIA) and 64/65 (non-NVIDIA).
    check_bool(eval_selector(false, kVendorNVIDIA, GGML_TYPE_IQ4_XS, 512, 10, 32), true,
               "32/33 cap NVIDIA E512/k10 B=32");
    check_bool(eval_selector(false, kVendorNVIDIA, GGML_TYPE_IQ4_XS, 512, 10, 33), false,
               "32/33 cap NVIDIA E512/k10 B=33");
    check_bool(eval_selector(false, kVendorAMD, GGML_TYPE_IQ4_XS, 512, 10, 32), true, "32/33 AMD E512/k10 B=32");
    check_bool(eval_selector(false, kVendorAMD, GGML_TYPE_IQ4_XS, 512, 10, 33), true, "32/33 AMD E512/k10 B=33");
    check_bool(eval_selector(false, kVendorAMD, GGML_TYPE_IQ4_XS, 512, 10, 64), true, "64/65 cap AMD E512/k10 B=64");
    check_bool(eval_selector(false, kVendorAMD, GGML_TYPE_IQ4_XS, 512, 10, 65), false, "64/65 cap AMD E512/k10 B=65");
    check_bool(eval_selector(false, kVendorIntel, GGML_TYPE_IQ4_XS, 512, 10, 64), true,
               "64/65 cap Intel E512/k10 B=64");
    check_bool(eval_selector(false, kVendorIntel, GGML_TYPE_IQ4_XS, 512, 10, 65), false,
               "64/65 cap Intel E512/k10 B=65");

    // Additional density equality vs just-over boundaries independent of 32/64 caps.
    // E=9, top-2 -> 2*E = 18 -> B=9 true (18<=18), B=10 false (20>18)
    check_bool(eval_selector(false, kVendorAMD, GGML_TYPE_Q4_K, 9, 2, 9), true, "density eq E9/k2 B=9");
    check_bool(eval_selector(false, kVendorAMD, GGML_TYPE_Q4_K, 9, 2, 10), false, "density over E9/k2 B=10");
    // E=24, top-4 -> 2*E = 48 -> B=12 true (48<=48), B=13 false (52>48)
    check_bool(eval_selector(false, kVendorAMD, GGML_TYPE_Q4_K, 24, 4, 12), true, "density eq E24/k4 B=12");
    check_bool(eval_selector(false, kVendorAMD, GGML_TYPE_Q4_K, 24, 4, 13), false, "density over E24/k4 B=13");
    // E=120, top-5 -> 2*E = 240 -> B=48 true on AMD, false on NVIDIA (cap 32); B=49 false on AMD
    check_bool(eval_selector(false, kVendorAMD, GGML_TYPE_Q4_K, 120, 5, 48), true, "density eq AMD E120/k5 B=48");
    check_bool(eval_selector(false, kVendorAMD, GGML_TYPE_Q4_K, 120, 5, 49), false, "density over AMD E120/k5 B=49");
    check_bool(eval_selector(false, kVendorNVIDIA, GGML_TYPE_Q4_K, 120, 5, 48), false,
               "cap override NVIDIA E120/k5 B=48");
    // E=256, top-8 -> 2*E = 512 -> B=64 true on AMD, false on NVIDIA; B=65 false on AMD
    check_bool(eval_selector(false, kVendorAMD, GGML_TYPE_Q4_K, 256, 8, 64), true, "density eq AMD E256/k8 B=64");
    check_bool(eval_selector(false, kVendorAMD, GGML_TYPE_Q4_K, 256, 8, 65), false, "density over AMD E256/k8 B=65");

    // Type whitelist preservation (including F8_E4M3 and quantized types) and BF16 / unsupported exclusion.
    const std::array<ggml_type, 13> supported_types = {
        GGML_TYPE_F32,    GGML_TYPE_F16,  GGML_TYPE_F8_E4M3, GGML_TYPE_Q4_0,    GGML_TYPE_Q5_0,
        GGML_TYPE_Q4_K,   GGML_TYPE_Q8_0, GGML_TYPE_IQ4_XS,  GGML_TYPE_IQ3_XXS, GGML_TYPE_IQ2_S,
        GGML_TYPE_IQ4_NL, GGML_TYPE_Q2_0, GGML_TYPE_Q3_NL,
    };
    for (ggml_type t : supported_types) {
        const std::string tname = ggml_type_name(t);
        check_bool(eval_selector(false, kVendorAMD, t, 128, 8, 8), true, "type " + tname + " B=8");
        check_bool(eval_selector(false, kVendorAMD, t, 128, 8, 12), true, "type " + tname + " B=12");
        check_bool(eval_selector(false, kVendorAMD, t, 128, 8, 65), false, "type " + tname + " B=65");
    }

    for (int64_t b : { int64_t(1), int64_t(8), int64_t(12), int64_t(32) }) {
        check_bool(eval_selector(false, kVendorAMD, GGML_TYPE_BF16, 128, 8, b), false, "BF16 excluded AMD");
        check_bool(eval_selector(false, kVendorNVIDIA, GGML_TYPE_BF16, 128, 8, b), false, "BF16 excluded NVIDIA");
        check_bool(eval_selector(true, kVendorNVIDIA, GGML_TYPE_BF16, 128, 8, b), false, "BF16 excluded cm2");
        check_bool(eval_selector(false, kVendorAMD, GGML_TYPE_I32, 128, 8, b), false, "I32 excluded AMD");
    }

    // Keep deployed legacy exceptions independent of the opt-in predicate.
    ggml_tensor w = {}, x = {}, ids = {}, dst = {};
    dst.src[0] = &w;
    dst.src[1] = &x;
    dst.src[2] = &ids;
    w.type     = GGML_TYPE_Q3_NL;
    w.ne[0]    = 640;
    w.ne[1]    = 2560;
    w.ne[2]    = 512;
    ids.ne[0]  = 10;
    x.type     = GGML_TYPE_F32;
    for (int64_t b : { 1, 8, 9, 24, 25, 64, 65 }) {
        ids.ne[1] = b;
        check_bool(ggml_vk_use_mul_mat_vec_id_legacy(&dst, 8), b <= 8, "legacy max=8");
        check_bool(ggml_vk_use_mul_mat_vec_id_legacy(&dst, 24), b <= 24, "legacy max=24");
    }
    w.type    = GGML_TYPE_Q5_0;
    ids.ne[1] = 8;
    check_bool(ggml_vk_use_mul_mat_vec_id_legacy(&dst, 24), false, "legacy Q5_0 down exception");
    check_bool(ggml_vk_use_mul_mat_vec_id_legacy(&dst, 8), false, "legacy max=8 Q5_0 down B=8");
    check_bool(ggml_vk_use_mul_mat_vec_id_for_device(false, kVendorAMD, &dst), true,
               "density Q5_0 down K640/N2560 B=8");
    ids.ne[1] = 7;
    check_bool(ggml_vk_use_mul_mat_vec_id_legacy(&dst, 24), true, "legacy Q5_0 below exception");
    w.type = GGML_TYPE_BF16;
    check_bool(ggml_vk_use_mul_mat_vec_id_legacy(&dst, 24), true, "legacy BF16/F32");
    x.type = GGML_TYPE_F16;
    check_bool(ggml_vk_use_mul_mat_vec_id_legacy(&dst, 24), false, "legacy BF16/F16 excluded");

    // Overflow-avoidance checks: verify both short-circuiting huge n_tokens and
    // reaching the density comparison with overflow-prone n_experts and n_per_tok.
    check_bool(eval_selector(false, kVendorAMD, GGML_TYPE_F16, 128, 8, 100000), false, "large n_tokens=100000");
    auto eval_raw_dims = [](bool coopmat2, uint32_t vendor_id, ggml_type src0_type, int64_t n_experts,
                            int64_t n_per_tok, int64_t n_tokens) {
        ggml_tensor src0 = {};
        src0.type        = src0_type;
        src0.ne[2]       = n_experts;

        ggml_tensor ids = {};
        ids.type        = GGML_TYPE_I32;
        ids.ne[0]       = n_per_tok;
        ids.ne[1]       = n_tokens;

        ggml_tensor dst = {};
        dst.op          = GGML_OP_MUL_MAT_ID;
        dst.src[0]      = &src0;
        dst.src[2]      = &ids;
        return ggml_vk_use_mul_mat_vec_id_for_device(coopmat2, vendor_id, &dst);
    };

    check_bool(eval_raw_dims(false, kVendorAMD, GGML_TYPE_F16, 512, -1, 16), false,
               "reached negative n_per_tok guard B=16");
    check_bool(eval_raw_dims(false, kVendorAMD, GGML_TYPE_F16, -1, 10, 16), false,
               "reached negative n_experts guard B=16");
    check_bool(eval_raw_dims(false, kVendorAMD, GGML_TYPE_F16, -1, -1, 16), false,
               "reached both negative dimensions B=16");

    const int64_t kMaxI64 = std::numeric_limits<int64_t>::max();
    check_bool(eval_raw_dims(false, kVendorAMD, GGML_TYPE_F16, 128, 8, kMaxI64 / 2), false,
               "overflow guard huge n_tokens");

    // 2 * n_experts overflows int64_t (n_experts = 2^62 -> 2 * n_experts = 2^63):
    // at n_tokens = 16, exact equality is n_per_tok = 2^59 (16 * 2^59 == 2^63 == 2 * 2^62).
    const int64_t kHalfPlusOne = (int64_t(1) << 62);  // INT64_MAX/2 + 1
    const int64_t kExact16     = (int64_t(1) << 59);  // 2^63 / 16
    check_bool(eval_raw_dims(false, kVendorAMD, GGML_TYPE_F16, kHalfPlusOne, kExact16, 16), true,
               "overflow 2*E eq B=16");
    check_bool(eval_raw_dims(false, kVendorAMD, GGML_TYPE_F16, kHalfPlusOne, kExact16 + 1, 16), false,
               "overflow 2*E over B=16");
    check_bool(eval_raw_dims(true, kVendorNVIDIA, GGML_TYPE_F16, kHalfPlusOne, kExact16, 16), false,
               "overflow 2*E cm2 B=16");

    // Both 2 * n_experts and n_tokens * n_per_tok overflow int64_t (n_experts = INT64_MAX):
    // 2 * INT64_MAX = 18446744073709551614; floor(2*INT64_MAX / 10) = 1844674407370955161.
    const int64_t kFloorMax10 = static_cast<int64_t>((uint64_t(2) * static_cast<uint64_t>(kMaxI64)) / uint64_t(10));
    check_bool(eval_raw_dims(false, kVendorAMD, GGML_TYPE_Q4_K, kMaxI64, kFloorMax10, 10), true,
               "overflow both max_i64 floor B=10");
    check_bool(eval_raw_dims(false, kVendorAMD, GGML_TYPE_Q4_K, kMaxI64, kFloorMax10 + 1, 10), false,
               "overflow both max_i64 over B=10");
    check_bool(eval_raw_dims(false, kVendorAMD, GGML_TYPE_Q4_K, kMaxI64, kMaxI64, 64), false,
               "overflow both max_i64 k=max B=64");
    check_bool(eval_raw_dims(false, kVendorAMD, GGML_TYPE_Q4_K, kMaxI64, 1, 64), true, "overflow max_i64 AMD cap B=64");
    check_bool(eval_raw_dims(false, kVendorAMD, GGML_TYPE_Q4_K, kMaxI64, 1, 65), false,
               "overflow max_i64 AMD over cap B=65");
    check_bool(eval_raw_dims(false, kVendorNVIDIA, GGML_TYPE_Q4_K, kMaxI64, 1, 32), true,
               "overflow max_i64 NVIDIA cap B=32");
    check_bool(eval_raw_dims(false, kVendorNVIDIA, GGML_TYPE_Q4_K, kMaxI64, 1, 33), false,
               "overflow max_i64 NVIDIA over cap B=33");

    // n_tokens * n_per_tok overflows int64_t while 2 * n_experts is small (must be false).
    check_bool(eval_raw_dims(false, kVendorAMD, GGML_TYPE_F16, 128, kMaxI64, 16), false,
               "overflow n_tokens*n_per_tok max_i64 B=16");
    check_bool(eval_raw_dims(false, kVendorAMD, GGML_TYPE_F16, 128, kMaxI64 / 16 + 1, 16), false,
               "overflow n_tokens*n_per_tok just-over B=16");
    check_bool(eval_raw_dims(false, kVendorAMD, GGML_TYPE_F16, kMaxI64, kMaxI64 / 9 + 1, 9), true,
               "overflow n_tokens*n_per_tok true under 2*max_i64 B=9");
}

// --- Live Vulkan backend runtime verification ---

enum class ids_pattern {
    NORMAL,
    DUPLICATE,
    MIXED_SKIP,
    ALL_SKIP,
};

enum class fusion_mode {
    NONE,
    ADD_ID,
    MUL,
    ADD_ID_MUL,
};

struct runtime_case {
    std::string name;
    ggml_type   type_a;
    int64_t     k;
    int64_t     m;
    int64_t     n_experts;
    int64_t     n_per_tok;
    int64_t     n_tokens;
    bool        broadcast_src1;
    bool        strided_ids;
    ids_pattern pattern;
    fusion_mode fusion;
};

void fill_quantized_or_f32(ggml_tensor * t, const std::vector<float> & src_f32) {
    const int64_t cols = t->ne[0];
    const int64_t rows = ggml_nelements(t) / cols;
    if (t->type == GGML_TYPE_F32) {
        ggml_backend_tensor_set(t, src_f32.data(), 0, ggml_nbytes(t));
        return;
    }
    std::vector<uint8_t> qbuf(ggml_nbytes(t));
    std::vector<float>   imatrix;
    const float *        im_ptr = nullptr;
    if (ggml_quantize_requires_imatrix(t->type)) {
        imatrix.assign(cols, 1.0f);
        im_ptr = imatrix.data();
    }
    ggml_quantize_chunk(t->type, src_f32.data(), qbuf.data(), 0, rows, cols, im_ptr);
    ggml_backend_tensor_set(t, qbuf.data(), 0, ggml_nbytes(t));
}

bool run_backend_graph(ggml_backend_t               backend,
                       const runtime_case &         rc,
                       const std::vector<float> &   w_f32,
                       const std::vector<float> &   x_f32,
                       const std::vector<int32_t> & ids_data,
                       const std::vector<float> &   bias_f32,
                       const std::vector<float> &   scale_f32,
                       std::vector<float> &         out_f32,
                       bool &                       supported) {
    ggml_init_params params = { 256 * ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true };
    ggml_context_ptr ctx(ggml_init(params));

    const int64_t ids_stride_elems = rc.strided_ids ? (rc.n_per_tok + 3) : rc.n_per_tok;
    const int64_t ne11             = rc.broadcast_src1 ? 1 : rc.n_per_tok;

    ggml_tensor * src0    = ggml_new_tensor_3d(ctx.get(), rc.type_a, rc.k, rc.m, rc.n_experts);
    ggml_tensor * src1    = ggml_new_tensor_3d(ctx.get(), GGML_TYPE_F32, rc.k, ne11, rc.n_tokens);
    ggml_tensor * ids_raw = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_I32, ids_stride_elems, rc.n_tokens);
    ggml_tensor * ids =
        rc.strided_ids ? ggml_view_2d(ctx.get(), ids_raw, rc.n_per_tok, rc.n_tokens, ids_raw->nb[1], sizeof(int32_t)) :
                         ids_raw;

    ggml_tensor * out   = ggml_mul_mat_id(ctx.get(), src0, src1, ids);
    ggml_tensor * bias  = nullptr;
    ggml_tensor * scale = nullptr;

    if (rc.fusion == fusion_mode::ADD_ID || rc.fusion == fusion_mode::ADD_ID_MUL) {
        bias = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, rc.m, rc.n_experts);
        out  = ggml_add_id(ctx.get(), out, bias, ids);
    }
    if (rc.fusion == fusion_mode::MUL || rc.fusion == fusion_mode::ADD_ID_MUL) {
        scale = ggml_new_tensor_4d(ctx.get(), GGML_TYPE_F32, 1, rc.n_per_tok, rc.n_tokens, 1);
        out   = ggml_mul(ctx.get(), out, scale);
    }

    ggml_cgraph * gf = ggml_new_graph(ctx.get());
    ggml_build_forward_expand(gf, out);

    ggml_backend_buffer_ptr buf(ggml_backend_alloc_ctx_tensors(ctx.get(), backend));
    if (!buf) {
        fprintf(stderr, "FAIL: %s buffer allocation failed on %s\n", rc.name.c_str(), ggml_backend_name(backend));
        return false;
    }

    ggml_backend_dev_t dev = ggml_backend_get_device(backend);
    for (int i = 0; i < ggml_graph_n_nodes(gf); ++i) {
        if (!ggml_backend_dev_supports_op(dev, ggml_graph_node(gf, i))) {
            supported = false;
            return true;
        }
    }
    supported = true;

    fill_quantized_or_f32(src0, w_f32);
    ggml_backend_tensor_set(src1, x_f32.data(), 0, ggml_nbytes(src1));
    ggml_backend_tensor_set(ids_raw, ids_data.data(), 0, ggml_nbytes(ids_raw));
    if (bias) {
        ggml_backend_tensor_set(bias, bias_f32.data(), 0, ggml_nbytes(bias));
    }
    if (scale) {
        ggml_backend_tensor_set(scale, scale_f32.data(), 0, ggml_nbytes(scale));
    }

    if (ggml_backend_graph_compute(backend, gf) != GGML_STATUS_SUCCESS) {
        fprintf(stderr, "FAIL: %s compute failed on %s\n", rc.name.c_str(), ggml_backend_name(backend));
        return false;
    }

    out_f32.resize(ggml_nelements(out));
    ggml_backend_tensor_get(out, out_f32.data(), 0, ggml_nbytes(out));
    return true;
}

void test_vulkan_runtime(ggml_backend_dev_t vk_dev) {
    printf("== Live Vulkan runtime tests (%s: %s) ==\n", ggml_backend_dev_name(vk_dev),
           ggml_backend_dev_description(vk_dev));

    ggml_backend_dev_t cpu_dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    if (!cpu_dev) {
        fprintf(stderr, "FAIL: CPU backend device not found\n");
        g_n_fail++;
        return;
    }

    ggml_backend_ptr vk_backend(ggml_backend_dev_init(vk_dev, nullptr));
    ggml_backend_ptr cpu_backend(ggml_backend_dev_init(cpu_dev, nullptr));
    if (!vk_backend || !cpu_backend) {
        fprintf(stderr, "FAIL: failed to initialize Vulkan or CPU backend\n");
        g_n_fail++;
        return;
    }

    // Verify supports_op consistency for oversized tiled token count (> UINT16_MAX + 1).
    {
        ggml_init_params params = { 64 * ggml_tensor_overhead(), nullptr, true };
        ggml_context_ptr ctx(ggml_init(params));
        ggml_tensor *    src0 = ggml_new_tensor_3d(ctx.get(), GGML_TYPE_F16, 64, 64, 8);
        ggml_tensor *    src1 = ggml_new_tensor_3d(ctx.get(), GGML_TYPE_F32, 64, 1, 70000);
        ggml_tensor *    ids  = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_I32, 2, 70000);
        ggml_tensor *    dst  = ggml_mul_mat_id(ctx.get(), src0, src1, ids);
        check_bool(ggml_backend_dev_supports_op(vk_dev, dst), false, "supports_op rejects >UINT16_MAX+1 tiled tokens");
    }

    std::vector<runtime_case> cases = {
        // Core boundary regimes across quant types and F16/BF16
        { "F16_E128_k8_B8",       GGML_TYPE_F16,     256, 64, 128, 8,  8,  true,  false, ids_pattern::NORMAL,     fusion_mode::NONE },
        { "F16_E128_k8_B9",       GGML_TYPE_F16,     256, 64, 128, 8,  9,  true,  false, ids_pattern::NORMAL,     fusion_mode::NONE },
        { "F16_E128_k8_B32",      GGML_TYPE_F16,     256, 64, 128, 8,  32, true,  false, ids_pattern::NORMAL,     fusion_mode::NONE },
        { "F16_E128_k8_B33",      GGML_TYPE_F16,     256, 64, 128, 8,  33, true,  false, ids_pattern::NORMAL,     fusion_mode::NONE },
        { "F16_E512_k10_B64",     GGML_TYPE_F16,     256, 64, 512, 10, 64, true,  false, ids_pattern::NORMAL,
         fusion_mode::NONE                                                                                                          },
        { "F16_E512_k10_B65",     GGML_TYPE_F16,     256, 64, 512, 10, 65, true,  false, ids_pattern::NORMAL,
         fusion_mode::NONE                                                                                                          },
        { "F16_E4_k4_B8",         GGML_TYPE_F16,     256, 64, 4,   4,  8,  true,  false, ids_pattern::NORMAL,     fusion_mode::NONE },
        { "F16_E4_k4_B9",         GGML_TYPE_F16,     256, 64, 4,   4,  9,  true,  false, ids_pattern::NORMAL,     fusion_mode::NONE },
        { "BF16_E128_k8_B9",      GGML_TYPE_BF16,    256, 64, 128, 8,  9,  true,  false, ids_pattern::NORMAL,     fusion_mode::NONE },

        // Quantized production types in changed B=9..64 vector regimes (gate/up broadcast and down non-broadcast) and B=65 tiled boundary
        { "Q4_K_E128_k8_B9",      GGML_TYPE_Q4_K,    256, 64, 128, 8,  9,  true,  false, ids_pattern::NORMAL,     fusion_mode::NONE },
        { "Q4_K_E128_k8_B24",     GGML_TYPE_Q4_K,    256, 64, 128, 8,  24, false, false, ids_pattern::NORMAL,
         fusion_mode::NONE                                                                                                          },
        { "Q5_0_E128_k8_B12",     GGML_TYPE_Q5_0,    256, 64, 128, 8,  12, false, false, ids_pattern::NORMAL,
         fusion_mode::NONE                                                                                                          },
        { "IQ4_XS_E512_k10_B12",  GGML_TYPE_IQ4_XS,  256, 64, 512, 10, 12, true,  false, ids_pattern::NORMAL,
         fusion_mode::NONE                                                                                                          },
        { "IQ4_XS_E512_k10_B64",  GGML_TYPE_IQ4_XS,  256, 64, 512, 10, 64, false, false, ids_pattern::NORMAL,
         fusion_mode::NONE                                                                                                          },
        { "IQ4_XS_E512_k10_B65",  GGML_TYPE_IQ4_XS,  256, 64, 512, 10, 65, false, false, ids_pattern::NORMAL,
         fusion_mode::NONE                                                                                                          },
        { "IQ3_XXS_E512_k10_B12", GGML_TYPE_IQ3_XXS, 256, 64, 512, 10, 12, true,  false, ids_pattern::NORMAL,
         fusion_mode::NONE                                                                                                          },

        // Duplicate IDs, -1 skip IDs, and strided IDs in newly-routed B=9..64 vector regime
        { "Q4_K_dup_B12",         GGML_TYPE_Q4_K,    256, 64, 128, 8,  12, false, false, ids_pattern::DUPLICATE,
         fusion_mode::NONE                                                                                                          },
        { "Q4_K_skip_B12",        GGML_TYPE_Q4_K,    256, 64, 128, 8,  12, false, false, ids_pattern::MIXED_SKIP,
         fusion_mode::NONE                                                                                                          },
        { "Q4_K_allskip_B12",     GGML_TYPE_Q4_K,    256, 64, 128, 8,  12, false, false, ids_pattern::ALL_SKIP,
         fusion_mode::NONE                                                                                                          },
        { "Q4_K_strided_B12",     GGML_TYPE_Q4_K,    256, 64, 128, 8,  12, true,  true,  ids_pattern::NORMAL,     fusion_mode::NONE },

        // Fusions across the 8/9, 32/33, and 64/65 boundaries
        { "Q4_K_fuse_add_B8",     GGML_TYPE_Q4_K,    256, 64, 128, 8,  8,  true,  false, ids_pattern::NORMAL,
         fusion_mode::ADD_ID                                                                                                        },
        { "Q4_K_fuse_add_B9",     GGML_TYPE_Q4_K,    256, 64, 128, 8,  9,  true,  false, ids_pattern::NORMAL,
         fusion_mode::ADD_ID                                                                                                        },
        { "Q4_K_fuse_mul_B12",    GGML_TYPE_Q4_K,    256, 64, 128, 8,  12, false, false, ids_pattern::NORMAL,
         fusion_mode::MUL                                                                                                           },
        { "Q4_K_fuse_addmul_B32", GGML_TYPE_Q4_K,    256, 64, 128, 8,  32, true,  false, ids_pattern::NORMAL,
         fusion_mode::ADD_ID_MUL                                                                                                    },
        { "Q4_K_fuse_addmul_B33", GGML_TYPE_Q4_K,    256, 64, 128, 8,  33, true,  false, ids_pattern::NORMAL,
         fusion_mode::ADD_ID_MUL                                                                                                    },
        { "IQ4_XS_fuse_add_B64",  GGML_TYPE_IQ4_XS,  256, 64, 512, 10, 64, true,  false, ids_pattern::NORMAL,
         fusion_mode::ADD_ID                                                                                                        },
        { "IQ4_XS_fuse_add_B65",  GGML_TYPE_IQ4_XS,  256, 64, 512, 10, 65, true,  false, ids_pattern::NORMAL,
         fusion_mode::ADD_ID                                                                                                        },
    };

    for (ggml_type type : { GGML_TYPE_IQ3_XXS, GGML_TYPE_IQ4_XS, GGML_TYPE_IQ2_S, GGML_TYPE_Q5_0, GGML_TYPE_IQ4_NL,
                            GGML_TYPE_Q2_0, GGML_TYPE_Q3_NL }) {
        for (int64_t b : { 8, 9, 24, 32, 64, 65 }) {
            cases.push_back({ std::string(ggml_type_name(type)) + "_B" + std::to_string(b), type, 256, 64, 512, 10, b,
                              false, false, ids_pattern::NORMAL, fusion_mode::NONE });
        }
    }

    std::mt19937                          rng(0x571217);
    std::uniform_real_distribution<float> dist(-0.5f, 0.5f);

    for (const auto & rc : cases) {
        std::vector<float> w_f32(rc.k * rc.m * rc.n_experts);
        for (float & v : w_f32) {
            v = dist(rng);
        }

        const int64_t      ne11 = rc.broadcast_src1 ? 1 : rc.n_per_tok;
        std::vector<float> x_f32(rc.k * ne11 * rc.n_tokens);
        for (float & v : x_f32) {
            v = dist(rng);
        }

        const int64_t        ids_stride_elems = rc.strided_ids ? (rc.n_per_tok + 3) : rc.n_per_tok;
        const int64_t        ids_offset       = rc.strided_ids ? 1 : 0;
        std::vector<int32_t> ids_data(ids_stride_elems * rc.n_tokens, -999);
        for (int64_t t = 0; t < rc.n_tokens; ++t) {
            for (int64_t s = 0; s < rc.n_per_tok; ++s) {
                int32_t expert = int32_t((t * 17 + s * 31) % rc.n_experts);
                if (rc.pattern == ids_pattern::DUPLICATE) {
                    expert = int32_t((t % 3) * 2 + (s % 2)) % int32_t(rc.n_experts);
                } else if (rc.pattern == ids_pattern::MIXED_SKIP) {
                    if ((t + s) % 3 == 0) {
                        expert = -1;
                    }
                } else if (rc.pattern == ids_pattern::ALL_SKIP) {
                    expert = -1;
                }
                ids_data[t * ids_stride_elems + ids_offset + s] = expert;
            }
        }

        std::vector<float> bias_f32(rc.m * rc.n_experts);
        for (float & v : bias_f32) {
            v = dist(rng);
        }
        std::vector<float> scale_f32(rc.n_per_tok * rc.n_tokens);
        for (float & v : scale_f32) {
            v = 0.5f + dist(rng);
        }

        std::vector<float> vk_out;
        std::vector<float> cpu_out;
        bool               vk_supported  = false;
        bool               cpu_supported = false;

        if (!run_backend_graph(vk_backend.get(), rc, w_f32, x_f32, ids_data, bias_f32, scale_f32, vk_out,
                               vk_supported)) {
            g_n_fail++;
            continue;
        }
        if (!vk_supported) {
            printf("  %s: SKIP (unsupported on %s)\n", rc.name.c_str(), ggml_backend_dev_name(vk_dev));
            continue;
        }
        if (!run_backend_graph(cpu_backend.get(), rc, w_f32, x_f32, ids_data, bias_f32, scale_f32, cpu_out,
                               cpu_supported) ||
            !cpu_supported) {
            fprintf(stderr, "FAIL: %s CPU reference execution failed\n", rc.name.c_str());
            g_n_fail++;
            continue;
        }

        if (vk_out.size() != cpu_out.size()) {
            fprintf(stderr, "FAIL: %s output size mismatch (Vulkan=%zu, CPU=%zu)\n", rc.name.c_str(), vk_out.size(),
                    cpu_out.size());
            g_n_fail++;
            continue;
        }

        double sum_sq_err = 0.0;
        double sum_sq_ref = 0.0;
        double max_abs    = 0.0;
        bool   has_nonfin = false;
        for (size_t i = 0; i < cpu_out.size(); ++i) {
            if (!std::isfinite(vk_out[i]) || !std::isfinite(cpu_out[i])) {
                has_nonfin = true;
                break;
            }
            const double diff = double(vk_out[i]) - double(cpu_out[i]);
            sum_sq_err += diff * diff;
            sum_sq_ref += double(cpu_out[i]) * double(cpu_out[i]);
            max_abs = std::max(max_abs, std::fabs(diff));
        }

        const double nmse = sum_sq_ref > 0.0 ? (sum_sq_err / sum_sq_ref) : sum_sq_err;
        const bool   ok   = !has_nonfin && (sum_sq_ref > 0.0 ? nmse <= 5e-4 : max_abs <= 1e-6);
        if (ok) {
            printf("  %s: OK (nmse=%.3e, max_abs=%.3e)\n", rc.name.c_str(), nmse, max_abs);
            g_n_pass++;
        } else {
            fprintf(stderr, "FAIL: %s (nonfin=%d, nmse=%.3e, max_abs=%.3e)\n", rc.name.c_str(), int(has_nonfin), nmse,
                    max_abs);
            g_n_fail++;
        }
    }
}

}  // namespace

int main(int argc, char ** argv) {
    const char * requested_dev = nullptr;
    bool         unit_only     = false;
    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--device") == 0 && i + 1 < argc) {
            requested_dev = argv[++i];
        } else if (strcmp(argv[i], "--unit-only") == 0) {
            unit_only = true;
        } else {
            fprintf(stderr, "Usage: %s [--unit-only] [--device Vulkan0]\n", argv[0]);
            return 1;
        }
    }

    test_selector_unit();

    if (unit_only) {
        printf("%d passed, %d failed (selector assertions)\n", g_n_pass, g_n_fail);
        return g_n_fail == 0 ? 0 : 1;
    }
    ggml_backend_load_all();
    ggml_backend_dev_t vk_dev = nullptr;
    if (requested_dev) {
        vk_dev = ggml_backend_dev_by_name(requested_dev);
        if (!vk_dev) {
            fprintf(stderr, "FAIL: requested device '%s' not found\n", requested_dev);
            return 1;
        }
    } else {
        vk_dev = ggml_backend_dev_by_name("Vulkan0");
    }

    if (vk_dev) {
        test_vulkan_runtime(vk_dev);
    } else {
        printf("== Live Vulkan runtime tests: SKIP (no Vulkan0 device available) ==\n");
    }

    printf("%d passed, %d failed\n", g_n_pass, g_n_fail);
    return g_n_fail == 0 ? 0 : 1;
}
