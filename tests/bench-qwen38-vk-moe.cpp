#include "ggml-backend.h"
#include "ggml.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

static double bench_mul_mat_id(ggml_backend_t backend,
                               ggml_type      wtype,
                               int64_t        K,
                               int64_t        N,
                               int64_t        E,
                               int64_t        top_k,
                               int64_t        ne11,
                               int64_t        B,
                               bool           skewed,
                               bool           cold_dram,
                               int            warmup,
                               int            iters) {
    // When cold_dram=true, allocate a ring of 4 distinct expert weight tensors (~1.2-2.2 GiB)
    // to reduce cache reuse between operations; this does not guarantee a cold cache.
    const int            ring    = cold_dram ? 4 : 1;
    size_t               meta_sz = ggml_tensor_overhead() * 32 + ggml_graph_overhead() * 8;
    std::vector<uint8_t> meta(meta_sz);
    ggml_init_params     p   = { meta_sz, meta.data(), true };
    ggml_context *       ctx = ggml_init(p);

    std::vector<ggml_tensor *> as_ring(ring);
    std::vector<ggml_cgraph *> gf_ring(ring);
    ggml_tensor *              b   = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, K, ne11, B);
    ggml_tensor *              ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, top_k, B);
    for (int r = 0; r < ring; ++r) {
        as_ring[r]        = ggml_new_tensor_3d(ctx, wtype, K, N, E);
        ggml_tensor * dst = ggml_mul_mat_id(ctx, as_ring[r], b, ids);
        gf_ring[r]        = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf_ring[r], dst);
    }

    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);

    if (!buf) {
        fprintf(stderr, "Weight allocation failed\n");
        std::exit(1);
    }
    for (auto * gf : gf_ring) {
        if (!ggml_backend_dev_supports_op(ggml_backend_get_device(backend), ggml_graph_node(gf, 0))) {
            fprintf(stderr, "Unsupported type: %s\n", ggml_type_name(wtype));
            std::exit(1);
        }
    }

    size_t             as_bytes = ggml_nbytes(as_ring[0]);
    // Use valid quantized rows, including formats with codebook indices.
    std::vector<float> row(K), importance(K, 1.0f);
    for (int64_t i = 0; i < K; ++i) {
        row[i] = ((i % 31) - 15) * 0.03f;
    }
    const size_t         row_bytes = ggml_row_size(wtype, K);
    std::vector<uint8_t> qrow(row_bytes), h_as(as_bytes);
    ggml_quantize_chunk(wtype, row.data(), qrow.data(), 0, 1, K, importance.data());
    for (size_t offset = 0; offset < as_bytes; offset += row_bytes) {
        memcpy(h_as.data() + offset, qrow.data(), row_bytes);
    }
    for (int r = 0; r < ring; ++r) {
        ggml_backend_tensor_set(as_ring[r], h_as.data(), 0, as_bytes);
    }

    std::vector<float> h_b(K * ne11 * B);
    for (int64_t i = 0; i < K * ne11 * B; ++i) {
        h_b[i] = ((i % 29) - 14) * 0.05f;
    }
    ggml_backend_tensor_set(b, h_b.data(), 0, h_b.size() * sizeof(float));

    std::vector<int32_t> h_ids(top_k * B);
    for (int64_t tok = 0; tok < B; ++tok) {
        for (int64_t s = 0; s < top_k; ++s) {
            int32_t eid;
            if (skewed) {
                // Realistic Zipf-like MoE routing (consecutive MTP tokens share ~50% experts)
                eid = (s < 5) ? int32_t((s * 7 + (tok % 3)) % 24) : int32_t((tok * 13 + s * 37) % E);
            } else {
                eid = int32_t((tok * 31 + s * 53) % E);
            }
            h_ids[tok * top_k + s] = eid;
        }
    }
    ggml_backend_tensor_set(ids, h_ids.data(), 0, h_ids.size() * sizeof(int32_t));

    for (int i = 0; i < std::max(warmup, ring); ++i) {
        if (ggml_backend_graph_compute(backend, gf_ring[i % ring]) != GGML_STATUS_SUCCESS) {
            fprintf(stderr, "Graph compute failed\n");
            std::exit(1);
        }
    }
    ggml_backend_synchronize(backend);

    auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < iters; ++i) {
        if (ggml_backend_graph_compute(backend, gf_ring[i % ring]) != GGML_STATUS_SUCCESS) {
            fprintf(stderr, "Graph compute failed\n");
            std::exit(1);
        }
    }
    ggml_backend_synchronize(backend);
    auto t1 = std::chrono::steady_clock::now();

    double us = std::chrono::duration<double, std::micro>(t1 - t0).count() / iters;

    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    return us;
}

int main(int argc, char ** argv) {
    bool cold_dram = false;
    bool skewed    = true;
    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--cold") == 0) {
            cold_dram = true;
        } else if (strcmp(argv[i], "--distributed") == 0) {
            skewed = false;
        } else if (strcmp(argv[i], "--clustered") == 0) {
            skewed = true;
        } else {
            fprintf(stderr, "Usage: %s [--cold] [--distributed|--clustered]\n", argv[0]);
            return strcmp(argv[i], "--help") == 0 ? 0 : 1;
        }
    }
    ggml_backend_load_all();
    ggml_backend_dev_t device  = ggml_backend_dev_by_name("Vulkan0");
    ggml_backend_t     backend = device ? ggml_backend_dev_init(device, nullptr) : nullptr;
    if (!backend) {
        fprintf(stderr, "Failed to init Vulkan backend\n");
        return 1;
    }
    printf(
        "=== Qwen3.8-Flash-Next Exact MoE Op Benchmark (E=512, top-10, gate/up K=2560 N=640, down K=640 N=2560, %s) "
        "===\n",
        cold_dram ? "COLD-DRAM 4-layer ring" : "warm-MALL 1-layer");
    printf("Backend: %s | FORCE_MMVQ=%s | MMVID_MAX_BATCH=%s | GROUP_COLS=%s\n\n", ggml_backend_name(backend),
           getenv("GGML_VK_FORCE_MMVQ") ? getenv("GGML_VK_FORCE_MMVQ") : "unset",
           getenv("GGML_VK_MMVID_MAX_BATCH") ? getenv("GGML_VK_MMVID_MAX_BATCH") : "default(8)",
           getenv("GGML_VK_MMVID_GROUP_COLS") ? getenv("GGML_VK_MMVID_GROUP_COLS") : "auto");

    printf("DENSITY=%s | routing=%s\n", getenv("GGML_VK_MMVID_DENSITY") ? getenv("GGML_VK_MMVID_DENSITY") : "unset",
           skewed ? "clustered (Zipf-like)" : "distributed");

    struct Case {
        ggml_type t;
        int64_t   K;
        int64_t   N;
        int64_t   ne11;
    };

    const Case cases[] = {
        { GGML_TYPE_IQ3_XXS, 2560, 640,  1  },
        { GGML_TYPE_IQ4_XS,  2560, 640,  1  },
        { GGML_TYPE_IQ2_S,   2560, 640,  1  },
        { GGML_TYPE_Q5_0,    640,  2560, 10 },
        { GGML_TYPE_IQ4_NL,  640,  2560, 10 },
        { GGML_TYPE_Q2_0,    640,  2560, 10 },
        { GGML_TYPE_Q3_NL,   640,  2560, 10 },
    };
    const int batches[] = { 1, 4, 6, 8, 9, 16, 20, 24, 32, 48, 64, 65, 128 };
    printf("type,K,N,E,top_k,B,us\n");
    for (const auto & c : cases) {
        for (int b : batches) {
            const double us = bench_mul_mat_id(backend, c.t, c.K, c.N, 512, 10, c.ne11, b, skewed, cold_dram, 3, 24);
            printf("%s,%lld,%lld,512,10,%d,%.3f\n", ggml_type_name(c.t), (long long) c.K, (long long) c.N, b, us);
            fflush(stdout);
        }
    }
    ggml_backend_free(backend);
    return 0;
}
