# Qwen3.8 Vulkan density comparison

This branch starts at production custom base `7bfc70908e1dca3808282c30140d08796158c96c`. It retains Q3_NL/H64, grouped MMVID/count_experts/group_cols, and qwen4exp/d2t FR-Spec MTP. No shader or model changes are required.

## Dispatch switches

Environment is read once per process. Restart the test process between configurations.

- Default (unset, `0`, or any value other than exactly `1`): `GGML_VK_MMVID_DENSITY` leaves deployed dispatch unchanged. `GGML_VK_MMVID_MAX_BATCH` defaults to 8; positive overrides such as 24 retain their existing parsing and behavior. This includes the Q5_0 down-projection exception (K <= 1024, N >= 2048, B >= 8 selects tiled) and BF16/F32 vector support.
- `GGML_VK_MMVID_DENSITY=1`: ignores `GGML_VK_MMVID_MAX_BATCH` and uses the reviewed rule. B <= 8 selects vector for F32/F16/F8 or quantized weights. Above 8, vector requires no coopmat2, B <= 32 on NVIDIA or B <= 64 on other vendors, and B * top_k <= 2 * E. The comparison uses unsigned division without overflowing either product. BF16 remains on the tiled path in this mode. The legacy Q5_0 exception does not apply in density mode.
- `GGML_VK_FORCE_MMVQ=1` and `GGML_VK_MMVID_GROUP_COLS` retain their existing meanings. Keep these equal across A/B runs. Vector selection still permits the custom grouped MMVID optimization; it does not force the ungrouped vector shader. The alternative path is tiled MUL_MAT_ID.

For E=512/top-10, density selects vector through B=64 on non-coopmat2 AMD/Intel, then tiled at B=65. Execution, fusion checks, epilogue sizing, supports_op and perf labels use the same selector.

## Build and correctness

Configure with `GGML_VULKAN=ON`, `GGML_VULKAN_CODEGEN=ON`, `LLAMA_BUILD_TESTS=ON`, then build targets `test-vulkan-mul-mat-id`, `test-backend-ops`, and `bench-qwen38-vk-moe`. The benchmark discovers Vulkan0 through the backend registry and supports `GGML_BACKEND_DL=ON`; it links only ggml. The selector test also builds with Vulkan disabled. Run:

```sh
build-density/bin/test-vulkan-mul-mat-id --unit-only
GGML_VK_MMVID_DENSITY=1 GGML_VK_FORCE_MMVQ=1 build-density/bin/test-vulkan-mul-mat-id --device Vulkan0
GGML_VK_MMVID_DENSITY=0 GGML_VK_MMVID_MAX_BATCH=8 GGML_VK_FORCE_MMVQ=1 build-density/bin/test-vulkan-mul-mat-id --device Vulkan0
GGML_VK_MMVID_DENSITY=0 GGML_VK_MMVID_MAX_BATCH=24 GGML_VK_FORCE_MMVQ=1 build-density/bin/test-vulkan-mul-mat-id --device Vulkan0
```

Unit assertions cover density and vendor boundaries, coopmat2, type restrictions, legacy exceptions, and reached extreme-int64 true/false division cases. Runtime cases compare against the CPU on identical quantized inputs, including duplicate/skip/strided IDs and fusion graphs. Added production quant cases use smaller K/N to keep correctness tests inexpensive; they do not validate full model loading or H64/MTP integration.

## Timing harnesses (dedicated benchmark window only)

`bench-qwen38-vk-moe` covers 7 quant types and 13 batches: B={1,4,6,8,9,16,20,24,32,48,64,65,128}. Gate/up uses K=2560/N=640, E=512/top-10 and broadcast input; down uses K=640/N=2560 and ten input columns. Types are IQ3_XXS/IQ4_XS/IQ2_S gate/up and Q5_0/IQ4_NL/Q2_0/Q3_NL down. Output is per-op microseconds, with no misleading aggregate combining stage12 and UD layer counts.

Default routing is the original clustered Zipf-like pattern; `--distributed` selects distributed routing and `--clustered` restores the default. `--cold` rotates four distinct weight allocations and warms every ring entry before timing; it reduces reuse but does not guarantee cold DRAM. Synthetic valid quantized weights test kernel throughput, not model quality. Q3_NL timing excludes the separate online H64 transform.

For each routing/cache configuration, compare separate processes with density disabled at max batch 8 and 24, then density enabled. Keep hardware, build, group columns and FORCE_MMVQ fixed. Do not infer performance from correctness runs.

`scripts/bench-qwen38-e2e.py [label] --url http://127.0.0.1:8795` targets an independently started ephemeral A/B server by default. It preserves the original prefill/decode/concurrency workloads and prints the target URL before requests. It does not start/stop servers or llama-swap. Choose an unused port and identical model, H64 metadata, MTP drafter, cache, sampling and batching parameters for both sides. Do not point at a production endpoint without a dedicated benchmark window.

## Validation record (Castor, 2026-12-11)

Commands below run from the worktree. C++ commands use `distrobox enter llama-12881 --` as a prefix. The container has a broken default `ld` symlink, so both the top-level and nested shader-generator CMake configurations use `-DCMAKE_EXE_LINKER_FLAGS=-fuse-ld=bfd`; the top-level also uses `-DCMAKE_SHARED_LINKER_FLAGS=-fuse-ld=bfd`. No container files were changed.

- `cmake --build build-density --target test-vulkan-mul-mat-id bench-qwen38-vk-moe test-backend-ops -j 8`: passed, including the Vulkan backend and both new C++ sources.
- `cmake --build build-density-cpu --target test-vulkan-mul-mat-id test-quantize-fns -j 6`: passed (Debug, Vulkan disabled).
- `cmake -S . -B build-density-dl -G Ninja -DCMAKE_EXE_LINKER_FLAGS=-fuse-ld=bfd -DCMAKE_SHARED_LINKER_FLAGS=-fuse-ld=bfd -DCMAKE_MODULE_LINKER_FLAGS=-fuse-ld=bfd -DGGML_VULKAN=ON -DGGML_BACKEND_DL=ON -DGGML_NATIVE=OFF -DGGML_VULKAN_CODEGEN=ON -DLLAMA_CURL=OFF -DLLAMA_BUILD_TESTS=ON -DCMAKE_BUILD_TYPE=Release`: configure/generate passed; dynamic-backend compilation/runtime was not run. `GGML_NATIVE=OFF` is required by this branch for dynamic backends.
- `build-density-cpu/bin/test-vulkan-mul-mat-id --unit-only`: 421 selector assertions passed.
- `ctest --test-dir build-density-cpu -R '^test-vulkan-mul-mat-id$' --output-on-failure`: 1 CTest entry passed, containing those 421 assertions; Vulkan runtime skipped in this CPU-only build.
- Selector test compiled with `g++ -std=c++17 -O1 -g -fsanitize=undefined -fsanitize-undefined-trap-on-error -fuse-ld=bfd -Iggml/include -Iggml/src/ggml-vulkan tests/test-vulkan-mul-mat-id.cpp -Lbuild-density-cpu/bin -Wl,-rpath,$PWD/build-density-cpu/bin -lggml -lggml-base -o build-density-cpu/test-selector-ubsan`, then executed with `--unit-only`: 421 assertions passed. Only the selector/test translation unit was instrumented; trapping avoids the container's missing UBSan shared runtime.
- Each of the three `--device Vulkan0` commands above passed on AMD Radeon 8060S (RADV STRIX_HALO): 491 checks per process = 421 selector assertions + 1 supports_op assertion + 69 CPU-versus-Vulkan graph cases, with zero skips or failures. These exercise density=1 and legacy max batch=8/24 with FORCE_MMVQ=1.
- `build-density-cpu/bin/test-quantize-fns`: two Q3_NL checks failed (absolute quantization error 0.003108, dot-product error 0.022435). A fresh `git archive 7bfc70908e1dca3808282c30140d08796158c96c` source snapshot was configured with the same Debug CPU flags and built with `cmake --build <base-build> --target test-quantize-fns -j 6`. Running `<base-build>/bin/test-quantize-fns` produced byte-identical output (`diff -u` passed). No quantization code or tolerances were changed.
- `clang-format --dry-run --Werror ggml/src/ggml-vulkan/ggml-vulkan-mul-mat-id.h tests/bench-qwen38-vk-moe.cpp tests/test-vulkan-mul-mat-id.cpp`: passed.
- `ruff check scripts/bench-qwen38-e2e.py`, `ruff format --check scripts/bench-qwen38-e2e.py`, and `git diff --check`: passed.
- `python3 scripts/bench-qwen38-e2e.py --help` and a mocked-HTTP invocation of `main` with an alternate URL: passed; all 14 mocked workload requests used the configured endpoint, and Test C AVG printed the expected per-slot prefill rate, with no network traffic.
- `python3 <agent-harness>/scripts/verify_project.py --cwd .`: failed on 2050 repository-wide Ruff findings and two Python test-module import errors (missing numpy and torch). The new Python file passes its focused checks.

No live performance benchmarks, model loading, H64/MTP integration runs, or Pollux service/model/power changes were performed. NVIDIA, Intel and coopmat2 runtime validation remains unrun; their selector decisions are covered by CPU assertions.
