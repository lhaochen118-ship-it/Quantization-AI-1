"""B01 contract specification for bitsandbytes 0.51.0 NF4 (blocksize 64), CUDA backend.

Every contract field carries an evidence list of tokens:
  src:<CITE>   pinned source location (resolved to file:line permalinks at PINNED_COMMIT by run.py)
  sass:<CHK>   static check on the SASS shipped in the 0.51.0 wheel (cuobjdump; no execution)
  spec:<DOC>   NVIDIA specification document (PTX ISA / nvcc manual) -- semantics of an instruction
  cpu:<TEST>   CPU test in test_b01.py (reference self-consistency / pinned-source parsing)
  test:<GT>    direct GPU test defined in gpu_contract_tests.py -- PENDING (no GPU in this run)
  na:<why>     field not applicable to this format (schema has no N/A literal, so the value is "UNKNOWN")
  unknown:<why> genuinely not determined (value "UNKNOWN")
  inferred:<why> semantics derived by reasoning from the cited evidence, not stated by any single source
"""
import copy

REPO = "https://github.com/bitsandbytes-foundation/bitsandbytes"
PINNED_COMMIT = "29e6264c971d7da0f1737466eab600a4d7e8ce49"
PINNED_TAG = "0.51.0"

# id: (path, start_needle, end_needle or None, after_anchor or None)
CITES = {
    # ---- python API / dispatch
    "PY_QUANTIZE_4BIT": ("bitsandbytes/functional.py", "def quantize_4bit(", "return out, state", None),
    "PY_Q4_VALIDATE": ("bitsandbytes/functional.py", "if blocksize not in (32, 64, 128, 256, 512, 1024, 2048, 4096):",
                       "raise ValueError(f\"Blockwise 4bit quantization only supports", "def quantize_4bit("),
    "PY_Q4_NESTED": ("bitsandbytes/functional.py", "if compress_statistics:", "state2=state2,", "def quantize_4bit("),
    "PY_Q4_OFFSET": ("bitsandbytes/functional.py", "offset = _absmax.mean()", None, "def quantize_4bit("),
    "PY_Q4_NESTED_BS": ("bitsandbytes/functional.py",
                        "qabsmax, state2 = quantize_blockwise(_absmax - offset, blocksize=256)", None, None),
    "PY_QBW_DYNAMIC": ("bitsandbytes/functional.py", "name2qmap[\"dynamic\"] = create_dynamic_map().to(A.device)", None,
                       "def quantize_blockwise("),
    "PY_DYNAMIC_MAP": ("bitsandbytes/functional.py", "def create_dynamic_map(", "return torch.tensor(data, dtype=torch.float32)", None),
    "PY_GET4BIT_NF4": ("bitsandbytes/functional.py", "if typename == \"nf4\":", "elif typename == \"fp4\":", "def get_4bit_type("),
    "PY_DEQ4_NESTED": ("bitsandbytes/functional.py", "if quant_state.nested:", "absmax = absmax.float()", "def dequantize_4bit("),
    "PY_QUANTSTATE_DICT": ("bitsandbytes/functional.py", "def as_dict(self, packed: bool = False)", "return qs_packed_dict", None),
    "CUDA_Q4": ("bitsandbytes/backends/cuda/ops.py", "@register_kernel(\"bitsandbytes::quantize_4bit\", \"cuda\")",
                "return out, absmax", None),
    "CUDA_Q4_SHAPES": ("bitsandbytes/backends/cuda/ops.py", "blocks = -(n // -blocksize)",
                       "out = torch.empty((-(packed_bytes // -quant_storage.itemsize), 1)",
                       "@register_kernel(\"bitsandbytes::quantize_4bit\", \"cuda\")"),
    "CUDA_DEQ4": ("bitsandbytes/backends/cuda/ops.py", "def _dequantize_4bit_impl(", "out.numel(),", None),
    "CUDA_QBW": ("bitsandbytes/backends/cuda/ops.py", "@register_kernel(\"bitsandbytes::quantize_blockwise\", \"cuda\")",
                 "return out, absmax", None),
    "CUDA_GEMM_LIMITS": ("bitsandbytes/backends/cuda/ops.py",
                         "if N * K >= 2**32 or M * K >= 2**31 or M * N >= 2**31:", "return True",
                         "def _gemm_4bit_use_custom_cuda("),
    "CUDA_GEMM_FLOOR": ("bitsandbytes/backends/cuda/ops.py", "_GEMM_4BIT_CUSTOM_FLOOR_M = 4", None, None),
    "CUDA_GEMM_MAXM": ("bitsandbytes/backends/cuda/ops.py", "_gemm_4bit_custom_max_m = 1536", None, None),
    "CUDA_GEMM_DISPATCH": ("bitsandbytes/backends/cuda/ops.py", "@register_kernel(\"bitsandbytes::gemm_4bit\", \"cuda\")",
                           "A, B, shapeB, absmax, blocksize, quant_type, bias, absmax_8bit, absmax_code, absmax_offset", None),
    "CUDA_GEMM_IMPL": ("bitsandbytes/backends/cuda/ops.py", "def _gemm_4bit_kernel_impl(", "return out", None),
    "CUDA_FALLBACK": ("bitsandbytes/backends/cuda/ops.py", "def _dequant_linear_fallback(",
                      "return torch.nn.functional.linear(A, B_dq, bias)", None),
    "AUTOGRAD_MATMUL4BIT": ("bitsandbytes/autograd/_functions.py", "def matmul_4bit(",
                            "raise NotImplementedError(\"nested quantization with state2.blocksize != 256 is not supported\")",
                            None),
    "AUTOGRAD_MM4_FWD": ("bitsandbytes/autograd/_functions.py", "class MatMul4Bit(torch.autograd.Function):",
                         "raise NotImplementedError(\"nested quantization with state2.blocksize != 256 is not supported\")", None),
    "LINEAR4BIT_FWD": ("bitsandbytes/nn/modules.py", "inp_dtype = x.dtype",
                       "return bnb.matmul_4bit(x, self.weight, bias=bias, quant_state=quant_state).to(inp_dtype)", None),
    "PARAMS4BIT_CS_DEFAULT": ("bitsandbytes/nn/modules.py", "compress_statistics: bool = True,", None, None),
    "CEXT_LIBSELECT": ("bitsandbytes/cextension.py", "def get_cuda_bnb_library_path(cuda_specs: CUDASpecs) -> Path:",
                       "return available[selected]", None),
    # ---- CUDA kernels: quantize / dequantize
    "K_NF4_LUT": ("csrc/kernels.cu", "__device__ static float nf4_dequantization_lut[16] = {", "};", None),
    "K_DQNF4": ("csrc/kernels.cu", "__device__ unsigned char dQuantizeNF4(float x) {", "return 0b0000;", None),
    "K_DDEQNF4": ("csrc/kernels.cu", "__device__ __forceinline__ float dDequantizeNF4(unsigned char val)", None, None),
    "K_QSMALL": ("csrc/kernels.cu", "__global__ void kQuantizeBlockwiseSmall(",
                 "StoreChar(storec).Store(&(out[base_idx / 2]), qvals, (valid_items + 1) / 2);", None),
    "K_QSMALL_LOAD": ("csrc/kernels.cu", "LoadT(loadt).Load(&(A[base_idx]), vals, valid_items, (T)0.0f);", None,
                      "__global__ void kQuantizeBlockwiseSmall("),
    "K_QSMALL_ABSMAX": ("csrc/kernels.cu", "local_abs_max = -FLT_MAX;",
                        "local_abs_max = WarpReduce(warp_reduce[qb_id]).Reduce(local_abs_max, BNB_MAX_OP);",
                        "__global__ void kQuantizeBlockwiseSmall("),
    "K_QSMALL_RCP": ("csrc/kernels.cu", "smem_absmax_value[qb_id] = 1.0f / local_abs_max;",
                     "absmax[static_cast<int64_t>(blockIdx.x) * NUM_QB + qb_id] = local_abs_max;", None),
    "K_QSMALL_NF4": ("csrc/kernels.cu", "qvals[j] = dQuantizeNF4(((float)vals[2 * j]) * local_abs_max) << 4;",
                     "qvals[j] |= dQuantizeNF4(((float)vals[2 * j + 1]) * local_abs_max);",
                     "__global__ void kQuantizeBlockwiseSmall("),
    "K_QBW": ("csrc/kernels.cu", "__global__ void kQuantizeBlockwise(", "StoreChar(storec).Store(", None),
    "K_QBW_REDUCE": ("csrc/kernels.cu", "local_abs_max = BlockReduce(reduce).Reduce(local_abs_max, BNB_MAX_OP, valid_items);",
                     None, None),
    "K_QBW_RCP": ("csrc/kernels.cu", "smem_absmax_value[0] = 1.0f / local_abs_max;", "absmax[i / BLOCK_SIZE] = local_abs_max;", None),
    "K_DQUANT8": ("csrc/kernels.cu", "template <int STOCHASTIC> __device__ unsigned char dQuantize(float* smem_code, const float rand, float x) {",
                  "float dist_to_upper = fabsf(upper - x);", None),
    "K_DEQ": ("csrc/kernels.cu", "kDequantizeBlockwise(float* code, unsigned char* A, float* absmax, T* out, const int blocksize, const int64_t n) {",
              "StoreT(storet).Store(", None),
    "K_DEQ_IDX": ("csrc/kernels.cu", "__ldg(&absmax[min(base_idx + threadIdx.x * NUM_PER_TH, n_in - 1) >> (31 - __clz(blocksize))]);",
                  None, None),
    "K_DEQ_NF4": ("csrc/kernels.cu", "vals[j * 2] = dDequantizeNF4(qvals[j] >> 4) * local_abs_max;",
                  "vals[j * 2 + 1] = dDequantizeNF4(qvals[j] & 0x0F) * local_abs_max;", None),
    "K_DEQ_GEN8": ("csrc/kernels.cu", "vals[j] = __ldg(&code[qvals[j]]) * local_abs_max;", None, None),
    "OPS_Q_DISPATCH": ("csrc/ops.cu", "else if (blocksize == 64) {", "kQuantizeBlockwise<T, 64, 2, 0, DATA_TYPE><<<num_blocks, 32>>>", None),
    "OPS_Q_256": ("csrc/ops.cu", "kQuantizeBlockwise<T, 256, 2, 0, DATA_TYPE><<<num_blocks, 128>>>", None, None),
    "OPS_DEQ_DISPATCH": ("csrc/ops.cu", "<<<grid_blocks, 64, 0, stream>>>(code, A, absmax, out, blocksize / 2, n);", None, None),
    "COMMON_H_NF4": ("csrc/common.h", "NF4 = 2,", None, None),
    "COMPAT_MAXOP": ("csrc/compat_device.cuh", "#if defined(CCCL_VERSION) && CCCL_VERSION >= 2008002", "#define BNB_MAX_OP cub::Max()", None),
    # ---- fused GEMM
    "G4_COMMON_LUT": ("csrc/gemm_4bit_common.cuh", "static __device__ __constant__ float NF4_LUT_F32[16] = {", "};", None),
    "G4_MAKEVEC2": ("csrc/gemm_4bit_common.cuh", "template <typename T> __device__ __forceinline__ auto make_vec2(float a, float b) {",
                    "return __floats2half2_rn(a, b);", None),
    "G4_BCAST": ("csrc/gemm_4bit_common.cuh", "template <typename T> __device__ __forceinline__ auto broadcast_vec2(float x) {",
                 "return __float2half2_rn(x);", None),
    "G4_DISPATCH_SIMT": ("csrc/gemm_4bit.cu", "if (is_fp32 || M <= 3) {", "return;", None),
    "G4_USE_SIMT": ("csrc/gemm_4bit.cu", "const bool use_simt = (M == 4 && highbw_gddr) || undersubscribed || wide_n_simt || tall_k_simt ||",
                    "(K % 64 != 0); // MMA requirement", None),
    "G4_MMA_SELECT": ("csrc/gemm_4bit.cu", "if (!use_simt) {", "#endif // BNB_HAS_GEMM4BIT_SM75 || BNB_HAS_GEMM4BIT_SM80", None),
    "SIMT_CDNA_FLAGS": ("csrc/gemm_4bit_simt.cu", "#if IS_CDNA || IS_CDNA5", "#define BNB_SIMT_FP16_PACKED_ACCUM 0", None),
    "SIMT_WARPS": ("csrc/gemm_4bit_simt.cu", "static constexpr int WARPS_PER_BLOCK = 4;", None, None),
    "SIMT_HMUL2": ("csrc/gemm_4bit_simt.cu", "__device__ __forceinline__ half2 vec2_mul(half2 a, half2 b) { return __hmul2(a, b); }", None, None),
    "SIMT_HMUL2_BF16": ("csrc/gemm_4bit_simt.cu", "__device__ __forceinline__ bnb_bfloat162 vec2_mul(bnb_bfloat162 a, bnb_bfloat162 b) {",
                        "return __hmul2(a, b);", "half2 vec2_mul(half2 a, half2 b)"),
    "SIMT_REDUCE": ("csrc/gemm_4bit_simt.cu", "for (int offset = 16; offset > 0; offset >>= 1)",
                    "v += __shfl_down_sync(BNB_FULL_WARP_MASK, v, offset, 32);", None),
    "SIMT_NUMVAL": ("csrc/gemm_4bit_simt.cu", "constexpr int NUM_VAL = 32;", "constexpr int K_STRIDE = 32 * NUM_VAL;", None),
    "SIMT_LUT_CAST": ("csrc/gemm_4bit_simt.cu", "const T centroid = static_cast<T>(lut[lane_id]);", None, None),
    "SIMT_ACTIVE": ("csrc/gemm_4bit_simt.cu", "const bool lane_active = (inner_k < K);", None, None),
    "SIMT_SCALE": ("csrc/gemm_4bit_simt.cu", "const int blk_idx = warp_n * blk_per_row + (inner_k >> blocksize_log2);",
                   "scale_f = __ldg(&absmax[blk_idx]);", None),
    "SIMT_NESTED": ("csrc/gemm_4bit_simt.cu",
                    "scale_f = __ldg(&absmax_code[absmax_8bit[blk_idx]]) * __ldg(&absmax[blk_idx >> 8]) + absmax_offset_f;", None, None),
    "SIMT_LOADB": ("csrc/gemm_4bit_simt.cu", "const uint32_t* bptr = reinterpret_cast<const uint32_t*>(B + warp_n * (K / 2) + inner_k / 2);",
                   None, None),
    "SIMT_BCAST_SCALE": ("csrc/gemm_4bit_simt.cu", "scale_x2 = broadcast_vec2<T>(scale_f);", None, None),
    "SIMT_NIBBLE": ("csrc/gemm_4bit_simt.cu", "// hi nibble (>>4) = lower K index, lo nibble (&0xf) = higher K index.", None, None),
    "SIMT_WMUL": ("csrc/gemm_4bit_simt.cu", "b_chunk[j] = vec2_mul(vec2_from_u16bits<T>(hi, lo), scale_x2);", None, None),
    "SIMT_PRODUCT": ("csrc/gemm_4bit_simt.cu", "const float2 p = vec2_to_float2(vec2_mul(a_pairs[k], b_chunk[k]));",
                     "acc[m] += p.x + p.y;", None),
    "SIMT_LOADA": ("csrc/gemm_4bit_simt.cu", "const uint4 a_packed4 = *reinterpret_cast<const uint4*>(&A[m_global * K + a_k]);",
                   None, "#if __CUDA_ARCH__ >= 900"),
    "SIMT_EPILOGUE": ("csrc/gemm_4bit_simt.cu", "const float bias_f = bias ? static_cast<float>(bias[warp_n]) : 0.0f;",
                      "C[(base_m + m) * N + warp_n] = static_cast<T>(acc[m] + bias_f);", None),
    "SIMT_MBLOCK": ("csrc/gemm_4bit_simt.cu", "switch (min(M, 8)) {", "default: launch(std::integral_constant<int, 8>{}); break;", None),
    "SIMT_GRID": ("csrc/gemm_4bit_simt.cu", "int n_blocks = (N + WARPS_PER_BLOCK - 1) / WARPS_PER_BLOCK;", None, None),
    "SIMT_FP32_FMA": ("csrc/gemm_4bit_simt.cu", "__device__ __forceinline__ float simt_fma_f32(float acc, float a, float b) {",
                      "return acc + a * b;", None),
    "MMA_EPI": ("csrc/gemm_4bit_mma.cuh", "const float b0 = bias ? static_cast<float>(bias[n0]) : 0.0f;",
                "const uint32_t c01 = cvt_f32x2_to_packed<T>(accum[wm][wn].x[1] + b1, accum[wm][wn].x[0] + b0);", None),
    "MMA_CVT": ("csrc/gemm_4bit_mma.cuh", "asm(\"cvt.rn.bf16x2.f32 %0, %1, %2;\" : \"=r\"(result) : \"f\"(hi), \"f\"(lo));",
                "const half2 h2 = __floats2half2_rn(lo, hi);", None),
    "MMA_FRAGC": ("csrc/gemm_4bit_mma.cuh", "struct FragC {", "float x[4];", None),
    "SM80_MMA": ("csrc/gemm_4bit_sm80.cu", "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32", None, None),
    "SM80_DEQ": ("csrc/gemm_4bit_sm80.cu", "// LUT in fp32: centroid * scale in fp32 avoids double rounding to output dtype.",
                 "const auto dq = make_vec2<T>(hi * scale_f, lo * scale_f);", None),
    "SM80_KITERS": ("csrc/gemm_4bit_sm80.cu", "const int k_iters = K / K_CHUNK;", None, None),
    "SM80_TILES": ("csrc/gemm_4bit_sm80.cu", "if      (mt ==  32 && nt ==  64) LAUNCH_SM80( 32,  64,  64);",
                   "else if (mt ==  64 && nt ==  64) LAUNCH_SM80( 64,  64, 128);", None),
    "SM75_MMA": ("csrc/gemm_4bit_sm75.cu", "\"mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 \"", None, None),
    "SM75_DEQ": ("csrc/gemm_4bit_sm75.cu", "const auto dq = make_vec2<half>(hi * scale_f, lo * scale_f);", None, None),
    "SM75_KITERS": ("csrc/gemm_4bit_sm75.cu", "const int k_iters = K / K_CHUNK;", None, None),
    # ---- build
    "PY_VERSION": ("bitsandbytes/__init__.py", "__version__ = \"0.51.0\"", None, None),
    "CMAKE_RELEASE": ("CMakeLists.txt", "set(CMAKE_BUILD_TYPE Release)", None, None),
    "CMAKE_FASTMATH": ("CMakeLists.txt", "string(APPEND CMAKE_CUDA_FLAGS \" --use_fast_math\")", None, None),
    "CMAKE_COMPRESS": ("CMakeLists.txt", "string(APPEND CMAKE_CUDA_FLAGS \" --compress-mode=size\")", None, None),
    "CMAKE_ARCHS": ("CMakeLists.txt", "list(TRANSFORM COMPUTE_CAPABILITY APPEND \"-real\" OUTPUT_VARIABLE CMAKE_CUDA_ARCHITECTURES)",
                    "list(APPEND CMAKE_CUDA_ARCHITECTURES ${_LATEST_CAPABILITY})", None),
    "CMAKE_GEMM_DEFS": ("CMakeLists.txt", "add_compile_definitions(BNB_HAS_GEMM4BIT_SM75)", "add_compile_definitions(BNB_HAS_GEMM4BIT_SM80)", None),
    "CI_MATRIX": ("/.github/workflows/python-package.yml".lstrip("/"),
                  "[\"11.8.0\", \"12.4.1\", \"12.6.3\", \"12.8.1\", \"13.0.3\", \"13.2.1\", \"13.4.3\", \"13.5.0\"]", None, None),
    "CI_CAPS": (".github/scripts/build-cuda.sh", "build_capability=\"60;70;75;80;86;89;90\"",
                "[[ \"${CUDA_VERSION}\" == 13.*.* ]] && build_capability=\"75;80;86;89;90;100;120\"", "# By default, target Pascal through Hopper."),
    "CI_IMAGE": (".github/scripts/build-cuda.sh", "image=\"nvidia/cuda:${CUDA_VERSION}-devel-rockylinux8\"",
                 "&& cmake --build . --config Release --parallel\"", None),
}

SPECS = {
    "NVCC_FASTMATH": "NVIDIA CUDA Compiler Driver NVCC manual, option --use_fast_math (implies --ftz=true "
                     "--prec-div=false --prec-sqrt=false --fmad=true): "
                     "https://docs.nvidia.com/cuda/cuda-compiler-driver-nvcc/index.html#use-fast-math-use-fast-math",
    "PTX_RCP_APPROX": "PTX ISA, rcp.approx.ftz.f32: fast approximate reciprocal, max 1 ulp error, subnormal "
                      "inputs/results flushed: https://docs.nvidia.com/cuda/parallel-thread-execution/index.html"
                      "#floating-point-instructions-rcp",
    "PTX_F16_ARITH": "PTX ISA, mul/fma .rn .f16x2/.bf16x2: IEEE round-to-nearest-even, subnormals supported: "
                     "https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#half-precision-floating-point-instructions",
    "PTX_CVT": "PTX ISA, cvt.rn.f16.f32 / cvt.rn.bf16x2.f32: round-to-nearest-even, overflow to +-Inf: "
               "https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#data-movement-and-conversion-instructions-cvt",
    "PTX_MMA": "PTX ISA, mma.sync.aligned.m16n8k{8,16} .f32 accumulate: the order and intermediate precision of the "
               "internal multiply-add tree are not specified: "
               "https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#warp-level-matrix-instructions-mma",
    "PTX_SHFL": "PTX ISA / CUDA C++ guide, __shfl_down_sync: lanes whose source lane is out of range keep their own value: "
                "https://docs.nvidia.com/cuda/cuda-c-programming-guide/index.html#warp-shuffle-functions",
    "CUDA_FMAX": "CUDA Math API fmaxf: if one argument is NaN the other is returned: "
                 "https://docs.nvidia.com/cuda/cuda-math-api/index.html",
    "TORCH_LINEAR_CUBLAS": "PyTorch torch.nn.functional.linear on CUDA dispatches to cuBLAS/cuBLASLt (closed source); "
                           "fp16 reduced-precision reductions governed by "
                           "torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction: "
                           "https://pytorch.org/docs/stable/notes/numerical_accuracy.html",
}

# Pending direct GPU tests (defined in gpu_contract_tests.py)
GPU_TESTS = {
    "GT-ENV": "record torch/CUDA runtime, loaded libbitsandbytes_cuda*.so + sha256, device name/cc/SMs, driver",
    "GT-Q4": "quantize_4bit(nf4, bs64) fp16/bf16/fp32 on B00 + NF4 boundary + special-value vectors: packed bytes and "
             "absmax bitwise vs reference with the hardware reciprocal (rcp.approx.ftz.f32 via Triton inline PTX); "
             "RN-model mismatches confined to the computed ambiguity set",
    "GT-RCP": "rcp.approx.ftz.f32 vs correctly rounded 1/x on all observed absmax values (characterises MUFU.RCP)",
    "GT-DQ4": "dequantize_4bit fp16/bf16/fp32 bitwise vs reference (FMUL.FTZ then RN cast)",
    "GT-NEST": "compress_statistics=True: absmax_8bit, state2.absmax bitwise; unfused (+offset) vs fused (FFMA) scale",
    "GT-SIMT": "gemm_4bit / Linear4bit forward M=1,2,3 fp16 (and bf16 where available), with/without bias and nested "
               "absmax: output bitwise vs gemm_simt emulation",
    "GT-PATH": "M in {4,16,64,256,2048}: record dispatched path (heuristic), compare to fp64 tolerance reference; "
               "report bitwise agreement with the dequantize+fp32 reference",
    "GT-SPECIAL": "NaN/Inf/zero/subnormal blocks through quantize -> dequantize -> gemm (non-finite policy)",
}


def N(field_value, *ev):
    return {"value": field_value, "ev": list(ev)}


NF4_LUT_VALUES = [-1.0, -0.6961928009986877, -0.5250730514526367, -0.39491748809814453, -0.28444138169288635,
                  -0.18477343022823334, -0.09105003625154495, 0.0, 0.07958029955625534, 0.16093020141124725,
                  0.24611230194568634, 0.33791524171829224, 0.44070982933044434, 0.5626170039176941,
                  0.7229568362236023, 1.0]

THRESHOLD_NOTE = ("decision = number of fp32 thresholds T_i with x > T_i (dQuantizeNF4 BST, strict '>'); "
                  "x == T_i -> code i (lower index). T_i are the fp32 roundings of the decimal literals "
                  "(sass:SASS_Q4_THRESH matches all 15). 11/15 T_i equal RN(exact midpoint) or lie below it; "
                  "T1, T3, T4, T8 lie 1/2 ulp ABOVE the exact midpoint of their LUT neighbours, so for x exactly "
                  "== those T_i the kernel returns the lower code although the upper code is nearer: the rule is "
                  "a threshold table, not exact nearest-codebook (cpu:test_threshold_vs_midpoint).")


def primary():
    """bnb 0.51.0, CUDA, NF4, blocksize 64, compress_statistics=False, T = fp16 activations, fused SIMT GEMM
    (M <= 3; Linear4bit inference decode path). Fields map to the B00 schema."""
    return {
        "backend": {
            "name": N("bitsandbytes CUDA backend (libbitsandbytes_cuda<ver>.so): quantize_4bit / dequantize_4bit / "
                      "gemm_4bit (Linear4bit.forward -> matmul_4bit)", "src:LINEAR4BIT_FWD", "src:AUTOGRAD_MATMUL4BIT",
                      "src:CUDA_GEMM_DISPATCH", "src:CEXT_LIBSELECT"),
            "version": N(PINNED_TAG, "src:PY_QUANTIZE_4BIT", "cpu:test_pinned_clone_is_tag"),
            "source_commit": N(PINNED_COMMIT, "src:PY_VERSION", "cpu:test_pinned_clone_is_tag"),
            "kernel_symbol": N("quantize: kQuantizeBlockwiseSmall<half,64,NF4> (cquantize_blockwise_fp16_nf4); "
                               "matmul: gemm_4bit_simt<half,M_BLOCK=M> via cgemm_4bit_fp16 (M<=3); "
                               "dequantize: kDequantizeBlockwise<half,512,64,8,NF4>",
                               "src:OPS_Q_DISPATCH", "src:K_QSMALL", "src:G4_DISPATCH_SIMT", "src:SIMT_MBLOCK",
                               "src:K_DEQ", "src:OPS_DEQ_DISPATCH", "sass:SASS_ARCH_LIST"),
            "build_flags": N(["CMAKE_BUILD_TYPE=Release", "--use_fast_math (=> -ftz=true -prec-div=false -prec-sqrt=false -fmad=true)",
                              "--compress-mode=size (CUDA >= 13.0)", "-DCOMPUTE_CAPABILITY per CI: cuda118-126: 60;70;75;80;86;89;90, "
                              "cuda128: 70;75;80;86;89;90;100;120, cuda13x: 75;80;86;89;90;100;120 (x86-64)",
                              "archs '-real' (SASS) except the highest", "BNB_HAS_GEMM4BIT_SM75", "BNB_HAS_GEMM4BIT_SM80"],
                             "src:CMAKE_RELEASE", "src:CMAKE_FASTMATH", "src:CMAKE_COMPRESS", "src:CMAKE_ARCHS",
                             "src:CMAKE_GEMM_DEFS", "src:CI_CAPS", "spec:NVCC_FASTMATH", "sass:SASS_ARCH_LIST",
                             "sass:SASS_Q4_FTZ"),
            "compiler": N("nvcc from nvidia/cuda:<CI matrix version>-devel-rockylinux8 + gcc-toolset-11 (GCC 11.2.1); "
                          "CI matrix 11.8.0,12.4.1,12.6.3,12.8.1,13.0.3,13.2.1,13.4.3,13.5.0; embedded strings confirm "
                          "'release 12.8, V12.8.93' in cuda128 and GCC 11.2.1 in all libs (others compressed)",
                          "src:CI_MATRIX", "src:CI_IMAGE", "sass:SASS_COMPILER_STRINGS"),
            "device_arch": N("sm_75 (T4) and sm_120 (RTX PRO 6000) cubins present in cuda128+ libs; inspected SASS for "
                             "both", "sass:SASS_ARCH_LIST", "src:CI_CAPS"),
            "min_device_arch": N("sm_75 for the cuda13x libs; sm_70 cuda128; sm_60 cuda118-126 (SIMT kernel any arch)",
                                 "sass:SASS_ARCH_LIST", "src:CI_CAPS"),
            "native_available_on_target": N(False, "env:torch.cuda.is_available() is False on the B01 target (CPU-only "
                                            "container); bitsandbytes CUDA kernels were not executed",
                                            "cpu:test_target_has_no_cuda", "test:GT-ENV"),
        },
        "weight_code": {
            "bits": N(4, "src:CUDA_Q4_SHAPES", "src:K_QSMALL_NF4"),
            "signedness": N("UNSIGNED", "src:K_DQNF4", "src:K_DDEQNF4"),
            "storage_encoding": N("CODEBOOK_INDEX", "src:K_DDEQNF4", "src:K_NF4_LUT"),
            "value_kind": N("CODEBOOK", "src:K_NF4_LUT", "src:G4_COMMON_LUT"),
            "qmin": N(0, "src:K_DQNF4"),
            "qmax": N(15, "src:K_DQNF4"),
            "restricted_symmetric_range": N(False, "src:K_NF4_LUT", "inferred:8 negative, zero and 7 positive levels; "
                                            "both -1 and +1 present"),
            "codebook": N(NF4_LUT_VALUES, "src:K_NF4_LUT", "src:G4_COMMON_LUT", "src:PY_GET4BIT_NF4",
                          "cpu:test_lut_literals_match_all_sources", "test:GT-DQ4"),
            "codebook_dtype": N("FP32", "src:K_NF4_LUT", "src:G4_COMMON_LUT"),
            "minifloat": N("UNKNOWN", "na:value_kind is CODEBOOK (LUT index), not a minifloat", "src:K_DDEQNF4"),
        },
        "code_rounding": {
            "rule": N("IMPLEMENTATION_DEFINED", "src:K_DQNF4", "sass:SASS_Q4_THRESH", "cpu:test_threshold_vs_midpoint",
                      "cpu:test_tree_equals_threshold_count", "test:GT-Q4", "inferred:" + THRESHOLD_NOTE),
            "quotient_computation": N("FP32_MUL_RECIP", "src:K_QSMALL_RCP", "src:K_QSMALL_NF4", "sass:SASS_Q4_RCP",
                                      "spec:PTX_RCP_APPROX", "spec:NVCC_FASTMATH", "test:GT-RCP",
                                      "inferred:r = 1.0f/absmax compiles (prec-div=false) to a single MUFU.RCP "
                                      "(rcp.approx.ftz.f32, <=1 ulp, NOT correctly rounded); v = FMUL.FTZ(x, r). Exact "
                                      "MUFU.RCP bits are hardware-defined: reference offers RN model + hardware-oracle "
                                      "mode + ambiguity set"),
            "zero_point_added": N("NOT_APPLICABLE", "src:K_QSMALL_NF4"),
            "stochastic": N("UNKNOWN", "na:kQuantizeBlockwiseSmall has no stochastic variant for NF4", "src:K_QSMALL"),
            "codebook_tie_break": N("LOW_INDEX", "src:K_DQNF4", "sass:SASS_Q4_THRESH", "cpu:test_tie_goes_low",
                                    "test:GT-Q4"),
            "quantization_is_offline": N(False, "src:CUDA_Q4", "src:PY_QUANTIZE_4BIT",
                                         "inferred:codes are produced by the native kQuantizeBlockwiseSmall kernel at "
                                         "weight load (Params4bit -> quantize_4bit) or loaded from a checkpoint made by "
                                         "it; the quantizer is part of this contract"),
        },
        "code_clamp": {
            "behaviour": N("SATURATE", "src:K_DQNF4", "inferred:the threshold tree maps every x > T14 to 15 and every "
                           "x <= T0 to 0 (no wrap); |x*r| <= ~1 by construction; NaN -> 0 (see nonfinite_policy)",
                           "cpu:test_special_blocks_model", "test:GT-SPECIAL"),
            "clamp_before_or_after_zero_point": N("NOT_APPLICABLE", "src:K_DQNF4",
                                                  "na:NF4 has no zero point (code index -> LUT value * absmax)"),
        },
        "scale": {
            "dtype": N("FP32", "src:CUDA_Q4", "src:K_QSMALL_RCP"),
            "rounding_to_dtype": N("NOT_APPLICABLE", "src:K_QSMALL_ABSMAX", "inferred:absmax is max|x| of fp32-converted "
                                   "inputs (exact; fp16/bf16->fp32 exact), stored without rounding"),
            "overflow": N("INF", "src:K_QSMALL_ABSMAX", "inferred:an Inf input gives absmax = +Inf, r = 0", "test:GT-SPECIAL"),
            "underflow": N("FLUSH_TO_ZERO", "src:CMAKE_FASTMATH", "sass:SASS_Q4_FTZ", "spec:NVCC_FASTMATH",
                           "cpu:test_absmax_model", "test:GT-SPECIAL"),
            "computation": N({"statistic": "ABSMAX", "divisor": 1, "computed_in_dtype": "FP32",
                              "expression": "absmax_b = maxNaNignoring_{i in block, incl. zero padding of a partial "
                                            "last block} FTZ(|fp32(x_i)|) (all-NaN full block -> -FLT_MAX); "
                                            "r_b = MUFU.RCP(absmax_b); v_i = FMUL.FTZ(fp32(x_i), r_b)"},
                             "src:K_QSMALL_ABSMAX", "src:K_QSMALL_LOAD", "src:K_QSMALL_RCP", "src:COMPAT_MAXOP",
                             "spec:CUDA_FMAX", "sass:SASS_Q4_FTZ", "cpu:test_absmax_model", "test:GT-Q4"),
            "zero_scale_policy": N("IEEE", "src:K_QSMALL_RCP", "inferred:absmax 0 -> r = +Inf -> 0*Inf = NaN -> code 0b0000 "
                                   "for every element; dequant gives -1.0*0 = -0.0", "cpu:test_special_blocks_model",
                                   "test:GT-SPECIAL"),
            "epsilon": N("UNKNOWN", "na:no epsilon clamp in the CUDA kernel (the default/CPU backend clamps at 1e-38)",
                         "src:K_QSMALL_RCP"),
            "hierarchy": N([{"level": 0, "dtype": "FP32", "group_size": 64, "quantized_by": "none (compress_statistics=False)"}],
                           "src:PY_Q4_NESTED", "src:PY_QUANTIZE_4BIT"),
            "granularity": N("PER_GROUP", "src:CUDA_Q4_SHAPES", "src:K_QSMALL"),
        },
        "zero_point": {
            "kind": N("NONE", "src:K_DDEQNF4", "src:K_DEQ_NF4"),
            "dtype": N("UNKNOWN", "na:no zero-point", "src:K_DEQ_NF4"),
            "bits": N("UNKNOWN", "na:no zero-point", "src:K_DEQ_NF4"),
            "rounding": N("UNKNOWN", "na:no zero-point", "src:K_DEQ_NF4"),
            "range": N("UNKNOWN", "na:no zero-point", "src:K_DEQ_NF4"),
            "packed_like_codes": N("UNKNOWN", "na:no zero-point", "src:K_DEQ_NF4"),
        },
        "dequant": {
            "formula": N("codebook[q]*s", "src:SIMT_WMUL", "src:K_DEQ_NF4"),
            "operation_order": N(["lut_f16 = cvt.rn.f16(lut_f32[q]) (once per lane)",
                                  "scale_f16 = cvt.rn.f16(absmax_f32[block])",
                                  "w_f16 = mul.rn.f16(lut_f16, scale_f16) (HMUL2)",
                                  "p_f16 = mul.rn.f16(a_f16, w_f16) (HMUL2 / HFMA2 with -0 addend)",
                                  "p_f32 = cvt.f32.f16(p_f16) (exact)",
                                  "pair = add.ftz.f32(p[2i], p[2i+1]); acc = add.ftz.f32(acc, pair)"],
                                 "src:SIMT_LUT_CAST", "src:SIMT_BCAST_SCALE", "src:G4_BCAST", "src:SIMT_HMUL2",
                                 "src:SIMT_WMUL", "src:SIMT_PRODUCT", "sass:SASS_SIMT_F16", "spec:PTX_F16_ARITH",
                                 "spec:PTX_CVT", "cpu:test_simt_vector_equals_scalar", "test:GT-SIMT"),
            "compute_dtype": N("FP16", "src:SIMT_WMUL", "src:SIMT_PRODUCT", "sass:SASS_SIMT_F16"),
            "fused_multiply_add": N("NO", "src:SIMT_PRODUCT", "sass:SASS_SIMT_F16",
                                    "inferred:HFMA2 appears only as a*b + (-0) (== mul) or as a constant move; FFMA "
                                    "appears only in the nested-absmax scale"),
            "output_dtype": N("FP16", "src:SIMT_EPILOGUE"),
            "location": N("REGISTER_BEFORE_MMA", "src:SIMT_WMUL", "inferred:SIMT kernel (no MMA): weights are dequantised "
                          "in registers and multiplied by activations immediately"),
        },
        "activation_quantization": {
            "enabled": N(False, "src:SIMT_PRODUCT", "src:LINEAR4BIT_FWD"),
            "bits": N("UNKNOWN", "na:activations stay fp16", "src:LINEAR4BIT_FWD"),
            "signedness": N("UNKNOWN", "na:activations not quantized", "src:LINEAR4BIT_FWD"),
            "granularity": N("NONE", "src:LINEAR4BIT_FWD"),
            "dynamic": N("UNKNOWN", "na:activations not quantized", "src:LINEAR4BIT_FWD"),
            "scale_dtype": N("UNKNOWN", "na:activations not quantized", "src:LINEAR4BIT_FWD"),
            "rounding": N("UNKNOWN", "na:activations not quantized; x is cast to compute_dtype by torch (RN)",
                          "src:LINEAR4BIT_FWD"),
            "clamp": N("UNKNOWN", "na:activations not quantized", "src:LINEAR4BIT_FWD"),
        },
        "accumulation": {
            "product_dtype": N("FP16", "src:SIMT_PRODUCT", "src:SIMT_HMUL2", "sass:SASS_SIMT_F16", "spec:PTX_F16_ARITH",
                               "test:GT-SIMT"),
            "accumulator_dtype": N("FP32", "src:SIMT_PRODUCT", "sass:SASS_SIMT_F16"),
            "accumulator_bits": N(32, "src:SIMT_PRODUCT", "sass:SASS_SIMT_F16", "cpu:test_simt_vector_equals_scalar",
                                  "test:GT-SIMT"),
            "overflow": N("NOT_APPLICABLE", "inferred:float accumulation: fp16 product overflow -> +-Inf (RN), fp32 "
                          "sums overflow to Inf; no integer wrap/saturation", "spec:PTX_F16_ARITH", "src:SIMT_PRODUCT",
                          "test:GT-SPECIAL"),
            "reduction_order": N("TREE", "src:SIMT_NUMVAL", "src:SIMT_ACTIVE", "src:SIMT_REDUCE", "src:SIMT_PRODUCT",
                                 "spec:PTX_SHFL", "cpu:test_simt_vector_equals_scalar", "test:GT-SIMT",
                                 "inferred:lane l (0..31) owns K range [g*1024+32l, +32) for outer steps g; inside it "
                                 "acc_l = acc_l + (p[2i] + p[2i+1]) for i = 0..15 in order; then lane0 = shfl_down tree "
                                 "over offsets 16,8,4,2,1; fully deterministic (no atomics, no split across CTAs)"),
            "split_k": N(32, "src:SIMT_NUMVAL", "src:SIMT_REDUCE", "sass:SASS_SIMT_F16",
                         "cpu:test_simt_vector_equals_scalar", "test:GT-SIMT",
                         "inferred:intra-warp split: 32 lane partials; no cross-CTA split-K"),
            "partial_sum_dtype": N("FP32", "src:SIMT_REDUCE", "sass:SASS_SIMT_F16"),
            "scale_application_point": N("BEFORE_MMA", "src:SIMT_WMUL", "sass:SASS_SIMT_F16",
                                         "cpu:test_simt_close_to_fp64_and_products_rounded", "test:GT-SIMT",
                                         "inferred:scale folded into each fp16 weight before the product"),
        },
        "epilogue": {
            "steps": N(["ADD_BIAS", "CAST_OUTPUT", "OTHER"], "src:SIMT_EPILOGUE", "src:LINEAR4BIT_FWD",
                       "inferred:out_T = cvt.rn(acc_f32 + float(bias_T)) (bias_f = +0.0 when absent); OTHER = "
                       "Linear4bit's .to(inp_dtype) (torch cast, outside the kernel)"),
            "activation_fn": N("none", "src:SIMT_EPILOGUE"),
            "bias_dtype": N("FP16", "src:LINEAR4BIT_FWD", "src:SIMT_EPILOGUE",
                            "inferred:Linear4bit casts bias to x.dtype/compute_dtype, kernel widens it to fp32"),
            "output_dtype": N("FP16", "src:SIMT_EPILOGUE", "src:CUDA_GEMM_IMPL"),
            "output_cast_rounding": N("RNE", "src:SIMT_EPILOGUE", "spec:PTX_CVT", "sass:SASS_SIMT_F16"),
            "output_saturation": N("INF", "src:SIMT_EPILOGUE", "sass:SASS_SIMT_F16", "spec:PTX_CVT", "test:GT-SPECIAL",
                                   "inferred:output = static_cast<T>(acc + bias) is a plain cvt.rn (F2F/F2FP RN, no .sat): "
                                   "|acc| > fp16 max rounds to +-Inf"),
        },
        "packing": {
            "mode": N("CONTAINER", "src:K_QSMALL_NF4", "src:CUDA_Q4_SHAPES"),
            "container_bits": N(8, "src:K_QSMALL_NF4", "src:CUDA_Q4_SHAPES"),
            "elements_per_container": N(2, "src:K_QSMALL_NF4"),
            "bit_order": N("MSB_FIRST", "src:K_QSMALL_NF4", "src:SIMT_NIBBLE", "src:K_DEQ_NF4",
                           "cpu:test_packing_high_nibble_first", "test:GT-Q4"),
            "endianness": N("NOT_APPLICABLE", "src:CUDA_Q4_SHAPES", "inferred:byte containers"),
            "permutation": N("IDENTITY", "src:K_QSMALL_NF4", "src:SIMT_LOADB"),
            "permutation_scope": N("none: byte j of the flat [(N*K+1)//2, 1] tensor holds flat elements 2j (bits 7..4) "
                                   "and 2j+1 (bits 3..0) of the row-major [N, K] weight; quant_storage only reinterprets "
                                   "the bytes; matmul_4bit views B as [-1, 1]", "src:CUDA_Q4_SHAPES",
                                   "src:AUTOGRAD_MATMUL4BIT", "src:SIMT_LOADB"),
            "axis_order": N("N_MAJOR_K_CONTIGUOUS", "src:SIMT_LOADB", "src:AUTOGRAD_MATMUL4BIT"),
        },
        "grouping": {
            "group_size": N(64, "src:PY_QUANTIZE_4BIT", "src:OPS_Q_DISPATCH"),
            "group_axis": N("K", "src:SIMT_SCALE", "inferred:blocks run over the FLATTENED [N,K] tensor; they coincide "
                            "with per-row K groups only when K % 64 == 0 (required by the fused path)"),
            "groups_may_straddle_containers": N(False, "src:K_QSMALL_NF4", "inferred:64 is even"),
        },
        "padding": {
            "rule": N("NO_PADDING_REQUIRE_DIVISIBLE", "src:CUDA_GEMM_DISPATCH",
                      "inferred:fused kernel requires K % blocksize == 0 (else dequant+F.linear fallback with a "
                      "warning); quantization itself pads nothing: the last flat block is shorter"),
            "k_multiple": N(64, "src:CUDA_GEMM_DISPATCH"),
            "n_multiple": N(1, "src:SIMT_GRID", "src:SIMT_ACTIVE"),
            "pad_code": N(7, "src:K_QSMALL_LOAD", "src:K_QSMALL_NF4", "cpu:test_odd_tail_padding_code",
                          "inferred:for an odd element count the last low nibble encodes the zero-padded element: "
                          "code(0*r) = 0b0111, or 0b0000 if the block absmax is 0 (0*Inf = NaN)"),
            "pad_scale": N("UNKNOWN", "na:no padded groups exist (partial last block has its own absmax)", "src:CUDA_Q4_SHAPES"),
            "scale_count_rule": N("CEIL_K_OVER_G", "src:CUDA_Q4_SHAPES",
                                  "inferred:absmax count = ceil(N*K/64) over the flat tensor"),
        },
        "tiling": {
            "tile_m": N(3, "src:SIMT_MBLOCK", "inferred:M_BLOCK = min(M, 8) rows per CTA, i.e. M (<= 3) on this path; "
                        "3 is the largest value on this path"),
            "tile_n": N(4, "src:SIMT_WARPS", "src:SIMT_GRID"),
            "tile_k": N(1024, "src:SIMT_NUMVAL"),
            "min_k": N(64, "src:CUDA_GEMM_DISPATCH"),
            "min_n": N(1, "src:SIMT_GRID"),
            "shape_constraints": N(["M <= 3 (C dispatch: SIMT), M = A.numel() // K", "K % blocksize == 0",
                                    "N*K < 2^32, M*K < 2^31, M*N < 2^31", "quant_state.shape == [N, K]",
                                    "not nested, or nested with state2.blocksize == 256"],
                                   "src:G4_DISPATCH_SIMT", "src:CUDA_GEMM_DISPATCH", "src:CUDA_GEMM_LIMITS",
                                   "src:CUDA_GEMM_FLOOR", "src:AUTOGRAD_MATMUL4BIT"),
        },
        "alignment": {
            "base_pointer_bytes": N(16, "src:SIMT_LOADB", "src:SIMT_LOADA", "inferred:128-bit vector loads of B and A"),
            "row_stride_bytes": N(16, "src:SIMT_LOADB", "src:SIMT_LOADA", "inferred:B row = K/2 bytes, A row = 2K bytes; "
                                  "K % 64 == 0 makes both multiples of 16"),
            "scale_alignment_bytes": N(4, "src:SIMT_SCALE"),
        },
        "metadata_layout": {
            "scale_tensor_shape": N("[ceil(N*K/64)] fp32 (flat)", "src:CUDA_Q4_SHAPES"),
            "scale_order": N("ROW_MAJOR_N_BY_GROUPS", "src:SIMT_SCALE"),
            "zero_point_shape": N("none", "src:K_DEQ_NF4"),
            "block_struct": N("UNKNOWN", "na:codes and scales are separate tensors (QuantState), not self-contained "
                              "block structs", "src:PY_QUANTSTATE_DICT"),
            "block_bytes": N("UNKNOWN", "na:no block struct", "src:PY_QUANTSTATE_DICT"),
        },
        "nonfinite_policy": {
            "nan_weight": N("UB", "src:K_DQNF4", "src:K_QSMALL_ABSMAX", "cpu:test_special_blocks_model", "test:GT-SPECIAL",
                            "inferred:not undefined in practice: NaN is ignored by the absmax max (fmaxf) and encodes "
                            "deterministically to 0b0000 (all '>' false) = -1.0*absmax; the schema has no value for "
                            "'encode as a fixed code'"),
            "inf_weight": N("UB", "src:K_QSMALL_RCP", "cpu:test_special_blocks_model", "test:GT-SPECIAL",
                            "inferred:not undefined in practice: absmax = Inf, r = 0, Inf*0 = NaN -> code 0 (dequant "
                            "-1*Inf = -Inf, i.e. +Inf flips sign); other elements of the block x*0 = 0 -> code 7 "
                            "(dequant 0*Inf = NaN)"),
            "nan_activation": N("PROPAGATE", "spec:PTX_F16_ARITH", "src:SIMT_PRODUCT", "test:GT-SPECIAL"),
        },
    }


def nested_variant(c):
    """compress_statistics=True (bnb Linear4bit default; transformers BitsAndBytesConfig default is False)."""
    c = copy.deepcopy(c)
    c["scale"]["hierarchy"] = N(
        [{"level": 0, "dtype": "UINT8", "group_size": 64, "quantized_by": "8-bit blockwise dynamic code (create_dynamic_map, "
          "signed), absmax - offset, blocksize 256, dQuantize midpoint search"},
         {"level": 1, "dtype": "FP32", "group_size": 256, "quantized_by": "none (state2.absmax) + scalar fp32 offset = "
          "mean(absmax) (torch reduction)"}],
        "src:PY_Q4_NESTED", "src:PY_Q4_OFFSET", "src:PY_Q4_NESTED_BS", "src:PY_QBW_DYNAMIC", "src:PY_DYNAMIC_MAP",
        "src:OPS_Q_256", "src:K_QBW", "src:K_QBW_REDUCE", "src:K_QBW_RCP", "src:K_DQUANT8", "sass:SASS_Q8",
        "cpu:test_dynamic_map_matches_bnb", "test:GT-NEST")
    c["scale"]["dtype"] = N("UINT8", "src:PY_Q4_NESTED", "src:SIMT_NESTED")
    c["scale"]["computation"] = N(
        {"statistic": "ABSMAX", "divisor": 1, "computed_in_dtype": "FP32",
         "expression": "fused kernels: s_b = FFMA.FTZ(code8[q8_b], absmax2[b >> 8], offset) (one rounding); "
                       "dequantize_4bit / fallback: s_b = fp32(FMUL.FTZ(code8[q8_b], absmax2[b // 256])) + offset "
                       "(two roundings) -- the two paths can differ in the last bit"},
        "src:SIMT_NESTED", "src:CUDA_FALLBACK", "src:PY_DEQ4_NESTED", "src:K_DEQ_GEN8", "sass:SASS_SIMT_F16",
        "cpu:test_nested_fused_vs_unfused", "test:GT-NEST")
    c["dequant"]["operation_order"] = N(
        ["s_f32 = FFMA.FTZ(code8[q8], absmax2[b>>8], offset)"] + c["dequant"]["operation_order"]["value"][1:],
        *c["dequant"]["operation_order"]["ev"], "src:SIMT_NESTED")
    c["metadata_layout"]["scale_tensor_shape"] = N("absmax: [ceil(N*K/64)] uint8; state2.absmax: [ceil(N*K/64/256)] fp32; "
                                                   "offset: fp32 scalar; state2.code: [256] fp32",
                                                   "src:PY_Q4_NESTED", "src:PY_QUANTSTATE_DICT")
    return c


def bf16_variant(c):
    c = copy.deepcopy(c)
    c["dequant"]["operation_order"] = N(
        ["lut_bf16 = cvt.rn.bf16(lut_f32)", "scale_bf16 = cvt.rn.bf16(absmax)", "w = mul.rn.bf16(lut, scale)",
         "p = mul.rn.bf16(a, w)", "p_f32 exact", "pair/acc add.ftz.f32",
         "sm75 (no bf16 HW): products emulated as FMUL.FTZ in fp32 + RN to bf16 (subnormal bf16 flushed)"],
        "src:SIMT_HMUL2_BF16", "src:SIMT_WMUL", "src:SIMT_PRODUCT", "sass:SASS_SIMT_BF16", "spec:PTX_F16_ARITH", "test:GT-SIMT")
    for sec, f in (("dequant", "compute_dtype"), ("dequant", "output_dtype"), ("accumulation", "product_dtype"),
                   ("epilogue", "bias_dtype"), ("epilogue", "output_dtype")):
        c[sec][f] = N("BF16", *c[sec][f]["ev"], "sass:SASS_SIMT_BF16")
    c["backend"]["kernel_symbol"] = N("kQuantizeBlockwiseSmall<__nv_bfloat16,64,NF4>; gemm_4bit_simt<__nv_bfloat16,M>; "
                                      "kDequantizeBlockwise<__nv_bfloat16,512,64,8,NF4>", "src:G4_DISPATCH_SIMT", "sass:SASS_SIMT_BF16")
    return c


def mma_variant(c, sm):
    """gemm_4bit_sm80_m16n8k16 (sm80+, fp16/bf16) / gemm_4bit_sm75_m16n8k8 (sm75, fp16): selected by heuristics for M >= 4."""
    c = copy.deepcopy(c)
    mma = "SM80" if sm == 80 else "SM75"
    c["backend"]["kernel_symbol"] = N(f"gemm_4bit_{'sm80_m16n8k16' if sm == 80 else 'sm75_m16n8k8'}<T, MT, NT{', KC' if sm == 80 else ''}>",
                                      "src:G4_MMA_SELECT", f"src:{mma}_MMA")
    c["dequant"]["operation_order"] = N(["w_T = cvt.rn(FMUL.FTZ(lut_f32[q], scale_f32)) (one rounding, to shared memory)",
                                         f"mma.sync {'m16n8k16' if sm == 80 else 'm16n8k8'} T x T -> f32 accumulate"],
                                        f"src:{mma}_DEQ", "src:G4_MAKEVEC2", f"src:{mma}_MMA", "spec:PTX_MMA", "test:GT-PATH")
    c["dequant"]["location"] = N("SHARED_MEMORY", f"src:{mma}_DEQ")
    c["dequant"]["fused_multiply_add"] = N("UNKNOWN", "unknown:tensor-core internal multiply-add is not specified "
                                           "(spec:PTX_MMA)", "spec:PTX_MMA", "test:GT-PATH")
    c["accumulation"]["product_dtype"] = N("UNKNOWN", "unknown:mma.sync internal product precision not specified", "spec:PTX_MMA",
                                           "test:GT-PATH")
    c["accumulation"]["reduction_order"] = N("TILE_DEPENDENT", f"src:{mma}_KITERS", "spec:PTX_MMA", "test:GT-PATH",
                                             "inferred:sequential over K chunks of 64/128 per CTA, order inside an mma "
                                             "instruction hardware-defined; no split-K")
    c["accumulation"]["split_k"] = N(1, f"src:{mma}_KITERS")
    c["accumulation"]["scale_application_point"] = N("BEFORE_MMA", f"src:{mma}_DEQ")
    c["epilogue"]["steps"] = N(["ADD_BIAS", "CAST_OUTPUT", "OTHER"], "src:MMA_EPI", "src:MMA_CVT")
    c["tiling"] = {
        "tile_m": N("UNKNOWN", "unknown:runtime-selected from {32,64,128} by shape/SM-count heuristics", "src:SM80_TILES"),
        "tile_n": N("UNKNOWN", "unknown:runtime-selected from {32,64,128,256}", "src:SM80_TILES"),
        "tile_k": N(64 if sm == 75 else "UNKNOWN", "src:SM75_KITERS" if sm == 75 else "src:SM80_TILES"),
        "min_k": N(64, "src:G4_USE_SIMT"), "min_n": N(1, "src:MMA_EPI"),
        "shape_constraints": N(["K % 64 == 0", "M >= 4 and heuristic picks MMA", "fp16 only on sm75"],
                               "src:G4_USE_SIMT", "src:G4_MMA_SELECT"),
    }
    return c


def fallback_variant(c):
    """dequantize_4bit (kDequantizeBlockwise) + torch.nn.functional.linear (cuBLAS): M > 1536, K % 64 != 0, or heuristic."""
    c = copy.deepcopy(c)
    c["backend"]["kernel_symbol"] = N("kDequantizeBlockwise<T,512,64,8,NF4> + cuBLAS GEMM via F.linear", "src:CUDA_FALLBACK",
                                      "src:K_DEQ", "spec:TORCH_LINEAR_CUBLAS")
    c["dequant"]["operation_order"] = N(["w_T = cvt.rn(FMUL.FTZ(lut_f32[q], absmax_f32[i // 64])) (separate kernel)",
                                         "F.linear(A, w_T, bias) -> cuBLAS"], "src:K_DEQ_NF4", "src:K_DEQ_IDX",
                                        "src:CUDA_FALLBACK", "sass:SASS_DQ4", "test:GT-DQ4")
    c["dequant"]["location"] = N("SEPARATE_KERNEL", "src:CUDA_FALLBACK")
    for f in ("product_dtype", "reduction_order", "split_k", "partial_sum_dtype"):
        c["accumulation"][f] = N("UNKNOWN", "unknown:cuBLAS (closed source) algorithm choice", "spec:TORCH_LINEAR_CUBLAS", "test:GT-PATH")
    c["accumulation"]["accumulator_dtype"] = N("UNKNOWN", "unknown:fp16 GEMM may use reduced-precision reduction "
                                               "(torch flag default True)", "spec:TORCH_LINEAR_CUBLAS", "test:GT-PATH")
    c["accumulation"]["accumulator_bits"] = N("UNKNOWN", "unknown:cuBLAS", "spec:TORCH_LINEAR_CUBLAS")
    c["accumulation"]["scale_application_point"] = N("BEFORE_MMA", "src:CUDA_FALLBACK")
    c["epilogue"]["steps"] = N("UNKNOWN", "unknown:cuBLAS epilogue (bias may be fused by cuBLASLt)", "spec:TORCH_LINEAR_CUBLAS")
    c["tiling"] = N("UNKNOWN", "unknown:cuBLAS heuristics", "spec:TORCH_LINEAR_CUBLAS")
    c["padding"]["rule"] = N("PAD_EACH_GROUP", "src:K_DEQ_IDX", "inferred:no padding; flat blocks may straddle rows "
                             "when K % 64 != 0 and the dequant kernel handles that (absmax index = flat_index // 64)")
    return c


VARIANTS = {
    "nested_dq_fp16_simt": lambda p: nested_variant(p),
    "bf16_simt": lambda p: bf16_variant(p),
    "mma_sm80": lambda p: mma_variant(p, 80),
    "mma_sm75_fp16": lambda p: mma_variant(p, 75),
    "dequant_linear_fallback": lambda p: fallback_variant(p),
}

DESCRIPTION = ("bitsandbytes 0.51.0 NF4, blocksize 64, CUDA backend. Primary scope: Linear4bit inference with fp16 "
               "activations and M = rows(A) <= 3 (always the fused SIMT kernel), compress_statistics=False, K % 64 == 0. "
               "Other dispatch paths are separate contract files (contract_variants/). Status EXTRACTED: derived from "
               "the pinned source and the shipped SASS; no CUDA execution in B01 (GPU tests pending).")
