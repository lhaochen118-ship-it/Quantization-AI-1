"""B00 kernel-contract JSON Schema (draft 2020-12) and a generic example instance.

The schema is backend-neutral: it only names numerical/layout semantics a quantized kernel must pin
down. Every leaf field accepts the literal "UNKNOWN", and every section object may itself be "UNKNOWN".
Per-field provenance (needed by B01: "every contract field links to source or a direct test") is a
separate map keyed by JSON pointer.
"""
import copy

SCHEMA_ID = "https://quantization-ai.local/schemas/kernel_contract/v0.2-b00.json"
U = {"const": "UNKNOWN"}


def F(sch, desc):
    """Leaf field: concrete schema OR the explicit "UNKNOWN"."""
    return {"description": desc, "anyOf": [sch, {"$ref": "#/$defs/unknown"}]}


def S(props, desc, required=None):
    """Section object (all listed properties required unless stated) OR "UNKNOWN"."""
    obj = {"type": "object", "properties": props, "required": required if required is not None else list(props),
           "additionalProperties": False}
    return {"description": desc, "anyOf": [obj, {"$ref": "#/$defs/unknown"}]}


def E(*vals):
    return {"enum": list(vals)}


INT = {"type": "integer"}
NUM = {"type": "number"}
STR = {"type": "string"}
BOOL = {"type": "boolean"}
FLOAT_DTYPES = ["FP64", "FP32", "TF32", "FP16", "BF16", "FP8_E4M3FN", "FP8_E5M2", "E8M0", "INT32", "INT16", "INT8",
                "UINT8", "OTHER"]
ROUNDING_RULES = ["RNE", "HALF_AWAY_FROM_ZERO", "HALF_UP", "HALF_DOWN", "HALF_TOWARD_ZERO", "TRUNC", "FLOOR", "CEIL",
                  "FLOOR_ADD_HALF_FP32", "RNE_MAGIC_FP32", "STOCHASTIC", "NEAREST_CODEBOOK_TIE_LOW_INDEX",
                  "NEAREST_CODEBOOK_TIE_HIGH_INDEX", "NEAREST_CODEBOOK_TIE_EVEN_INDEX", "OFFLINE_EXTERNAL",
                  "IMPLEMENTATION_DEFINED"]
FLOAT_ROUND = ["RNE", "RTZ", "RU", "RD", "RNA", "CEIL_POW2", "FLOOR_POW2", "NOT_APPLICABLE"]


def build_schema():
    dtype = F(E(*FLOAT_DTYPES), "numeric dtype")
    minifloat = {"type": "object", "properties": {"exp_bits": INT, "man_bits": INT, "bias": INT, "has_inf": BOOL,
                                                   "has_nan": BOOL}, "required": ["exp_bits", "man_bits", "bias"],
                 "additionalProperties": False}
    sch = {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "$id": SCHEMA_ID,
        "title": "Quantized kernel numerical/layout contract (B00, backend-neutral)",
        "description": "Executable specification of what a quantizer must reproduce to be bit-faithful to a "
                       "quantized matmul kernel. Any leaf or section may be \"UNKNOWN\".",
        "type": "object",
        "$defs": {
            "unknown": {"const": "UNKNOWN", "description": "explicitly not (yet) determined"},
            "evidence": {"type": "object", "properties": {
                "kind": E("SOURCE_CODE", "DIRECT_TEST", "SPEC_DOCUMENT", "INFERRED", "ASSUMED", "NONE"),
                "ref": STR, "note": STR}, "required": ["kind", "ref"], "additionalProperties": False},
        },
        "properties": {
            "schema_version": {"const": "0.2-b00"},
            "contract_id": STR,
            "status": E("TEMPLATE", "EXTRACTED", "VERIFIED"),
            "description": STR,
            "backend": S({
                "name": F(STR, "backend / library name"), "version": F(STR, "release or version"),
                "source_commit": F(STR, "pinned source revision"), "kernel_symbol": F(STR, "kernel entry point"),
                "build_flags": F({"type": "array", "items": STR}, "compiler/build flags"),
                "compiler": F(STR, "compiler + version"), "device_arch": F(STR, "target architecture, e.g. sm_75"),
                "min_device_arch": F(STR, "minimum supported architecture"),
                "native_available_on_target": F(BOOL, "kernel runs natively on the evaluation device"),
            }, "backend identity; all UNKNOWN for a backend-neutral template"),
            "weight_code": S({
                "bits": F({"type": "integer", "minimum": 1, "maximum": 16}, "bits per code"),
                "signedness": F(E("SIGNED", "UNSIGNED"), "logical code signedness"),
                "storage_encoding": F(E("TWOS_COMPLEMENT", "OFFSET_BINARY", "UNSIGNED", "CODEBOOK_INDEX",
                                        "SIGN_MAGNITUDE"), "bit encoding of a code in storage"),
                "value_kind": F(E("AFFINE_INT", "SYMMETRIC_INT", "CODEBOOK", "MINIFLOAT"),
                                "how a code maps to a real value"),
                "qmin": F(INT, "smallest legal logical code"), "qmax": F(INT, "largest legal logical code"),
                "restricted_symmetric_range": F(BOOL, "e.g. [-7, 7] instead of [-8, 7]"),
                "codebook": F({"type": "array", "items": NUM, "minItems": 2},
                              "codebook values indexed by code (e.g. a normal-float table), ascending"),
                "codebook_dtype": dtype,
                "minifloat": F(minifloat, "minifloat element format if value_kind == MINIFLOAT"),
            }, "weight code format", required=["bits", "signedness", "storage_encoding", "value_kind", "qmin", "qmax"]),
            "code_rounding": S({
                "rule": F(E(*ROUNDING_RULES), "integer rounding rule for codes"),
                "quotient_computation": F(E("EXACT", "FP32_DIV", "FP32_MUL_RECIP", "FP16_DIV", "FP16_MUL_RECIP",
                                            "OTHER"), "how x/s is evaluated before rounding"),
                "zero_point_added": F(E("BEFORE_ROUNDING", "AFTER_ROUNDING", "NOT_APPLICABLE"),
                                      "zero-point added to x/s before or after rounding"),
                "stochastic": F({"type": "object", "properties": {"rng": STR, "random_bits": INT,
                                                                  "formula": STR}, "additionalProperties": False},
                                "stochastic rounding parameters, e.g. formula floor(v + u)"),
                "codebook_tie_break": F(E("LOW_INDEX", "HIGH_INDEX", "EVEN_INDEX", "NOT_APPLICABLE"),
                                        "tie break for nearest-codebook search"),
                "quantization_is_offline": F(BOOL, "codes produced offline (kernel only consumes codes)"),
            }, "rounding of real values to codes"),
            "code_clamp": S({
                "behaviour": F(E("SATURATE", "WRAP", "UB", "NONE"), "out-of-range code handling"),
                "clamp_before_or_after_zero_point": F(E("AFTER_ZERO_POINT", "BEFORE_ZERO_POINT", "NOT_APPLICABLE"),
                                                      "order of clamp relative to zero-point add"),
            }, "saturation / clamp of codes"),
            "scale": S({
                "dtype": dtype,
                "rounding_to_dtype": F(E(*FLOAT_ROUND), "rounding when casting the computed scale to its dtype"),
                "overflow": F(E("INF", "SATURATE", "NAN", "UB"), "scale cast overflow behaviour"),
                "underflow": F(E("SUBNORMAL", "FLUSH_TO_ZERO", "UB"), "scale cast underflow behaviour"),
                "computation": F({"type": "object", "properties": {
                    "statistic": E("ABSMAX", "MINMAX", "MINMAX_INCLUDE_ZERO", "MSE_SEARCH", "PERCENTILE", "LEARNED",
                                   "EXTERNAL", "OTHER"),
                    "divisor": {"anyOf": [NUM, E("QMAX", "NEG_QMIN", "QMAX_MINUS_QMIN", "OTHER")]},
                    "computed_in_dtype": E(*FLOAT_DTYPES), "expression": STR},
                    "required": ["statistic"], "additionalProperties": False}, "rule that produces the scale"),
                "zero_scale_policy": F(E("RAISE", "GUARD_ZERO_CODE", "IEEE", "EPSILON_CLAMP", "UB"),
                                       "behaviour when a group scale is 0"),
                "epsilon": F(NUM, "minimum scale if EPSILON_CLAMP"),
                "hierarchy": F({"type": "array", "items": {"type": "object", "properties": {
                    "level": INT, "dtype": E(*FLOAT_DTYPES), "group_size": INT, "quantized_by": STR},
                    "additionalProperties": False}}, "multi-level (super-block / double-quantized) scales"),
                "granularity": F(E("PER_TENSOR", "PER_CHANNEL", "PER_GROUP", "PER_BLOCK_2D"), "scale granularity"),
            }, "weight scale semantics"),
            "zero_point": S({
                "kind": F(E("NONE", "INT", "FLOAT", "MIN_OFFSET"), "zero-point representation"),
                "dtype": dtype, "bits": F(INT, "bits if integer zero-point"),
                "rounding": F(E(*ROUNDING_RULES), "rounding of computed zero-point"),
                "range": F({"type": "array", "items": INT, "minItems": 2, "maxItems": 2}, "[zmin, zmax]"),
                "packed_like_codes": F(BOOL, "zero-points stored with the same packing as codes"),
            }, "zero-point semantics"),
            "dequant": S({
                "formula": F(E("(q-z)*s", "q*s-z*s", "q*s+m", "codebook[q]*s", "q*s", "(q-z)*s1*s2", "OTHER"),
                             "algebraic dequantization form"),
                "operation_order": F({"type": "array", "items": STR, "minItems": 1},
                                     "ordered list of rounded operations, e.g. ['sub_int', 'cvt_fp16', 'mul_fp16']"),
                "compute_dtype": dtype,
                "fused_multiply_add": F(E("YES", "NO", "COMPILER_DEPENDENT"), "fma contraction of q*s + m"),
                "output_dtype": dtype,
                "location": F(E("REGISTER_BEFORE_MMA", "SHARED_MEMORY", "SEPARATE_KERNEL", "AFTER_ACCUMULATION"),
                              "where dequant happens relative to the matmul"),
            }, "dequantization order of operations"),
            "activation_quantization": S({
                "enabled": F(BOOL, "activations are quantized"),
                "bits": F(INT, "activation code bits"), "signedness": F(E("SIGNED", "UNSIGNED"), "signedness"),
                "granularity": F(E("PER_TENSOR", "PER_TOKEN", "PER_GROUP", "NONE"), "scale granularity"),
                "dynamic": F(BOOL, "scales computed at runtime"),
                "scale_dtype": dtype, "rounding": F(E(*ROUNDING_RULES), "code rounding"),
                "clamp": F(E("SATURATE", "WRAP", "UB", "NONE"), "clamp behaviour"),
            }, "activation quantization (if any)"),
            "accumulation": S({
                "product_dtype": dtype, "accumulator_dtype": dtype,
                "accumulator_bits": F(INT, "accumulator width in bits"),
                "overflow": F(E("WRAP", "SATURATE_PER_STEP", "SATURATE_FINAL", "UB", "NOT_APPLICABLE"),
                              "integer accumulator overflow behaviour"),
                "reduction_order": F(E("SEQUENTIAL_K", "TREE", "SPLIT_K", "TILE_DEPENDENT"),
                                     "order of the K reduction"),
                "split_k": F(INT, "split-K factor"), "partial_sum_dtype": dtype,
                "scale_application_point": F(E("PER_GROUP_INSIDE_K_LOOP", "AFTER_FULL_K", "BEFORE_MMA"),
                                             "when group scales multiply partial sums"),
            }, "accumulator semantics"),
            "epilogue": S({
                "steps": F({"type": "array", "items": E("ACC_TO_FP32", "APPLY_WEIGHT_SCALE", "APPLY_ACT_SCALE",
                                                       "ADD_BIAS", "ACTIVATION", "ADD_RESIDUAL", "OUTPUT_SCALE",
                                                       "CAST_OUTPUT", "OTHER")},
                           "ordered fused epilogue operations"),
                "activation_fn": F(STR, "activation function if fused"), "bias_dtype": dtype,
                "output_dtype": dtype, "output_cast_rounding": F(E(*FLOAT_ROUND), "rounding of the output cast"),
                "output_saturation": F(E("INF", "SATURATE", "NAN", "UB"), "behaviour on output overflow"),
            }, "output cast and fused epilogue order"),
            "packing": S({
                "mode": F(E("CONTAINER", "BITSTREAM"), "codes packed into fixed containers or a contiguous bitstream"),
                "container_bits": F(E(8, 16, 32, 64, 128), "container width"),
                "elements_per_container": F(INT, "codes per container"),
                "bit_order": F(E("LSB_FIRST", "MSB_FIRST"), "first logical element in least/most significant bits"),
                "endianness": F(E("LITTLE", "BIG", "NOT_APPLICABLE"), "byte order of containers"),
                "permutation": F({"anyOf": [{"const": "IDENTITY"}, {"type": "array", "items": INT}]},
                                 "logical element j stored in slot permutation[j] of its container"),
                "permutation_scope": F(STR, "description of any additional tile-level reordering"),
                "axis_order": F(E("N_MAJOR_K_CONTIGUOUS", "K_MAJOR_N_CONTIGUOUS", "TILED"), "matrix storage order"),
            }, "bit/byte packing"),
            "grouping": S({
                "group_size": F({"anyOf": [{"type": "integer", "minimum": 1}, E("PER_CHANNEL", "PER_TENSOR")]},
                                "codes per scale group"),
                "group_axis": F(E("K", "N"), "axis along which groups run (K = reduction axis)"),
                "groups_may_straddle_containers": F(BOOL, "a group boundary may fall inside a container"),
            }, "group size and axis"),
            "padding": S({
                "rule": F(E("PAD_K_TO_MULTIPLE", "PAD_EACH_GROUP", "NO_PADDING_REQUIRE_DIVISIBLE"),
                          "rule for shapes that are not multiples of group/tile"),
                "k_multiple": F(INT, "K padded to a multiple of this"), "n_multiple": F(INT, "N padded to a multiple"),
                "pad_code": F(INT, "logical code written in padding"), "pad_scale": F(NUM, "scale for padded groups"),
                "scale_count_rule": F(E("CEIL_K_OVER_G", "PADDED_K_OVER_G"), "number of scale groups per row"),
            }, "padding for non-multiple shapes"),
            "tiling": S({
                "tile_m": F(INT, "CTA tile M"), "tile_n": F(INT, "CTA tile N"), "tile_k": F(INT, "CTA tile K"),
                "min_k": F(INT, "smallest supported K"), "min_n": F(INT, "smallest supported N"),
                "shape_constraints": F({"type": "array", "items": STR}, "e.g. ['K % 128 == 0']"),
            }, "tile shapes and shape constraints"),
            "alignment": S({
                "base_pointer_bytes": F(INT, "required base-address alignment of packed weights"),
                "row_stride_bytes": F(INT, "row stride must be a multiple of this"),
                "scale_alignment_bytes": F(INT, "scale buffer alignment"),
            }, "alignment requirements"),
            "metadata_layout": S({
                "scale_tensor_shape": F(STR, "symbolic shape, e.g. '[N, ceil(K/g)]'"),
                "scale_order": F(E("ROW_MAJOR_N_BY_GROUPS", "GROUPS_BY_N", "INTERLEAVED_WITH_CODES", "TILED"),
                                 "scale storage order"),
                "zero_point_shape": F(STR, "symbolic zero-point shape"),
                "block_struct": F({"type": "array", "items": {"type": "object", "properties": {
                    "name": STR, "dtype": STR, "count": INT, "offset_bytes": INT},
                    "required": ["name", "dtype", "count"], "additionalProperties": False}},
                    "for self-contained blocks: ordered fields of one block"),
                "block_bytes": F(INT, "bytes per block struct"),
            }, "scale / zero-point / block metadata layout"),
            "nonfinite_policy": S({
                "nan_weight": F(E("RAISE", "CODE_ZERO_POINT", "UB"), "NaN weight at quantization time"),
                "inf_weight": F(E("RAISE", "SATURATE", "UB"), "+-Inf weight at quantization time"),
                "nan_activation": F(E("PROPAGATE", "RAISE", "UB"), "NaN activation at runtime"),
            }, "non-finite input handling"),
            "provenance": {"type": "object", "description": "JSON pointer of a field -> evidence",
                           "propertyNames": {"pattern": "^/"},
                           "additionalProperties": {"$ref": "#/$defs/evidence"}},
            "test_vector_refs": {"type": "array", "items": STR,
                                 "description": "adversarial vector case ids exercising this contract"},
        },
        "required": ["schema_version", "contract_id", "status", "backend", "weight_code", "code_rounding",
                     "code_clamp", "scale", "zero_point", "dequant", "activation_quantization", "accumulation",
                     "epilogue", "packing", "grouping", "padding", "tiling", "alignment", "metadata_layout",
                     "nonfinite_policy", "provenance"],
        "additionalProperties": False,
    }
    return sch


def build_example():
    """Generic affine int4, group 128 along K. Format-level facts are filled in; implementation-level facts
    that only a real backend can fix are UNKNOWN."""
    return {
        "schema_version": "0.2-b00",
        "contract_id": "generic-affine-int4-g128",
        "status": "TEMPLATE",
        "description": "Generic asymmetric (affine) 4-bit weight format, one fp16 scale and one integer zero-point "
                       "per 128 consecutive weights along K. Not tied to any backend.",
        "backend": "UNKNOWN",
        "weight_code": {"bits": 4, "signedness": "UNSIGNED", "storage_encoding": "UNSIGNED",
                        "value_kind": "AFFINE_INT", "qmin": 0, "qmax": 15, "restricted_symmetric_range": False,
                        "codebook": "UNKNOWN", "codebook_dtype": "UNKNOWN", "minifloat": "UNKNOWN"},
        "code_rounding": {"rule": "UNKNOWN", "quotient_computation": "UNKNOWN", "zero_point_added": "UNKNOWN",
                          "stochastic": "UNKNOWN", "codebook_tie_break": "NOT_APPLICABLE",
                          "quantization_is_offline": True},
        "code_clamp": {"behaviour": "SATURATE", "clamp_before_or_after_zero_point": "AFTER_ZERO_POINT"},
        "scale": {"dtype": "FP16", "rounding_to_dtype": "UNKNOWN", "overflow": "UNKNOWN", "underflow": "UNKNOWN",
                  "computation": {"statistic": "MINMAX_INCLUDE_ZERO", "divisor": "QMAX_MINUS_QMIN",
                                  "computed_in_dtype": "FP32", "expression": "s = (max(w,0) - min(w,0)) / 15"},
                  "zero_scale_policy": "UNKNOWN", "epsilon": "UNKNOWN", "hierarchy": "UNKNOWN",
                  "granularity": "PER_GROUP"},
        "zero_point": {"kind": "INT", "dtype": "UNKNOWN", "bits": 4, "rounding": "UNKNOWN", "range": [0, 15],
                       "packed_like_codes": "UNKNOWN"},
        "dequant": {"formula": "(q-z)*s", "operation_order": "UNKNOWN", "compute_dtype": "UNKNOWN",
                    "fused_multiply_add": "UNKNOWN", "output_dtype": "FP16", "location": "UNKNOWN"},
        "activation_quantization": {"enabled": False, "bits": "UNKNOWN", "signedness": "UNKNOWN",
                                    "granularity": "NONE", "dynamic": "UNKNOWN", "scale_dtype": "UNKNOWN",
                                    "rounding": "UNKNOWN", "clamp": "UNKNOWN"},
        "accumulation": {"product_dtype": "UNKNOWN", "accumulator_dtype": "UNKNOWN", "accumulator_bits": "UNKNOWN",
                         "overflow": "NOT_APPLICABLE", "reduction_order": "UNKNOWN", "split_k": "UNKNOWN",
                         "partial_sum_dtype": "UNKNOWN", "scale_application_point": "UNKNOWN"},
        "epilogue": {"steps": "UNKNOWN", "activation_fn": "UNKNOWN", "bias_dtype": "UNKNOWN", "output_dtype": "FP16",
                     "output_cast_rounding": "UNKNOWN", "output_saturation": "UNKNOWN"},
        "packing": {"mode": "UNKNOWN", "container_bits": "UNKNOWN", "elements_per_container": "UNKNOWN",
                    "bit_order": "UNKNOWN", "endianness": "UNKNOWN", "permutation": "UNKNOWN",
                    "permutation_scope": "UNKNOWN", "axis_order": "UNKNOWN"},
        "grouping": {"group_size": 128, "group_axis": "K", "groups_may_straddle_containers": False},
        "padding": {"rule": "UNKNOWN", "k_multiple": "UNKNOWN", "n_multiple": "UNKNOWN", "pad_code": "UNKNOWN",
                    "pad_scale": "UNKNOWN", "scale_count_rule": "UNKNOWN"},
        "tiling": "UNKNOWN",
        "alignment": {"base_pointer_bytes": "UNKNOWN", "row_stride_bytes": "UNKNOWN",
                      "scale_alignment_bytes": "UNKNOWN"},
        "metadata_layout": {"scale_tensor_shape": "[N, ceil(K/128)]", "scale_order": "UNKNOWN",
                            "zero_point_shape": "[N, ceil(K/128)]", "block_struct": "UNKNOWN",
                            "block_bytes": "UNKNOWN"},
        "nonfinite_policy": {"nan_weight": "UNKNOWN", "inf_weight": "UNKNOWN", "nan_activation": "UNKNOWN"},
        "provenance": {
            "/weight_code/bits": {"kind": "ASSUMED", "ref": "definition of the generic template"},
            "/grouping/group_size": {"kind": "ASSUMED", "ref": "definition of the generic template"},
            "/code_rounding/rule": {"kind": "NONE", "ref": "to be determined by B01 for a concrete backend"},
        },
        "test_vector_refs": ["TC-B00-02", "TC-B00-03", "TC-B00-04"],
    }


def leaf_paths(obj, prefix=()):
    """All (path tuple) of section-level and leaf-level fields in an instance (excluding provenance)."""
    out = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            if prefix == () and k in ("provenance", "test_vector_refs", "schema_version", "contract_id", "status",
                                      "description"):
                continue
            out.append(prefix + (k,))
            if isinstance(v, dict) and k != "computation" and k != "stochastic" and k != "minifloat":
                out.extend(leaf_paths(v, prefix + (k,)))
    return out


def set_path(obj, path, value):
    o = copy.deepcopy(obj)
    cur = o
    for k in path[:-1]:
        cur = cur[k]
    cur[path[-1]] = value
    return o


def schema_property_paths(schema):
    """Every property path declared in the schema (sections and leaves), excluding meta fields."""
    out = []
    for k, v in schema["properties"].items():
        if k in ("provenance", "test_vector_refs", "schema_version", "contract_id", "status", "description"):
            continue
        out.append((k,))
        for alt in v.get("anyOf", []):
            if alt.get("type") == "object":
                for kk in alt["properties"]:
                    out.append((k, kk))
    return out


def full_instance_with_all_unknown(schema):
    """Instance in which every section is present and every leaf is the literal UNKNOWN."""
    inst = {"schema_version": "0.2-b00", "contract_id": "all-unknown", "status": "TEMPLATE", "provenance": {}}
    for k, v in schema["properties"].items():
        if k in inst or k in ("test_vector_refs", "description"):
            continue
        obj = [a for a in v.get("anyOf", []) if a.get("type") == "object"]
        if obj:
            inst[k] = {kk: "UNKNOWN" for kk in obj[0]["properties"]}
        else:
            inst[k] = "UNKNOWN"
    return inst
