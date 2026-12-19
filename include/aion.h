/*******************************************************************************
 * Copyright (c) 2026 Angelos-Ermis Mangos
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 *
 * SPDX-License-Identifier: Apache-2.0
 *******************************************************************************/
#pragma once

// Aion C ABI (runtime-first).
//
// Goals:
// - Make it easy to call Aion from Python (ctypes/cffi) and Rust (bindgen).
// - Keep the surface small and stable.
// - Provide deterministic error codes + an optional per-context last-error message.
//
// Notes on lifetimes:
// - All tensors are owned by the Aion context's internal storage manager.
// - `aion_tensor_destroy()` frees the *handle* and gives up its hold: the storage
//   is freed once no handle, builder, or model holds it and no program reads it.
// - Destroy all models/tensors before destroying the context.

#include <stddef.h>
#include <stdint.h>

// Host memory crosses this ABI as a DLPack `DLTensor` (vendored, v1.3): a borrowed,
// strided view in any dtype the core converts from. See "Host memory" below.
#include "dlpack/dlpack.h"

#ifdef __cplusplus
extern "C" {
#endif

#if defined(_WIN32)
  #if defined(AION_SHARED)
    #if defined(AION_BUILDING)
      #define AION_API __declspec(dllexport)
    #else
      #define AION_API __declspec(dllimport)
    #endif
  #else
    #define AION_API
  #endif
#else
  #define AION_API
#endif

typedef struct AionContext AionContext;
typedef struct AionTensor AionTensor;
typedef struct AionLoadedModel AionLoadedModel;

typedef enum AionStatus {
    AION_OK = 0,
    AION_INVALID_ARGUMENT = 1,
    AION_OUT_OF_MEMORY = 2,
    AION_UNSUPPORTED = 3,
    AION_INTERNAL_ERROR = 4,
} AionStatus;

typedef enum AionDType {
    AION_DTYPE_F32 = 0,
    AION_DTYPE_F16 = 1,
    AION_DTYPE_I8 = 2,
    AION_DTYPE_Q4_0 = 3,
    AION_DTYPE_Q8_0 = 4,
  AION_DTYPE_I32 = 5,
} AionDType;

// Device selector. A tensor/model lives on exactly one device at a time.
// For CPU, `index` is ignored; for GPU it names the registered GPU.
typedef enum AionDeviceKind {
    AION_DEVICE_CPU = 0,
    AION_DEVICE_GPU = 1,
} AionDeviceKind;

typedef enum AionGpuPower {
    AION_GPU_POWER_DEFAULT = 0,
    AION_GPU_POWER_LOW = 1,
    AION_GPU_POWER_HIGH = 2,
} AionGpuPower;

typedef enum AionGpuBackend {
    AION_GPU_BACKEND_ANY = 0,
    AION_GPU_BACKEND_VULKAN = 1,
    AION_GPU_BACKEND_D3D12 = 2,
    AION_GPU_BACKEND_METAL = 3,
    AION_GPU_BACKEND_GL = 4,
} AionGpuBackend;

// Per-GPU creation options. `adapter_index < 0` means auto (no explicit adapter).
typedef struct AionGpuOptions {
    AionGpuPower power;
    AionGpuBackend backend;
    int32_t adapter_index;
} AionGpuOptions;

// -----------------------------------------------------------------------------
// Version / diagnostics
// -----------------------------------------------------------------------------

AION_API uint32_t aion_version_major(void);
AION_API uint32_t aion_version_minor(void);
AION_API uint32_t aion_version_patch(void);

AION_API const char* aion_status_string(AionStatus status);

// Structured detail for the CALLING THREAD's last failure, like errno: a context
// may be driven from several threads and each sees only its own errors.
// `code`/`operation` are static strings, valid for the process lifetime.
// phase: 0=none, 1=validation, 2=lowering, 3=execution.
typedef struct AionDiagnostic {
    uint32_t phase;
    uint32_t output_value;
    const char* code;
    size_t code_len;
    const char* operation;
    size_t operation_len;
} AionDiagnostic;
AION_API AionStatus aion_context_last_diagnostic(const AionContext* ctx, AionDiagnostic* out);

// Copy the CALLING THREAD's last error message into `buf`. Pairs with
// aion_context_last_diagnostic and is prefixed with the entry point that failed.
// - Always writes `out_len` if non-null.
// - Writes a NUL terminator when `cap > 0`.
// - If truncated, the message is still NUL-terminated.
AION_API AionStatus aion_context_last_error_message(
    const AionContext* ctx,
    char* buf,
    size_t cap,
    size_t* out_len);

// -----------------------------------------------------------------------------
// Context
// -----------------------------------------------------------------------------

AION_API AionStatus aion_context_create_cpu(size_t thread_count, AionContext** out_ctx);

// Create a context, optionally registering GPUs.
//
// - `gpus` points to `gpu_count` option structs (may be NULL when `gpu_count == 0`).
//   `gpus[i]` becomes the device selected by `(AION_DEVICE_GPU, i)`.
// - On a CPU-only build (compiled without `-Dgpu`), a non-zero `gpu_count`
//   returns AION_UNSUPPORTED.
// - At most 16 GPUs may be registered per call.
AION_API AionStatus aion_context_create(
    size_t thread_count,
    const AionGpuOptions* gpus,
    size_t gpu_count,
    AionContext** out_ctx);

AION_API void aion_context_destroy(AionContext* ctx);

// -----------------------------------------------------------------------------
// GPU runtime
//
// The GPU backend runs on wgpu-native, which aion never links on its own. Before
// creating a context with GPUs, the host says once where wgpu-native comes from,
// with exactly one of the two calls below. Until then a GPU context fails with
// AION_UNSUPPORTED; nothing is searched for. Repeating the same call is a no-op;
// asking for the other source afterwards fails with AION_INVALID_ARGUMENT. On a
// CPU-only build (compiled without `-Dgpu`) both return AION_UNSUPPORTED.
// -----------------------------------------------------------------------------

// Use wgpu-native linked into the program, as a static library or an ordinary
// shared library: how it is linked is the program's choice. This function lives
// in its own member of the static archive, and only it references wgpu-native, so
// a program that never calls it links without wgpu-native. (Linking the archive
// whole, e.g. with --whole-archive, pulls it in regardless.)
AION_API AionStatus aion_gpu_use_linked(void);

// Use the wgpu-native shared library at `path`, opened at runtime (for a program
// whose GPU support is optional). AION_UNSUPPORTED if it cannot be opened or lacks
// a function aion calls; the library stays loaded for the life of the process.
AION_API AionStatus aion_gpu_load(const char* path);

typedef enum AionGpuAdapterKind {
    AION_GPU_ADAPTER_UNKNOWN = 0,
    AION_GPU_ADAPTER_DISCRETE = 1,
    AION_GPU_ADAPTER_INTEGRATED = 2,
    AION_GPU_ADAPTER_CPU = 3,  // a software rasterizer
} AionGpuAdapterKind;

typedef struct AionGpuAdapterInfo {
    char name[128];             // NUL-terminated (truncated if longer)
    uint32_t vendor_id;         // PCI vendor id, 0 when unknown
    AionGpuBackend backend;     // AION_GPU_BACKEND_ANY when not one aion names
    AionGpuAdapterKind kind;
    uint8_t supported;          // 1 when aion can run on it (it needs shader-f16)
    uint8_t _pad[3];
} AionGpuAdapterInfo;

// The GPUs this machine offers, in the order AionGpuOptions.adapter_index counts
// them: entry i is adapter_index i. The same GPU can appear once per backend (e.g.
// Vulkan and OpenGL). Writes up to `cap` entries to `out` (may be NULL when
// `cap == 0`) and the number of adapters to `*out_count`, which may exceed `cap`;
// zero adapters is not an error. Needs a GPU runtime (above): without one,
// AION_UNSUPPORTED.
AION_API AionStatus aion_gpu_adapters(AionGpuAdapterInfo* out, size_t cap, size_t* out_count);

// -----------------------------------------------------------------------------
// Tensors
// -----------------------------------------------------------------------------

// Host memory: every function that takes or fills host data does it through a
// `DLTensor` view (dlpack/dlpack.h). The view is borrowed for the call only (except
// a weight view bound with `aion_builder_param_named`, see there), must be on
// `kDLCPU`, single-lane, and its shape must equal the tensor's. `strides` are in
// elements and may be NULL (row-major); `byte_offset` is honoured. Element types:
// float64, float32, float16, bfloat16, int64, int32, int8. Floats convert among
// themselves (so a bfloat16 checkpoint or a float64 array reads straight into an
// f32 or f16 tensor, rounding to nearest even when narrowing); integers convert
// among themselves, and a value the narrower type cannot hold is an error. The
// kinds never mix.

// Create a tensor of `shape` (contents unspecified; fill it with aion_tensor_write).
AION_API AionStatus aion_tensor_create(
    AionContext* ctx,
    AionDType dtype,
    size_t rank,
    const size_t* shape,
    AionTensor** out_tensor);

AION_API void aion_tensor_destroy(AionTensor* t);

// Migrate a tensor to `(kind, index)` (move semantics: the source-device copy
// is freed). After moving off the CPU, host read/write fail until the tensor is
// migrated back with `aion_tensor_to(t, AION_DEVICE_CPU, 0)`. Idempotent when
// already on the target device.
AION_API AionStatus aion_tensor_to(AionTensor* t, AionDeviceKind kind, uint32_t index);

// Report the device a tensor is currently resident on. Either out-pointer may
// be NULL if that field is not needed.
AION_API AionStatus aion_tensor_device(const AionTensor* t, AionDeviceKind* out_kind, uint32_t* out_index);

AION_API AionDType aion_tensor_dtype(const AionTensor* t);
AION_API size_t aion_tensor_rank(const AionTensor* t);
AION_API AionStatus aion_tensor_shape(const AionTensor* t, size_t* out_dims, size_t out_rank);

// Copy host memory `src` into the tensor (scalar dtypes; see "Host memory").
AION_API AionStatus aion_tensor_write(AionTensor* t, const DLTensor* src);

// Copy the tensor out into host memory `dst` (scalar dtypes; see "Host memory").
AION_API AionStatus aion_tensor_read(const AionTensor* t, const DLTensor* dst);

// Set every element to zero, wherever the tensor lives.
AION_API AionStatus aion_tensor_zero(AionTensor* t);

// Import a DLPack tensor (on kDLCPU) as a new tensor of `*dtype`, or of its own
// dtype when `dtype` is NULL (bfloat16 and float64 as f32, int64 as i32). On
// success the core OWNS `src`, as a DLPack consumer, and calls its deleter once.
// When `src` already is what the tensor needs (that dtype, row-major, aligned to
// its element) the tensor BORROWS its memory, with no copy: the deleter runs once
// the tensor and every export of it are done. Aion never writes borrowed memory
// (a write to the tensor goes to a private copy first), so the producer's own
// later writes show through until then. Otherwise the data is converted in one
// copy and the deleter runs before the call returns. A rank-0 tensor imports as
// shape [1]. On error the caller keeps `src`.
AION_API AionStatus aion_tensor_from_dlpack(AionContext* ctx, DLManagedTensorVersioned* src, const AionDType* dtype, AionTensor** out_tensor);

// Export a host tensor (scalar dtype, on the CPU) as DLPack without copying. The
// export is read-only (`DLPACK_FLAG_BITMASK_READ_ONLY`) and row-major, and its
// bytes stay valid and unchanged until its deleter runs, whatever happens to the
// tensor meanwhile: a later write to the tensor (or a model run producing it)
// goes to a fresh copy, and the tensor may be destroyed first. Call the deleter
// exactly once; it may be called from any thread, but before the library is
// unloaded. A device tensor fails with AION_INVALID_ARGUMENT (migrate it first);
// a quantized one with AION_UNSUPPORTED.
AION_API AionStatus aion_tensor_to_dlpack(const AionTensor* t, DLManagedTensorVersioned** out);

// -----------------------------------------------------------------------------
// Loaded model runtime (.aion packages)
// -----------------------------------------------------------------------------

// Load options. Pass NULL for the defaults: CPU, auto-init inputs, auto
// positions, no cache auto-sizing. When passing a struct, start from
// zero-initialized memory and set the fields you need (note the two
// enabled-by-default flags below).
// - device_kind/device_index: place the model on a device. The model's backend
//   and weight layout follow the device; bound CPU inputs are auto-migrated on
//   run and outputs are flushed back to host for reading.
// - auto_init_inputs: 1 = auto-allocate + zero unbound inputs (default when
//   opts == NULL).
// - auto_positions: 1 = auto-feed role-declared cache_write_index /
//   cache_visible_end / positions inputs from the tracked sequence position and
//   advance it per run (default when opts == NULL).
// - cache_capacity_tokens > 0: size every role-declared sequence cache whose
//   capacity axis is a free dim symbol to this many tokens.
// - cache_growable != 0: start those caches at cache_initial_capacity_tokens
//   (0 = default 8) and grow on demand (factor cache_growth_numerator /
//   cache_growth_denominator, 0/0 = default 3/2) up to cache_capacity_tokens.
typedef struct AionLoadModelOptions {
    uint32_t device_kind;
    uint32_t device_index;
    uint8_t auto_init_inputs;
    uint8_t auto_positions;
    uint8_t _pad[6];
    uint64_t cache_capacity_tokens;
    uint8_t cache_growable;
    uint8_t _pad1[7];
    uint64_t cache_initial_capacity_tokens;
    uint64_t cache_growth_numerator;
    uint64_t cache_growth_denominator;
    uint64_t plan_cache_budget_bytes;
} AionLoadModelOptions;

AION_API AionStatus aion_loaded_model_load_path(AionContext* ctx, const char* path, const AionLoadModelOptions* opts, AionLoadedModel** out_model);
AION_API AionStatus aion_loaded_model_load_path_absolute(AionContext* ctx, const char* absolute_path, const AionLoadModelOptions* opts, AionLoadedModel** out_model);

AION_API void aion_loaded_model_destroy(AionLoadedModel* m);

AION_API size_t aion_loaded_model_input_count(const AionLoadedModel* m);
AION_API size_t aion_loaded_model_output_count(const AionLoadedModel* m);

AION_API AionStatus aion_loaded_model_input_name(const AionLoadedModel* m, size_t index, char* buf, size_t cap, size_t* out_len);
AION_API AionStatus aion_loaded_model_output_name(const AionLoadedModel* m, size_t index, char* buf, size_t cap, size_t* out_len);

AION_API AionStatus aion_loaded_model_input_dtype(const AionLoadedModel* m, size_t index, AionDType* out_dtype);
AION_API AionStatus aion_loaded_model_input_rank(const AionLoadedModel* m, size_t index, size_t* out_rank);
AION_API AionStatus aion_loaded_model_output_dtype(const AionLoadedModel* m, size_t index, AionDType* out_dtype);
AION_API AionStatus aion_loaded_model_output_rank(const AionLoadedModel* m, size_t index, size_t* out_rank);

AION_API AionStatus aion_loaded_model_bind_input(AionLoadedModel* m, const char* name, const AionTensor* tensor);
AION_API AionStatus aion_loaded_model_run(AionLoadedModel* m);
/* Zero all recurrent (io-aliased) input state, e.g. KV caches and LSTM h/c.
   Use between independent sequences. No-op before the first run. */
AION_API AionStatus aion_loaded_model_reset_state(AionLoadedModel* m);
/* Declare a sequence-cache policy for an io-aliased recurrent-state input by
   name, so the runtime can size its state slot on demand instead of the caller
   pre-allocating the maximum. kind: 0=none (fixed), 1=growable, 2=rolling.
   Growable uses initial/growth_numerator/growth_denominator/max_capacity; rolling
   uses retained_history_tokens, the prior positions the model needs kept (physical
   capacity is the runtime's business). Unused fields are ignored per kind. */
AION_API AionStatus aion_loaded_model_set_state_input_policy(AionLoadedModel* m, const char* name, uint32_t kind, uint64_t initial_capacity_tokens, uint64_t growth_numerator, uint64_t growth_denominator, uint64_t max_capacity_tokens, uint64_t retained_history_tokens);
/* The most recent run's output `name`, as a host snapshot the caller owns
   (release with aion_tensor_destroy). Later runs never change it: fetch again
   after each run for the new value. */
AION_API AionStatus aion_loaded_model_output_tensor(AionLoadedModel* m, const char* name, AionTensor** out_tensor);

/* Tokens consumed so far by position auto-management (0 when disabled). */
AION_API AionStatus aion_loaded_model_position(const AionLoadedModel* m, uint64_t* out_tokens);
/* Overwrite the auto-tracked position (session restore / rollback). */
AION_API AionStatus aion_loaded_model_set_position(AionLoadedModel* m, uint64_t tokens);
/* Whether output `index` is io-aliased recurrent state (a carry the runtime
   writes back into its input slot each run). Lets callers skip copying such
   outputs out by default. */
AION_API AionStatus aion_loaded_model_output_is_state(const AionLoadedModel* m, size_t index, uint8_t* out_is_state);

// -----------------------------------------------------------------------------
// Model authoring (Builder -> compile / export)
//
// Build a computation graph in code, then either compile it to a runnable model
// in-process (`aion_builder_compile`, reusing the AionLoadedModel run surface)
// or serialize it to a `.aion` file (`aion_builder_export_path`). Values are
// plain AionValueId (a u32 scoped to the builder), not heap handles. Every op
// goes through the single `aion_builder_op` entry, whose AionOpSpec attribute
// union mirrors the core graph op set.
// -----------------------------------------------------------------------------

typedef struct AionBuilder AionBuilder;

// Opaque id of a value inside a builder (mirrors the Zig TensorRef, a u32).
typedef uint32_t AionValueId;

typedef enum AionUnaryOp {
    AION_UNARY_RELU = 0,
    AION_UNARY_GELU = 1,
    AION_UNARY_SILU = 2,
    AION_UNARY_SIGMOID = 3,
    AION_UNARY_TANH = 4,
    AION_UNARY_SQRT = 5,
    AION_UNARY_LOG = 6,
} AionUnaryOp;

typedef enum AionBinaryOp {
    AION_BINARY_ADD = 0,
    AION_BINARY_SUB = 1,
    AION_BINARY_MUL = 2,
    AION_BINARY_DIV = 3,
    AION_BINARY_EQ = 4,
    AION_BINARY_NE = 5,
    AION_BINARY_LT = 6,
    AION_BINARY_GT = 7,
    AION_BINARY_LE = 8,
    AION_BINARY_GE = 9,
    /* 10 was AION_BINARY_GATE, retired: a gated activation is the unary and the
       multiply the author writes; fusing them is a compile-time schedule. */
} AionBinaryOp;

typedef enum AionReduceOp {
    AION_REDUCE_SUM = 0,
    AION_REDUCE_MEAN = 1,
} AionReduceOp;

typedef enum AionPadMode {
    AION_PAD_ZERO = 0,
    AION_PAD_REFLECT = 1,
} AionPadMode;

typedef enum AionInputRoleKind {
    AION_ROLE_SEQUENCE_CACHE = 1,
    AION_ROLE_CACHE_WRITE_INDEX = 2,
    AION_ROLE_CACHE_VISIBLE_END = 3,
    AION_ROLE_POSITIONS = 4,
    AION_ROLE_TOKENS = 5,
    AION_ROLE_STATE = 6,
} AionInputRoleKind;

typedef enum AionOp {
    AION_OP_MATMUL = 0,
    AION_OP_ELEMWISE = 1,
    AION_OP_UNARY = 2,
    AION_OP_SOFTMAX = 3,
    AION_OP_LAYERNORM = 4,
    AION_OP_RMSNORM = 5,
    AION_OP_ATTENTION = 6,
    AION_OP_RELPOS_MHA = 7,
    AION_OP_CONV1D = 8,
    AION_OP_CONV2D = 9,
    AION_OP_COPY = 10,
    AION_OP_ROPE1D = 11,
    AION_OP_SEQUENCE_APPEND = 12,
    AION_OP_REDUCE = 13,
    AION_OP_CONCAT = 14,
    AION_OP_RESHAPE = 15,
    AION_OP_SQUEEZE = 16,
    AION_OP_UNSQUEEZE = 17,
    AION_OP_TRANSPOSE2D = 18,
    AION_OP_SLICE = 19,
    AION_OP_LSTM_CELL = 20,
    AION_OP_RFFT = 21,
    AION_OP_STFT = 22,
    AION_OP_CAST = 23,
    AION_OP_ARGMAX = 24,
    AION_OP_SCATTER_ROW = 25,
    AION_OP_GATHER = 26,
    AION_OP_DIM = 27,
    AION_OP_IOTA = 28,
    AION_OP_MAXPOOL2D = 29,
} AionOp;

// Keys a query may attend to. AION_ATTENTION_UNBOUNDED on a side means no limit;
// chunk > 0 anchors the interval at the query's chunk start instead of the query.
#define AION_ATTENTION_UNBOUNDED 0xFFFFFFFFu
typedef struct AionAttentionWindow {
    uint32_t left;
    uint32_t right;
    uint32_t chunk;
} AionAttentionWindow;

// Per-op attributes. Only the member matching AionOpSpec.op is read.
typedef union AionOpAttr {
    struct { size_t kernel_h, kernel_w, stride_h, stride_w, dilation_h, dilation_w, pad_top, pad_bottom, pad_left, pad_right; uint32_t ceil_mode; } maxpool2d;
    struct { float alpha; float beta; } matmul;
    struct { AionBinaryOp op; } elemwise;
    struct { AionUnaryOp op; } unary;
    struct { int32_t axis; } softmax;
    struct { float eps; const size_t* normalized_shape; size_t normalized_shape_len; } norm;
    struct {
        float scale;
        AionAttentionWindow window;
        float attn_logits_soft_cap;
        uint8_t has_query_positions;
        uint8_t has_kv_lengths;
    } attention;
    // The head count is q's dim 2 (q is [B, T, heads, D]) — never passed separately.
    struct { float scale; AionAttentionWindow window; size_t relative_zero_index; float attn_logits_soft_cap; } relpos_mha;
    struct { size_t stride; size_t dilation; size_t pad_left; size_t pad_right; size_t groups; AionPadMode pad_mode; } conv1d;
    struct { size_t stride_h; size_t stride_w; size_t dilation_h; size_t dilation_w; size_t pad_top; size_t pad_bottom; size_t pad_left; size_t pad_right; size_t groups; AionPadMode pad_mode; } conv2d;
    struct { float base_frequency; float scale_factor; float rope_proportion; } rope1d;
    struct { AionReduceOp op; int32_t axis; uint8_t has_axis; } reduce;
    struct { int32_t axis; } concat;
    // reshape/slice dims may be symbolic: `*_symbols`, when non-NULL, is an array
    // (length shape_len/len) whose entry is a NUL-terminated dim-symbol name for a
    // symbolic axis or NULL for a constant axis (whose size is shape[i]/lens[i],
    // the authoring placeholder). NULL for the whole array means all-constant.
    struct { const size_t* shape; size_t shape_len; const char* const* shape_symbols; } reshape;
    struct { int32_t axis; uint8_t has_axis; } squeeze;
    struct { int32_t axis; } unsqueeze;
    struct { const size_t* starts; const size_t* lens; size_t len; const char* const* len_symbols; } slice;
    struct { size_t n_fft; size_t hop_length; uint8_t center; } stft;
    struct { AionDType to_dtype; } cast;
    struct { int32_t axis; } argmax;
    struct { int32_t axis; size_t batch_dims; } gather;
} AionOpAttr;

// A single op to append: which op, its input value ids (like a graph node's
// inputs), and its attributes.
typedef struct AionOpSpec {
    AionOp op;
    const AionValueId* inputs;
    size_t inputs_len;
    AionOpAttr attr;
} AionOpSpec;

AION_API AionStatus aion_builder_create(AionContext* ctx, AionBuilder** out_builder);
AION_API void aion_builder_destroy(AionBuilder* b);

AION_API AionStatus aion_builder_input(AionBuilder* b, AionDType dtype, size_t rank, const size_t* shape, AionValueId* out_value);
// Bind an already-created owned tensor (float or quantized) as a graph weight.
AION_API AionStatus aion_builder_param(AionBuilder* b, const AionTensor* tensor, AionValueId* out_value);
AION_API AionStatus aion_builder_name(AionBuilder* b, AionValueId value, const char* name);

// Options for binding a parameter. Zero-initialized means "bind as is".
typedef struct AionParamOptions {
    // Bind an f32 tensor as this quantized dtype (q8_0 or q4_0) instead. Its
    // blocks run along the axis the ops reading it contract over, settled when
    // the first such op is added (or at compile/export if none is); a reader
    // that disagrees fails where it is added. AION_DTYPE_F32 leaves it as it is.
    AionDType quantize_to;
} AionParamOptions;

// A weight to bind: exactly one of an existing `tensor`, or host memory `view`.
//
// On success the builder OWNS `view`, as a DLPack consumer: it calls
// `view->deleter` (when non-null) once it no longer needs the memory. On failure
// ownership stays with the caller. `view->version.major` must be 1.
//
// A view bound unquantized is copied in during the call, as a tensor of its own
// dtype (bfloat16 widens to f32), and released before the call returns. A view
// bound with `AionParamOptions.quantize_to` is NOT read yet: the ops that read it
// decide the axis it blocks along, so it is read -- a chunk at a time, converted to
// f32, never whole -- when the first such op is added (or at compile/export), and
// released right after, or when the builder is destroyed if nothing ever read it.
// Until then its memory must not change.
typedef struct AionWeight {
    const AionTensor* tensor;
    DLManagedTensorVersioned* view;
} AionWeight;

// Bind a weight under a semantic, scope-qualified name (`layers.3/attn/weight`).
// Unlike aion_builder_param, whose generated name is positional and shifts when
// construction order changes, this is the stable key load/swap-by-name uses.
AION_API AionStatus aion_builder_param_named(AionBuilder* b, const AionWeight* weight, const char* name, const AionParamOptions* opts, AionValueId* out_value);


// Scopes nest, so a module tree produces `state_dict`-style parameter paths.
// begin_* hands back the depth it opened at; pass that to end_scope, which closes
// every scope at or below it (so an early return cannot leak a level).
AION_API AionStatus aion_builder_begin_scope(AionBuilder* b, const char* name, size_t* out_depth);
// Opens `{base}#{n}`, numbered per parent scope; writes the resolved segment.
AION_API AionStatus aion_builder_begin_auto_scope(AionBuilder* b, const char* base, size_t* out_depth, char* buf, size_t cap, size_t* out_len);
AION_API AionStatus aion_builder_end_scope(AionBuilder* b, size_t depth);
AION_API AionStatus aion_builder_scope_path(const AionBuilder* b, char* buf, size_t cap, size_t* out_len);

// Several ops require an operand where the maths wants a number. These bind (and
// cache) that operand, so needing the same identity vector or scalar in many
// layers costs one parameter.
AION_API AionStatus aion_builder_constant(AionBuilder* b, float value, AionValueId* out_value);
// `fill` must be 0.0 (a norm's identity beta) or 1.0 (its identity gamma).
AION_API AionStatus aion_builder_filled_vec(AionBuilder* b, size_t dim, float fill, AionValueId* out_value);

// 0 = not a bound parameter, 1 = user-supplied weight, 2 = synthesized constant.
AION_API AionStatus aion_builder_param_kind(const AionBuilder* b, AionValueId value, uint32_t* out_kind);
AION_API AionStatus aion_builder_value_name(const AionBuilder* b, AionValueId value, char* buf, size_t cap, size_t* out_len);
AION_API AionStatus aion_builder_has_param_named(const AionBuilder* b, const char* name, uint8_t* out_found);

// Authoring-time shape/dtype introspection (eager per-op inference keeps every
// value's shape current). Shapes reflect authoring placeholder sizes: an axis
// declared dynamic reports the size it was declared with, propagated to derived
// values. Mirrors the tensor rank/shape/dtype readers.
AION_API AionStatus aion_builder_value_rank(const AionBuilder* b, AionValueId value, size_t* out_rank);
AION_API AionStatus aion_builder_value_shape(const AionBuilder* b, AionValueId value, size_t* out_dims, size_t out_rank);
AION_API AionStatus aion_builder_value_dtype(const AionBuilder* b, AionValueId value, AionDType* out_dtype);
// The dim symbol on `axis`, or an empty name when that axis has a fixed size. An
// axis is free because some input declared it so (aion_builder_add_dim_symbol) and
// inference carried the symbol to everything derived from it, so a caller can
// rebuild a shape without freezing an axis it was never told about.
AION_API AionStatus aion_builder_value_dim_symbol(const AionBuilder* b, AionValueId value, size_t axis, char* buf, size_t cap, size_t* out_len);
// The authoring placeholder size a dim symbol was declared with. A free axis still
// needs a concrete size to author against; asking here keeps that size recorded in
// one place instead of mirrored by every caller.
AION_API AionStatus aion_builder_symbol_size(const AionBuilder* b, const char* name, size_t* out_size);

// Append one op. Reads only the AionOpAttr member matching `spec->op`; variable
// arity (concat, optional bias/mask) is carried by `spec->inputs`.
AION_API AionStatus aion_builder_op(AionBuilder* b, const AionOpSpec* spec, AionValueId* out_value);

// Top-k along `axis` (lowering implements the last axis; transpose to reach
// another). Writes the values id and the i32 indices id — both the input's shape
// with `axis` resized to `k`, sorted best-first with ties going to the lowest
// index. `largest == 0` selects the k smallest.
AION_API AionStatus aion_builder_topk(AionBuilder* b, AionValueId x, size_t k, int32_t axis, uint8_t largest, AionValueId* out_values, AionValueId* out_indices);

// Control flow. Build a region (a branch body or loop body) between
// begin/end_region, then reference it from `if`/`loop`. `end_region` returns a
// region id. `loop` writes `carried_len` final carried values into `out_values`
// (single-carry loops pass carried_len == 1); `has_cond_carry == 0` means no
// continue-predicate carry.
typedef uint32_t AionRegionId;
AION_API AionStatus aion_builder_begin_region(AionBuilder* b);
AION_API AionStatus aion_builder_end_region(AionBuilder* b, const AionValueId* outputs, size_t outputs_len, AionRegionId* out_region);
AION_API AionStatus aion_builder_if(AionBuilder* b, AionValueId cond, AionRegionId then_region, AionRegionId else_region, AionValueId* out_value);
AION_API AionStatus aion_builder_loop(AionBuilder* b, const AionValueId* carried, size_t carried_len, AionRegionId body_region, size_t trip, size_t cond_carry, uint8_t has_cond_carry, uint8_t check_before, AionValueId* out_values);

// Declarations consumed by compile/export. Marking an output also names it.
AION_API AionStatus aion_builder_mark_output(AionBuilder* b, AionValueId value, const char* name);
// Forget every output marked so far. `mark_output` accumulates, so a caller that
// means "compile exactly these outputs" clears first.
AION_API AionStatus aion_builder_clear_outputs(AionBuilder* b);
AION_API AionStatus aion_builder_add_output_alias(AionBuilder* b, AionValueId input_value, AionValueId output_value);
AION_API AionStatus aion_builder_add_input_role(AionBuilder* b, AionValueId value, AionInputRoleKind kind, int32_t axis, uint8_t has_axis, const char* capacity_symbol, uint8_t zero_init, uint8_t allow_growable, uint32_t retained_history_tokens);
AION_API AionStatus aion_builder_add_dim_symbol(AionBuilder* b, AionValueId value, size_t axis, const char* name);
AION_API AionStatus aion_builder_add_metadata(AionBuilder* b, const char* key, const char* value);

// Terminals. `compile` builds an in-process runnable model (concrete shapes
// only). `export_path` serializes a `.aion` (supports dim symbols). Both consume
// the marked outputs + accumulated aliases/roles/metadata.
AION_API AionStatus aion_builder_compile(AionBuilder* b, AionDeviceKind device_kind, uint32_t device_index, AionLoadedModel** out_model);
AION_API AionStatus aion_builder_export_path(AionBuilder* b, const char* path);
AION_API AionStatus aion_builder_export_path_absolute(AionBuilder* b, const char* path);

// Quantized-tensor creation. `aion_tensor_quantize` quantizes host memory `src`
// (any float dtype, see "Host memory") into a tensor of its shape (q8_0 today);
// `aion_tensor_create_quant` ingests pre-packed quant bytes.
// `quant_axis` selects the block axis (every block_elems along it forms one
// block). For a matmul-B weight this is the K reduction axis (rank-2); for an
// embedding table blocked along the feature dim it is the last axis.
AION_API AionStatus aion_tensor_quantize(AionContext* ctx, AionDType dtype, size_t quant_axis, const DLTensor* src, AionTensor** out_tensor);
AION_API AionStatus aion_tensor_create_quant(AionContext* ctx, AionDType dtype, size_t rank, const size_t* shape, size_t quant_axis, const uint8_t* packed, size_t packed_len, AionTensor** out_tensor);

#ifdef __cplusplus
}
#endif
