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
// - Provide deterministic error codes + a per-thread last-error message.
//
// Notes on lifetimes:
// - Data goes in as the caller's host memory (DLPack views: run inputs, state,
//   weights) and comes out as AionTensor: a model's outputs, owned by the context.
// - `aion_tensor_destroy()` frees the *handle* and gives up its hold: the storage
//   is freed once nothing holds it.
// - Destroy all models, sessions and tensors before destroying the context.
//
// Threads:
// - Any thread may call into a context, and several may at once. A session is one
//   thread's at a time; different sessions, of the same model or of different
//   models, run at the same time on different threads.
// - The context keeps a lock over what its objects share (tensors, weights,
//   compiled plans, device memory). A call that reaches that state holds it. A
//   session's run lets go of it while its program executes, and an output read
//   while it waits on the device, so concurrent runs only serialize their
//   bookkeeping. Compiling a plan for new shapes happens under it.
// - On the CPU, how many runs execute at once is the context's `lanes` (see
//   `aion_context_create`). On a GPU, runs record on their own threads and share
//   the device's queue.
// - A run reads the inputs it is given in place: do not write them while that
//   run executes. It never writes them, so runs may share one.
// - Destroying the context needs every other call on it to have returned.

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
typedef struct AionModel AionModel;
typedef struct AionSession AionSession;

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
    AION_DTYPE_Q8_0 = 4,
  AION_DTYPE_I32 = 5,
} AionDType;

// Device selector. A model lives on exactly one device.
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

// Errors belong to the CALLING THREAD, like errno: a context may be driven from
// several threads and each sees only its own. Every call that returns a status
// starts by clearing the thread's error, and every failure leaves a message
// that begins with the failing call's name (without `aion_`), e.g.
// "session_run: ...". Some failures also leave structured detail. The two
// functions below read them and clear nothing.
//
// Structured detail: phase 0 (none) when the failure left none; 1=validation,
// 2=lowering, 3=execution. `code`/`operation` are static strings, valid for the
// process lifetime.
typedef struct AionDiagnostic {
    uint32_t phase;
    uint32_t output_value;
    const char* code;
    size_t code_len;
    const char* operation;
    size_t operation_len;
} AionDiagnostic;
AION_API AionStatus aion_last_diagnostic(AionDiagnostic* out);

// Copy the calling thread's last error message into `buf`.
// - Always writes `out_len` if non-null.
// - Writes a NUL terminator when `cap > 0`.
// - If truncated, the message is still NUL-terminated.
AION_API AionStatus aion_last_error_message(char* buf, size_t cap, size_t* out_len);

// -----------------------------------------------------------------------------
// Context
// -----------------------------------------------------------------------------

// `thread_count`: CPU threads, the calling thread included. `lanes`: how many
// runs may execute on the CPU at once. The threads are split into that many
// groups, as evenly as they divide, and a run holds one group for its program
// (a run with no free group waits for one). 1 gives every run all the threads:
// the lowest latency for one request at a time. More lanes serve more requests
// per second, because one run's steps do not keep every core busy. Capped at
// `thread_count`; both must be at least 1.
//
// Windows slows the threads of an app that is minimized or covered. The context's own
// threads opt out, unless the app has set ProcessPowerThrottling for its process, which
// they then follow (on Windows 11; an older one may not say what the app set). The calling
// thread works too, and is the app's to opt out: do it for the whole process
// (SetProcessInformation) to run at full speed in the background.
AION_API AionStatus aion_context_create_cpu(size_t thread_count, size_t lanes, AionContext** out_ctx);

// Create a context, optionally registering GPUs. `thread_count` and `lanes` as
// for `aion_context_create_cpu`.
//
// - `gpus` points to `gpu_count` option structs (may be NULL when `gpu_count == 0`).
//   `gpus[i]` becomes the device selected by `(AION_DEVICE_GPU, i)`.
// - On a CPU-only build (compiled without `-Dgpu`), a non-zero `gpu_count`
//   returns AION_UNSUPPORTED.
// - At most 16 GPUs may be registered per call.
AION_API AionStatus aion_context_create(
    size_t thread_count,
    size_t lanes,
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
// a weight bound with `aion_builder_param`, see there), must be on `kDLCPU`,
// single-lane, and its shape must be what the call expects. `strides` are in
// elements and may be NULL (row-major); `byte_offset` is honoured. Element types:
// float64, float32, float16, bfloat16, int64, int32, int8. Floats convert among
// themselves (so a bfloat16 checkpoint or a float64 array reads straight into an
// f32 or f16 value, rounding to nearest even when narrowing); integers convert
// among themselves, and a value the narrower type cannot hold is an error. The
// kinds never mix. A view's rank is at most AION_MAX_RANK.
#define AION_MAX_RANK 8

// A tensor is a model's output (`aion_session_output_tensor`): host memory, owned
// by the context, that no later run changes. Read it, export it, destroy it.
AION_API void aion_tensor_destroy(AionTensor* t);

AION_API AionDType aion_tensor_dtype(const AionTensor* t);
AION_API size_t aion_tensor_rank(const AionTensor* t);
AION_API AionStatus aion_tensor_shape(const AionTensor* t, size_t* out_dims, size_t out_rank);

// Copy the tensor out into host memory `dst` of its shape (scalar dtypes; see
// "Host memory").
AION_API AionStatus aion_tensor_read(const AionTensor* t, const DLTensor* dst);

// Export the tensor (scalar dtype) as DLPack without copying. The export is
// read-only (`DLPACK_FLAG_BITMASK_READ_ONLY`) and row-major, and its bytes stay
// valid and unchanged until its deleter runs; the tensor may be destroyed first.
// Call the deleter exactly once; it may be called from any thread, but before the
// library is unloaded. A quantized one fails with AION_UNSUPPORTED.
AION_API AionStatus aion_tensor_to_dlpack(const AionTensor* t, DLManagedTensorVersioned** out);

// The length of one axis. A fixed length is its size with a `formula` of 0. A free one
// (aion_builder_add_dim_symbol) has the size its graph is authored at and a number for its
// formula, which means something only to the builder or model it came from.
typedef struct AionDim {
    size_t size;
    uint32_t formula;
} AionDim;

// -----------------------------------------------------------------------------
// Models and sessions (.aion packages)
//
// An AionModel holds a model's weights and the programs compiled for each input
// shape it has run at. An AionSession is one request against it: its recurrent
// state (KV caches, a stream's carry), its position, and its last outputs. A run
// is given its inputs, and holds nothing of them after. Create a session per concurrent sequence; they share the model's
// weights and compiled programs, so a second session costs its state, not
// another copy of the model.
//
// Lifetimes: each session keeps its model alive, so aion_model_destroy may come
// before the sessions' aion_session_destroy. Inputs are host memory: a model on
// a GPU uploads what it reads there for each run.
// -----------------------------------------------------------------------------

// Load options. Pass NULL for the defaults: CPU, auto-init inputs, auto
// positions, no cache auto-sizing. When passing a struct, start from
// zero-initialized memory and set the fields you need (note the two
// enabled-by-default flags below).
// - device_kind/device_index: place the model on a device. The model's backend
//   and weight layout follow the device; a run's inputs are uploaded for it and
//   outputs are read back to the host when fetched.
// - auto_init_inputs: 1 = an input a run is not given is zeros (default when
//   opts == NULL); 0 = it is an error.
// - auto_positions: 1 = auto-feed role-declared cache_write_index /
//   cache_visible_end / positions inputs from the tracked sequence position and
//   advance it per run (default when opts == NULL).
// - cache_capacity_tokens > 0: size every role-declared sequence cache whose
//   capacity axis is a free dim symbol to this many tokens.
// - cache_growable != 0: start those caches at cache_initial_capacity_tokens
//   (0 = default 8) and grow on demand (factor cache_growth_numerator /
//   cache_growth_denominator, 0/0 = default 3/2) up to cache_capacity_tokens.
// - plan_cache_budget_bytes: the most memory kept by programs compiled for input
//   shapes seen before, least recently used dropped first (0 = default 64 MiB).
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

AION_API AionStatus aion_model_load_path(AionContext* ctx, const char* path, const AionLoadModelOptions* opts, AionModel** out_model);
AION_API AionStatus aion_model_load_path_absolute(AionContext* ctx, const char* absolute_path, const AionLoadModelOptions* opts, AionModel** out_model);

// Load a model from the `len` bytes of an .aion package at `bytes`: one compiled into the
// program, downloaded, or decrypted. Never written, and used in place if aligned to 64
// bytes; otherwise they are copied.
//
// `release(owner)` runs exactly once, when aion is done with the bytes: after the model
// and its sessions are destroyed or earlier, and before this returns if they were copied
// or the call failed. It may run on any thread that calls aion, and must not call aion.
// NULL: nothing to release, the bytes outlive the model.
//
// Prefer a path for a model that is a file: the OS can drop a mapped file's pages once a
// weight is on a device or in a faster layout, while these bytes stay in memory.
AION_API AionStatus aion_model_load_bytes(
    AionContext* ctx,
    const uint8_t* bytes,
    size_t len,
    void (*release)(void* owner),
    void* owner,
    const AionLoadModelOptions* opts,
    AionModel** out_model);

/* Drop the caller's reference. The model is freed once its sessions are gone too. */
AION_API void aion_model_destroy(AionModel* m);

AION_API size_t aion_model_input_count(const AionModel* m);
AION_API size_t aion_model_output_count(const AionModel* m);

AION_API AionStatus aion_model_input_name(const AionModel* m, size_t index, char* buf, size_t cap, size_t* out_len);
AION_API AionStatus aion_model_output_name(const AionModel* m, size_t index, char* buf, size_t cap, size_t* out_len);

AION_API AionStatus aion_model_input_dtype(const AionModel* m, size_t index, AionDType* out_dtype);
AION_API AionStatus aion_model_input_rank(const AionModel* m, size_t index, size_t* out_rank);
AION_API AionStatus aion_model_output_dtype(const AionModel* m, size_t index, AionDType* out_dtype);
AION_API AionStatus aion_model_output_rank(const AionModel* m, size_t index, size_t* out_rank);
/* The lengths of an input's or output's axes, `out_rank` of them. A free one has size 0
   and text (aion_model_dim_text) that says what it is: a name an input's run gives a
   size, or a formula over those names. */
AION_API AionStatus aion_model_input_dims(const AionModel* m, size_t index, AionDim* out_dims, size_t out_rank);
AION_API AionStatus aion_model_output_dims(const AionModel* m, size_t index, AionDim* out_dims, size_t out_rank);
AION_API AionStatus aion_model_dim_text(const AionModel* m, AionDim dim, char* buf, size_t cap, size_t* out_len);
/* Whether output `index` is io-aliased recurrent state (a carry the runtime
   writes back into its input slot each run). Lets callers skip copying such
   outputs out by default. */
AION_API AionStatus aion_model_output_is_state(const AionModel* m, size_t index, uint8_t* out_is_state);

/* A new session on `m`, with no inputs bound and zeroed state. */
AION_API AionStatus aion_session_create(AionModel* m, AionSession** out_session);
AION_API void aion_session_destroy(AionSession* s);

/* One input a run is given: its name, and a view of the caller's host memory
   (see "Host memory"; its dtype converts to the input's as there, and a rank-0
   view counts as shape [1]). */
typedef struct AionInput {
    const char* name;
    DLTensor view;
} AionInput;

/* Run the model on `inputs` (`input_count` of them; `inputs` may be NULL when
   0). The run reads them only during the call, in place when a view already is
   what the input stores (its dtype, row-major, aligned to its element) and
   otherwise converted in one copy; the session holds nothing of them after.
   Do not write them while the call runs.
   - An input not given is zeros (an error when the model was loaded with
     auto_init_inputs = 0). Position controls not given follow the session's
     position (see AionLoadModelOptions.auto_positions).
   - Recurrent state is not given here: the session carries it, from zeros or
     from aion_session_set_state. */
AION_API AionStatus aion_session_run(AionSession* s, const AionInput* inputs, size_t input_count);
/* Set the value recurrent-state input `name` starts the next run from, copied
   in from host memory `value`: a KV cache restored, or shared from another
   session's state output, or a stream's first carry. Its shape sets the state's
   size; later runs carry the state on from there. */
AION_API AionStatus aion_session_set_state(AionSession* s, const char* name, const DLTensor* value);
/* Zero all recurrent (io-aliased) input state, e.g. KV caches and LSTM h/c,
   drop a value set with aion_session_set_state and not yet run from, and rewind
   the position. Use between independent sequences. */
AION_API AionStatus aion_session_reset_state(AionSession* s);
/* Declare a sequence-cache policy for an io-aliased recurrent-state input by
   name, so the runtime can size its state slot on demand instead of the caller
   pre-allocating the maximum. kind: 0=none (fixed), 1=growable, 2=rolling.
   Growable uses initial/growth_numerator/growth_denominator/max_capacity; rolling
   uses retained_history_tokens, the prior positions the model needs kept (physical
   capacity is the runtime's business). Unused fields are ignored per kind. */
AION_API AionStatus aion_session_set_state_input_policy(AionSession* s, const char* name, uint32_t kind, uint64_t initial_capacity_tokens, uint64_t growth_numerator, uint64_t growth_denominator, uint64_t max_capacity_tokens, uint64_t retained_history_tokens);
/* The most recent run's output `name`, as a host snapshot the caller owns
   (release with aion_tensor_destroy). Later runs never change it: fetch again
   after each run for the new value. */
AION_API AionStatus aion_session_output_tensor(AionSession* s, const char* name, AionTensor** out_tensor);

/* Tokens consumed so far by position auto-management (0 when disabled). */
AION_API AionStatus aion_session_position(const AionSession* s, uint64_t* out_tokens);
/* Overwrite the auto-tracked position (session restore / rollback). */
AION_API AionStatus aion_session_set_position(AionSession* s, uint64_t tokens);

// -----------------------------------------------------------------------------
// Model authoring (Builder -> compile / export)
//
// Build a computation graph in code, then either compile it to a runnable model
// in-process (`aion_builder_compile`, giving an AionModel to run sessions on)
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
    AION_UNARY_EXP = 7,
    AION_UNARY_ABS = 8,
    AION_UNARY_SIN = 9,
    AION_UNARY_COS = 10,
    AION_UNARY_ROUND = 11,  // halves to even
    AION_UNARY_FLOOR = 12,
} AionUnaryOp;

typedef enum AionPoolKind {
    AION_POOL_MAX = 0,
    AION_POOL_AVG = 1,           // padding counts as zeros
    AION_POOL_AVG_UNPADDED = 2,  // padding does not count
} AionPoolKind;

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
    AION_BINARY_MAX = 11,
    AION_BINARY_MIN = 12,
} AionBinaryOp;

typedef enum AionDimOp {
    AION_DIM_ADD = 0,
    AION_DIM_SUB = 1,
    AION_DIM_MUL = 2,
    AION_DIM_FLOOR_DIV = 3,
    AION_DIM_MAX = 4,
} AionDimOp;

/* MEAN takes floats only. An i32 SUM wraps. */
typedef enum AionReduceOp {
    AION_REDUCE_SUM = 0,
    AION_REDUCE_MEAN = 1,
    AION_REDUCE_MAX = 2,
    AION_REDUCE_MIN = 3,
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
    AION_OP_CONV1D = 7,
    AION_OP_CONV2D = 8,
    AION_OP_COPY = 9,
    AION_OP_ROPE1D = 10,
    AION_OP_SEQUENCE_APPEND = 11,
    AION_OP_REDUCE = 12,
    AION_OP_CONCAT = 13,
    AION_OP_RESHAPE = 14,
    AION_OP_SQUEEZE = 15,
    AION_OP_UNSQUEEZE = 16,
    AION_OP_PERMUTE = 17,
    AION_OP_SLICE = 18,
    AION_OP_PAD = 19,
    AION_OP_RFFT = 20,
    AION_OP_STFT = 21,
    AION_OP_CAST = 22,
    AION_OP_ARGMAX = 23,
    AION_OP_SCATTER = 24,  // data, indices, updates; attributes in `gather`
    AION_OP_GATHER = 25,
    AION_OP_DIM = 26,
    AION_OP_IOTA = 27,
    AION_OP_POOL2D = 28,
    AION_OP_WHERE = 29,
} AionOp;

// Keys a query may attend to. AION_ATTENTION_UNBOUNDED on a side means no limit;
// chunk > 0 anchors the interval at the query's chunk start instead of the query.
#define AION_ATTENTION_UNBOUNDED 0xFFFFFFFFu
typedef struct AionAttentionWindow {
    uint32_t left;
    uint32_t right;
    uint32_t chunk;
} AionAttentionWindow;

// Per-op attributes. Only the member matching AionOpSpec.op is read;
// AION_OP_DIM and AION_OP_IOTA, which have none of their own, read `argmax`.
typedef union AionOpAttr {
    struct { AionPoolKind kind; size_t kernel_h, kernel_w, stride_h, stride_w, dilation_h, dilation_w, pad_top, pad_bottom, pad_left, pad_right; uint32_t ceil_mode; } pool2d;
    struct { float alpha; } matmul;  // alpha * (a @ b)
    struct { AionBinaryOp op; } elemwise;
    struct { AionUnaryOp op; } unary;
    struct { int32_t axis; } softmax;
    struct { float eps; const size_t* normalized_shape; size_t normalized_shape_len; } norm;
    // Inputs q, k, v, then each optional one whose flag is set, in this order:
    // query_positions [B, L_q] i32, kv_lengths [B] i32, rel [B, H_q, L_q, P] f32,
    // bias [1|B, 1|H_q, L_q, T] f32. Without positions query l is at T - L_q + l.
    // A score is (q.k + rel[.., rel_zero_index + key - query]) * scale, softcapped,
    // plus bias; a rel offset outside [0, P) adds nothing.
    struct {
        float scale;
        AionAttentionWindow window;
        float attn_logits_soft_cap;
        uint8_t has_query_positions;
        uint8_t has_kv_lengths;
        uint8_t has_rel;
        uint8_t has_bias;
        size_t rel_zero_index;
    } attention;
    struct { size_t stride; size_t dilation; size_t pad_left; size_t pad_right; size_t groups; AionPadMode pad_mode; } conv1d;
    struct { size_t stride_h; size_t stride_w; size_t dilation_h; size_t dilation_w; size_t pad_top; size_t pad_bottom; size_t pad_left; size_t pad_right; size_t groups; AionPadMode pad_mode; } conv2d;
    struct { float base_frequency; float scale_factor; float rope_proportion; } rope1d;
    struct { AionReduceOp op; int32_t axis; uint8_t has_axis; } reduce;
    struct { int32_t axis; } concat;
    struct { const AionDim* shape; size_t shape_len; } reshape;
    struct { int32_t axis; uint8_t has_axis; } squeeze;
    struct { int32_t axis; } unsqueeze;
    struct { const AionDim* starts; const AionDim* lens; size_t len; } slice;
    struct { size_t n_fft; size_t hop_length; uint8_t center; } stft;
    struct { AionDType to_dtype; } cast;
    struct { int32_t axis; } argmax;
    struct { int32_t axis; size_t batch_dims; } gather;
    // Output axis i is input axis perm[i]; len is the rank.
    struct { const size_t* perm; size_t len; } permute;
    // Axis i grows by before[i] and after[i]; REFLECT needs both below the axis size.
    struct { const size_t* before; const size_t* after; size_t len; AionPadMode mode; } pad;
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
AION_API AionStatus aion_builder_name(AionBuilder* b, AionValueId value, const char* name);

// Bind host memory `view` as a weight of `*dtype`, or of the view's own dtype when
// `dtype` is NULL (float64 and bfloat16 as f32, int64 as i32).
//
// `name` is the weight's key in the package, qualified by the open scopes
// (`layers.3/attn/weight`): load- and swap-by-name look weights up by it. NULL
// gives a positional name (`param@<id>`), which shifts when construction order
// changes, so name anything you mean to look up.
//
// On success the builder OWNS `view`, as a DLPack consumer: it calls
// `view->deleter` (when non-null) once nothing needs the memory any more. On
// failure ownership stays with the caller. `view->version.major` must be 1. Aion
// never writes the memory. How long it is read depends on the dtype:
//   - Unquantized, when the view already is that dtype, row-major and aligned to
//     its element: borrowed, not copied. Its memory must stay unchanged until the
//     deleter runs, once the builder and every model compiled from it are done.
//   - Unquantized otherwise: converted in one copy; the deleter runs before the
//     call returns.
//   - Quantized (q8_0; float views only): not read yet. Its blocks run along
//     the axis the ops reading it contract over, so it is read -- a chunk at a
//     time, converted to f32, never whole -- when the first such op is added (or at
//     compile/export, along the matmul-B axis, if none is), and released right
//     after, or when the builder is destroyed if nothing read it. A later reader
//     that disagrees on the axis fails where it is added. The axis may have any
//     length: one that ends inside a block is stored with that block zero-filled.
AION_API AionStatus aion_builder_param(AionBuilder* b, DLManagedTensorVersioned* view, const AionDType* dtype, const char* name, AionValueId* out_value);


// Scopes nest, so a module tree produces `state_dict`-style parameter paths.
// begin_* hands back the depth it opened at; pass that to end_scope, which closes
// every scope at or below it (so an early return cannot leak a level).
AION_API AionStatus aion_builder_begin_scope(AionBuilder* b, const char* name, size_t* out_depth);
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
// The lengths of a value's axes. Rebuild a shape out of these, not the sizes above, and
// an axis that is free stays free.
AION_API AionStatus aion_builder_value_dims(const AionBuilder* b, AionValueId value, AionDim* out_dims, size_t out_rank);
// The free length an input declared as `name` (aion_builder_add_dim_symbol).
AION_API AionStatus aion_builder_dim_named(const AionBuilder* b, const char* name, AionDim* out_dim);
// Arithmetic on lengths, for a view whose shape follows from another: merging two free
// axes multiplies them, the last step of a free axis starts at its length less 1.
AION_API AionStatus aion_builder_dim_op(AionBuilder* b, AionDimOp op, AionDim lhs, AionDim rhs, AionDim* out_dim);
// A length as text: "12", "T", "(T + 1) // 2".
AION_API AionStatus aion_builder_dim_text(const AionBuilder* b, AionDim dim, char* buf, size_t cap, size_t* out_len);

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
AION_API AionStatus aion_builder_compile(AionBuilder* b, AionDeviceKind device_kind, uint32_t device_index, AionModel** out_model);
AION_API AionStatus aion_builder_export_path(AionBuilder* b, const char* path);
AION_API AionStatus aion_builder_export_path_absolute(AionBuilder* b, const char* path);

#ifdef __cplusplus
}
#endif
