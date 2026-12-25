/* SPDX-License-Identifier: Apache-2.0 */
/* Minimal Aion C ABI declarations for CFFI (API mode).

   This is intentionally macro-free and self-contained so CFFI/pycparser can
   parse it reliably.

   NOTE: This header is for *FFI parsing only*. The actual C compilation still
   includes the real `include/aion.h` via `set_source()`.
*/

/* DLPack v1.3 (include/dlpack/dlpack.h), the types this binding uses, declared as
   that header declares them (tools/check_ffi_header.py compares the two). */
typedef struct {
  uint32_t major;
  uint32_t minor;
} DLPackVersion;

typedef enum {
  kDLCPU = 1,
  kDLCUDA = 2,
  kDLCUDAHost = 3,
  kDLOpenCL = 4,
  kDLVulkan = 7,
  kDLMetal = 8,
  kDLVPI = 9,
  kDLROCM = 10,
  kDLROCMHost = 11,
  kDLExtDev = 12,
  kDLCUDAManaged = 13,
  kDLOneAPI = 14,
  kDLWebGPU = 15,
  kDLHexagon = 16,
  kDLMAIA = 17,
  kDLTrn = 18,
} DLDeviceType;

typedef struct {
  DLDeviceType device_type;
  int32_t device_id;
} DLDevice;

typedef enum {
  kDLInt = 0U,
  kDLUInt = 1U,
  kDLFloat = 2U,
  kDLOpaqueHandle = 3U,
  kDLBfloat = 4U,
  kDLComplex = 5U,
  kDLBool = 6U,
  kDLFloat8_e3m4 = 7U,
  kDLFloat8_e4m3 = 8U,
  kDLFloat8_e4m3b11fnuz = 9U,
  kDLFloat8_e4m3fn = 10U,
  kDLFloat8_e4m3fnuz = 11U,
  kDLFloat8_e5m2 = 12U,
  kDLFloat8_e5m2fnuz = 13U,
  kDLFloat8_e8m0fnu = 14U,
  kDLFloat6_e2m3fn = 15U,
  kDLFloat6_e3m2fn = 16U,
  kDLFloat4_e2m1fn = 17U,
} DLDataTypeCode;

typedef struct {
  uint8_t code;
  uint8_t bits;
  uint16_t lanes;
} DLDataType;

typedef struct {
  void* data;
  DLDevice device;
  int32_t ndim;
  DLDataType dtype;
  int64_t* shape;
  int64_t* strides;
  uint64_t byte_offset;
} DLTensor;

typedef struct DLManagedTensor {
  DLTensor dl_tensor;
  void * manager_ctx;
  void (*deleter)(struct DLManagedTensor * self);
} DLManagedTensor;

typedef struct DLManagedTensorVersioned {
  DLPackVersion version;
  void *manager_ctx;
  void (*deleter)(struct DLManagedTensorVersioned *self);
  uint64_t flags;
  DLTensor dl_tensor;
} DLManagedTensorVersioned;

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

typedef struct AionGpuOptions {
    AionGpuPower power;
    AionGpuBackend backend;
    int32_t adapter_index;
} AionGpuOptions;

uint32_t aion_version_major(void);
uint32_t aion_version_minor(void);
uint32_t aion_version_patch(void);

const char* aion_status_string(AionStatus status);

// Borrowed diagnostic text is valid until the next operation on this context.
// phase: 0=none, 1=validation, 2=lowering, 3=execution.
typedef struct AionDiagnostic {
    uint32_t phase;
    uint32_t output_value;
    const char* code;
    size_t code_len;
    const char* operation;
    size_t operation_len;
} AionDiagnostic;
AionStatus aion_last_diagnostic(AionDiagnostic* out);

AionStatus aion_last_error_message(char* buf, size_t cap, size_t* out_len);

AionStatus aion_context_create_cpu(size_t thread_count, size_t lanes, AionContext** out_ctx);
AionStatus aion_context_create(
    size_t thread_count,
    size_t lanes,
    const AionGpuOptions* gpus,
    size_t gpu_count,
    AionContext** out_ctx);
void aion_context_destroy(AionContext* ctx);

/* aion_gpu_use_linked is deliberately absent: it references wgpu-native, which
   this extension never links (tools/check_ffi_header.py skips it). */
AionStatus aion_gpu_load(const char* path);

typedef enum AionGpuAdapterKind {
    AION_GPU_ADAPTER_UNKNOWN = 0,
    AION_GPU_ADAPTER_DISCRETE = 1,
    AION_GPU_ADAPTER_INTEGRATED = 2,
    AION_GPU_ADAPTER_CPU = 3,
} AionGpuAdapterKind;

typedef struct AionGpuAdapterInfo {
    char name[128];
    uint32_t vendor_id;
    AionGpuBackend backend;
    AionGpuAdapterKind kind;
    uint8_t supported;
    uint8_t _pad[3];
} AionGpuAdapterInfo;

AionStatus aion_gpu_adapters(AionGpuAdapterInfo* out, size_t cap, size_t* out_count);

void aion_tensor_destroy(AionTensor* t);


AionDType aion_tensor_dtype(const AionTensor* t);
size_t aion_tensor_rank(const AionTensor* t);
AionStatus aion_tensor_shape(const AionTensor* t, size_t* out_dims, size_t out_rank);

AionStatus aion_tensor_read(const AionTensor* t, const DLTensor* dst);
AionStatus aion_tensor_to_dlpack(const AionTensor* t, DLManagedTensorVersioned** out);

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

typedef struct AionDim {
    size_t size;
    uint32_t formula;
} AionDim;

AionStatus aion_model_load_path(AionContext* ctx, const char* path, const AionLoadModelOptions* opts, AionModel** out_model);
AionStatus aion_model_load_path_absolute(AionContext* ctx, const char* absolute_path, const AionLoadModelOptions* opts, AionModel** out_model);
AionStatus aion_model_load_bytes(
    AionContext* ctx,
    const uint8_t* bytes,
    size_t len,
    void (*release)(void* owner),
    void* owner,
    const AionLoadModelOptions* opts,
    AionModel** out_model);
void aion_model_destroy(AionModel* m);

size_t aion_model_input_count(const AionModel* m);
size_t aion_model_output_count(const AionModel* m);

AionStatus aion_model_input_name(const AionModel* m, size_t index, char* buf, size_t cap, size_t* out_len);
AionStatus aion_model_output_name(const AionModel* m, size_t index, char* buf, size_t cap, size_t* out_len);

AionStatus aion_model_input_dtype(const AionModel* m, size_t index, AionDType* out_dtype);
AionStatus aion_model_input_rank(const AionModel* m, size_t index, size_t* out_rank);
AionStatus aion_model_output_dtype(const AionModel* m, size_t index, AionDType* out_dtype);
AionStatus aion_model_output_rank(const AionModel* m, size_t index, size_t* out_rank);
AionStatus aion_model_input_dims(const AionModel* m, size_t index, AionDim* out_dims, size_t out_rank);
AionStatus aion_model_output_dims(const AionModel* m, size_t index, AionDim* out_dims, size_t out_rank);
AionStatus aion_model_dim_text(const AionModel* m, AionDim dim, char* buf, size_t cap, size_t* out_len);
AionStatus aion_model_output_is_state(const AionModel* m, size_t index, uint8_t* out_is_state);

AionStatus aion_session_create(AionModel* m, AionSession** out_session);
void aion_session_destroy(AionSession* s);
typedef struct AionInput {
  const char* name;
  DLTensor view;
} AionInput;
AionStatus aion_session_run(AionSession* s, const AionInput* inputs, size_t input_count);
AionStatus aion_session_set_state(AionSession* s, const char* name, const DLTensor* value);
AionStatus aion_session_reset_state(AionSession* s);
AionStatus aion_session_set_state_input_policy(AionSession* s, const char* name, uint32_t kind, uint64_t initial_capacity_tokens, uint64_t growth_numerator, uint64_t growth_denominator, uint64_t max_capacity_tokens, uint64_t retained_history_tokens);
AionStatus aion_session_output_tensor(AionSession* s, const char* name, AionTensor** out_tensor);
AionStatus aion_session_position(const AionSession* s, uint64_t* out_tokens);
AionStatus aion_session_set_position(AionSession* s, uint64_t tokens);

/* Model authoring (Builder -> compile / export). */

typedef struct AionBuilder AionBuilder;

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
    AION_UNARY_ROUND = 11,
    AION_UNARY_FLOOR = 12,
} AionUnaryOp;

typedef enum AionPoolKind {
    AION_POOL_MAX = 0,
    AION_POOL_AVG = 1,
    AION_POOL_AVG_UNPADDED = 2,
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
    AION_OP_SCATTER = 24,
    AION_OP_GATHER = 25,
    AION_OP_DIM = 26,
    AION_OP_IOTA = 27,
    AION_OP_POOL2D = 28,
    AION_OP_WHERE = 29,
} AionOp;

typedef struct AionAttentionWindow {
    uint32_t left;
    uint32_t right;
    uint32_t chunk;
} AionAttentionWindow;

typedef union AionOpAttr {
    struct { AionPoolKind kind; size_t kernel_h, kernel_w, stride_h, stride_w, dilation_h, dilation_w, pad_top, pad_bottom, pad_left, pad_right; uint32_t ceil_mode; } pool2d;
    struct { float alpha; } matmul;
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

typedef struct AionOpSpec {
    AionOp op;
    const AionValueId* inputs;
    size_t inputs_len;
    AionOpAttr attr;
} AionOpSpec;

AionStatus aion_builder_create(AionContext* ctx, AionBuilder** out_builder);
void aion_builder_destroy(AionBuilder* b);

AionStatus aion_builder_input(AionBuilder* b, AionDType dtype, size_t rank, const size_t* shape, AionValueId* out_value);
AionStatus aion_builder_name(AionBuilder* b, AionValueId value, const char* name);
AionStatus aion_builder_param(AionBuilder* b, DLManagedTensorVersioned* view, const AionDType* dtype, const char* name, AionValueId* out_value);
AionStatus aion_builder_begin_scope(AionBuilder* b, const char* name, size_t* out_depth);
AionStatus aion_builder_end_scope(AionBuilder* b, size_t depth);
AionStatus aion_builder_scope_path(const AionBuilder* b, char* buf, size_t cap, size_t* out_len);
AionStatus aion_builder_constant(AionBuilder* b, float value, AionValueId* out_value);
AionStatus aion_builder_filled_vec(AionBuilder* b, size_t dim, float fill, AionValueId* out_value);
AionStatus aion_builder_param_kind(const AionBuilder* b, AionValueId value, uint32_t* out_kind);
AionStatus aion_builder_value_name(const AionBuilder* b, AionValueId value, char* buf, size_t cap, size_t* out_len);
AionStatus aion_builder_has_param_named(const AionBuilder* b, const char* name, uint8_t* out_found);

AionStatus aion_builder_value_rank(const AionBuilder* b, AionValueId value, size_t* out_rank);
AionStatus aion_builder_value_shape(const AionBuilder* b, AionValueId value, size_t* out_dims, size_t out_rank);
AionStatus aion_builder_value_dtype(const AionBuilder* b, AionValueId value, AionDType* out_dtype);
AionStatus aion_builder_value_dims(const AionBuilder* b, AionValueId value, AionDim* out_dims, size_t out_rank);
AionStatus aion_builder_dim_named(const AionBuilder* b, const char* name, AionDim* out_dim);
AionStatus aion_builder_dim_op(AionBuilder* b, AionDimOp op, AionDim lhs, AionDim rhs, AionDim* out_dim);
AionStatus aion_builder_dim_text(const AionBuilder* b, AionDim dim, char* buf, size_t cap, size_t* out_len);

AionStatus aion_builder_op(AionBuilder* b, const AionOpSpec* spec, AionValueId* out_value);

typedef uint32_t AionRegionId;
AionStatus aion_builder_begin_region(AionBuilder* b);
AionStatus aion_builder_end_region(AionBuilder* b, const AionValueId* outputs, size_t outputs_len, AionRegionId* out_region);
AionStatus aion_builder_if(AionBuilder* b, AionValueId cond, AionRegionId then_region, AionRegionId else_region, AionValueId* out_value);
AionStatus aion_builder_topk(AionBuilder* b, AionValueId x, size_t k, int32_t axis, uint8_t largest, AionValueId* out_values, AionValueId* out_indices);
AionStatus aion_builder_loop(AionBuilder* b, const AionValueId* carried, size_t carried_len, AionRegionId body_region, size_t trip, size_t cond_carry, uint8_t has_cond_carry, uint8_t check_before, AionValueId* out_values);

AionStatus aion_builder_mark_output(AionBuilder* b, AionValueId value, const char* name);
AionStatus aion_builder_clear_outputs(AionBuilder* b);
AionStatus aion_builder_add_output_alias(AionBuilder* b, AionValueId input_value, AionValueId output_value);
AionStatus aion_builder_add_input_role(AionBuilder* b, AionValueId value, AionInputRoleKind kind, int32_t axis, uint8_t has_axis, const char* capacity_symbol, uint8_t zero_init, uint8_t allow_growable, uint32_t retained_history_tokens);
AionStatus aion_builder_add_dim_symbol(AionBuilder* b, AionValueId value, size_t axis, const char* name);
AionStatus aion_builder_add_metadata(AionBuilder* b, const char* key, const char* value);

AionStatus aion_builder_compile(AionBuilder* b, AionDeviceKind device_kind, uint32_t device_index, AionModel** out_model);
AionStatus aion_builder_export_path(AionBuilder* b, const char* path);
AionStatus aion_builder_export_path_absolute(AionBuilder* b, const char* path);

