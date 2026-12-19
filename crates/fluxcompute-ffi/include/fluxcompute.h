#ifndef FLUXCOMPUTE_H
#define FLUXCOMPUTE_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct FluxStorage FluxStorage;

enum FluxDType {
    FLUX_F32 = 0, FLUX_F16, FLUX_BF16, FLUX_I32, FLUX_I64, FLUX_U32, FLUX_U8, FLUX_BOOL
};
enum FluxBinaryOp { FLUX_ADD, FLUX_SUB, FLUX_MUL, FLUX_DIV, FLUX_SILU_BACKWARD, FLUX_SIGMOID_BACKWARD, FLUX_TANH_BACKWARD, FLUX_THRESHOLD_BACKWARD, FLUX_GELU_BACKWARD, FLUX_GELU_TANH_BACKWARD };
enum FluxUnaryOp { FLUX_RELU, FLUX_SIGMOID, FLUX_EXP, FLUX_LOG, FLUX_SQRT, FLUX_SIN, FLUX_COS, FLUX_SILU, FLUX_TANH, FLUX_NEG, FLUX_ABS, FLUX_RSQRT };
enum FluxReduceOp { FLUX_SUM, FLUX_MEAN };

typedef struct FluxView {
    const FluxStorage *storage;
    const int64_t *sizes;
    const int64_t *strides;
    size_t rank;
    int64_t storage_offset;
    uint32_t dtype;
} FluxView;

typedef struct FluxStats {
    uint64_t allocated_bytes;
    uint64_t reserved_bytes;
    uint64_t dispatches;
    uint64_t submissions;
} FluxStats;

/* Functions return zero on success. Error messages are thread-local.
 * Storage outputs are owned by the caller and must be released exactly once.
 * View descriptors and host memory are borrowed for the call only.
 * Shape/stride pointers may be null at rank zero. Host pointers may be null at byte count zero.
 * A storage referenced by a view or by another call must stay live for that call.
 */
const char *flux_last_error(void);
int32_t flux_storage_alloc(size_t len, FluxStorage **out);
void flux_storage_free(FluxStorage *storage);
int32_t flux_storage_write(const FluxStorage *storage, const uint8_t *bytes, size_t len);
int32_t flux_view_check(const FluxView *view);
int32_t flux_view_read(const FluxView *view, uint8_t *bytes, size_t len);
int32_t flux_cast_float(const FluxView *src, const FluxView *dst);
int32_t flux_copy_into_view_f32(const FluxView *src, const FluxView *dst);
int32_t flux_view_copy(const FluxView *src, const FluxStorage *dst);
int32_t flux_add_scalar_f32(const FluxView *view, float scalar, FluxStorage **out);
int32_t flux_storage_copy_prefix(const FluxStorage *src, const FluxStorage *dst);
int32_t flux_fill_f32(const FluxView *view, float scalar);
int32_t flux_gemm_f16(const FluxView *a,const FluxView *b,const FluxView *bias,float alpha,float beta,FluxStorage **out);
int32_t flux_bmm_f32(const FluxView *left, const FluxView *right, FluxStorage **out);
int32_t flux_mm_f32(const FluxView *left, const FluxView *right, FluxStorage **out);
int32_t flux_addmm_f32(const FluxView *bias, const FluxView *left, const FluxView *right,
                     float alpha, float beta, FluxStorage **out);
int32_t flux_mm_profiled_f32(const FluxView *left, const FluxView *right, FluxStorage **out, int64_t *gpu_ns);
int32_t flux_attention_training_available(void);
/* Three forward or six backward views. out[0] is null when unsupported. */
int32_t flux_attention_compact(const FluxView *views, float scale, uint32_t causal, uint32_t backward, FluxStorage **out);
int32_t flux_attention_f32(const FluxView *q, const FluxView *k, const FluxView *v, float scale,
                           uint32_t causal, FluxStorage **out, FluxStorage **prob);
int32_t flux_dropout_f32(const FluxView *input, const FluxView *saved, float scale, uint32_t threshold,
                         uint64_t seed, uint64_t call, FluxStorage **out, FluxStorage **mask);
int32_t flux_index_select_f32(const FluxView *input, const FluxView *index, size_t axis, uint32_t verified, FluxStorage **out);
int32_t flux_scatter_rows_f32(const FluxView *input, const FluxView *index, size_t rows, int64_t padding,
                              uint32_t by_freq, uint32_t verified, FluxStorage **out);
int32_t flux_log_softmax_f32(const FluxView*, const FluxView*, int64_t, FluxStorage**);
int32_t flux_nll_f32(const FluxView*, const FluxView*, const FluxView*, const FluxView*, const FluxView*,
                     int64_t, uint32_t, uint32_t, FluxStorage**, FluxStorage**);
int32_t flux_cat(const FluxView *views, size_t count, size_t axis, FluxStorage **out);
int32_t flux_compare(const FluxView*, const FluxView*, uint32_t, uint64_t, FluxStorage**);
int32_t flux_where(const FluxView*, const FluxView*, const FluxView*, float, FluxStorage**);
int32_t flux_gelu_f32(const FluxView *view, uint32_t approximate_tanh, FluxStorage **out);
int32_t flux_binary_f32(uint32_t op, const FluxView *left, const FluxView *right, float alpha, FluxStorage **out);
enum FluxUpdate { FLUX_SCALE, FLUX_SHIFT, FLUX_LERP, FLUX_ADDMUL, FLUX_ADDDIV };
int32_t flux_update_f32(uint32_t op, const FluxView *dst, const FluxView *a, const FluxView *b, float c);
int32_t flux_binary_scalar_f32(uint32_t op, const FluxView *view, float scalar, FluxStorage **out);
int32_t flux_unary_f32(uint32_t op, const FluxView *view, FluxStorage **out);
int32_t flux_reduce_axes_f32(uint32_t op, const FluxView *view, uint64_t mask, FluxStorage **out);
int32_t flux_reduce_f32(uint32_t op, const FluxView *view, FluxStorage **out);
int32_t flux_affine_norm_f32(const FluxView *x, const FluxView *w, const FluxView *b, float eps, FluxStorage *(*out)[3]);
int32_t flux_softmax_vjp_f32(const FluxView *y, const FluxView *g, FluxStorage **out);
int32_t flux_scan_f32(const FluxView *x, uint32_t axis, FluxStorage **out);
int32_t flux_flip_f32(const FluxView *x, uint64_t mask, FluxStorage **out);
int32_t flux_safe_softmax_f32(const FluxView *view, int64_t dim, FluxStorage **out);
int32_t flux_softmax_f32(const FluxView *view, int64_t dim, FluxStorage **out);
int32_t flux_device_available(void);
int32_t flux_device_initialized(void);
int32_t flux_device_synchronize(void);
int32_t flux_device_stats(FluxStats *out);

#ifdef __cplusplus
}
#endif

#endif
