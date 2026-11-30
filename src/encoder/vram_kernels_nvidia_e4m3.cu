/**
 *  @file src/encoder/vram_kernels_nvidia_e4m3.cu
 *  @author Ash Vardanian
 *  @date November 30, 2026
 *  @brief The @c uform_encoder_nvidia bundle of a build whose @c UFORM_ENCODER_DTYPES keeps E4M3:
 *      every kernel of @c vram_kernels_nvidia.cuh , plus the E4M3 quantize and rescale kernels,
 *      which CMake compiles in place of @c vram_kernels_nvidia.cu .
 */
#include "encoder/vram_kernels_nvidia.cuh" // the kernels every build shares

/** The body of both quantize kernels: one block of @ref entries_block_threads_k per token. */
template <typename value_type_>
static __device__ void quantize_tokens_(nk::tensor_view<value_type_, 2> values, e4m3r2_span_t shadow,
                                        f32r1_span_t token_scales) noexcept {
    __shared__ f32_t partials[entries_block_threads_k];
    std::size_t const token = blockIdx.x;
    vram_scalars_t const scalars;
    partials[threadIdx.x] = ue::token_largest(values, token, threadIdx.x, blockDim.x, scalars);
    __syncthreads();
    for (unsigned half = entries_block_threads_k / 2; half != 0; half /= 2) {
        if (threadIdx.x < half) partials[threadIdx.x] = std::fmax(partials[threadIdx.x], partials[threadIdx.x + half]);
        __syncthreads();
    }
    f32_t const scale = ue::quantize_token(values, shadow, token, partials[0], threadIdx.x, blockDim.x, scalars);
    if (threadIdx.x == 0u) token_scales[token] = scale;
}

/** __grid_size__ @c [tokens,1,1] with @ref entries_block_threads_k threads, one block per token. */
extern "C" __global__ void uform_quantize_bf16_tokens_kernel(bf16r2_view_t values, e4m3r2_span_t shadow,
                                                             f32r1_span_t token_scales) {
    quantize_tokens_(values, shadow, token_scales);
}

/** __grid_size__ @c [tokens,1,1] with @ref entries_block_threads_k threads, one block per token. */
extern "C" __global__ void uform_quantize_f32_tokens_kernel(f32r2_view_t values, e4m3r2_span_t shadow,
                                                            f32r1_span_t token_scales) {
    quantize_tokens_(values, shadow, token_scales);
}

/** __grid_size__ grid-stride over cells. */
extern "C" __global__ void uform_rescale_tokens_kernel(f32r2_view_t products, f32r1_view_t token_scales,
                                                       f32_t weight_descale, bf16r2_view_t residual,
                                                       bf16r2_span_t values) {
    ue::rescale_tokens_cells(products, token_scales, weight_descale, residual, values, stride_first_(), stride_step_(),
                             vram_scalars_t {});
}
