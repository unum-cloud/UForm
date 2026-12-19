/**
 *  @file src/encoder/vram_products_nvidia_e4m3.cu
 *  @author Ash Vardanian
 *  @date December 19, 2026
 *  @brief The @c uform_products_nvidia bundle of a build whose @c UFORM_ENCODER_DTYPES keeps E4M3:
 *      every product of @c vram_products_nvidia.cuh , plus the E4M3 products of the inference twin,
 *      which CMake compiles in place of @c vram_products_nvidia.cu .
 *
 *  The twin's activations carry one scale per token and its weights one descale each. Each entry
 *  is one composition of NumKong's own kernels: the E4M3 product into Float32, its rescale, then
 *  SwiGLU, the residual sum or the QK-norm and rotation, rounded once; V alone rounds through
 *  BFloat16 first, as the split path does.
 */
#include <cstdint> // `std::uint32_t`

#include <bit> // `std::bit_cast` — the rescale's powers of two

#include "encoder/vram_products_nvidia.cuh" // the products every build shares, and NumKong's E4M3 helpers

#if (defined(__CUDA_ARCH_FAMILY_SPECIFIC__) && __CUDA_ARCH_FAMILY_SPECIFIC__ >= 1200 && \
     __CUDA_ARCH_FAMILY_SPECIFIC__ < 1300) ||                                           \
    (defined(__CUDA_ARCH_SPECIFIC__) && __CUDA_ARCH_SPECIFIC__ >= 1200 && __CUDA_ARCH_SPECIFIC__ < 1300)

/** The power of two scaling an E4M3 sum: consumer Blackwell's FP8 MMA multiplies the codes as
 *  they are. */
static constexpr int e4m3_product_exponent_k = 0;

/** One 32-deep step of E4M3 products, as @c nk_cross_tile_e4m3_blackwellrtx_ takes it. */
static __device__ __forceinline__ void multiply_e4m3(nk_fui32_t accumulators[4][8][4], nk_u32_t const a[4][4],
                                                     nk_u32_t const b[8][2]) noexcept {
    nk_dots_e4m3_multiply_blackwellrtx_(accumulators, a, b);
}

#else

/** The power of two scaling an E4M3 sum: Ampere's F16 MMA multiplies codes widened at 2⁻⁸ each,
 *  so a sum is the product over 2¹⁶. */
static constexpr int e4m3_product_exponent_k = 16;

/** One 32-deep step of E4M3 products, as @c nk_cross_tile_e4m3_ampere_ takes it. */
static __device__ __forceinline__ void multiply_e4m3(nk_fui32_t accumulators[4][8][4], nk_u32_t const a[4][4],
                                                     nk_u32_t const b[8][2]) noexcept {
    nk_dots_e4m3_multiply_ampere_(accumulators, a, b);
}

#endif // the consumer Blackwell family, by family or by its specific codes

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890

/** E4M3 from Float32, saturating, in Ada's one instruction. */
[[nodiscard]] static __device__ __forceinline__ nk_e4m3_t narrowed_e4m3(f32_t value) noexcept {
    nk_e4m3_t narrow {};
    nk_f32_to_e4m3_ada_(&value, &narrow);
    return narrow;
}

#else

/** E4M3 from Float32, saturating, in SIMT arithmetic before Ada's conversions. */
[[nodiscard]] static __device__ __forceinline__ nk_e4m3_t narrowed_e4m3(f32_t value) noexcept {
    nk_e4m3_t narrow {};
    nk_f32_to_e4m3_simt_(&value, &narrow);
    return narrow;
}

#endif // __CUDA_ARCH__ >= 890

[[nodiscard]] static __device__ __forceinline__ f32_t widened(nk_bf16_t value) noexcept {
    f32_t wide = 0;
    nk_bf16_to_f32_simt_(&value, &wide);
    return wide;
}

/** One token's rescale of its E4M3 sums: its scale, the weight's descale and 2^ @p sum_exponent
 *  as three factors of one sign, so no partial product leaves Float32 if the result is finite. */
struct rescale_t {
    f32_t first = 1, second = 1, third = 1;

    __device__ rescale_t(f32_t descale, f32_t token_scale, int sum_exponent) noexcept {
        int descale_exponent = 0, token_exponent = 0;
        f32_t const mantissa = std::frexp(descale, &descale_exponent) * std::frexp(token_scale, &token_exponent);
        int const exponent = descale_exponent + token_exponent + sum_exponent, third_exponent = exponent / 3;
        first = mantissa * power_of_two(third_exponent), second = power_of_two(third_exponent);
        third = power_of_two(exponent - 2 * third_exponent);
    }

    /** @p sum rescaled plus @p addend in one rounding; @c -0 adds nothing, not even to a negative
     *  zero. */
    [[nodiscard]] __device__ f32_t operator()(f32_t sum, f32_t addend = -0.0f) const noexcept {
        return std::fma(sum * first * second, third, addend);
    }

  private:
    /** 2^ @p exponent , for the thirds of a product's exponent, which stay normal. */
    [[nodiscard]] static __device__ f32_t power_of_two(int exponent) noexcept {
        return std::bit_cast<f32_t>(static_cast<std::uint32_t>(exponent + 127) << 23);
    }
};

/**
 *  @brief SwiGLU over the E4M3 @c a · Bᵀ , B the gate and up rows interleaved: @p silu_up
 *      @b [tokens,ffn] takes SiLU of each gate times its up, both rescaled by @p token_scales and
 *      @p descale in Float32, rounded once to BFloat16.
 *
 *  __grid_size__ @c [tiles,1,1] of 128 threads, 48 KiB of static shared memory.
 */
extern "C" __global__ void __launch_bounds__(nk_cross_threads_ampere_k, 1)
    uform_swiglu_product_e4m3_kernel(e4m3r2_view_t a, b8r1_view_t packed, f32r1_view_t token_scales,
                                     f32r1_view_t descale, bf16r2_span_t silu_up) {
    __shared__ __align__(128) nk_cross_shared_ampere_t shared;
    nk_fui32_t accumulators[4][8][4];
    tile_position_t position;
    nk_cross_tile_arguments_t const arguments = product_arguments(a, packed, 2 * silu_up.extent(1));
    std::size_t const rows = arguments.rows_end;
    f32_t const weight_descale = descale[0];
    for (nk_size_t tile = blockIdx.x; tile < arguments.tiles; tile += gridDim.x) {
        mainloop<multiply_e4m3>(&shared, &arguments, tile, accumulators, &position);
        __syncthreads(); // every warp's last fragment reads of the ring retire before it stages the tile
        for_each_row(position, rows, [&](std::size_t token, unsigned row_tile, unsigned half, unsigned row) {
            rescale_t const rescaled {weight_descale, token_scales[token], e4m3_product_exponent_k};
#pragma unroll 8
            for (unsigned column_tile = 0; column_tile != 8; ++column_tile) {
                unsigned const feature =
                    static_cast<unsigned>(pair_column(position, column_tile) - position.first_column) / 2;
                nk_fui32_t const* const pair = accumulators[row_tile][column_tile] + half * 2;
                f32_t const gate = rescaled(pair[0].f), up = rescaled(pair[1].f);
                stage<staged_columns_k>(&shared, 0, row, feature,
                                        narrowed(nk_swiglu_scaled_cuda_(gate, 1.0f, up, 1.0f)));
            }
        });
        __syncthreads();
        unstage<staged_columns_k>(&shared, 0, silu_up, position.first_row, position.first_column / 2, rows);
    }
}

/**
 *  @brief The E4M3 @c a · Bᵀ rescaled by @p token_scales and @p descale , plus the BFloat16
 *      @p residual , into the BFloat16 @p output of the same shape, rounded once.
 *
 *  __grid_size__ @c [tiles,1,1] of 128 threads, 48 KiB of static shared memory.
 */
extern "C" __global__ void __launch_bounds__(nk_cross_threads_ampere_k, 1)
    uform_residual_product_e4m3_kernel(e4m3r2_view_t a, b8r1_view_t packed, f32r1_view_t token_scales,
                                       f32r1_view_t descale, bf16r2_view_t residual, bf16r2_span_t output) {
    __shared__ __align__(128) nk_cross_shared_ampere_t shared;
    nk_fui32_t accumulators[4][8][4];
    tile_position_t position;
    nk_cross_tile_arguments_t const arguments = product_arguments(a, packed, output.extent(1));
    f32_t const weight_descale = descale[0];
    for (nk_size_t tile = blockIdx.x; tile < arguments.tiles; tile += gridDim.x) {
        mainloop<multiply_e4m3>(&shared, &arguments, tile, accumulators, &position);
        drain_sums(&shared, accumulators, position, arguments.rows_end,
                   [&](std::size_t token, std::size_t column, f32_t const* sums) {
                       rescale_t const rescaled {weight_descale, token_scales[token], e4m3_product_exponent_k};
                       nk_bf16_t residuals[4], values[4];
                       std::memcpy(residuals, aligned<8>(&residual[token, column]), sizeof(residuals));
#pragma unroll 4
                       for (unsigned index = 0; index != 4; ++index)
                           values[index] = narrowed(rescaled(sums[index], widened(residuals[index])));
                       std::memcpy(aligned<8>(&output[token, column]), values, sizeof(values));
                   });
    }
}

/**
 *  @brief The E4M3 Q|K|V product @b [tokens,3·hidden] of @c a · Bᵀ into @p qkv , B each head's
 *      channels @c k and @c k+64 interleaved, each sum rescaled by @p token_scales and @p descale .
 *
 *  Each Q and K head is unit-RMS-normalized and rotated by its M-RoPE angles before one rounding
 *  to E4M3. Each V head rounds through BFloat16 first, as the split path's cast does, which keeps
 *  the twin's encodings closest to the BFloat16 tower's.
 *
 *  __grid_size__ @c [tiles,1,1] of 128 threads, 48 KiB of static shared memory.
 */
extern "C" __global__ void __launch_bounds__(nk_cross_threads_ampere_k, 1)
    uform_qk_norm_rope_product_e4m3_kernel(e4m3r2_view_t a, b8r1_view_t packed, f32r1_view_t token_scales,
                                           f32r1_view_t descale, rope_grids_t angles, i16r2_view_t coords,
                                           f32_t epsilon, e4m3r2_span_t qkv) {
    __shared__ __align__(128) nk_cross_shared_ampere_t shared;
    nk_fui32_t accumulators[4][8][4];
    tile_position_t position;
    nk_cross_tile_arguments_t const arguments = product_arguments(a, packed, qkv.extent(1));
    std::size_t const rows = arguments.rows_end;
    std::size_t const normalized_heads = 2 * qkv.extent(1) / (3 * head_width_k);
    f32_t const weight_descale = descale[0];
    for (nk_size_t tile = blockIdx.x; tile < arguments.tiles; tile += gridDim.x) {
        mainloop<multiply_e4m3>(&shared, &arguments, tile, accumulators, &position);
        for_each_row(position, rows, [&](std::size_t token, unsigned row_tile, unsigned half, unsigned) {
            rescale_t const rescaled {weight_descale, token_scales[token], e4m3_product_exponent_k};
#pragma unroll 8
            for (unsigned column_tile = 0; column_tile != 8; ++column_tile) {
                nk_fui32_t* const pair = accumulators[row_tile][column_tile] + half * 2;
                pair[0].f = rescaled(pair[0].f), pair[1].f = rescaled(pair[1].f);
            }
        });
        bool const normalized = position.first_column / head_width_k < normalized_heads;
        f32_t scales[4][2] = {{1, 1}, {1, 1}, {1, 1}, {1, 1}}, factors[4][2] = {{1, 1}, {1, 1}, {1, 1}, {1, 1}};
        __syncthreads(); // every warp's last fragment reads of the ring retire before it holds the sums
        if (normalized) head_inverse_rms(&shared, accumulators, position, rows, epsilon, scales, factors);
        for_each_row(position, rows, [&](std::size_t token, unsigned row_tile, unsigned half, unsigned row) {
#pragma unroll 8
            for (unsigned column_tile = 0; column_tile != 8; ++column_tile) {
                u32_t const rotary_pair =
                    static_cast<u32_t>(pair_column(position, column_tile) - position.first_column) / 2;
                nk_fui32_t const* const pair = accumulators[row_tile][column_tile] + half * 2;
                f32_t low = pair[0].f, high = pair[1].f;
                if (normalized) {
                    f32_t sine = 0, cosine = 0;
                    sincosf(ue::rope_angle(rotary_pair, coords, token, angles), &sine, &cosine);
                    f32_t const factor = factors[row_tile][half];
                    low *= factor, high *= factor;
                    f32_t const rotated = low * cosine - high * sine;
                    high = low * sine + high * cosine, low = rotated;
                }
                else low = widened(narrowed(low)), high = widened(narrowed(high));
                stage<head_width_k>(&shared, 0, row, rotary_pair, narrowed_e4m3(low));
                stage<head_width_k>(&shared, 0, row, rotary_pair + head_width_k / 2, narrowed_e4m3(high));
            }
        });
        __syncthreads();
        unstage<head_width_k>(&shared, 0, qkv, position.first_row, position.first_column, rows);
    }
}
