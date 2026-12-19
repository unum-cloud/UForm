/**
 *  @file src/encoder/vram_products_nvidia.cuh
 *  @author Ash Vardanian
 *  @date December 18, 2026
 *  @brief The fused products of the Ampere-class tier: NumKong's tile mainloop over a packed
 *      weight, with an epilogue of UForm's own in place of NumKong's store.
 *
 *  They compile device-only into the @c uform_products_nvidia bundle, which each caller loads per
 *  device. Both bundle units include this header: @c vram_products_nvidia.cu alone, and
 *  @c vram_products_nvidia_e4m3.cu with the E4M3 products of the inference twin.
 *
 *  Four warps own a @b [128,128] output tile, and thread @c lane of warp @c warp holds accumulator
 *  @c element of row tile @c row_tile and column tile @c column_tile at
 *
 *  @verbatim
 *  row    = 64 · (warp >> 1) + 16 · row_tile + 8 · (element >> 1) + lane / 4
 *  column = 64 · (warp & 1) + 8 · column_tile + 2 · (lane & 3) + (element & 1)
 *  @endverbatim
 *
 *  so each thread holds columns @c 2j and @c 2j+1 of a row together. The SwiGLU product reads its
 *  gate and up rows interleaved that way, and the QK-norm product each head's channels @c k and
 *  @c k+64 , so a gate and its up, or a rotary pair, meet in one thread. Every epilogue writes the
 *  columns in their original order. Each product needs whole tiles of columns and never splits its
 *  depth, so its sums are the ones NumKong's own packed product makes.
 *
 *  The ring is idle once the mainloop ends. The QK-norm adds the two warps' halves of each 128-wide
 *  head through 1 KiB of it, and every epilogue stages its tile there, so each thread moves 16
 *  contiguous bytes of global memory at a time. Values cross the ring by representation, at byte
 *  offsets from the whole shared object.
 */
#pragma once
#include <cmath>   // `std::isfinite`
#include <cstring> // `std::memcpy`

#include <memory> // `std::assume_aligned`

#include <numkong/types.h> // `NUMKONG_TARGET_CUDA`, which the bundle turns off below

#undef NUMKONG_TARGET_CUDA
#define NUMKONG_TARGET_CUDA 0 // NumKong's entries ship in its own units; this bundle takes its device helpers
#undef NUMKONG_TARGET_AMPERE
#define NUMKONG_TARGET_AMPERE 0
#undef NUMKONG_TARGET_ADA
#define NUMKONG_TARGET_ADA 0
#undef NUMKONG_TARGET_BLACKWELLRTX
#define NUMKONG_TARGET_BLACKWELLRTX 0

#include <numkong/cast/ada.cuh>          // `nk_f32_to_e4m3_ada_`, for the E4M3 unit
#include <numkong/cast/ampere.cuh>       // `nk_f32_to_bf16_ampere_`
#include <numkong/dots/ampere.cuh>       // `nk_cross_prologue_ampere_`, `nk_dots_bf16_multiply_ampere_`
#include <numkong/dots/blackwellrtx.cuh> // `nk_dots_e4m3_multiply_blackwellrtx_`, for the E4M3 unit
#include <numkong/each/cuda.cuh>         // `nk_swiglu_scaled_cuda_`, `nk_each_rms_scale_f32_simt_`

#include "uform/encoder/entries.hpp"       // `bf16r2_view_t`, `rope_grids_t`
#include "uform/encoder/tower_kernels.cuh" // `rope_angle`, `swiglu_gradients`

namespace ue = unum::uform::encoder;
using namespace ue;

/** Where a tile's products landed. */
struct tile_position_t {
    nk_size_t first_row = 0, first_column = 0;
};

/** Every cell of a product, the band NumKong's packed products take. */
static __device__ constexpr nk_diagonal_band_t whole_band_k = {NUMKONG_SIZE_MAX, NUMKONG_SIZE_MAX};

/** Whether any Float32 accumulator of a tile left the finite range: the flag NumKong's packed
 *  products raise at their store before summing such outputs again pair by pair. */
[[nodiscard]] static __device__ __forceinline__ bool non_finite_sums(nk_fui32_t const accumulators[4][8][4]) noexcept {
    bool flagged = false;
#pragma unroll 4
    for (unsigned row_tile = 0; row_tile != 4; ++row_tile)
#pragma unroll 8
        for (unsigned column_tile = 0; column_tile != 8; ++column_tile)
#pragma unroll 4
            for (unsigned element = 0; element != 4; ++element)
                flagged |= !std::isfinite(accumulators[row_tile][column_tile][element].f);
    return flagged;
}

/** Sums again each output of the tile at @p position whose accumulator @ref non_finite_sums flags,
 *  through NumKong's per-pair redo, the call point its dots wave fills; until then the
 *  accumulators stay as the mainloop left them. */
static __device__ __forceinline__ void resum_non_finite([[maybe_unused]] nk_cross_tile_arguments_t const* arguments,
                                                        [[maybe_unused]] tile_position_t const& position,
                                                        [[maybe_unused]] nk_fui32_t accumulators[4][8][4]) noexcept {}

/** Runs tile @p tile of @p arguments into @p accumulators , one 32-deep step of @p multiply_ per
 *  sub-chunk: the dot mainloop of NumKong's Ampere tile, until NumKong exports it as a helper. */
template <auto multiply_>
static __device__ __forceinline__ void mainloop(nk_cross_shared_ampere_t* shared,
                                                nk_cross_tile_arguments_t const* arguments, nk_size_t tile,
                                                nk_fui32_t accumulators[4][8][4], tile_position_t* position) noexcept {
    __syncthreads(); // the previous tile's last ring reads retire before this tile's prologue refills it
    nk_size_t output_tile, first_chunk, end_chunk, first_row, first_column;
    nk_cross_tile_slice_simt_(arguments, tile, &output_tile, &first_chunk, &end_chunk);
    nk_cross_tile_origin_simt_(whole_band_k, arguments, output_tile, nk_cross_tile_ampere_k, &first_row, &first_column);
    nk_cross_accumulators_clear_ampere_(accumulators);
    nk_cross_prologue_ampere_(shared, arguments, first_row, first_column, first_chunk, end_chunk);
    unsigned read_stage = 0, write_stage = nk_cross_stages_ampere_k - 1;
    for (nk_size_t chunk = first_chunk; chunk < end_chunk; ++chunk) {
        nk_wait_async_ampere_(nk_cross_stages_ampere_k - 2);
        __syncthreads();
        unsigned char *a_stage = shared->stages[read_stage][0], *b_stage = shared->stages[read_stage][1];
#pragma unroll 2
        for (unsigned sub_chunk = 0; sub_chunk != 2; ++sub_chunk) {
            nk_u32_t a_fragments[4][4], b_fragments[8][2];
            nk_cross_load_fragments_ampere_(a_stage, b_stage, sub_chunk, a_fragments, b_fragments);
            multiply_(accumulators, a_fragments, b_fragments);
        }
        // Issued after the products, or ptxas sinks the commit below the fragment loads.
        nk_cross_prefetch_ampere_(shared, arguments, first_row, first_column, chunk, end_chunk, write_stage);
        read_stage = read_stage + 1 == nk_cross_stages_ampere_k ? 0 : read_stage + 1;
        write_stage = write_stage + 1 == nk_cross_stages_ampere_k ? 0 : write_stage + 1;
    }
    position->first_row = first_row, position->first_column = first_column;
    if (non_finite_sums(accumulators)) resum_non_finite(arguments, *position, accumulators);
}

/** The launch of @c a · Bᵀ over all of its depth, B the @p columns rows NumKong packed into
 *  @p packed , whose header gives their padded stride. */
template <typename scalar_type_>
[[nodiscard]] static __device__ nk_cross_tile_arguments_t product_arguments(nk::tensor_view<scalar_type_, 2> a,
                                                                            b8r1_view_t packed,
                                                                            std::size_t columns) noexcept {
    nk_cross_packed_buffer_header_t const* const header = reinterpret_cast<nk_cross_packed_buffer_header_t const*>(
        packed.data());
    nk_cross_tile_arguments_t arguments {};
    arguments.a = reinterpret_cast<unsigned char const*>(a.data());
    arguments.b = reinterpret_cast<unsigned char const*>(header + 1);
    arguments.rows_end = a.extent(0), arguments.column_count = columns;
    arguments.depth = a.extent(1), arguments.depth_bytes = a.extent(1) * sizeof(scalar_type_);
    arguments.a_stride = a.stride_bytes(0), arguments.b_stride = header->depth_padded_values * sizeof(scalar_type_);
    arguments.depth_slabs = nk_size_divide_round_up_(arguments.depth_bytes, nk_cross_slab_bytes_ampere_k);
    arguments.column_tiles = nk_size_divide_round_up_(columns, nk_cross_tile_ampere_k);
    arguments.tiles = nk_size_divide_round_up_(arguments.rows_end, nk_cross_tile_ampere_k) * arguments.column_tiles;
    arguments.slice_tiles = arguments.tiles, arguments.slice_slabs = arguments.depth_slabs;
    return arguments;
}

/** Calls @p store with each row this thread holds of the tile at @p position , below @p rows , the
 *  row tile and half of its accumulators, and the tile row. */
template <typename store_type_>
static __device__ __forceinline__ void for_each_row(tile_position_t const& position, std::size_t rows,
                                                    store_type_ const& store) noexcept {
    unsigned const lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
#pragma unroll 4
    for (unsigned row_tile = 0; row_tile != 4; ++row_tile)
#pragma unroll 2
        for (unsigned half = 0; half != 2; ++half) {
            unsigned const tile_row = (warp >> 1) * 64 + row_tile * 16 + half * 8 + (lane >> 2);
            if (position.first_row + tile_row < rows) store(position.first_row + tile_row, row_tile, half, tile_row);
        }
}

/** The column of the first of the two adjacent columns this thread holds in column tile
 *  @p column_tile of the tile at @p position . */
[[nodiscard]] static __device__ __forceinline__ std::size_t pair_column(tile_position_t const& position,
                                                                        unsigned column_tile) noexcept {
    unsigned const lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    return position.first_column + (warp & 1) * 64 + column_tile * 8 + (lane & 3) * 2;
}

[[nodiscard]] static __device__ __forceinline__ nk_bf16_t narrowed(f32_t value) noexcept {
    nk_bf16_t narrow {};
    nk_f32_to_bf16_ampere_(&value, &narrow);
    return narrow;
}

/** @p address , which the caller places on @p alignment_ bytes, so a copy through it moves whole
 *  vectors; it passes as bytes, as the PTX targets' NVVM rejects other pointer types there. */
template <std::size_t alignment_>
[[nodiscard]] static __device__ __forceinline__ void* aligned(void* address) noexcept {
    return std::assume_aligned<alignment_>(static_cast<unsigned char*>(address));
}

template <std::size_t alignment_>
[[nodiscard]] static __device__ __forceinline__ void const* aligned(void const* address) noexcept {
    return std::assume_aligned<alignment_>(static_cast<unsigned char const*>(address));
}

/** Stores @p value at @p offset bytes into the ring. */
template <typename value_type_>
static __device__ __forceinline__ void store_ring(nk_cross_shared_ampere_t* shared, unsigned offset,
                                                  value_type_ value) noexcept {
    std::memcpy(reinterpret_cast<unsigned char*>(shared) + offset, &value, sizeof(value));
}

/** The value at @p offset bytes into the ring. */
template <typename value_type_>
[[nodiscard]] static __device__ __forceinline__ value_type_ load_ring(nk_cross_shared_ampere_t const* shared,
                                                                      unsigned offset) noexcept {
    value_type_ value {};
    std::memcpy(&value, reinterpret_cast<unsigned char const*>(shared) + offset, sizeof(value));
    return value;
}

/** Bytes of one staged plane: 128 rows of @p columns_ values of @p value_type_ . */
template <typename value_type_, unsigned columns_>
inline constexpr unsigned plane_bytes = nk_cross_tile_ampere_k * columns_ * sizeof(value_type_);

/** The byte offset in the ring of column @p column of tile row @p row of the staged plane at
 *  @p plane_offset , of @p columns_ values of @p value_type_ a row, its 16-byte chunk swizzled by
 *  the row, so the eight rows one warp writes hit distinct banks. */
template <typename value_type_, unsigned columns_>
[[nodiscard]] static __device__ __forceinline__ unsigned staged_offset(unsigned plane_offset, unsigned row,
                                                                       unsigned column) noexcept {
    constexpr unsigned chunk_values_k = 16 / sizeof(value_type_), row_chunks_k = columns_ / chunk_values_k;
    constexpr unsigned swizzled_chunks_k = row_chunks_k < 8 ? row_chunks_k : 8;
    constexpr unsigned rows_per_line_k = 8 / swizzled_chunks_k;
    unsigned const chunk = (column / chunk_values_k) ^ ((row / rows_per_line_k) & (swizzled_chunks_k - 1));
    return plane_offset + row * columns_ * sizeof(value_type_) + chunk * 16 +
           column % chunk_values_k * sizeof(value_type_);
}

/** Stages @p value at column @p column of tile row @p row of the plane at @p plane_offset , of
 *  @p columns_ values a row. */
template <unsigned columns_, typename value_type_>
static __device__ __forceinline__ void stage(nk_cross_shared_ampere_t* shared, unsigned plane_offset, unsigned row,
                                             unsigned column, value_type_ value) noexcept {
    store_ring(shared, staged_offset<value_type_, columns_>(plane_offset, row, column), value);
}

/** Calls @p drain with each 16-byte chunk this thread takes of the plane at @p plane_offset ,
 *  staged with @p columns_ values of @p value_type_ a row, in its first @p rows rows, with the
 *  tile row, the plane column, and the chunk's bytes in the ring. */
template <typename value_type_, unsigned columns_, typename drain_type_>
static __device__ __forceinline__ void for_each_staged_chunk(nk_cross_shared_ampere_t const* shared,
                                                             unsigned plane_offset, std::size_t rows,
                                                             drain_type_ const& drain) noexcept {
    constexpr unsigned chunk_values_k = 16 / sizeof(value_type_), chunks_per_row_k = columns_ / chunk_values_k;
#pragma unroll chunks_per_row_k
    for (unsigned step = 0; step != chunks_per_row_k; ++step) {
        unsigned const chunk = threadIdx.x + step * nk_cross_threads_ampere_k;
        unsigned const row = chunk / chunks_per_row_k, column = chunk % chunks_per_row_k * chunk_values_k;
        if (row >= rows) continue;
        drain(row, column,
              aligned<16>(reinterpret_cast<unsigned char const*>(shared) +
                          staged_offset<value_type_, columns_>(plane_offset, row, column)));
    }
}

/** Copies the staged plane at @p plane_offset , of @p columns_ columns, into @p target from row
 *  @p first_row and column @p first_column , the rows below @p rows , 16 coalesced bytes a thread
 *  at a time. */
template <unsigned columns_, typename value_type_>
static __device__ __forceinline__ void unstage(nk_cross_shared_ampere_t const* shared, unsigned plane_offset,
                                               nk::tensor_span<value_type_, 2> target, std::size_t first_row,
                                               std::size_t first_column, std::size_t rows) noexcept {
    for_each_staged_chunk<value_type_, columns_>(
        shared, plane_offset, rows - first_row, [&](unsigned row, unsigned column, void const* chunk) {
            std::memcpy(aligned<16>(&target[first_row + row, first_column + column]), chunk, 16);
        });
}

/** Float32 columns of one staged strip plane, a quarter of the tile's width. */
static constexpr unsigned strip_columns_k = nk_cross_tile_ampere_k / 4;

/** Drains the tile's Float32 sums at @p position through the ring in two strips of two planes of
 *  @ref strip_columns_k columns, calling @p drain with each 16-byte chunk this thread takes below
 *  @p rows : the output row and column of its first sum, and its four sums. */
template <typename drain_type_>
static __device__ __forceinline__ void drain_sums(nk_cross_shared_ampere_t* shared,
                                                  nk_fui32_t const accumulators[4][8][4],
                                                  tile_position_t const& position, std::size_t rows,
                                                  drain_type_ const& drain) noexcept {
    constexpr unsigned strip_column_tiles_k = strip_columns_k / 8;
    constexpr unsigned plane_k = plane_bytes<f32_t, strip_columns_k>;
#pragma unroll 2
    for (unsigned strip = 0; strip != 2; ++strip) {
        __syncthreads(); // the ring's last reads retire before it stages the strip
        for_each_row(position, rows, [&](std::size_t, unsigned row_tile, unsigned half, unsigned row) {
#pragma unroll strip_column_tiles_k
            for (unsigned step = 0; step != strip_column_tiles_k; ++step) {
                unsigned const column_tile = strip * strip_column_tiles_k + step;
                unsigned const column = static_cast<unsigned>(pair_column(position, column_tile) -
                                                              position.first_column);
                unsigned const plane = column / (2 * strip_columns_k), strip_column = column % strip_columns_k;
                nk_fui32_t const* const pair = accumulators[row_tile][column_tile] + half * 2;
                stage<strip_columns_k>(shared, plane * plane_k, row, strip_column, pair[0].f);
                stage<strip_columns_k>(shared, plane * plane_k, row, strip_column + 1, pair[1].f);
            }
        });
        __syncthreads();
#pragma unroll 2
        for (unsigned plane = 0; plane != 2; ++plane)
            for_each_staged_chunk<f32_t, strip_columns_k>(
                shared, plane * plane_k, rows - position.first_row,
                [&](unsigned row, unsigned column, void const* chunk) {
                    f32_t sums[4];
                    std::memcpy(sums, chunk, sizeof(sums));
                    drain(position.first_row + row,
                          position.first_column + plane * 2 * strip_columns_k + strip * strip_columns_k + column, sums);
                });
    }
}

/** BFloat16 columns of a staged half tile, whose 128 rows of 128 bytes take 16 KiB of the ring. */
static constexpr unsigned staged_columns_k = nk_cross_tile_ampere_k / 2;

/** BFloat16 columns of a staged quarter tile, half as wide, so four take the ring's 32 KiB. */
static constexpr unsigned quarter_columns_k = staged_columns_k / 2;

/** Columns of one attention head, a tile's width, so each tile of a Q|K|V product is one head. */
static constexpr std::size_t head_width_k = nk_cross_tile_ampere_k;

/** This thread's sums of squares of the rows it holds, over the two columns of each of its eight
 *  column tiles, then over the four lanes sharing each row, indexed by row tile and half. */
static __device__ __forceinline__ void row_squares(nk_fui32_t const accumulators[4][8][4],
                                                   f32_t squares[4][2]) noexcept {
#pragma unroll 4
    for (unsigned row_tile = 0; row_tile != 4; ++row_tile)
#pragma unroll 2
        for (unsigned half = 0; half != 2; ++half) {
            f32_t sum = 0;
#pragma unroll 8
            for (unsigned column_tile = 0; column_tile != 8; ++column_tile) {
                nk_fui32_t const* const pair = accumulators[row_tile][column_tile] + half * 2;
                sum += pair[0].f * pair[0].f + pair[1].f * pair[1].f;
            }
            sum += __shfl_xor_sync(0xFFFFFFFFu, sum, 1);
            squares[row_tile][half] = sum + __shfl_xor_sync(0xFFFFFFFFu, sum, 2);
        }
}

/** The inverse RMS of each head row this thread holds of the tile at @p position , below @p rows ,
 *  in two factors: @p scales the power of two rebasing a row whose squares would leave Float32's
 *  range, which multiplies its @p accumulators in place, and @p factors the inverse RMS of the
 *  rebased row, so no finite head overflows or vanishes. The two warps' halves of each row add
 *  through the first KiB of the ring. */
static __device__ __forceinline__ void head_inverse_rms(nk_cross_shared_ampere_t* shared,
                                                        nk_fui32_t accumulators[4][8][4],
                                                        tile_position_t const& position, std::size_t rows,
                                                        f32_t epsilon, f32_t scales[4][2],
                                                        f32_t factors[4][2]) noexcept {
    unsigned const lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    f32_t squares[4][2];
    for (;;) {
        row_squares(accumulators, squares);
        for_each_row(position, rows, [&](std::size_t, unsigned row_tile, unsigned half, unsigned row) {
            if ((lane & 3) == 0)
                store_ring(shared, ((warp & 1) * head_width_k + row) * sizeof(f32_t), squares[row_tile][half]);
        });
        __syncthreads();
        bool rebased = false;
        for_each_row(position, rows, [&](std::size_t, unsigned row_tile, unsigned half, unsigned row) {
            f32_t const sum = load_ring<f32_t>(shared, row * sizeof(f32_t)) +
                              load_ring<f32_t>(shared, (head_width_k + row) * sizeof(f32_t));
            f32_t const scale = scales[row_tile][half];
            if (scale == 1.0f) {
                f32_t const rebase = nk_each_rms_scale_f32_simt_(sum, epsilon);
                scales[row_tile][half] = rebase;
                rebased |= rebase != 1.0f;
#pragma unroll 8
                for (unsigned column_tile = 0; column_tile != 8; ++column_tile) {
                    nk_fui32_t* const pair = accumulators[row_tile][column_tile] + half * 2;
                    pair[0].f *= rebase, pair[1].f *= rebase;
                }
            }
            factors[row_tile][half] = rsqrtf(sum / static_cast<f32_t>(head_width_k) + epsilon * scale * scale);
        });
        if (!__syncthreads_or(rebased)) return; // the sums retire before the rows rebased sum again
    }
}

/**
 *  @brief SwiGLU over @c a · Bᵀ , B the gate and up rows interleaved: @p silu_up @b [tokens,ffn]
 *      takes SiLU of each gate times its up, rounded once to BFloat16, and @p gate_up the Float32
 *      gate then up products its backward reads.
 *
 *  __grid_size__ @c [tiles,1,1] of 128 threads, 48 KiB of static shared memory.
 */
extern "C" __global__ void __launch_bounds__(nk_cross_threads_ampere_k, 1)
    uform_swiglu_product_kernel(bf16r2_view_t a, b8r1_view_t packed, bf16r2_span_t silu_up, f32r2_span_t gate_up) {
    __shared__ __align__(128) nk_cross_shared_ampere_t shared;
    nk_fui32_t accumulators[4][8][4];
    tile_position_t position;
    std::size_t const features = silu_up.extent(1);
    nk_cross_tile_arguments_t const arguments = product_arguments(a, packed, 2 * features);
    std::size_t const rows = arguments.rows_end;
    constexpr unsigned gates_offset_k = plane_bytes<nk_bf16_t, staged_columns_k>;
    for (nk_size_t tile = blockIdx.x; tile < arguments.tiles; tile += gridDim.x) {
        mainloop<nk_dots_bf16_multiply_ampere_>(&shared, &arguments, tile, accumulators, &position);
        std::size_t const first_feature = position.first_column / 2;
        __syncthreads(); // every warp's last fragment reads of the ring retire before it stages the tile
        for_each_row(position, rows, [&](std::size_t, unsigned row_tile, unsigned half, unsigned row) {
#pragma unroll 8
            for (unsigned column_tile = 0; column_tile != 8; ++column_tile) {
                unsigned const feature =
                    static_cast<unsigned>(pair_column(position, column_tile) - position.first_column) / 2;
                nk_fui32_t const* const pair = accumulators[row_tile][column_tile] + half * 2;
                f32_t const gate = pair[0].f, up = pair[1].f;
                stage<staged_columns_k>(&shared, 0, row, feature,
                                        narrowed(nk_swiglu_scaled_cuda_(gate, 1.0f, up, 1.0f)));
                stage<staged_columns_k>(&shared, gates_offset_k, row, feature, gate);
            }
        });
        __syncthreads();
        unstage<staged_columns_k>(&shared, 0, silu_up, position.first_row, first_feature, rows);
        unstage<staged_columns_k>(&shared, gates_offset_k, gate_up, position.first_row, first_feature, rows);
        __syncthreads(); // the gates retire before the ups take their place
        for_each_row(position, rows, [&](std::size_t, unsigned row_tile, unsigned half, unsigned row) {
#pragma unroll 8
            for (unsigned column_tile = 0; column_tile != 8; ++column_tile) {
                unsigned const feature =
                    static_cast<unsigned>(pair_column(position, column_tile) - position.first_column) / 2;
                nk_fui32_t const* const pair = accumulators[row_tile][column_tile] + half * 2;
                stage<staged_columns_k>(&shared, 0, row, feature, pair[1].f);
            }
        });
        __syncthreads();
        unstage<staged_columns_k>(&shared, 0, gate_up, position.first_row, features + first_feature, rows);
    }
}

/**
 *  @brief The Float32 @p output @b [tokens,columns] of @c a · Bᵀ plus @p residual of the same
 *      shape, added once to each sum.
 *
 *  __grid_size__ @c [tiles,1,1] of 128 threads, 48 KiB of static shared memory.
 */
extern "C" __global__ void __launch_bounds__(nk_cross_threads_ampere_k, 1)
    uform_residual_product_kernel(bf16r2_view_t a, b8r1_view_t packed, f32r2_view_t residual, f32r2_span_t output) {
    __shared__ __align__(128) nk_cross_shared_ampere_t shared;
    nk_fui32_t accumulators[4][8][4];
    tile_position_t position;
    nk_cross_tile_arguments_t const arguments = product_arguments(a, packed, output.extent(1));
    for (nk_size_t tile = blockIdx.x; tile < arguments.tiles; tile += gridDim.x) {
        mainloop<nk_dots_bf16_multiply_ampere_>(&shared, &arguments, tile, accumulators, &position);
        drain_sums(&shared, accumulators, position, arguments.rows_end,
                   [&](std::size_t row, std::size_t column, f32_t const* sums) {
                       f32_t values[4];
                       std::memcpy(values, aligned<16>(&residual[row, column]), sizeof(values));
#pragma unroll 4
                       for (unsigned index = 0; index != 4; ++index) values[index] += sums[index];
                       std::memcpy(aligned<16>(&output[row, column]), values, sizeof(values));
                   });
    }
}

/**
 *  @brief The Q|K|V product @b [tokens,3·hidden] of @c a · Bᵀ into @p qkv , B each head's channels
 *      @c k and @c k+64 interleaved: each Q and K head unit-RMS-normalized and rotated by its
 *      M-RoPE angles before one rounding, V rounded as it is.
 *
 *  Each Q and K head's Float32 inverse RMS lands in @p inverse_rms @b [tokens,2·heads] , which
 *  the backward reads.
 *
 *  __grid_size__ @c [tiles,1,1] of 128 threads, 48 KiB of static shared memory.
 */
extern "C" __global__ void __launch_bounds__(nk_cross_threads_ampere_k, 1)
    uform_qk_norm_rope_product_kernel(bf16r2_view_t a, b8r1_view_t packed, rope_grids_t angles, i16r2_view_t coords,
                                      f32_t epsilon, bf16r2_span_t qkv, f32r2_span_t inverse_rms) {
    __shared__ __align__(128) nk_cross_shared_ampere_t shared;
    nk_fui32_t accumulators[4][8][4];
    tile_position_t position;
    nk_cross_tile_arguments_t const arguments = product_arguments(a, packed, qkv.extent(1));
    std::size_t const rows = arguments.rows_end;
    unsigned const lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    constexpr unsigned highs_offset_k = plane_bytes<nk_bf16_t, staged_columns_k>;
    for (nk_size_t tile = blockIdx.x; tile < arguments.tiles; tile += gridDim.x) {
        mainloop<nk_dots_bf16_multiply_ampere_>(&shared, &arguments, tile, accumulators, &position);
        std::size_t const head = position.first_column / head_width_k;
        bool const normalized = head < inverse_rms.extent(1);
        f32_t scales[4][2] = {{1, 1}, {1, 1}, {1, 1}, {1, 1}}, factors[4][2] = {{1, 1}, {1, 1}, {1, 1}, {1, 1}};
        __syncthreads(); // every warp's last fragment reads of the ring retire before it holds the sums
        if (normalized) {
            head_inverse_rms(&shared, accumulators, position, rows, epsilon, scales, factors);
            for_each_row(position, rows, [&](std::size_t token, unsigned row_tile, unsigned half, unsigned) {
                if ((lane & 3) == 0 && (warp & 1) == 0)
                    inverse_rms[token, head] = scales[row_tile][half] * factors[row_tile][half];
            });
        }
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
                stage<staged_columns_k>(&shared, 0, row, rotary_pair, narrowed(low));
                stage<staged_columns_k>(&shared, highs_offset_k, row, rotary_pair, narrowed(high));
            }
        });
        __syncthreads();
        unstage<staged_columns_k>(&shared, 0, qkv, position.first_row, position.first_column, rows);
        unstage<staged_columns_k>(&shared, highs_offset_k, qkv, position.first_row,
                                  position.first_column + head_width_k / 2, rows);
    }
}

/** Stages, in quarter tiles @p plane and @p plane + 2 , the gradients of @c SiLU(gate) · up by the
 *  gate and by the up at tile row @p row and column @p column , from @p grad , the gradient of the
 *  whole product @c SiLU(gate) · up that the backward's sum gives. */
static __device__ __forceinline__ void stage_swiglu_gradients(nk_cross_shared_ampere_t* shared, unsigned plane,
                                                              unsigned row, unsigned column, f32_t grad, f32_t gate,
                                                              f32_t up) noexcept {
    constexpr unsigned plane_k = plane_bytes<nk_bf16_t, quarter_columns_k>;
    f32_t gate_grad = 0, up_grad = 0;
    ue::swiglu_gradients(grad, gate, up, gate_grad, up_grad);
    stage<quarter_columns_k>(shared, plane * plane_k, row, column, narrowed(gate_grad));
    stage<quarter_columns_k>(shared, (plane + 2) * plane_k, row, column, narrowed(up_grad));
}

/**
 *  @brief The SwiGLU backward over @c a · Bᵀ , the gradient of @c SiLU(gate) · up , against the
 *      Float32 @p gate_up the forward stashed: the gate then the up gradients into
 *      @p gate_up_grad @b [tokens,2·ffn] , each rounded once.
 *
 *  Four quarter tiles of the ring hold both gradients of each warp's half of 32 columns at once,
 *  so the tile drains in two strips.
 *
 *  __grid_size__ @c [tiles,1,1] of 128 threads, 48 KiB of static shared memory.
 */
extern "C" __global__ void __launch_bounds__(nk_cross_threads_ampere_k, 1)
    uform_swiglu_backward_product_kernel(bf16r2_view_t a, b8r1_view_t packed, f32r2_view_t gate_up,
                                         bf16r2_span_t gate_up_grad) {
    __shared__ __align__(128) nk_cross_shared_ampere_t shared;
    nk_fui32_t accumulators[4][8][4];
    tile_position_t position;
    std::size_t const features = gate_up.extent(1) / 2;
    nk_cross_tile_arguments_t const arguments = product_arguments(a, packed, features);
    std::size_t const rows = arguments.rows_end;
    constexpr unsigned quarter_plane_k = plane_bytes<nk_bf16_t, quarter_columns_k>;
    constexpr unsigned strip_column_tiles_k = quarter_columns_k / 8;
    for (nk_size_t tile = blockIdx.x; tile < arguments.tiles; tile += gridDim.x) {
        mainloop<nk_dots_bf16_multiply_ampere_>(&shared, &arguments, tile, accumulators, &position);
#pragma unroll 2
        for (unsigned strip = 0; strip != 2; ++strip) {
            __syncthreads(); // the ring's last reads retire before it stages the strip
            for_each_row(position, rows, [&](std::size_t token, unsigned row_tile, unsigned half, unsigned row) {
#pragma unroll strip_column_tiles_k
                for (unsigned step = 0; step != strip_column_tiles_k; ++step) {
                    unsigned const column_tile = strip * strip_column_tiles_k + step;
                    std::size_t const feature = pair_column(position, column_tile);
                    unsigned const column = static_cast<unsigned>(feature - position.first_column);
                    unsigned const plane = column / staged_columns_k, strip_column = column % quarter_columns_k;
                    nk_fui32_t const* const pair = accumulators[row_tile][column_tile] + half * 2;
                    f32_t gates[2], ups[2];
                    std::memcpy(gates, aligned<8>(&gate_up[token, feature]), sizeof(gates));
                    std::memcpy(ups, aligned<8>(&gate_up[token, features + feature]), sizeof(ups));
                    stage_swiglu_gradients(&shared, plane, row, strip_column, pair[0].f, gates[0], ups[0]);
                    stage_swiglu_gradients(&shared, plane, row, strip_column + 1, pair[1].f, gates[1], ups[1]);
                }
            });
            __syncthreads();
            std::size_t const first_column = position.first_column + strip * quarter_columns_k;
            std::size_t const first_row = position.first_row;
            unstage<quarter_columns_k>(&shared, 0, gate_up_grad, first_row, first_column, rows);
            unstage<quarter_columns_k>(&shared, quarter_plane_k, gate_up_grad, first_row,
                                       first_column + staged_columns_k, rows);
            unstage<quarter_columns_k>(&shared, 2 * quarter_plane_k, gate_up_grad, first_row, features + first_column,
                                       rows);
            unstage<quarter_columns_k>(&shared, 3 * quarter_plane_k, gate_up_grad, first_row,
                                       features + first_column + staged_columns_k, rows);
        }
    }
}
