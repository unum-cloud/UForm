/**
 *  @file src/train/encoder_tower.cu
 *  @author Ash Vardanian
 *  @date July 4, 2026
 *  @brief Device kernels and heavy method bodies of the encoder tower declared in
 *      @ref encoder_tower.hpp .
 */
#include <cmath> // `std::exp` — the SiLU's sigmoid

#include <cub/block/block_scan.cuh>         // `cub::BlockScan` — the token head's compact offsets
#include <cub/device/device_radix_sort.cuh> // the deterministic embedding-gradient scatter
#include <cub/thread/thread_search.cuh>     // `cub::UpperBound` — a compact row's segment

#include "uform/train/encoder_tower.hpp"

namespace ue = unum::uform::encoder;
using ue::gather_bytes_segment;
using ue::late_interaction_side_t;
using ue::modality_t;
using ue::modality_view_t;
using ue::multimodal_batch_on_gpu_t;
using ue::multimodal_batch_shape_t;
using ue::multimodal_batch_view_t;
using ue::patch_scalars;
using ue::stage_frames_segment;
using ue::stage_patches_segment;
using namespace unum::uform::train;
namespace util = unum::uform::utilities;

/**
 *  @brief Token-embedding lookup over one segment: for each @b text segment, @c x[offset+k,:] =
 *      table[tokens[offset+k],:] . Segments of other modalities exit at once, so only text cells
 *      are written and the packed state's media / PAD cells keep whatever the caller pre-zeroed.
 *
 *  __grid_size__ @c [segments,1,1] , threads stripe the hidden channels for each of the segment's
 *      cells; no dynamic shared memory.
 */
static __global__ void tower_text_entry_kernel_(util::tokens_view_t tokens, util::bf16r2_span_t table,
                                                util::u32r1_view_t offsets, util::u32r1_view_t lengths,
                                                modality_view_t modality, util::bf16r2_span_t destination) {
    util::u32_t const segment = blockIdx.x;
    if (modality[segment] != modality_t::text_k) return;
    util::u32_t const length = lengths[segment];
    if (length == 0u) return;
    util::u32_t const offset = offsets[segment];
    gather_bytes_segment(tokens, table, offset, offset, length, destination, threadIdx.x, blockDim.x);
}

/**
 *  @brief Stage the embedding-scatter sort keys from one @b text segment: @c keys[offset+k]
 *      = tokens[offset+k] .
 *
 *  Non-text segments exit, leaving their cells at the sentinel the caller pre-filled so they sort
 *  into one skipped run — the packed grid interleaves modalities, so the text token ids are not a
 *  leading slice any more.
 *
 *  __grid_size__ @c [segments,1,1] , threads stripe the segment's length; no dynamic shared memory.
 */
static __global__ void tower_text_keys_kernel_(util::tokens_view_t tokens, util::u32r1_view_t offsets,
                                               util::u32r1_view_t lengths, modality_view_t modality,
                                               util::tokens_span_t keys) {
    util::u32_t const segment = blockIdx.x;
    if (modality[segment] != modality_t::text_k) return;
    util::u32_t const length = lengths[segment];
    if (length == 0u) return;
    util::u32_t const offset = offsets[segment];
    for (util::u32_t k = threadIdx.x; k < length; k += blockDim.x) keys[offset + k] = tokens[offset + k];
}

/**
 *  @brief Deterministic embedding-gradient scatter over the pre-sorted (token, position) pairs:
 *      one CTA per run head, its warps folding interleaved bands of the duplicate run — fixed
 *      order, no atomics.
 *
 *  Each band covers a block-wide chunk of channels, and the bands fold in warp order.
 *
 *  __grid_size__ @c [tokens,1,1] ; a CTA whose row is not a run head exits immediately.
 */
static __global__ void __launch_bounds__(util::kernel_block_size_default_k, 1)
    tower_embedding_scatter_kernel_(util::tokens_view_t sorted_tokens, util::u32r1_view_t sorted_positions,
                                    util::bf16r2_view_t token_grad, util::bf16r2_span_t table_grad) {
    constexpr unsigned warps_k = util::kernel_block_size_default_k / util::warp_size_k;
    __shared__ util::f32_t band_totals[warps_k][warps_k][util::warp_size_k];
    std::size_t const row = blockIdx.x;
    std::size_t const tokens = sorted_tokens.extent(0);
    util::token_id_t const token = sorted_tokens[row];
    // Non-text cells hold the sentinel ID (>= vocabulary); they sort into one trailing run with
    // no table row to fold into, so the whole run is skipped and no media / PAD gradient leaks
    // into the table.
    if (static_cast<std::size_t>(token) >= table_grad.extent(0)) return;
    if (row != 0 && sorted_tokens[row - 1] == token) return; // Not this run's head.
    util::u32_t const hidden = static_cast<util::u32_t>(table_grad.extent(1));
    unsigned const lane_index = threadIdx.x % util::warp_size_k, warp_index = threadIdx.x / util::warp_size_k;
    for (util::u32_t chunk_first = 0; chunk_first < hidden; chunk_first += util::kernel_block_size_default_k) {
        util::f32_t lane_totals[warps_k] = {};
        for (std::size_t run = row + warp_index; run < tokens && sorted_tokens[run] == token; run += warps_k) {
            std::size_t const position = sorted_positions[run];
#pragma unroll warps_k
            for (unsigned tile = 0; tile != warps_k; ++tile) {
                util::u32_t const channel = chunk_first + tile * util::warp_size_k + lane_index;
                if (channel < hidden) lane_totals[tile] += __bfloat162float(token_grad[position, channel]);
            }
        }
#pragma unroll warps_k
        for (unsigned tile = 0; tile != warps_k; ++tile) band_totals[warp_index][tile][lane_index] = lane_totals[tile];
        __syncthreads();
        util::u32_t const channel = chunk_first + threadIdx.x;
        if (channel < hidden) {
            util::f32_t total = 0.0f;
            for (unsigned band = 0; band != warps_k; ++band) total += band_totals[band][warp_index][lane_index];
            table_grad[static_cast<std::size_t>(token), channel] = __float2bfloat16_rn(total);
        }
        __syncthreads();
    }
}

/** Fill the position payload 0..tokens-1 for the embedding sort.
 *  __grid_size__ grid-stride; no dynamic shared memory. */
static __global__ void tower_iota_kernel_(util::u32r1_span_t positions) {
    std::size_t const total = positions.extent(0);
    std::size_t const stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;
    for (std::size_t index = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x; index < total;
         index += stride)
        positions[index] = static_cast<util::u32_t>(index);
}

/**
 *  @brief Elementwise SiLU forward: @c y = x · σ(x) ; the backward recomputes σ from
 *      the stashed input.
 *
 *  __grid_size__ grid-stride over the flattened extent; no dynamic shared memory.
 */
static __global__ void tower_silu_kernel_(util::bf16r1_span_t input, util::bf16r1_span_t output) {
    std::size_t const total = input.extent(0);
    std::size_t const stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;
    for (std::size_t index = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x; index < total;
         index += stride) {
        util::f32_t const value = __bfloat162float(input[index]);
        output[index] = __float2bfloat16_rn(value / (1.0f + std::exp(-value)));
    }
}

/**
 *  @brief Elementwise SiLU backward: @c dx = dy · σ(x) · (1+x · (1 − σ(x))) from the stashed input.
 *
 *  __grid_size__ grid-stride; no dynamic shared memory.
 */
static __global__ void tower_silu_backward_kernel_(util::bf16r1_span_t input, util::bf16r1_span_t output_grad,
                                                   util::bf16r1_span_t input_grad) {
    std::size_t const total = input.extent(0);
    std::size_t const stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;
    for (std::size_t index = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x; index < total;
         index += stride) {
        util::f32_t const value = __bfloat162float(input[index]);
        util::f32_t const sigmoid = 1.0f / (1.0f + std::exp(-value));
        input_grad[index] = __float2bfloat16_rn(__bfloat162float(output_grad[index]) * sigmoid *
                                                (1.0f + value * (1.0f - sigmoid)));
    }
}

/**
 *  @brief Fold the pool's per-segment query-gradient partials into the one @b [hidden] gradient — a
 *      fixed-order serial sum per channel, deterministic by construction.
 *
 *  __grid_size__ grid-stride over @c hidden channels; no dynamic shared memory.
 */
static __global__ void tower_pool_query_grad_kernel_(util::f32r2_view_t query_partials,
                                                     util::bf16r1_span_t query_grad) {
    std::size_t const segments = query_partials.extent(0), hidden = query_partials.extent(1);
    std::size_t const stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;
    for (std::size_t channel = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x; channel < hidden;
         channel += stride) {
        util::f32_t total = 0.0f;
        for (std::size_t segment = 0; segment != segments; ++segment) total += query_partials[segment, channel];
        query_grad[channel] = __float2bfloat16_rn(total);
    }
}

/**
 *  @brief Normalize one @b pixel segment's cells in place into the projection's BFloat16 fan-in.
 *
 *  CTA @c s owns segment @c s , exits unless @p target matches its @ref modality_t , and otherwise walks its
 *  @c length cells at flat grid rows @c [offset,offset+length) — a cell's raw pixels live at the same
 *  flat position as its state, so the peel is a zero-copy slice — writing each channel as
 *  @c (byte/255 − mean[channel])·inverse_std[channel] over the rank-3 peel @c [rows,spatial,channels] ,
 *  @c channels innermost so @p mean / @p inverse_std index by the channel coordinate directly. The scratch
 *  is pre-zeroed, so every cell this pass skips stays zero and the projection's non-modality rows vanish.
 *
 *  __grid_size__ @c [segments,1,1] , threads stripe the segment's @c length · spatial cells; no
 *  dynamic shared memory.
 */
static __global__ void tower_normalize_segment_kernel_(nk::tensor_view<util::pixel_t, 3> content,
                                                       util::u32r1_view_t offsets, util::u32r1_view_t lengths,
                                                       modality_view_t modality, modality_t target,
                                                       util::f32r1_view_t mean, util::f32r1_view_t inverse_std,
                                                       nk::tensor_span<util::bf16_t, 3> patches) {
    util::u32_t const segment = blockIdx.x;
    if (modality[segment] != target) return;
    util::u32_t const length = lengths[segment];
    if (length == 0u) return;
    util::u32_t const offset = offsets[segment];
    stage_patches_segment(content, offset, offset, length, mean, inverse_std, patches, threadIdx.x, blockDim.x,
                          tower_scalars_t {});
}

/**
 *  @brief Stage one @b audio segment's raw waveform frames in place into the
 *      projection's BFloat16 fan-in.
 *
 *  Like @ref tower_normalize_segment_kernel_ but raw samples have no per-channel statistics to
 *  subtract, so the cast is the whole staging ( @c f32 → BFloat16 ) over the flat
 *  @c [rows,scalars] peel (a frame is @c chunk_samples raw samples); non-audio segments and the
 *  pre-zeroed remainder stay zero.
 *
 *  __grid_size__ @c [segments,1,1] , threads stripe the segment's @c length · scalars cells; no
 *  dynamic shared memory.
 */
static __global__ void tower_audio_segment_kernel_(nk::tensor_view<util::f32_t, 2> content, util::u32r1_view_t offsets,
                                                   util::u32r1_view_t lengths, modality_view_t modality,
                                                   nk::tensor_span<util::bf16_t, 2> patches) {
    util::u32_t const segment = blockIdx.x;
    if (modality[segment] != modality_t::audio_k) return;
    util::u32_t const length = lengths[segment];
    if (length == 0u) return;
    util::u32_t const offset = offsets[segment];
    stage_frames_segment(content, offset, offset, length, patches, threadIdx.x, blockDim.x, tower_scalars_t {});
}

/** The head's biasless fc1 → SiLU → fc2 over the normalized pooled rows into @p vertices —
 *  raw, never L2-normalized here, since the loss owns the cosine geometry. Each product lands
 *  in the Float32 @p products and narrows into its BFloat16 destination. Shared verbatim by
 *  both towers' forwards. */
static util::expected_t head_forward_(util::bf16r2_view_t normalized, util::b8r1_tensor_arena_t const& packed_fc1,
                                      util::b8r1_tensor_arena_t const& packed_fc2, util::bf16r2_span_t hidden_state,
                                      util::bf16r2_span_t activated, util::f32r2_span_t products,
                                      util::b8r1_span_t workspace, util::bf16r2_span_t vertices,
                                      util::gpu_numerics_t const& numerics, util::executor_stream_t& stream) noexcept {
    std::size_t const cells = normalized.extent(0) * normalized.extent(1);
    dim3 const cell_grid {static_cast<util::u32_t>(util::divide_round_up(cells, util::kernel_block_size_default_k)), 1u,
                          1u};
    util::expected_t staged = util::multiply_bf16(normalized, packed_fc1.view(), products, workspace, numerics, stream);
    if (staged)
        staged = util::numkong_result(numerics.cast(products.data(), nk_f32_k, hidden_state.data(), nk_bf16_k, cells,
                                                    util::numkong_stream(stream)),
                                      "head fc1 narrowing");
    if (staged)
        staged = util::launch_kernel(&tower_silu_kernel_, cell_grid, dim3 {util::kernel_block_size_default_k, 1u, 1u},
                                     stream, hidden_state.flatten<1>(), activated.flatten<1>());
    if (staged) staged = util::multiply_bf16(activated, packed_fc2.view(), products, workspace, numerics, stream);
    if (staged)
        staged = util::numkong_result(
            numerics.cast(products.data(), nk_f32_k, vertices.data(), nk_bf16_k, cells, util::numkong_stream(stream)),
            "head fc2 narrowing");
    return staged;
}

/** Upload one modality's per-channel pixel mean and inverse-std to the device, allocating the two
 *  @b [channels] arenas off @p f32_alloc — the shared upload @ref encoder_tower_bf16_t::make runs
 *  for image and video (audio frames are raw waveform with no per-channel statistics, so they
 *  never call this). */
static util::expected_t upload_pixel_constants(util::f32r1_tensor_arena_t& mean_arena,
                                               util::f32r1_tensor_arena_t& inverse_std_arena,
                                               util::f32_t const* mean_source, util::f32_t const* std_source,
                                               util::u32_t channels, util::gpu_arena_alloc<util::f32_t>& f32_alloc,
                                               util::gpu_arena_t& arena, util::executor_stream_t& stream) noexcept {
    bool const allocated = util::allocate_uninitialized(mean_arena, {channels}, f32_alloc) &&
                           util::allocate_uninitialized(inverse_std_arena, {channels}, f32_alloc);
    if (!allocated)
        return util::expected_t::fail(util::status_code_t::out_of_memory_k,
                                      "pixel constant allocation failed (arena_used={})", arena.used());
    util::f32_t mean[4] {}, inverse_std[4] {};
    for (util::u32_t channel = 0; channel != channels; ++channel) {
        mean[channel] = mean_source[channel];
        inverse_std[channel] = 1.0f / std_source[channel];
    }
    // Pageable sources are staged before the async copy returns, so the stack arrays may die here.
    util::expected_t uploaded = util::copy_host_to_device(util::f32r1_view_t {mean, channels}, mean_arena.span(),
                                                          stream);
    if (uploaded)
        uploaded = util::copy_host_to_device(util::f32r1_view_t {inverse_std, channels}, inverse_std_arena.span(),
                                             stream);
    return uploaded;
}

/**
 *  @brief Stage one pixel modality's raw cells into per-channel-normalized BFloat16 patch vectors
 *      over the caller's @b [rows,scalars] @p patches .
 *
 *  Zero the whole span, then run @ref tower_normalize_segment_kernel_ so only @p target 's cells are
 *  written ( @c (byte/255 − mean)·inverse_std , @c channels innermost) and every non-modality row stays
 *  zero. The one normalize launch @ref project_media_entries folds behind its projection and
 *  @ref encoder_tower_bf16_t::patchify_media_targets hands out as the masked-autoencoder reconstruction
 *  target — the two differ only in where @p patches lands and whether a projection follows, never in the
 *  staging itself.
 */
static util::expected_t stage_pixel_patches(nk::tensor_view<util::pixel_t, 3> raw, modality_t target,
                                            util::f32r1_view_t mean, util::f32r1_view_t inverse_std,
                                            util::u32r1_view_t offsets, util::u32r1_view_t lengths,
                                            modality_view_t modality, dim3 segment_grid, util::bf16r2_span_t patches,
                                            util::executor_stream_t& stream) noexcept {
    std::size_t const rows = patches.extent(0);
    util::u32_t const spatial = static_cast<util::u32_t>(raw.extent(1));
    util::u32_t const channels = static_cast<util::u32_t>(raw.extent(2));
    dim3 const block_shape {util::kernel_block_size_default_k, 1u, 1u};
    if (util::expected_t zeroed = util::zero_async(patches, stream); !zeroed) return zeroed;
    return util::launch_kernel(&tower_normalize_segment_kernel_, segment_grid, block_shape, stream, raw, offsets,
                               lengths, modality, target, mean, inverse_std,
                               patches.reshape<3>({rows, spatial, channels}));
}

/**
 *  @brief Project every present media modality's raw signal into the Float32 entry state.
 *
 *  For each present modality zero @p patch_scratch , stage only that modality's cells in place
 *  (image / video pixels normalized by their per-channel mean / inverse-std, audio raw frames cast
 *  as-is — a cell's content shares the flat grid position of its state), multiply by the packed
 *  projection, and add the product into @p entry_state , so the zero non-modality rows leave every
 *  other cell untouched — no scatter, no atomics. A modality is present iff its projection is
 *  packed. Shared verbatim by both towers' forwards; the text entry (a kernel) is the caller's.
 */
static util::expected_t project_media_entries(
    multimodal_batch_on_gpu_t const& batch, util::bf16r2_tensor_arena_t& patch_scratch,
    util::f32r1_tensor_arena_t& image_mean, util::f32r1_tensor_arena_t& image_inverse_std,
    util::b8r1_tensor_arena_t& packed_image, util::f32r1_tensor_arena_t& video_mean,
    util::f32r1_tensor_arena_t& video_inverse_std, util::b8r1_tensor_arena_t& packed_video,
    util::b8r1_tensor_arena_t& packed_audio, util::f32r2_span_t entry_state, util::f32r1_span_t products,
    util::b8r1_span_t workspace, util::gpu_numerics_t const& numerics, util::executor_stream_t& stream) noexcept {
    std::size_t const columns = batch.tokens.extent(1);
    std::size_t const live_tokens = static_cast<std::size_t>(batch.tokens.extent(0)) * columns;
    std::size_t const hidden = entry_state.extent(1);
    dim3 const block_shape {util::kernel_block_size_default_k, 1u, 1u};
    dim3 const segment_grid {static_cast<util::u32_t>(batch.live_segments()), 1u, 1u};
    util::u32r1_view_t const segment_offsets = batch.segment_offsets.view();
    util::u32r1_view_t const segment_lengths = batch.segment_lengths.view();
    modality_view_t const segment_modality = batch.segment_modality.view();
    util::f32r2_span_t const projected {products.data(), live_tokens, hidden};

    auto add_projection = [&](util::bf16r2_view_t patches,
                              util::b8r1_tensor_arena_t const& packed) noexcept -> expected_t {
        util::expected_t staged = util::multiply_bf16(patches, packed.view(), projected, workspace, numerics, stream);
        if (staged)
            staged = util::numkong_result(numerics.sum_f32(entry_state.data(), projected.data(), live_tokens * hidden,
                                                           entry_state.data(), util::numkong_stream(stream)),
                                          "entry projection");
        return staged;
    };
    // One pixel modality's forward: zero the scratch, normalize its cells in place,
    // add the projection.
    auto project_pixels = [&](nk::tensor_view<util::pixel_t, 3> raw, modality_t target, util::f32r1_view_t mean,
                              util::f32r1_view_t inverse_std,
                              util::b8r1_tensor_arena_t const& packed) noexcept -> expected_t {
        util::u32_t const scalars = static_cast<util::u32_t>(raw.extent(1)) * static_cast<util::u32_t>(raw.extent(2));
        util::bf16r2_span_t const patches {patch_scratch.data(), live_tokens, scalars};
        util::expected_t staged = stage_pixel_patches(raw, target, mean, inverse_std, segment_offsets, segment_lengths,
                                                      segment_modality, segment_grid, patches, stream);
        if (!staged) return staged;
        return add_projection(patches, packed);
    };

    util::expected_t staged {};
    if (packed_image.data() != nullptr && batch.images.data() != nullptr) {
        std::size_t const spatial = static_cast<std::size_t>(batch.images.extent(2)) * batch.images.extent(3);
        staged = project_pixels(batch.images.view().reshape<3>({live_tokens, spatial, batch.images.extent(4)}),
                                modality_t::image_k, image_mean.view(), image_inverse_std.view(), packed_image);
        if (!staged) return staged;
    }
    if (packed_video.data() != nullptr && batch.videos.data() != nullptr) {
        std::size_t const spatial = static_cast<std::size_t>(batch.videos.extent(2)) * batch.videos.extent(3) *
                                    batch.videos.extent(4);
        staged = project_pixels(batch.videos.view().reshape<3>({live_tokens, spatial, batch.videos.extent(5)}),
                                modality_t::video_k, video_mean.view(), video_inverse_std.view(), packed_video);
        if (!staged) return staged;
    }
    if (packed_audio.data() != nullptr && batch.audio_samples.data() != nullptr) {
        util::u32_t const scalars = static_cast<util::u32_t>(batch.audio_samples.extent(2));
        util::bf16r2_span_t const patches {patch_scratch.data(), live_tokens, scalars};
        if (util::expected_t zeroed = util::zero_async(patches, stream); !zeroed) return zeroed;
        nk::tensor_view<util::f32_t, 2> const raw = batch.audio_samples.view().reshape<2>({live_tokens, scalars});
        staged = util::launch_kernel(&tower_audio_segment_kernel_, segment_grid, block_shape, stream, raw,
                                     segment_offsets, segment_lengths, segment_modality, patches);
        if (staged) staged = add_projection(patches, packed_audio);
    }
    return staged;
}

/**
 *  @brief Fold the packed entry gradient against each present media modality's re-staged patches
 *      into that modality's projection weight gradient.
 *
 *  Re-stage exactly as @ref project_media_entries (segment-driven, so non-modality rows stay zero),
 *  then take the weight gradient through the blocks' shared @p scratch — the backward twin of
 *  @ref project_media_entries . A modality is present iff its gradient is allocated.
 */
static util::expected_t project_media_weight_grads(
    multimodal_batch_on_gpu_t const& batch, util::bf16r2_tensor_arena_t& patch_scratch, util::bf16r2_view_t entry_grad,
    util::f32r1_tensor_arena_t& image_mean, util::f32r1_tensor_arena_t& image_inverse_std,
    util::bf16r2_tensor_arena_t& image_projection_grad, util::f32r1_tensor_arena_t& video_mean,
    util::f32r1_tensor_arena_t& video_inverse_std, util::bf16r2_tensor_arena_t& video_projection_grad,
    util::bf16r2_tensor_arena_t& audio_projection_grad, transformer_scratch_t& scratch,
    util::gpu_numerics_t const& numerics, util::executor_stream_t& stream) noexcept {
    std::size_t const columns = batch.tokens.extent(1);
    std::size_t const live_tokens = static_cast<std::size_t>(batch.tokens.extent(0)) * columns;
    dim3 const block_shape {util::kernel_block_size_default_k, 1u, 1u};
    dim3 const segment_grid {static_cast<util::u32_t>(batch.live_segments()), 1u, 1u};
    util::u32r1_view_t const segment_offsets = batch.segment_offsets.view();
    util::u32r1_view_t const segment_lengths = batch.segment_lengths.view();
    modality_view_t const segment_modality = batch.segment_modality.view();

    auto weight_gradient = [&](util::bf16r2_view_t patches, util::bf16r2_span_t projection_grad) noexcept {
        return util::weight_gradient_bf16(entry_grad, patches, projection_grad, scratch.transposed_grad.span(),
                                          scratch.packed_input.span(), scratch.weight_grad_products.span(),
                                          scratch.product_workspace.span(), numerics, stream);
    };
    // One pixel modality's weight grad: re-stage its cells, then fold the whole entry
    // gradient against them.
    auto project_pixels_grad = [&](nk::tensor_view<util::pixel_t, 3> raw, modality_t target, util::f32r1_view_t mean,
                                   util::f32r1_view_t inverse_std,
                                   util::bf16r2_span_t projection_grad) noexcept -> expected_t {
        util::u32_t const scalars = static_cast<util::u32_t>(raw.extent(1)) * static_cast<util::u32_t>(raw.extent(2));
        util::bf16r2_span_t const patches {patch_scratch.data(), live_tokens, scalars};
        util::expected_t staged = stage_pixel_patches(raw, target, mean, inverse_std, segment_offsets, segment_lengths,
                                                      segment_modality, segment_grid, patches, stream);
        if (!staged) return staged;
        return weight_gradient(patches, projection_grad);
    };

    util::expected_t staged {};
    if (image_projection_grad.data() != nullptr && batch.images.data() != nullptr) {
        std::size_t const spatial = static_cast<std::size_t>(batch.images.extent(2)) * batch.images.extent(3);
        staged = project_pixels_grad(batch.images.view().reshape<3>({live_tokens, spatial, batch.images.extent(4)}),
                                     modality_t::image_k, image_mean.view(), image_inverse_std.view(),
                                     image_projection_grad.span());
        if (!staged) return staged;
    }
    if (video_projection_grad.data() != nullptr && batch.videos.data() != nullptr) {
        std::size_t const spatial = static_cast<std::size_t>(batch.videos.extent(2)) * batch.videos.extent(3) *
                                    batch.videos.extent(4);
        staged = project_pixels_grad(batch.videos.view().reshape<3>({live_tokens, spatial, batch.videos.extent(5)}),
                                     modality_t::video_k, video_mean.view(), video_inverse_std.view(),
                                     video_projection_grad.span());
        if (!staged) return staged;
    }
    if (audio_projection_grad.data() != nullptr && batch.audio_samples.data() != nullptr) {
        util::u32_t const scalars = static_cast<util::u32_t>(batch.audio_samples.extent(2));
        util::bf16r2_span_t const patches {patch_scratch.data(), live_tokens, scalars};
        if (util::expected_t zeroed = util::zero_async(patches, stream); !zeroed) return zeroed;
        nk::tensor_view<util::f32_t, 2> const raw = batch.audio_samples.view().reshape<2>({live_tokens, scalars});
        staged = util::launch_kernel(&tower_audio_segment_kernel_, segment_grid, block_shape, stream, raw,
                                     segment_offsets, segment_lengths, segment_modality, patches);
        if (staged) staged = weight_gradient(patches, audio_projection_grad.span());
    }
    return staged;
}

util::expected<encoder_tower_bf16_t> encoder_tower_bf16_t::make(util::gpu_arena_t& arena, encoder_tower_config_t config,
                                                                multimodal_batch_shape_t shape,
                                                                util::gpu_numerics_t const& numerics,
                                                                util::executor_stream_t& stream) noexcept {
    using result_t = util::expected<encoder_tower_bf16_t>;
    if (config.depth == 0)
        return result_t::fail(util::status_code_t::invalid_argument_k, "A tower needs at least one block");
    if (config.vocabulary == 0)
        return result_t::fail(util::status_code_t::invalid_argument_k,
                              "the token entry is the only entry wired so far; " //
                              "vocabulary must be non-zero");
    if (config.rope_max_positions == 0)
        return result_t::fail(util::status_code_t::invalid_argument_k,
                              "rope_max_positions must cover the longest sequence");

    encoder_tower_bf16_t tower;
    tower.config_ = config;
    tower.numerics_ = numerics;

    std::size_t const hidden = config.block.hidden;
    std::size_t const tokens = config.block.max_tokens;
    std::size_t const segments = config.block.max_segments;
    std::size_t const vocabulary = config.vocabulary;
    util::gpu_arena_alloc<util::bf16_t> bf16_alloc {arena};
    util::gpu_arena_alloc<util::f32_t> f32_alloc {arena};
    util::gpu_arena_alloc<util::u32_t> u32_alloc {arena};
    util::gpu_arena_alloc<util::b8_t> b8_alloc {arena};
    util::gpu_arena_alloc<util::i16_t> i16_alloc {arena};

    // The token embedding table + its gradient, and the deterministic-scatter double buffers.
    util::gpu_arena_alloc<util::token_id_t> token_alloc {arena};
    bool allocated = util::allocate_uninitialized(tower.entry_weight_, {vocabulary, hidden}, bf16_alloc) &&
                     util::allocate_uninitialized(tower.entry_weight_grad_, {vocabulary, hidden}, bf16_alloc) &&
                     util::allocate_uninitialized(tower.sort_keys_, {2 * tokens}, token_alloc) &&
                     util::allocate_uninitialized(tower.sort_values_, {2 * tokens}, u32_alloc);
    if (allocated) {
        std::size_t sort_bytes = 0;
        cub::DeviceRadixSort::SortPairs(nullptr, sort_bytes, tower.sort_keys_.data(), tower.sort_keys_.data() + tokens,
                                        tower.sort_values_.data(), tower.sort_values_.data() + tokens,
                                        static_cast<int>(tokens));
        allocated = util::allocate_uninitialized(tower.sort_workspace_, {sort_bytes}, b8_alloc);
    }
    if (!allocated)
        return result_t::fail(util::status_code_t::out_of_memory_k, "token entry allocation failed (arena_used={})",
                              arena.used());

    // Final norm, attention-pool query, and the head weights, each with their gradient.
    allocated = util::allocate_uninitialized(tower.final_norm_scale_, {hidden}, bf16_alloc) &&
                util::allocate_uninitialized(tower.final_norm_scale_grad_, {hidden}, bf16_alloc) &&
                util::allocate_uninitialized(tower.widened_final_norm_scale_, {hidden}, f32_alloc) &&
                util::allocate_uninitialized(tower.pool_query_, {hidden}, bf16_alloc) &&
                util::allocate_uninitialized(tower.pool_query_grad_, {hidden}, bf16_alloc) &&
                util::allocate_uninitialized(tower.head_norm_scale_, {hidden}, bf16_alloc) &&
                util::allocate_uninitialized(tower.head_norm_scale_grad_, {hidden}, bf16_alloc) &&
                util::allocate_uninitialized(tower.head_fc1_, {hidden, hidden}, bf16_alloc) &&
                util::allocate_uninitialized(tower.head_fc1_grad_, {hidden, hidden}, bf16_alloc) &&
                util::allocate_uninitialized(tower.head_fc2_, {hidden, hidden}, bf16_alloc) &&
                util::allocate_uninitialized(tower.head_fc2_grad_, {hidden, hidden}, bf16_alloc);
    if (!allocated)
        return result_t::fail(util::status_code_t::out_of_memory_k, "head weights allocation failed (arena_used={})",
                              arena.used());

    // Forward stashes and the head norm's inverse-rms stash.
    allocated = util::allocate_uninitialized(tower.entry_output_, {tokens, hidden}, bf16_alloc) &&
                util::allocate_uninitialized(tower.normalized_, {tokens, hidden}, bf16_alloc) &&
                util::allocate_uninitialized(tower.pooled_, {segments, hidden}, bf16_alloc) &&
                util::allocate_uninitialized(tower.head_normalized_, {segments, hidden}, bf16_alloc) &&
                util::allocate_uninitialized(tower.head_hidden_, {segments, hidden}, bf16_alloc) &&
                util::allocate_uninitialized(tower.head_activated_, {segments, hidden}, bf16_alloc) &&
                util::allocate_uninitialized(tower.head_inverse_rms_, {segments}, f32_alloc) &&
                util::allocate_uninitialized(tower.coords_, {tokens, 3}, i16_alloc);
    if (!allocated)
        return result_t::fail(util::status_code_t::out_of_memory_k, "stashes allocation failed (arena_used={})",
                              arena.used());

    // The activation and gradient ping-pong buffers.
    allocated = util::allocate_uninitialized(tower.activations_a_, {tokens, hidden}, f32_alloc) &&
                util::allocate_uninitialized(tower.activations_b_, {tokens, hidden}, f32_alloc) &&
                util::allocate_uninitialized(tower.normalized_grad_, {tokens, hidden}, bf16_alloc) &&
                util::allocate_uninitialized(tower.token_grad_a_, {tokens, hidden}, f32_alloc) &&
                util::allocate_uninitialized(tower.token_grad_b_, {tokens, hidden}, f32_alloc) &&
                util::allocate_uninitialized(tower.segment_grad_a_, {segments, hidden}, bf16_alloc) &&
                util::allocate_uninitialized(tower.segment_grad_b_, {segments, hidden}, bf16_alloc);
    if (!allocated)
        return result_t::fail(util::status_code_t::out_of_memory_k, "ping-pong allocation failed (arena_used={})",
                              arena.used());

    // The RoPE angle tables (model state; the frontend derives the per-token coordinates).

    auto [angles, make_angles_status] = rope_angles_t::make(arena, config.rope_max_positions, config.rope,
                                                            config.rope_base, stream);
    if (!make_angles_status) return result_t::fail(std::move(make_angles_status));
    tower.angles_ = std::move(angles);

    auto [pool, make_pool_status] = tower_pool_t::make(arena, config.block, numerics, stream);
    if (!make_pool_status) return result_t::fail(std::move(make_pool_status));
    tower.pool_ = std::move(pool);
    if (config.token_width != 0) {
        auto [token_head, make_token_head_status] = tower_token_head_t::make(arena, config.block, config.token_width,
                                                                             numerics);
        if (!make_token_head_status) return result_t::fail(std::move(make_token_head_status));
        tower.token_head_ = std::move(token_head);
    }

    // Media entries: each present modality patch-cuts its raw signal and projects it through a
    // NumKong pack. A modality is present iff its geometry is fully specified — zero extents leave
    // its projection, pack, and scratch untouched. Fan-ins are per-modality: image is
    // ph·pw·image_channels, video folds video_tube_frames ahead of ph·pw·video_channels, and audio
    // — a 1-D signal, unpatched — is just chunk_samples raw samples per frame (its projection is
    // the learnable spectral frontend). Image and video pixels take an ImageNet-style per-channel
    // normalization; audio raw frames upload no constants.

    bool const image_present = config.image_patch_height != 0 && config.image_patch_width != 0;
    bool const video_present = config.video_tube_frames != 0 && config.video_patch_height != 0 &&
                               config.video_patch_width != 0;
    bool const audio_present = config.audio_chunk_samples != 0;
    if (image_present && config.image_patch_height != config.image_patch_width)
        return result_t::fail(util::status_code_t::invalid_argument_k, "image patches must be square ({}x{})",
                              config.image_patch_height, config.image_patch_width);
    if (image_present && (config.image_channels == 0 || config.image_channels > 4))
        return result_t::fail(util::status_code_t::invalid_argument_k, "image_channels must be 1..4 ({})",
                              config.image_channels);
    if (video_present && (config.video_channels == 0 || config.video_channels > 3))
        return result_t::fail(util::status_code_t::invalid_argument_k, "video_channels must be 1..3 ({})",
                              config.video_channels);

    util::u32_t const image_patch_scalars = image_present
                                                ? patch_scalars(config.image_patch_height, config.image_channels)
                                                : 0u;
    util::u32_t const video_tube_scalars = video_present ? config.video_tube_frames * config.video_channels *
                                                               config.video_patch_height * config.video_patch_width
                                                         : 0u;
    util::u32_t const audio_frame_scalars = audio_present ? config.audio_chunk_samples : 0u;
    util::u32_t const max_tokens32 = config.block.max_tokens;

    if (image_present) {
        if (util::expected_t uploaded = upload_pixel_constants(tower.image_pixel_mean_, tower.image_pixel_inverse_std_,
                                                               config.image_pixel_mean, config.image_pixel_std,
                                                               config.image_channels, f32_alloc, arena, stream);
            !uploaded)
            return result_t::fail(std::move(uploaded));
        allocated = util::allocate_uninitialized(tower.image_projection_, {hidden, image_patch_scalars}, bf16_alloc) &&
                    util::allocate_uninitialized(tower.image_projection_grad_, {hidden, image_patch_scalars},
                                                 bf16_alloc);
        if (!allocated)
            return result_t::fail(util::status_code_t::out_of_memory_k,
                                  "image projection allocation failed (arena_used={})", arena.used());
    }
    if (video_present) {
        if (util::expected_t uploaded = upload_pixel_constants(tower.video_pixel_mean_, tower.video_pixel_inverse_std_,
                                                               config.video_pixel_mean, config.video_pixel_std,
                                                               config.video_channels, f32_alloc, arena, stream);
            !uploaded)
            return result_t::fail(std::move(uploaded));
        allocated = util::allocate_uninitialized(tower.video_projection_, {hidden, video_tube_scalars}, bf16_alloc) &&
                    util::allocate_uninitialized(tower.video_projection_grad_, {hidden, video_tube_scalars},
                                                 bf16_alloc);
        if (!allocated)
            return result_t::fail(util::status_code_t::out_of_memory_k,
                                  "video projection allocation failed (arena_used={})", arena.used());
    }
    if (audio_present) {
        allocated = util::allocate_uninitialized(tower.audio_projection_, {hidden, audio_frame_scalars}, bf16_alloc) &&
                    util::allocate_uninitialized(tower.audio_projection_grad_, {hidden, audio_frame_scalars},
                                                 bf16_alloc);
        if (!allocated)
            return result_t::fail(util::status_code_t::out_of_memory_k,
                                  "audio projection allocation failed (arena_used={})", arena.used());
    }

    auto allocate_pack = [&](util::b8r1_tensor_arena_t& packed, std::size_t depth) noexcept -> expected_t {
        auto [pack, allocate_status] = util::allocate_pack_bf16(hidden, depth, tower.numerics_, arena);
        if (!allocate_status) return util::expected_t::fail(std::move(allocate_status));
        packed = std::move(pack);
        return {};
    };
    util::expected_t packs = allocate_pack(tower.packed_head_fc1_, hidden);
    if (packs) packs = allocate_pack(tower.packed_head_fc2_, hidden);
    if (packs) packs = allocate_pack(tower.packed_head_fc1_transposed_, hidden);
    if (packs) packs = allocate_pack(tower.packed_head_fc2_transposed_, hidden);
    if (packs && image_present) // raw pixels are never differentiated, so no transposed pack
        packs = allocate_pack(tower.packed_image_projection_, image_patch_scalars);
    if (packs && video_present) packs = allocate_pack(tower.packed_video_projection_, video_tube_scalars);
    if (packs && audio_present) packs = allocate_pack(tower.packed_audio_projection_, audio_frame_scalars);
    if (!packs) return result_t::fail(std::move(packs));

    util::u32_t const max_entry_scalars = fu::max_of(fu::max_of(image_patch_scalars, video_tube_scalars),
                                                     audio_frame_scalars);
    if (max_entry_scalars != 0) {
        if (!util::allocate_uninitialized(tower.patch_scratch_, {max_tokens32, max_entry_scalars}, bf16_alloc))
            return result_t::fail(util::status_code_t::out_of_memory_k,
                                  "patch scratch allocation failed (arena_used={})", arena.used());
    }

    // The block stack, over one scratch wide enough for the entries' and the head's
    // weight gradients too.
    if (st::failed(tower.blocks_.resize(config.depth)))
        return result_t::fail(util::status_code_t::out_of_memory_k, "block table allocation failed ({})", config.depth);
    util::u32_t const entry_scalars[3] = {image_patch_scalars, video_tube_scalars, audio_frame_scalars};
    auto [scratch, make_scratch_status] = transformer_scratch_t::make(arena, config.block, entry_scalars,
                                                                      config.token_width, numerics, stream);
    if (!make_scratch_status) return result_t::fail(std::move(make_scratch_status));
    tower.scratch_ = util::allocate_unique<transformer_scratch_t>(st::default_allocator_t {}, std::move(scratch));
    if (!tower.scratch_) return result_t::fail(util::status_code_t::out_of_memory_k, "block scratch allocation failed");
    for (util::u32_t layer_index = 0; layer_index != config.depth; ++layer_index) {
        auto [block, make_block_status] = transformer_block_bf16_t::make(arena, *tower.scratch_, config.block,
                                                                         numerics);
        if (!make_block_status) return result_t::fail(std::move(make_block_status));
        tower.blocks_[layer_index] = std::move(block);
    }
    return result_t {std::move(tower)};
}

util::expected<tower_pool_t> tower_pool_t::make(util::gpu_arena_t& arena, transformer_block_config_t const& block,
                                                util::gpu_numerics_t const& numerics,
                                                util::executor_stream_t& stream) noexcept {
    using result_t = util::expected<tower_pool_t>;
    tower_pool_t pool;
    pool.numerics_ = numerics;
    std::size_t const segments = block.max_segments;
    std::size_t const heads = block.hidden / transformer_head_dim_k;

    // Live tokens of all segments together never exceed the batch, however they split.
    std::size_t const tokens = fu::min_of<std::size_t>(block.max_tokens, segments * block.max_segment_tokens);
    nk_size_t packed_bytes = 0;
    if (nk_status_t const status = numerics.attention_pack_size_bf16(heads, transformer_head_dim_k, tokens, segments,
                                                                     &packed_bytes);
        status != nk_success_k)
        return result_t::fail(util::status_code_t::device_k, "pool pack sizing failed: {}", nk_status_name(status));
    st::basic_vector<util::u32_t> host;
    if (st::failed(host.resize(segments + 1u)))
        return result_t::fail(util::status_code_t::out_of_memory_k, "pool staging allocation failed ({} segments)",
                              segments);
    for (std::size_t segment = 0; segment <= segments; ++segment) host[segment] = static_cast<util::u32_t>(segment);

    util::gpu_arena_alloc<util::f32_t> const f32_alloc {arena};
    bool const allocated = util::allocate_uninitialized(pool.query_offsets_, {segments + 1u},
                                                        util::gpu_arena_alloc<util::u32_t> {arena}) &&
                           util::allocate_uninitialized(pool.packed_, {static_cast<std::size_t>(packed_bytes)},
                                                        util::gpu_arena_alloc<util::b8_t> {arena}) &&
                           util::allocate_uninitialized(pool.pooled_, {segments, block.hidden}, f32_alloc) &&
                           util::allocate_uninitialized(pool.log_sum_exp_, {segments, heads}, f32_alloc) &&
                           util::allocate_uninitialized(pool.pooled_grad_, {segments, block.hidden}, f32_alloc) &&
                           util::allocate_uninitialized(pool.query_partials_, {segments, block.hidden}, f32_alloc);
    if (!allocated)
        return result_t::fail(util::status_code_t::out_of_memory_k, "pool allocation failed (arena_used={})",
                              arena.used());
    // A pageable source is staged before the async copy returns, so `host` may die here.
    if (util::expected_t uploaded = util::copy_host_to_device(std::span<util::u32_t const> {host},
                                                              pool.query_offsets_.span(), stream);
        !uploaded)
        return result_t::fail(std::move(uploaded));
    return result_t {std::move(pool)};
}

util::expected_t tower_pool_t::forward(util::bf16r1_view_t query, util::bf16r2_view_t states,
                                       util::u32r1_view_t segment_offsets, util::u32r1_view_t segment_lengths,
                                       util::bf16r2_span_t pooled, util::executor_stream_t& stream) noexcept {
    std::size_t const segments = pooled_.extent(0), hidden = pooled_.extent(1);
    std::size_t const heads = hidden / transformer_head_dim_k;
    nk_bf16_t const* const states_data = nk::as_values<nk_bf16_t>(nk::as_bytes(states)).data();
    nk_status_t status = numerics_.attention_pack_bf16(
        heads, transformer_head_dim_k, segment_offsets.data(), segment_lengths.data(), segments, states_data,
        hidden * sizeof(util::bf16_t), states_data, hidden * sizeof(util::bf16_t), packed_.data(), 0, segments * heads,
        util::numkong_stream(stream));
    if (status == nk_success_k)
        status = numerics_.attend_bf16(heads, heads, transformer_head_dim_k, query_offsets_.data(), segments,
                                       transformer_attention_scale(), NUMKONG_SIZE_MAX, NUMKONG_SIZE_MAX,
                                       nk::as_values<nk_bf16_t>(nk::as_bytes(query)).data(), 0, packed_.data(),
                                       pooled_.data(), hidden * sizeof(util::f32_t), log_sum_exp_.data(), 0,
                                       NUMKONG_SIZE_MAX, NUMKONG_NULL, 0, util::numkong_stream(stream));
    if (status == nk_success_k)
        status = numerics_.cast(pooled_.data(), nk_f32_k, pooled.data(), nk_bf16_k, segments * hidden,
                                util::numkong_stream(stream));
    if (status != nk_success_k)
        return util::expected_t::fail(util::status_code_t::device_k, "attention pool failed: {}",
                                      nk_status_name(status));
    return {};
}

util::expected_t tower_pool_t::backward(util::bf16r1_view_t query, util::bf16r2_view_t pooled_grad,
                                        util::f32r2_span_t key_grad, util::f32r2_span_t value_grad,
                                        util::bf16r1_span_t query_grad, util::executor_stream_t& stream) noexcept {
    std::size_t const segments = pooled_.extent(0), hidden = pooled_.extent(1);
    std::size_t const heads = hidden / transformer_head_dim_k;
    std::size_t const tokens = key_grad.extent(0);
    // NumKong never writes rows past a segment's live keys, nor the query rows of
    // key-less PAD segments.
    for (util::f32_t* const gradient : {key_grad.data(), value_grad.data()})
        if (util::expected_t zeroed = util::zero_async(util::f32r1_span_t {gradient, tokens * hidden}, stream); !zeroed)
            return zeroed;
    if (util::expected_t zeroed = util::zero_async(util::f32r1_span_t {query_partials_.data(), segments * hidden},
                                                   stream);
        !zeroed)
        return zeroed;
    nk_status_t status = numerics_.cast(pooled_grad.data(), nk_bf16_k, pooled_grad_.data(), nk_f32_k, segments * hidden,
                                        util::numkong_stream(stream));
    if (status == nk_success_k)
        status = numerics_.attend_gradients_bf16(
            heads, heads, transformer_head_dim_k, query_offsets_.data(), segments, transformer_attention_scale(),
            NUMKONG_SIZE_MAX, NUMKONG_SIZE_MAX, nk::as_values<nk_bf16_t>(nk::as_bytes(query)).data(), 0, packed_.data(),
            pooled_.data(), pooled_grad_.data(), hidden * sizeof(util::f32_t), log_sum_exp_.data(),
            query_partials_.data(), hidden * sizeof(util::f32_t), key_grad.data(), value_grad.data(),
            key_grad.stride_bytes(0), 0, NUMKONG_SIZE_MAX, NUMKONG_NULL, 0, util::numkong_stream(stream));
    if (status == nk_success_k)
        status = numerics_.sum_f32(key_grad.data(), value_grad.data(), tokens * hidden, key_grad.data(),
                                   util::numkong_stream(stream));
    if (status != nk_success_k)
        return util::expected_t::fail(util::status_code_t::device_k, "attention pool backward failed: {}",
                                      nk_status_name(status));
    dim3 const channel_grid {static_cast<util::u32_t>(util::divide_round_up(hidden, util::kernel_block_size_default_k)),
                             1u, 1u};
    return util::launch_kernel(&tower_pool_query_grad_kernel_, channel_grid,
                               dim3 {util::kernel_block_size_default_k, 1u, 1u}, stream, query_partials_.view(),
                               query_grad);
}

/** The rows segment @p segment contributes to the token head: its live tokens past the prefix, or
 *  none when it plays no late-interaction side. */
[[nodiscard]] static __device__ inline util::u32_t tower_token_span_(multimodal_batch_view_t const& batch,
                                                                     util::u32_t segment) noexcept {
    util::u32_t const length = batch.segment_lengths[segment], prefix = batch.segment_prefix_length[segment];
    bool const sided = batch.segment_side[segment] != late_interaction_side_t::none_k;
    return sided && length > prefix ? length - prefix : 0u;
}

/** The flat state row compact row @p row of the token head reads, or @c ~0u past the live total. */
[[nodiscard]] static __device__ inline util::u32_t tower_token_source_(multimodal_batch_view_t const& batch,
                                                                       util::u32r1_view_t token_offsets,
                                                                       util::u32_t row) noexcept {
    util::u32_t const segments = static_cast<util::u32_t>(token_offsets.extent(0) - 1u);
    if (row >= token_offsets[segments]) return ~0u;
    util::u32_t const segment = static_cast<util::u32_t>(cub::UpperBound(token_offsets.data(), segments + 1u, row)) -
                                1u;
    return batch.segment_offsets[segment] + batch.segment_prefix_length[segment] + (row - token_offsets[segment]);
}

/**
 *  @brief The token head's compact offsets: the exclusive scan of every segment's span, in segment
 *      order, with the live total last.
 *
 *  __grid_size__ @c [1,1,1] ; one CTA scans the segments in chunks of its width; no
 *  dynamic shared memory.
 */
static __global__ void tower_token_offsets_kernel_(multimodal_batch_view_t batch, util::u32r1_span_t token_offsets) {
    using block_scan_t = cub::BlockScan<util::u32_t, util::kernel_block_size_default_k>;
    __shared__ typename block_scan_t::TempStorage scan_storage;
    __shared__ util::u32_t carried;
    util::u32_t const segments = static_cast<util::u32_t>(token_offsets.extent(0) - 1u);
    if (threadIdx.x == 0u) carried = 0u;
    __syncthreads();
    for (util::u32_t chunk = 0; chunk < segments; chunk += blockDim.x) {
        util::u32_t const segment = chunk + threadIdx.x;
        util::u32_t const span = segment < segments ? tower_token_span_(batch, segment) : 0u;
        util::u32_t exclusive = 0, chunk_total = 0;
        block_scan_t(scan_storage).ExclusiveSum(span, exclusive, chunk_total);
        if (segment < segments) token_offsets[segment] = carried + exclusive;
        __syncthreads();
        if (threadIdx.x == 0u) carried += chunk_total;
        __syncthreads();
    }
    if (threadIdx.x == 0u) token_offsets[segments] = carried;
}

/**
 *  @brief Gather every compact row of the token head from its state row, zeroing the rows past
 *      the live total.
 *
 *  __grid_size__ @c [rows,1,1] ; one CTA per compact row; threads stripe the channels; no
 *  dynamic shared memory.
 */
static __global__ void tower_token_gather_kernel_(util::bf16r2_view_t states, multimodal_batch_view_t batch,
                                                  util::u32r1_view_t token_offsets, util::bf16r2_span_t gathered) {
    util::u32_t const row = blockIdx.x;
    util::u32_t const source = tower_token_source_(batch, token_offsets, row);
    for (std::size_t channel = threadIdx.x; channel < gathered.extent(1); channel += blockDim.x)
        gathered[row, channel] = source != ~0u ? states[source, channel] : __float2bfloat16(0.0f);
}

/**
 *  @brief Add every live compact row's gradient onto its state row; each state row receives at most
 *      one, so the fold is order-free.
 *
 *  __grid_size__ @c [rows,1,1] ; one CTA per compact row; threads stripe the channels; no
 *  dynamic shared memory.
 */
static __global__ void tower_token_scatter_kernel_(util::bf16r2_view_t gathered_grad, multimodal_batch_view_t batch,
                                                   util::u32r1_view_t token_offsets, util::f32r2_span_t states_grad) {
    util::u32_t const row = blockIdx.x;
    util::u32_t const source = tower_token_source_(batch, token_offsets, row);
    if (source == ~0u) return;
    for (std::size_t channel = threadIdx.x; channel < gathered_grad.extent(1); channel += blockDim.x)
        states_grad[source, channel] += __bfloat162float(gathered_grad[row, channel]);
}

/**
 *  @brief Per-row L2 normalization @c v = p/max(‖p‖,√ε) , stashing the inverse norm
 *      for the backward.
 *
 *  __grid_size__ @c [rows,1,1] ; one CTA per row; threads stripe the width; no
 *  dynamic shared memory.
 */
static __global__ void tower_token_normalize_kernel_(util::f32r2_view_t projected, util::f32r1_span_t inverse_norms,
                                                     util::bf16r2_span_t vectors, util::f32_t epsilon) {
    util::u32_t const row = blockIdx.x;
    std::size_t const width = projected.extent(1);
    util::f32_t thread_squares = 0.0f;
    for (std::size_t channel = threadIdx.x; channel < width; channel += blockDim.x)
        thread_squares += projected[row, channel] * projected[row, channel];
    util::f32_t const inverse_norm = rsqrtf(
        std::fmax(util::block_reduce_broadcast<util::kernel_block_size_default_k>(thread_squares), epsilon));
    for (std::size_t channel = threadIdx.x; channel < width; channel += blockDim.x)
        vectors[row, channel] = __float2bfloat16(projected[row, channel] * inverse_norm);
    if (threadIdx.x == 0u) inverse_norms[row] = inverse_norm;
}

/**
 *  @brief The L2 normalization's backward @c dp = (dv − (u · dv) · u)/‖p‖ with @c u = p/‖p‖ .
 *
 *  __grid_size__ @c [rows,1,1] ; one CTA per row; threads stripe the width; no
 *  dynamic shared memory.
 */
static __global__ void tower_token_normalize_backward_kernel_(util::f32r2_view_t projected,
                                                              util::f32r1_view_t inverse_norms,
                                                              util::bf16r2_view_t vectors_grad,
                                                              util::bf16r2_span_t projected_grad) {
    util::u32_t const row = blockIdx.x;
    std::size_t const width = projected.extent(1);
    util::f32_t const inverse_norm = inverse_norms[row];
    util::f32_t thread_dot = 0.0f;
    for (std::size_t channel = threadIdx.x; channel < width; channel += blockDim.x)
        thread_dot += projected[row, channel] * inverse_norm * __bfloat162float(vectors_grad[row, channel]);
    util::f32_t const dot = util::block_reduce_broadcast<util::kernel_block_size_default_k>(thread_dot);
    for (std::size_t channel = threadIdx.x; channel < width; channel += blockDim.x) {
        util::f32_t const unit = projected[row, channel] * inverse_norm;
        projected_grad[row, channel] = __float2bfloat16((__bfloat162float(vectors_grad[row, channel]) - dot * unit) *
                                                        inverse_norm);
    }
}

util::expected<tower_token_head_t> tower_token_head_t::make(util::gpu_arena_t& arena,
                                                            transformer_block_config_t const& block, util::u32_t width,
                                                            util::gpu_numerics_t const& numerics) noexcept {
    using result_t = util::expected<tower_token_head_t>;
    if (width == 0 || width % 8u != 0u)
        return result_t::fail(util::status_code_t::unsupported_k,
                              "the token width must be a positive multiple of 8 ({})", width);
    tower_token_head_t head;
    head.epsilon_ = block.rms_eps;
    head.numerics_ = numerics;
    std::size_t const hidden = block.hidden, tokens = block.max_tokens;
    util::gpu_arena_alloc<util::bf16_t> bf16_alloc {arena};
    util::gpu_arena_alloc<util::f32_t> f32_alloc {arena};
    bool const allocated = util::allocate_uninitialized(head.norm_scale_, {hidden}, bf16_alloc) &&
                           util::allocate_uninitialized(head.norm_scale_grad_, {hidden}, bf16_alloc) &&
                           util::allocate_uninitialized(head.projection_, {width, hidden}, bf16_alloc) &&
                           util::allocate_uninitialized(head.projection_grad_, {width, hidden}, bf16_alloc) &&
                           util::allocate_uninitialized(head.token_offsets_, {block.max_segments + 1u},
                                                        util::gpu_arena_alloc<util::u32_t> {arena}) &&
                           util::allocate_uninitialized(head.gathered_, {tokens, hidden}, bf16_alloc) &&
                           util::allocate_uninitialized(head.normalized_, {tokens, hidden}, bf16_alloc) &&
                           util::allocate_uninitialized(head.gathered_grad_, {tokens, hidden}, bf16_alloc) &&
                           util::allocate_uninitialized(head.inverse_rms_, {tokens}, f32_alloc) &&
                           util::allocate_uninitialized(head.inverse_norms_, {tokens}, f32_alloc) &&
                           util::allocate_uninitialized(head.projected_, {tokens, width}, f32_alloc) &&
                           util::allocate_uninitialized(head.vectors_, {tokens, width}, bf16_alloc) &&
                           util::allocate_uninitialized(head.projected_grad_, {tokens, width}, bf16_alloc);
    if (!allocated)
        return result_t::fail(util::status_code_t::out_of_memory_k, "token head allocation failed (arena_used={})",
                              arena.used());
    auto [pack, allocate_pack_status] = util::allocate_pack_bf16(width, hidden, head.numerics_, arena);
    if (!allocate_pack_status) return result_t::fail(std::move(allocate_pack_status));
    head.packed_projection_ = std::move(pack);
    auto [pack_transposed, allocate_pack_transposed_status] = util::allocate_pack_bf16(hidden, width, head.numerics_,
                                                                                       arena);
    if (!allocate_pack_transposed_status) return result_t::fail(std::move(allocate_pack_transposed_status));
    head.packed_projection_transposed_ = std::move(pack_transposed);
    return result_t {std::move(head)};
}

util::expected_t tower_token_head_t::forward(util::bf16r2_view_t states, multimodal_batch_view_t const& batch,
                                             util::executor_stream_t& stream) noexcept {
    std::size_t const tokens = gathered_.extent(0);
    dim3 const block_shape {util::kernel_block_size_default_k, 1u, 1u};
    dim3 const row_grid {static_cast<util::u32_t>(tokens), 1u, 1u};
    util::expected_t staged = util::launch_kernel(&tower_token_offsets_kernel_, dim3 {1u, 1u, 1u}, block_shape, stream,
                                                  batch, token_offsets_.span());
    if (staged)
        staged = util::launch_kernel(&tower_token_gather_kernel_, row_grid, block_shape, stream, states, batch,
                                     token_offsets_.view(), gathered_.span());
    if (staged)
        staged = util::launch_kernel(&rmsnorm_forward_kernel, row_grid, block_shape, stream, gathered_.view(),
                                     norm_scale_.view(), normalized_.span(), inverse_rms_.span(), epsilon_);
    if (staged)
        staged = util::multiply_bf16(normalized_.view(), packed_projection_.view(), projected_.span(),
                                     util::b8r1_span_t {}, numerics_, stream);
    if (staged)
        staged = util::launch_kernel(&tower_token_normalize_kernel_, row_grid, block_shape, stream, projected_.view(),
                                     inverse_norms_.span(), vectors_.span(), epsilon_);
    return staged;
}

util::expected_t tower_token_head_t::backward(util::bf16r2_view_t vectors_grad, multimodal_batch_view_t const& batch,
                                              util::f32r2_span_t states_grad, transformer_scratch_t& scratch,
                                              util::executor_stream_t& stream) noexcept {
    std::size_t const tokens = gathered_.extent(0), hidden = gathered_.extent(1);
    if (vectors_grad.extent(0) != tokens || vectors_grad.extent(1) != vectors_.extent(1))
        return util::expected_t::fail(util::status_code_t::unsupported_k,
                                      "token vectors_grad must be [{},{}] (got [{},{}])", tokens, vectors_.extent(1),
                                      vectors_grad.extent(0), vectors_grad.extent(1));
    dim3 const block_shape {util::kernel_block_size_default_k, 1u, 1u};
    dim3 const row_grid {static_cast<util::u32_t>(tokens), 1u, 1u};
    std::size_t const token_bands = util::divide_round_up(tokens, std::size_t {util::kernel_block_size_default_k});
    util::f32r2_span_t const scale_grad_partials {scratch.qkv_grad.data(), token_bands, hidden};
    util::f32r2_span_t const products {scratch.products.data(), tokens, hidden};
    util::expected_t staged = util::launch_kernel(&tower_token_normalize_backward_kernel_, row_grid, block_shape,
                                                  stream, projected_.view(), inverse_norms_.view(), vectors_grad,
                                                  projected_grad_.span());
    if (staged)
        staged = util::weight_gradient_bf16(projected_grad_.view(), normalized_.view(), projection_grad_.span(),
                                            scratch.transposed_grad.span(), scratch.packed_input.span(),
                                            scratch.weight_grad_products.span(), scratch.product_workspace.span(),
                                            numerics_, stream);
    if (staged)
        staged = util::multiply_bf16(projected_grad_.view(), packed_projection_transposed_.view(), products,
                                     scratch.product_workspace.span(), numerics_, stream);
    // The normalized stash is dead once the projection's weight gradient read it, so it holds the
    // narrowed data gradient into the norm's backward.
    if (staged)
        staged = util::numkong_result(numerics_.cast(products.data(), nk_f32_k, normalized_.data(), nk_bf16_k,
                                                     tokens * hidden, util::numkong_stream(stream)),
                                      "token head gradient narrowing");
    if (staged)
        staged = util::launch_kernel(&rmsnorm_backward_kernel, dim3 {static_cast<util::u32_t>(token_bands), 1u, 1u},
                                     block_shape, stream, gathered_.view(), norm_scale_.view(), inverse_rms_.view(),
                                     normalized_.view(), gathered_grad_.span(), scale_grad_partials);
    if (staged)
        staged = util::launch_kernel(
            &rmsnorm_scale_grad_kernel,
            dim3 {static_cast<util::u32_t>(util::divide_round_up(hidden, util::warp_size_k)), 1u, 1u}, block_shape,
            stream, util::f32r2_view_t {scale_grad_partials}, norm_scale_grad_.span());
    if (staged)
        staged = util::launch_kernel(&tower_token_scatter_kernel_, row_grid, block_shape, stream, gathered_grad_.view(),
                                     batch, token_offsets_.view(), states_grad);
    return staged;
}

util::expected_t tower_token_head_t::fill(st::basic_vector<util::differentiable_weights_t>& weights) noexcept {
    std::size_t const hidden = norm_scale_.extent(0);
    util::differentiable_weights_t norm {{},
                                         util::bf16r2_span_t {norm_scale_.data(), 1u, hidden},
                                         util::bf16r2_view_t {norm_scale_grad_.data(), 1u, hidden}};
    util::differentiable_weights_t projection {{}, projection_.span(), projection_grad_.view()};
    if (sz::failed(norm.name.assign("token_head.norm")) ||
        sz::failed(projection.name.assign("token_head.projection")) || st::failed(weights.push_back(std::move(norm))) ||
        st::failed(weights.push_back(std::move(projection))))
        return util::expected_t::fail(util::status_code_t::out_of_memory_k, "Weight table overflowed");
    return {};
}

util::expected_t tower_token_head_t::pack_weights(util::executor_stream_t& stream) noexcept {
    return util::pack_weight_bf16(projection_.view(), packed_projection_.span(), packed_projection_transposed_.span(),
                                  numerics_, stream);
}

util::expected<tower_token_head_t> tower_token_head_t::snapshot(util::gpu_arena_t& arena,
                                                                transformer_block_config_t const& block,
                                                                util::executor_stream_t& stream) const noexcept {
    using result_t = util::expected<tower_token_head_t>;
    auto [copy, status] = make(arena, block, static_cast<util::u32_t>(projection_.extent(0)), numerics_);
    if (!status) return result_t::fail(std::move(status));
    util::expected_t copied = util::copy_device_to_device(norm_scale_.view(), copy.norm_scale_.span(), stream);
    if (copied)
        copied = util::copy_device_to_device(projection_.view().flatten<1>(), copy.projection_.span().flatten<1>(),
                                             stream);
    if (copied)
        copied = util::pack_bf16(copy.projection_.view(), copy.packed_projection_.span(), copy.numerics_, stream);
    if (!copied) return result_t::fail(std::move(copied));
    return result_t {std::move(copy)};
}

util::expected_t encoder_tower_bf16_t::forward(multimodal_batch_on_gpu_t const& batch, util::bf16r2_span_t vertices,
                                               util::executor_stream_t& stream) noexcept {
    util::u32_t const hidden = config_.block.hidden;
    std::size_t const columns = batch.tokens.extent(1);
    std::size_t const live_tokens = static_cast<std::size_t>(batch.tokens.extent(0)) * columns;
    std::size_t const segments = batch.live_segments();
    if (live_tokens == 0 || live_tokens > config_.block.max_tokens || segments != config_.block.max_segments)
        return util::expected_t::fail(util::status_code_t::unsupported_k,
                                      "batch disagrees with the baked capacities (tokens={} segments={})", live_tokens,
                                      segments);

    // The step's live extent is the whole packed grid — modalities interleave, so there is no
    // per-modality row band to trim; PAD and inter-segment gap cells ride through as zeros. Resized
    // within each arena's reserved capacity (the check above makes this infallible; the bool is
    // still verified, never assumed).

    bool const resized = nk::succeeded(entry_output_.resize({live_tokens, hidden})) &&
                         nk::succeeded(normalized_.resize({live_tokens, hidden})) &&
                         nk::succeeded(activations_a_.resize({live_tokens, hidden})) &&
                         nk::succeeded(activations_b_.resize({live_tokens, hidden})) &&
                         nk::succeeded(coords_.resize({live_tokens, 3}));
    if (!resized)
        return util::expected_t::fail(util::status_code_t::unsupported_k,
                                      "tower scratch cannot hold {} live tokens (capacity {})", live_tokens,
                                      entry_output_.capacity() / hidden);

    // Zero the coordinates (PAD / gap cells stay (0,0,0)) and the packed entry state (cells no
    // segment writes stay 0, and the media projections add onto that zero).
    if (util::expected_t zeroed = util::zero_async(coords_.span(), stream); !zeroed) return zeroed;
    if (util::expected_t zeroed = util::zero_async(entry_output_.span(), stream); !zeroed) return zeroed;

    dim3 const block_shape {util::kernel_block_size_default_k, 1u, 1u};
    dim3 const segment_grid {static_cast<util::u32_t>(segments), 1u, 1u};
    util::u32r1_view_t const segment_offsets = batch.segment_offsets.view();
    util::u32r1_view_t const segment_lengths = batch.segment_lengths.view();
    modality_view_t const segment_modality = batch.segment_modality.view();

    // Coordinates: one segment-driven fill dispatching on modality replaces the
    // three per-modality adapters.
    util::expected_t staged = fill_coords(segment_offsets, segment_lengths, segment_modality, batch.image_shapes.view(),
                                          batch.video_shapes.view(), config_.video_tube_frames, coords_.span(), stream);
    if (!staged) return staged;

    // Entry, per-segment gather: text segments look up the embedding table into their cells,
    // which widen into the Float32 state `activations_b_`; each present media modality zeroes
    // the scratch, stages only its own cells in place (image / video pixels normalized, audio
    // raw frames cast as-is; content shares the flat grid position of its state), and adds
    // its projection, so the zero non-modality rows leave every other cell untouched — no
    // scatter, no atomics.

    live_token_ids_ = batch.tokens.flatten<1>();
    staged = util::launch_kernel(&tower_text_entry_kernel_, segment_grid, block_shape, stream, live_token_ids_,
                                 entry_weight_.span(), segment_offsets, segment_lengths, segment_modality,
                                 entry_output_.span());
    if (staged)
        staged = util::numkong_result(numerics_.cast(entry_output_.data(), nk_bf16_k, activations_b_.data(), nk_f32_k,
                                                     live_tokens * hidden, util::numkong_stream(stream)),
                                      "entry widening");
    if (staged)
        staged = project_media_entries(
            batch, patch_scratch_, image_pixel_mean_, image_pixel_inverse_std_, packed_image_projection_,
            video_pixel_mean_, video_pixel_inverse_std_, packed_video_projection_, packed_audio_projection_,
            activations_b_.span(), scratch_->products.span(), scratch_->product_workspace.span(), numerics_, stream);
    if (!staged) return staged;

    // The block stack keeps the Float32 residual stream: layer n reads layer n-1's output,
    // ping-ponging the two buffers, and the last output is a stash the backward reads.
    util::f32r2_view_t layer_input = activations_b_.view();
    for (util::u32_t layer_index = 0; layer_index != config_.depth; ++layer_index) {
        util::f32r2_tensor_arena_t& layer_output = layer_index % 2 == 0 ? activations_a_ : activations_b_;
        staged = blocks_[layer_index].forward(layer_input, layer_output.span(), segment_offsets, segment_lengths,
                                              angles_.view(), coords_.view(), stream);
        if (!staged) return staged;
        layer_input = layer_output.view();
    }
    stack_output_ = layer_input;

    // Final norm narrows the stack output into the per-token states, under the scale
    // widened for rmscast.
    nk_status_t status = numerics_.cast(final_norm_scale_.data(), nk_bf16_k, widened_final_norm_scale_.data(), nk_f32_k,
                                        hidden, util::numkong_stream(stream));
    if (status == nk_success_k)
        status = numerics_.rmscast_bf16(
            stack_output_.data(), widened_final_norm_scale_.data(),
            nk::as_writable_values<nk_bf16_t>(nk::as_writable_bytes(normalized_.span())).data(), live_tokens, 1, hidden,
            hidden * sizeof(util::f32_t), hidden * sizeof(util::bf16_t), config_.block.rms_eps,
            util::numkong_stream(stream));
    if (status != nk_success_k)
        return util::expected_t::fail(util::status_code_t::device_k, "final norm failed: {}", nk_status_name(status));
    if (config_.token_width != 0)
        if (util::expected_t projected = token_head_.forward(normalized_.view(), batch.view(), stream); !projected)
            return projected;

    // Masked path stops here — the masked head reads normalized(); the contrastive path
    // pools + heads.
    if (vertices.empty()) return {};
    if (vertices.extent(0) != segments || vertices.extent(1) != hidden)
        return util::expected_t::fail(util::status_code_t::unsupported_k, "vertices must be [{},{}] (got [{},{}])",
                                      segments, hidden, vertices.extent(0), vertices.extent(1));

    // The attention pool: every segment's live tokens under the one learned query into pooled_.
    staged = pool_.forward(pool_query_.view(), normalized_.view(), segment_offsets, segment_lengths, pooled_.span(),
                           stream);
    if (!staged) return staged;

    // The head: learnable-γ RMSNorm, then the biasless fc1 → SiLU → fc2 into the caller's vertices
    // — raw, never L2-normalized here (the loss owns the cosine geometry).
    staged = util::launch_kernel(&rmsnorm_forward_kernel, segment_grid, block_shape, stream, pooled_.view(),
                                 head_norm_scale_.view(), head_normalized_.span(), head_inverse_rms_.span(),
                                 config_.block.rms_eps);
    if (!staged) return staged;
    return head_forward_(head_normalized_.view(), packed_head_fc1_, packed_head_fc2_, head_hidden_.span(),
                         head_activated_.span(), util::f32r2_span_t {scratch_->products.data(), segments, hidden},
                         scratch_->product_workspace.span(), vertices, numerics_, stream);
}

util::expected_t encoder_tower_bf16_t::patchify_media_targets(multimodal_batch_on_gpu_t const& batch,
                                                              util::bf16r2_span_t image_patches,
                                                              util::bf16r2_span_t video_patches,
                                                              util::executor_stream_t& stream) noexcept {
    // The masked-autoencoder reconstruction target: the same per-channel-normalized patch vectors
    // the entry stages before its projection, but written into the caller's clean-batch spans with
    // no projection and no forward — one shared stage per present pixel modality, non-modality and
    // gap rows left zero. Audio's target is the raw waveform frames, so the caller reshapes
    // batch.audio_samples directly and passes nothing here.
    std::size_t const columns = batch.tokens.extent(1);
    std::size_t const live_tokens = static_cast<std::size_t>(batch.tokens.extent(0)) * columns;
    dim3 const segment_grid {static_cast<util::u32_t>(batch.live_segments()), 1u, 1u};
    util::u32r1_view_t const segment_offsets = batch.segment_offsets.view();
    util::u32r1_view_t const segment_lengths = batch.segment_lengths.view();
    modality_view_t const segment_modality = batch.segment_modality.view();

    util::expected_t staged {};
    if (image_projection_.data() != nullptr && batch.images.data() != nullptr && image_patches.data() != nullptr &&
        image_patches.extent(0) != 0) {
        std::size_t const spatial = static_cast<std::size_t>(batch.images.extent(2)) * batch.images.extent(3);
        staged = stage_pixel_patches(batch.images.view().reshape<3>({live_tokens, spatial, batch.images.extent(4)}),
                                     modality_t::image_k, image_pixel_mean_.view(), image_pixel_inverse_std_.view(),
                                     segment_offsets, segment_lengths, segment_modality, segment_grid, image_patches,
                                     stream);
        if (!staged) return staged;
    }
    if (video_projection_.data() != nullptr && batch.videos.data() != nullptr && video_patches.data() != nullptr &&
        video_patches.extent(0) != 0) {
        std::size_t const spatial = static_cast<std::size_t>(batch.videos.extent(2)) * batch.videos.extent(3) *
                                    batch.videos.extent(4);
        staged = stage_pixel_patches(batch.videos.view().reshape<3>({live_tokens, spatial, batch.videos.extent(5)}),
                                     modality_t::video_k, video_pixel_mean_.view(), video_pixel_inverse_std_.view(),
                                     segment_offsets, segment_lengths, segment_modality, segment_grid, video_patches,
                                     stream);
        if (!staged) return staged;
    }
    return staged;
}

util::expected_t encoder_tower_bf16_t::backward(util::bf16r2_view_t vertices_grad, util::bf16r2_view_t hidden_grad,
                                                multimodal_batch_on_gpu_t const& batch, util::executor_stream_t& stream,
                                                util::bf16r2_view_t token_vectors_grad) noexcept {
    util::u32_t const hidden = config_.block.hidden;
    std::size_t const columns = batch.tokens.extent(1);
    std::size_t const live_tokens = static_cast<std::size_t>(batch.tokens.extent(0)) * columns;
    bool const pooled_present = vertices_grad.data() != nullptr;
    bool const masked_present = hidden_grad.data() != nullptr;
    bool const tokens_present = token_vectors_grad.data() != nullptr;
    if (!pooled_present && !masked_present && !tokens_present)
        return util::expected_t::fail(util::status_code_t::invalid_argument_k, "Backward needs one gradient buffer");
    if (tokens_present && config_.token_width == 0)
        return util::expected_t::fail(util::status_code_t::invalid_argument_k, "Token gradient needs a token head");
    std::size_t const segments = batch.live_segments();
    if (pooled_present && (vertices_grad.extent(0) != segments || vertices_grad.extent(1) != hidden))
        return util::expected_t::fail(util::status_code_t::unsupported_k, "vertices_grad must be [{},{}] (got [{},{}])",
                                      segments, hidden, vertices_grad.extent(0), vertices_grad.extent(1));

    // The step's live extent, resized within each arena's reserved capacity — no address moves.

    bool const resized = nk::succeeded(normalized_grad_.resize({live_tokens, hidden})) &&
                         nk::succeeded(token_grad_a_.resize({live_tokens, hidden})) &&
                         nk::succeeded(token_grad_b_.resize({live_tokens, hidden}));
    if (!resized)
        return util::expected_t::fail(util::status_code_t::unsupported_k,
                                      "gradient scratch cannot hold {} live tokens (capacity {})", live_tokens,
                                      token_grad_a_.capacity() / hidden);

    dim3 const block_shape {util::kernel_block_size_default_k, 1u, 1u};
    dim3 const row_grid {static_cast<util::u32_t>(live_tokens), 1u, 1u};
    dim3 const segment_grid {static_cast<util::u32_t>(batch.live_segments()), 1u, 1u};
    dim3 const channel_grid {static_cast<util::u32_t>(util::divide_round_up(hidden, util::warp_size_k)), 1u, 1u};
    std::size_t const token_bands = util::divide_round_up(live_tokens, std::size_t {util::kernel_block_size_default_k});
    std::size_t const segment_bands = util::divide_round_up(segments, std::size_t {util::kernel_block_size_default_k});
    util::f32r2_span_t const token_scale_grad_partials {scratch_->qkv_grad.data(), token_bands, hidden};
    util::f32r2_span_t const segment_scale_grad_partials {scratch_->qkv_grad.data(), segment_bands, hidden};
    util::u32r1_view_t const segment_offsets = batch.segment_offsets.view();
    util::u32r1_view_t const segment_lengths = batch.segment_lengths.view();
    modality_view_t const segment_modality = batch.segment_modality.view();

    util::expected_t staged {};
    if (pooled_present) {
        // The head backward, mirroring the forward in reverse through the segment ping-pong: fc2's two
        // grads, the SiLU derivative on the stashed pre-activation, fc1's two grads, then the head norm.
        std::size_t const head_cells = segments * hidden;
        dim3 const head_cell_grid {
            static_cast<util::u32_t>(util::divide_round_up(head_cells, util::kernel_block_size_default_k)), 1u, 1u};
        transformer_scratch_t& scratch = *scratch_;
        util::f32r2_span_t const head_products {scratch.products.data(), segments, hidden};
        auto weight_gradient = [&](util::bf16r2_view_t product_grad, util::bf16r2_view_t product_input,
                                   util::bf16r2_span_t weight_grad) noexcept {
            return util::weight_gradient_bf16(product_grad, product_input, weight_grad, scratch.transposed_grad.span(),
                                              scratch.packed_input.span(), scratch.weight_grad_products.span(),
                                              scratch.product_workspace.span(), numerics_, stream);
        };
        auto data_gradient = [&](util::bf16r2_view_t product_grad,
                                 util::b8r1_tensor_arena_t const& packed_transposed) noexcept {
            util::expected_t multiplied = util::multiply_bf16(product_grad, packed_transposed.view(), head_products,
                                                              scratch.product_workspace.span(), numerics_, stream);
            if (multiplied)
                multiplied = util::numkong_result(numerics_.cast(head_products.data(), nk_f32_k, segment_grad_a_.data(),
                                                                 nk_bf16_k, head_cells, util::numkong_stream(stream)),
                                                  "head gradient narrowing");
            return multiplied;
        };
        staged = weight_gradient(vertices_grad, head_activated_.view(), head_fc2_grad_.span());
        if (staged) staged = data_gradient(vertices_grad, packed_head_fc2_transposed_);
        if (staged)
            staged = util::launch_kernel(&tower_silu_backward_kernel_, head_cell_grid, block_shape, stream,
                                         head_hidden_.span().flatten<1>(), segment_grad_a_.span().flatten<1>(),
                                         segment_grad_b_.span().flatten<1>());
        if (staged) staged = weight_gradient(segment_grad_b_.view(), head_normalized_.view(), head_fc1_grad_.span());
        if (staged) staged = data_gradient(segment_grad_b_.view(), packed_head_fc1_transposed_);
        if (staged)
            staged = util::launch_kernel(&rmsnorm_backward_kernel,
                                         dim3 {static_cast<util::u32_t>(segment_bands), 1u, 1u}, block_shape, stream,
                                         pooled_.view(), head_norm_scale_.view(), head_inverse_rms_.view(),
                                         segment_grad_a_.view(), segment_grad_b_.span(), segment_scale_grad_partials);
        if (staged)
            staged = util::launch_kernel(&rmsnorm_scale_grad_kernel, channel_grid, block_shape, stream,
                                         util::f32r2_view_t {segment_scale_grad_partials},
                                         head_norm_scale_grad_.span());
        if (!staged) return staged;

        // The pool backward leaves the Float32 d(normalized) of every live token
        // row in token_grad_a_.
        staged = pool_.backward(pool_query_.view(), segment_grad_b_.view(), token_grad_a_.span(), token_grad_b_.span(),
                                pool_query_grad_.span(), stream);
        if (!staged) return staged;
    }

    // The caller's BFloat16 masked force widens into token_grad_a_ alone, or beside the pooled
    // force and adds onto it: the co-trained join. The caller's hidden_grad may have a wider
    // capacity than the live extent.
    if (masked_present) {
        util::bf16r2_view_t const masked_grad = hidden_grad[nk::range(0, live_tokens), nk::slice];
        util::f32_t* const widened = pooled_present ? token_grad_b_.data() : token_grad_a_.data();
        nk_status_t status = numerics_.cast(masked_grad.data(), nk_bf16_k, widened, nk_f32_k, live_tokens * hidden,
                                            util::numkong_stream(stream));
        if (status == nk_success_k && pooled_present)
            status = numerics_.sum_f32(token_grad_a_.data(), token_grad_b_.data(), live_tokens * hidden,
                                       token_grad_a_.data(), util::numkong_stream(stream));
        if (status != nk_success_k)
            return util::expected_t::fail(util::status_code_t::device_k, "masked force join failed: {}",
                                          nk_status_name(status));
    }
    if (tokens_present) {
        if (!pooled_present && !masked_present)
            if (util::expected_t zeroed = util::zero_async(token_grad_a_.span(), stream); !zeroed) return zeroed;
        staged = token_head_.backward(token_vectors_grad, batch.view(), token_grad_a_.span(), *scratch_, stream);
        if (!staged) return staged;
    }

    // Final-norm backward: the Float32 d(normalized) in token_grad_a_ → the Float32 d(stack output)
    // into token_grad_b_, plus the scale grad.
    staged = util::launch_kernel(&rmscast_backward_kernel, dim3 {static_cast<util::u32_t>(token_bands), 1u, 1u},
                                 block_shape, stream, stack_output_, final_norm_scale_.view(), token_grad_a_.view(),
                                 util::f32r2_view_t {}, token_grad_b_.span(), token_scale_grad_partials,
                                 config_.block.rms_eps);
    if (staged)
        staged = util::launch_kernel(&rmsnorm_scale_grad_kernel, channel_grid, block_shape, stream,
                                     util::f32r2_view_t {token_scale_grad_partials}, final_norm_scale_grad_.span());
    if (!staged) return staged;

    // Blocks in reverse; the flowing gradient ping-pongs the two token-gradient buffers. `coords_`
    // still holds this step's coordinates from the paired forward.
    util::f32r2_tensor_arena_t* grad_in = &token_grad_b_;
    util::f32r2_tensor_arena_t* grad_out = &token_grad_a_;
    util::f32r2_view_t flowing = grad_in->view();
    for (util::u32_t layer_index = config_.depth; layer_index != 0; --layer_index) {
        transformer_block_bf16_t& block = blocks_[layer_index - 1];
        // The top block's stashes are still its forward's; the others replay from their input.
        if (layer_index != config_.depth)
            staged = block.forward(block.input(), activations_a_.span(), segment_offsets, segment_lengths,
                                   angles_.view(), coords_.view(), stream);
        if (staged)
            staged = block.backward(flowing, grad_out->span(), segment_offsets, segment_lengths, angles_.view(),
                                    coords_.view(), stream);
        if (!staged) return staged;
        flowing = grad_out->view();
        std::swap(grad_in, grad_out);
    }
    // The entry backward reads BFloat16, so the stack's gradient narrows into the
    // free normalized-grad buffer.
    if (nk_status_t const status = numerics_.cast(flowing.data(), nk_f32_k, normalized_grad_.data(), nk_bf16_k,
                                                  live_tokens * hidden, util::numkong_stream(stream));
        status != nk_success_k)
        return util::expected_t::fail(util::status_code_t::device_k, "entry gradient narrowing failed: {}",
                                      nk_status_name(status));
    util::bf16r2_view_t const entry_grad = normalized_grad_.view();

    // Entry backward, text cells: deterministic embedding scatter over the whole packed grid. Keys
    // start at the sentinel (max token ID) so every non-text cell folds into one trailing run the
    // scatter skips; the text segments overwrite their keys, positions are the flat cell indices,
    // and the sort + banded per-run fold stay deterministic with no atomics.

    if (util::expected_t zeroed = util::zero_async(entry_weight_grad_.span(), stream); !zeroed) return zeroed;
    // The sort scratch is one arena split into two halves, max_tokens apart: [0,live) and [max,max+live).

    std::size_t const max_tokens = config_.block.max_tokens;
    util::tokens_span_t const keys_in = sort_keys_[nk::range(0, live_tokens), nk::slice];
    util::tokens_span_t const keys_out = sort_keys_[nk::range(max_tokens, max_tokens + live_tokens), nk::slice];
    util::u32r1_span_t const values_in = sort_values_[nk::range(0, live_tokens), nk::slice];
    util::u32r1_span_t const values_out = sort_values_[nk::range(max_tokens, max_tokens + live_tokens), nk::slice];
    if (CUresult result = cuMemsetD8Async(util::device_address(keys_in.data()), 0xFF,
                                          live_tokens * sizeof(util::token_id_t), util::native_stream(stream));
        result != CUDA_SUCCESS)
        return util::cuda_failure(result, "sentinel key reset failed");
    staged = util::launch_kernel(&tower_text_keys_kernel_, segment_grid, block_shape, stream, live_token_ids_,
                                 segment_offsets, segment_lengths, segment_modality, keys_in);
    if (staged)
        staged = util::launch_kernel(&tower_iota_kernel_, dim3 {util::grid_size_for(live_tokens), 1u, 1u},
                                     dim3 {util::warp_size_k, 1u, 1u}, stream, values_in);
    if (!staged) return staged;
    std::size_t sort_bytes = sort_workspace_.extent(0);
    if (cudaError_t sorted = cub::DeviceRadixSort::SortPairs(
            sort_workspace_.data(), sort_bytes, keys_in.data(), keys_out.data(), values_in.data(), values_out.data(),
            static_cast<int>(live_tokens), 0, sizeof(util::token_id_t) * 8, util::native_stream(stream));
        sorted != cudaSuccess)
        return util::expected_t::fail(util::status_code_t::device_k, "embedding sort failed (code={})",
                                      static_cast<int>(sorted));
    staged = util::launch_kernel(&tower_embedding_scatter_kernel_, row_grid, block_shape, stream,
                                 util::tokens_view_t {keys_out}, util::u32r1_view_t {values_out}, entry_grad,
                                 entry_weight_grad_.span());
    if (!staged) return staged;

    // Media weight grads: re-stage each present modality's cells (segment-driven, so
    // non-modality rows stay zero) and fold the whole entry gradient against them — the zero
    // patch rows drop every non-modality term, so dW gathers exactly its modality's cells. The
    // backward twin of project_media_entries; coords_ was filled by the paired forward, so the
    // backward derives no coordinates.
    return project_media_weight_grads(batch, patch_scratch_, entry_grad, image_pixel_mean_, image_pixel_inverse_std_,
                                      image_projection_grad_, video_pixel_mean_, video_pixel_inverse_std_,
                                      video_projection_grad_, audio_projection_grad_, *scratch_, numerics_, stream);
}

util::expected_t encoder_tower_bf16_t::pack_weights(util::executor_stream_t& stream) noexcept {
    for (transformer_block_bf16_t& layer : blocks_)
        if (util::expected_t packed = layer.pack_weights(stream); !packed) return packed;
    util::expected_t packed = util::pack_weight_bf16(head_fc1_.view(), packed_head_fc1_.span(),
                                                     packed_head_fc1_transposed_.span(), numerics_, stream);
    if (packed)
        packed = util::pack_weight_bf16(head_fc2_.view(), packed_head_fc2_.span(), packed_head_fc2_transposed_.span(),
                                        numerics_, stream);
    util::bf16r2_tensor_arena_t const* const projections[] = {&image_projection_, &video_projection_,
                                                              &audio_projection_};
    util::b8r1_tensor_arena_t* const packs[] = {&packed_image_projection_, &packed_video_projection_,
                                                &packed_audio_projection_};
    for (std::size_t modality = 0; packed && modality != 3; ++modality)
        if (projections[modality]->data() != nullptr)
            packed = util::pack_bf16(projections[modality]->view(), packs[modality]->span(), numerics_, stream);
    if (packed && config_.token_width != 0) packed = token_head_.pack_weights(stream);
    return packed;
}

util::expected_t encoder_tower_bf16_t::fill(st::basic_vector<util::differentiable_weights_t>& weights) noexcept {
    util::u32_t const hidden = config_.block.hidden;
    util::u32_t const ffn = config_.block.ffn_expansion * hidden;
    // Every weight joins under the checkpoint name the tower spells for it — the composition root
    // adds only its `model.` prefix. A block weight arrives as a rank-1 accessor; it joins as its
    // logical [rows,cols] rectangle (a tower matrix is already rank-2 and joins through its own
    // span / view).

    auto push = [&weights](sz::string_view_t name, util::bf16r2_span_t weight, util::bf16r2_view_t grad) noexcept {
        util::differentiable_weights_t entry {{}, weight, grad};
        if (sz::failed(entry.name.assign(name))) return util::status_code_t::out_of_memory_k;
        return st::failed(weights.push_back(std::move(entry))) ? util::status_code_t::out_of_memory_k
                                                               : util::status_code_t::success_k;
    };
    auto push_flat = [&push](sz::string_view_t name, util::bf16r1_span_t weight, util::bf16r1_view_t grad,
                             std::size_t rows, std::size_t cols) noexcept {
        return push(name, util::bf16r2_span_t {weight.data(), rows, cols},
                    util::bf16r2_view_t {grad.data(), rows, cols});
    };
    util::status_t pushed = push("embedding", entry_weight_.span(), entry_weight_grad_.view());
    // Media projections next, in modality order — each present iff it was allocated. These rank-2
    // [hidden, fan_in] matrices join directly (like the head products), replica-identical with the
    // grads backward() produces, so the optimizer trains what was frozen before.
    if (pushed == util::status_code_t::success_k && image_projection_.data() != nullptr)
        pushed = push("image_projection", image_projection_.span(), image_projection_grad_.view());
    if (pushed == util::status_code_t::success_k && video_projection_.data() != nullptr)
        pushed = push("video_projection", video_projection_.span(), video_projection_grad_.view());
    if (pushed == util::status_code_t::success_k && audio_projection_.data() != nullptr)
        pushed = push("audio_projection", audio_projection_.span(), audio_projection_grad_.view());
    sz::string_t name_text;
    for (util::u32_t layer_index = 0; pushed == util::status_code_t::success_k && layer_index != config_.depth;
         ++layer_index) {
        transformer_block_bf16_t& layer = blocks_[layer_index];
        struct block_part_t {
            sz::string_view_t suffix;
            util::bf16r1_span_t weight;
            util::bf16r1_view_t grad;
            std::size_t rows, cols;
        };
        block_part_t const parts[] = {
            {"qkv", layer.qkv_weight(), layer.qkv_weight_grad(), 3u * hidden, hidden},
            {"out", layer.out_weight(), layer.out_weight_grad(), hidden, hidden},
            {"gate_up", layer.gate_up_weight(), layer.gate_up_weight_grad(), 2u * ffn, hidden},
            {"down", layer.down_weight(), layer.down_weight_grad(), hidden, ffn},
            {"pre_norm", layer.pre_norm_scale(), layer.pre_norm_scale_grad(), 1u, hidden},
            {"post_norm", layer.post_norm_scale(), layer.post_norm_scale_grad(), 1u, hidden},
        };
        for (block_part_t const& part : parts) {
            name_text.clear();
            if (!util::format_into(name_text, "blocks.{}.{}", layer_index, part.suffix))
                return util::expected_t::fail(util::status_code_t::out_of_memory_k, "Weight name format failed");
            pushed = push_flat(name_text.view(), part.weight, part.grad, part.rows, part.cols);
            if (pushed != util::status_code_t::success_k) break;
        }
    }
    if (pushed == util::status_code_t::success_k)
        pushed = push_flat("final_norm", final_norm_scale_.span(), final_norm_scale_grad_.view(), 1u, hidden);
    if (pushed == util::status_code_t::success_k)
        pushed = push_flat("pool_query", pool_query_.span(), pool_query_grad_.view(), 1u, hidden);
    if (pushed == util::status_code_t::success_k)
        pushed = push_flat("head.norm", head_norm_scale_.span(), head_norm_scale_grad_.view(), 1u, hidden);
    if (pushed == util::status_code_t::success_k) pushed = push("head.fc1", head_fc1_.span(), head_fc1_grad_.view());
    if (pushed == util::status_code_t::success_k) pushed = push("head.fc2", head_fc2_.span(), head_fc2_grad_.view());
    if (pushed != util::status_code_t::success_k)
        return util::expected_t::fail(util::status_code_t::out_of_memory_k, "Weight table overflowed");
    if (config_.token_width != 0) return token_head_.fill(weights);
    return {};
}

/** Snapshot one BFloat16 matrix into a fresh arena tensor — the twin's tail tiers (entries,
 *  norms, pool, head) stay BFloat16, so their quantization is a plain device-to-device copy.
 *  @p name tags the failure diagnostic with the weight's role. */
[[nodiscard]] static util::expected<util::bf16r2_tensor_arena_t> snapshot_weight_(util::bf16r2_view_t source,
                                                                                  util::gpu_arena_t& arena,
                                                                                  util::executor_stream_t& stream,
                                                                                  sz::string_view_t name) noexcept {
    using result_t = util::expected<util::bf16r2_tensor_arena_t>;
    util::gpu_arena_alloc<util::bf16_t> bf16_alloc {arena};
    util::bf16r2_tensor_arena_t copy;
    if (!util::allocate_uninitialized(copy, {source.extent(0), source.extent(1)}, bf16_alloc))
        return result_t::fail(util::status_code_t::out_of_memory_k, "twin {} allocation failed", name);
    std::size_t const scalars = source.extent(0) * source.extent(1);
    if (util::expected_t copied = util::copy_device_to_device(util::bf16r1_view_t {source.data(), scalars},
                                                              util::bf16r1_span_t {copy.data(), scalars}, stream);
        !copied)
        return result_t::fail(std::move(copied));
    return result_t {std::move(copy)};
}

/** The rank-1 overload of @ref snapshot_weight_ for the norm scales and the pool query. */
[[nodiscard]] static util::expected<util::bf16r1_tensor_arena_t> snapshot_weight_(util::bf16r1_view_t source,
                                                                                  util::gpu_arena_t& arena,
                                                                                  util::executor_stream_t& stream,
                                                                                  sz::string_view_t name) noexcept {
    using result_t = util::expected<util::bf16r1_tensor_arena_t>;
    util::gpu_arena_alloc<util::bf16_t> bf16_alloc {arena};
    util::bf16r1_tensor_arena_t copy;
    if (!util::allocate_uninitialized(copy, {source.extent(0)}, bf16_alloc))
        return result_t::fail(util::status_code_t::out_of_memory_k, "twin {} allocation failed", name);
    if (util::expected_t copied = util::copy_device_to_device(source, copy.span(), stream); !copied)
        return result_t::fail(std::move(copied));
    return result_t {std::move(copy)};
}

util::expected<encoder_tower_e4m3_t> encoder_tower_bf16_t::quantize_weights(util::gpu_arena_t& arena,
                                                                            util::executor_stream_t& stream) noexcept {
    using result_t = util::expected<encoder_tower_e4m3_t>;
    encoder_tower_e4m3_t twin;
    twin.config_ = config_;
    twin.numerics_ = numerics_;

    std::size_t const hidden = config_.block.hidden;
    std::size_t const tokens = config_.block.max_tokens;
    std::size_t const segments = config_.block.max_segments;
    util::gpu_arena_alloc<util::bf16_t> bf16_alloc {arena};
    util::gpu_arena_alloc<util::f32_t> f32_alloc {arena};
    util::gpu_arena_alloc<util::i16_t> i16_alloc {arena};

    // The block stack quantizes per layer; everything else below is a BFloat16 snapshot.
    if (st::failed(twin.blocks_.resize(config_.depth)))
        return result_t::fail(util::status_code_t::out_of_memory_k, "twin block table allocation failed ({})",
                              config_.depth);
    if (numerics_.load_products)
        if (util::expected_t loaded = util::numkong_result(numerics_.load_products(twin.products_kernels_, stream),
                                                           "fused products load");
            !loaded)
            return result_t::fail(std::move(loaded));
    for (util::u32_t layer_index = 0; layer_index != config_.depth; ++layer_index) {
        auto [block, status] = blocks_[layer_index].quantize_weights(arena, stream);
        if (!status) return result_t::fail(std::move(status));
        twin.blocks_[layer_index] = std::move(block);
    }

    // The BFloat16 tail weights, snapshotted from the trained tower.
    auto [entry_copy, snapshot_entry_copy_status] = snapshot_weight_(entry_weight_.view(), arena, stream, "embedding");
    if (!snapshot_entry_copy_status) return result_t::fail(std::move(snapshot_entry_copy_status));
    twin.entry_weight_ = std::move(entry_copy);
    auto [final_norm_copy, snapshot_final_norm_copy_status] = snapshot_weight_(final_norm_scale_.view(), arena, stream,
                                                                               "final norm");
    if (!snapshot_final_norm_copy_status) return result_t::fail(std::move(snapshot_final_norm_copy_status));
    twin.final_norm_scale_ = std::move(final_norm_copy);
    auto [query_copy, snapshot_query_copy_status] = snapshot_weight_(pool_query_.view(), arena, stream, "pool query");
    if (!snapshot_query_copy_status) return result_t::fail(std::move(snapshot_query_copy_status));
    twin.pool_query_ = std::move(query_copy);
    auto [head_norm_copy, snapshot_head_norm_copy_status] = snapshot_weight_(head_norm_scale_.view(), arena, stream,
                                                                             "head norm");
    if (!snapshot_head_norm_copy_status) return result_t::fail(std::move(snapshot_head_norm_copy_status));
    twin.head_norm_scale_ = std::move(head_norm_copy);

    // Every product's B operand packs once here, since the twin's weights never change: the two head projections,
    // then — per present media modality — the projection snapshot, in modality order.
    auto snapshot_and_pack = [&](util::bf16r2_view_t weight, util::bf16r2_tensor_arena_t& copy,
                                 util::b8r1_tensor_arena_t& packed, sz::string_view_t name) noexcept -> expected_t {
        auto [snapshot, snapshot_snapshot_status] = snapshot_weight_(weight, arena, stream, name);
        if (!snapshot_snapshot_status) return util::expected_t::fail(std::move(snapshot_snapshot_status));
        copy = std::move(snapshot);
        auto [pack, allocate_status] = util::allocate_pack_bf16(weight.extent(0), weight.extent(1), twin.numerics_,
                                                                arena);
        if (!allocate_status) return util::expected_t::fail(std::move(allocate_status));
        packed = std::move(pack);
        return util::pack_bf16(copy.view(), packed.span(), twin.numerics_, stream);
    };
    util::expected_t packed = snapshot_and_pack(head_fc1_.view(), twin.head_fc1_, twin.packed_head_fc1_, "head fc1");
    if (packed) packed = snapshot_and_pack(head_fc2_.view(), twin.head_fc2_, twin.packed_head_fc2_, "head fc2");
    if (packed && image_projection_.data() != nullptr)
        packed = snapshot_and_pack(image_projection_.view(), twin.image_projection_, twin.packed_image_projection_,
                                   "image projection");
    if (packed && video_projection_.data() != nullptr)
        packed = snapshot_and_pack(video_projection_.view(), twin.video_projection_, twin.packed_video_projection_,
                                   "video projection");
    if (packed && audio_projection_.data() != nullptr)
        packed = snapshot_and_pack(audio_projection_.view(), twin.audio_projection_, twin.packed_audio_projection_,
                                   "audio projection");
    if (!packed) return result_t::fail(std::move(packed));
    if (image_projection_.data() != nullptr) {
        util::expected_t uploaded = upload_pixel_constants(twin.image_pixel_mean_, twin.image_pixel_inverse_std_,
                                                           config_.image_pixel_mean, config_.image_pixel_std,
                                                           config_.image_channels, f32_alloc, arena, stream);
        if (!uploaded) return result_t::fail(std::move(uploaded));
    }
    if (video_projection_.data() != nullptr) {
        util::expected_t uploaded = upload_pixel_constants(twin.video_pixel_mean_, twin.video_pixel_inverse_std_,
                                                           config_.video_pixel_mean, config_.video_pixel_std,
                                                           config_.video_channels, f32_alloc, arena, stream);
        if (!uploaded) return result_t::fail(std::move(uploaded));
    }

    // The rotary tables rebuild from the same config (their content is a pure function of it), and
    // the forward activations allocate at the tower's capacities.
    auto [angles, make_angles_status] = rope_angles_t::make(arena, config_.rope_max_positions, config_.rope,
                                                            config_.rope_base, stream);
    if (!make_angles_status) return result_t::fail(std::move(make_angles_status));
    twin.angles_ = std::move(angles);
    bool allocated = util::allocate_uninitialized(twin.coords_, {tokens, 3}, i16_alloc) &&
                     util::allocate_uninitialized(twin.entry_output_, {tokens, hidden}, bf16_alloc) &&
                     util::allocate_uninitialized(twin.normalized_, {tokens, hidden}, bf16_alloc) &&
                     util::allocate_uninitialized(twin.pooled_, {segments, hidden}, bf16_alloc) &&
                     util::allocate_uninitialized(twin.head_normalized_, {segments, hidden}, bf16_alloc) &&
                     util::allocate_uninitialized(twin.head_hidden_, {segments, hidden}, bf16_alloc) &&
                     util::allocate_uninitialized(twin.head_activated_, {segments, hidden}, bf16_alloc) &&
                     util::allocate_uninitialized(twin.final_inverse_rms_, {tokens}, f32_alloc) &&
                     util::allocate_uninitialized(twin.head_inverse_rms_, {segments}, f32_alloc) &&
                     util::allocate_uninitialized(twin.activations_a_, {tokens, hidden}, bf16_alloc) &&
                     util::allocate_uninitialized(twin.activations_b_, {tokens, hidden}, bf16_alloc) &&
                     util::allocate_uninitialized(twin.products_, {tokens * hidden}, f32_alloc);
    if (!allocated)
        return result_t::fail(util::status_code_t::out_of_memory_k, "twin activation allocation failed (arena_used={})",
                              arena.used());
    if (patch_scratch_.data() != nullptr) {
        allocated = util::allocate_uninitialized(twin.patch_scratch_, {tokens, patch_scratch_.extent(1)}, bf16_alloc) &&
                    util::allocate_uninitialized(twin.entry_state_, {tokens, hidden}, f32_alloc);
        if (!allocated)
            return result_t::fail(util::status_code_t::out_of_memory_k,
                                  "twin media scratch allocation failed (arena_used={})", arena.used());
    }

    auto [pool, make_pool_status] = tower_pool_t::make(arena, twin.config_.block, numerics_, stream);
    if (!make_pool_status) return result_t::fail(std::move(make_pool_status));
    twin.pool_ = std::move(pool);
    if (config_.token_width != 0) {
        auto [token_head, snapshot_token_head_status] = token_head_.snapshot(arena, config_.block, stream);
        if (!snapshot_token_head_status) return result_t::fail(std::move(snapshot_token_head_status));
        twin.token_head_ = std::move(token_head);
    }

    // The snapshots above are stream-ordered; drain them so the twin owns settled weights.
    if (CUresult result = cuStreamSynchronize(util::native_stream(stream)); result != CUDA_SUCCESS)
        return util::cuda_failure<encoder_tower_e4m3_t>(result, "twin snapshot drain failed");
    return result_t {std::move(twin)};
}

util::expected_t encoder_tower_e4m3_t::forward(multimodal_batch_on_gpu_t const& batch, util::bf16r2_span_t vertices,
                                               util::executor_stream_t& stream) noexcept {
    util::u32_t const hidden = config_.block.hidden;
    std::size_t const columns = batch.tokens.extent(1);
    std::size_t const live_tokens = static_cast<std::size_t>(batch.tokens.extent(0)) * columns;
    std::size_t const segments = batch.live_segments();
    if (live_tokens == 0 || live_tokens > config_.block.max_tokens || segments != config_.block.max_segments)
        return util::expected_t::fail(util::status_code_t::unsupported_k,
                                      "batch disagrees with the baked capacities (tokens={} segments={})", live_tokens,
                                      segments);

    bool const resized = nk::succeeded(entry_output_.resize({live_tokens, hidden})) &&
                         nk::succeeded(activations_a_.resize({live_tokens, hidden})) &&
                         nk::succeeded(activations_b_.resize({live_tokens, hidden})) &&
                         nk::succeeded(coords_.resize({live_tokens, 3}));
    if (!resized)
        return util::expected_t::fail(util::status_code_t::unsupported_k,
                                      "tower scratch cannot hold {} live tokens (capacity {})", live_tokens,
                                      entry_output_.capacity() / hidden);

    if (util::expected_t zeroed = util::zero_async(coords_.span(), stream); !zeroed) return zeroed;
    if (util::expected_t zeroed = util::zero_async(entry_output_.span(), stream); !zeroed) return zeroed;

    dim3 const block_shape {util::kernel_block_size_default_k, 1u, 1u};
    dim3 const segment_grid {static_cast<util::u32_t>(segments), 1u, 1u};
    util::u32r1_view_t const segment_offsets = batch.segment_offsets.view();
    util::u32r1_view_t const segment_lengths = batch.segment_lengths.view();
    modality_view_t const segment_modality = batch.segment_modality.view();

    // Coordinates + per-segment entry, mirroring the training twin: one fill_coords, a
    // text-only embedding gather, and a projection added per present media modality (zero
    // non-modality rows compose).
    util::expected_t staged = fill_coords(segment_offsets, segment_lengths, segment_modality, batch.image_shapes.view(),
                                          batch.video_shapes.view(), config_.video_tube_frames, coords_.span(), stream);
    if (!staged) return staged;

    util::tokens_view_t const token_ids = batch.tokens.flatten<1>();
    staged = util::launch_kernel(&tower_text_entry_kernel_, segment_grid, block_shape, stream, token_ids,
                                 entry_weight_.span(), segment_offsets, segment_lengths, segment_modality,
                                 entry_output_.span());
    if (!staged) return staged;

    // The media projections add in Float32, the same shared helper the training twin runs,
    // then narrow once.
    if (entry_state_.data() != nullptr) {
        std::size_t const cells = live_tokens * hidden;
        util::f32r2_span_t const entry_state {entry_state_.data(), live_tokens, hidden};
        staged = util::numkong_result(numerics_.cast(entry_output_.data(), nk_bf16_k, entry_state.data(), nk_f32_k,
                                                     cells, util::numkong_stream(stream)),
                                      "entry widening");
        if (staged)
            staged = project_media_entries(batch, patch_scratch_, image_pixel_mean_, image_pixel_inverse_std_,
                                           packed_image_projection_, video_pixel_mean_, video_pixel_inverse_std_,
                                           packed_video_projection_, packed_audio_projection_, entry_state,
                                           products_.span(), util::b8r1_span_t {}, numerics_, stream);
        if (staged)
            staged = util::numkong_result(numerics_.cast(entry_state.data(), nk_f32_k, entry_output_.data(), nk_bf16_k,
                                                         cells, util::numkong_stream(stream)),
                                          "entry narrowing");
        if (!staged) return staged;
    }

    // The E4M3 block stack: layer n reads layer n-1's output, ping-ponging two dedicated buffers.
    util::bf16r2_view_t layer_input = entry_output_.view();
    for (util::u32_t layer_index = 0; layer_index != config_.depth; ++layer_index) {
        util::bf16r2_tensor_arena_t& layer_output = layer_index % 2 == 0 ? activations_a_ : activations_b_;
        staged = blocks_[layer_index].forward(layer_input, layer_output.span(), segment_offsets, segment_lengths,
                                              angles_.view(), coords_.view(), products_kernels_, stream);
        if (!staged) return staged;
        layer_input = layer_output.view();
    }

    // Final norm over the packed token states — the block stack already emits BFloat16, so the tail
    // runs the training twin's own kernels with no dtype boundary.
    if (nk::failed(normalized_.resize({live_tokens, hidden})))
        return util::expected_t::fail(util::status_code_t::unsupported_k,
                                      "twin norm scratch cannot hold {} live tokens", live_tokens);
    dim3 const token_grid {static_cast<util::u32_t>(live_tokens), 1u, 1u};
    staged = util::launch_kernel(&rmsnorm_forward_kernel, token_grid, block_shape, stream, layer_input,
                                 final_norm_scale_.view(), normalized_.span(), final_inverse_rms_.span(),
                                 config_.block.rms_eps);
    if (!staged) return staged;
    if (config_.token_width != 0)
        if (util::expected_t projected = token_head_.forward(normalized_.view(), batch.view(), stream); !projected)
            return projected;

    // Masked path stops here; the contrastive path pools + heads, exactly as the training twin.
    if (vertices.empty()) return {};
    if (vertices.extent(0) != segments || vertices.extent(1) != hidden)
        return util::expected_t::fail(util::status_code_t::unsupported_k, "vertices must be [{},{}] (got [{},{}])",
                                      segments, hidden, vertices.extent(0), vertices.extent(1));
    staged = pool_.forward(pool_query_.view(), normalized_.view(), segment_offsets, segment_lengths, pooled_.span(),
                           stream);
    if (!staged) return staged;
    staged = util::launch_kernel(&rmsnorm_forward_kernel, segment_grid, block_shape, stream, pooled_.view(),
                                 head_norm_scale_.view(), head_normalized_.span(), head_inverse_rms_.span(),
                                 config_.block.rms_eps);
    if (!staged) return staged;
    return head_forward_(head_normalized_.view(), packed_head_fc1_, packed_head_fc2_, head_hidden_.span(),
                         head_activated_.span(), util::f32r2_span_t {products_.data(), segments, hidden},
                         util::b8r1_span_t {}, vertices, numerics_, stream);
}
