/**
 *  @file src/encoder/multimodal_batch.cu
 *  @author Ash Vardanian
 *  @date July 3, 2026
 *  @brief The batch's implementation: the single segment-driven coordinate adapter (
 *      @ref fill_coords ) and the batch mixer's routing bijection and two exchange kernels —
 *      compiled once into the @c uform_train library.
 *
 *  Everything stays on the GPU: peer addresses travel as kernel arguments, and every kernel
 *  re-derives its routes in-register from the keyed bijection, so the mixer owns no memory at all;
 *  the coordinate adapter is equally a pure enqueue.
 */
#include <cuda/atomic> // `cuda::atomic_ref` — the bag cells and first segments every thread folds into

#include "uform/encoder/multimodal_batch.cuh"

namespace ue = unum::uform::encoder;
using namespace ue;
namespace util = unum::uform::utilities;

/**
 *  @brief Write one segment's shared coordinate @c (t,h,w) : CTA @c s owns segment @c s , reads its
 *      @c (offset,length,modality) , and threads stripe @c [0,length) .
 *
 *  The @b (t,h,w) each cell gets is a pure function of its in-segment index @c k and, for the 2-D /
 *  3-D modalities, the segment's shape descriptor — text and audio are both 1-D @c (k,0,0) (a raw
 *  audio frame walks the same position axis as a token), image the 2-D @c (0,row,col) , video the
 *  3-D sampled-frame <tt>(tg · tube_frames,r,c)</tt> . PAD segments ( @c length==0 ) and a zero-width
 *  descriptor write nothing, so uncovered positions stay whatever the caller pre-zeroed.
 *
 *  __grid_size__ @c [segments,1,1] , threads stripe the segment's length; no dynamic shared memory.
 */
static __global__ void fill_coords_kernel_(util::u32r1_view_t segment_offsets, util::u32r1_view_t segment_lengths,
                                           modality_view_t segment_modality, image_shape_view_t image_shapes,
                                           video_shape_view_t video_shapes, util::u32_t tube_frames,
                                           util::i16r2_span_t coords) {
    util::u32_t const segment = blockIdx.x;
    util::u32_t const length = segment_lengths[segment];
    if (length == 0u) return;
    util::u32_t const offset = segment_offsets[segment];
    modality_t const modality = segment_modality[segment];
    for (util::u32_t k = threadIdx.x; k < length; k += blockDim.x) {
        util::i16_t coord_t = 0, coord_h = 0, coord_w = 0;
        switch (modality) {
        // Text and audio are both 1-D sequences — a frame walks the same position axis as a token.
        case modality_t::text_k:
        case modality_t::audio_k: coord_t = static_cast<util::i16_t>(k); break;
        case modality_t::image_k: {
            util::u32_t const patch_cols = image_shapes[segment, 1];
            if (patch_cols == 0u) continue;
            coord_h = static_cast<util::i16_t>(k / patch_cols);
            coord_w = static_cast<util::i16_t>(k % patch_cols);
            break;
        }
        case modality_t::video_k: {
            util::u32_t const patch_cols = video_shapes[segment, 2];
            util::u32_t const groups_per_frame = static_cast<util::u32_t>(video_shapes[segment, 1]) * patch_cols;
            if (groups_per_frame == 0u) continue;
            util::u32_t const time_group = k / groups_per_frame, planar = k % groups_per_frame;
            coord_t = static_cast<util::i16_t>(time_group * tube_frames);
            coord_h = static_cast<util::i16_t>(planar / patch_cols);
            coord_w = static_cast<util::i16_t>(planar % patch_cols);
            break;
        }
        }
        coords[offset + k, 0] = coord_t;
        coords[offset + k, 1] = coord_h;
        coords[offset + k, 2] = coord_w;
    }
}

util::expected_t ue::fill_coords(util::u32r1_view_t segment_offsets, util::u32r1_view_t segment_lengths,
                                 modality_view_t segment_modality, image_shape_view_t image_shapes,
                                 video_shape_view_t video_shapes, util::u32_t tube_frames, util::i16r2_span_t coords,
                                 util::executor_stream_t& stream) noexcept {
    if (coords.extent(1) != 3)
        return util::expected_t::fail(util::status_code_t::unsupported_k, "coordinate table must be [{},3]",
                                      coords.extent(0));
    std::size_t const segments = segment_lengths.extent(0);
    if (segment_offsets.extent(0) < segments || segment_modality.extent(0) != segments)
        return util::expected_t::fail(util::status_code_t::invalid_argument_k,
                                      "offsets ({}), lengths ({}), and modality ({}) must span the segment count",
                                      segment_offsets.extent(0), segments, segment_modality.extent(0));
    if ((image_shapes.extent(0) != 0 && image_shapes.extent(1) != 2) ||
        (video_shapes.extent(0) != 0 && video_shapes.extent(1) != 3))
        return util::expected_t::fail(util::status_code_t::unsupported_k,
                                      "shape descriptors must be image [{},2], video [{},3]", image_shapes.extent(0),
                                      video_shapes.extent(0));
    if (segments == 0) return {};
    dim3 const block_shape {util::kernel_block_size_default_k, 1u, 1u};
    dim3 const grid {static_cast<unsigned>(segments), 1u, 1u};
    return util::launch_kernel(&fill_coords_kernel_, grid, block_shape, stream, segment_offsets, segment_lengths,
                               segment_modality, image_shapes, video_shapes, tube_frames, coords);
}

util::expected_t ue::pad_choices(multimodal_batch_on_gpu_t& batch, util::executor_stream_t& stream) noexcept {
    if (batch.segment_choices.empty()) return {};
    if (CUresult result = cuMemsetD16Async(util::device_address(batch.segment_choices.data()), byte_pad_k,
                                           batch.segment_choices.numel(), util::native_stream(stream));
        result != CUDA_SUCCESS)
        return util::cuda_failure(result, "choice padding failed");
    return util::zero_async(batch.segment_choice_targets.span().flatten<1>(), stream);
}

/** One member's batch, the gather kernels' read view of a peer. Holds every per-segment descriptor
 *  and every modality's content as @b [cells,scalars] rows, so a routed segment's media survives
 *  the cross-GPU shuffle, not just its tokens. Positions index the flat @c tokens run. A modality
 *  absent from the batch leaves its view empty. */
struct batch_source_t_ {
    util::tokens_view_t tokens {};
    util::u32r1_view_t segment_offsets {}, segment_lengths {}, segment_bag {};
    modality_view_t segment_modality {};
    nk::tensor_view<segment_role_t, 1> segment_role {};
    util::u32r1_view_t segment_prefix_length {};
    util::u64r1_view_t segment_key {};
    nk::tensor_view<late_interaction_side_t, 1> segment_side {};
    nk::tensor_view<util::u16_t, 2> image_shapes {}, video_shapes {};
    nk::tensor_view<util::pixel_t, 2> images {}, videos {};
    util::f32r2_view_t audio_samples {};
    nk::tensor_view<util::token_id_t, 2> segment_choices {};
    util::f32r2_view_t segment_choice_targets {};
};

/** This member's mixed batch, the gather kernel's scatter target. Mirrors the routed descriptors
 *  and content from @ref batch_source_t_ ; a modality absent here leaves its span empty and its
 *  copy is skipped. */
struct batch_dest_t_ {
    util::tokens_span_t tokens {};
    modality_span_t segment_modality {};
    nk::tensor_span<segment_role_t, 1> segment_role {};
    util::u32r1_span_t segment_prefix_length {};
    util::u64r1_span_t segment_key {};
    nk::tensor_span<late_interaction_side_t, 1> segment_side {};
    nk::tensor_span<util::u16_t, 2> image_shapes {}, video_shapes {};
    nk::tensor_span<util::pixel_t, 2> images {}, videos {};
    util::f32r2_span_t audio_samples {};
    nk::tensor_span<util::token_id_t, 2> segment_choices {};
    util::f32r2_span_t segment_choice_targets {};
};

/** The sentinel the mixer's routing scratch holds for a mixed PAD segment that has no world
 *  source — a dropped bag's segments and the unclaimed tail both read as this. */
static constexpr util::u32_t mixed_source_absent_k = ~util::u32_t {0};

/** The cursor a run of @p columns of @p modality starts at: a media item at its next half or whole
 *  row, as @ref media_cells places it, and text jumped to the next row when it would otherwise
 *  cross a row boundary, so a segment never spans two rows. */
[[nodiscard]] static __device__ util::u32_t row_aligned_cursor_(util::u32_t cursor, util::u32_t columns,
                                                                modality_t modality,
                                                                util::u32_t columns_per_row) noexcept {
    util::u32_t const cells = media_cells(modality, columns_per_row);
    if (cells != 0u) return (cursor + cells - 1u) / cells * cells;
    util::u32_t const room_in_row = columns_per_row - cursor % columns_per_row;
    return columns > room_in_row ? cursor + room_in_row : cursor;
}

/** Every member's addresses, passed by value as a kernel argument — @ref max_gpus_per_host_k
 *  bounds the table, so no device-resident copy and no staging exist. Kernels take it as
 *  @c __grid_constant__ and copy the entry they read, so no callee sees a param-space address. */
struct batch_sources_t_ {
    batch_source_t_ entries[max_gpus_per_host_k] {};
    util::u32_t count = 0;

    // Inlined, since cicc -O1 hands a callee this parameter's address without cvta.param
    [[nodiscard]] __device__ __forceinline__ batch_source_t_ const& operator[](util::u32_t gpu) const noexcept {
        return entries[gpu];
    }
};

/** Which side of a bag's live run @ref find_run_edge_ seeks the first segment of. */
enum class run_side_t : bool { outside_k, inside_k };

/** The first segment of @p peer in @c [from,end) on @p side of the live run of @p bag , or @p end
 *  when none: a warp tests 32 segments per step and every lane returns the same lowest match. */
[[nodiscard]] static __device__ util::u32_t find_run_edge_(batch_source_t_ const& peer, util::u32_t bag,
                                                           util::u32_t from, util::u32_t end,
                                                           run_side_t side) noexcept {
    util::u32_t const lane = threadIdx.x % util::warp_size_k;
    for (util::u32_t base = from; base < end; base += util::warp_size_k) {
        util::u32_t const segment = base + lane;
        bool const live = segment < end && peer.segment_bag[segment] == bag && peer.segment_lengths[segment] != 0u;
        util::u32_t const matches = __ballot_sync(0xFFFFFFFFu, segment < end && live == (side == run_side_t::inside_k));
        if (matches != 0u) return base + util::cuda_warp_t::first(matches);
    }
    return end;
}

/** What a mix dropped: segments, the bags they formed, and the cells those bags would take. */
struct routing_drops_t_ {
    util::u32_t segments = 0, bags = 0, cells = 0;
};

/**
 *  @brief Every source bag's cells, its media at their row-aligned cells and its texts at their
 *      length, and its first segment, from one pass over each source's segments.
 *
 *  __grid_size__ @c [sources,1,1] ; CTA @c g reads source @c g ; no dynamic shared memory.
 */
template <typename sources_type_>
static __global__ void batch_bag_cells_kernel_(__grid_constant__ sources_type_ const sources,
                                               util::u32r2_span_t bag_cells, util::u32r2_span_t bag_first,
                                               util::u32_t segments_per_gpu, util::u32_t columns_per_row) {
    util::u32_t const gpu = blockIdx.x;
    if (gpu >= sources.count) return;
    batch_source_t_ const peer = sources[gpu];
    for (util::u32_t bag = threadIdx.x; bag < bag_cells.extent(1); bag += blockDim.x)
        bag_cells[gpu, bag] = 0u, bag_first[gpu, bag] = segments_per_gpu;
    __syncthreads();
    for (util::u32_t segment = threadIdx.x; segment < segments_per_gpu; segment += blockDim.x) {
        util::u32_t const length = peer.segment_lengths[segment], bag = peer.segment_bag[segment];
        if (length == 0u || bag >= bag_cells.extent(1)) continue;
        util::u32_t const media = media_cells(peer.segment_modality[segment], columns_per_row);
        cuda::atomic_ref<util::u32_t, cuda::thread_scope_device> {bag_cells[gpu, bag]}.fetch_add(
            media != 0u ? media : length, cuda::std::memory_order_relaxed);
        cuda::atomic_ref<util::u32_t, cuda::thread_scope_device> {bag_first[gpu, bag]}.fetch_min(
            segment, cuda::std::memory_order_relaxed);
    }
}

/**
 *  @brief Write the mixed batch's geometry: one warp walks the destinations serially, as the repack
 *      cursor is a strict scan, and searches each source bag's run 32 segments at a time.
 *
 *  It derives each destination's world source through the shared @ref epoch_permutation (read
 *  gather-wise: a destination looks up its source, equivalent to scattering by the inverse
 *  permutation, and identical on every GPU so routing needs no exchange), records every mixed
 *  segment's world source into @p mixed_sources for the gather pass, and jumps the cursor past any
 *  row boundary a segment would cross. The routing granularity is the segment when
 *  @p max_bags_per_gpu is zero and the @b bag otherwise, over a world axis of every source's bags,
 *  of whose cells every destination takes an even share from @p bag_cells : a source bag's live
 *  segments (the run, or in a mixed batch the two runs, tagged with its index and starting at its
 *  @p bag_first ) land together, its texts in a trailing band after every media segment, and
 *  @p mixed_bags renumbers the landed bags densely in walk order. A bag that would overflow the
 *  destination rectangle or the segment table is dropped @b whole — never split — so a surviving
 *  bag is always intact. Answers what found no room, every lane alike.
 *
 *  Empty @p mixed_offsets and @p mixed_bags route a destination for its lengths and sources
 *  alone, the way @ref batch_world_geometry_kernel_ derives every other GPU's mix, which lands
 *  nowhere and reports no drop.
 */
template <typename sources_type_>
static __device__ __forceinline__ routing_drops_t_ route_destination_( //
    sources_type_ const& sources, util::u32r2_view_t bag_cells, util::u32r2_view_t bag_first,
    util::u32r1_span_t mixed_offsets, util::u32r1_span_t mixed_lengths, util::u32r1_span_t mixed_sources,
    util::u32r1_span_t mixed_bags, util::u32_t member_index, util::data_epoch_t data_epoch, util::u64_t seed,
    util::u32_t segments_per_gpu, util::u32_t rows_per_gpu, util::u32_t columns_per_row,
    util::u32_t max_bags_per_gpu) noexcept {
    bool const lands = !mixed_offsets.empty();
    bool const leader = threadIdx.x % util::warp_size_k == 0u; // every lane walks the same cursor, one stores it
    util::u32_t const capacity = rows_per_gpu * columns_per_row;
    util::u32_t cursor = 0;
    routing_drops_t_ dropped;

    if (max_bags_per_gpu == 0u) {
        // Per-segment routing — the masked pipeline's degenerate case: one segment per bag, the
        // world axis is the segment axis, and every destination claims exactly one source.
        std::size_t const world_segments = static_cast<std::size_t>(segments_per_gpu) * sources.count;
        for (util::u32_t segment = 0; segment != segments_per_gpu; ++segment) {
            std::size_t const destination = static_cast<std::size_t>(member_index) * segments_per_gpu + segment;
            std::size_t const source = util::epoch_permutation(seed, data_epoch, destination, world_segments);
            batch_source_t_ const peer = sources[static_cast<util::u32_t>(source / segments_per_gpu)];
            util::u32_t columns = peer.segment_lengths[source % segments_per_gpu];
            cursor = row_aligned_cursor_(cursor, columns, peer.segment_modality[source % segments_per_gpu],
                                         columns_per_row);
            if (!lands && cursor + columns > capacity) columns = 0; // the world pass drops silently
            if (cursor + columns > capacity) ++dropped.segments, ++dropped.bags, dropped.cells += columns, columns = 0;
            if (leader) {
                if (lands) mixed_offsets[segment] = cursor;
                mixed_lengths[segment] = columns;
                mixed_sources[segment] = static_cast<util::u32_t>(source);
            }
            cursor += columns;
        }
        if (lands && leader) mixed_offsets[segments_per_gpu] = cursor;
        return dropped;
    }

    // Bag-cohesive routing: the destination walks its bag budget, each drawing one world bag; the
    // source bag's live segments are the contiguous run tagged with its index in the peer's bag
    // column, or two runs in a mixed batch, its media and then its texts, so a mixed batch mixes
    // again. The walk finds each run's start once and consumes it to its boundary. Texts land in a
    // trailing band after the media, so no caption or text pair strands a row between media items.
    // The walk runs twice with the same decisions: the first sizes the leading band, the second
    // writes both, each band ascending. Each destination takes an even share of the world's cells,
    // so empty bags and whole-row media move no window.
    util::u64_t total_cells = 0;
    for (util::u32_t gpu = 0; gpu != sources.count; ++gpu) {
        util::u64_t lane_cells = 0;
        for (util::u32_t bag = threadIdx.x % util::warp_size_k; bag < max_bags_per_gpu; bag += util::warp_size_k)
            lane_cells += bag_cells[gpu, bag];
        for (util::u32_t offset = util::warp_size_k / 2u; offset != 0u; offset /= 2u)
            lane_cells += __shfl_xor_sync(0xFFFFFFFFu, lane_cells, offset);
        total_cells += lane_cells;
    }
    std::size_t const world_bags = std::size_t {max_bags_per_gpu} * sources.count;
    util::u64_t const window_begin = total_cells * member_index / sources.count;
    util::u64_t const window_end = total_cells * (member_index + 1u) / sources.count;
    util::u32_t lead_cursor = 0, trail_cursor = 0, lead_segments = 0, trail_segments = 0, trail_begin = 0;
    auto const walk = [&](util::u32_t pass) {
        bool const writes = pass == 1u;
        util::u32_t const lead_total = lead_segments;
        util::u32_t landed_bags = 0;
        util::u64_t walked_cells = 0;
        lead_cursor = trail_cursor = lead_segments = trail_segments = 0;
        for (std::size_t world_rank = 0; world_rank != world_bags && walked_cells < window_end; ++world_rank) {
            std::size_t const source_bag_world = util::epoch_permutation(seed, data_epoch, world_rank, world_bags);
            util::u32_t const source_gpu = static_cast<util::u32_t>(source_bag_world / max_bags_per_gpu);
            util::u32_t const source_bag = static_cast<util::u32_t>(source_bag_world % max_bags_per_gpu);
            batch_source_t_ const peer = sources[source_gpu];
            util::u32_t const source_gpu_base = source_gpu * segments_per_gpu;
            util::u32_t const cells = bag_cells[source_gpu, source_bag];
            util::u64_t const bag_begin = walked_cells;
            walked_cells += cells;
            if (bag_begin < window_begin || cells == 0u) continue;

            util::u32_t const first_begin = bag_first[source_gpu, source_bag];
            util::u32_t const first_end = find_run_edge_(peer, source_bag, first_begin, segments_per_gpu,
                                                         run_side_t::outside_k);
            util::u32_t const second_begin = find_run_edge_(peer, source_bag, first_end, segments_per_gpu,
                                                            run_side_t::inside_k);
            util::u32_t const second_end = find_run_edge_(peer, source_bag, second_begin, segments_per_gpu,
                                                          run_side_t::outside_k);
            util::u32_t const first_segments = first_end - first_begin;
            util::u32_t const run_segments = first_segments + second_end - second_begin;
            auto const segment_at = [&](util::u32_t step) {
                return step < first_segments ? first_begin + step : second_begin + (step - first_segments);
            };
            auto const trails = [&](util::u32_t source_segment) {
                return peer.segment_modality[source_segment] == modality_t::text_k;
            };

            // Trial placement first, then commit — a bag that cannot land whole lands not at all.
            util::u32_t lead_trial = lead_cursor, trail_trial = trail_cursor;
            bool fits = lead_segments + trail_segments + run_segments <= segments_per_gpu;
            for (util::u32_t step = 0; step != run_segments && fits; ++step) {
                util::u32_t const source_segment = segment_at(step);
                util::u32_t const columns = peer.segment_lengths[source_segment];
                util::u32_t& trial = trails(source_segment) ? trail_trial : lead_trial;
                trial = row_aligned_cursor_(trial, columns, peer.segment_modality[source_segment], columns_per_row) +
                        columns;
                fits = util::divide_round_up(lead_trial, columns_per_row) +
                           util::divide_round_up(trail_trial, columns_per_row) <=
                       rows_per_gpu;
            }
            if (!fits) {
                if (writes && lands) dropped.segments += run_segments, ++dropped.bags, dropped.cells += cells;
                continue;
            }
            for (util::u32_t step = 0; step != run_segments; ++step) {
                util::u32_t const source_segment = segment_at(step);
                bool const trailing = trails(source_segment);
                util::u32_t const columns = peer.segment_lengths[source_segment];
                util::u32_t& cursor = trailing ? trail_cursor : lead_cursor;
                cursor = row_aligned_cursor_(cursor, columns, peer.segment_modality[source_segment], columns_per_row);
                util::u32_t const destination_segment = trailing ? lead_total + trail_segments : lead_segments;
                if (writes && leader && lands)
                    mixed_offsets[destination_segment] = (trailing ? trail_begin : 0u) + cursor,
                    mixed_bags[destination_segment] = landed_bags;
                if (writes && leader)
                    mixed_lengths[destination_segment] = columns,
                    mixed_sources[destination_segment] = source_gpu_base + source_segment;
                cursor += columns;
                ++(trailing ? trail_segments : lead_segments);
            }
            ++landed_bags;
        }
    };
    walk(0u);
    trail_begin = static_cast<util::u32_t>(util::divide_round_up(lead_cursor, columns_per_row)) * columns_per_row;
    walk(1u);
    if (!leader) return dropped;
    // The unclaimed tail is PAD: zero length, no source, and the
    // one-past-the-last-bag `end` sentinel.
    util::u32_t const end = trail_segments != 0u ? trail_begin + trail_cursor : lead_cursor;
    for (util::u32_t segment = lead_segments + trail_segments; segment != segments_per_gpu; ++segment) {
        if (lands) mixed_offsets[segment] = end, mixed_bags[segment] = max_bags_per_gpu;
        mixed_lengths[segment] = 0u;
        mixed_sources[segment] = mixed_source_absent_k;
    }
    if (lands) mixed_offsets[segments_per_gpu] = end;
    return dropped;
}

/**
 *  @brief Write the mixed batch's geometry through @ref route_destination_ for world GPU
 *      @p member_index , adding the member's loaded drops and the routing's own to
 *      @p mixed_dropped .
 *
 *  __grid_size__ @c [1,1,1] of one warp; no dynamic shared memory.
 */
template <typename sources_type_>
static __global__ void batch_geometry_kernel_(__grid_constant__ sources_type_ const sources,
                                              util::u32r2_view_t bag_cells, util::u32r2_view_t bag_first,
                                              util::u32r1_span_t mixed_offsets, util::u32r1_span_t mixed_lengths,
                                              util::u32r1_span_t mixed_sources, util::u32r1_span_t mixed_bags,
                                              util::u32r1_view_t loaded_dropped, util::u32r1_span_t mixed_dropped,
                                              util::u32_t member_index, util::data_epoch_t data_epoch, util::u64_t seed,
                                              util::u32_t segments_per_gpu, util::u32_t rows_per_gpu,
                                              util::u32_t columns_per_row, util::u32_t max_bags_per_gpu) {
    if (blockIdx.x != 0u) return;
    routing_drops_t_ const dropped = route_destination_(
        sources, bag_cells, bag_first, mixed_offsets, mixed_lengths, mixed_sources, mixed_bags, member_index,
        data_epoch, seed, segments_per_gpu, rows_per_gpu, columns_per_row, max_bags_per_gpu);
    if (threadIdx.x != 0u) return;
    mixed_dropped[0] += loaded_dropped[0] + dropped.segments;
    mixed_dropped[1] += loaded_dropped[1] + dropped.bags;
    mixed_dropped[2] += loaded_dropped[2] + dropped.cells;
}

/**
 *  @brief Derive every world GPU's mixed lengths and world sources, both
 *      @b [world_gpus,segments_per_gpu] , since every GPU routes from the same loaded batches
 *      through the same keyed bijection.
 *
 *  __grid_size__ @c [world_gpus,1,1] of one warp each; CTA @c g routes world GPU @c g ; no
 *  dynamic shared memory.
 */
template <typename sources_type_>
static __global__ void batch_world_geometry_kernel_(__grid_constant__ sources_type_ const sources,
                                                    util::u32r2_view_t bag_cells, util::u32r2_view_t bag_first,
                                                    util::u32r2_span_t world_lengths, util::u32r2_span_t world_sources,
                                                    util::data_epoch_t data_epoch, util::u64_t seed,
                                                    util::u32_t segments_per_gpu, util::u32_t rows_per_gpu,
                                                    util::u32_t columns_per_row, util::u32_t max_bags_per_gpu) {
    util::u32_t const gpu = blockIdx.x;
    if (gpu >= sources.count) return;
    route_destination_(sources, bag_cells, bag_first, util::u32r1_span_t {}, world_lengths[gpu, nk::slice],
                       world_sources[gpu, nk::slice], util::u32r1_span_t {}, gpu, data_epoch, seed, segments_per_gpu,
                       rows_per_gpu, columns_per_row, max_bags_per_gpu);
}

/**
 *  @brief Gather one routed segment: CTA @c s reads route @c s 's world source from the geometry
 *      pass's @p mixed_sources table (with variable-degree bags a destination's source is not
 *      derivable per segment).
 *
 *  It copies the peer's per-segment descriptors ( @ref batch_source_t_::segment_modality , the
 *  role, prefix, key and side, the choice and target rows, and the image / video @c *_shapes rows —
 *  thread 0, so the mixed batch is fully typed) and then, dispatching on the segment's modality,
 *  copies its content ( @c tokens , or the @c [begin,begin+columns) rows of patch, tube or frame
 *  cells) from the peer's loaded batch into this member's mixed batch, threads striding the run. A
 *  sourceless PAD (a dropped bag or the unclaimed tail) is a @c text_k anchor outside late
 *  interaction that makes no choice and holds nothing, and every PAD is keyless. The destination
 *  geometry is what @ref batch_geometry_kernel_ wrote.
 *
 *  __grid_size__ @c [segments_per_gpu,1,1] , threads stripe the content run; no
 *  dynamic shared memory.
 */
template <typename sources_type_>
static __global__ void batch_gather_kernel_(__grid_constant__ sources_type_ const sources, batch_dest_t_ dest,
                                            util::u32r1_view_t mixed_offsets, util::u32r1_view_t mixed_lengths,
                                            util::u32r1_view_t mixed_sources, util::u32_t segments_per_gpu) {
    util::u32_t const segment = blockIdx.x;
    util::u32_t const source = mixed_sources[segment];
    if (source == mixed_source_absent_k) {
        if (threadIdx.x != 0u) return;
        if (!dest.segment_modality.empty()) dest.segment_modality[segment] = modality_t::text_k;
        if (!dest.segment_role.empty()) dest.segment_role[segment] = segment_role_t::anchor_k;
        if (!dest.segment_prefix_length.empty()) dest.segment_prefix_length[segment] = 0u;
        if (!dest.segment_key.empty()) dest.segment_key[segment] = 0u;
        if (!dest.segment_side.empty()) dest.segment_side[segment] = late_interaction_side_t::none_k;
        for (std::size_t choice = 0; choice != dest.segment_choices.extent(1); ++choice) {
            dest.segment_choices[segment, choice] = byte_pad_k;
            dest.segment_choice_targets[segment, choice] = 0.0f;
        }
        return;
    }
    batch_source_t_ const peer = sources[source / segments_per_gpu];
    util::u32_t const source_segment = source % segments_per_gpu;

    // Descriptors travel for every routed segment, PAD included, so the mixed batch
    // stays fully typed.
    if (threadIdx.x == 0u) {
        if (!dest.segment_modality.empty() && !peer.segment_modality.empty())
            dest.segment_modality[segment] = peer.segment_modality[source_segment];
        if (!dest.segment_role.empty() && !peer.segment_role.empty())
            dest.segment_role[segment] = peer.segment_role[source_segment];
        if (!dest.segment_prefix_length.empty() && !peer.segment_prefix_length.empty())
            dest.segment_prefix_length[segment] = peer.segment_prefix_length[source_segment];
        if (!dest.segment_key.empty() && !peer.segment_key.empty())
            dest.segment_key[segment] = mixed_lengths[segment] != 0u ? peer.segment_key[source_segment] : 0u;
        if (!dest.segment_side.empty() && !peer.segment_side.empty())
            dest.segment_side[segment] = peer.segment_side[source_segment];
        if (!dest.image_shapes.empty() && !peer.image_shapes.empty())
            for (util::u32_t i = 0; i != 2u; ++i) dest.image_shapes[segment, i] = peer.image_shapes[source_segment, i];
        if (!dest.video_shapes.empty() && !peer.video_shapes.empty())
            for (util::u32_t i = 0; i != 3u; ++i) dest.video_shapes[segment, i] = peer.video_shapes[source_segment, i];
        for (std::size_t choice = 0; choice != dest.segment_choices.extent(1); ++choice) {
            dest.segment_choices[segment, choice] = peer.segment_choices[source_segment, choice];
            dest.segment_choice_targets[segment, choice] = peer.segment_choice_targets[source_segment, choice];
        }
    }

    util::u32_t const columns = mixed_lengths[segment];
    if (columns == 0u) return;
    std::size_t const source_begin = peer.segment_offsets[source_segment];
    std::size_t const destination_begin = mixed_offsets[segment];
    auto const copy_cells = [&](auto const& from, auto const& to) noexcept {
        if (from.empty() || to.empty()) return;
        auto const source_run = from[nk::range(source_begin, source_begin + columns), nk::slice].template flatten<1>();
        auto const destination_run =
            to[nk::range(destination_begin, destination_begin + columns), nk::slice].template flatten<1>();
        for (std::size_t i = threadIdx.x; i < source_run.extent(0); i += blockDim.x) destination_run[i] = source_run[i];
    };
    modality_t const modality = !peer.segment_modality.empty() ? peer.segment_modality[source_segment]
                                                               : modality_t::text_k;
    switch (modality) {
    case modality_t::text_k:
        for (util::u32_t column = threadIdx.x; column < columns; column += blockDim.x)
            dest.tokens[destination_begin + column] = peer.tokens[source_begin + column];
        break;
    case modality_t::image_k: copy_cells(peer.images, dest.images); break;
    case modality_t::video_k: copy_cells(peer.videos, dest.videos); break;
    case modality_t::audio_k: copy_cells(peer.audio_samples, dest.audio_samples); break;
    }
}

/**
 *  @brief The key and modality of every world GPU's mixed segment, read from its source batch once
 *      the world pass completed @p world_sources ; a PAD or sourceless segment reads as a text
 *      segment with no key.
 *
 *  __grid_size__ @c [world_gpus,1,1] , threads stripe the segments; no dynamic shared memory.
 */
template <typename sources_type_>
static __global__ void batch_world_keys_kernel_(__grid_constant__ sources_type_ const sources,
                                                util::u32r2_view_t world_lengths, util::u32r2_view_t world_sources,
                                                util::u64r2_span_t world_keys,
                                                nk::tensor_span<modality_t, 2> world_modalities,
                                                util::u32_t segments_per_gpu) {
    util::u32_t const gpu = blockIdx.x;
    if (gpu >= sources.count) return;
    for (util::u32_t segment = threadIdx.x; segment < segments_per_gpu; segment += blockDim.x) {
        util::u32_t const source = world_sources[gpu, segment];
        util::u64_t key = 0u;
        modality_t modality = modality_t::text_k;
        if (source != mixed_source_absent_k && world_lengths[gpu, segment] != 0u) {
            batch_source_t_ const peer = sources[source / segments_per_gpu];
            if (!peer.segment_key.empty()) key = peer.segment_key[source % segments_per_gpu];
            if (!peer.segment_modality.empty()) modality = peer.segment_modality[source % segments_per_gpu];
        }
        world_keys[gpu, segment] = key;
        world_modalities[gpu, segment] = modality;
    }
}

/** The sixteen batch tensors, in their fixed block-serialization order — the index into a
 *  @ref batch_block_layout_t_ . A fixed family, so it is an enum, not a run of constants;
 *  every GPU shares one shape, so the order (and thus every landing's byte layout) is
 *  identical across multimem_domains. */
enum batch_block_tensor_t_ : util::u32_t {
    block_segment_offsets_k = 0,
    block_segment_lengths_k = 1,
    block_segment_modality_k = 2,
    block_segment_bag_k = 3,
    block_segment_role_k = 4,
    block_segment_prefix_length_k = 5,
    block_segment_key_k = 6,
    block_segment_side_k = 7,
    block_tokens_k = 8,
    block_image_shapes_k = 9,
    block_video_shapes_k = 10,
    block_images_k = 11,
    block_videos_k = 12,
    block_audio_samples_k = 13,
    block_segment_choices_k = 14,
    block_segment_choice_targets_k = 15,
};

/** How many tensors one exchanged block serializes — the extent of @ref batch_block_tensor_t_ . */
static constexpr util::u32_t block_tensor_count_k = block_segment_choice_targets_k + 1u;

/**
 *  @brief The serialization map of one @ref multimodal_batch_on_gpu_t inside an exchanged block: a
 *      cache-line-aligned byte offset and a byte count per tensor, packed back to back in
 *      @ref batch_block_tensor_t_ order.
 *
 *  A dead modality (its content tensor unallocated) still gets an offset but a zero byte count, so
 *  it contributes nothing and its offset is never dereferenced. @ref total_bytes is the whole block
 *  — the @c block_scalars an @c infiniband_all_gather<b8_t> is wired with.
 */
struct batch_block_layout_t_ {

    /** Each tensor's cache-line-aligned byte offset from the block base. */
    std::size_t offsets[block_tensor_count_k] {};

    /** Each tensor's serialized byte count; zero for a dead modality's content tensor. */
    std::size_t byte_counts[block_tensor_count_k] {};

    /** The whole block's cache-line-rounded size. */
    std::size_t block_bytes = 0;

    /** This tensor's byte offset from the block base. */
    [[nodiscard]] constexpr std::size_t offset(batch_block_tensor_t_ tensor) const noexcept { return offsets[tensor]; }

    /** This tensor's serialized byte count — zero when its modality is out of the composition. */
    [[nodiscard]] constexpr std::size_t byte_count(batch_block_tensor_t_ tensor) const noexcept {
        return byte_counts[tensor];
    }

    /** The whole block's size — every landing and send block spans exactly this. */
    [[nodiscard]] constexpr std::size_t total_bytes() const noexcept { return block_bytes; }
};

/** Compute the layout @p shape implies — pure shape math, so every GPU on every multimem_domain
 *  derives the identical map with no exchanged descriptor, and the mixer re-derives it on demand
 *  instead of storing it. */
[[nodiscard]] static constexpr batch_block_layout_t_ batch_block_layout_(
    multimodal_batch_shape_t const& shape) noexcept {
    batch_block_layout_t_ layout;
    std::size_t const segments = shape.max_segments_per_gpu;
    std::size_t const cells = static_cast<std::size_t>(shape.max_rows_per_gpu) * shape.max_columns_per_row;
    layout.byte_counts[block_segment_offsets_k] = (segments + 1u) * sizeof(util::u32_t);
    layout.byte_counts[block_segment_lengths_k] = segments * sizeof(util::u32_t);
    layout.byte_counts[block_segment_modality_k] = segments * sizeof(modality_t);
    // The bag column rides the block even when bags are off (the layout is fixed shape math) —
    // those bytes are dead on the masked path and small: one u32 per segment.
    layout.byte_counts[block_segment_bag_k] = segments * sizeof(util::u32_t);
    layout.byte_counts[block_segment_role_k] = segments * sizeof(segment_role_t);
    layout.byte_counts[block_segment_prefix_length_k] = segments * sizeof(util::u32_t);
    layout.byte_counts[block_segment_key_k] = segments * sizeof(util::u64_t);
    layout.byte_counts[block_segment_side_k] = segments * sizeof(late_interaction_side_t);
    layout.byte_counts[block_tokens_k] = cells * sizeof(util::token_id_t);
    layout.byte_counts[block_image_shapes_k] = segments * 2u * sizeof(util::u16_t);
    layout.byte_counts[block_video_shapes_k] = segments * 3u * sizeof(util::u16_t);
    layout.byte_counts[block_images_k] = shape.contains(modality_t::image_k)
                                             ? cells * patch_scalars(shape.image.patch_side, shape.image.channels) *
                                                   sizeof(util::pixel_t)
                                             : 0u;
    layout.byte_counts[block_videos_k] =
        shape.contains(modality_t::video_k)
            ? cells * tube_scalars(shape.video.tube_frames, shape.video.patch_side, shape.video.channels) *
                  sizeof(util::pixel_t)
            : 0u;
    layout.byte_counts[block_audio_samples_k] = shape.contains(modality_t::audio_k)
                                                    ? cells * shape.audio.chunk_samples * sizeof(util::f32_t)
                                                    : 0u;
    std::size_t const choices = segments * shape.max_choices_per_segment;
    layout.byte_counts[block_segment_choices_k] = choices * sizeof(util::token_id_t);
    layout.byte_counts[block_segment_choice_targets_k] = choices * sizeof(util::f32_t);
    std::size_t running = 0;
    for (util::u32_t tensor = 0; tensor != block_tensor_count_k; ++tensor) {
        layout.offsets[tensor] = util::round_up_to_multiple(running, util::cache_line_bytes_k);
        running = layout.offsets[tensor] + layout.byte_counts[tensor];
    }
    layout.block_bytes = util::round_up_to_multiple(running, util::cache_line_bytes_k);
    return layout;
}

/** Build the read view of a member's own loaded batch, a direct NVLink peer read for a source GPU
 *  on this multimem_domain. A modality absent from the batch leaves an empty view, exactly as the
 *  gather kernels expect. */
static batch_source_t_ source_from_loaded_(multimodal_batch_on_gpu_t const& loaded) noexcept {
    std::size_t const cells = loaded.tokens.numel();
    batch_source_t_ source;
    source.tokens = loaded.tokens.flatten<1>();
    source.segment_offsets = loaded.segment_offsets.view();
    source.segment_lengths = loaded.segment_lengths.view();
    source.segment_modality = loaded.segment_modality.view();
    source.segment_bag = loaded.segment_bag.view();
    source.segment_role = loaded.segment_role.view();
    source.segment_prefix_length = loaded.segment_prefix_length.view();
    source.segment_key = loaded.segment_key.view();
    source.segment_side = loaded.segment_side.view();
    source.image_shapes = loaded.image_shapes.view();
    source.video_shapes = loaded.video_shapes.view();
    source.images = as_rows(loaded.images, cells);
    source.videos = as_rows(loaded.videos, cells);
    source.audio_samples = as_rows(loaded.audio_samples, cells);
    source.segment_choices = loaded.segment_choices.view();
    source.segment_choice_targets = loaded.segment_choice_targets.view();
    return source;
}

/** Build the scatter target of a mixed batch; an absent modality leaves an empty span. */
static batch_dest_t_ dest_from_mixed_(multimodal_batch_on_gpu_t& mixed) noexcept {
    std::size_t const cells = mixed.tokens.numel();
    batch_dest_t_ dest;
    dest.tokens = mixed.tokens.flatten<1>();
    dest.segment_modality = mixed.segment_modality.span();
    dest.segment_role = mixed.segment_role.span();
    dest.segment_prefix_length = mixed.segment_prefix_length.span();
    dest.segment_key = mixed.segment_key.span();
    dest.segment_side = mixed.segment_side.span();
    dest.image_shapes = mixed.image_shapes.span();
    dest.video_shapes = mixed.video_shapes.span();
    dest.images = as_rows(mixed.images, cells);
    dest.videos = as_rows(mixed.videos, cells);
    dest.audio_samples = as_rows(mixed.audio_samples, cells);
    dest.segment_choices = mixed.segment_choices.span();
    dest.segment_choice_targets = mixed.segment_choice_targets.span();
    return dest;
}

/** Every world GPU's packed batch in the multimem_domain's symmetric windows: world GPU @c domain ·
 *  members+member is block @c domain of that member's window. Resolved arithmetically in-kernel, so
 *  no table bounds the world; a dead modality's zero-byte region reads as null, exactly as the
 *  gather kernels expect. */
struct batch_windows_t_ {
    util::b8_t const* first_window = nullptr; // device-boundary
    std::size_t member_stride = 0;
    batch_block_layout_t_ layout {};
    util::u32_t members = 0;
    util::u32_t count = 0;

    template <typename value_type_>
    [[nodiscard]] __device__ nk::tensor_view<value_type_, 1> region_(util::b8_t const* block,
                                                                     batch_block_tensor_t_ tensor) const noexcept {
        std::size_t const bytes = layout.byte_counts[tensor];
        if (bytes == 0u) return {};
        return nk::as_values<value_type_>(util::bytes_view_t {block + layout.offsets[tensor], bytes});
    }

    [[nodiscard]] __device__ batch_source_t_ operator[](util::u32_t gpu) const noexcept {
        util::b8_t const* block = first_window + (gpu % members) * member_stride + (gpu / members) * layout.block_bytes;
        batch_source_t_ source;
        source.segment_offsets = region_<util::u32_t>(block, block_segment_offsets_k);
        source.segment_lengths = region_<util::u32_t>(block, block_segment_lengths_k);
        source.segment_modality = region_<modality_t>(block, block_segment_modality_k);
        source.segment_bag = region_<util::u32_t>(block, block_segment_bag_k);
        source.segment_role = region_<segment_role_t>(block, block_segment_role_k);
        source.segment_prefix_length = region_<util::u32_t>(block, block_segment_prefix_length_k);
        source.segment_key = region_<util::u64_t>(block, block_segment_key_k);
        source.segment_side = region_<late_interaction_side_t>(block, block_segment_side_k);
        source.tokens = region_<util::token_id_t>(block, block_tokens_k);
        std::size_t const segments = source.segment_lengths.extent(0), cells = source.tokens.extent(0);
        source.image_shapes = as_rows(region_<util::u16_t>(block, block_image_shapes_k), segments);
        source.video_shapes = as_rows(region_<util::u16_t>(block, block_video_shapes_k), segments);
        source.images = as_rows(region_<util::pixel_t>(block, block_images_k), cells);
        source.videos = as_rows(region_<util::pixel_t>(block, block_videos_k), cells);
        source.audio_samples = as_rows(region_<util::f32_t>(block, block_audio_samples_k), cells);
        source.segment_choices = as_rows(region_<util::token_id_t>(block, block_segment_choices_k), segments);
        source.segment_choice_targets = as_rows(region_<util::f32_t>(block, block_segment_choice_targets_k), segments);
        return source;
    }
};

/** One tensor's region in the exchanged block — its identity and its device source pointer, a named
 *  pair so the pack loop is a plain table walk rather than fourteen hand-spelled copies. */
struct block_copy_t_ {
    batch_block_tensor_t_ tensor;
    void const* source;
};

/** Serialize a member's loaded batch into its outgoing block: one device → device copy per live
 *  tensor into that tensor's shared block offset, enqueued on @p stream ahead of the exchange. A
 *  dead modality's zero-byte tensor (and any null source) is skipped; the landing's source view
 *  nulls the same modality, so those bytes are never read. */
static util::expected_t pack_batch_into_block_(multimodal_batch_on_gpu_t const& loaded, util::b8r1_span_t destination,
                                               batch_block_layout_t_ const& layout,
                                               util::executor_stream_t& stream) noexcept {
    block_copy_t_ const copies[block_tensor_count_k] = {
        {block_segment_offsets_k, loaded.segment_offsets.data()},
        {block_segment_lengths_k, loaded.segment_lengths.data()},
        {block_segment_modality_k, loaded.segment_modality.data()},
        {block_segment_bag_k, loaded.segment_bag.data()},
        {block_segment_role_k, loaded.segment_role.data()},
        {block_segment_prefix_length_k, loaded.segment_prefix_length.data()},
        {block_segment_key_k, loaded.segment_key.data()},
        {block_segment_side_k, loaded.segment_side.data()},
        {block_tokens_k, loaded.tokens.data()},
        {block_image_shapes_k, loaded.image_shapes.data()},
        {block_video_shapes_k, loaded.video_shapes.data()},
        {block_images_k, loaded.images.data()},
        {block_videos_k, loaded.videos.data()},
        {block_audio_samples_k, loaded.audio_samples.data()},
        {block_segment_choices_k, loaded.segment_choices.data()},
        {block_segment_choice_targets_k, loaded.segment_choice_targets.data()},
    };
    for (block_copy_t_ const& copy : copies) {
        std::size_t const bytes = layout.byte_count(copy.tensor);
        if (bytes == 0u || copy.source == nullptr) continue;
        // vendor-boundary: device → device pack of one batch tensor into its block region — the
        // tensors' `data()` pointers are raw CUdeviceptr sources, not views, so the driver copy is
        // spelled by hand here.
        CUdeviceptr const target = util::device_address(destination.data() + layout.offset(copy.tensor));
        CUdeviceptr const source = util::device_address(copy.source);
        if (CUresult packed = cuMemcpyDtoDAsync(target, source, bytes, util::native_stream(stream));
            packed != CUDA_SUCCESS)
            return util::cuda_failure(packed,
                                      "packing batch tensor {} into the exchanged block failed " //
                                      "(destination=0x{:x} source=0x{:x} bytes={})",
                                      static_cast<util::u32_t>(copy.tensor), target, source, bytes);
    }
    return {};
}

/** Enqueue one member's mix over @p sources : the bag table into @p bag_cells and @p bag_first ,
 *  the geometry pass, the gather into @p mixed , and the world pass into @p world_lengths and
 *  @p world_sources , whose own slice the gather reads. The geometry pass adds @p loaded_dropped ,
 *  the member's own loaded drops, to the mixed batch's. */
template <typename sources_type_>
static util::expected_t mix_(sources_type_ const& sources, util::u32r2_span_t bag_cells, util::u32r2_span_t bag_first,
                             util::u32r1_view_t loaded_dropped, multimodal_batch_on_gpu_t& mixed,
                             util::u32r2_span_t world_lengths, util::u32r2_span_t world_sources,
                             util::u64r2_span_t world_keys, nk::tensor_span<modality_t, 2> world_modalities,
                             util::u32_t gpu_index_in_colocated_domain, util::data_epoch_t data_epoch, util::u64_t seed,
                             multimodal_batch_shape_t const& shape, util::executor_stream_t& stream) noexcept {
    util::u32r1_span_t const mixed_sources = world_sources[gpu_index_in_colocated_domain, nk::slice];
    batch_dest_t_ const dest = dest_from_mixed_(mixed);

    util::u32r1_span_t const mixed_offsets = mixed.segment_offsets.span(), mixed_lengths = mixed.segment_lengths.span();
    util::u32r1_span_t const mixed_bags = mixed.segment_bag.span();
    dim3 const one_block {1u, 1u, 1u}, one_warp {util::warp_size_k, 1u, 1u};
    dim3 const block_shape {util::kernel_block_size_default_k, 1u, 1u};
    dim3 const segment_grid {shape.max_segments_per_gpu, 1u, 1u};
    util::expected_t staged = util::launch_kernel(&batch_bag_cells_kernel_<sources_type_>, dim3 {sources.count, 1u, 1u},
                                                  block_shape, stream, sources, bag_cells, bag_first,
                                                  shape.max_segments_per_gpu, shape.max_columns_per_row);
    if (staged)
        staged = util::launch_kernel(&batch_geometry_kernel_<sources_type_>, one_block, one_warp, stream, sources,
                                     util::u32r2_view_t {bag_cells}, util::u32r2_view_t {bag_first}, mixed_offsets,
                                     mixed_lengths, mixed_sources, mixed_bags, loaded_dropped, mixed.dropped.span(),
                                     gpu_index_in_colocated_domain, data_epoch, seed, shape.max_segments_per_gpu,
                                     shape.max_rows_per_gpu, shape.max_columns_per_row, shape.max_bags_per_gpu);
    if (staged)
        staged = util::launch_kernel(&batch_gather_kernel_<sources_type_>, segment_grid, block_shape, stream, sources,
                                     dest, util::u32r1_view_t {mixed_offsets}, util::u32r1_view_t {mixed_lengths},
                                     util::u32r1_view_t {mixed_sources}, shape.max_segments_per_gpu);
    if (staged)
        staged = util::launch_kernel(&batch_world_geometry_kernel_<sources_type_>, dim3 {sources.count, 1u, 1u},
                                     one_warp, stream, sources, util::u32r2_view_t {bag_cells},
                                     util::u32r2_view_t {bag_first}, world_lengths, world_sources, data_epoch, seed,
                                     shape.max_segments_per_gpu, shape.max_rows_per_gpu, shape.max_columns_per_row,
                                     shape.max_bags_per_gpu);
    if (staged)
        staged = util::launch_kernel(&batch_world_keys_kernel_<sources_type_>, dim3 {sources.count, 1u, 1u},
                                     block_shape, stream, sources, util::u32r2_view_t {world_lengths},
                                     util::u32r2_view_t {world_sources}, world_keys, world_modalities,
                                     shape.max_segments_per_gpu);
    return staged;
}

util::expected_t ue::mix_batches(std::span<multimodal_batch_on_gpu_t const> filled, std::size_t destination,
                                 multimodal_batch_shape_t const& shape, util::data_epoch_t data_epoch, util::u64_t seed,
                                 util::u32r1_span_t routes, util::u32r2_span_t bag_cells, util::u32r2_span_t bag_first,
                                 multimodal_batch_on_gpu_t& mixed, util::executor_stream_t& stream) noexcept {
    if (filled.size() > max_gpus_per_host_k || destination >= filled.size() ||
        routes.extent(0) != shape.max_segments_per_gpu || bag_cells.extent(0) < filled.size() ||
        bag_first.extent(0) < filled.size() || bag_cells.extent(1) < shape.max_bags_per_gpu ||
        bag_first.extent(1) < shape.max_bags_per_gpu)
        return util::expected_t::fail(util::status_code_t::invalid_argument_k,
                                      "destination {} of {} batches over {} routes and [{}x{}] bag tables, " //
                                      "at most {} batches",
                                      destination, filled.size(), routes.extent(0), bag_cells.extent(0),
                                      bag_cells.extent(1), max_gpus_per_host_k);
    [[maybe_unused]] util::status_t const gpu_scope = (stream).bind();
    if (gpu_scope.failed())
        return util::expected_t::fail(util::status_code_t::device_k, "context entry failed for the batch mix");
    batch_sources_t_ sources;
    sources.count = static_cast<util::u32_t>(filled.size());
    for (util::u32_t batch = 0; batch != sources.count; ++batch)
        sources.entries[batch] = source_from_loaded_(filled[batch]);
    util::u32r1_span_t const offsets = mixed.segment_offsets.span(), lengths = mixed.segment_lengths.span();
    dim3 const one_warp {util::warp_size_k, 1u, 1u}, block_shape {util::kernel_block_size_default_k, 1u, 1u};
    util::expected_t staged = util::zero_async(mixed.dropped.span(), stream);
    if (staged)
        staged = util::launch_kernel(&batch_bag_cells_kernel_<batch_sources_t_>, dim3 {sources.count, 1u, 1u},
                                     block_shape, stream, sources, bag_cells, bag_first, shape.max_segments_per_gpu,
                                     shape.max_columns_per_row);
    if (staged)
        staged = util::launch_kernel(&batch_geometry_kernel_<batch_sources_t_>, dim3 {1u, 1u, 1u}, one_warp, stream,
                                     sources, util::u32r2_view_t {bag_cells}, util::u32r2_view_t {bag_first}, offsets,
                                     lengths, routes, mixed.segment_bag.span(), filled[destination].dropped.view(),
                                     mixed.dropped.span(), static_cast<util::u32_t>(destination), data_epoch, seed,
                                     shape.max_segments_per_gpu, shape.max_rows_per_gpu, shape.max_columns_per_row,
                                     shape.max_bags_per_gpu);
    if (staged)
        staged = util::launch_kernel(&batch_gather_kernel_<batch_sources_t_>, dim3 {shape.max_segments_per_gpu, 1u, 1u},
                                     block_shape, stream, sources, dest_from_mixed_(mixed),
                                     util::u32r1_view_t {offsets}, util::u32r1_view_t {lengths},
                                     util::u32r1_view_t {routes}, shape.max_segments_per_gpu);
    return staged;
}

util::expected<multimodal_batch_mixer_t> multimodal_batch_mixer_t::make(
    util::multimem_domain_t& multimem, util::colocated_domain_t& colocated, std::span<util::gpu_arena_t> arenas,
    multimodal_batch_shape_t shape, util::u64_t seed, util::cuda_executor_t& streams,
    util::f64_t timeout_seconds) noexcept {
    using result_t = util::expected<multimodal_batch_mixer_t>;
    std::size_t const members = multimem.local_member_count();
    if (members == 0 || arenas.size() != members)
        return result_t::fail(util::status_code_t::invalid_argument_k,
                              "every local multimem_domain member needs its arena ({} members, {} arenas)", members,
                              arenas.size());
    if (members > max_gpus_per_host_k)
        return result_t::fail(util::status_code_t::unsupported_k, "{} members exceed max_gpus_per_host_k ({})", members,
                              max_gpus_per_host_k);
    if (streams.size() != members)
        return result_t::fail(util::status_code_t::invalid_argument_k,
                              "every member needs its stream ({} members, {} streams)", members, streams.size());
    util::u32_t const domains = colocated.multimem_domain_count();
    // Level-1 precondition: every local member's arena readable by every other — visibility is the
    // arenas' construction-time configuration, validated here, never granted here.
    for (std::size_t member = 0; member != members; ++member)
        for (std::size_t peer = 0; peer != members; ++peer)
            if (!arenas[member].is_visible_to(static_cast<int>(peer)))
                return result_t::fail(util::status_code_t::invalid_argument_k,
                                      "member {}'s arena is not visible to device {} — " //
                                      "construct it with `visible_to`",
                                      member, peer);
    multimodal_batch_mixer_t mixer;
    mixer.multimem_ = &multimem;
    mixer.seed_ = seed;
    mixer.shape_ = shape;
    mixer.domains_ = domains;
    mixer.multimem_domain_index_ = colocated.topology().multimem_domain_index();
    mixer.first_gpu_index_in_colocated_domain_ = colocated.topology().shape.gpu_index_of_multimem_member(
        mixer.multimem_domain_index_, 0u);
    // Each member's world routing tables, on its own arena: the geometry pass writes its own slice
    // of the sources, the gather pass reads it back, and the world pass fills the rest.
    std::size_t const world_gpus = colocated.topology().shape.gpus_per_colocated_domain;
    std::size_t const segments = shape.max_segments_per_gpu;
    std::size_t const bags = shape.max_bags_per_gpu != 0u ? shape.max_bags_per_gpu : 1u;
    if (mixer.world_lengths_.resize(members) != util::status_code_t::success_k ||
        mixer.world_sources_.resize(members) != util::status_code_t::success_k ||
        mixer.bag_cells_.resize(members) != util::status_code_t::success_k ||
        mixer.bag_first_.resize(members) != util::status_code_t::success_k ||
        mixer.world_keys_.resize(members) != util::status_code_t::success_k ||
        mixer.world_modalities_.resize(members) != util::status_code_t::success_k)
        return result_t::fail(util::status_code_t::out_of_memory_k, "routing table allocation failed ({} members)",
                              members);
    for (std::size_t member = 0; member != members; ++member) {
        [[maybe_unused]] util::status_t const gpu_scope = (streams.stream(member)).bind();
        if (gpu_scope.failed())
            return result_t::fail(util::status_code_t::device_k, "context entry failed for member {}'s routing tables",
                                  member);
        util::gpu_arena_alloc<util::u32_t> const routing_alloc {arenas[member]};
        bool const allocated =
            util::allocate_uninitialized(mixer.world_lengths_[member], {world_gpus, segments}, routing_alloc) &&
            util::allocate_uninitialized(mixer.world_sources_[member], {world_gpus, segments}, routing_alloc) &&
            util::allocate_uninitialized(mixer.bag_cells_[member], {world_gpus, bags}, routing_alloc) &&
            util::allocate_uninitialized(mixer.bag_first_[member], {world_gpus, bags}, routing_alloc) &&
            util::allocate_uninitialized(mixer.world_keys_[member], {world_gpus, segments},
                                         util::gpu_arena_alloc<util::u64_t> {arenas[member]}) &&
            util::allocate_uninitialized(mixer.world_modalities_[member], {world_gpus, segments},
                                         util::gpu_arena_alloc<modality_t> {arenas[member]});
        if (!allocated)
            return result_t::fail(util::status_code_t::out_of_memory_k,
                                  "member {}'s routing tables allocation failed ({} GPUs of {} segments)", member,
                                  world_gpus, segments);
    }
    std::size_t const block_bytes = batch_block_layout_(shape).total_bytes();
    if (payload_scalars_needed(shape, colocated.topology().shape) == 0) return result_t {std::move(mixer)};
    auto [window, status] = multimem.reserve(domains * block_bytes / sizeof(util::f32_t));
    if (!status) return result_t::fail(std::move(status));
    mixer.window_ = window;
    if (domains == 1u) return result_t {std::move(mixer)};
    if (mixer.gather_buffers_.resize(members) != util::status_code_t::success_k)
        return result_t::fail(util::status_code_t::out_of_memory_k,
                              "all-gather buffer table allocation failed ({} members)", members);
    for (std::size_t member = 0; member != members; ++member) {
        [[maybe_unused]] util::status_t const gpu_scope = (streams.stream(member)).bind();
        if (gpu_scope.failed())
            return result_t::fail(util::status_code_t::device_k, "context entry failed wiring member {}", member);
        util::u32_t const member_index = static_cast<util::u32_t>(multimem.member_offset() + member);
        auto [gather_buffer, make_status] = util::infiniband_all_gather<util::b8_t>::make(
            colocated, member_index, arenas[member], block_bytes, streams.stream(member), timeout_seconds);
        if (!make_status) return result_t::fail(std::move(make_status));
        mixer.gather_buffers_[member] = std::move(gather_buffer);
    }
    return result_t {std::move(mixer)};
}

std::size_t multimodal_batch_mixer_t::payload_scalars_needed(multimodal_batch_shape_t const& shape,
                                                             util::mesh_shape_t const& mesh) noexcept {
    if (mesh.gpus_per_host_domain == mesh.gpus_per_colocated_domain) return 0;
    return mesh.multimem_domain_count() * batch_block_layout_(shape).total_bytes() / sizeof(util::f32_t);
}

util::expected_t multimodal_batch_mixer_t::operator()(std::size_t local, util::data_epoch_t data_epoch,
                                                      std::span<multimodal_batch_on_gpu_t const> loaded,
                                                      multimodal_batch_on_gpu_t& mixed,
                                                      util::executor_stream_t& stream) noexcept {
    std::size_t const members = world_sources_.size();
    if (local >= members)
        return util::expected_t::fail(util::status_code_t::invalid_argument_k, "member {} of {}", local, members);
    if (loaded.size() != members)
        return util::expected_t::fail(util::status_code_t::invalid_argument_k,
                                      "every member needs its loaded batch ({} of {})", loaded.size(), members);
    [[maybe_unused]] util::status_t const gpu_scope = (stream).bind();
    if (gpu_scope.failed())
        return util::expected_t::fail(util::status_code_t::device_k, "context entry failed ({})", local);
    std::size_t const member_index = multimem_->member_offset() + local;

    auto local_source = [&](std::size_t member, batch_source_t_& source) noexcept -> expected_t {
        source = source_from_loaded_(loaded[member]);
        if (source.tokens.empty() || source.segment_offsets.empty() || source.segment_lengths.empty() ||
            source.segment_modality.empty())
            return util::expected_t::fail(util::status_code_t::invalid_argument_k,
                                          "member {}'s loaded batch is unallocated", member);
        if (source.tokens.data() == mixed.tokens.data())
            return util::expected_t::fail(util::status_code_t::invalid_argument_k,
                                          "loaded and mixed batches must be distinct storage (member={})", member);
        return {};
    };
    batch_sources_t_ sources; // a kernel argument, so the peer table needs no device copy and owns nothing
    sources.count = static_cast<util::u32_t>(members);
    for (util::u32_t member = 0; member != sources.count; ++member)
        if (util::expected_t built = local_source(member, sources.entries[member]); !built) return built;

    batch_block_layout_t_ const block_layout = batch_block_layout_(shape_); // pure shape math, never stored
    if (window_.scalars != 0) {
        util::b8r1_span_t const window = multimem_->window_bytes(member_index, window_);
        util::expected_t packed {};
        if (domains_ == 1u) packed = pack_batch_into_block_(loaded[local], window, block_layout, stream);
        else {
            util::infiniband_all_gather<util::b8_t>& gather = gather_buffers_[local];
            packed = pack_batch_into_block_(loaded[local], gather.own_block(), block_layout, stream);
            if (packed) packed = gather(stream);
            if (packed) packed = util::copy_device_to_device(gather.payload(), window, stream);
        }
        if (!packed) return packed;
    }

    // The step's first barrier orders "everyone loaded" before any peer read; the round is the
    // member's own, self-advanced inside the barrier kernel.
    if (util::expected_t arrived = multimem_->barrier(member_index, stream); !arrived) return arrived;

    // The routing destination is this member's world coordinate — the multimem_domains claim
    // disjoint destination ranges in the members·domains world (a single domain's base is 0).
    util::u32_t const gpu_index_in_colocated_domain = first_gpu_index_in_colocated_domain_ +
                                                      static_cast<util::u32_t>(member_index);
    util::u32r2_span_t const world_lengths = world_lengths_[local].span(), world_sources = world_sources_[local].span();
    util::u64r2_span_t const world_keys = world_keys_[local].span();
    nk::tensor_span<modality_t, 2> const world_modalities = world_modalities_[local].span();
    if (window_.scalars != 0) {
        batch_windows_t_ windows;
        windows.first_window = multimem_->window_bytes(0, window_).data();
        windows.member_stride = multimem_->member(0).replica_stride_words * sizeof(util::u32_t);
        windows.layout = block_layout;
        windows.members = static_cast<util::u32_t>(multimem_->member_count());
        windows.count = windows.members * domains_;
        return mix_(windows, bag_cells_[local].span(), bag_first_[local].span(), loaded[local].dropped.view(), mixed,
                    world_lengths, world_sources, world_keys, world_modalities, gpu_index_in_colocated_domain,
                    data_epoch, seed_, shape_, stream);
    }
    return mix_(sources, bag_cells_[local].span(), bag_first_[local].span(), loaded[local].dropped.view(), mixed,
                world_lengths, world_sources, world_keys, world_modalities, gpu_index_in_colocated_domain, data_epoch,
                seed_, shape_, stream);
}

util::expected_t multimodal_batch_mixer_t::operator()(util::data_epoch_t data_epoch,
                                                      std::span<multimodal_batch_on_gpu_t const> loaded,
                                                      std::span<multimodal_batch_on_gpu_t> mixed,
                                                      util::cuda_executor_t& streams) noexcept {
    std::size_t const members = world_sources_.size();
    if (streams.size() != members || mixed.size() != members)
        return util::expected_t::fail(util::status_code_t::invalid_argument_k,
                                      "every member needs its stream and mixed batch ({} members)", members);
    for (std::size_t local = 0; local != members; ++local)
        if (util::expected_t staged = (*this)(local, data_epoch, loaded, mixed[local], streams.stream(local)); !staged)
            return staged;
    return {};
}
