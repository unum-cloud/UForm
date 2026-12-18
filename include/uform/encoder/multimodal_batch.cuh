/**
 *  @file include/uform/encoder/multimodal_batch.cuh
 *  @author Ash Vardanian
 *  @date July 3, 2026
 *  @brief The NVIDIA half of the multimodal batch: its device and pinned residencies, the
 *      coordinate fill, and the mixer that shuffles batches across GPUs.
 *
 *  The batch contract itself — shapes, the allocator-parameterized
 *  @ref unum::uform::encoder::multimodal_batch , and its views — lives in @c multimodal_batch.hpp
 *  and compiles without CUDA. See its file comment for the layout and the flow.
 */
#pragma once

#include <cstddef> // `std::size_t`

#include <span> // `std::span` — the mixer's views of the per-GPU tables the composition root owns

#include "uform/utilities/vram_nvidia_memory.hpp"     // `gpu_arena_alloc_t`, `pinned_alloc_t`
#include "uform/utilities/infiniband_collectives.cuh" // `colocated_domain_t` — the cross-host_domain queues
#include "uform/utilities/multimem_collectives.cuh"   // `multimem_domain_t` — the barrier the exchange brackets
#include "uform/encoder/multimodal_batch.hpp"         // the shape, the batch template, the views, `modality_t`
#include "uform/utilities/vram_nvidia_schedule.cuh"   // `executor_stream_t` — the mixer's enqueue surface

namespace unum::uform::encoder {
using namespace unum::uform::utilities;

/** The device-resident batch the towers read and the mixer routes. */
using multimodal_batch_on_gpu_t = multimodal_batch<gpu_arena_alloc_t>;

/** The pinned-host batch a host packer writes before one @c copy_from to the device twin. */
using multimodal_batch_on_cpu_t = multimodal_batch<pinned_alloc_t>;

/**
 *  @brief Write every live segment's coordinate @c (t,h,w) into @p coords @b [tokens,3] , one
 *      CTA per segment, dispatching on @p segment_modality and reading the matching
 *      per-modality shape tensor.
 *
 *  It is one segment walk over every modality: a segment reads its @b (offset,length) , then
 *  threads stripe @c [0,length) writing @c coords[offset+k] as @c text_k / @c audio_k → (k,0,0)
 *  (both 1-D sequences — audio frames walk the same position axis as tokens, and read no shape
 *  descriptor); @c image_k → (0,k/patch_cols,k%patch_cols) with @c patch_cols=image_shapes[s,1] ;
 *  @c video_k → <tt>(k/gpf · tube_frames,(k%gpf)/pc,(k%gpf)%pc)</tt> with @b (tg,pr,pc) read from
 *  @c video_shapes[s] and <tt>gpf = pr · pc</tt> , so the temporal coordinate counts the segment's
 *  sampled frames in order. PAD segments ( @c length==0 ) write nothing, so the caller must
 *  pre-zero @p coords .
 *
 *  @param[in] segment_offsets Each segment's first token.
 *  @param[in] segment_lengths Each segment's live token count, 0 for PAD.
 *  @param[in] segment_modality Each segment's modality.
 *  @param[in] image_shapes The shape descriptor of each image segment.
 *  @param[in] video_shapes The shape descriptor of each video segment.
 *  @param[in] tube_frames The video tube depth — the batch's fixed value.
 *  @param[in,out] coords The coordinates to write, which the caller has pre-zeroed.
 *  @param[in,out] stream The stream the kernel is enqueued on.
 */
[[nodiscard]] expected_t fill_coords(u32r1_view_t segment_offsets, u32r1_view_t segment_lengths,
                                     modality_view_t segment_modality, image_shape_view_t image_shapes,
                                     video_shape_view_t video_shapes, u32_t tube_frames, i16r2_span_t coords,
                                     executor_stream_t& stream) noexcept;

/** Mark every segment of @p batch as making no choice, @c byte_pad_k across its choice rows and
 *  zero targets, for a source that names none; a batch without choice columns stays as it is. */
[[nodiscard]] expected_t pad_choices(multimodal_batch_on_gpu_t& batch, executor_stream_t& stream) noexcept;

/**
 *  @brief Route bags of one GPU's @p filled batches into @p mixed , destination @p destination of
 *      the mixer's keyed bijection over all their bags, so a call per destination trains each bag
 *      once and every mixed batch draws from every filled one.
 *  @param[in] filled The batches one fill packed, at most @ref max_gpus_per_host_k .
 *  @param[in] destination Which of the @c filled.size() destinations @p mixed is.
 *  @param[in] shape The batches' shape, whose bag budget the bijection spans.
 *  @param[in] data_epoch The fill's data epoch the bijection folds with @p seed .
 *  @param[in] seed The run's routing seed.
 *  @param[out] routes @b [max_segments_per_gpu] scratch of each mixed segment's source.
 *  @param[out] bag_cells At least @b [filled.size(),max_bags_per_gpu] scratch of every filled
 *      bag's cells, which the routing shares out.
 *  @param[out] bag_first Scratch shaped as @p bag_cells of every filled bag's first segment.
 *  @param[out] mixed The destination batch, distinct storage from every @p filled .
 *  @param[in] stream The GPU's stream.
 */
[[nodiscard]] expected_t mix_batches(std::span<multimodal_batch_on_gpu_t const> filled, std::size_t destination,
                                     multimodal_batch_shape_t const& shape, data_epoch_t data_epoch, u64_t seed,
                                     u32r1_span_t routes, u32r2_span_t bag_cells, u32r2_span_t bag_first,
                                     multimodal_batch_on_gpu_t& mixed, executor_stream_t& stream) noexcept;

/**
 *  @brief Shuffles the loaded batches between the GPUs of one multimem_domain — and, once wired,
 *      across the colocated_domain via InfiniBand — so every step trains on a fresh cross-GPU mix.
 *      Uses the single @c multimem_domain_t and @c colocated_domain_t the composition root owns.
 *
 *  A mix reads every member's @b loaded batch and writes each member's @b mixed batch — two
 *  distinct per-GPU instances, so no barrier separates reads from overwrites within one mix.
 *  Routing is a keyed bijection every member derives identically in-kernel (an implementation
 *  detail of the translation unit), so it needs no exchange; the multimem_domain's barrier brackets
 *  the exchange, and the ordering contract's cross-consumer sequence starts here. Runs eagerly,
 *  outside any captured graph, in the same phase as the loader fills.
 */
struct multimodal_batch_mixer_t {

    /** How many Float32 payload scalars @ref make will @c reserve from the multimem_domain over
     *  @p mesh — zero when one process holds the whole world and reads every loaded batch in place;
     *  otherwise one packed batch per multimem_domain in every member's window. */
    [[nodiscard]] static std::size_t payload_scalars_needed(multimodal_batch_shape_t const& shape,
                                                            mesh_shape_t const& mesh) noexcept;

    /**
     *  @brief Validate the world, bake the routing key, and — when no process holds the whole world — reserve
     *      the window every member packs its batch into, plus one @c infiniband_all_gather buffer per local
     *      member when the world spans several multimem_domains.
     *
     *  A process holding the whole world reads its loaded batches in place, peer addresses
     *  travelling as kernel arguments bounded by @ref max_gpus_per_host_k . Otherwise world GPU
     *  @c (domain,member) is read from that member's window, block @c domain , resolved
     *  arithmetically, so the world is unbounded. Every arena must be visible to every local member
     *  (validated, never granted here).
     *
     *  @param[in,out] multimem The multimem domain this process's members belong to.
     *  @param[in,out] colocated The domain the world's colocated members share.
     *  @param[in] arenas One per member this process drives,
     *      @c [multimem.member_offset(),+arenas.size()) .
     *  @param[in] shape The batch shape every member loads.
     *  @param[in] seed The seed the routing key is baked from.
     *  @param[in] streams Each local member's stream — the all-gather wiring seeds its
     *      round scalar there.
     *  @param[in] timeout_seconds The coordinate-exchange deadline handed to
     *      each all-gather wiring.
     */
    [[nodiscard]] static expected<multimodal_batch_mixer_t> make(
        multimem_domain_t& multimem, colocated_domain_t& colocated, std::span<gpu_arena_t> arenas,
        multimodal_batch_shape_t shape, u64_t seed, cuda_executor_t& streams,
        f64_t timeout_seconds = peer_timeout_seconds_k) noexcept;

    /**
     *  @brief Local member @p local 's slice of one mix — pure enqueue onto @p stream : gather its
     *      incoming segments from every world GPU's loaded batch into its own @p mixed batch.
     *
     *  Every member barriers (its own self-advancing round) before its peer reads, and members are
     *  enqueued in order @c 0..members-1 within a step. Packed windows and gather payloads are
     *  reused by the next mix, which the step's later domain barriers order after this mix's reads.
     *
     *  @param[in] local This GPU's index among the process's members — domain member
     *      @c multimem.member_offset()+local , world GPU
     *      @c first_gpu_index_in_colocated_domain_+that .
     *  @param[in] data_epoch The keyed-draw counter the routing bijection folds with
     *      the run's seed.
     *  @param[in] loaded Every local member's freshly loaded batch, in local order.
     *  @param[out] mixed This member's destination batch — distinct storage from every @p loaded .
     *  @param[in] stream This member's stream; the caller holds no context around the call.
     */
    [[nodiscard]] expected_t operator()(std::size_t local, data_epoch_t data_epoch,
                                        std::span<multimodal_batch_on_gpu_t const> loaded,
                                        multimodal_batch_on_gpu_t& mixed, executor_stream_t& stream) noexcept;

    /** The eager convenience: every member's slice in order over the per-GPU streams. */
    [[nodiscard]] expected_t operator()(data_epoch_t data_epoch, std::span<multimodal_batch_on_gpu_t const> loaded,
                                        std::span<multimodal_batch_on_gpu_t> mixed, cuda_executor_t& streams) noexcept;

    /** Local member @p local 's @b [world_gpus,max_segments_per_gpu] mixed lengths of every world
     *  GPU's last mix, zero for a PAD segment; flattened, the global vertex indexes them as the
     *  contrastive relations read them. */
    [[nodiscard]] u32r2_view_t world_lengths(std::size_t local) const noexcept { return world_lengths_[local].view(); }

    /** Local member @p local 's @b [world_gpus,max_segments_per_gpu] world sources of every world
     *  GPU's last mix, each @c source_gpu · max_segments_per_gpu+source_segment , @c ~0u for PAD. */
    [[nodiscard]] u32r2_view_t world_sources(std::size_t local) const noexcept { return world_sources_[local].view(); }

    /** Local member @p local 's @b [world_gpus,max_segments_per_gpu] keys of every world GPU's last
     *  mix, read from each segment's source and zero for PAD; flattened, the global vertex indexes
     *  them as the contrastive relations read them. */
    [[nodiscard]] u64r2_view_t world_keys(std::size_t local) const noexcept { return world_keys_[local].view(); }

    /** Local member @p local 's @b [world_gpus,max_segments_per_gpu] modalities of every world
     *  GPU's last mix, indexed like @ref world_keys and read from each segment's source, with text
     *  standing in for PAD. */
    [[nodiscard]] nk::tensor_view<modality_t, 2> world_modalities(std::size_t local) const noexcept {
        return world_modalities_[local].view();
    }

  private:

    /** The multimem_domain @c main owns, which outlives the mixer; its barrier brackets every
     *  mix. */
    multimem_domain_t* multimem_ = nullptr;

    /** The run's routing seed; combined with the per-call data epoch inside
     *  the routing bijection. */
    u64_t seed_ = 0;

    /** The baked batch capacities every route and repack cursor is bounded by. */
    multimodal_batch_shape_t shape_ {};

    /** Every member's packed batch per multimem_domain, domain-major — empty when this process
     *  holds the whole world and reads the loaded batches in place. */
    multimem_window_t window_ {};

    /** One cross-domain full-batch all-gather per local member, pairing same-index members of every
     *  domain — empty on a single-multimem_domain world. */
    per_gpu_array<infiniband_all_gather<b8_t>> gather_buffers_ {};

    /** Per-member @b [world_gpus,max_segments_per_gpu] routing tables of every world GPU's mix,
     *  which each member derives alone from the same loaded batches. The geometry pass records the
     *  member's own slice of the sources and the gather pass reads it back, since variable-degree
     *  bags make a destination's source un-derivable per segment. On the member's own arena; never
     *  exchanged, never part of a batch. */
    per_gpu_array<u32r2_tensor_arena_t> world_lengths_ {}, world_sources_ {};

    /** Per-member @b [world_gpus,max_bags_per_gpu] cells and first segment of every source bag,
     *  which the routing shares out by cells. */
    per_gpu_array<u32r2_tensor_arena_t> bag_cells_ {}, bag_first_ {};

    /** Per-member @b [world_gpus,max_segments_per_gpu] keys and modalities of every world GPU's
     *  mix, read through the sources once the world pass completes them. */
    per_gpu_array<u64r2_tensor_arena_t> world_keys_ {};
    per_gpu_array<nk::tensor<modality_t, gpu_arena_alloc<modality_t>, 2>> world_modalities_ {};

    /** How many multimem_domains the world spans; 1 is the single-NVLink-domain fast path. */
    u32_t domains_ = 1;

    /** This process's multimem_domain index — the block its members pack their own batch into. */
    u32_t multimem_domain_index_ = 0;

    /** This multimem_domain's first member's world coordinate (the mesh's inverse mapping) — member
     *  @c m 's routing destination is @c first+m , so the domains claim disjoint destination ranges
     *  in the @c members · domains world. */
    u32_t first_gpu_index_in_colocated_domain_ = 0;
};

} // namespace unum::uform::encoder
