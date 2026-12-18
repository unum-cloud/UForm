/**
 *  @file include/uform/train/datasets.hpp
 *  @author Ash Vardanian
 *  @date October 18, 2026
 *  @brief Real data for a run: @ref unum::uform::train::mixture_t , the weighted datasets a mixture
 *      JSON in @c scripts/mixtures names, and @ref unum::uform::train::dataset_source_t , the batch
 *      source that loads them through the loaders and the mixer.
 *
 *  Linked into the @c uform_base binary alone, since the C library links neither the
 *  loaders nor cuDF.
 *
 *  @section datasets_mixture A mixture is all text or all pairs
 *
 *  A text entry names its document column in @c text ; its shards are Parquet, JSONL, CSV with a
 *  header row, or @c .txt files of one document per line, whose only column is @c 0 . A paired
 *  entry names its anchor text column in @c anchor and its positive in @c positive : another text,
 *  or media also named in @c media , the column's name telling the modality. A paired entry may
 *  name hard negatives in @c negative , and text prefixes in @c anchor_prefix and
 *  @c positive_prefix . Each GPU draws one entry by weight per batch and packs its next
 *  @c batches_per_fill batches in one fill, refilling on its own phase of that period, so the
 *  mixer's world-wide shuffle sees datasets rotate a few GPUs at a time. An entry over Parquet
 *  shards may cap its draws at @c epochs passes over its rows, after which
 *  @ref unum::uform::train::mixture_sampler_t retires it. Pairs route as bags, so one mixture
 *  never mixes them with plain text, whose segments route alone.
 *
 *  A choices entry names its columns in a @c choices object: the text @c state an answer
 *  follows, the legal @c choices bytes, their @c targets probabilities, and the @c group of each
 *  question, which the calibration pass reads and training does not. Its segments route alone,
 *  beside plain text.
 */
#pragma once

#include <span>    // `std::span` — the sampler's view of the entries
#include <variant> // `std::variant` — one loader per entry, of the entry's kind

#include "uform/loaders/choices_loader.cuh" // `choices_loader_parquet_t`
#include "uform/loaders/direct_storage.hpp" // `gpu_direct_storage_session_t`
#include "uform/loaders/paired_loader.cuh"  // `paired_loader_parquet_t`, `nvjpeg_session_t`, `nvdec_session_t`
#include "uform/loaders/tokens_loader.cuh"  // the Parquet, JSONL and CSV tokens loaders
#include "uform/train/trainer.hpp"          // `batch_source_t`, `trainer_t`

namespace unum::uform::train {
using encoder::modality_t;
using encoder::multimodal_batch_mixer_t;
using encoder::multimodal_batch_on_gpu_t;
using encoder::multimodal_batch_shape_t;
using encoder::segment_role_t;

/** One dataset of a mixture, as its JSON entry names it. */
struct mixture_entry_t {

    /** The dataset's name. */
    sz::string_t name {};

    /** The shard paths or glob; a relative one resolves against the working directory,
     *  the repository root. */
    sz::string_t glob {};

    /** The share of the draws this entry takes, relative to the other entries. */
    f64_t weight = 0.0;

    /** The most passes over the entry's rows a run draws before the entry retires; zero, the key
     *  absent, for no cap. */
    std::size_t epochs = 0;

    /** A text entry's document column; empty for a pair or a choice. */
    sz::string_t text {};

    /** A choices entry's state, choices, targets and group columns; empty for any other entry. */
    sz::string_t state {}, choices {}, targets {}, group {};

    /** A pair's caption column, its positive column and the media column among them. */
    sz::string_t anchor {}, positive {}, media {};

    /** A pair's hard-negative column. */
    sz::string_t negative {};

    /** The bytes every anchor starts with, and every positive and negative text. */
    sz::string_t anchor_prefix {}, positive_prefix {};

    /** The late-interaction side of each role, from the @c query key: @c "anchor" , @c "positives"
     *  or @c "both" queries and the bag's other roles are documents; none without the key. */
    loaders::role_sides_t sides {};

    /** The modality of @c media , told by its name; @c text_k for a text entry or a text pair. */
    modality_t modality = modality_t::text_k;
};

/** A weighted list of datasets, one mixture JSON in @c scripts/mixtures . */
struct mixture_t {

    /** The mixture's name. */
    sz::string_t name {};

    /** The datasets in file order. */
    st::basic_vector<mixture_entry_t> datasets {};

    /**
     *  @brief Parse the mixture JSON at @p path .
     *
     *  @par Statuses:
     *  - @c status_code_t::invalid_argument_k Malformed JSON, an unknown key, a missing field, or a
     *    media column whose name tells no modality.
     */
    [[nodiscard]] static expected<mixture_t> read(sz::string_view_t path) noexcept;

    /** Whether any entry's media are of @p modality . */
    [[nodiscard]] bool names(modality_t modality) const noexcept;

    /** Whether any entry is a choices entry. */
    [[nodiscard]] bool chooses() const noexcept;

    /** Whether the entries are pairs, which a mixture never mixes with plain text. */
    [[nodiscard]] bool pairs() const noexcept;

    /** @p shape with the slice of every media modality the entries name lit at the mixture
     *  geometry: RGBA images in 16-pixel patches, RGB video in 2-frame tubes of 16 pixels spread
     *  over each clip, and 256-sample audio frames at 16 kHz, and with room for every byte value
     *  as a choice when an entry chooses. */
    [[nodiscard]] multimodal_batch_shape_t shape(multimodal_batch_shape_t shape) const noexcept;
};

/**
 *  @brief The entry draw of a mixture, keyed by the run seed, the data epoch and the drawing GPU's
 *      world coordinate, which retires an entry once the run has drawn its @c epochs passes.
 *
 *  An entry's weight is its share of the pairs, so a batch draws an entry by its weight over the
 *  pairs one of its batches holds. A retired entry's weight spreads over its modality's live
 *  entries, so the modality shares hold; a modality with none left spreads over every live entry,
 *  and with none at all the draw falls back to the mixture's weights. Retirement follows from the
 *  keyed draws alone, counting the pairs each batch draws rather than those it admits: before a
 *  draw, the sampler replays every world GPU's fills from data epoch 0, a GPU refilling at epoch 0
 *  and wherever its phase wraps the fill period, so all GPUs and a resumed run agree on the live
 *  entries at every fill.
 */
struct mixture_sampler_t {

    /**
     *  @brief Size the counters for @p entries , whose shards hold @p rows rows each and whose
     *      batches draw @p batch_pairs pairs each, for @p world_gpus GPUs packing
     *      @p batches_per_fill batches per fill. The @p entries must outlive the sampler.
     *
     *  @par Statuses:
     *  - @c status_code_t::invalid_argument_k An entry caps passes over shards that count no rows.
     */
    [[nodiscard]] static expected<mixture_sampler_t> make(std::span<mixture_entry_t const> entries,
                                                          std::span<std::size_t const> rows,
                                                          std::span<std::size_t const> batch_pairs,
                                                          std::size_t world_gpus,
                                                          std::size_t batches_per_fill) noexcept;

    /** The entry batch @p batch of world GPU @p gpu_index 's fill draws at @p data_epoch over the
     *  entries live after the world's fills before it, printing each retirement through @p report
     *  unless null; the epochs of successive calls never decrease. */
    [[nodiscard]] std::size_t draw(u64_t seed, data_epoch_t data_epoch, u32_t gpu_index, u32_t batch,
                                   void (*report)(sz::string_view_t) noexcept) noexcept;

  private:

    /** Whether @p entry is uncapped or has passes left. */
    [[nodiscard]] bool live_(std::size_t entry) const noexcept;

    /** The entry batch @p batch of world GPU @p gpu_index draws at @p epoch over
     *  @c weight_prefix_ . */
    [[nodiscard]] std::size_t search_(u64_t seed, u32_t epoch, u32_t gpu_index, u32_t batch) const noexcept;

    /** Rebuild @c weight_prefix_ over the live entries after a retirement at @p epoch , or over
     *  the mixture's weights once none is live, noting that through @p report unless null. */
    void reweigh_(u32_t epoch, void (*report)(sz::string_view_t) noexcept) noexcept;

    /** The entries the weights, modalities and caps come from. */
    std::span<mixture_entry_t const> entries_ {};

    /** @b [entries] each entry's rows, the pairs or documents one batch draws from it, and those
     *  the replay counted. */
    st::basic_vector<std::size_t> rows_ {}, batch_pairs_ {}, drawn_pairs_ {};

    /** @b [entries+1] cumulative live weights per batch pair, the draw's search table. */
    st::basic_vector<f64_t> weight_prefix_ {};

    /** The world's GPUs and the batches each fill packs, which set every GPU's refill phase. */
    std::size_t world_gpus_ = 0, batches_per_fill_ = 0;

    /** The data epochs whose fills the replay counted. */
    u32_t replayed_epochs_ = 0;
};

/**
 *  @brief The datasets of a mixture, loaded per GPU and routed across the mesh by the mixer, with
 *      the relations of every pair under a contrastive objective.
 *
 *  Owns one loader per entry, the nvJPEG and NVDEC sessions of every GPU its media need, the loaded
 *  batches, the mixer and the host scratch the relations are built in. The composition root owns
 *  the storage session and the decode pool, and frees them after the source.
 */
struct dataset_source_t {

    /** Make one loader per entry of @p mixture over @p storage , its media decoding on @p pool ,
     *  before the trainer, and charge @p config with the device bytes their reservoirs can take
     *  outside the arena when one fill packs @p batches_per_fill batches. Past one of @p ranks ,
     *  the GPUs split one pool of rows by stride, as held-out sources do, so that no GPU scores a
     *  row another one scored. */
    [[nodiscard]] static expected_t open(dataset_source_t& placed, trainer_config_t& config,
                                         loaders::gpu_direct_storage_session_t& storage, mixture_t mixture,
                                         fu_pool_t pool, std::size_t batches_per_fill, std::size_t ranks) noexcept;

    /** Make the loaded batches, the decoder sessions and the mixer of an @ref open source from
     *  @p trainer 's arenas, packing @p batches_per_fill batches per GPU per fill. */
    [[nodiscard]] static expected_t make(dataset_source_t& placed, trainer_t& trainer,
                                         std::size_t batches_per_fill) noexcept;

    /** Take every GPU's batch of this step, refilling a GPU whose period starts here; the mixer
     *  then routes them into the replicas. */
    [[nodiscard]] expected_t fill(trainer_t& trainer, data_epoch_t data_epoch, step_report_t& report) noexcept;

  private:

    /** GPU @p member draws an entry by weight for each of its @c batches_per_fill batches, keyed by
     *  the run seed, @p data_epoch , its world coordinate and the batch, and packs the batches of
     *  one entry from one read of it. */
    [[nodiscard]] expected_t fill_member_(trainer_t& trainer, std::size_t member, data_epoch_t data_epoch) noexcept;

    /** GPU @p member packs @p batches from one read of @p entry . */
    [[nodiscard]] expected_t fill_entry_(trainer_t& trainer, std::size_t member, std::size_t entry,
                                         std::span<multimodal_batch_on_gpu_t> batches,
                                         data_epoch_t data_epoch) noexcept;

    /** Rebuild every replica's relations over the world's vertices, PAD read off the mixer's world
     *  lengths: the segments of a bag attract each other, and text alone keeps self-edges. */
    [[nodiscard]] expected_t relate_(trainer_t& trainer) noexcept;

    using loader_t =
        std::variant<loaders::tokens_loader_parquet_t, loaders::tokens_loader_jsonl_t, loaders::tokens_loader_csv_t,
                     loaders::paired_loader_parquet_t, loaders::choices_loader_parquet_t>;

    /** The entries the loaders and their columns come from. */
    mixture_t mixture_ {};

    /** One loader per entry, in entry order. */
    st::basic_vector<loader_t> loaders_ {};

    /** The entry draw over the entries live under their @c epochs caps. */
    mixture_sampler_t sampler_ {};

    /** Every GPU's decoder sessions, present when an entry's media need them. */
    per_gpu_array<loaders::nvjpeg_session_t> jpeg_ {};
    per_gpu_array<loaders::nvdec_session_t> nvdec_ {};

    /** Every GPU's @c batches_per_fill filled batches, one read per entry they drew. */
    per_gpu_array<st::basic_vector<multimodal_batch_on_gpu_t>> filled_ {};

    /** Every GPU's batch of this step, swapped in from @c filled_ or @c mixed_ for the mixer and
     *  out after. */
    per_gpu_array<multimodal_batch_on_gpu_t> loaded_ {};

    /** Every GPU's step batch mixed from all its filled ones, its @b [segments] routes, its
     *  @b [batches_per_fill,max_bags] bag tables, whether its last fill drew several entries, and
     *  that fill's data epoch; empty for one batch per fill. */
    per_gpu_array<multimodal_batch_on_gpu_t> mixed_ {};
    per_gpu_array<u32r1_tensor_arena_t> routes_ {};
    per_gpu_array<u32r2_tensor_arena_t> bag_cells_ {}, bag_first_ {};
    per_gpu_array<bool> mixes_ {};
    per_gpu_array<data_epoch_t> fill_epochs_ {};

    /** The shape of every filled batch, whose bag budget a fill's mix spans. */
    multimodal_batch_shape_t shape_ {};

    /** Every GPU's phase in the fill period, its world coordinate's share of it, so the GPUs refill
     *  on different steps. */
    per_gpu_array<std::size_t> phases_ {};

    /** The steps this source served since @ref make , counting the period even for a held-out
     *  source called at sparse epochs; the first refills every GPU. */
    std::size_t served_steps_ = 0;

    /** The GPUs whose paired draws split one pool by stride: all of them for a held-out source. */
    std::size_t ranks_ = 1;
    multimodal_batch_mixer_t mixer_ {};

    /** @b [gpus,segments] every mixed segment's bag, length, role and modality across this
     *  process's GPUs, landed for the relations, and the temperature group each row takes. */
    u32r2_tensor_pinned_t bags_ {}, lengths_ {};
    nk::tensor<segment_role_t, pinned_alloc<segment_role_t>, 2> roles_ {};
    nk::tensor<modality_t, pinned_alloc<modality_t>, 2> modalities_ {};
    nk::tensor<temperature_group_t, pinned_alloc<temperature_group_t>, 2> groups_ {};

    /** @b [segments] the temperature group of every bag tag, the relations' host scratch. */
    st::basic_vector<temperature_group_t> bag_groups_ {};

    /** One GPU's attract, repel and ignore sets. */
    contrastive_edges_pinned_t edges_ {};
};

} // namespace unum::uform::train
