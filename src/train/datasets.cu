/**
 *  @file src/train/datasets.cu
 *  @author Ash Vardanian
 *  @date October 18, 2026
 *  @brief The mixture reader and the dataset source declared in @c uform/train/datasets.hpp .
 */
#include <cmath> // `std::ceil` — the reservoir's per-row term at the mixture's density

#include <algorithm> // `std::upper_bound`, `std::any_of`, `std::sort`, `std::fill_n`
#include <utility>   // `std::swap` — a step's batches into the mixer's table and back

#include <cuda.h> // `cuStreamSynchronize`

#include <yyjson.h> // the mixture JSON — exceptions-free C

#include <stringzilla/compare.hpp> // `sz::ends_with`
#include <stringzilla/find.hpp>    // `sz::contains`
#include <stringzilla/hash.hpp>    // `sz::hash`, an entry name folded into its seed

#include "uform/train/datasets.hpp"

namespace ue = unum::uform::encoder;
using ue::audio_batch_shape_t;
using ue::byte_pad_k;
using ue::image_batch_shape_t;
using ue::late_interaction_side_t;
using ue::modality_t;
using ue::multimodal_batch_mixer_t;
using ue::multimodal_batch_on_gpu_t;
using ue::multimodal_batch_shape_t;
using ue::pad_choices;
using ue::segment_role_t;
using ue::video_batch_shape_t;
namespace util = unum::uform::utilities;
using namespace unum::uform::loaders;
using namespace unum::uform::train;

/** The media column names each modality goes by: the Hugging Face feature names and the WebDataset
 *  extensions. */
[[nodiscard]] static modality_t modality_of_(sz::string_view_t column) noexcept {
    for (char const* name : {"image", "jpg", "jpeg", "png", "webp"})
        if (column == name) return modality_t::image_k;
    for (char const* name : {"video", "mp4", "webm"})
        if (column == name) return modality_t::video_k;
    for (char const* name : {"audio", "wav", "flac", "mp3"})
        if (column == name) return modality_t::audio_k;
    return modality_t::text_k;
}

/** Copy the string @p value into @p into , or fail naming @p key . */
[[nodiscard]] static util::expected_t read_string_(yyjson_val* value, char const* key, sz::string_t& into) noexcept {
    if (!yyjson_is_str(value))
        return util::expected_t::fail(util::status_code_t::invalid_argument_k, "\"{}\" is not a string", key);
    if (sz::failed(into.assign(sz::string_view_t {yyjson_get_str(value), yyjson_get_len(value)})))
        return util::expected_t::fail(util::status_code_t::out_of_memory_k, "\"{}\" staging failed", key);
    return {};
}

/** Read a @c query key into @p sides : the named role queries; the bag's others are documents. */
[[nodiscard]] static util::expected_t read_query_sides_(yyjson_val* value, role_sides_t& sides) noexcept {
    if (!yyjson_is_str(value))
        return util::expected_t::fail(util::status_code_t::invalid_argument_k, "\"query\" is not a string");
    sz::string_view_t const query {yyjson_get_str(value), yyjson_get_len(value)};
    using side_t = late_interaction_side_t;
    if (query == "anchor") sides = {side_t::query_k, side_t::document_k, side_t::document_k};
    else if (query == "positives") sides = {side_t::document_k, side_t::query_k, side_t::document_k};
    else if (query == "both") sides = {side_t::query_and_document_k, side_t::query_and_document_k, side_t::document_k};
    else
        return util::expected_t::fail(util::status_code_t::invalid_argument_k,
                                      "\"query\" is {}, not anchor, positives or both", query);
    return {};
}

/** Read a @c choices object into @p entry 's state, choices, targets and group columns. */
[[nodiscard]] static util::expected_t read_choices_(yyjson_val* object, mixture_entry_t& entry) noexcept {
    if (!yyjson_is_obj(object))
        return util::expected_t::fail(util::status_code_t::invalid_argument_k, "\"choices\" is not an object");
    std::size_t index = 0, count = 0;
    yyjson_val *key = nullptr, *value = nullptr;
    yyjson_obj_foreach(object, index, count, key, value) {
        sz::string_view_t const name {yyjson_get_str(key), yyjson_get_len(key)};
        util::expected_t read;
        if (name == "state") read = read_string_(value, "state", entry.state);
        else if (name == "choices") read = read_string_(value, "choices", entry.choices);
        else if (name == "targets") read = read_string_(value, "targets", entry.targets);
        else if (name == "group") read = read_string_(value, "group", entry.group);
        else return util::expected_t::fail(util::status_code_t::invalid_argument_k, "unknown choices key \"{}\"", name);
        if (!read) return read;
    }
    if (entry.state.empty() || entry.choices.empty() || entry.targets.empty())
        return util::expected_t::fail(util::status_code_t::invalid_argument_k,
                                      "\"choices\" needs \"state\", \"choices\" and \"targets\"");
    return {};
}

/** Parse one entry of the @c datasets array into @p entry . */
[[nodiscard]] static util::expected_t read_entry_(yyjson_val* object, mixture_entry_t& entry) noexcept {
    if (!yyjson_is_obj(object))
        return util::expected_t::fail(util::status_code_t::invalid_argument_k, "A dataset is not an object");
    std::size_t index = 0, count = 0;
    yyjson_val *key = nullptr, *value = nullptr;
    yyjson_obj_foreach(object, index, count, key, value) {
        sz::string_view_t const name {yyjson_get_str(key), yyjson_get_len(key)};
        util::expected_t read;
        if (name == "name") read = read_string_(value, "name", entry.name);
        else if (name == "glob") read = read_string_(value, "glob", entry.glob);
        else if (name == "text") read = read_string_(value, "text", entry.text);
        else if (name == "anchor") read = read_string_(value, "anchor", entry.anchor);
        else if (name == "positive") read = read_string_(value, "positive", entry.positive);
        else if (name == "media") read = read_string_(value, "media", entry.media);
        else if (name == "negative") read = read_string_(value, "negative", entry.negative);
        else if (name == "anchor_prefix") read = read_string_(value, "anchor_prefix", entry.anchor_prefix);
        else if (name == "positive_prefix") read = read_string_(value, "positive_prefix", entry.positive_prefix);
        else if (name == "query") read = read_query_sides_(value, entry.sides);
        else if (name == "choices") read = read_choices_(value, entry);
        else if (name == "weight") {
            if (!yyjson_is_num(value))
                return util::expected_t::fail(util::status_code_t::invalid_argument_k, "\"weight\" is not a number");
            entry.weight = yyjson_get_num(value);
        }
        else if (name == "epochs") {
            if (!yyjson_is_uint(value) || yyjson_get_uint(value) == 0)
                return util::expected_t::fail(util::status_code_t::invalid_argument_k,
                                              "\"epochs\" is not a positive integer");
            entry.epochs = static_cast<std::size_t>(yyjson_get_uint(value));
        }
        // Read by the acquisition and mining scripts, not by the loaders.
        else if (name != "positives_per_caption" && name != "min_epochs")
            return util::expected_t::fail(util::status_code_t::invalid_argument_k, "unknown key \"{}\"", name);
        if (!read) return read;
    }
    if (entry.name.empty() || entry.glob.empty() || !(entry.weight > 0.0))
        return util::expected_t::fail(util::status_code_t::invalid_argument_k,
                                      "A dataset needs name, glob, positive weight");
    if (!entry.text.empty() + !entry.anchor.empty() + !entry.state.empty() != 1)
        return util::expected_t::fail(util::status_code_t::invalid_argument_k,
                                      "{} needs one of \"text\", \"anchor\" or \"choices\"", entry.name.view());
    if (!entry.anchor.empty() && entry.positive.empty())
        return util::expected_t::fail(util::status_code_t::invalid_argument_k,
                                      "{} pairs its anchor with no \"positive\"", entry.name.view());
    if (entry.media.empty()) return {};
    if (entry.media != entry.positive)
        return util::expected_t::fail(util::status_code_t::invalid_argument_k,
                                      "{} names media {} other than its positive {}", entry.name.view(),
                                      entry.media.view(), entry.positive.view());
    entry.modality = modality_of_(entry.media.view());
    if (entry.modality == modality_t::text_k)
        return util::expected_t::fail(util::status_code_t::invalid_argument_k,
                                      "{} names media {}, which tells no modality", entry.name.view(),
                                      entry.media.view());
    return {};
}

util::expected<mixture_t> mixture_t::read(sz::string_view_t path) noexcept {
    using result_t = util::expected<mixture_t>;
    if (sz::contains(path, '\0'))
        return result_t::fail(util::status_code_t::invalid_argument_k, "The mixture path holds a NUL byte");
    sz::string_t terminated;
    if (sz::failed(terminated.assign(path)))
        return result_t::fail(util::status_code_t::out_of_memory_k, "Path staging failed");
    yyjson_read_err error {};
    yyjson_doc* const document = yyjson_read_file(terminated.c_str(), 0, nullptr, &error);
    if (document == nullptr)
        return result_t::fail(error.code == YYJSON_READ_ERROR_FILE_OPEN ? util::status_code_t::io_k
                                                                        : util::status_code_t::invalid_argument_k,
                              "{}: {} at byte {}", path, error.msg, error.pos);
    mixture_t mixture;
    util::expected_t parsed = [&]() noexcept -> expected_t {
        yyjson_val* const root = yyjson_doc_get_root(document);
        yyjson_val* const name = yyjson_obj_get(root, "mixture");
        yyjson_val* const datasets = yyjson_obj_get(root, "datasets");
        if (!yyjson_is_arr(datasets) || yyjson_arr_size(datasets) == 0)
            return util::expected_t::fail(util::status_code_t::invalid_argument_k, "No \"datasets\" array");
        if (util::expected_t read = read_string_(name, "mixture", mixture.name); !read) return read;
        if (yyjson_obj_size(root) != 2)
            return util::expected_t::fail(util::status_code_t::invalid_argument_k,
                                          "Keys beside \"mixture\" and \"datasets\"");
        std::size_t index = 0, count = 0;
        yyjson_val* object = nullptr;
        yyjson_arr_foreach(datasets, index, count, object) {
            mixture_entry_t entry;
            if (util::expected_t read = read_entry_(object, entry); !read) return read;
            if (st::failed(mixture.datasets.push_back(std::move(entry))))
                return util::expected_t::fail(util::status_code_t::out_of_memory_k, "No room for the dataset table");
        }
        util::u32_t pairs = 0;
        for (mixture_entry_t const& entry : mixture.datasets) pairs += !entry.anchor.empty();
        if (pairs != 0 && pairs != mixture.datasets.size())
            return util::expected_t::fail(util::status_code_t::invalid_argument_k,
                                          "Paired and unpaired datasets cannot mix");
        return {};
    }();
    yyjson_doc_free(document);
    if (!parsed)
        return result_t::fail(util::status_code_t::invalid_argument_k, "{}: {}", path,
                              (parsed.description_.empty() ? sz::string_view_t {util::to_string(parsed.status_)}
                                                           : parsed.description_.view()));
    return result_t {std::move(mixture)};
}

bool mixture_t::names(modality_t modality) const noexcept {
    for (mixture_entry_t const& entry : datasets)
        if (!entry.media.empty() && entry.modality == modality) return true;
    return false;
}

bool mixture_t::chooses() const noexcept {
    for (mixture_entry_t const& entry : datasets)
        if (!entry.state.empty()) return true;
    return false;
}

bool mixture_t::pairs() const noexcept { return !datasets.empty() && !datasets[0].anchor.empty(); }

multimodal_batch_shape_t mixture_t::shape(multimodal_batch_shape_t shape) const noexcept {
    // The paired loader's bag holds an anchor, a positive, and a negative when the entry names one.
    std::span<mixture_entry_t const> const entries = datasets;
    if (!entries.empty() && !entries[0].anchor.empty())
        shape.max_bag_segments = std::any_of(entries.begin(), entries.end(),
                                             [](mixture_entry_t const& entry) { return !entry.negative.empty(); })
                                     ? 3u
                                     : 2u;
    if (names(modality_t::image_k)) shape.image = image_batch_shape_t {16u};
    if (names(modality_t::video_k)) shape.video = video_batch_shape_t {16u, 3u, 2u};
    if (names(modality_t::audio_k)) shape.audio = audio_batch_shape_t {320u, 16000u};
    // A choice offers distinct bytes, so a segment holds at most every byte value once.
    if (chooses()) shape.max_choices_per_segment = byte_pad_k;
    return shape;
}

util::expected<mixture_sampler_t> mixture_sampler_t::make(std::span<mixture_entry_t const> entries,
                                                          std::span<std::size_t const> rows,
                                                          std::span<std::size_t const> batch_pairs,
                                                          std::size_t world_gpus,
                                                          std::size_t batches_per_fill) noexcept {
    using result_t = util::expected<mixture_sampler_t>;
    mixture_sampler_t sampler;
    sampler.entries_ = entries;
    sampler.world_gpus_ = world_gpus, sampler.batches_per_fill_ = batches_per_fill;
    if (st::failed(sampler.weight_prefix_.push_back(0.0)))
        return result_t::fail(util::status_code_t::out_of_memory_k, "No room for the weight table");
    for (std::size_t entry = 0; entry != entries.size(); ++entry) {
        mixture_entry_t const& dataset = entries[entry];
        if (dataset.epochs != 0 && rows[entry] == 0)
            return result_t::fail(util::status_code_t::invalid_argument_k,
                                  "{} caps its epochs, but only Parquet footers count rows", dataset.name.view());
        if (st::failed(sampler.rows_.push_back(std::size_t {rows[entry]})) ||
            st::failed(sampler.batch_pairs_.push_back(fu::max_of<std::size_t>(batch_pairs[entry], 1u))) ||
            st::failed(sampler.drawn_pairs_.push_back(std::size_t {0})) ||
            st::failed(sampler.weight_prefix_.push_back(0.0)))
            return result_t::fail(util::status_code_t::out_of_memory_k, "No room for the sampler table");
    }
    sampler.reweigh_(0u, nullptr);
    return result_t {std::move(sampler)};
}

std::size_t mixture_sampler_t::draw(util::u64_t seed, util::data_epoch_t data_epoch, util::u32_t gpu_index,
                                    util::u32_t batch, void (*report)(sz::string_view_t) noexcept) noexcept {
    auto const capped_live = [&]() noexcept {
        for (std::size_t entry = 0; entry != entries_.size(); ++entry)
            if (entries_[entry].epochs != 0 && live_(entry)) return true;
        return false;
    };
    // A retirement changes every later draw, so the replay walks the epochs in order, and stops
    // once no capped entry is left to retire.
    for (; replayed_epochs_ < data_epoch.ordinal && capped_live(); ++replayed_epochs_) {
        bool retired = false;
        for (std::size_t gpu = 0; gpu != world_gpus_; ++gpu) {
            std::size_t const phase = gpu * batches_per_fill_ / world_gpus_;
            if (replayed_epochs_ != 0 && (replayed_epochs_ + phase) % batches_per_fill_ != 0) continue;
            for (util::u32_t filled = 0; filled != batches_per_fill_; ++filled) {
                std::size_t const entry = search_(seed, replayed_epochs_, static_cast<util::u32_t>(gpu), filled);
                bool const was_live = live_(entry);
                drawn_pairs_[entry] += batch_pairs_[entry];
                if (!was_live || live_(entry)) continue;
                retired = true;
                sz::string_t line;
                bool const formatted = report &&
                                       util::format_into(
                                           line, "uform: {} retired at step {} after {} pairs ({} passes over {} rows)",
                                           entries_[entry].name.view(), replayed_epochs_, drawn_pairs_[entry],
                                           entries_[entry].epochs, rows_[entry]);
                if (!formatted) continue;
                report(line.view());
            }
        }
        if (retired) reweigh_(replayed_epochs_, report);
    }
    return search_(seed, data_epoch.ordinal, gpu_index, batch);
}

bool mixture_sampler_t::live_(std::size_t entry) const noexcept {
    std::size_t const epochs = entries_[entry].epochs;
    return epochs == 0 || drawn_pairs_[entry] < epochs * rows_[entry];
}

std::size_t mixture_sampler_t::search_(util::u64_t seed, util::u32_t epoch, util::u32_t gpu_index,
                                       util::u32_t batch) const noexcept {
    constexpr util::splitmix64_hash_t hash {};
    util::f64_t const draw = static_cast<util::f64_t>(hash(seed, epoch, gpu_index, batch) >> 11) * 0x1.0p-53 *
                             weight_prefix_[weight_prefix_.size() - 1];
    return fu::min_of<std::size_t>(
        std::upper_bound(weight_prefix_.begin(), weight_prefix_.end(), draw) - weight_prefix_.begin() - 1,
        entries_.size() - 1);
}

void mixture_sampler_t::reweigh_(util::u32_t epoch, void (*report)(sz::string_view_t) noexcept) noexcept {
    std::size_t const entries = entries_.size();
    // A weight is a share of pairs, and a batch packs an entry's own count of them, so the draw
    // weighs every batch by its weight per pair. A modality with no live entry adds nothing; the
    // draw's scale spreads its share over the rest.
    for (std::size_t entry = 0; entry != entries; ++entry) {
        util::f64_t modality_weight = 0.0, live_weight = 0.0;
        for (std::size_t peer = 0; peer != entries; ++peer)
            if (entries_[peer].modality == entries_[entry].modality)
                modality_weight += entries_[peer].weight, live_weight += live_(peer) ? entries_[peer].weight : 0.0;
        util::f64_t const weight = live_(entry) ? entries_[entry].weight * modality_weight / live_weight : 0.0;
        weight_prefix_[entry + 1] = weight_prefix_[entry] + weight / static_cast<util::f64_t>(batch_pairs_[entry]);
    }
    if (weight_prefix_[entries] > 0.0) return;
    for (std::size_t entry = 0; entry != entries; ++entry)
        weight_prefix_[entry + 1] = weight_prefix_[entry] +
                                    entries_[entry].weight / static_cast<util::f64_t>(batch_pairs_[entry]);
    sz::string_t line;
    if (report &&
        util::format_into(line, "uform: every entry retired at step {}, drawing by the mixture's weights", epoch))
        report(line.view());
}

util::expected_t dataset_source_t::open(dataset_source_t& placed, trainer_config_t& config,
                                        gpu_direct_storage_session_t& session, mixture_t mixture, fu_pool_t pool,
                                        std::size_t batches_per_fill, std::size_t ranks) noexcept {
    multimodal_batch_shape_t const& shape = config.batch;
    placed.mixture_ = std::move(mixture);
    placed.ranks_ = ranks;
    std::span<mixture_entry_t const> const entries = placed.mixture_.datasets;
    bool const pairs = placed.mixture_.pairs();

    auto adopt = [&](auto loader) noexcept -> expected_t {
        if (!loader) return util::expected_t::fail(std::move(loader));
        if (st::failed(placed.loaders_.push_back(std::move(loader.value_))))
            return util::expected_t::fail(util::status_code_t::out_of_memory_k, "No room for the loader table");
        return {};
    };
    for (mixture_entry_t const& entry : entries) {
        sz::string_view_t const glob = entry.glob.view();
        // Entries over the same shards, such as a caption column each, draw different rows.
        util::u64_t const seed = util::splitmix64_hash_t {}(config.seed, sz::hash(entry.name.view()));
        util::expected_t made;
        if (!entry.state.empty() && sz::ends_with(glob, ".parquet"))
            made = adopt(choices_loader_parquet_t::make(
                session, glob, seed, {entry.state.view(), entry.choices.view(), entry.targets.view()}));
        else if (!entry.state.empty())
            made = util::expected_t::fail(util::status_code_t::invalid_argument_k,
                                          "{} holds no Parquet shards of choices", glob);
        else if (!pairs && sz::ends_with(glob, ".parquet"))
            made = adopt(tokens_loader_parquet_t::make(session, glob, seed));
        else if (!pairs && sz::ends_with(glob, ".jsonl"))
            made = adopt(tokens_loader_jsonl_t::make(session, glob, seed));
        else if (!pairs && (sz::ends_with(glob, ".csv") || sz::ends_with(glob, ".txt")))
            made = adopt(tokens_loader_csv_t::make(session, glob, seed));
        else if (!pairs)
            made = util::expected_t::fail(util::status_code_t::invalid_argument_k,
                                          "{} holds no Parquet, JSONL, CSV or text shards", glob);
        else if (entry.modality == modality_t::video_k && config.nvdec_engines == 0)
            made = util::expected_t::fail(util::status_code_t::invalid_argument_k,
                                          "{} holds video: --nvdec-engines names the GPU's NVDEC engine count",
                                          entry.name.view());
        else
            made = adopt(
                paired_loader_parquet_t::make(session, glob, seed, pool,
                                              {entry.anchor.view(), entry.positive.view(), entry.negative.view(),
                                               entry.anchor_prefix.view(), entry.positive_prefix.view(), entry.sides},
                                              entry.modality, shape));
        if (!made)
            return util::expected_t::fail(made.status_, "{}: {}", entry.name.view(),
                                          (made.description_.empty() ? sz::string_view_t {util::to_string(made.status_)}
                                                                     : made.description_.view()));
    }
    reservoir_bound_t reservoir;
    util::f64_t row_bytes = 0.0;
    for (std::size_t index = 0; index != placed.loaders_.size(); ++index) {
        loader_t const& loader = placed.loaders_[index];
        std::visit([&](auto const& typed) noexcept { reservoir.charge(typed.reservoir()); }, loader);
        // An entry's widest row group bounds its items' bytes, a byte of text is a cell, and the
        // densest entry sizes the segment budget: a text entry packs a row with documents, a text
        // pair with its roles' texts, and a media pair as many to a row as `media_cells` places.
        std::size_t const item_cells = std::visit(
            [](auto const& typed) noexcept { return typed.reservoir().row_bytes / reservoir_bound_t::copies_k; },
            loader);
        util::f64_t const columns = static_cast<util::f64_t>(shape.max_columns_per_row);
        util::f64_t density = 1.0, roles = 1.0;
        if (auto const* paired = std::get_if<paired_loader_parquet_t>(&loader)) {
            roles = static_cast<util::f64_t>(paired->bag_segments());
            density = roles * paired->pairs_per_row(shape.max_columns_per_row);
            config.batch.max_bag_segments = fu::max_of(config.batch.max_bag_segments,
                                                       static_cast<util::u32_t>(paired->bag_segments()));
        }
        else if ((std::holds_alternative<tokens_loader_parquet_t>(loader) ||
                  std::holds_alternative<choices_loader_parquet_t>(loader)) &&
                 item_cells != 0)
            density = columns / static_cast<util::f64_t>(item_cells);
        config.segments_per_row = fu::max_of(config.segments_per_row, density);
        // A batch reads one entry, so a row costs that entry's rows, a pair or a document each.
        util::f64_t const entry_row_bytes = static_cast<util::f64_t>(
            std::visit([](auto const& typed) noexcept { return typed.reservoir().row_bytes; }, loader));
        row_bytes = fu::max_of(row_bytes, entry_row_bytes * density / roles);
    }
    // One fill pools the rows of every batch it packs and of every rank its draw strides over.
    config.reservoir_fixed_bytes = reservoir.fixed_bytes;
    config.reservoir_row_bytes = static_cast<std::size_t>(
        std::ceil(row_bytes * static_cast<util::f64_t>(batches_per_fill * ranks)));
    return {};
}

util::expected_t dataset_source_t::make(dataset_source_t& placed, trainer_t& trainer,
                                        std::size_t batches_per_fill) noexcept {
    trainer_config_t const& config = trainer.config;
    multimodal_batch_shape_t shape = config.batch;
    std::size_t const gpus = trainer.replicas.size(), segments = shape.max_segments_per_gpu;
    std::span<mixture_entry_t const> const entries = placed.mixture_.datasets;
    // A pair spends two segments and a triplet three, each in one bag, so pairs bound the bags.
    if (!entries.empty() && !entries[0].anchor.empty())
        shape.max_bags_per_gpu = static_cast<util::u32_t>(shape.max_segments_per_gpu / 2u);

    for (std::size_t member = 0; member != gpus; ++member) {
        [[maybe_unused]] util::status_t const gpu_scope = (trainer.streams->stream(member)).bind();
        if (gpu_scope.failed()) return util::expected_t::fail(util::status_code_t::device_k, "Context entry failed");
        st::basic_vector<multimodal_batch_on_gpu_t> filled;
        for (std::size_t batch_index = 0; batch_index != batches_per_fill; ++batch_index) {
            auto [batch, status] = multimodal_batch_on_gpu_t::make(util::gpu_arena_alloc_t {trainer.arenas[member]},
                                                                   shape);
            if (!status) return util::expected_t::fail(std::move(status));
            if (st::failed(filled.push_back(std::move(batch))))
                return util::expected_t::fail(util::status_code_t::out_of_memory_k, "No room for the batch table");
        }
        // Several batches per fill mix into one more, with route scratch and per-batch bag tables.
        multimodal_batch_on_gpu_t mixed;
        util::u32r1_tensor_arena_t routes;
        util::u32r2_tensor_arena_t bag_cells, bag_first;
        if (batches_per_fill > 1) {
            auto [made, status] = multimodal_batch_on_gpu_t::make(util::gpu_arena_alloc_t {trainer.arenas[member]},
                                                                  shape);
            if (!status) return util::expected_t::fail(std::move(status));
            mixed = std::move(made);
            util::gpu_arena_alloc<util::u32_t> const alloc {trainer.arenas[member]};
            std::size_t const bags = shape.max_bags_per_gpu != 0u ? shape.max_bags_per_gpu : 1u;
            if (!util::allocate_uninitialized(routes, {segments}, alloc) ||
                !util::allocate_uninitialized(bag_cells, {batches_per_fill, bags}, alloc) ||
                !util::allocate_uninitialized(bag_first, {batches_per_fill, bags}, alloc))
                return util::expected_t::fail(util::status_code_t::out_of_memory_k, "No room for the mix routes");
        }
        if (placed.mixed_.push_back(std::move(mixed)) != util::status_code_t::success_k ||
            placed.routes_.push_back(std::move(routes)) != util::status_code_t::success_k ||
            placed.bag_cells_.push_back(std::move(bag_cells)) != util::status_code_t::success_k ||
            placed.bag_first_.push_back(std::move(bag_first)) != util::status_code_t::success_k ||
            placed.mixes_.push_back(false) != util::status_code_t::success_k ||
            placed.fill_epochs_.push_back(util::data_epoch_t {}) != util::status_code_t::success_k)
            return util::expected_t::fail(util::status_code_t::out_of_memory_k, "Mix table full");
        if (placed.filled_.push_back(std::move(filled)) != util::status_code_t::success_k ||
            placed.loaded_.push_back(multimodal_batch_on_gpu_t {}) != util::status_code_t::success_k)
            return util::expected_t::fail(util::status_code_t::out_of_memory_k, "Batch table full");
        if (placed.mixture_.names(modality_t::image_k)) {
            auto [jpeg, status] = nvjpeg_session_t::make();
            if (!status) return util::expected_t::fail(std::move(status));
            if (placed.jpeg_.push_back(std::move(jpeg)) != util::status_code_t::success_k)
                return util::expected_t::fail(util::status_code_t::out_of_memory_k, "nvJPEG session table full");
        }
        if (placed.mixture_.names(modality_t::video_k)) {
            auto [nvdec, status] = nvdec_session_t::make(nvdec_config_t {config.nvdec_engines});
            if (!status) return util::expected_t::fail(std::move(status));
            if (placed.nvdec_.push_back(std::move(nvdec)) != util::status_code_t::success_k)
                return util::expected_t::fail(util::status_code_t::out_of_memory_k, "NVDEC session table full");
        }
    }
    auto [mixer, make_mixer_status] = multimodal_batch_mixer_t::make(trainer.domain, trainer.mesh->colocated,
                                                                     trainer.arenas, shape, config.seed,
                                                                     *trainer.streams, trainer.mesh->timeout_seconds);
    if (!make_mixer_status) return util::expected_t::fail(std::move(make_mixer_status));
    placed.mixer_ = std::move(mixer);
    placed.shape_ = shape;
    std::size_t const world_gpus = trainer.mesh->topology.shape.gpus_per_colocated_domain;
    for (std::size_t member = 0; member != gpus; ++member) {
        std::size_t const world_gpu = trainer.mesh->topology.first_gpu_index() + member;
        if (placed.phases_.push_back(world_gpu * batches_per_fill / world_gpus) != util::status_code_t::success_k)
            return util::expected_t::fail(util::status_code_t::out_of_memory_k, "Fill phase table full");
    }
    st::basic_vector<std::size_t> rows, batch_pairs;
    for (std::size_t entry = 0; entry != entries.size(); ++entry) {
        loader_t const& loader = placed.loaders_[entry];
        // Fills count the pairs or documents a batch's segments and rows hold, admitted or not.
        std::size_t counted = 0, pairs = segments;
        if (auto const* paired = std::get_if<paired_loader_parquet_t>(&loader)) {
            counted = paired->rows();
            pairs = fu::min_of<std::size_t>(
                segments / paired->bag_segments(),
                static_cast<std::size_t>(std::ceil(static_cast<util::f64_t>(shape.max_rows_per_gpu) *
                                                   paired->pairs_per_row(shape.max_columns_per_row))));
        }
        else if (auto const* parquet = std::get_if<tokens_loader_parquet_t>(&loader)) counted = parquet->rows();
        else if (auto const* choices = std::get_if<choices_loader_parquet_t>(&loader)) counted = choices->rows();
        if (st::failed(rows.push_back(std::size_t {counted})) || st::failed(batch_pairs.push_back(std::size_t {pairs})))
            return util::expected_t::fail(util::status_code_t::out_of_memory_k, "No room for the row count table");
    }
    auto [sampler, make_sampler_status] = mixture_sampler_t::make(entries, rows, batch_pairs, world_gpus,
                                                                  batches_per_fill);
    if (!make_sampler_status) return util::expected_t::fail(std::move(make_sampler_status));
    placed.sampler_ = std::move(sampler);

    if (!config.contrasts()) return {};
    util::u32_t const edges = config.contrastive.max_edges_per_gpu
                                  ? config.contrastive.max_edges_per_gpu
                                  : relation_edges_capacity(static_cast<util::u32_t>(segments), shape.max_bag_segments);
    bool const allocated =
        util::allocate_uninitialized(placed.bags_, {gpus, segments}, util::pinned_alloc<util::u32_t> {}) &&
        util::allocate_uninitialized(placed.lengths_, {gpus, segments}, util::pinned_alloc<util::u32_t> {}) &&
        util::allocate_uninitialized(placed.roles_, {gpus, segments}, util::pinned_alloc<segment_role_t> {}) &&
        util::allocate_uninitialized(placed.modalities_, {gpus, segments}, util::pinned_alloc<modality_t> {}) &&
        util::allocate_uninitialized(placed.groups_, {gpus, segments}, util::pinned_alloc<temperature_group_t> {}) &&
        !st::failed(placed.bag_groups_.resize(segments));
    if (!allocated)
        return util::expected_t::fail(util::status_code_t::out_of_memory_k, "No room for the relation scratch");
    auto [edge_sets, make_edge_sets_status] = contrastive_edges_pinned_t::make(static_cast<util::u32_t>(segments),
                                                                               edges);
    if (!make_edge_sets_status) return util::expected_t::fail(std::move(make_edge_sets_status));
    placed.edges_ = std::move(edge_sets);
    return {};
}

util::expected_t dataset_source_t::fill(trainer_t& trainer, util::data_epoch_t data_epoch, step_report_t&) noexcept {
    std::size_t const gpus = trainer.replicas.size();
    std::size_t const batches_per_fill = filled_[0].size();
    // Each GPU takes its batches in its own phase of the period and refills where that wraps, so a
    // step pays for a share of the reads and the world's datasets rotate a few at a time.
    auto const batch_of = [&](std::size_t member) noexcept {
        return (served_steps_ + phases_[member]) % batches_per_fill;
    };
    for (std::size_t member = 0; member != gpus; ++member)
        if (batch_of(member) == 0 || served_steps_ == 0)
            if (util::expected_t filled = fill_member_(trainer, member, data_epoch); !filled) return filled;
    // A multi-entry fill mixes its batches into each step, so every update sees every entry drawn.
    util::expected_t mixed;
    for (std::size_t member = 0; member != gpus && mixed; ++member)
        if (mixes_[member])
            mixed = mix_batches(filled_[member], batch_of(member), shape_, fill_epochs_[member], trainer.config.seed,
                                routes_[member].span(), bag_cells_[member].span(), bag_first_[member].span(),
                                mixed_[member], trainer.streams->stream(member));
    // The mixer reads one batch per GPU side by side, so this step's batches swap in and back out.
    auto const batch_at = [&](std::size_t member) noexcept -> multimodal_batch_on_gpu_t& {
        return mixes_[member] ? mixed_[member] : filled_[member][batch_of(member)];
    };
    for (std::size_t member = 0; member != gpus; ++member) std::swap(loaded_[member], batch_at(member));
    for (std::size_t member = 0; member != gpus && mixed; ++member)
        mixed = mixer_(member, data_epoch, loaded_.view(), trainer.replicas[member].batch,
                       trainer.streams->stream(member));
    for (std::size_t member = 0; member != gpus; ++member) std::swap(loaded_[member], batch_at(member));
    ++served_steps_;
    if (!mixed) return mixed;
    if (!trainer.config.contrasts()) return {};
    return relate_(trainer);
}

util::expected_t dataset_source_t::fill_member_(trainer_t& trainer, std::size_t member,
                                                util::data_epoch_t data_epoch) noexcept {
    trainer_config_t const& config = trainer.config;
    util::u32_t const gpu_index = trainer.mesh->topology.first_gpu_index() + static_cast<util::u32_t>(member);
    std::span<multimodal_batch_on_gpu_t> const batches = filled_[member];
    util::executor_stream_t& stream = trainer.streams->stream(member);
    // The zero fills below queue on the member's stream, so its device is current first
    if (util::status_t const bound = stream.bind(); bound.failed())
        return util::expected_t::fail(util::status_code_t::device_k, "Context entry failed");
    util::expected_t filled;
    for (multimodal_batch_on_gpu_t& batch : batches)
        if (filled) filled = util::zero_async(batch.dropped.span(), stream);
    if (!filled) return filled;
    // Each batch draws its own entry; batches drawing one entry pack side by side from one read.
    st::basic_vector<std::size_t> entries;
    if (st::failed(entries.resize(st::assume_uninitialized, batches.size())))
        return util::expected_t::fail(util::status_code_t::out_of_memory_k, "No room for the batch entries");
    for (std::size_t batch = 0; batch != batches.size(); ++batch)
        entries[batch] = sampler_.draw(config.seed, data_epoch, gpu_index, static_cast<util::u32_t>(batch),
                                       trainer.mesh->topology.is_lead() ? &report_line : nullptr);
    std::sort(entries.begin(), entries.end());
    mixes_[member] = entries.front() != entries.back();
    fill_epochs_[member] = data_epoch;
    for (std::size_t begin = 0, end = 0; begin != batches.size(); begin = end) {
        while (end != batches.size() && entries[end] == entries[begin]) ++end;
        if (util::expected_t packed = fill_entry_(trainer, member, entries[begin], batches.subspan(begin, end - begin),
                                                  data_epoch);
            !packed)
            return packed;
    }
    return {};
}

util::expected_t dataset_source_t::fill_entry_(trainer_t& trainer, std::size_t member, std::size_t entry,
                                               std::span<multimodal_batch_on_gpu_t> batches,
                                               util::data_epoch_t data_epoch) noexcept {
    util::u32_t const gpu_index = trainer.mesh->topology.first_gpu_index() + static_cast<util::u32_t>(member);
    mixture_entry_t const& dataset = mixture_.datasets[entry];
    util::executor_stream_t& stream = trainer.streams->stream(member);
    util::u32_t const step = data_epoch.ordinal;
    util::expected_t filled;
    if (auto* parquet = std::get_if<tokens_loader_parquet_t>(&loaders_[entry]))
        filled = parquet->fill(stream, {dataset.text.view()}, gpu_index, step, batches);
    else if (auto* jsonl = std::get_if<tokens_loader_jsonl_t>(&loaders_[entry]))
        filled = jsonl->fill(stream, {dataset.text.view()}, gpu_index, step, batches);
    else if (auto* csv = std::get_if<tokens_loader_csv_t>(&loaders_[entry])) {
        // A `.txt` shard is a headerless one-column table of one document per line, with no tabs.
        tokens_base_loader_csv_config_t text {dataset.text.view()};
        if (sz::ends_with(dataset.glob, ".txt")) text.delimiter = '\t', text.header = csv_header_t::positional_k;
        filled = csv->fill(stream, text, gpu_index, step, batches);
    }
    else if (auto* choices = std::get_if<choices_loader_parquet_t>(&loaders_[entry]))
        filled = choices->fill(stream, gpu_index, step, batches);
    else {
        paired_loader_parquet_t& paired = std::get<paired_loader_parquet_t>(loaders_[entry]);
        util::u32_t const ranks = static_cast<util::u32_t>(ranks_);
        if (paired.modality() == modality_t::image_k)
            filled = paired.fill(stream, jpeg_[member], gpu_index, ranks, step, batches);
        else if (paired.modality() == modality_t::video_k)
            filled = paired.fill(stream, nvdec_[member], gpu_index, ranks, step, batches);
        else filled = paired.fill(stream, gpu_index, ranks, step, batches);
    }
    if (!filled)
        return util::expected_t::fail(filled.status_, "{} on GPU {}: {}", dataset.name.view(), gpu_index,
                                      (filled.description_.empty() ? sz::string_view_t {util::to_string(filled.status_)}
                                                                   : filled.description_.view()));
    // Every other loader names no choice, and a batch reused from a choices fill keeps its rows.
    if (dataset.state.empty())
        for (multimodal_batch_on_gpu_t& batch : batches)
            if (util::expected_t padded = pad_choices(batch, stream); !padded) return padded;
    return {};
}

util::expected_t dataset_source_t::relate_(trainer_t& trainer) noexcept {
    trainer_config_t const& config = trainer.config;
    std::size_t const gpus = trainer.replicas.size();
    util::u32_t const segments = config.batch.max_segments_per_gpu;
    std::size_t const world_segments = std::size_t {segments} * trainer.mesh->topology.shape.gpus_per_colocated_domain;
    util::u32_t const first = trainer.mesh->topology.first_gpu_index();
    bool const pairs = !mixture_.datasets[0].anchor.empty();
    if (!pairs) {
        for (std::size_t member = 0; member != gpus; ++member) {
            [[maybe_unused]] util::status_t const gpu_scope = (trainer.streams->stream(member)).bind();
            if (gpu_scope.failed())
                return util::expected_t::fail(util::status_code_t::device_k, "Context entry failed");
            base_replica_t& replica = trainer.replicas[member];
            if (util::expected_t related = replica.relations.upload_self_edges(
                    segments, replica.batch.segment_lengths.view(), mixer_.world_lengths(member).flatten<1>(),
                    std::size_t {first + member} * segments, config.contrastive.ambient_repulsion_weight,
                    trainer.streams->stream(member));
                !related)
                return related;
            trainer.contrastive.rebind_relations(member, replica.relations.view());
        }
        return {};
    }

    for (std::size_t member = 0; member != gpus; ++member) {
        [[maybe_unused]] util::status_t const gpu_scope = (trainer.streams->stream(member)).bind();
        if (gpu_scope.failed()) return util::expected_t::fail(util::status_code_t::device_k, "Context entry failed");
        multimodal_batch_on_gpu_t const& mixed = trainer.replicas[member].batch;
        util::expected_t copied = util::copy_device_to_host(mixed.segment_bag.view(), bags_[member, nk::slice],
                                                            trainer.streams->stream(member));
        if (copied)
            copied = util::copy_device_to_host(mixed.segment_lengths.view(), lengths_[member, nk::slice],
                                               trainer.streams->stream(member));
        if (copied)
            copied = util::copy_device_to_host(mixed.segment_role.view(), roles_[member, nk::slice],
                                               trainer.streams->stream(member));
        if (copied)
            copied = util::copy_device_to_host(mixed.segment_modality.view(), modalities_[member, nk::slice],
                                               trainer.streams->stream(member));
        if (!copied) return copied;
    }
    if (util::expected_t drained = trainer.synchronize(); !drained) return drained;

    for (std::size_t member = 0; member != gpus; ++member) {
        util::u32_t const vertex_base = (first + static_cast<util::u32_t>(member)) * segments;
        if (util::expected_t related = relate_roles(bags_[member, nk::slice], roles_[member, nk::slice],
                                                    lengths_[member, nk::slice], util::f32r1_view_t {}, vertex_base,
                                                    edges_);
            !related)
            return related;

        base_replica_t& replica = trainer.replicas[member];
        util::executor_stream_t& stream = trainer.streams->stream(member);
        [[maybe_unused]] util::status_t const gpu_scope = (stream).bind();
        if (gpu_scope.failed()) return util::expected_t::fail(util::status_code_t::device_k, "Context entry failed");
        util::expected_t staged = replica.relations.upload(
            edges_.attract(), edges_.repel(), edges_.ignore(), replica.batch.segment_lengths.view(),
            mixer_.world_lengths(member).flatten<1>(), replica.batch.segment_key.view(),
            mixer_.world_keys(member).flatten<1>(), world_segments, vertex_base,
            config.contrastive.ambient_repulsion_weight, stream);
        // Every row takes its bag's positive's group, so a caption shares its image's.
        std::fill_n(bag_groups_.data(), segments, temperature_group_t {0});
        for (util::u32_t segment = 0; segment != segments; ++segment)
            if (lengths_[member, segment] != 0u && roles_[member, segment] == segment_role_t::positive_k &&
                bags_[member, segment] < segments)
                bag_groups_[bags_[member, segment]] = temperature_group_t {
                    config.contrastive.temperature_group_of_modality[std::size_t(modalities_[member, segment])]};
        for (util::u32_t segment = 0; segment != segments; ++segment)
            groups_[member, segment] = lengths_[member, segment] != 0u && bags_[member, segment] < segments
                                           ? bag_groups_[bags_[member, segment]]
                                           : temperature_group_t {0};
        if (staged)
            staged = util::copy_host_to_device(groups_[member, nk::slice], replica.temperature_groups.span(), stream);
        if (staged) // the host columns are reused for the next GPU, so their copies land first
            if (CUresult result = cuStreamSynchronize(util::native_stream(stream)); result != CUDA_SUCCESS)
                staged = util::cuda_failure(result, "relation staging drain failed (member={})", member);
        if (!staged) return staged;
        contrastive_relations_view_t view = replica.relations.view();
        view.to_vertex_modality = mixer_.world_modalities(member).flatten<1>();
        trainer.contrastive.rebind_relations(member, view);
    }
    return {};
}
