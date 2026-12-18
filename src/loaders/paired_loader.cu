/**
 *  @file src/loaders/paired_loader.cu
 *  @author Ash Vardanian
 *  @date October 18, 2026
 *  @brief The Parquet paired loader's bodies and its pairing kernel — see the header
 *      for the contract.
 *
 *  A fill reads the anchor, positive and negative columns of the picked shards into one reservoir,
 *  lands their offsets on the host, and draws every pair there. Each batch then decodes or packs
 *  its positives over the leading rows and its negatives over the next, packs its captions over the
 *  trailing rows, and one kernel lays the role and caption tables into the batch's, tagging each
 *  pair's segments with its bag.
 */
#include <cmath> // `std::ceil`, the pairs a fill's rows hold

#include <algorithm> // `std::upper_bound`, `std::lower_bound`
#include <span>      // `std::as_bytes`, `std::as_writable_bytes`

#include <cuda.h> // `cuStreamSynchronize`

#include <cub/thread/thread_search.cuh> // `cub::UpperBound`, a segment's pair among the bag starts

#include <stringzilla/hash.hpp> // `sz::hash`

#include "uform/loaders/paired_loader.cuh"

namespace ue = unum::uform::encoder;
namespace ul = unum::uform::loaders;
using namespace ue;
namespace util = unum::uform::utilities;
using namespace ul;

/** The salts of a list positive's element draw and of a negative's; the caption's is unsalted. */
inline constexpr util::u64_t positive_draw_salt_k = 0x94D049BB133111EBull;
inline constexpr util::u64_t negative_draw_salt_k = 0xBF58476D1CE4E5B9ull;

/** The role tables' rows: a pair's positive and negative; its captions keep their own tables. */
inline constexpr util::u32_t positive_role_k = 0u, negative_role_k = 1u;

/** The sidecar column naming each row's media: the xxh64 of its bytes or of a clip's source. */
inline constexpr char sample_key_column_k[] = "key";

/** A segment shape table, @b [segments,2] for images and @b [segments,3] for videos. */
using segment_shapes_span_t = nk::tensor_span<util::u16_t, 2>;

/** The batch's per-segment tags the pairing kernel writes beside the geometry. */
struct pair_tags_span_t_ {
    modality_span_t modality {};
    util::u32r1_span_t bag {};
    nk::tensor_span<segment_role_t, 1> role {};
    util::u32r1_span_t prefix_length {};
    util::u64r1_span_t key {};
    nk::tensor_span<late_interaction_side_t, 1> side {};
};

/** One batch's pairs as the pairing kernel reads them: each pair's first segment and first caption,
 *  @b [pairs+1] prefixes, and every admitted caption's key. */
struct pair_bags_view_t_ {
    util::u32r1_view_t segment_starts {}, caption_starts {};
    util::u64r1_view_t caption_keys {};
};

/**
 *  @brief Lay the role and caption tables into the batch's segment table, tagging each segment's
 *      bag and role.
 *
 *  Pair @c i takes its positive, then its captions shifted by @p anchor_begin , then with a
 *  negative role its negative shifted by @p negative_begin , all in bag @c i , so the mixer routes
 *  a bag whole and the relations read its captions as attracting the positive and each other. Each
 *  caption holds its own key, naming the sample and its text, the positive its first caption's key,
 *  and the negative none. A text segment's prefix length is the bytes its role's prefix kept, and
 *  the segments past the last pair PAD at @p end with bag @p pairs . Sides stay @c none_k until a
 *  mixture names them.
 *
 *  @b grid_size grid-stride over the batch's segments; no dynamic shared memory.
 */
static __global__ void pair_segments_kernel_(util::u32r2_view_t role_offsets, util::u32r2_view_t role_lengths,
                                             nk::tensor_view<modality_t, 2> role_modalities,
                                             nk::tensor_view<util::u16_t, 3> media_shapes,
                                             util::u32r1_view_t caption_offsets, util::u32r1_view_t caption_lengths,
                                             pair_bags_view_t_ bags, util::u32_t anchor_begin,
                                             util::u32_t negative_begin, util::u32_t anchor_prefix_bytes,
                                             util::u32_t positive_prefix_bytes, role_sides_t sides,
                                             util::u32r1_span_t segment_offsets, util::u32r1_span_t segment_lengths,
                                             pair_tags_span_t_ tags, segment_shapes_span_t shapes, util::u32_t end) {
    util::u32_t const segments = static_cast<util::u32_t>(segment_lengths.extent(0));
    util::u32_t const pairs = static_cast<util::u32_t>(bags.segment_starts.extent(0) - 1u);
    bool const negatives = role_lengths.extent(0) > 1u;
    util::u32_t const stride = gridDim.x * blockDim.x;
    for (util::u32_t segment = blockIdx.x * blockDim.x + threadIdx.x; segment < segments; segment += stride) {
        tags.key[segment] = 0u;
        tags.side[segment] = late_interaction_side_t::none_k;
        if (segment == 0u) segment_offsets[segments] = end;
        if (segment >= bags.segment_starts[pairs]) {
            segment_offsets[segment] = end;
            segment_lengths[segment] = 0u;
            tags.modality[segment] = modality_t::text_k;
            tags.bag[segment] = pairs;
            tags.role[segment] = segment_role_t::anchor_k;
            tags.prefix_length[segment] = 0u;
            continue;
        }
        util::u32_t const pair = static_cast<util::u32_t>(
            cub::UpperBound(bags.segment_starts.data(), pairs + 1u, segment) - 1u);
        util::u32_t const bag_position = segment - bags.segment_starts[pair];
        util::u32_t const first_caption = bags.caption_starts[pair];
        util::u32_t const captions = bags.caption_starts[pair + 1u] - first_caption;
        segment_role_t const role = bag_position == 0u         ? segment_role_t::positive_k
                                    : bag_position <= captions ? segment_role_t::anchor_k
                                                               : segment_role_t::negative_k;
        util::u32_t offset = 0, length = 0, prefix_bytes = positive_prefix_bytes;
        modality_t modality = modality_t::text_k;
        if (role == segment_role_t::anchor_k) {
            util::u32_t const caption = first_caption + bag_position - 1u;
            offset = anchor_begin + caption_offsets[caption], length = caption_lengths[caption];
            prefix_bytes = anchor_prefix_bytes;
            tags.key[segment] = bags.caption_keys[caption];
            tags.side[segment] = sides.anchor;
        }
        else {
            util::u32_t const table = role == segment_role_t::negative_k && negatives ? negative_role_k
                                                                                      : positive_role_k;
            offset = (table == negative_role_k ? negative_begin : 0u) + role_offsets[table, pair];
            length = role_lengths[table, pair], modality = role_modalities[table, pair];
            if (table == positive_role_k) tags.key[segment] = bags.caption_keys[first_caption];
            tags.side[segment] = table == negative_role_k ? sides.negative : sides.positive;
            for (std::size_t axis = 0; axis != shapes.extent(1); ++axis)
                shapes[segment, axis] = media_shapes[table, pair, axis];
        }
        segment_offsets[segment] = offset;
        segment_lengths[segment] = length;
        tags.modality[segment] = modality;
        tags.bag[segment] = pair;
        tags.role[segment] = role;
        tags.prefix_length[segment] = modality == modality_t::text_k ? fu::min_of(prefix_bytes, length) : 0u;
    }
}

/** Land the device offsets @p offsets on the host into @p landed . */
[[nodiscard]] static util::expected_t land_offsets_(util::u64r1_view_t offsets, st::basic_vector<util::u64_t>& landed,
                                                    util::executor_stream_t& stream) noexcept {
    if (st::failed(landed.resize(st::assume_uninitialized, offsets.extent(0))))
        return util::expected_t::fail(util::status_code_t::out_of_memory_k, "offset landing failed ({} entries)",
                                      offsets.extent(0));
    return util::copy_device_to_host(offsets, std::span<util::u64_t> {landed}, stream);
}

/** Land the device bytes @p payload on the host into @p landed . */
[[nodiscard]] static util::expected_t land_bytes_(util::b8r1_view_t payload, st::basic_vector<char>& landed,
                                                  util::executor_stream_t& stream) noexcept {
    if (st::failed(landed.resize(st::assume_uninitialized, payload.extent(0))))
        return util::expected_t::fail(util::status_code_t::out_of_memory_k, "byte landing failed ({} bytes)",
                                      payload.extent(0));
    return util::copy_device_to_host<util::b8_t>(payload, std::as_writable_bytes(std::span<char> {landed}), stream);
}

/** Land the device values of a @c list<int32> column, @p payload , on the host into @p landed . */
[[nodiscard]] static util::expected_t land_rows_(util::b8r1_view_t payload, st::basic_vector<util::i32_t>& landed,
                                                 util::executor_stream_t& stream) noexcept {
    std::size_t const values = payload.extent(0) / sizeof(util::i32_t);
    if (st::failed(landed.resize(st::assume_uninitialized, values)))
        return util::expected_t::fail(util::status_code_t::out_of_memory_k, "row landing failed ({} rows)", values);
    return util::copy_device_to_host<util::b8_t>(payload, std::as_writable_bytes(std::span<util::i32_t> {landed}),
                                                 stream);
}

/** A row's run of elements in a column: the first one and their count. */
struct elements_t {
    util::u64_t first = 0, count = 0;
};

/** Row @p row 's elements of a list column with @p groups , or the row itself of a flat one. */
[[nodiscard]] static elements_t elements_of_(st::basic_vector<util::u64_t> const& groups, util::u64_t row) noexcept {
    if (groups.empty()) return {row, 1u};
    return {groups[row], groups[row + 1] - groups[row]};
}

util::expected<paired_loader_parquet_t> paired_loader_parquet_t::make(
    gpu_direct_storage_session_t& session, sz::string_view_t path_or_glob, util::u64_t seed, fu_pool_t pool,
    paired_loader_parquet_config_t config, modality_t modality, multimodal_batch_shape_t const& shape) noexcept {
    using result_t = util::expected<paired_loader_parquet_t>;
    if (modality != modality_t::text_k && !shape.contains(modality))
        return result_t::fail(util::status_code_t::invalid_argument_k, "the run has no slice for the media of {}",
                              path_or_glob);
    auto [paths, status] = expand_glob(path_or_glob);
    if (!status) return result_t::fail(std::move(status));

    paired_loader_parquet_t loader;
    loader.storage_ = &session;
    loader.pool_ = pool;
    loader.seed_ = seed;
    loader.modality_ = modality;
    loader.shape_ = shape;
    loader.sides_ = config.sides;
    if (sz::failed(loader.anchor_.assign(config.anchor)) || sz::failed(loader.negative_.assign(config.negative)) ||
        sz::failed(loader.anchor_prefix_.assign(config.anchor_prefix)) ||
        sz::failed(loader.positive_prefix_.assign(config.positive_prefix)))
        return result_t::fail(util::status_code_t::out_of_memory_k, "Role column name staging failed");

    // A media positive lives in the sibling tar, so only the text roles must fill a row.
    sz::string_view_t const roles[3] = {config.anchor, config.negative,
                                        modality == modality_t::text_k ? config.positive : sz::string_view_t {}};
    if (st::failed(loader.shard_starts_.push_back(0)))
        return result_t::fail(util::status_code_t::out_of_memory_k, "No room for the shard table");
    std::size_t groups = 0, anchor_values = 0, anchor_rows = 0;
    for (sz::string_t const& path : paths) {
        auto [metadata, read_status] = parquet_file_t::table_metadata(session, path,
                                                                      std::span<sz::string_view_t const> {roles});
        if (!read_status) return result_t::fail(std::move(read_status));
        if (metadata.rows == 0)
            return result_t::fail(util::status_code_t::invalid_argument_k, "shard {} is empty", path);
        std::size_t const rows_before = loader.rows();
        if (util::expected_t appended = loader.groups_.append_shard(path, metadata); !appended)
            return result_t::fail(std::move(appended));
        groups += metadata.group_rows.size();
        loader.reservoir_.charge(metadata);
        anchor_values += metadata.column_values[0], anchor_rows += metadata.rows;
        if (loader.rows() == rows_before) continue; // the draw leaves the shard out, and so do its tables
        std::size_t first_row = 0;
        for (std::size_t const group_rows : metadata.group_rows) {
            if (st::failed(loader.group_starts_.push_back(std::size_t {first_row})))
                return result_t::fail(util::status_code_t::out_of_memory_k, "No room for the row-group table");
            first_row += group_rows;
        }
        if (st::failed(loader.group_starts_.push_back(std::size_t {first_row})) ||
            st::failed(loader.shard_starts_.push_back(loader.group_starts_.size())) ||
            st::failed(loader.shard_keys_.push_back(sz::hash(path))))
            return result_t::fail(util::status_code_t::out_of_memory_k, "No room for the shard table");
    }
    if (loader.rows() == 0)
        return result_t::fail(util::status_code_t::invalid_argument_k,
                              "{} holds no row with every role column: anchor {}, negative {}", path_or_glob,
                              config.anchor, config.negative.empty() ? sz::string_view_t {"none"} : config.negative);
    if (util::expected_t reserved = loader.groups_.reserve(groups); !reserved)
        return result_t::fail(std::move(reserved));
    // A bag holds as many of its row's captions as the shards hold per row on average.
    loader.captions_per_bag_ = fu::max_of<std::size_t>((anchor_values + anchor_rows / 2) / anchor_rows, 1u);
    if (parquet_file_t::column_metadata(session, paths[0], sample_key_column_k) &&
        sz::failed(loader.key_.assign(sample_key_column_k)))
        return result_t::fail(util::status_code_t::out_of_memory_k, "Key column name staging failed");
    if (modality == modality_t::text_k) {
        if (sz::failed(loader.positive_.assign(config.positive)))
            return result_t::fail(util::status_code_t::out_of_memory_k, "Positive column name staging failed");
        return result_t {std::move(loader)};
    }

    // A media struct, the `{bytes,path}` pair the Hugging Face writers emit, reads
    // its `bytes` leaf.
    sz::string_t leaf;
    if (!util::format_into(leaf, "{}.bytes", config.positive))
        return result_t::fail(util::status_code_t::out_of_memory_k, "Positive leaf name formatting failed");
    bool const nested = static_cast<bool>(parquet_file_t::column_metadata(session, paths[0], leaf.view()));
    if (sz::failed(loader.positive_.assign(nested ? leaf.view() : config.positive)))
        return result_t::fail(util::status_code_t::out_of_memory_k, "Media positive column name staging failed");
    return result_t {std::move(loader)};
}

template <typename decode_type_>
util::expected_t paired_loader_parquet_t::fill_(util::executor_stream_t& gpu_stream, util::u32_t gpu_rank,
                                                util::u32_t ranks, util::u32_t training_step,
                                                std::span<multimodal_batch_on_gpu_t> batches,
                                                decode_type_&& decode) noexcept {
    if (batches.empty()) return {};
    std::size_t const unroll = batches.size();
    std::size_t const rows = batches[0].tokens.extent(0), columns = batches[0].tokens.extent(1);
    std::size_t const segments = batches[0].segment_lengths.extent(0);
    bool const negatives = !negative_.empty(), media = modality_ != modality_t::text_k;
    std::size_t const roles = negatives ? 2u : 1u, captions_per_bag = captions_per_bag_;
    // Draw as many pairs as the segments and this loader's rows hold, never more than the reservoir
    // was charged for; each batch admits the keyed prefix whose rows and segments fit.
    std::size_t const row_pairs = static_cast<std::size_t>(
        std::ceil(static_cast<util::f64_t>(rows) * pairs_per_row(columns)));
    std::size_t const pairs = fu::min_of(segments / bag_segments(), row_pairs), total_pairs = unroll * pairs;
    if (pairs == 0)
        return util::expected_t::fail(util::status_code_t::unsupported_k, "{} segments hold no pair", segments);

    // Ranks splitting one pool read the same groups and stride one row permutation, so no row lands
    // on two of them.
    util::u32_t const pool_rank = ranks > 1u ? 0u : gpu_rank;
    if (util::expected_t picked = groups_.draw(seed_, training_step, pool_rank, file_draw_salt_k, total_pairs * ranks,
                                               2);
        !picked)
        return picked;
    constexpr util::splitmix64_hash_t hash {};
    sz::strings_view_t const picked_paths = groups_.picked_paths();
    std::span<util::u32_t const> const picked_shards = groups_.picked_shards();
    util::tape_view<util::u32_t const> const picked_groups = groups_.picked_groups();
    // A drawable shard's group starts, its row count at the back.
    auto const starts_of = [&](std::size_t shard) noexcept {
        return std::span<std::size_t const> {group_starts_}.subspan(shard_starts_[shard],
                                                                    shard_starts_[shard + 1] - shard_starts_[shard]);
    };

    // Each read group's first reservoir row: the reservoir holds the picks in order and each pick's
    // groups ascending, so the reads index the picked tape's elements.
    st::basic_vector<std::size_t> read_bases;
    if (st::failed(read_bases.resize(st::assume_uninitialized, picked_groups.elements.size() + 1)))
        return util::expected_t::fail(util::status_code_t::out_of_memory_k, "No room for the read table");
    std::size_t reservoir_rows = 0;
    for (std::size_t pick = 0; pick != picked_groups.size(); ++pick) {
        std::span<std::size_t const> const starts = starts_of(picked_shards[pick]);
        for (std::size_t read = picked_groups.offsets[pick]; read != picked_groups.offsets[pick + 1]; ++read) {
            util::u32_t const group = picked_groups.elements[read];
            read_bases[read] = reservoir_rows;
            reservoir_rows += starts[group + 1] - starts[group];
        }
    }
    read_bases[picked_groups.elements.size()] = reservoir_rows;

    sz::string_view_t names[4] = {anchor_.view(), positive_.view(), negative_.view(), {}};
    std::size_t const key_column = negatives ? 3u : 2u;
    names[key_column] = key_.view();
    std::size_t const read_columns = key_.empty() ? key_column : key_column + 1u;
    auto [reservoir, status] = parquet_file_t::make(
        *storage_, picked_paths, std::span<sz::string_view_t const> {names, read_columns}, picked_groups, gpu_stream);
    if (!status) return util::expected_t::fail(std::move(status));
    std::size_t const pooled_rows = reservoir.rows();
    if (pooled_rows != reservoir_rows)
        return util::expected_t::fail(util::status_code_t::invalid_argument_k,
                                      "the read decoded {} rows of {} footer rows", pooled_rows, reservoir_rows);
    column_view_t const anchors = reservoir.column(0), positives = reservoir.column(1);
    column_view_t const listed_negatives = negatives ? reservoir.column(2) : column_view_t {};

    [[maybe_unused]] util::status_t const gpu_scope = (gpu_stream).bind();
    if (gpu_scope.failed())
        return util::expected_t::fail(util::status_code_t::device_k, "Context entry failed for the loader stream");
    // Text negatives are strings grouped per row; media negatives are rows grouped by list offsets.
    st::basic_vector<util::u64_t> anchor_offsets, anchor_groups, positive_offsets, positive_groups, negative_offsets,
        negative_groups;
    st::basic_vector<util::i32_t> negative_rows;
    st::basic_vector<util::u64_t> key_offsets;
    st::basic_vector<char> key_bytes, anchor_bytes;
    util::expected_t landed = land_offsets_(anchors.offsets, anchor_offsets, gpu_stream);
    if (landed) landed = land_bytes_(anchors.payload, anchor_bytes, gpu_stream);
    if (landed) landed = land_offsets_(positives.offsets, positive_offsets, gpu_stream);
    if (landed && !reservoir.groups(0).empty()) landed = land_offsets_(reservoir.groups(0), anchor_groups, gpu_stream);
    if (landed && !reservoir.groups(1).empty())
        landed = land_offsets_(reservoir.groups(1), positive_groups, gpu_stream);
    if (landed && negatives && media) {
        landed = land_offsets_(listed_negatives.offsets, negative_groups, gpu_stream);
        if (landed) landed = land_rows_(listed_negatives.payload, negative_rows, gpu_stream);
    }
    if (landed && negatives && !media) {
        landed = land_offsets_(listed_negatives.offsets, negative_offsets, gpu_stream);
        if (landed && !reservoir.groups(2).empty())
            landed = land_offsets_(reservoir.groups(2), negative_groups, gpu_stream);
    }
    if (landed && !key_.empty()) {
        column_view_t const sample_keys = reservoir.column(key_column);
        landed = land_offsets_(sample_keys.offsets, key_offsets, gpu_stream);
        if (landed) landed = land_bytes_(sample_keys.payload, key_bytes, gpu_stream);
    }
    if (!landed) return landed;
    if (CUresult result = cuStreamSynchronize(util::native_stream(gpu_stream)); result != CUDA_SUCCESS)
        return util::cuda_failure(result, "reservoir offsets readback failed");

    // Every pair on the host: a keyed bijection over the pool picks the rows, and a key per draw
    // picks the element of a list. A row missing any role is passed over.
    auto const is_empty = [](st::basic_vector<util::u64_t> const& offsets, util::u64_t element) noexcept {
        return offsets[element + 1] == offsets[element];
    };
    util::u64_t const row_key = hash(seed_, pool_rank, row_draw_salt_k);
    // Each pair's captions sit in a row of `captions_per_bag` elements, its count of them beside.
    st::basic_vector<util::u64_t> drawn, captions, caption_keys;
    st::basic_vector<std::size_t> caption_counts;
    if (st::failed(drawn.resize(st::assume_uninitialized, roles * total_pairs)) ||
        st::failed(captions.resize(st::assume_uninitialized, total_pairs * captions_per_bag)) ||
        st::failed(caption_keys.resize(st::assume_uninitialized, total_pairs * captions_per_bag)) ||
        st::failed(caption_counts.resize(st::assume_uninitialized, total_pairs)))
        return util::expected_t::fail(util::status_code_t::out_of_memory_k, "pair draw allocation failed ({} pairs)",
                                      total_pairs);
    util::u64r2_span_t const drawn_roles {drawn.data(), roles, total_pairs};
    util::u64r2_span_t const caption_rows {captions.data(), total_pairs, captions_per_bag};
    util::u64r2_span_t const caption_key_rows {caption_keys.data(), total_pairs, captions_per_bag};
    // A pool smaller than the fill's pairs repeats in fresh keyed passes, and a pass that adds no
    // pair ends the draw.
    std::size_t found = 0, found_before_pass = 0, previous_pass = 0;
    for (std::size_t draw = 0; pooled_rows != 0 && found != total_pairs; ++draw) {
        std::size_t const pooled_draw = draw * ranks + gpu_rank % ranks;
        std::size_t const pass = pooled_draw / pooled_rows, position = pooled_draw % pooled_rows;
        if (pass != previous_pass) {
            if (found == found_before_pass) break;
            found_before_pass = found, previous_pass = pass;
        }
        util::u64_t const pass_key = pass == 0 ? row_key : hash(row_key, pass);
        util::u64_t const row = util::epoch_permutation(pass_key, util::data_epoch_t {training_step}, position,
                                                        pooled_rows);
        elements_t const anchor_elements = elements_of_(anchor_groups, row);
        elements_t const positive_elements = elements_of_(positive_groups, row);
        if (anchor_elements.count == 0 || positive_elements.count == 0) continue;
        // The bag's captions run from a keyed first one through the row's list.
        util::u64_t const first_caption = hash(row_key, training_step, draw) % anchor_elements.count;
        util::u64_t const anchor = anchor_elements.first + first_caption;
        util::u64_t const positive = positive_elements.first +
                                     hash(row_key, training_step, draw, positive_draw_salt_k) % positive_elements.count;
        if (is_empty(anchor_offsets, anchor) || is_empty(positive_offsets, positive)) continue;
        std::size_t const read = static_cast<std::size_t>(std::upper_bound(read_bases.begin(), read_bases.end(), row) -
                                                          read_bases.begin() - 1);
        std::size_t const pick = static_cast<std::size_t>(
            std::upper_bound(picked_groups.offsets.begin(), picked_groups.offsets.end(), read) -
            picked_groups.offsets.begin() - 1);
        std::size_t const shard = picked_shards[pick];
        std::span<std::size_t const> const starts = starts_of(shard);
        util::u64_t const local_row = starts[picked_groups.elements[read]] + (row - read_bases[read]);
        util::u64_t negative = 0;
        if (negatives) {
            elements_t const negative_elements = elements_of_(negative_groups, row);
            if (negative_elements.count == 0) continue;
            negative = negative_elements.first +
                       hash(row_key, training_step, draw, negative_draw_salt_k) % negative_elements.count;
        }
        if (negatives && media) {
            // A media negative is a shard-local row of the positive column, rebased here when its
            // group was drawn.
            std::size_t const shard_rows = starts.back();
            util::i32_t const local = negative_rows[negative];
            if (local < 0 || static_cast<std::size_t>(local) >= shard_rows)
                return util::expected_t::fail(util::status_code_t::invalid_argument_k,
                                              "{} names negative row {} of a {}-row shard", picked_paths[pick], local,
                                              shard_rows);
            util::u32_t const group = static_cast<util::u32_t>(
                std::upper_bound(starts.begin(), starts.end(), static_cast<std::size_t>(local)) - starts.begin() - 1);
            std::span<util::u32_t const> const read_groups = picked_groups[pick];
            auto const resident = std::lower_bound(read_groups.begin(), read_groups.end(), group);
            if (resident == read_groups.end() || *resident != group) continue;
            std::size_t const negative_read = picked_groups.offsets[pick] +
                                              static_cast<std::size_t>(resident - read_groups.begin());
            negative = read_bases[negative_read] + (static_cast<util::u64_t>(local) - starts[group]);
        }
        if (negatives && is_empty(media ? positive_offsets : negative_offsets, negative)) continue;
        if (negatives) drawn_roles[negative_role_k, found] = negative;
        drawn_roles[positive_role_k, found] = positive;
        // A sidecar's key names the media across rows; without one, a row is one sample in every
        // entry that reads its shard, such as a caption in another language. A clip's key names its
        // source video, an even sample name its siblings ignore.
        sz::string_view_t const sample_key = key_.empty() ? sz::string_view_t {}
                                                          : sz::string_view_t {key_bytes.data() + key_offsets[row],
                                                                               key_offsets[row + 1] - key_offsets[row]};
        util::u64_t const sample = key_.empty() ? hash(shard_keys_[shard], local_row) : sz::hash(sample_key);
        bool const source = !key_.empty() && modality_ == modality_t::video_k;
        util::u32_t const sample_name = static_cast<util::u32_t>(source ? sample << 1 | 2u : sample | 1u);
        std::size_t kept = 0;
        for (std::size_t caption = 0; caption != fu::min_of<std::size_t>(captions_per_bag, anchor_elements.count);
             ++caption) {
            util::u64_t const element = anchor_elements.first + (first_caption + caption) % anchor_elements.count;
            if (is_empty(anchor_offsets, element)) continue;
            sz::string_view_t const text {anchor_bytes.data() + anchor_offsets[element],
                                          anchor_offsets[element + 1] - anchor_offsets[element]};
            caption_rows[found, kept] = element;
            caption_key_rows[found, kept] = (sz::hash(text) | 1u) << 32 | sample_name;
            ++kept;
        }
        caption_counts[found] = kept;
        ++found;
    }
    if (found != total_pairs)
        return util::expected_t::fail(util::status_code_t::unsupported_k,
                                      "{} pooled rows across {} files hold {} complete pairs, fewer than the {} needed",
                                      pooled_rows, picked_paths.size(), found, total_pairs);
    // Each batch admits its keyed prefix of pairs that fits: media take whole rows, captions pack.
    std::size_t const anchor_prefix_bytes = anchor_prefix_.size(), positive_prefix_bytes = positive_prefix_.size();
    std::size_t const caption_capacity = pairs * captions_per_bag;
    nk::tensor_view<util::u64_t, 3> const drawn_batches {drawn.data(), {roles, unroll, pairs}};
    st::basic_vector<util::u64_t> listed, listed_keys;
    st::basic_vector<util::u32_t> starts;
    st::basic_vector<std::size_t> admissions;
    if (st::failed(listed.resize(st::assume_uninitialized, unroll * caption_capacity)) ||
        st::failed(listed_keys.resize(st::assume_uninitialized, unroll * caption_capacity)) ||
        st::failed(starts.resize(st::assume_uninitialized, unroll * 2 * (pairs + 1))) ||
        st::failed(admissions.resize(st::assume_uninitialized, unroll * 4)))
        return util::expected_t::fail(util::status_code_t::out_of_memory_k, "caption list allocation failed ({} pairs)",
                                      total_pairs);
    util::u64r2_span_t const listed_rows {listed.data(), unroll, caption_capacity};
    util::u64r2_span_t const listed_key_rows {listed_keys.data(), unroll, caption_capacity};
    nk::tensor_span<util::u32_t, 3> const pair_starts {starts.data(), {unroll, std::size_t {2}, pairs + 1}};
    // Per batch: the admitted pairs, and the cells its captions, positives and negatives take.
    nk::tensor_span<std::size_t, 2> const admitted_of {admissions.data(), unroll, std::size_t {4}};
    std::size_t const media_per_row = media ? columns / media_cells(modality_, static_cast<util::u32_t>(columns)) : 0;
    for (std::size_t batch = 0; batch != unroll; ++batch) {
        // One text past a cursor, packed as the kernel packs it: cut at the row width, never
        // crossing a row.
        auto const advance = [&](std::size_t cursor, util::u64_t element, st::basic_vector<util::u64_t> const& offsets,
                                 std::size_t prefix_bytes) noexcept {
            std::size_t const kept = fu::min_of<std::size_t>(prefix_bytes + offsets[element + 1] - offsets[element],
                                                             columns);
            if (kept > columns - cursor % columns) cursor = util::round_up_to_multiple(cursor, columns);
            return cursor + kept;
        };
        std::size_t admitted = 0, listed_captions = 0, used_segments = 0, anchor_cells = 0, positive_cells = 0,
                    negative_cells = 0;
        pair_starts[batch, 0, 0] = 0, pair_starts[batch, 1, 0] = 0;
        for (; admitted != pairs; ++admitted) {
            std::size_t const pair = batch * pairs + admitted, count = caption_counts[pair];
            std::size_t anchor = anchor_cells, positive = 0, negative = 0;
            for (std::size_t caption = 0; caption != count; ++caption)
                anchor = advance(anchor, caption_rows[pair, caption], anchor_offsets, anchor_prefix_bytes);
            std::size_t needed = util::divide_round_up(anchor, columns);
            if (!media)
                positive = advance(positive_cells, drawn_batches[positive_role_k, batch, admitted], positive_offsets,
                                   positive_prefix_bytes);
            if (!media && negatives)
                negative = advance(negative_cells, drawn_batches[negative_role_k, batch, admitted], negative_offsets,
                                   positive_prefix_bytes);
            needed += media ? util::divide_round_up(admitted + 1, media_per_row) * roles
                            : util::divide_round_up(positive, columns) + util::divide_round_up(negative, columns);
            std::size_t const bag = roles + count;
            if (needed > rows || used_segments + bag > segments) break;
            for (std::size_t caption = 0; caption != count; ++caption) {
                listed_rows[batch, listed_captions + caption] = caption_rows[pair, caption];
                listed_key_rows[batch, listed_captions + caption] = caption_key_rows[pair, caption];
            }
            listed_captions += count, used_segments += bag;
            pair_starts[batch, 0, admitted + 1] = static_cast<util::u32_t>(used_segments);
            pair_starts[batch, 1, admitted + 1] = static_cast<util::u32_t>(listed_captions);
            anchor_cells = anchor, positive_cells = positive, negative_cells = negative;
        }
        if (admitted == 0)
            return util::expected_t::fail(util::status_code_t::unsupported_k, "batch {} of {} rows fits no whole pair",
                                          batch, rows);
        admitted_of[batch, 0] = admitted, admitted_of[batch, 1] = anchor_cells;
        admitted_of[batch, 2] = positive_cells, admitted_of[batch, 3] = negative_cells;
    }

    st::basic_vector<util::u64_t, util::gpu_alloc<util::u64_t>> drawn_on_gpu {
        util::gpu_alloc<util::u64_t> {util::native_stream(gpu_stream)}},
        listed_on_gpu {util::gpu_alloc<util::u64_t> {util::native_stream(gpu_stream)}},
        listed_keys_on_gpu {util::gpu_alloc<util::u64_t> {util::native_stream(gpu_stream)}};
    st::basic_vector<util::u32_t, util::gpu_alloc<util::u32_t>> starts_on_gpu {
        util::gpu_alloc<util::u32_t> {util::native_stream(gpu_stream)}};
    st::basic_vector<util::b8_t, util::gpu_alloc<util::b8_t>> prefixes {
        util::gpu_alloc<util::b8_t> {util::native_stream(gpu_stream)}};
    if (st::failed(drawn_on_gpu.resize(st::assume_uninitialized, drawn.size())) ||
        st::failed(listed_on_gpu.resize(st::assume_uninitialized, listed.size())) ||
        st::failed(listed_keys_on_gpu.resize(st::assume_uninitialized, listed_keys.size())) ||
        st::failed(starts_on_gpu.resize(st::assume_uninitialized, starts.size())) ||
        st::failed(prefixes.resize(st::assume_uninitialized,
                                   fu::max_of<std::size_t>(anchor_prefix_bytes + positive_prefix_bytes, 1u))))
        return util::expected_t::fail(util::status_code_t::out_of_memory_k, "pair index allocation failed ({} pairs)",
                                      total_pairs);
    util::b8r1_span_t const anchor_prefix {prefixes.data(), anchor_prefix_bytes};
    util::b8r1_span_t const positive_prefix {prefixes.data() + anchor_prefix_bytes, positive_prefix_bytes};
    util::expected_t uploaded = util::copy_host_to_device<util::u64_t>(
        std::span<util::u64_t const> {drawn}, std::span<util::u64_t> {drawn_on_gpu}, gpu_stream);
    if (uploaded)
        uploaded = util::copy_host_to_device<util::u64_t>(std::span<util::u64_t const> {listed},
                                                          std::span<util::u64_t> {listed_on_gpu}, gpu_stream);
    if (uploaded)
        uploaded = util::copy_host_to_device<util::u64_t>(std::span<util::u64_t const> {listed_keys},
                                                          std::span<util::u64_t> {listed_keys_on_gpu}, gpu_stream);
    if (uploaded)
        uploaded = util::copy_host_to_device<util::u32_t>(std::span<util::u32_t const> {starts},
                                                          std::span<util::u32_t> {starts_on_gpu}, gpu_stream);
    if (uploaded)
        uploaded = util::copy_host_to_device<util::b8_t>(
            std::as_bytes(std::span {anchor_prefix_.data(), anchor_prefix_bytes}), anchor_prefix, gpu_stream);
    if (uploaded)
        uploaded = util::copy_host_to_device<util::b8_t>(
            std::as_bytes(std::span {positive_prefix_.data(), positive_prefix_bytes}), positive_prefix, gpu_stream);
    if (!uploaded) return uploaded;

    // A media role decodes through the host-landed offsets; a text role packs on the device.
    column_view_t const positive_tape =
        media ? column_view_t {positives.payload, std::span<util::u64_t const> {positive_offsets}} : positives;
    column_view_t const negative_tape = media ? positive_tape : listed_negatives;
    util::u32_t const shape_width = modality_ == modality_t::image_k ? 2u : modality_ == modality_t::video_k ? 3u : 0u;
    // One scratch table row per role and one per caption: offsets, lengths, modalities and, for
    // images and videos, the positive and negative media shapes; every batch reuses them, one after
    // another in stream order.
    st::basic_vector<util::u32_t, util::gpu_alloc<util::u32_t>> offsets {
        util::gpu_alloc<util::u32_t> {util::native_stream(gpu_stream)}};
    st::basic_vector<util::u32_t, util::gpu_alloc<util::u32_t>> lengths {
        util::gpu_alloc<util::u32_t> {util::native_stream(gpu_stream)}};
    st::basic_vector<modality_t, util::gpu_alloc<modality_t>> modalities {
        util::gpu_alloc<modality_t> {util::native_stream(gpu_stream)}};
    st::basic_vector<util::u16_t, util::gpu_alloc<util::u16_t>> media_shapes {
        util::gpu_alloc<util::u16_t> {util::native_stream(gpu_stream)}};
    std::size_t const role_cells = roles * (pairs + 1) + caption_capacity + 1;
    if (st::failed(offsets.resize(st::assume_uninitialized, role_cells)) ||
        st::failed(lengths.resize(st::assume_uninitialized, role_cells)) ||
        st::failed(modalities.resize(st::assume_uninitialized, role_cells)) ||
        st::failed(media_shapes.resize(st::assume_uninitialized, fu::max_of<std::size_t>(2 * pairs * shape_width, 1u))))
        return util::expected_t::fail(util::status_code_t::out_of_memory_k, "pair table allocation failed ({} pairs)",
                                      pairs);
    util::u32r2_span_t const role_offsets {offsets.data(), roles, pairs + 1},
        role_lengths {lengths.data(), roles, pairs};
    nk::tensor_span<modality_t, 2> const role_modalities {modalities.data(), roles, pairs};
    std::size_t const caption_tables = roles * (pairs + 1);
    nk::tensor_span<util::u16_t, 3> const media_shape_tables {media_shapes.data(),
                                                              {std::size_t {2}, pairs, std::size_t {shape_width}}};
    for (std::size_t batch = 0; batch != unroll; ++batch) {
        multimodal_batch_on_gpu_t& loaded = batches[batch];
        if (loaded.tokens.extent(0) != rows || loaded.segment_lengths.extent(0) != segments)
            return util::expected_t::fail(util::status_code_t::unsupported_k, "batch {} differs from the first", batch);
        std::size_t const admitted = admitted_of[batch, 0], anchor_cells = admitted_of[batch, 1];
        std::size_t const positive_cells = admitted_of[batch, 2], negative_cells = admitted_of[batch, 3];
        std::size_t const admitted_captions = pair_starts[batch, 1, admitted];
        std::size_t const anchor_rows = util::divide_round_up(anchor_cells, columns);
        std::size_t positive_rows = rows - anchor_rows, negative_rows_count = 0;
        if (media && negatives) negative_rows_count = positive_rows - positive_rows / 2, positive_rows /= 2;
        if (!media) {
            positive_rows = util::divide_round_up(positive_cells, columns);
            negative_rows_count = util::divide_round_up(negative_cells, columns);
        }
        // The admitted prefix of a role's per-pair tables, each a contiguous row of its table.
        auto const drawn_of = [&](util::u64_t const* base, util::u32_t role) noexcept {
            return util::u64r1_view_t {base + (role * unroll + batch) * pairs, admitted};
        };
        auto const offsets_of = [&](util::u32_t role) noexcept {
            return util::u32r1_span_t {offsets.data() + role * (pairs + 1), admitted + 1};
        };
        auto const lengths_of = [&](util::u32_t role) noexcept {
            return util::u32r1_span_t {lengths.data() + role * pairs, admitted};
        };
        auto const modalities_of = [&](util::u32_t role) noexcept {
            return nk::tensor_span<modality_t, 1> {modalities.data() + role * pairs, admitted};
        };
        util::u32r1_span_t const caption_offsets {offsets.data() + caption_tables, admitted_captions + 1};
        util::u32r1_span_t const caption_lengths {lengths.data() + caption_tables, admitted_captions};
        nk::tensor_span<modality_t, 1> const caption_modalities {modalities.data() + caption_tables, admitted_captions};

        // Positives over the leading rows, negatives over the next, captions over the last ones.
        auto const fill_role = [&](util::u32_t role, std::size_t row_begin, std::size_t row_end, column_view_t tape,
                                   std::size_t shapes_row) noexcept -> expected_t {
            if (!media)
                return pack_tokens(tape, drawn_of(drawn_on_gpu.data(), role), positive_prefix,
                                   loaded.tokens[nk::range(row_begin, row_end), nk::slice], offsets_of(role),
                                   lengths_of(role), modalities_of(role), loaded.dropped.span(), gpu_stream);
            nk::tensor_span<util::u16_t, 2> const shapes_of_role = media_shape_tables[shapes_row, nk::slice];
            return decode(loaded, row_begin, row_end, tape, drawn_of(drawn.data(), role),
                          shapes_of_role[nk::range(std::size_t {0}, admitted), nk::slice], offsets_of(role),
                          lengths_of(role), modalities_of(role));
        };
        util::expected_t filled = fill_role(positive_role_k, 0, positive_rows, positive_tape, 0);
        if (filled && negatives)
            filled = fill_role(negative_role_k, positive_rows, positive_rows + negative_rows_count, negative_tape, 1);
        if (filled)
            filled = pack_tokens(
                anchors, util::u64r1_view_t {listed_on_gpu.data() + batch * caption_capacity, admitted_captions},
                anchor_prefix, loaded.tokens[nk::range(rows - anchor_rows, rows), nk::slice], caption_offsets,
                caption_lengths, caption_modalities, loaded.dropped.span(), gpu_stream);
        if (!filled) return filled;

        segment_shapes_span_t const shapes = modality_ == modality_t::image_k   ? loaded.image_shapes.span()
                                             : modality_ == modality_t::video_k ? loaded.video_shapes.span()
                                                                                : segment_shapes_span_t {};
        util::u32_t const anchor_begin = static_cast<util::u32_t>((rows - anchor_rows) * columns);
        util::u32_t const negative_begin = static_cast<util::u32_t>(positive_rows * columns);
        pair_tags_span_t_ tags;
        tags.modality = loaded.segment_modality.span();
        tags.bag = loaded.segment_bag.span();
        tags.role = loaded.segment_role.span();
        tags.prefix_length = loaded.segment_prefix_length.span();
        tags.key = loaded.segment_key.span();
        tags.side = loaded.segment_side.span();
        util::u32_t const* const batch_starts = starts_on_gpu.data() + batch * 2 * (pairs + 1);
        pair_bags_view_t_ bags;
        bags.segment_starts = util::u32r1_view_t {batch_starts, admitted + 1};
        bags.caption_starts = util::u32r1_view_t {batch_starts + pairs + 1, admitted + 1};
        bags.caption_keys = util::u64r1_view_t {listed_keys_on_gpu.data() + batch * caption_capacity,
                                                admitted_captions};
        if (util::expected_t paired = util::launch_kernel(
                &pair_segments_kernel_, dim3 {util::grid_size_for(segments), 1u, 1u},
                dim3 {util::kernel_block_size_default_k, 1u, 1u}, gpu_stream, util::u32r2_view_t {role_offsets},
                util::u32r2_view_t {role_lengths}, nk::tensor_view<modality_t, 2> {role_modalities},
                nk::tensor_view<util::u16_t, 3> {media_shape_tables}, util::u32r1_view_t {caption_offsets},
                util::u32r1_view_t {caption_lengths}, bags, anchor_begin, negative_begin,
                static_cast<util::u32_t>(anchor_prefix_bytes), static_cast<util::u32_t>(positive_prefix_bytes), sides_,
                loaded.segment_offsets.span(), loaded.segment_lengths.span(), tags, shapes,
                static_cast<util::u32_t>(anchor_begin + anchor_cells));
            !paired)
            return paired;
    }
    // The reservoir and scratch tables free stream-ordered, after every read this stream queued.
    return {};
}

util::expected_t paired_loader_parquet_t::fill(util::executor_stream_t& gpu_stream, nvjpeg_session_t& decoder,
                                               util::u32_t gpu_rank, util::u32_t ranks, util::u32_t training_step,
                                               std::span<multimodal_batch_on_gpu_t> batches) noexcept {
    if (modality_ != modality_t::image_k)
        return util::expected_t::fail(util::status_code_t::invalid_argument_k, "the {} column holds no images",
                                      positive_.view());
    return fill_(gpu_stream, gpu_rank, ranks, training_step, batches,
                 [&](multimodal_batch_on_gpu_t& loaded, std::size_t row_begin, std::size_t row_end, column_view_t tape,
                     util::u64r1_view_t drawn, segment_shapes_span_t shapes, util::u32r1_span_t offsets,
                     util::u32r1_span_t lengths, modality_span_t modalities) noexcept {
                     pixel_patches_span_t const pixels = loaded.images[nk::range(row_begin, row_end), nk::slice];
                     return decode_images(decoder, pool_, tape, drawn, {&shape_.image, 1}, pixels, shapes, offsets,
                                          lengths, modalities, loaded.dropped.span(), gpu_stream);
                 });
}

util::expected_t paired_loader_parquet_t::fill(util::executor_stream_t& gpu_stream, nvdec_session_t& decoder,
                                               util::u32_t gpu_rank, util::u32_t ranks, util::u32_t training_step,
                                               std::span<multimodal_batch_on_gpu_t> batches) noexcept {
    if (modality_ != modality_t::video_k)
        return util::expected_t::fail(util::status_code_t::invalid_argument_k, "the {} column holds no videos",
                                      positive_.view());
    return fill_(gpu_stream, gpu_rank, ranks, training_step, batches,
                 [&](multimodal_batch_on_gpu_t& loaded, std::size_t row_begin, std::size_t row_end, column_view_t tape,
                     util::u64r1_view_t drawn, segment_shapes_span_t shapes, util::u32r1_span_t offsets,
                     util::u32r1_span_t lengths, modality_span_t modalities) noexcept {
                     pixel_tubes_span_t const tubes = loaded.videos[nk::range(row_begin, row_end), nk::slice];
                     return decode_videos(decoder, pool_, tape, drawn, {&shape_.video, 1}, tubes, shapes, offsets,
                                          lengths, modalities, gpu_stream);
                 });
}

util::expected_t paired_loader_parquet_t::fill(util::executor_stream_t& gpu_stream, util::u32_t gpu_rank,
                                               util::u32_t ranks, util::u32_t training_step,
                                               std::span<multimodal_batch_on_gpu_t> batches) noexcept {
    if (modality_ != modality_t::audio_k && modality_ != modality_t::text_k)
        return util::expected_t::fail(util::status_code_t::invalid_argument_k,
                                      "the {} column holds no recordings or texts", positive_.view());
    // A text pair packs its positives in the fill itself and never calls the decode.
    return fill_(
        gpu_stream, gpu_rank, ranks, training_step, batches,
        [&](multimodal_batch_on_gpu_t& loaded, std::size_t row_begin, std::size_t row_end, column_view_t tape,
            util::u64r1_view_t drawn, segment_shapes_span_t, util::u32r1_span_t offsets, util::u32r1_span_t lengths,
            modality_span_t modalities) noexcept {
            audio_samples_span_t const samples = loaded.audio_samples[nk::range(row_begin, row_end), nk::slice];
            return decode_audios(pool_, tape, drawn, {&shape_.audio, 1}, samples, offsets, lengths, modalities,
                                 loaded.dropped.span(), gpu_stream);
        });
}
