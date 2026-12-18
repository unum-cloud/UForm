/**
 *  @file tools/checkup.hpp
 *  @author Ash Vardanian
 *  @date December 18, 2026
 *  @brief A checkpoint's self-check through the C interface alone: generated inputs of every
 *      modality, the invariants their embeddings keep, and the geometry those embeddings span.
 *
 *  Each modality the model serves encodes @c batch generated items into Float32 rows and keeps
 *  four invariants, a fifth beside a reference model, each printed as one @c PASS or @c FAIL line:
 *
 *  - @c finite: every row is finite.
 *  - @c repeat: the batch encoded again on the same executor gives every row bitwise.
 *  - @c packing: each row of the batch, and of the batch in reverse, is nearer by cosine to its own
 *    item encoded alone than to any other item alone, and no two items share a row bitwise.
 *  - @c influence: maximally changing an item's last byte, the patch at its center or its last
 *    frame changes its row encoded alone, unless that item was truncated, and a text is truncated
 *    exactly when it is longer than the context the model describes.
 *  - @c gpu: each row is nearer its own item's row from the reference model than any other's.
 *
 *  Only nearest neighbours gate where the arithmetic may differ, as alone and batched may. The
 *  drift printed beside them, the largest difference over the row's largest magnitude in BFloat16
 *  units of 2 ^ -8, never does. A modality the model lacks prints a @c SKIP line, and so does
 *  video, whose clips the verbs take only encoded.
 *
 *  A diagnostics line per modality follows: the effective rank of the batch's unit rows, the
 *  exponent of the entropy of their normalized singular values over @c min(batch,dimensions);
 *  their mean pairwise cosine and its spread; and for each Matryoshka prefix, halving the
 *  dimensions while a multiple of 8, the share of rows whose nearest neighbour matches the full
 *  width's. Every sum runs in Float64 in a fixed order.
 *
 *  Texts are printable bytes: one empty, three of one less than the context, the context and one
 *  more, the rest any length up to that. Images are RGB sums of low-frequency cosines in five
 *  aspects, and recordings are chirps of up to one frame past the context. Every value derives
 *  from @c splitmix64_hash_t over @b (modality,item) or @b (modality,item,index) , so every run
 *  encodes the same items.
 */
#pragma once

#include <cmath>   // `std::cos`, `std::sin`, `std::sqrt`, `std::ceil`, `std::lround`, `std::exp`, `std::isfinite`
#include <cstddef> // `std::size_t`
#include <cstdint> // `std::uint8_t`, `std::uint32_t`, `std::uint64_t`
#include <cstring> // `std::memcpy`, `std::memcmp`

#include <limits>      // `std::numeric_limits` — the off-diagonal mass before the first sweep
#include <numbers>     // `std::numbers::pi`
#include <string_view> // `std::string_view` — a formatted buffer's text

#include <fmt/format.h> // `fmt::println`, `fmt::memory_buffer`

#include "uform/uform.h"             // the encode verbs and `uform_model_describe`
#include "uform/utilities/types.hpp" // `splitmix64_hash_t`, the one hasher every input derives from

namespace unum::uform::tools {

namespace fu = ashvardanian::forkunion;
namespace nk = ashvardanian::numkong;
namespace st = ashvardanian::smashtable;

/** Copies @p bytes of a call's outputs at @p outputs into @p host , answering whether it could. */
using copy_outputs_t = bool (*)(void* host, void const* outputs, std::size_t bytes) noexcept;

/** A loaded model, the executor its calls run on, the arena they land in, and how host code reads
 *  that arena: a @c NULL copy reads it in place. */
struct checkup_model_t {
    uform_model_t model = nullptr;
    uform_executor_t executor = nullptr;
    uform_arena_t arena = nullptr;
    copy_outputs_t copy = nullptr;
};

enum class checkup_modality_t { text_k, image_k, audio_k };

inline constexpr char const* checkup_modality_names_k[] = {"text", "image", "audio"};

/** Samples per second of every generated recording. */
inline constexpr std::uint32_t checkup_sample_rate_k = 16000;

/** Generated items as their encode verb's tape lays them out: bytes of text or RGB pixels, or
 *  samples, with one more offset than items, and each image's extent. */
struct checkup_items_t {
    checkup_modality_t modality = checkup_modality_t::text_k;
    st::basic_vector<std::uint8_t> bytes {};
    st::basic_vector<float> samples {};
    st::basic_vector<std::size_t> offsets {};
    st::basic_vector<std::uint32_t> heights {}, widths {};

    [[nodiscard]] std::size_t count() const noexcept { return offsets.empty() ? 0 : offsets.size() - 1; }
    [[nodiscard]] std::size_t first(std::size_t item) const noexcept { return offsets[item]; }
    [[nodiscard]] std::size_t length(std::size_t item) const noexcept { return offsets[item + 1] - offsets[item]; }

    /** Appends one item of @p length elements, left for the caller to fill. */
    [[nodiscard]] bool open(std::size_t length) noexcept {
        if (offsets.empty() && failed(offsets.push_back(std::size_t {0}))) return false;
        std::size_t const end = offsets[offsets.size() - 1] + length;
        if (failed(offsets.push_back(std::size_t {end}))) return false;
        return modality == checkup_modality_t::audio_k ? !failed(samples.resize(st::assume_uninitialized, end))
                                                       : !failed(bytes.resize(st::assume_uninitialized, end));
    }
};

/** Rows one encode landed, in Float32 on the host, and what its stats reported. */
struct checkup_rows_t {
    st::basic_vector<float> values {};
    std::size_t truncated = 0, tokens = 0;
};

/** The checks a checkup finished of all it runs, which every encode reports in place of its items,
 *  and whether the caller's handler asked to stop. */
struct checkup_progress_t {
    uform_progress_t outer {};
    std::size_t done = 0, total = 0;
    bool cancelled = false;
};

inline uform_continuation_t checkup_tick_(std::size_t, std::size_t, void* state) noexcept {
    checkup_progress_t& progress = *static_cast<checkup_progress_t*>(state);
    if (progress.outer.callback &&
        progress.outer.callback(progress.done, progress.total, progress.outer.state) == uform_cancel_k)
        progress.cancelled = true;
    return progress.cancelled ? uform_cancel_k : uform_continue_k;
}

/** Encodes @p count items of @p items from @p first in one forward on @p on into @p rows . */
[[nodiscard]] inline uform_outcome_t checkup_encode_(checkup_model_t const& on, checkup_items_t const& items,
                                                     std::size_t first, std::size_t count, checkup_progress_t& progress,
                                                     checkup_rows_t& rows) noexcept {
    uform_outcome_t outcome {};
    uform_rows_view_t embeddings {};
    uform_progress_t const ticks {checkup_tick_, &progress, 1}; // one step, one slice, one forward
    if (items.modality == checkup_modality_t::text_k) {
        uform_text_encode_stats_t stats {};
        uform_text_encode_t arguments {.model = on.model,
                                       .executor = on.executor,
                                       .outcome = &outcome,
                                       .count = count,
                                       .texts = {items.bytes.data(), items.offsets.data() + first, uform_scalar_u8_k},
                                       .embeddings = &embeddings,
                                       .arena = on.arena,
                                       .outputs_scalar = uform_scalar_f32_k,
                                       .progress = ticks,
                                       .stats = &stats};
        uform_text_encode(&arguments);
        rows.truncated = stats.truncated, rows.tokens = stats.tokens;
    }
    else if (items.modality == checkup_modality_t::image_k) {
        uform_image_encode_stats_t stats {};
        uform_image_encode_pixels_t arguments {
            .model = on.model,
            .executor = on.executor,
            .outcome = &outcome,
            .count = count,
            .pixels = {items.bytes.data(), items.offsets.data() + first, uform_scalar_u8_k},
            .heights = items.heights.data() + first,
            .widths = items.widths.data() + first,
            .embeddings = &embeddings,
            .arena = on.arena,
            .outputs_scalar = uform_scalar_f32_k,
            .progress = ticks,
            .stats = &stats};
        uform_image_encode_pixels(&arguments);
        rows.truncated = stats.truncated, rows.tokens = stats.tokens;
    }
    else {
        uform_audio_encode_stats_t stats {};
        uform_audio_encode_samples_t arguments {
            .model = on.model,
            .executor = on.executor,
            .outcome = &outcome,
            .count = count,
            .samples = {items.samples.data(), items.offsets.data() + first, uform_scalar_f32_k},
            .sample_rate = checkup_sample_rate_k,
            .embeddings = &embeddings,
            .arena = on.arena,
            .outputs_scalar = uform_scalar_f32_k,
            .progress = ticks,
            .stats = &stats};
        uform_audio_encode_samples(&arguments);
        rows.truncated = stats.truncated, rows.tokens = stats.tokens;
    }
    if (outcome.status != uform_status_success_k) return outcome;
    std::size_t const dimensions = embeddings.columns, row_bytes = dimensions * sizeof(float);
    if (failed(rows.values.resize(st::assume_uninitialized, count * dimensions)))
        return {uform_status_out_of_memory_k, "The checkup's rows do not fit in memory"};
    for (std::size_t row = 0; row != count; ++row) {
        float* const target = rows.values.data() + row * dimensions;
        void const* const source = static_cast<char const*>(embeddings.data) + row * embeddings.stride;
        bool const copied = on.copy ? on.copy(target, source, row_bytes)
                                    : (std::memcpy(target, source, row_bytes), true);
        if (!copied) return {uform_status_device_k, "The checkup could not copy its rows to the host"};
    }
    return outcome;
}

/** Appends @p count generated items onto @p items , their lengths around @p context tokens of
 *  @p frame elements each. */
[[nodiscard]] inline bool checkup_generate_(checkup_items_t& items, std::size_t count, std::size_t context,
                                            std::size_t frame) noexcept {
    constexpr utilities::splitmix64_hash_t hash {};
    constexpr double tau = 2 * std::numbers::pi, unit = 0x1.0p-64;
    constexpr std::uint32_t aspects[5][2] = {{96, 96}, {128, 96}, {96, 128}, {160, 90}, {90, 160}};
    auto const key = static_cast<std::uint64_t>(items.modality);
    for (std::size_t item = 0; item != count; ++item) {
        std::size_t const begin = items.bytes.size() + items.samples.size();
        if (items.modality == checkup_modality_t::image_k) {
            std::uint32_t const width = aspects[item % 5][0], height = aspects[item % 5][1];
            if (failed(items.widths.push_back(std::uint32_t {width})) ||
                failed(items.heights.push_back(std::uint32_t {height})) ||
                !items.open(std::size_t {width} * height * 3))
                return false;
            // Per channel, three cosines of up to three cycles a side, each a third of the range.
            double waves[3][3][3];
            for (std::size_t wave = 0; wave != 9; ++wave) {
                std::uint64_t const drawn = hash(key, item, wave);
                waves[wave / 3][wave % 3][0] = tau * double(drawn % 4) / width;
                waves[wave / 3][wave % 3][1] = tau * double(drawn / 4 % 4) / height;
                waves[wave / 3][wave % 3][2] = tau * double(drawn) * unit;
            }
            std::uint8_t* pixel = items.bytes.data() + begin;
            for (std::uint32_t row = 0; row != height; ++row)
                for (std::uint32_t column = 0; column != width; ++column)
                    for (auto const& channel : waves) {
                        double value = 127.5;
                        for (auto const& wave : channel)
                            value += 127.5 / 3 * std::cos(wave[0] * column + wave[1] * row + wave[2]);
                        *pixel++ = static_cast<std::uint8_t>(std::lround(value));
                    }
            continue;
        }
        // The empty item and the three around the context come first, the rest up to them.
        std::size_t const length = item == 0  ? 0
                                   : item < 4 ? (context + item - 2) * frame
                                              : 1 + hash(key, item) % ((context + 1) * frame);
        if (!items.open(length)) return false;
        if (items.modality == checkup_modality_t::text_k) {
            for (std::size_t index = 0; index != length; ++index)
                items.bytes[begin + index] = static_cast<std::uint8_t>(' ' + hash(key, item, index) % 95);
            continue;
        }
        double const nyquist = checkup_sample_rate_k / 2.0, seconds = double(length) / checkup_sample_rate_k;
        double const start = double(hash(key, item, 0)) * unit * nyquist,
                     end = double(hash(key, item, 1)) * unit * nyquist;
        for (std::size_t index = 0; index != length; ++index) {
            double const time = double(index) / checkup_sample_rate_k;
            double const phase = tau * (start * time + (end - start) * time * time / (2 * seconds));
            items.samples[begin + index] = static_cast<float>(std::sin(phase));
        }
    }
    return true;
}

/** Appends item @p item of @p source onto @p target , of the same modality. */
[[nodiscard]] inline bool checkup_append_(checkup_items_t& target, checkup_items_t const& source,
                                          std::size_t item) noexcept {
    std::size_t const first = source.first(item), length = source.length(item);
    std::size_t const begin = target.bytes.size() + target.samples.size();
    if (!source.widths.empty() && (failed(target.widths.push_back(std::uint32_t {source.widths[item]})) ||
                                   failed(target.heights.push_back(std::uint32_t {source.heights[item]}))))
        return false;
    if (!target.open(length)) return false;
    if (length && !source.bytes.empty()) std::memcpy(target.bytes.data() + begin, source.bytes.data() + first, length);
    if (length && !source.samples.empty())
        std::memcpy(target.samples.data() + begin, source.samples.data() + first, length * sizeof(float));
    return true;
}

/** What @ref checkup_match_ found: the rows nearest their own, and the largest drift. */
struct checkup_match_t {
    std::size_t own = 0;
    double drift = 0;
};

/** How many of @p count rows at @p tested are nearer by cosine to their own row at @p reference
 *  than to any other, a bitwise copy always nearest, and the largest drift of a row from its own
 *  in BFloat16 units of that row's largest magnitude. @p reversed pairs row @c i with the last but
 *  @c i of the reference. */
[[nodiscard]] inline checkup_match_t checkup_match_(float const* tested, float const* reference, std::size_t count,
                                                    std::size_t dimensions, bool reversed = false) noexcept {
    auto const cosine = [dimensions](float const* first, float const* second) noexcept {
        double dot = 0, first_norm = 0, second_norm = 0;
        for (std::size_t column = 0; column != dimensions; ++column)
            dot += double(first[column]) * second[column], first_norm += double(first[column]) * first[column],
                second_norm += double(second[column]) * second[column];
        return first_norm && second_norm ? dot / std::sqrt(first_norm * second_norm) : 0.0;
    };
    checkup_match_t match;
    for (std::size_t row = 0; row != count; ++row) {
        float const* const own = reference + (reversed ? count - 1 - row : row) * dimensions;
        float const* const values = tested + row * dimensions;
        double difference = 0, magnitude = 0;
        for (std::size_t column = 0; column != dimensions; ++column)
            difference = fu::max_of(difference, std::fabs(double(values[column]) - own[column])),
            magnitude = fu::max_of(magnitude, std::fabs(double(own[column])));
        if (magnitude) match.drift = fu::max_of(match.drift, difference / magnitude * 256);
        if (std::memcmp(values, own, dimensions * sizeof(float)) == 0) {
            ++match.own;
            continue;
        }
        double const closeness = cosine(values, own);
        bool nearest = true;
        for (std::size_t other = 0; nearest && other != count; ++other) {
            float const* const candidate = reference + other * dimensions;
            if (candidate != own) nearest = cosine(values, candidate) < closeness;
        }
        match.own += nearest;
    }
    return match;
}

/** Leaves the eigenvalues of the symmetric @p matrix on its diagonal through Jacobi rotations of
 *  each pair in turn, sweeping while a sweep still shrinks the off-diagonal mass. */
inline void checkup_eigenvalues_(nk::tensor_span<double, 2> matrix) noexcept {
    std::size_t const size = matrix.extent(0);
    for (double previous = std::numeric_limits<double>::infinity();;) {
        double mass = 0;
        for (std::size_t first = 0; first != size; ++first)
            for (std::size_t second = first + 1; second != size; ++second)
                mass += matrix[first, second] * matrix[first, second];
        if (mass == 0 || !(mass < previous)) return;
        previous = mass;
        for (std::size_t first = 0; first != size; ++first)
            for (std::size_t second = first + 1; second != size; ++second) {
                double const coupling = matrix[first, second];
                if (coupling == 0) continue;
                double const theta = (matrix[second, second] - matrix[first, first]) / (2 * coupling);
                double const tangent = (theta < 0 ? -1.0 : 1.0) / (std::fabs(theta) + std::sqrt(theta * theta + 1));
                double const cosine = 1 / std::sqrt(tangent * tangent + 1), sine = tangent * cosine;
                for (std::size_t other = 0; other != size; ++other) {
                    double const left = matrix[other, first], right = matrix[other, second];
                    matrix[other, first] = cosine * left - sine * right;
                    matrix[other, second] = sine * left + cosine * right;
                }
                for (std::size_t other = 0; other != size; ++other) {
                    double const left = matrix[first, other], right = matrix[second, other];
                    matrix[first, other] = cosine * left - sine * right;
                    matrix[second, other] = sine * left + cosine * right;
                }
            }
    }
}

/** Prints the geometry of @p count rows of @p dimensions at @p rows , leaving out the zero rows of
 *  empty items: effective rank, pairwise cosines and Matryoshka prefix agreement. */
[[nodiscard]] inline bool checkup_geometry_(char const* name, float const* rows, std::size_t count,
                                            std::size_t dimensions) noexcept {
    st::basic_vector<double> units, gram, scatter;
    std::size_t kept = 0;
    if (failed(units.resize(st::assume_uninitialized, count * dimensions))) return false;
    for (std::size_t row = 0; row != count; ++row) {
        float const* const values = rows + row * dimensions;
        double norm = 0;
        for (std::size_t column = 0; column != dimensions; ++column) norm += double(values[column]) * values[column];
        if (!norm) continue;
        double* const unit = units.data() + kept++ * dimensions;
        for (std::size_t column = 0; column != dimensions; ++column) unit[column] = values[column] / std::sqrt(norm);
    }
    if (kept < 2) return fmt::println("{:>9}: {} nonzero rows span no geometry", name, kept), true;
    std::size_t const spanned = fu::min_of(kept, dimensions);
    if (failed(gram.resize(st::assume_uninitialized, kept * kept)) ||
        failed(scatter.resize(st::assume_uninitialized, spanned * spanned)))
        return false;
    nk::tensor_view<double, 2> const unit_rows {units.data(), kept, dimensions};
    nk::tensor_span<double, 2> const cosines {gram.data(), kept, kept};
    double sum = 0, squares = 0;
    for (std::size_t first = 0; first != kept; ++first)
        for (std::size_t second = 0; second != kept; ++second) {
            double dot = 0;
            for (std::size_t column = 0; column != dimensions; ++column)
                dot += unit_rows[first, column] * unit_rows[second, column];
            cosines[first, second] = dot;
            if (first < second) sum += dot, squares += dot * dot;
        }
    double const pairs = double(kept) * double(kept - 1) / 2, mean = sum / pairs;
    double const spread = std::sqrt(fu::max_of(squares / pairs - mean * mean, 0.0));

    // The rows' nonzero singular values are the square roots of the eigenvalues of either Gram.
    nk::tensor_span<double, 2> const covariance {scatter.data(), spanned, spanned};
    for (std::size_t first = 0; first != spanned; ++first)
        for (std::size_t second = 0; second != spanned; ++second) {
            double dot = 0;
            if (kept <= dimensions) dot = cosines[first, second];
            else
                for (std::size_t row = 0; row != kept; ++row) dot += unit_rows[row, first] * unit_rows[row, second];
            covariance[first, second] = dot;
        }
    checkup_eigenvalues_(covariance);
    double total = 0, entropy = 0;
    for (std::size_t index = 0; index != spanned; ++index)
        total += std::sqrt(fu::max_of(double(covariance[index, index]), 0.0));
    for (std::size_t index = 0; index != spanned; ++index) {
        double const share = std::sqrt(fu::max_of(double(covariance[index, index]), 0.0)) / total;
        if (share > 0) entropy -= share * std::log(share);
    }

    auto const nearest = [&](std::size_t query, std::size_t prefix) noexcept {
        std::size_t best = query == 0 ? 1 : 0;
        double best_cosine = -std::numeric_limits<double>::infinity(), query_norm = 0;
        for (std::size_t column = 0; column != prefix; ++column)
            query_norm += unit_rows[query, column] * unit_rows[query, column];
        for (std::size_t other = 0; other != kept; ++other) {
            if (other == query) continue;
            double dot = 0, norm = 0;
            for (std::size_t column = 0; column != prefix; ++column)
                dot += unit_rows[query, column] * unit_rows[other, column],
                    norm += unit_rows[other, column] * unit_rows[other, column];
            double const cosine = query_norm && norm ? dot / std::sqrt(query_norm * norm) : 0.0;
            if (cosine > best_cosine) best = other, best_cosine = cosine;
        }
        return best;
    };
    std::size_t prefixes[64], prefixes_count = 0;
    for (std::size_t prefix = dimensions / 2; prefix && prefix % 8 == 0; prefix /= 2)
        prefixes[prefixes_count++] = prefix;
    fmt::memory_buffer widths, shares;
    for (std::size_t index = prefixes_count; index-- != 0;) {
        std::size_t agreed = 0;
        for (std::size_t query = 0; query != kept; ++query)
            agreed += nearest(query, prefixes[index]) == nearest(query, dimensions);
        fmt::format_to(fmt::appender(widths), "{}{}", widths.size() ? "/" : "", prefixes[index]);
        fmt::format_to(fmt::appender(shares), "{}{:.2f}", shares.size() ? "/" : "", double(agreed) / kept);
    }
    fmt::println("{:>9}: rank {:.2f} | cos {:.2f} ± {:.2f} | prefix {} kept {}", name, std::exp(entropy) / spanned,
                 mean, spread, std::string_view {widths.begin(), widths.end()},
                 std::string_view {shares.begin(), shares.end()});
    return true;
}

/** Runs every check of @p modality on @p tested , printing a line each, and clears @p passed at any
 *  failure. */
inline void checkup_modality_(checkup_model_t const& tested, checkup_model_t const* reference,
                              checkup_modality_t modality, std::size_t batch, std::size_t context,
                              checkup_progress_t& progress, bool& passed) noexcept {
    char const* const name = checkup_modality_names_k[static_cast<std::size_t>(modality)];
    checkup_items_t items {modality}, reversed {modality}, changed {modality}, probe {modality};
    checkup_rows_t batched, again, alone, solo, mirrored, moved, host;
    st::basic_vector<std::size_t> cut, spans;
    auto const fail = [&](char const* check, char const* message) noexcept {
        if (!progress.cancelled) fmt::println("FAIL {} {}: {}", check, name, message);
        passed = false;
    };
    auto const encoded = [&](char const* check, checkup_model_t const& on, checkup_items_t const& from,
                             std::size_t first, std::size_t count, checkup_rows_t& rows) noexcept {
        uform_outcome_t const outcome = checkup_encode_(on, from, first, count, progress, rows);
        if (outcome.status != uform_status_success_k) fail(check, outcome.message);
        return outcome.status == uform_status_success_k;
    };
    auto const supported = [&](checkup_items_t const& from, std::size_t first, std::size_t count,
                               checkup_rows_t& rows) noexcept {
        uform_outcome_t const outcome = checkup_encode_(tested, from, first, count, progress, rows);
        if (outcome.status == uform_status_unsupported_k) fmt::println("SKIP {}: {}", name, outcome.message);
        else if (outcome.status != uform_status_success_k) fail("encode", outcome.message);
        return outcome.status == uform_status_success_k;
    };

    // The C interface names no frame length, so the probe's second item, a second long, gauges it.
    std::size_t frame = 1;
    if (modality == checkup_modality_t::audio_k) {
        if (!checkup_generate_(probe, 2, checkup_sample_rate_k + 1, 1)) return fail("encode", "out of memory");
        if (!supported(probe, 1, 1, alone)) return;
        frame = fu::max_of<std::size_t>(checkup_sample_rate_k / fu::max_of<std::size_t>(alone.tokens, 1), 1);
    }
    if (!checkup_generate_(items, batch, context, frame)) return fail("encode", "out of memory");
    std::size_t const count = items.count();
    if (!supported(items, 0, count, batched)) return;
    std::size_t const dimensions = batched.values.size() / count, row_bytes = dimensions * sizeof(float);
    auto const row_of = [dimensions](checkup_rows_t const& rows, std::size_t row) noexcept {
        return rows.values.data() + row * dimensions;
    };
    auto const verdict = [&](std::size_t failures) noexcept {
        passed = passed && failures == 0, ++progress.done;
        return failures == 0 ? "PASS" : "FAIL";
    };

    std::size_t finite = 0;
    for (std::size_t row = 0; row != count; ++row) {
        float const* const values = row_of(batched, row);
        bool row_finite = true;
        for (std::size_t column = 0; column != dimensions; ++column)
            row_finite = row_finite && std::isfinite(values[column]);
        finite += row_finite;
    }
    fmt::println("{} finite {}: {} of {} rows finite", verdict(count - finite), name, finite, count);

    if (!encoded("repeat", tested, items, 0, count, again)) return;
    std::size_t repeated = 0;
    for (std::size_t row = 0; row != count; ++row)
        repeated += std::memcmp(row_of(batched, row), row_of(again, row), row_bytes) == 0;
    fmt::println("{} repeat {}: {} of {} rows bitwise equal", verdict(count - repeated), name, repeated, count);

    if (failed(solo.values.resize(st::assume_uninitialized, count * dimensions)) ||
        failed(cut.resize(st::assume_uninitialized, count)) || failed(spans.resize(st::assume_uninitialized, count)))
        return fail("packing", "out of memory");
    for (std::size_t item = 0; item != count; ++item) {
        if (!encoded("packing", tested, items, item, 1, alone)) return;
        std::memcpy(solo.values.data() + item * dimensions, alone.values.data(), row_bytes);
        cut[item] = alone.truncated, spans[item] = alone.tokens;
    }
    for (std::size_t item = count; item-- != 0;)
        if (!checkup_append_(reversed, items, item)) return fail("packing", "out of memory");
    if (!encoded("packing", tested, reversed, 0, count, mirrored)) return;
    checkup_match_t const packed = checkup_match_(batched.values.data(), solo.values.data(), count, dimensions);
    checkup_match_t const flipped = checkup_match_(mirrored.values.data(), solo.values.data(), count, dimensions, true);
    std::size_t twins = 0;
    for (std::size_t row = 0; row != count; ++row)
        for (std::size_t other = 0; other != count; ++other)
            if (other != row && std::memcmp(row_of(batched, row), row_of(batched, other), row_bytes) == 0) {
                ++twins;
                break;
            }
    std::size_t const own = fu::min_of(packed.own, flipped.own);
    fmt::println("{} packing {}: {} of {} rows nearest their own, {} bitwise twins, drift {:.1f} bf16-ulp",
                 verdict(count - own + twins), name, own, count, twins, fu::max_of(packed.drift, flipped.drift));

    for (std::size_t item = 0; item != count; ++item)
        if (!checkup_append_(changed, items, item)) return fail("influence", "out of memory");
    std::size_t eligible = 0, shifted = 0, truncated = 0, misjudged = 0;
    for (std::size_t item = 0; item != count; ++item) {
        std::size_t const first = items.first(item), length = items.length(item);
        // Every byte is a token, so a text is cut exactly when it outgrows the described context.
        misjudged += modality == checkup_modality_t::text_k && (cut[item] != 0) != (length > context);
        if (!length) continue;
        // An image's center survives its centered crop, so only text and audio cut what changes.
        if (modality != checkup_modality_t::image_k && cut[item]) {
            ++truncated;
            continue;
        }
        if (modality == checkup_modality_t::text_k) changed.bytes[first + length - 1] ^= 0x80;
        else if (modality == checkup_modality_t::audio_k)
            for (std::size_t index = length - utilities::divide_round_up(length, spans[item]); index != length; ++index)
                changed.samples[first + index] = 0;
        else {
            std::size_t const width = items.widths[item], height = items.heights[item];
            double const side = std::sqrt(double(spans[item]));
            std::size_t const patch_width = std::size_t(std::ceil(width / side)),
                              patch_height = std::size_t(std::ceil(height / side));
            std::size_t const top = (height - patch_height) / 2, left = (width - patch_width) / 2;
            for (std::size_t row = top; row != top + patch_height; ++row) {
                std::uint8_t* const begin = changed.bytes.data() + first + (row * width + left) * 3;
                for (std::uint8_t* value = begin; value != begin + patch_width * 3; ++value) *value = 255 - *value;
            }
        }
        if (!encoded("influence", tested, changed, item, 1, moved)) return;
        ++eligible;
        shifted += std::memcmp(moved.values.data(), row_of(solo, item), row_bytes) != 0;
    }
    char const* const influenced = verdict(eligible - shifted + misjudged);
    if (modality == checkup_modality_t::text_k)
        fmt::println("{} influence {}: {} of {} rows moved, {} truncated, {} against the context of {}", influenced,
                     name, shifted, eligible, truncated, misjudged, context);
    else
        fmt::println("{} influence {}: {} of {} rows moved, {} truncated", influenced, name, shifted, eligible,
                     truncated);

    if (reference) {
        if (!encoded("gpu", *reference, items, 0, count, host)) return;
        checkup_match_t const parity = checkup_match_(batched.values.data(), host.values.data(), count, dimensions);
        fmt::println("{} gpu {}: {} of {} rows nearest their own, drift {:.1f} bf16-ulp", verdict(count - parity.own),
                     name, parity.own, count, parity.drift);
    }
    if (!checkup_geometry_(name, batched.values.data(), count, dimensions)) fail("geometry", "out of memory");
}

/**
 *  @brief Checks the embeddings of every modality @p tested serves on @p batch generated items,
 *      printing one line per check and a diagnostics line per modality.
 *  @param[in] reference The @b optional same checkpoint on the host, which @p tested must match.
 *  @param[in] progress Called with the checks done during every encode; a cancel stops the checkup
 *      once that encode returns.
 *  @return Whether every invariant held and every call succeeded.
 */
[[nodiscard]] inline bool checkup(checkup_model_t const& tested, checkup_model_t const* reference, std::size_t batch,
                                  uform_progress_t progress) noexcept {
    uform_outcome_t outcome {};
    uform_model_description_t description {};
    uform_model_describe_t describe {.model = tested.model,
                                     .executor = tested.executor,
                                     .outcome = &outcome,
                                     .description = &description};
    uform_model_describe(&describe);
    if (outcome.status != uform_status_success_k) return fmt::println("FAIL describe: {}", outcome.message), false;
    std::size_t const checks = reference ? 5 : 4;
    checkup_progress_t ticks {progress, 0, 3 * checks};
    bool passed = true;
    for (checkup_modality_t modality :
         {checkup_modality_t::text_k, checkup_modality_t::image_k, checkup_modality_t::audio_k}) {
        std::size_t const next = ticks.done + checks;
        checkup_modality_(tested, reference, modality, batch, description.context, ticks, passed);
        if (ticks.cancelled) return false;
        ticks.done = next;
    }
    fmt::println("SKIP video: clips need encoded input");
    return passed;
}

} // namespace unum::uform::tools
