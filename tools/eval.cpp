/**
 *  @file tools/eval.cpp
 *  @author Ash Vardanian
 *  @date October 21, 2026
 *  @brief The evaluation binary: checks a checkpoint's embeddings or calibrates its choice head
 *      through the C interface.
 *
 *  It loads a checkpoint <tt>uform_base --checkpoint</tt> wrote onto the host, or with @c --gpu into that
 *  device's VRAM. With @c --calibrate it fits each question type's inverse temperature of the
 *  choice head on the held-out choices that JSON-lines file lists, prints each group's negative
 *  log-likelihood and the top-choice calibration error before and after, and writes the checkpoint
 *  again at @c --output with them as @c choices.inverse_temperatures . Without it, it runs the
 *  checkup of @c checkup.hpp on @c --batch generated items per modality, with @c --gpu against a
 *  copy loaded onto the host, and exits with 1 once an invariant fails.
 *
 *  Scoring and checking print, at most once a second, the choices scored or the checks done. The
 *  first SIGINT or SIGTERM stops either between calls: it prints the phase it stopped in, writes no
 *  calibrated checkpoint, and exits with 130.
 */
#include <cmath>   // `std::exp`, `std::log`, `std::sqrt`
#include <csignal> // `std::signal`, `SIGINT`, `SIGTERM`
#include <cstdint> // `std::uint32_t`
#include <cstdio>  // `std::fopen`, `std::fread`
#include <cstring> // `std::memcpy`

#include <array>            // `std::array` - the flag table
#include <initializer_list> // `std::initializer_list`
#include <limits>           // `std::numeric_limits` — the peak a softmax starts below
#include <span>             // `std::span`
#include <string_view>      // `std::string_view`

#include <cuda.h>       // `cuMemcpyDtoH`
#include <fmt/format.h> // `fmt::println`
#include <yyjson.h>     // `yyjson_read`

#include <forkunion/types.hpp>         // `fu::min_of`, `fu::max_of`
#include <smashtable/basic_vector.hpp> // `basic_vector` — every growable table here

#include "uform/encode.h"
#include "uform/model.h"
#include "uform/types.h"

#include "uform/utilities/safetensors_format.hpp" // `checkpoint_to_load_t`, `checkpoint_to_save_t` — the calibrated copy

#include "arguments.hpp" // `flag_t`, `parse_or_exit`, `stop_requested`, `verb_phase_t`
#include "checkup.hpp"   // `checkup`, `checkup_model_t`

namespace fu = ashvardanian::forkunion;
namespace st = ashvardanian::smashtable;
namespace util = unum::uform::utilities;
using namespace unum::uform::tools;

/** Append @p count trivially copyable @p items onto @p values , or report the refusal. */
template <typename value_type_>
[[nodiscard]] static bool append_(st::basic_vector<value_type_>& values, std::span<value_type_ const> items) noexcept {
    std::size_t const size = values.size();
    if (st::failed(values.resize(st::assume_uninitialized, size + items.size()))) return false;
    if (!items.empty()) std::memcpy(values.data() + size, items.data(), items.size_bytes());
    return true;
}

/** Strings end to end with one more offset than strings, as a @c uform_tape_view_t
 *  lays them out. */
struct strings_t {
    st::basic_vector<char> bytes {};
    st::basic_vector<std::size_t> offsets {};

    /** Append one string made of @p parts in order. */
    [[nodiscard]] bool append(std::initializer_list<std::string_view> parts) noexcept {
        if (offsets.empty() && st::failed(offsets.push_back(std::size_t {0}))) return false;
        for (std::string_view part : parts)
            if (!append_<char>(bytes, std::span<char const> {part})) return false;
        return !st::failed(offsets.push_back(bytes.size()));
    }
    [[nodiscard]] std::size_t count() const noexcept { return offsets.empty() ? 0 : offsets.size() - 1; }
};

/** The model, the executor it runs on, the arena every call rewinds, and on a GPU the primary
 *  context its outputs copy out through. */
struct encoder_t {
    uform_executor_t executor = nullptr;
    uform_arena_t arena = nullptr;
    uform_model_t model = nullptr;
    CUcontext context = nullptr;
    std::size_t batch = 256, threads = 0;
};

/** Read @p path whole onto the end of @p bytes . */
[[nodiscard]] static bool read_file_(std::string_view path, st::basic_vector<std::uint8_t>& bytes) noexcept {
    char terminated[4096];
    if (path.size() >= sizeof(terminated)) return false;
    std::memcpy(terminated, path.data(), path.size()), terminated[path.size()] = '\0';
    std::FILE* file = std::fopen(terminated, "rb");
    if (!file) return fmt::println(stderr, "uform_eval: cannot open {}", path), false;
    std::fseek(file, 0, SEEK_END);
    long const length = std::ftell(file);
    std::fseek(file, 0, SEEK_SET);
    std::size_t const size = bytes.size();
    bool read = length >= 0 && !st::failed(bytes.resize(st::assume_uninitialized, size + std::size_t(length))) &&
                std::fread(bytes.data() + size, 1, std::size_t(length), file) == std::size_t(length);
    std::fclose(file);
    if (!read) (void)bytes.resize(st::assume_uninitialized, size); // a shrink never fails
    return read;
}

/** Held-out choices, one per line of the @c --calibrate file: each state, its choice bytes, their
 *  target probabilities end to end, and its question type. */
struct choices_t {
    strings_t states {}, choices {};
    st::basic_vector<float> targets {};
    st::basic_vector<std::uint32_t> groups {};
};

/** Read the JSON lines at @p path , each `{"state": text, "choices": bytes, "targets": [p...],
 *  "group": n}` with one target per choice byte and @c group optional, into @p loaded . */
[[nodiscard]] static bool load_choices_(std::string_view path, choices_t& loaded) noexcept {
    st::basic_vector<std::uint8_t> bytes;
    if (!read_file_(path, bytes)) return false;
    std::string_view text {reinterpret_cast<char const*>(bytes.data()), bytes.size()};
    for (std::size_t line_number = 1; !text.empty(); ++line_number) {
        std::size_t const end = fu::min_of(text.find('\n'), text.size());
        std::string_view const line = text.substr(0, end);
        text.remove_prefix(fu::min_of(end + 1, text.size()));
        if (line.find_first_not_of(" \t\r") == std::string_view::npos) continue;
        yyjson_doc* document = yyjson_read(line.data(), line.size(), 0);
        yyjson_val* root = yyjson_doc_get_root(document);
        yyjson_val *state = yyjson_obj_get(root, "state"), *offered = yyjson_obj_get(root, "choices");
        yyjson_val *targets = yyjson_obj_get(root, "targets"), *group = yyjson_obj_get(root, "group");
        bool parsed = yyjson_is_str(state) && yyjson_is_str(offered) && yyjson_is_arr(targets) &&
                      yyjson_arr_size(targets) == yyjson_get_len(offered) && (!group || yyjson_is_uint(group)) &&
                      loaded.states.append({{yyjson_get_str(state), yyjson_get_len(state)}}) &&
                      loaded.choices.append({{yyjson_get_str(offered), yyjson_get_len(offered)}}) &&
                      !st::failed(loaded.groups.push_back(group ? std::uint32_t(yyjson_get_uint(group)) : 0u));
        for (std::size_t index = 0; parsed && index != yyjson_arr_size(targets); ++index)
            parsed = !st::failed(loaded.targets.push_back(float(yyjson_get_num(yyjson_arr_get(targets, index)))));
        yyjson_doc_free(document);
        if (!parsed) return fmt::println(stderr, "uform_eval: {} line {} is no choice", path, line_number), false;
    }
    return true;
}

/** The mean negative log-likelihood of @p targets under the softmax of @p logits at inverse
 *  temperature @p beta , over the items @p group holds, or every item for a group past them. */
[[nodiscard]] static double choice_loss_(choices_t const& held_out, std::span<double const> logits, double beta,
                                         std::uint32_t group) noexcept {
    double total = 0;
    std::size_t items = 0;
    for (std::size_t item = 0; item != held_out.states.count(); ++item) {
        if (held_out.groups[item] != group) continue;
        std::size_t const begin = held_out.choices.offsets[item], end = held_out.choices.offsets[item + 1];
        double peak = -std::numeric_limits<double>::infinity(), sum = 0, expected = 0;
        for (std::size_t choice = begin; choice != end; ++choice) peak = fu::max_of(peak, beta * logits[choice]);
        for (std::size_t choice = begin; choice != end; ++choice) sum += std::exp(beta * logits[choice] - peak);
        for (std::size_t choice = begin; choice != end; ++choice)
            expected += held_out.targets[choice] * (beta * logits[choice] - peak - std::log(sum));
        total -= expected, ++items;
    }
    return items ? total / double(items) : 0;
}

/** The share of items whose highest logit is the target's most likely choice, the same
 *  under every temperature. */
[[nodiscard]] static double top_choice_accuracy_(choices_t const& held_out, std::span<double const> logits) noexcept {
    std::size_t const items = held_out.states.count();
    std::size_t correct = 0;
    for (std::size_t item = 0; item != items; ++item) {
        std::size_t const begin = held_out.choices.offsets[item], end = held_out.choices.offsets[item + 1];
        std::size_t top = begin, wanted = begin;
        for (std::size_t choice = begin; choice != end; ++choice) {
            if (logits[choice] > logits[top]) top = choice;
            if (held_out.targets[choice] > held_out.targets[wanted]) wanted = choice;
        }
        correct += begin != end && top == wanted;
    }
    return items ? double(correct) / double(items) : 0;
}

/** The top-choice expected calibration error over 15 equal confidence bins, a choice correct when
 *  it is the target's most likely, under @p beta per group. */
[[nodiscard]] static double calibration_error_(choices_t const& held_out, std::span<double const> logits,
                                               std::span<double const> betas) noexcept {
    double confidence_sums[15] = {}, correct_sums[15] = {};
    std::size_t const items = held_out.states.count();
    for (std::size_t item = 0; item != items; ++item) {
        std::size_t const begin = held_out.choices.offsets[item], end = held_out.choices.offsets[item + 1];
        if (begin == end) continue;
        double const beta = betas[held_out.groups[item]];
        std::size_t top = begin, wanted = begin;
        double sum = 0;
        for (std::size_t choice = begin; choice != end; ++choice) {
            if (logits[choice] > logits[top]) top = choice;
            if (held_out.targets[choice] > held_out.targets[wanted]) wanted = choice;
        }
        for (std::size_t choice = begin; choice != end; ++choice)
            sum += std::exp(beta * (logits[choice] - logits[top]));
        double const confidence = 1 / sum;
        std::size_t const bin = fu::min_of<std::size_t>(std::size_t(confidence * 15), 14);
        confidence_sums[bin] += confidence, correct_sums[bin] += top == wanted;
    }
    double error = 0;
    for (std::size_t bin = 0; bin != 15; ++bin) error += std::fabs(confidence_sums[bin] - correct_sums[bin]);
    return items ? error / double(items) : 0;
}

/**
 *  @brief Fit each question type's inverse temperature on the held-out choices at @p choices_path
 *      and write @p checkpoint_path again at @p output_path with them.
 *
 *  The choices score once through @c uform_text_choose in group zero, whose stored temperature
 *  turns the probabilities back into logits up to each item's constant. Each group's temperature
 *  then minimizes its mean negative log-likelihood, convex in it, by a golden-section search over
 *  its logarithm in Float64.
 */
[[nodiscard]] static bool calibrate_(encoder_t& encoder, std::string_view checkpoint_path,
                                     std::string_view choices_path, std::string_view output_path,
                                     verb_phase_t& phase) noexcept {
    choices_t held_out;
    if (!load_choices_(choices_path, held_out)) return false;
    std::size_t const items = held_out.states.count(), offered = held_out.targets.size();
    std::uint32_t groups = 1;
    for (std::uint32_t const group : held_out.groups) groups = fu::max_of(groups, group + 1);
    auto [source, status] = util::checkpoint_to_load_t::make(checkpoint_path);
    if (!status) return fmt::println(stderr, "uform_eval: {}", std::string_view {status.description_}), false;
    util::f32r2_view_t const stored = source.float32("choices.inverse_temperatures");
    double const scoring_beta = stored.empty() ? 1.0 : double(stored[0, 0]);

    st::basic_vector<double> logits, betas;
    st::basic_vector<float> probabilities;
    if (st::failed(logits.resize(st::assume_uninitialized, offered)) ||
        st::failed(probabilities.resize(st::assume_uninitialized, offered)) ||
        st::failed(betas.resize(st::assume_uninitialized, groups)))
        return fmt::println(stderr, "uform_eval: calibration staging failed"), false;
    phase.total = items;
    for (std::size_t first = 0; first < items; first += encoder.batch) {
        if (stop_requested) return false;
        std::size_t const count = fu::min_of(encoder.batch, items - first);
        phase.first = first;
        uform_outcome_t outcome {};
        uform_tape_view_t chosen {};
        uform_text_choose_t arguments {
            .model = encoder.model,
            .executor = encoder.executor,
            .outcome = &outcome,
            .count = count,
            .texts = {held_out.states.bytes.data(), held_out.states.offsets.data() + first, uform_scalar_u8_k},
            .choices = {held_out.choices.bytes.data(), held_out.choices.offsets.data() + first, uform_scalar_u8_k},
            .probabilities = &chosen,
            .arena = encoder.arena,
            .progress = verb_progress_of(phase)};
        uform_text_choose(&arguments);
        if (outcome.status == uform_status_cancelled_k) return false;
        if (outcome.status != uform_status_success_k)
            return fmt::println(stderr, "uform_eval: choosing failed: {}", outcome.message), false;
        std::size_t const begin = held_out.choices.offsets[first],
                          scored = held_out.choices.offsets[first + count] - begin;
        float* const landed = probabilities.data() + begin;
        if (!encoder.context) std::memcpy(landed, chosen.data, scored * sizeof(float));
        else if (cuMemcpyDtoH(landed, reinterpret_cast<CUdeviceptr>(chosen.data), scored * sizeof(float)) !=
                 CUDA_SUCCESS)
            return fmt::println(stderr, "uform_eval: copying the probabilities failed"), false;
    }
    for (std::size_t choice = 0; choice != offered; ++choice)
        logits[choice] = std::log(fu::max_of(double(probabilities[choice]), 1e-30)) / scoring_beta;

    for (std::uint32_t group = 0; group != groups; ++group) {
        double low = std::log(1e-2), high = std::log(1e2);
        double const golden = (std::sqrt(5.0) - 1) / 2;
        for (std::size_t step = 0; step != 100; ++step) {
            double const left = high - golden * (high - low), right = low + golden * (high - low);
            if (choice_loss_(held_out, logits, std::exp(left), group) <
                choice_loss_(held_out, logits, std::exp(right), group))
                high = right;
            else low = left;
        }
        betas[group] = std::exp((low + high) / 2);
    }
    st::basic_vector<double> before;
    if (st::failed(before.resize(st::assume_uninitialized, groups)))
        return fmt::println(stderr, "uform_eval: calibration staging failed"), false;
    for (std::uint32_t group = 0; group != groups; ++group) {
        before[group] = group < stored.extent(1) ? double(stored[0, group]) : scoring_beta;
        fmt::println("calibrate group {}: inverse temperature {:.4f} -> {:.4f}, NLL {:.4f} -> {:.4f}", group,
                     before[group], betas[group], choice_loss_(held_out, logits, before[group], group),
                     choice_loss_(held_out, logits, betas[group], group));
    }
    fmt::println("calibrate: {} choices over {} groups, top-choice accuracy {:.4f}, ECE {:.4f} -> {:.4f}", items,
                 groups, top_choice_accuracy_(held_out, logits), calibration_error_(held_out, logits, before),
                 calibration_error_(held_out, logits, betas));

    st::basic_vector<float> fitted;
    if (st::failed(fitted.resize(st::assume_uninitialized, groups)))
        return fmt::println(stderr, "uform_eval: calibration staging failed"), false;
    for (std::uint32_t group = 0; group != groups; ++group) fitted[group] = float(betas[group]);
    util::checkpoint_to_save_t calibrated; // Float32 entries go first, packed ahead of the BFloat16 weights
    util::expected_t written = calibrated.insert("choices.inverse_temperatures",
                                                 util::f32r2_view_t {fitted.data(), 1, groups});
    for (util::checkpoint_entry_t const& entry : source.entries())
        if (written && entry.dtype == util::checkpoint_dtype_t::f32_k &&
            entry.name.view() != "choices.inverse_temperatures")
            written = calibrated.insert(entry.name.view(), source.float32(entry.name.view()));
    util::checkpoint_to_load_t const& weights = source;
    for (util::checkpoint_entry_t const& entry : weights.entries())
        if (written && entry.dtype == util::checkpoint_dtype_t::bf16_k)
            written = calibrated.insert(entry.name.view(), weights[entry.name.view()]);
    for (util::checkpoint_metadata_t const& pair : weights.metadata())
        if (written) written = calibrated.metadata(pair.key.view(), pair.value.view());
    // A stop arriving while the temperatures fit still writes nothing.
    if (stop_requested) return false;
    if (written) written = calibrated.save(output_path);
    if (!written) return fmt::println(stderr, "uform_eval: {}", std::string_view {written.description_}), false;
    fmt::println("calibrate: wrote {}", output_path);
    return true;
}

/** Copies @p bytes of a GPU call's outputs at @p outputs into @p host in the current context. */
static bool copy_from_device_(void* host, void const* outputs, std::size_t bytes) noexcept {
    return cuMemcpyDtoH(host, reinterpret_cast<CUdeviceptr>(outputs), bytes) == CUDA_SUCCESS;
}

/** Opens @p encoder on host threads with its arena, and loads @p checkpoint into host memory. */
[[nodiscard]] static bool open_ram_(encoder_t& encoder, std::string_view checkpoint, verb_phase_t& phase) noexcept {
    uform_outcome_t outcome {};
    uform_executor_for_ram_t executor_arguments {.executor = &encoder.executor,
                                                 .outcome = &outcome,
                                                 .threads = encoder.threads};
    uform_executor_for_ram(&executor_arguments);
    uform_arena_init_t arena_arguments {.arena = &encoder.arena, .executor = encoder.executor, .outcome = &outcome};
    if (outcome.status == uform_status_success_k) uform_arena_init(&arena_arguments);
    uform_model_load_ram_t load_arguments {.model = &encoder.model,
                                           .executor = encoder.executor,
                                           .outcome = &outcome,
                                           .path = bytes_view(checkpoint),
                                           .quantization = uform_scalar_bf16_k,
                                           .progress = verb_progress_of(phase)};
    if (outcome.status == uform_status_success_k) uform_model_load_ram(&load_arguments);
    if (outcome.status != uform_status_success_k && !stop_requested)
        fmt::println(stderr, "uform_eval: {}", outcome.message);
    return outcome.status == uform_status_success_k;
}

/** Opens @p encoder on GPU @p device with its arena, makes the device's primary context current
 *  through @p handle , and loads @p checkpoint into its VRAM. */
[[nodiscard]] static bool open_vram_(encoder_t& encoder, std::int32_t device, CUdevice& handle,
                                     std::string_view checkpoint, verb_phase_t& phase) noexcept {
    uform_outcome_t outcome {};
    uform_executor_for_vram_t executor_arguments {.executor = &encoder.executor,
                                                  .outcome = &outcome,
                                                  .vram = {&device, 1}};
    uform_executor_for_vram(&executor_arguments);
    if (outcome.status != uform_status_success_k) return fmt::println(stderr, "uform_eval: {}", outcome.message), false;
    // Calls push and pop their own context, so copying outputs out needs the device's made current.
    if (cuDeviceGet(&handle, device) != CUDA_SUCCESS ||
        cuDevicePrimaryCtxRetain(&encoder.context, handle) != CUDA_SUCCESS ||
        cuCtxSetCurrent(encoder.context) != CUDA_SUCCESS)
        return fmt::println(stderr, "uform_eval: cannot make GPU {} current", device), false;
    uform_arena_init_t arena_arguments {.arena = &encoder.arena, .executor = encoder.executor, .outcome = &outcome};
    uform_arena_init(&arena_arguments);
    uform_model_load_vram_t load_arguments {.model = &encoder.model,
                                            .executor = encoder.executor,
                                            .outcome = &outcome,
                                            .path = bytes_view(checkpoint),
                                            .vram = {&device, 1},
                                            .quantization = uform_scalar_bf16_k,
                                            .progress = verb_progress_of(phase)};
    if (outcome.status == uform_status_success_k) uform_model_load_vram(&load_arguments);
    if (outcome.status != uform_status_success_k && !stop_requested)
        fmt::println(stderr, "uform_eval: {}", outcome.message);
    return outcome.status == uform_status_success_k;
}

int main(int argc, char** argv) {
    // Progress lines reach a redirected log as they are printed.
    std::setvbuf(stdout, nullptr, _IOLBF, 0);
    encoder_t encoder, host;
    std::string_view calibrate, output;
    // An ordinal past every `int32_t` never parses, so the largest count marks the flag absent.
    std::size_t constexpr host_k = (std::numeric_limits<std::size_t>::max)();
    count_t batch {256}, threads {0, 0}, gpu {host_k, 0, (std::numeric_limits<std::int32_t>::max)()};
    std::array<flag_t, 5> const flags {{
        {"--gpu", "ordinal", "run in the VRAM of this GPU instead of on host threads", &gpu},
        {"--batch", "items", "items one scoring call or the checkup's every modality takes", &batch},
        {"--threads", "count", "host threads the model runs on, zero for every core", &threads},
        {"--calibrate", "choices.jsonl", "fit the choice head's temperatures on these held-out choices", &calibrate},
        {"--output", "calibrated.safetensors", "where --calibrate writes the checkpoint again", &output},
    }};
    std::array<std::string_view, 1> checkpoints;
    std::string_view constexpr synopsis = "uform_eval <checkpoint> [flags]";
    std::size_t const given = parse_or_exit(argc, argv, synopsis, flags, checkpoints);
    if (given != 1) return fmt::println(stderr, "uform_eval: pass the checkpoint, see --help"), 1;
    if (calibrate.empty() != output.empty())
        return fmt::println(stderr, "uform_eval: --calibrate and --output come together"), 1;
    encoder.batch = batch.value, encoder.threads = host.threads = threads.value;
    std::signal(SIGINT, request_stop);
    std::signal(SIGTERM, request_stop);

    bool const on_gpu = gpu.value != host_k;
    CUdevice handle = 0;
    std::string_view const checkpoint = checkpoints[0];
    verb_phase_t phase {.name = "load", .unit = "tensors"};
    // A GPU checkup also loads the checkpoint onto the host, the reference its rows must match.
    bool passed = on_gpu ? open_vram_(encoder, static_cast<std::int32_t>(gpu.value), handle, checkpoint, phase)
                         : open_ram_(encoder, checkpoint, phase);
    if (passed && on_gpu && calibrate.empty()) passed = open_ram_(host, checkpoint, phase);
    if (passed) {
        uform_outcome_t outcome {};
        uform_model_description_t description {};
        uform_model_describe_t describe_arguments {.model = encoder.model,
                                                   .executor = encoder.executor,
                                                   .outcome = &outcome,
                                                   .description = &description};
        uform_model_describe(&describe_arguments);
        fmt::println("uform_eval: {} ({} dimensions, context {}, {})", checkpoint, description.dimensions,
                     description.context,
                     description.cpu_class != uform_cpu_class_unknown_k ? uform_cpu_class_name(description.cpu_class)
                                                                        : uform_gpu_class_name(description.gpu_class));
    }
    if (passed && !calibrate.empty()) {
        phase = {.name = "calibrate", .unit = "choices"};
        passed = calibrate_(encoder, checkpoint, calibrate, output, phase);
    }
    else if (passed) {
        phase = {.name = "checkup", .unit = "checks"};
        checkup_model_t const tested {encoder.model, encoder.executor, encoder.arena,
                                      on_gpu ? copy_from_device_ : nullptr};
        checkup_model_t const reference {host.model, host.executor, host.arena};
        passed = checkup(tested, on_gpu ? &reference : nullptr, encoder.batch, verb_progress_of(phase));
    }
    for (encoder_t const* opened : {&encoder, &host}) {
        uform_model_free(opened->model);
        uform_arena_free(opened->arena);
        uform_executor_free(opened->executor);
    }
    if (encoder.context) cuDevicePrimaryCtxRelease(handle);
    if (stop_requested) return verb_stopped(phase), exit_stopped_k;
    return passed ? 0 : 1;
}
