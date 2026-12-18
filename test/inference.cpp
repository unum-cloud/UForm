/**
 *  @file test/inference.cpp
 *  @author Ash Vardanian
 *  @date October 17, 2026
 *  @brief Parity of the encoder's class variants with each other, with a device, and with the Rust
 *      crate, on the seeded tiny checkpoint.
 *
 *  Loads the checkpoint `test/tiny_checkpoint.cpp` writes and encodes three texts in BFloat16 and
 *  E4M3 through the serial floor's variant, the reference every other run compares with:
 *
 *  - Every CPU class this build compiled encodes through the C interface, loaded under a
 *    @c cpu_class_ceiling naming it, and matches the floor at the BFloat16 floor, its kernels
 *    summing in another order. A ceiling the load resolves to a lower class, one this machine does
 *    not run or whose kits match its parent's, skips.
 *  - Every device @c UFORM_DEVICES selects encodes through the newest class its vendor's ladder
 *    admits and matches the floor again at the same bound, its products accumulating in another
 *    order.
 *  - With the Rust crate's dumps, the floor's BFloat16 states and embeddings match them. The crate
 *    deviates from the training recipe in three known places, so agreement is expected at the
 *    BFloat16 floor, not bitwise: its QK-norm reads BFloat16 rather than the Float32 product, its
 *    pooled rows stay Float32, and its head's SiLU runs in Float32.
 *
 *  The checkpoint also round-trips: every tensor and metadata pair is saved twice beside it, the
 *  second save replacing the first, and must read back byte for byte with no staging file left.
 *  And it passes the checkup of @c tools/checkup.hpp that @c uform_eval runs without a task.
 *
 *  Usage: <tt>uform_test_inference --checkpoint tiny.safetensors</tt>, adding
 *  <tt>--states rust_states.f32 --embeddings rust_embeddings.f32</tt> for the Rust parity case.
 */
#undef NDEBUG // ! A test's oracle must stay live in every build

#include <cmath>   // `std::fabs`, `std::sqrt`, `std::isfinite`, `std::isnan`
#include <cstdio>  // `std::fopen`, `std::fread`
#include <cstring> // `std::strlen`, `std::memset`

#include <algorithm>  // `std::equal`
#include <array>      // `std::array`
#include <filesystem> // `std::filesystem::exists`, `std::filesystem::remove` — the round trip's files
#include <limits>     // `std::numeric_limits` — a mismatched non-finite lane's difference
#include <span>       // `std::span` — the Rust dumps' destination
#include <string>     // `std::string` — the round trip's path
#include <utility>    // `std::in_range` — whether a mapping fits the address space
#include <vector>     // `std::vector`

#include <numkong/capabilities.h>
#include <numkong/memory.hpp> // `nk::allocator`

#include "uform/utilities/blocking_files.hpp"
#include "uform/utilities/safetensors_format.hpp"
#include "uform/encoder/multimodal_batch.hpp"
#include "uform/encoder/geometry.hpp"
#include "uform/encoder/tower.hpp" // `tower_status_of`

#include "uform/uform.h" // `uform_model_load_ram`, `uform_text_encode` - the class cells' path

#include "checkup.hpp"        // `checkup`, the self-check `uform_eval` runs without a task
#include "encoder_punned.hpp" // `encoder_verbs`, `encoder_class_tables`, `pick_gpu_variant`, `visit_vram_residency`
#include "harness.hpp"        // `run_test_case`, `expect_true`

using namespace unum::uform;
using namespace unum::uform::encoder;
using namespace unum::uform::test;

static char const* const texts_k[] = {"Hello, world!", "UForm encodes bytes.", "a"};
static constexpr std::size_t items_k = 3;

/** The largest absolute difference relative to the reference's largest magnitude, and the
 *  worst row cosine. */
struct agreement_t {
    double relative = 0, cosine = 1;
};

/** What one variant encoded from the texts, every surface in Float32; a surface a run
 *  skips is empty. */
struct encoded_t {
    std::vector<float> states, embeddings, token_vectors, masked_logits;
};

static agreement_t compare(f32r2_view_t tower, f32r2_view_t reference) {
    agreement_t agreement;
    double largest_difference = 0, largest_reference = 0;
    for (std::size_t row = 0; row != tower.extent(0); ++row) {
        double dot = 0, tower_norm = 0, reference_norm = 0;
        for (std::size_t column = 0; column != tower.extent(1); ++column) {
            double const t = tower[row, column], r = reference[row, column];
            // `fmax` drops NaN, so a non-finite lane is infinitely off unless both match
            bool const finite = std::isfinite(t) && std::isfinite(r);
            bool const same_special = t == r || (std::isnan(t) && std::isnan(r));
            double const difference = finite         ? std::fabs(t - r)
                                      : same_special ? 0.0
                                                     : std::numeric_limits<double>::infinity();
            largest_difference = std::fmax(largest_difference, difference);
            if (std::isfinite(r)) largest_reference = std::fmax(largest_reference, std::fabs(r));
            dot += t * r, tower_norm += t * t, reference_norm += r * r;
        }
        agreement.cosine = std::fmin(agreement.cosine, dot / std::sqrt(tower_norm * reference_norm));
    }
    agreement.relative = largest_difference / largest_reference;
    return agreement;
}

/** Reads the Float32 values at @p path into @p values , as many as fit, answering how many the
 *  file holds, none when it is missing. */
static std::size_t read_floats(char const* path, std::span<float> values) {
    std::FILE* file = std::fopen(path, "rb");
    if (!file) return 0;
    std::size_t count = 0;
    for (float value; std::fread(&value, sizeof(value), 1, file) == 1; ++count)
        if (count < values.size()) values[count] = value;
    std::fclose(file);
    return count;
}

/** Whether this build compiles block products in @p precision , by the query a binding reads. */
static bool precision_compiled(precision_t precision) {
    uform_scalar_t const scalar = precision == precision_t::e4m3_k ? uform_scalar_e4m3_k : uform_scalar_bf16_k;
    return (uform_encoder_dtypes_compiled() >> scalar) & 1;
}

static constexpr char const* left_out_k = "needs the precision in UFORM_ENCODER_DTYPES";

/** Encodes the texts through @p verbs in @p precision into @p encoded : on @p executor , a pool
 *  for a host variant or a stream for a device one, the batch and the outputs in memory @p shared
 *  allocates, which both the host and the device address, waiting through @p wait after the packs
 *  and after the encode. Skips a class without E4M3 products, and leaves @p encoded empty unless
 *  every step succeeded. */
template <vendored_residency_t residency_, typename wait_type_>
static case_result_t encode(encoder_verbs<residency_> const& verbs, checkpoint_to_load_t const& checkpoint,
                            geometry_t const& geometry, precision_t precision,
                            typename vendored_residency_executor<residency_>::type executor, nk_stream_t stream,
                            nk_allocator_t shared, wait_type_ const& wait, encoded_t& encoded) {
    auto [tower, create_status] = verbs.create(checkpoint, geometry, precision, executor);
    if (!precision_compiled(precision))
        return expect_true(create_status.status_ == status_code_t::unsupported_k,
                           "tower: a left-out precision answers unsupported, not {}", create_status.description_)
                   ? case_result_t::skipped(left_out_k)
                   : case_result_t {};
    if (!create_status && create_status.status_ == status_code_t::unsupported_k && precision == precision_t::e4m3_k)
        return case_result_t::skipped("needs uform_scalar_e4m3_k products in the class");
    if (!expect_true(create_status, "tower: {}", create_status.description_)) return {};
    if (!expect_true(wait(), "tower: the packs failed to land")) return verbs.destroy(tower), case_result_t {};

    // A device variant computes in its device's memory, and a host one in the shared pages
    nk_allocator_t scratch_policy = shared;
    if constexpr (residency_ != vendored_residency_t::ram_k && gpu_vendor_compiled(vendor_of(residency_)))
        scratch_policy = entries_kit_of<residency_>::policy(executor);
    if (!expect_true(shared.allocate && scratch_policy.allocate, "allocators: none for the device"))
        return verbs.destroy(tower), case_result_t {};
    nk::allocator<b8_t> const allocator {shared, stream};

    using batch_t = encoder::multimodal_batch<nk::allocator<b8_t>>;
    encoder::multimodal_batch_shape_t shape;
    shape.max_rows_per_gpu = items_k, shape.max_segments_per_gpu = items_k,
    shape.max_columns_per_row = geometry.context;
    auto [batch, make_status] = batch_t::make(allocator, shape);
    if (!expect_true(make_status, "batch: {}", make_status.description_)) return verbs.destroy(tower), case_result_t {};
    auto offsets = batch.segment_offsets.span();
    auto lengths = batch.segment_lengths.span();
    auto modalities = batch.segment_modality.span();
    auto grid = batch.tokens.span();
    std::size_t tokens = 0;
    for (std::size_t item = 0; item != items_k; ++item) {
        std::size_t const length = std::strlen(texts_k[item]);
        offsets[item] = static_cast<u32_t>(item * geometry.context);
        lengths[item] = static_cast<u32_t>(length);
        modalities[item] = encoder::modality_t::text_k;
        for (std::size_t cell = 0; cell != length; ++cell)
            grid[item, cell] = static_cast<token_id_t>(static_cast<unsigned char>(texts_k[item][cell]));
        tokens += length;
    }
    offsets[items_k] = static_cast<u32_t>(items_k * geometry.context);

    auto [bytes, measure_status] = verbs.scratch_bytes(tower, tokens, items_k, executor);
    if (!expect_true(measure_status, "scratch: {}", measure_status.description_))
        return verbs.destroy(tower), case_result_t {};
    st::basic_vector<b8_t, nk::allocator<b8_t>> scratch {nk::allocator<b8_t> {scratch_policy, stream}};
    using shared_floats_t = st::basic_vector<float, nk::allocator<float>>;
    shared_floats_t states {nk::allocator<float> {allocator}}, embeddings {nk::allocator<float> {allocator}},
        token_vectors {nk::allocator<float> {allocator}}, masked_logits {nk::allocator<float> {allocator}};
    bool const allocated = !st::failed(scratch.resize(st::assume_uninitialized, bytes)) &&
                           !st::failed(states.resize(st::assume_uninitialized, tokens * geometry.hidden)) &&
                           !st::failed(embeddings.resize(st::assume_uninitialized, items_k * geometry.hidden)) &&
                           !st::failed(token_vectors.resize(st::assume_uninitialized, tokens * geometry.token_width)) &&
                           !st::failed(
                               masked_logits.resize(st::assume_uninitialized, items_k * geometry.masked_vocabulary));
    if (!expect_true(allocated, "scratch and outputs allocation failed")) return verbs.destroy(tower), case_result_t {};
    outputs_t const outputs {{f32r2_span_t {embeddings.data(), items_k, geometry.hidden}, nk_f32_k},
                             {f32r2_span_t {states.data(), tokens, geometry.hidden}, nk_f32_k},
                             {f32r2_span_t {token_vectors.data(), tokens, geometry.token_width}, nk_f32_k},
                             {masked_logits.data(), items_k, geometry.masked_vocabulary}};
    expected_t ran = verbs.encode(tower, batch.view(), outputs, scratch, executor);
    bool const finished = wait();
    verbs.destroy(tower);
    if (!expect_true(ran, "encode: {}", ran.description_)) return {};
    if (!expect_true(finished, "encode: the device failed the queued work")) return {};
    encoded.states.assign(states.begin(), states.end());
    encoded.embeddings.assign(embeddings.begin(), embeddings.end());
    encoded.token_vectors.assign(token_vectors.begin(), token_vectors.end());
    encoded.masked_logits.assign(masked_logits.begin(), masked_logits.end());
    return {};
}

/** Checks @p encoded against @p reference within @p tolerance , naming @p who in the message. */
static void check_agreement(char const* who, encoded_t const& encoded, encoded_t const& reference, std::size_t hidden,
                            double tolerance) {
    std::size_t const rows = reference.states.size() / hidden;
    auto const check = [&](char const* surface, std::vector<float> const& tower, std::vector<float> const& floor,
                           std::size_t surface_rows) {
        if (tower.empty() || floor.empty()) return;
        std::size_t const width = floor.size() / surface_rows;
        agreement_t const agreement = compare({tower.data(), surface_rows, width}, {floor.data(), surface_rows, width});
        expect_true(agreement.relative < tolerance,
                    "{} {} match the serial floor: max relative {:.4e} worst cosine {:.6f}", who, surface,
                    agreement.relative, agreement.cosine);
    };
    check("states", encoded.states, reference.states, rows);
    check("embeddings", encoded.embeddings, reference.embeddings, items_k);
    check("token vectors", encoded.token_vectors, reference.token_vectors, rows);
    check("masked logits", encoded.masked_logits, reference.masked_logits, items_k);
}

/** Copies @p rows rows of @p view , written as Float32, into @p values . */
static void copy_rows(uform_rows_view_t const& view, std::size_t rows, std::vector<float>& values) {
    values.resize(rows * view.columns);
    for (std::size_t row = 0; row != rows; ++row)
        std::memcpy(values.data() + row * view.columns, static_cast<char const*>(view.data) + row * view.stride,
                    view.columns * sizeof(float));
}

/** The exact spelling of each CPU class constant, for labels and messages. */
struct cpu_class_spelling_t {
    uform_cpu_class_t value;
    char const* spelling;
};
static constexpr cpu_class_spelling_t cpu_class_spellings_k[] = {
    {uform_cpu_class_serial_k, "uform_cpu_class_serial_k"},
    {uform_cpu_class_monoversioned_k, "uform_cpu_class_monoversioned_k"},
    {uform_cpu_class_intel_haswell_k, "uform_cpu_class_intel_haswell_k"},
    {uform_cpu_class_intel_sierra_k, "uform_cpu_class_intel_sierra_k"},
    {uform_cpu_class_intel_skylake_k, "uform_cpu_class_intel_skylake_k"},
    {uform_cpu_class_intel_icelake_k, "uform_cpu_class_intel_icelake_k"},
    {uform_cpu_class_amd_genoa_k, "uform_cpu_class_amd_genoa_k"},
    {uform_cpu_class_intel_sapphire_k, "uform_cpu_class_intel_sapphire_k"},
    {uform_cpu_class_intel_granite_k, "uform_cpu_class_intel_granite_k"},
    {uform_cpu_class_intel_diamond_k, "uform_cpu_class_intel_diamond_k"},
    {uform_cpu_class_aws_g2_k, "uform_cpu_class_aws_g2_k"},
    {uform_cpu_class_apple_m2_k, "uform_cpu_class_apple_m2_k"},
    {uform_cpu_class_apple_m4_k, "uform_cpu_class_apple_m4_k"},
    {uform_cpu_class_aws_g5_k, "uform_cpu_class_aws_g5_k"},
    {uform_cpu_class_nvidia_vera_k, "uform_cpu_class_nvidia_vera_k"},
    {uform_cpu_class_alibaba_c930_k, "uform_cpu_class_alibaba_c930_k"},
    {uform_cpu_class_ibm_power10_k, "uform_cpu_class_ibm_power10_k"},
    {uform_cpu_class_wasm32_v128_k, "uform_cpu_class_wasm32_v128_k"},
    {uform_cpu_class_wasm64_extended_k, "uform_cpu_class_wasm64_extended_k"},
};

static char const* cpu_class_spelling(uform_cpu_class_t value) {
    for (cpu_class_spelling_t const& entry : cpu_class_spellings_k)
        if (entry.value == value) return entry.spelling;
    return "uform_cpu_class_unknown_k";
}

/** Loads the checkpoint at @p path through the C interface under the ceiling @p class_ , in
 *  @p precision , and when the load picks that class, encodes the texts through
 *  @c uform_text_encode and compares with the serial floor's @p reference . A ceiling the load
 *  resolves lower, as one the machine cannot run or whose kits match its parent's, would only
 *  repeat that lower class. */
[[maybe_unused]] static case_result_t test_class_parity(char const* path, uform_cpu_class_t class_,
                                                        precision_t precision, encoded_t const& reference,
                                                        double tolerance) {
    uform_outcome_t outcome {};
    uform_model_t model = nullptr;
    uform_model_load_ram_t load {
        .model = &model,
        .outcome = &outcome,
        .path = {reinterpret_cast<std::uint8_t const*>(path), std::strlen(path)},
        .cpu_class_ceiling = class_,
        .quantization = precision == precision_t::e4m3_k ? uform_scalar_e4m3_k : uform_scalar_bf16_k};
    uform_model_load_ram(&load);
    if (!precision_compiled(precision))
        return expect_true(outcome.status == uform_status_unsupported_k && !model,
                           "load: a left-out precision answers unsupported, not {}", uform_status_name(outcome.status))
                   ? case_result_t::skipped(left_out_k)
                   : case_result_t {};
    if (outcome.status == uform_status_unsupported_k && precision == precision_t::e4m3_k)
        return case_result_t::skipped("needs uform_scalar_e4m3_k products in the class");
    if (!expect_true(outcome.status == uform_status_success_k, "load: {}", outcome.message)) return {};
    uform_model_description_t description {};
    uform_model_describe_t describe {.model = model, .outcome = &outcome, .description = &description};
    uform_model_describe(&describe);
    if (description.cpu_class != class_) {
        uform_model_free(model);
        return case_result_t::skipped("needs a machine that runs the class");
    }

    uform_arena_t arena = nullptr;
    uform_arena_init_t init {.arena = &arena, .outcome = &outcome};
    uform_arena_init(&init);
    if (!expect_true(outcome.status == uform_status_success_k, "arena: {}", outcome.message))
        return uform_model_free(model), case_result_t {};
    std::string bytes;
    std::size_t offsets[items_k + 1] {};
    for (std::size_t item = 0; item != items_k; ++item) bytes += texts_k[item], offsets[item + 1] = bytes.size();
    uform_rows_view_t embeddings {};
    uform_rows_tape_view_t states {}, token_vectors {};
    uform_text_encode_t encode {.model = model,
                                .outcome = &outcome,
                                .count = items_k,
                                .texts = {bytes.data(), offsets, uform_scalar_u8_k},
                                .embeddings = &embeddings,
                                .states = &states,
                                .token_vectors = description.token_width ? &token_vectors : nullptr,
                                .arena = arena,
                                .outputs_scalar = uform_scalar_f32_k};
    uform_text_encode(&encode);
    encoded_t encoded;
    if (outcome.status == uform_status_success_k) {
        copy_rows(embeddings, items_k, encoded.embeddings);
        copy_rows(states.rows, states.offsets[items_k], encoded.states);
        if (description.token_width)
            copy_rows(token_vectors.rows, token_vectors.offsets[items_k], encoded.token_vectors);
    }
    uform_arena_free(arena);
    uform_model_free(model);
    if (!expect_true(outcome.status == uform_status_success_k, "encode: {}", outcome.message)) return {};
    check_agreement(cpu_class_spelling(class_), encoded, reference, states.rows.columns, tolerance);
    return {};
}

/** Encodes in @p precision on @p stream through @p verbs , the variant a device's vendor ladder
 *  picked, and compares with the serial floor's @p reference . */
template <vendored_residency_t residency_, typename stream_type_>
static case_result_t device_variant_parity(encoder_verbs<residency_> const* verbs,
                                           checkpoint_to_load_t const& checkpoint, geometry_t const& geometry,
                                           precision_t precision, stream_type_& stream, nk_allocator_t shared,
                                           encoded_t const& reference, double tolerance) {
    if (!verbs) return case_result_t::skipped("needs a variant for the device's vendor");
    encoded_t encoded;
    nk_stream_t const raw = entries_kit_of<residency_>::raw(stream);
    case_result_t const encoded_or_skipped = encode(
        *verbs, checkpoint, geometry, precision, stream, raw, shared, [&] { return stream.wait().succeeded(); },
        encoded);
    check_agreement(uform_gpu_class_name(static_cast<uform_gpu_class_t>(verbs->gpu_class)), encoded, reference,
                    geometry.hidden, tolerance);
    return encoded_or_skipped;
}

/** Host pages that @p device also addresses, through its vendor's driver, which the batch's
 *  segments and the outputs take: the device's kernels read the one in place, and the host reads
 *  the other there too. */
[[maybe_unused]] static nk_allocator_t pinned_policy(util::gpu_device_t const& device) {
    nk_allocator_t policy {};
    if (device.vendor == util::gpu_vendor_t::nvidia_k) {
        policy.allocate = [](nk_size_t bytes, void*, nk_stream_t) noexcept -> void* {
            void* pages = nullptr;
            return gpu_drivers().cuda.allocate_host(&pages, bytes, util::cuda_host_portable_k) == util::cuda_success_k
                       ? pages
                       : nullptr;
        };
        policy.free = [](void* pages, nk_size_t, void*, nk_stream_t) noexcept { gpu_drivers().cuda.free_host(pages); };
    }
    else if (device.vendor == util::gpu_vendor_t::amd_k) {
        policy.allocate = [](nk_size_t bytes, void*, nk_stream_t) noexcept -> void* {
            void* pages = nullptr;
            return gpu_drivers().hip.host_malloc(&pages, bytes, util::hip_host_portable_k) == util::hip_success_k
                       ? pages
                       : nullptr;
        };
        policy.free = [](void* pages, nk_size_t, void*, nk_stream_t) noexcept { gpu_drivers().hip.host_free(pages); };
    }
    else if (device.vendor == util::gpu_vendor_t::apple_k) {
        policy.handle = gpu_drivers().metal_contexts.context(static_cast<int>(device.vendor_ordinal));
        policy.allocate = [](nk_size_t bytes, void* context, nk_stream_t) noexcept -> void* {
            auto [address, status] = util::metal_allocate_block(*static_cast<util::metal_context_t*>(context), bytes);
            return status.succeeded() ? reinterpret_cast<void*>(address) : nullptr;
        };
        policy.free = [](void* pages, nk_size_t, void* context, nk_stream_t) noexcept {
            util::metal_free_block(*static_cast<util::metal_context_t*>(context),
                                   reinterpret_cast<std::uintptr_t>(pages));
        };
    }
    return policy;
}

/** Encodes in @p precision on @p device through the newest class its vendor's ladder admits, and
 *  compares with the serial floor's @p reference . */
static case_result_t test_device_parity(checkpoint_to_load_t const& checkpoint, geometry_t const& geometry,
                                        uform_gpu_device_t device, precision_t precision, encoded_t const& reference,
                                        double tolerance) {
    nk_capability_t vendor = nk_cap_cuda_k;
    if (device.vendor == uform_gpu_vendor_amd_k) vendor = nk_cap_rocm_k;
    if (device.vendor == uform_gpu_vendor_apple_k) vendor = nk_cap_metal_k;
    case_result_t result = case_result_t::skipped("needs the device's vendor in this build");
    visit_vram_residency(vendor, [&]<vendored_residency_t residency_, typename ladder_type_>() {
        if constexpr (gpu_vendor_compiled(vendor_of(residency_))) {
            using kit_t = entries_kit_of<residency_>;
            util::i32_t const listed = listed_ordinal(static_cast<util::gpu_vendor_t>(device.vendor),
                                                      device.vendor_ordinal);
            if (!expect_true(listed >= 0, "device: {}", device.vendor_ordinal)) return true;
            std::span<util::gpu_device_t const> const rows = gpu_devices();
            util::gpu_device_t const row = rows[static_cast<std::size_t>(listed)];
            nk_capability_t const capabilities = kit_t::capabilities_compiled(row);
            if (!capabilities) return result = case_result_t::skipped("needs kernels for the device"), true;
            // One stream on the device, from an executor like any call's
            std::size_t scratch_limit = 0;
            auto [spawned, spawn_status] = util::spawn_gpu_executor(gpu_drivers(), std::span {&row, 1}, {},
                                                                    gpu_runtime(), scratch_limit);
            if (!expect_true(spawn_status.succeeded(), "device stream: {}",
                             util::to_string(util::status_t {spawn_status})))
                return true;
            auto& stream = std::get<executor_of<residency_>>(spawned).stream(0);
            if (!expect_true(stream.bind().succeeded(), "device: {}", device.vendor_ordinal)) return true;
            result = device_variant_parity(
                pick_gpu_variant<residency_>(ladder_type_ {}, uform_gpu_class_unknown_k, capabilities), checkpoint,
                geometry, precision, stream, pinned_policy(row), reference, tolerance);
        }
        return true;
    });
    return result;
}

/** A move-only value the Shared VRAM text returns, as an executor's claim or a stream owner is. */
struct move_only_t {
    int held = 0;
    move_only_t() noexcept = default;
    explicit move_only_t(int value) noexcept : held(value) {}
    move_only_t(move_only_t&& other) noexcept : held(std::exchange(other.held, 0)) {}
    move_only_t& operator=(move_only_t&& other) noexcept { return held = std::exchange(other.held, 0), *this; }
    move_only_t(move_only_t const&) = delete;
    move_only_t& operator=(move_only_t const&) = delete;
};

/** The forms the Shared VRAM text returns, each read back through <tt>auto [value, status]</tt> . */
static expected<move_only_t> held_(int value) noexcept { return {move_only_t {value}, status_code_t::success_k}; }
static expected<move_only_t> contended_() noexcept { return {{}, {status_code_t::contended_k, "held"}}; }
static expected<move_only_t> forwarded_(status_t status) noexcept { return {{}, status}; }

/** The value-and-status constructor keeps the value only on success, and the binding hands back a
 *  move-only value and a status that reads as a @c status_t . */
static case_result_t test_expected_value_and_status() {
    auto [value, status] = held_(7);
    expect_true(!status.failed() && value.held == 7, "a success keeps its value");
    auto [refused, refused_status] = contended_();
    expect_true(refused_status.failed() && refused.held == 0, "a failure keeps no value");
    status_t const passed = refused_status;
    expect_true(passed.code == status_code_t::contended_k, "the bound status passes on as a status_t");
    auto [forwarded, forwarded_status] = forwarded_(passed);
    status_t const forwarded_result = forwarded_status;
    expect_true(forwarded_result.code == passed.code && forwarded.held == 0, "a forwarded failure keeps its code");
    return {};
}

/** A device or pack failure carries a note naming its cause, while memory and shape failures
 *  leave the tower's own sentence in place. */
static case_result_t test_tower_names_device_causes() {
    for (nk_status_t const device : {nk_missing_gpu_k, nk_device_code_mismatch_k, nk_device_memory_mismatch_k})
        expect_true(tower_status_of(device).code == status_code_t::internal_k && tower_status_of(device).note,
                    "a device failure names its cause");
    expect_true(tower_status_of(nk_pack_mismatch_k).code == status_code_t::unsupported_k &&
                    tower_status_of(nk_pack_mismatch_k).note,
                "a pack mismatch names its cause");
    expect_true(!tower_status_of(nk_bad_alloc_k).note && !tower_status_of(nk_missing_kernel_k).note,
                "memory and shape failures keep the tower's sentences");
    return {};
}

/** An arena hands out only what its owner reserved: an allocation past the reservation answers
 *  null, which every call reports as out of memory, never growing the arena behind its owner. */
static case_result_t test_arena_refuses_past_reserve() {
    util::chunked_arena_t arena;
    expect_true(!arena.allocate(1), "an arena with nothing reserved allocates nothing");
    std::size_t const reserved = util::chunked_arena_t::footprint(100);
    if (!expect_true(util::reserve_host_pages(arena, reserved).succeeded(), "host pages: reserved")) return {};
    expect_true(arena.allocate(100) != nullptr, "an allocation within the reservation lands");
    expect_true(!arena.allocate(1), "an allocation past the reservation answers null");
    arena.rewind();
    expect_true(arena.allocate(reserved) != nullptr, "a rewind reuses the reservation");
    // The cursor only moves forward, so what one reservation counted is allocated before the next
    // reservation's: a later one appends a chunk the cursor moves into, leaving the earlier room
    arena.rewind();
    expect_true(arena.allocate(reserved / 2) != nullptr, "the first reservation's first half lands");
    std::size_t const later = 4 * reserved;
    if (!expect_true(util::reserve_host_pages(arena, later).succeeded(), "host pages: reserved again")) return {};
    expect_true(arena.allocate(later) != nullptr, "the later reservation's allocation lands");
    expect_true(!arena.allocate(reserved / 2), "the first reservation's late half answers null");
    util::release_host_pages(arena);
    return {};
}

/** Compares the serial floor's BFloat16 @p reference with the Rust crate's dumps at @p states_path
 *  and @p embeddings_path , which skips without them. */
static case_result_t test_rust_parity(char const* states_path, char const* embeddings_path, encoded_t const& reference,
                                      std::size_t hidden) {
    if (states_path == nullptr || embeddings_path == nullptr)
        return case_result_t::skipped("needs the states and embeddings dumps, through --states and --embeddings");
    if (!precision_compiled(precision_t::bf16_k)) return case_result_t::skipped(left_out_k);
    encoded_t rust;
    rust.states.resize(reference.states.size()), rust.embeddings.resize(reference.embeddings.size());
    std::size_t const states_count = read_floats(states_path, rust.states);
    std::size_t const embeddings_count = read_floats(embeddings_path, rust.embeddings);
    if (!expect_true(states_count == reference.states.size() && embeddings_count == reference.embeddings.size(),
                     "rust dumps hold {} and {} floats, expected {} and {}", states_count, embeddings_count,
                     reference.states.size(), reference.embeddings.size()))
        return {};
    check_agreement("the Rust crate", rust, reference, hidden, 5e-2);
    return {};
}

/** Checks every token vector of the serial floor's @p reference has unit length at
 *  the BFloat16 floor. */
static case_result_t test_token_vectors_unit_length(encoded_t const& reference, std::size_t width) {
    if (!precision_compiled(precision_t::bf16_k)) return case_result_t::skipped(left_out_k);
    if (reference.token_vectors.empty()) return case_result_t::skipped("needs a checkpoint with a token head");
    f32r2_view_t const vectors {reference.token_vectors.data(), reference.token_vectors.size() / width, width};
    double worst = 0;
    for (std::size_t row = 0; row != vectors.extent(0); ++row) {
        double squares = 0;
        for (std::size_t column = 0; column != width; ++column)
            squares += double(vectors[row, column]) * vectors[row, column];
        worst = std::fmax(worst, std::fabs(std::sqrt(squares) - 1));
    }
    expect_true(worst < 1e-2, "token vectors have unit length: worst deviation {:.4e}", worst);
    return {};
}

/** The checkup @c uform_eval runs without a task keeps every invariant on the checkpoint at
 *  @p path , loaded through the C interface onto the calling thread in each compiled dtype. */
static case_result_t test_checkup(char const* path) {
    bool checked = false;
    for (precision_t const precision : {precision_t::bf16_k, precision_t::e4m3_k}) {
        if (!precision_compiled(precision)) continue;
        bool const e4m3 = precision == precision_t::e4m3_k;
        uform_scalar_t const quantization = e4m3 ? uform_scalar_e4m3_k : uform_scalar_bf16_k;
        char const* const name = e4m3 ? "e4m3" : "bf16";
        uform_outcome_t outcome {};
        tools::checkup_model_t host;
        uform_model_load_ram_t load {.model = &host.model,
                                     .outcome = &outcome,
                                     .path = {reinterpret_cast<std::uint8_t const*>(path), std::strlen(path)},
                                     .quantization = quantization};
        uform_model_load_ram(&load);
        // Some CPU classes have no E4M3 products
        if (e4m3 && outcome.status == uform_status_unsupported_k) continue;
        checked = true;
        uform_arena_init_t init {.arena = &host.arena, .outcome = &outcome};
        if (outcome.status == uform_status_success_k) uform_arena_init(&init);
        if (expect_true(outcome.status == uform_status_success_k, "load {}: {}", name, outcome.message))
            expect_true(tools::checkup(host, nullptr, 16, {}), "the checkup keeps every invariant in {}", name);
        uform_arena_free(host.arena);
        uform_model_free(host.model);
    }
    return checked ? case_result_t {} : case_result_t::skipped(left_out_k);
}

/** Saves every tensor and metadata pair of @p checkpoint to @p path twice, the second save
 *  replacing the first, and reads them back byte for byte with no @c .tmp sibling left behind.
 *  Float32 entries go first, as the payload packs them ahead of the BFloat16 ones. */
static void test_checkpoint_round_trip(checkpoint_to_load_t const& checkpoint, std::string const& path) {
    checkpoint_to_save_t saved;
    for (checkpoint_metadata_t const& pair : checkpoint.metadata())
        expect_true(saved.metadata(pair.key.view(), pair.value.view()), "metadata {}", pair.key.view());
    for (checkpoint_dtype_t const dtype : {checkpoint_dtype_t::f32_k, checkpoint_dtype_t::bf16_k})
        for (checkpoint_entry_t const& entry : checkpoint.entries()) {
            if (entry.dtype != dtype) continue;
            sz::string_view_t const name = entry.name.view();
            expected_t inserted = dtype == checkpoint_dtype_t::f32_k ? saved.insert(name, checkpoint.float32(name))
                                                                     : saved.insert(name, checkpoint[name]);
            expect_true(inserted, "insert {}: {}", name, inserted.description_);
        }
    if constexpr (UFORM_OS_WASI_) {
        expected_t const refused = saved.save(sz::string_view_t {path});
        expect_true(!refused && refused.status_ == status_code_t::unsupported_k,
                    "WASI refuses durable replacement without directory sync");
        expect_true(!std::filesystem::exists(path + ".tmp"), "{}.tmp must not be created on refusal", path);
        expect_true(!std::filesystem::exists(path), "{} must not be created on refusal", path);
        return;
    }
    for (std::size_t round = 0; round != 2; ++round) {
        expected_t written = saved.save(sz::string_view_t {path});
        expect_true(written, "save {}: {}", round, written.description_);
    }
    expect_true(!std::filesystem::exists(path + ".tmp"), "{}.tmp outlived the save", path);

    auto [checkpoint_loaded, status] = checkpoint_to_load_t::make(sz::string_view_t {path});
    if (expect_true(status, "load: {}", status.description_)) {
        expect_equal(checkpoint_loaded.size(), checkpoint.size(), "tensors");
        expect_equal(checkpoint_loaded.metadata().size(), checkpoint.metadata().size(), "metadata pairs");
        for (checkpoint_entry_t const& entry : checkpoint.entries()) {
            sz::string_view_t const name = entry.name.view();
            auto const [original, read_status] = entry.dtype == checkpoint_dtype_t::f32_k
                                                     ? nk::as_bytes(checkpoint.float32(name)).values()
                                                     : nk::as_bytes(checkpoint[name]).values();
            auto const [reread, reread_status] = entry.dtype == checkpoint_dtype_t::f32_k
                                                     ? nk::as_bytes(checkpoint_loaded.float32(name)).values()
                                                     : nk::as_bytes(checkpoint_loaded[name]).values();
            expect_true(nk::succeeded(read_status) && nk::succeeded(reread_status) &&
                            std::equal(original.begin(), original.end(), reread.begin(), reread.end()),
                        "{} differs", name);
        }
    }
    std::error_code ignored;
    std::filesystem::remove(path, ignored);
}

/** Rejects safetensors headers whose shape axes or data offsets are negative, non-integer or
 *  missing, or whose row stride overflows, including tensors that hold no bytes. */
static void test_checkpoint_rejects_malformed_headers() {
    for (std::string_view const json : {
             std::string_view {R"({"t":{"dtype":"BF16","shape":[-1,0],"data_offsets":[0,0]}})"},
             std::string_view {R"({"t":{"dtype":"BF16","shape":[0,1],"data_offsets":[0]}})"},
             std::string_view {R"({"t":{"dtype":"BF16","shape":[0,1],"data_offsets":[0,"0"]}})"},
             std::string_view {R"({"t":{"dtype":"BF16","shape":[9223372036854775808,0],"data_offsets":[0,0]}})"},
             std::string_view {R"({"t":{"dtype":"BF16","shape":[0,4611686018427387904],"data_offsets":[0,0]}})"},
         }) {
        std::array<b8_t, 128> image {};
        u64_t const header_length = json.size();
        std::memcpy(image.data(), &header_length, sizeof(header_length));
        std::memcpy(image.data() + sizeof(header_length), json.data(), json.size());
        auto [loaded, status] = checkpoint_to_load_t::view(std::span {image}.first(sizeof(u64_t) + json.size()));
        expect_true(!status && status.status_ == status_code_t::invalid_argument_k, "{} must be rejected", json);
    }
}

/** Rejects null data, overflowing tensor shapes before copying, and oversized reservations. */
static void test_checkpoint_bounds() {
    checkpoint_to_save_t saved;
    constexpr std::size_t half_bits_k = sizeof(std::size_t) * 4;
    constexpr std::size_t huge_rows_k = std::size_t {1} << half_bits_k;
    constexpr std::size_t huge_cols_k = std::size_t {1} << (half_bits_k - 1);

    nk_bf16_t const one_bf16 {};
    nk::tensor_view<nk_bf16_t, 2> const null_bf16 {nullptr, 1, 1};
    expected_t const null_status = saved.insert("null_bf16", null_bf16);
    expect_true(!null_status && null_status.status_ == status_code_t::invalid_argument_k,
                "null tensor pointer rejected");

    std::array<nk_bf16_t, 4> const strided_backing {};
    nk::tensor_view<nk_bf16_t, 2> const strided_bf16 {
        strided_backing.data(),
        std::array<std::size_t, 2> {1, 2},
        std::array<std::ptrdiff_t, 2> {static_cast<std::ptrdiff_t>(4 * sizeof(nk_bf16_t)),
                                       static_cast<std::ptrdiff_t>(2 * sizeof(nk_bf16_t))},
    };
    expected_t const strided_status = saved.insert("strided_bf16", strided_bf16);
    expect_true(!strided_status && strided_status.status_ == status_code_t::unsupported_k,
                "strided last-axis bf16 view rejected");

    nk::tensor_view<nk_bf16_t, 2> const overflow_bf16 {&one_bf16, huge_rows_k, huge_cols_k};
    expected_t const bf16_status = saved.insert("overflow_bf16", overflow_bf16);
    expect_true(!bf16_status && bf16_status.status_ == status_code_t::out_of_memory_k,
                "overflowing bf16 shape rejected before copy");

    nk::tensor_view<nk_bf16_t, 2> const single_bf16 {&one_bf16, 1, 1};
    expect_true(saved.insert("seed", single_bf16), "seed entry inserts after rejected overflows");

    if constexpr (sizeof(std::size_t) < sizeof(u64_t)) {
        expected_t const reserve_status = saved.reserve((u64_t {1} << 32) + 8, 1);
        expect_true(!reserve_status && reserve_status.status_ == status_code_t::out_of_memory_k,
                    "reservation past size_t limit rejected");
    }
}

/** Verifies 64-bit native file offsets, sparse I/O past 2 and 4 GiB, rejection of out-of-range
 *  offsets, and mappings past 4 GiB, refused where @c std::size_t cannot span them. */
static void test_large_file_offsets(std::string const& path) {
#if !UFORM_OS_WINDOWS_
    static_assert(sizeof(off_t) == 8, "The test seeks past 4 GiB, which a 32-bit off_t cannot address");
    auto [file, open_status] = util::open_native_file(sz::string_view_t {path},
                                                      util::file_access_t::truncate_read_write_k);
    if (!expect_true(open_status, "open sparse file: {}", open_status.description_)) return;

    std::array<b8_t, 8> const written {
        b8_t {0x55}, b8_t {0x46}, b8_t {0x4f}, b8_t {0x52}, b8_t {0x4d}, b8_t {0x36}, b8_t {0x34}, b8_t {0x21},
    };
    std::array<b8_t, 8> read_back {};
    constexpr u64_t max_offset_k = static_cast<u64_t>((std::numeric_limits<off_t>::max)());
    constexpr u64_t overflow_offset_k = (std::numeric_limits<u64_t>::max)();

    auto [ignored_read, read_overflow_status] = util::read_native_file(file, overflow_offset_k, read_back);
    expect_true(!read_overflow_status && read_overflow_status.status_ == status_code_t::invalid_argument_k,
                "read past off_t limit rejected");
    auto [ignored_write, write_overflow_status] = util::write_native_file(file, overflow_offset_k, written);
    expect_true(!write_overflow_status && write_overflow_status.status_ == status_code_t::invalid_argument_k,
                "write past off_t limit rejected");
    auto [ignored_straddle, straddle_status] = util::write_native_file(file, max_offset_k - 3, written);
    expect_true(!straddle_status && straddle_status.status_ == status_code_t::invalid_argument_k,
                "write straddling off_t limit rejected");

    constexpr u64_t high_offset_k = (u64_t {1} << 31) + 4096;
    auto [landed, write_status] = util::write_native_file(file, high_offset_k, written);
    expect_true(write_status && landed == written.size(), "write past 2 GiB: {}", write_status.description_);
    auto [arrived, read_status] = util::read_native_file(file, high_offset_k, read_back);
    expect_true(read_status && arrived == read_back.size() &&
                    std::equal(written.begin(), written.end(), read_back.begin(), read_back.end()),
                "read back past 2 GiB");

    constexpr u64_t over_size_max_k = (u64_t {1} << 32) + 4096;
    auto [tail_landed, tail_status] = util::write_native_file(file, over_size_max_k, std::span {written}.first(1));
    expect_true(tail_status && tail_landed == 1, "write past 4 GiB: {}", tail_status.description_);
    expect_true(util::close_native_file(file), "close sparse file");

    auto [mapped, map_status] = util::mapped_file_t::map(sz::string_view_t {path});
    if (std::in_range<std::size_t>(over_size_max_k + 1))
        expect_true(map_status && mapped.bytes().size() == over_size_max_k + 1 && mapped.bytes().back() == written[0],
                    "mapping a file past 4 GiB: {}", map_status.description_);
    else
        expect_true(!map_status && map_status.status_ == status_code_t::out_of_memory_k,
                    "mapping a file past 4 GiB refused");

    std::error_code ignored;
    std::filesystem::remove(path, ignored);
#endif // !UFORM_OS_WINDOWS_
}

/** Runs @ref test_class_parity under a ceiling naming each class of the ladder this build compiled,
 *  in both precisions. */
template <cpu_class_t... classes_>
static void run_class_parity(cpu_ladder<classes_...>, char const* path, encoded_t const& bf16_reference,
                             encoded_t const& e4m3_reference) {
    auto rung = [&]<cpu_class_t class_>() {
        if constexpr (cpu_class_compiled(class_) && class_ != cpu_ladder_floor_k) {
            uform_cpu_class_t const ceiling = static_cast<uform_cpu_class_t>(class_);
            std::string const label = fmt::format("test_class_parity({}, ", cpu_class_spelling(ceiling));
            run_test_case((label + "precision_t::bf16_k)").c_str(), test_class_parity, path, ceiling,
                          precision_t::bf16_k, bf16_reference, 5e-2);
            run_test_case((label + "precision_t::e4m3_k)").c_str(), test_class_parity, path, ceiling,
                          precision_t::e4m3_k, e4m3_reference, 1e-1);
        }
    };
    (rung.template operator()<classes_>(), ...);
}

int main(int argc, char** argv) {
    char const* const path = setting_text(argc, argv, "UFORM_TEST_CHECKPOINT", "--checkpoint");
    if (!path) return fmt::println(stderr, "{} needs --checkpoint <tiny.safetensors>", argv[0]), 1;
    start_test_run(argc, argv);
    auto [checkpoint, make_checkpoint_status] = checkpoint_to_load_t::make({path, std::strlen(path)});
    if (!expect_true(make_checkpoint_status, "checkpoint: {}", make_checkpoint_status.description_))
        return finish_test_run();
    run_test_case("test_checkpoint_round_trip", test_checkpoint_round_trip, checkpoint,
                  std::string {path} + ".round_trip");
    run_test_case("test_checkpoint_rejects_malformed_headers", test_checkpoint_rejects_malformed_headers);
    run_test_case("test_checkpoint_bounds", test_checkpoint_bounds);
    run_test_case("test_large_file_offsets", test_large_file_offsets, std::string {path} + ".sparse");
    run_test_case("test_arena_refuses_past_reserve", test_arena_refuses_past_reserve);
    run_test_case("test_expected_value_and_status", test_expected_value_and_status);
    run_test_case("test_checkup", test_checkup, path);
    run_test_case("test_tower_names_device_causes", test_tower_names_device_causes);
    auto [geometry, read_status] = geometry_t::from(checkpoint);
    if (!expect_true(read_status, "geometry: {}", read_status.description_)) return finish_test_run();

    fu::topology_t topology;
    if (!expect_true(!fu::failed(topology.harvest()), "topology discovery failed")) return finish_test_run();
    std::size_t const threads = fu::min_of(std::size_t {4},
                                           fu::max_of(std::size_t {1}, topology.logical_cores_count()));
    auto [pool, pool_status] = util::spawn_pool<fu::pool_t>(topology, threads, fu::caller_inclusive_k);
    if (!expect_true(pool_status, "the pool should spawn")) return finish_test_run();

    encoder_verbs<vendored_residency_t::ram_k> const& reference =
        *encoder_class_tables<vendored_residency_t::ram_k, cpu_ladder_floor_k>::find();
    encoded_t bf16_reference, e4m3_reference;
    nk_allocator_t heap {};
    [[maybe_unused]] nk_status_t const heaped = nk_allocator_init_heap(&heap, nk_default_alignment_k);
    auto const landed = [] { return true; }; // a host tower is done when its call returns
    // A skip, like a monoversioned class without E4M3 products, leaves its reference empty
    case_result_t const bf16_encoded = encode(reference, checkpoint, geometry, precision_t::bf16_k, pool, nullptr, heap,
                                              landed, bf16_reference);
    case_result_t const e4m3_encoded = encode(reference, checkpoint, geometry, precision_t::e4m3_k, pool, nullptr, heap,
                                              landed, e4m3_reference);
    if (!expect_true((bf16_encoded.skip_reason || !bf16_reference.states.empty()) &&
                         (e4m3_encoded.skip_reason || !e4m3_reference.states.empty()),
                     "the floor encodes in every precision it does not skip"))
        return finish_test_run();
    run_test_case("test_token_vectors_unit_length", test_token_vectors_unit_length, bf16_reference,
                  geometry.token_width);
    run_class_parity(cpu_ladder_t {}, path, bf16_reference, e4m3_reference);
    per_gpu_array<uform_gpu_device_t> const listed = listed_gpu_devices();
    for (i32_t const device : test_run.settings.devices) {
        run_test_case(fmt::format("test_device_parity({}, precision_t::bf16_k)", device).c_str(), test_device_parity,
                      checkpoint, geometry, listed[device], precision_t::bf16_k, bf16_reference, 5e-2);
        if (e4m3_encoded.skip_reason)
            run_test_case(fmt::format("test_device_parity({}, precision_t::e4m3_k)", device).c_str(),
                          [&] { return case_result_t::skipped(e4m3_encoded.skip_reason); });
        else
            run_test_case(fmt::format("test_device_parity({}, precision_t::e4m3_k)", device).c_str(),
                          test_device_parity, checkpoint, geometry, listed[device], precision_t::e4m3_k, e4m3_reference,
                          1e-1);
    }
    if (test_run.settings.devices.size() == 0)
        run_test_case("test_device_parity", [] { return case_result_t::skipped(no_gpu_device_k); });
    run_test_case("test_rust_parity", test_rust_parity, setting_text(argc, argv, "UFORM_TEST_STATES", "--states"),
                  setting_text(argc, argv, "UFORM_TEST_EMBEDDINGS", "--embeddings"), bf16_reference, geometry.hidden);
    return finish_test_run();
}
