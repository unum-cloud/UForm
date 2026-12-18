/**
 *  @file src/train.cpp
 *  @author Ash Vardanian
 *  @date October 18, 2026
 *  @brief The verbs of @c train.h over @c train::mesh_t and @c train::trainer_t : the mesh
 *      bootstrap, a trainer's construction from the C structs, its steps over caller items,
 *      and its checkpoints.
 *
 *  A mesh is made once per process over a VRAM executor, whose devices are its members, and
 *  used by every trainer made over the same executor; a trainer without one makes a one-process
 *  mesh of its own. Every option is explicit: the library never reads the environment.
 */

#include <cuda.h>      // `CUDA_SUCCESS`
#include <cuda_fp16.h> // `__float2half` - embeddings landing as Float16

#include <stringzilla/find.hpp> // `sz::contains`

#include "uform/train/trainer.hpp"

#include "lib.hpp"
#include "train/numerics.hpp" // `gpu_numerics_of`

namespace util = unum::uform::utilities;

using namespace unum::uform;
namespace ut = unum::uform::train;

using encoder::modality_t;
using util::b8_t;
using util::bf16_t;
using util::bf16r2_view_t;
using util::bytes_span_t;
using util::expected_t;
using util::f32_t;
using util::gpu_fault_code_t;
using util::gpu_fault_t;
using util::i32_t;
using util::mesh_shape_t;
using util::mesh_topology_t;
using util::multimem_tier_choice_t;
using util::optimizer_step_t;
using util::status_code_t;
using util::status_t;
using util::u32_t;
using util::u8_t;

/** What @c uform_mesh_t owns: the bootstrapped mesh over its executor's devices. */
struct uform_mesh_handle_t {
    uform_executor_t executor = nullptr;

    /** Counts the executor calls naming the mesh, which its free waits out. */
    fu::lifetime_t lifetime;

    /** Placed with the handle and never moved, as the trainers over it address it. */
    ut::mesh_t engine;
};

/** What an open trainer holds, released at once by its close: its run, the items source feeding
 *  it, and the host columns a step converts into; it runs over a mesh, the caller's or a
 *  one-process mesh of its own, whose executor the trainer runs on. */
struct trainer_contents_t {

    /** A one-process mesh of the trainer's own when the caller named none, declared first so it
     *  dies after the run and the items over it. */
    util::allocated_pointer<uform_mesh_handle_t, st::default_allocator_t> owned_mesh;

    uform_mesh_t mesh = nullptr;
    ut::trainer_t run;
    ut::items_source_t items;

    /** One step's modalities and sides in the engine's spelling, and its embeddings before they
     *  land in the arena. */
    st::basic_vector<modality_t> modalities;
    st::basic_vector<encoder::late_interaction_side_t> sides;
    st::basic_vector<b8_t> embeddings;
};

/** What @c uform_trainer_t owns: its contents until it is closed, then the shell that refuses every
 *  later call. */
struct uform_trainer_handle_t {
    util::allocated_pointer<trainer_contents_t, st::default_allocator_t> contents;

    /** Counts the executor calls naming the trainer, which its close and free wait out; closed by
     *  @c uform_trainer_close , after which they refuse. */
    fu::lifetime_t lifetime;
};

/** The C status a training failure crosses into: an objective or a modality the run left
 *  out is unsupported. */
[[nodiscard]] static uform_status_t train_status_of(expected_t const& failure) noexcept {
    return status_of(failure.status_);
}

/** Whether @p executor drives NVIDIA GPUs, the only residency training runs on. */
[[nodiscard]] static bool drives_vram(uform_executor_t executor) noexcept {
    return executor && std::holds_alternative<util::cuda_executor_t>(executor->device);
}

/** The CUDA ordinals of a VRAM @p executor 's devices, the members of its mesh. */
[[nodiscard]] static bool devices_of(uform_executor_t executor, st::basic_vector<i32_t>& devices) noexcept {
    util::cuda_executor_t const& gpus = std::get<util::cuda_executor_t>(executor->device);
    for (std::size_t index = 0; index != gpus.size(); ++index)
        if (st::failed(devices.push_back(static_cast<i32_t>(gpus.stream(index).ordinal)))) return false;
    return true;
}

/** The NumKong capabilities every GPU of a VRAM @p executor dispatches with, after its pin. */
[[nodiscard]] static nk_capability_t capabilities_of(uform_executor_t executor) noexcept {
    return numkong_capabilities_of(executor->gpu_class);
}

/** The static message an outcome holds for a fault a GPU recorded before it trapped. */
[[nodiscard]] static char const* fault_message(gpu_fault_code_t code) noexcept {
    switch (code) {
    case gpu_fault_code_t::none_k: return nullptr;
    case gpu_fault_code_t::barrier_deadline_k: return "A GPU waited past its deadline at a multimem barrier";
    case gpu_fault_code_t::flag_deadline_k: return "A GPU waited past its deadline for an InfiniBand round";
    case gpu_fault_code_t::completion_deadline_k: return "A GPU waited past its deadline for an InfiniBand completion";
    case gpu_fault_code_t::completion_error_k: return "An InfiniBand send completed with an error";
    case gpu_fault_code_t::nonfinite_signal_k: return "A telemetry probe sampled a non-finite value";
    }
    return nullptr;
}

/** The static messages one verb's engine failures hold, one per engine status, since the engine's
 *  own formatted description cannot outlive the call. */
struct failure_messages_t {
    char const* other;
    char const* out_of_memory;
    char const* invalid;
    char const* unsupported;
    char const* device;
    char const* io;
};

static constexpr failure_messages_t bootstrap_failures_k {
    "The mesh bootstrap failed",
    "Host memory ran out during the mesh bootstrap",
    "The mesh options are invalid: an index past the count, or peers without a directory and a job",
    "The processes disagree on the mesh's shape or GPU class",
    "A GPU of the mesh could not be probed or pinned",
    "The exchange directory could not be written, or a peer never arrived",
};

static constexpr failure_messages_t build_failures_k {
    "The trainer could not be built",
    "Device memory ran out building the trainer",
    "The trainer's geometry does not fit its devices",
    "The trainer's geometry is unsupported on these devices",
    "A device failed while building the trainer",
    "A peer never arrived to wire the trainer's collectives",
};

static constexpr failure_messages_t resume_failures_k {
    "The checkpoint could not be resumed",
    "Memory ran out placing the checkpoint",
    "The checkpoint is malformed or holds another geometry",
    "The checkpoint holds tensors of another geometry",
    "A device failed placing the checkpoint",
    "The checkpoint could not be read",
};

static constexpr failure_messages_t source_failures_k {
    "The items source could not be built",
    "Memory ran out building the items source",
    "The items source does not fit the trainer's batch",
    "The items source does not support the run's modalities",
    "A device failed building the items source",
    "The items source could not read what it stages",
};

static constexpr failure_messages_t step_failures_k {
    "The step failed",
    "Memory ran out during the step",
    "The step's items, choices or relations are invalid",
    "The step's items do not fit the run's envelope or modalities",
    "A device failed during the step",
    "A peer missed the step's exchange",
};

static constexpr failure_messages_t save_failures_k {
    "The checkpoint could not be written",
    "Memory ran out staging the checkpoint",
    "The checkpoint path or its tensors are invalid",
    "The checkpoint holds tensors the format cannot store",
    "The weights could not be read back from the devices",
    "The checkpoint file could not be written or renamed into place",
};

/** The engine's note on @p failure , else the message of @p messages naming its status. */
[[nodiscard]] static char const* message_of(expected_t const& failure, failure_messages_t const& messages) noexcept {
    if (failure.status_.note) return failure.status_.note;
    switch (failure.status_.code) {
    case status_code_t::out_of_memory_k: return messages.out_of_memory;
    case status_code_t::invalid_argument_k: return messages.invalid;
    case status_code_t::unsupported_k: return messages.unsupported;
    case status_code_t::device_k: return messages.device;
    case status_code_t::io_k: return messages.io;
    default: return messages.other;
    }
}

/** Whether @p path holds a NUL byte, which no path can and a C string would cut it short at. */
[[nodiscard]] static bool holds_nul(uform_bytes_view_t path) noexcept { return sz::contains(text_of(path), '\0'); }

/** Publish a training @p failure with the message of @p messages naming its status, or, when
 *  the device failed, with the first fault a GPU of @p mesh recorded before it trapped; a null
 *  @p mesh , one that dies with the call, has none. */
static bool propagate_train_error(expected_t const& failure, uform_mesh_handle_t* mesh, uform_outcome_t* outcome,
                                  failure_messages_t const& messages) noexcept {
    char const* message = message_of(failure, messages);
    if (failure.status_ == status_code_t::device_k && mesh)
        for (gpu_fault_t const& fault : mesh->engine.topology.faults())
            if (char const* const recorded = fault_message(fault.code)) {
                message = recorded;
                break;
            }
    return propagate_error(train_status_of(failure), outcome, message);
}

/** Bootstrap a mesh over @p executor 's devices from @p options into @p handle ; false once
 *  @p outcome records why not. */
[[nodiscard]] static bool bootstrap(uform_mesh_handle_t& handle, uform_executor_t executor,
                                    uform_mesh_options_t const& options, uform_outcome_t* outcome) noexcept {
    if (holds_nul(options.directory) || holds_nul(options.job))
        return propagate_error(uform_status_invalid_argument_k, outcome, "The directory and the job hold no NUL byte");
    st::basic_vector<i32_t> devices;
    if (!devices_of(executor, devices))
        return propagate_error(uform_status_out_of_memory_k, outcome, "Failed to list the devices");
    ut::mesh_options_t engine;
    engine.host_domain_index = static_cast<u32_t>(options.host_domain_index);
    engine.host_domain_count = options.host_domain_count ? static_cast<u32_t>(options.host_domain_count) : 1u;
    engine.gpus_per_multimem_domain = static_cast<u32_t>(options.gpus_per_multimem_domain);
    engine.directory = text_of(options.directory);
    engine.job = text_of(options.job);
    if (options.timeout_seconds > 0.0) engine.timeout_seconds = options.timeout_seconds;
    engine.capabilities = capabilities_of(executor);
    if (expected_t const joined = ut::mesh_t::make(handle.engine, engine, devices); !joined) {
        // The engine refuses a world its processes disagree on, as unsupported.
        uform_status_t const status = joined.status_ == status_code_t::unsupported_k ? uform_status_config_mismatch_k
                                                                                     : train_status_of(joined);
        return propagate_error(status, outcome, message_of(joined, bootstrap_failures_k));
    }
    handle.executor = executor;
    return true;
}

/** The engine's pair-loss form @p form names, or @p derived for its zero. */
[[nodiscard]] static ut::contrastive_pair_loss_form_t pair_loss_of(uform_pair_loss_form_t form,
                                                                   ut::contrastive_pair_loss_form_t derived) noexcept {
    switch (form) {
    case uform_pair_loss_form_balanced_k: return ut::contrastive_pair_loss_form_t::balanced_k;
    case uform_pair_loss_form_ranked_k: return ut::contrastive_pair_loss_form_t::ranked_k;
    case uform_pair_loss_form_sigmoid_k: return ut::contrastive_pair_loss_form_t::sigmoid_k;
    default: return derived;
    }
}

/** Fold every field of @p arguments into the engine's run description, or answer
 *  the refusal's message. */
[[nodiscard]] static char const* configure(uform_trainer_init_vram_t const& arguments,
                                           ut::trainer_config_t& config) noexcept {
    uform_batch_shape_t const& batch = arguments.batch;
    if (!arguments.depth || !arguments.hidden || arguments.hidden % 128)
        return "The depth must be positive and the width a positive multiple of 128";
    if (!batch.max_rows_per_device || !batch.max_segments_per_device || !batch.max_columns_per_row)
        return "The batch needs rows, segments and columns";
    if (!arguments.schedule.steps) return "The schedule needs steps";
    if (util::past_last_enumerator(arguments.objective, uform_objective_joint_k))
        return "The objective is not one the engine trains";
    if (arguments.contrastive.matryoshka_dimensions_count > ut::max_matryoshka_prefixes_k ||
        (arguments.contrastive.matryoshka_dimensions_count && !arguments.contrastive.matryoshka_dimensions))
        return "The Matryoshka widths are at most eight, and present when counted";
    if (util::past_last_enumerator(arguments.contrastive.pair_loss, uform_pair_loss_form_sigmoid_k) ||
        util::past_last_enumerator(arguments.late_interaction.pair_loss, uform_pair_loss_form_sigmoid_k))
        return "The pair loss is not one the engine trains";
    // The engine reads any negatives but the named ones as ambient
    if (util::past_last_enumerator(arguments.contrastive.negatives, uform_negatives_named_k))
        return "The negatives are not ones the engine draws";
    if (arguments.choices.weight > 0.0f && !batch.max_choices_per_item)
        return "Choices need the batch's max_choices_per_item";

    config.depth = static_cast<u32_t>(arguments.depth);
    config.hidden = static_cast<u32_t>(arguments.hidden);
    config.batch = encoder::multimodal_batch_shape_t {static_cast<u32_t>(batch.max_rows_per_device),
                                                      static_cast<u32_t>(batch.max_segments_per_device),
                                                      static_cast<u32_t>(batch.max_columns_per_row)};
    config.batch.max_bags_per_gpu = static_cast<u32_t>(batch.max_bags_per_device);
    config.batch.max_choices_per_segment = static_cast<u32_t>(batch.max_choices_per_item);
    if (batch.image.patch_side)
        config.batch.image = {static_cast<u32_t>(batch.image.patch_side),
                              batch.image.channels ? static_cast<u32_t>(batch.image.channels) : 4u};
    if (batch.video.patch_side)
        config.batch.video = {static_cast<u32_t>(batch.video.patch_side),
                              batch.video.channels ? static_cast<u32_t>(batch.video.channels) : 3u,
                              batch.video.tube_frames ? static_cast<u32_t>(batch.video.tube_frames) : 2u,
                              static_cast<u32_t>(batch.video.frame_stride)};
    if (batch.audio.chunk_samples)
        config.batch.audio = {static_cast<u32_t>(batch.audio.chunk_samples),
                              batch.audio.sample_rate ? static_cast<u32_t>(batch.audio.sample_rate) : 16000u};
    config.objective = static_cast<ut::objective_t>(arguments.objective);

    auto chosen = [](float value, float fallback) noexcept { return value != 0.0f ? value : fallback; };
    uform_masking_t const& masking = arguments.masking;
    config.masking.token_mask_probability = chosen(masking.token_mask_probability, 0.15f);
    config.masking.token_mean_span = chosen(masking.token_mean_span, 16.0f);
    config.masking.replace_fraction = chosen(masking.replace_fraction, 0.8f);
    config.masking.random_fraction = chosen(masking.random_fraction, 0.1f);
    config.image_mask_ratio = chosen(masking.image_mask_ratio, 0.75f);
    config.video_mask_ratio = chosen(masking.video_mask_ratio, 0.75f);
    config.audio_mask_ratio = chosen(masking.audio_mask_ratio, 0.75f);
    config.text_weight = chosen(masking.text_weight, 1.0f);
    config.image_weight = chosen(masking.image_weight, 1.0f);
    config.video_weight = chosen(masking.video_weight, 1.0f);
    config.audio_weight = chosen(masking.audio_weight, 1.0f);

    uform_contrastive_t const& contrastive = arguments.contrastive;
    config.contrastive.matryoshka_count = static_cast<u32_t>(contrastive.matryoshka_dimensions_count);
    for (std::size_t index = 0; index != contrastive.matryoshka_dimensions_count; ++index)
        config.contrastive.matryoshka_dimensions[index] = static_cast<u32_t>(contrastive.matryoshka_dimensions[index]);
    config.contrastive.temperature_groups = contrastive.temperature_groups
                                                ? static_cast<u32_t>(contrastive.temperature_groups)
                                                : 1u;
    config.contrastive.pair_loss = pair_loss_of(contrastive.pair_loss, ut::contrastive_pair_loss_form_t::sigmoid_k);
    // Each form starts at its own logit scale: the sigmoid sum at SigLIP's β=10, b=−10.
    bool const sigmoid = config.contrastive.pair_loss == ut::contrastive_pair_loss_form_t::sigmoid_k;
    config.contrastive.inverse_temperature = chosen(contrastive.inverse_temperature, sigmoid ? 10.0f : 1.0f);
    config.contrastive.bias = chosen(contrastive.bias, sigmoid ? -10.0f : 0.0f);
    config.contrastive.ambient_repulsion_weight = contrastive.negatives == uform_negatives_named_k
                                                      ? 0.0f
                                                      : chosen(contrastive.ambient_repulsion_weight, 1.0f);
    config.contrastive.max_edges_per_gpu = static_cast<u32_t>(contrastive.max_edges_per_device);

    uform_late_interaction_t const& late_interaction = arguments.late_interaction;
    config.late_interaction.weight = late_interaction.weight;
    config.late_interaction.width = late_interaction.width ? static_cast<u32_t>(late_interaction.width) : 128u;
    config.late_interaction.inverse_temperature = chosen(late_interaction.inverse_temperature, 1.0f);
    config.late_interaction.bias = late_interaction.bias;
    if (late_interaction.max_query_span)
        config.late_interaction.max_query_span = static_cast<u32_t>(late_interaction.max_query_span);
    config.late_interaction.max_query_tokens_per_gpu = static_cast<u32_t>(late_interaction.max_query_tokens_per_device);
    config.late_interaction.max_documents_per_gpu = static_cast<u32_t>(late_interaction.max_documents_per_device);
    config.late_interaction.max_document_tokens_per_gpu = static_cast<u32_t>(
        late_interaction.max_document_tokens_per_device);
    config.late_interaction.pair_loss = pair_loss_of(late_interaction.pair_loss,
                                                     ut::contrastive_pair_loss_form_t::ranked_k);
    config.choices.weight = arguments.choices.weight;
    config.choices.brier_weight = chosen(arguments.choices.brier_weight, 0.5f);

    config.learning_rate = chosen(arguments.schedule.learning_rate, 5.0e-4f);
    config.min_learning_rate = chosen(arguments.schedule.min_learning_rate, 1.0e-5f);
    config.warmup_steps = static_cast<u32_t>(arguments.schedule.warmup_steps);
    config.steps = static_cast<u32_t>(arguments.schedule.steps);
    config.seed = arguments.seed;
    return nullptr;
}

/** The C status a resume failure crosses into: a checkpoint of another geometry is a mismatch. */
[[nodiscard]] static uform_status_t resume_status_of(expected_t const& failure) noexcept {
    switch (failure.status_.code) {
    case status_code_t::invalid_argument_k:
    case status_code_t::unsupported_k: return uform_status_config_mismatch_k;
    default: return status_of(failure.status_);
    }
}

/** The edge set @p view over @p count items as the engine reads it. */
[[nodiscard]] static ut::item_edges_t edges_of(uform_edges_view_t const& view, std::size_t count) noexcept {
    if (!view.offsets) return {};
    std::size_t const edges = view.offsets[count];
    return {{{view.ids, edges}, {view.offsets, count + 1}}, {view.weights, view.weights ? edges : 0}};
}

/** Land the pooled vertex of every item of the last step in @p memory as @p scalar rows, zero for
 *  items that had no tokens. False once @p outcome records why not. */
[[nodiscard]] static bool land_embeddings(trainer_contents_t& held, std::size_t count, uform_scalar_t scalar,
                                          uform_arena_handle_t& memory, uform_rows_view_t& rows,
                                          uform_outcome_t* outcome) noexcept {
    std::size_t const bytes_per_value = scalar == uform_scalar_f32_k ? 4 : 2;
    if (scalar != uform_scalar_f32_k && scalar != uform_scalar_f16_k && scalar != uform_scalar_bf16_k)
        return propagate_error(uform_status_unsupported_layout_k, outcome, "Embeddings land as f32, f16 or bf16");
    auto [vertices, status] = held.items.pooled(held.run);
    if (!status) return propagate_error(status.status_, outcome, "The pooled vertices could not be read");
    std::size_t const hidden = vertices.extent(1), bytes = count * hidden * bytes_per_value;
    b8_t* const staging = held.embeddings.data();
    bytes_span_t const landing {staging, bytes};
    nk::tensor_span<f32_t, 2> const floats = nk::as_writable_values<f32_t>(landing).reshape<2>({count, hidden});
    nk::tensor_span<__half, 2> const halves = nk::as_writable_values<__half>(landing).reshape<2>({count, hidden});
    nk::tensor_span<bf16_t, 2> const bfloats = nk::as_writable_values<bf16_t>(landing).reshape<2>({count, hidden});
    for (std::size_t item = 0; item != count; ++item) {
        u32_t const vertex = held.items.destination(item);
        for (std::size_t column = 0; column != hidden; ++column) {
            f32_t const value = vertex != ~u32_t {0} ? __bfloat162float(vertices[vertex, column]) : 0.0f;
            if (scalar == uform_scalar_f32_k) floats[item, column] = value;
            else if (scalar == uform_scalar_f16_k) halves[item, column] = __float2half(value);
            else bfloats[item, column] = __float2bfloat16(value);
        }
    }
    std::size_t const wanted = bytes ? bytes : 1;
    if (util::status_t const reserved = reserve_arena(memory, chunked_arena_t::footprint(wanted)); reserved.failed())
        return propagate_error(reserved, outcome, "Failed to allocate the embeddings");
    void* const landed = memory.chunks.allocate(wanted);
    if (!landed) return propagate_error(uform_status_out_of_memory_k, outcome, "Failed to allocate the embeddings");
    util::executor_stream_t& stream = held.run.streams->stream(0);
    [[maybe_unused]] status_t const gpu_scope = stream.bind();
    // The caller reads the rows as soon as this returns, so the copy must land first.
    if (gpu_scope.failed() ||
        !util::copy_host_to_device(util::b8r1_view_t {staging, bytes},
                                   util::b8r1_span_t {static_cast<b8_t*>(landed), bytes}, stream) ||
        cuStreamSynchronize(util::native_stream(stream)) != CUDA_SUCCESS)
        return propagate_error(uform_status_device_k, outcome, "The embeddings could not land in the arena");
    rows = {landed, hidden * bytes_per_value, hidden, scalar};
    return true;
}

/** The body of @c uform_mesh_bootstrap , which its entry runs inside the caller's context. */
static void mesh_bootstrap_(uform_mesh_bootstrap_t* arguments, uform_outcome_t* outcome) noexcept {
    if (!arguments->mesh)
        return propagate_error(uform_status_invalid_argument_k, outcome, "The mesh output must not be null"), void();
    *arguments->mesh = nullptr;
    if (util::past_last_enumerator(arguments->completion, uform_completion_deferred_k))
        return propagate_error(uform_status_invalid_argument_k, outcome, "The completion names no value"), void();
    if (!drives_vram(arguments->executor))
        return propagate_error(uform_status_device_k, outcome, "The verb needs a VRAM executor"), void();
    util::allocated_pointer<uform_mesh_handle_t, st::default_allocator_t> mesh =
        util::allocate_unique<uform_mesh_handle_t>(st::default_allocator_t {});
    if (!mesh) return propagate_error(uform_status_out_of_memory_k, outcome, "Failed to allocate the mesh"), void();
    if (!bootstrap(*mesh, arguments->executor, arguments->options, outcome)) return;
    *arguments->mesh = mesh.release();
    propagate_error(uform_status_success_k, outcome, nullptr);
}

/** The body of @c uform_trainer_init_vram , which its entry runs inside the caller's context. */
static void trainer_init_vram_(uform_trainer_init_vram_t* arguments, uform_outcome_t* outcome) noexcept {
    if (!arguments->trainer)
        return propagate_error(uform_status_invalid_argument_k, outcome, "The trainer output must not be null"), void();
    *arguments->trainer = nullptr;
    if (util::past_last_enumerator(arguments->completion, uform_completion_deferred_k))
        return propagate_error(uform_status_invalid_argument_k, outcome, "The completion names no value"), void();
    uform_executor_t const executor = arguments->executor;
    if (!drives_vram(executor))
        return propagate_error(uform_status_device_k, outcome, "The verb needs a VRAM executor"), void();
    if (arguments->mesh && arguments->mesh->executor != executor)
        return propagate_error(uform_status_invalid_argument_k, outcome, "The mesh was made over another executor"),
               void();
    // Training drives the executor's streams, so a second call on it answers contended
    auto [claim, claim_status] = std::get<util::cuda_executor_t>(executor->device).claim();
    if (claim_status.failed())
        return propagate_error(uform_status_contended_k, outcome, "Another call holds the executor"), void();
    ut::trainer_config_t config;
    if (char const* refused = configure(*arguments, config))
        return propagate_error(uform_status_invalid_argument_k, outcome, refused), void();
    if (holds_nul(arguments->resume))
        return propagate_error(uform_status_invalid_argument_k, outcome, "The resume path holds a NUL byte"), void();

    util::allocated_pointer<trainer_contents_t, st::default_allocator_t> held =
        util::allocate_unique<trainer_contents_t>(st::default_allocator_t {});
    if (!held) return propagate_error(uform_status_out_of_memory_k, outcome, "Failed to allocate the trainer"), void();
    if (!arguments->mesh) {
        held->owned_mesh = util::allocate_unique<uform_mesh_handle_t>(st::default_allocator_t {});
        if (!held->owned_mesh)
            return propagate_error(uform_status_out_of_memory_k, outcome, "Failed to allocate the mesh"), void();
        if (!bootstrap(*held->owned_mesh, executor, uform_mesh_options_t {}, outcome)) return;
    }
    held->mesh = arguments->mesh ? arguments->mesh : held->owned_mesh.get();
    st::basic_vector<i32_t> devices;
    if (!devices_of(executor, devices))
        return propagate_error(uform_status_out_of_memory_k, outcome, "Failed to allocate the trainer"), void();
    if (expected_t const built = ut::trainer_t::make(held->run, held->mesh->engine,
                                                     std::get<util::cuda_executor_t>(executor->device), config, devices,
                                                     ut::gpu_numerics_of(capabilities_of(executor)));
        !built)
        return propagate_train_error(built, arguments->mesh, outcome, build_failures_k), void();
    if (arguments->resume.length) {
        if (expected_t const resumed = held->run.resume(text_of(arguments->resume)); !resumed)
            return propagate_error(resume_status_of(resumed), outcome, message_of(resumed, resume_failures_k)), void();
        std::size_t const tensors = held->run.replicas[0].weights.size();
        progress_ticks_t ticks(arguments->progress, tensors);
        if (ticks(tensors) == continuation_t::cancel_k)
            return propagate_error(uform_status_cancelled_k, outcome, "The handler cancelled the resume"), void();
    }
    if (expected_t const sourced = ut::items_source_t::make(held->items, held->run); !sourced)
        return propagate_train_error(sourced, arguments->mesh, outcome, source_failures_k), void();
    std::size_t const segments = devices.size() * config.batch.max_segments_per_gpu;
    if (st::failed(held->modalities.resize(segments)) || st::failed(held->sides.resize(segments)) ||
        st::failed(held->embeddings.resize(segments * config.hidden * sizeof(f32_t))))
        return propagate_error(uform_status_out_of_memory_k, outcome, "Failed to allocate the step columns"), void();
    util::allocated_pointer<uform_trainer_handle_t, st::default_allocator_t> trainer =
        util::allocate_unique<uform_trainer_handle_t>(st::default_allocator_t {});
    if (!trainer)
        return propagate_error(uform_status_out_of_memory_k, outcome, "Failed to allocate the trainer"), void();
    trainer->contents = std::move(held);
    *arguments->trainer = trainer.release();
    propagate_error(uform_status_success_k, outcome, nullptr);
}

/** The body of @c uform_trainer_step , which its entry runs inside the caller's context. */
static void trainer_step_(uform_trainer_step_t* arguments, uform_outcome_t* outcome) noexcept {
    uform_arena_t const requested = arguments->embeddings ? arguments->arena : nullptr;
    if (!arguments->trainer)
        return propagate_error(uform_status_uninitialized_k, outcome, "The trainer is null or closed"), void();
    if (util::past_last_enumerator(arguments->completion, uform_completion_deferred_k))
        return propagate_error(uform_status_invalid_argument_k, outcome, "The completion names no value"), void();
    trainer_contents_t* const held = arguments->trainer->contents.get();
    if (held->mesh->executor != arguments->executor)
        return propagate_error(uform_status_invalid_argument_k, outcome, "The trainer runs on its own executor"),
               void();
    // Training drives the executor's streams, so a second call on it answers contended
    auto [claim, claim_status] = std::get<util::cuda_executor_t>(arguments->executor->device).claim();
    if (claim_status.failed())
        return propagate_error(uform_status_contended_k, outcome, "Another call holds the executor"), void();
    ut::trainer_t& trainer = held->run;
    ut::trainer_config_t const& config = trainer.config;
    std::size_t const count = arguments->count;
    uform_tape_view_t const& contents = arguments->contents;
    if (count > held->modalities.size())
        return propagate_error(uform_status_shape_mismatch_k, outcome, "More items than the devices' envelopes hold"),
               void();
    if (count && (!arguments->modalities || !contents.data || !contents.offsets))
        return propagate_error(uform_status_invalid_argument_k, outcome, "The items need modalities and contents"),
               void();
    if (!offsets_ascend(contents, count) || !offsets_ascend(arguments->choices, count) ||
        !offsets_ascend(arguments->choice_targets, count) || !offsets_ascend(arguments->relations.attract, count) ||
        !offsets_ascend(arguments->relations.repel, count))
        return propagate_error(uform_status_invalid_argument_k, outcome, "A tape's offsets descend"), void();
    if (count && util::stored_enum_value(contents.scalar) != uform_scalar_u8_k)
        return propagate_error(uform_status_unsupported_layout_k, outcome, "Training items are bytes"), void();
    for (std::size_t item = 0; item != count; ++item) {
        if (util::past_last_enumerator(arguments->modalities[item], uform_modality_audio_k))
            return propagate_error(uform_status_invalid_argument_k, outcome, "An item's modality is unrecognized"),
                   void();
        held->modalities[item] = static_cast<modality_t>(arguments->modalities[item]);
    }
    if (arguments->bags && !config.batch.max_bags_per_gpu)
        return propagate_error(uform_status_invalid_argument_k, outcome, "Bags need the batch's bag budget"), void();
    for (std::size_t item = 0; arguments->sides && item != count; ++item) {
        if (util::past_last_enumerator(arguments->sides[item], uform_late_interaction_side_query_and_document_k))
            return propagate_error(uform_status_invalid_argument_k, outcome, "An item's side is unrecognized"), void();
        held->sides[item] = static_cast<encoder::late_interaction_side_t>(arguments->sides[item]);
    }
    uform_tape_view_t const &choices = arguments->choices, &targets = arguments->choice_targets;
    if (choices.offsets && !config.chooses())
        return propagate_error(uform_status_unsupported_k, outcome, "The run trains no choices"), void();
    if (choices.offsets && count && (!choices.data || !targets.data || !targets.offsets))
        return propagate_error(uform_status_invalid_argument_k, outcome, "Choices need bytes and targets"), void();
    if (choices.offsets && count &&
        (util::stored_enum_value(choices.scalar) != uform_scalar_u8_k ||
         util::stored_enum_value(targets.scalar) != uform_scalar_f32_k))
        return propagate_error(uform_status_unsupported_layout_k, outcome, "Choices are bytes, their targets f32"),
               void();
    for (std::size_t item = 0; choices.offsets && item != count; ++item) {
        std::size_t const offered = choices.offsets[item + 1] - choices.offsets[item];
        if (targets.offsets[item + 1] - targets.offsets[item] != offered)
            return propagate_error(uform_status_shape_mismatch_k, outcome, "Every choice needs one target"), void();
    }
    uform_edges_view_t const& attract = arguments->relations.attract;
    if (config.contrasts() && (!attract.offsets || attract.offsets[count] == attract.offsets[0]))
        return propagate_error(uform_status_invalid_argument_k, outcome, "A contrastive step names attract edges"),
               void();
    if (arguments->embeddings && !config.contrasts())
        return propagate_error(uform_status_unsupported_k, outcome, "Only a contrastive objective pools items"), void();
    if (arguments->embeddings && !listed_in(scalars_k, arguments->outputs_scalar))
        return propagate_error(uform_status_invalid_argument_k, outcome, "The outputs scalar names no value"), void();
    uform_relations_view_t const& relations = arguments->relations;
    if (requested)
        if (uform_outcome_t const refused = rewind_arena(
                requested, arguments->executor,
                {contents.data, contents.offsets, arguments->modalities, arguments->bags, arguments->temperature_groups,
                 choices.data, choices.offsets, targets.data, targets.offsets, relations.attract.offsets,
                 relations.attract.ids, relations.attract.weights, relations.repel.offsets, relations.repel.ids,
                 relations.repel.weights, relations.ignore.offsets, relations.ignore.ids, relations.ignore.weights});
            refused.status != uform_status_success_k)
            return propagate_error(refused.status, outcome, refused.message), void();
    uform_arena_t const arena = requested;

    ut::items_source_t& source = held->items;
    source.items = {{held->modalities.data(), count},
                    tape_of<b8_t const>(contents, count),
                    {arguments->bags, arguments->bags ? count : 0},
                    {arguments->temperature_groups, arguments->temperature_groups ? count : 0},
                    edges_of(attract, count),
                    edges_of(arguments->relations.repel, count),
                    edges_of(arguments->relations.ignore, count),
                    {held->sides.data(), arguments->sides ? count : 0},
                    {tape_of<u8_t const>(choices, count), tape_of<f32_t const>(targets, count)}};
    optimizer_step_t const optimizer_step {trainer.completed_steps};
    ut::step_report_t report;
    if (expected_t const stepped = trainer.step(ut::batch_source_of(source), optimizer_step, report); !stepped)
        return propagate_train_error(stepped, held->mesh, outcome, step_failures_k), void();
    if (arguments->stats) {
        ut::telemetry_t const telemetry = trainer.telemetry(optimizer_step);
        *arguments->stats = {optimizer_step.ordinal + 1u,
                             report.learning_rate,
                             telemetry.composite(),
                             telemetry.contrastive,
                             telemetry.token_ce / config.text_weight,
                             telemetry.image_mse / config.image_weight,
                             telemetry.video_mse / config.video_weight,
                             telemetry.audio_mse / config.audio_weight,
                             telemetry.late_interaction,
                             config.chooses() ? telemetry.choices / config.choices.weight : 0.0f,
                             report.truncated,
                             telemetry.dropped};
    }
    if (arguments->embeddings) {
        if (!land_embeddings(*held, count, arguments->outputs_scalar, *arena, *arguments->embeddings, outcome)) return;
    }
    propagate_error(uform_status_success_k, outcome, nullptr);
}

/** The body of @c uform_trainer_save , which its entry runs inside the caller's context. */
static void trainer_save_(uform_trainer_save_t* arguments, uform_outcome_t* outcome) noexcept {
    if (!arguments->trainer)
        return propagate_error(uform_status_uninitialized_k, outcome, "The trainer is null or closed"), void();
    if (util::past_last_enumerator(arguments->completion, uform_completion_deferred_k))
        return propagate_error(uform_status_invalid_argument_k, outcome, "The completion names no value"), void();
    trainer_contents_t* const held = arguments->trainer->contents.get();
    if (held->mesh->executor != arguments->executor || !arguments->path.length)
        return propagate_error(uform_status_invalid_argument_k, outcome, "The trainer, its executor and a path"),
               void();
    if (holds_nul(arguments->path))
        return propagate_error(uform_status_invalid_argument_k, outcome, "The path holds a NUL byte"), void();
    // Training drives the executor's streams, so a second call on it answers contended
    auto [claim, claim_status] = std::get<util::cuda_executor_t>(arguments->executor->device).claim();
    if (claim_status.failed())
        return propagate_error(uform_status_contended_k, outcome, "Another call holds the executor"), void();
    if (expected_t const saved = held->run.save(text_of(arguments->path)); !saved)
        return propagate_train_error(saved, held->mesh, outcome, save_failures_k), void();
    std::size_t const tensors = held->run.replicas[0].weights.size();
    progress_ticks_t ticks(arguments->progress, tensors);
    [[maybe_unused]] continuation_t const reported = ticks(tensors);
    propagate_error(uform_status_success_k, outcome, nullptr);
}

/** Serves @p arguments through @p body_ , bringing the caller's context back before the call
 *  finishes, whichever device the body selected. */
template <auto body_, typename arguments_type_>
static prepared_call_t serve_in_callers_context(arguments_type_& arguments) noexcept {
    CUcontext caller = nullptr;
    cuCtxGetCurrent(&caller);
    prepared_call_t prepared;
    body_(&arguments, &prepared.outcome);
    cuCtxSetCurrent(caller);
    return prepared;
}

extern "C" {

UFORM_EXPORT int uform_training_compiled(void) { return 1; }

UFORM_EXPORT void uform_mesh_bootstrap(uform_mesh_bootstrap_t* arguments) {
    route<&serve_in_callers_context<&mesh_bootstrap_, uform_mesh_bootstrap_t>>(arguments);
}

UFORM_EXPORT void uform_mesh_describe(uform_mesh_describe_t* arguments) {
    uform_outcome_t* const outcome = arguments->outcome;
    if (!arguments->mesh)
        return propagate_error(uform_status_uninitialized_k, outcome, "The mesh must not be null"), void();
    if (!arguments->description)
        return propagate_error(uform_status_invalid_argument_k, outcome, "The description must not be null"), void();
    uform_executor_t const executor = arguments->mesh->executor;
    lifetime_call_t const call {executor->lifetime};
    if (!call.entered())
        return propagate_error(uform_status_uninitialized_k, outcome, "The executor was closed"), void();
    mesh_topology_t const& topology = arguments->mesh->engine.topology;
    mesh_shape_t const& shape = topology.shape;
    st::basic_vector<i32_t> devices;
    if (!devices_of(executor, devices))
        return propagate_error(uform_status_out_of_memory_k, outcome, "Failed to list the devices"), void();
    auto [choice, status] = multimem_tier_choice_t::make(shape.gpus_per_multimem_domain, devices);
    if (!status) return propagate_error(status.status_, outcome, "The multimem tier could not be probed"), void();
    uform_mesh_description_t& description = *arguments->description;
    description.gpus_per_host_domain = shape.gpus_per_host_domain;
    description.gpus_per_multimem_domain = shape.gpus_per_multimem_domain;
    description.gpus_per_colocated_domain = shape.gpus_per_colocated_domain;
    description.host_domain_index = topology.host_domain_index;
    description.first_gpu_index = topology.first_gpu_index();
    description.multimem_tier = static_cast<uform_multimem_tier_t>(choice.tier);
    description.gpu_class = static_cast<uform_gpu_class_t>(executor->gpu_class);
    propagate_error(uform_status_success_k, outcome, nullptr);
}

UFORM_EXPORT void uform_mesh_free(uform_mesh_t mesh) {
    if (!mesh) return;
    // The mesh holds nothing a close releases, so its close only waits out the calls naming it
    [[maybe_unused]] bool const released = mesh->lifetime.close<floor_waiter_t, floor_atomic_ref>();
    util::allocated_pointer<uform_mesh_handle_t, st::default_allocator_t> {mesh}.reset();
}

UFORM_EXPORT void uform_trainer_init_vram(uform_trainer_init_vram_t* arguments) {
    route<&serve_in_callers_context<&trainer_init_vram_, uform_trainer_init_vram_t>>(arguments);
}

UFORM_EXPORT void uform_trainer_step(uform_trainer_step_t* arguments) {
    route<&serve_in_callers_context<&trainer_step_, uform_trainer_step_t>>(arguments);
}

UFORM_EXPORT void uform_trainer_save(uform_trainer_save_t* arguments) {
    route<&serve_in_callers_context<&trainer_save_, uform_trainer_save_t>>(arguments);
}

UFORM_EXPORT void uform_trainer_close(uform_trainer_t trainer) {
    if (!trainer || !trainer->lifetime.close<floor_waiter_t, floor_atomic_ref>()) return;
    trainer->contents.reset(); // the run before a mesh of its own
    trainer->lifetime.settle<floor_waiter_t, floor_atomic_ref>();
}

UFORM_EXPORT void uform_trainer_free(uform_trainer_t trainer) {
    if (!trainer) return;
    if (trainer->lifetime.close<floor_waiter_t, floor_atomic_ref>()) trainer->contents.reset();
    util::allocated_pointer<uform_trainer_handle_t, st::default_allocator_t> {trainer}.reset();
}

} // extern "C"
