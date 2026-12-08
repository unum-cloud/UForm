/**
 *  @file javascript/encode.c
 *  @author Ash Vardanian
 *  @date October 17, 2026
 *  @brief The Node-API forward passes: text, images, video and audio in, pooled
 *      embeddings, per-token states, token vectors and choice probabilities viewed inside
 *      the caller's arena out.
 *
 *  Every verb takes the executor and the completion first, so one native function serves the
 *  calling thread, a blocking receiver and a deferred one alike, then its tape, then the arena, the
 *  surfaces it keeps, the scalar they land as, and the progress handler a call on the calling
 *  thread may take.
 */
#include "lib.h"

#pragma region Calls

/** An encode call: the shared header, then every output an encode verb lands. */
typedef struct uform_js_encode_call_t {

    /** The outcome, the answer builder and the held handles. */
    uform_js_call_t header;

    /** The inputs a deferred call holds until it is final, each @c NULL when absent. */
    struct {
        napi_ref contents_data, contents_offsets, heights, widths;
    } inputs;

    /** The pooled embeddings, one row per item. */
    uform_rows_view_t embeddings;

    /** The final-norm states, one row per token kept. */
    uform_rows_tape_view_t states;

    /** The token head's unit vectors, one row per token kept. */
    uform_rows_tape_view_t token_vectors;

    /** The report every encode verb fills, whose four types share one layout. */
    union {
        uform_text_encode_stats_t text;
        uform_image_encode_stats_t image;
        uform_video_encode_stats_t video;
        uform_audio_encode_stats_t audio;
    } stats;

    /** Items on the batch axis. */
    size_t count;

    /** The surfaces the caller asked for, as @c uform_js_outputs_t flags. */
    uint32_t outputs;
} uform_js_encode_call_t;

/** What every encode verb reads before its own inputs. */
typedef struct uform_js_encode_arguments_t {
    uform_executor_t executor;
    uform_completion_t completion;
    uform_tape_view_t tape;
    uform_arena_t arena;
    uform_scalar_t outputs_scalar;
    uform_progress_t progress;
    uform_rows_view_t* embeddings;
    uform_rows_tape_view_t* states;
    uform_rows_tape_view_t* token_vectors;
} uform_js_encode_arguments_t;

/** Builds the @c {truncated, tokens} report every encode and choose call fills. */
static napi_value uform_js_stats_object(napi_env env, uform_text_encode_stats_t const* stats) {
    static char const* const names[] = {"truncated", "tokens"};
    napi_value const values[] = {uform_js_number(env, stats->truncated), uform_js_number(env, stats->tokens)};
    return uform_js_object(env, 2, names, values);
}

/** Views the ragged rows of @p count items as @c {data, rows, columns, stride, scalar, offsets},
 *  set as @p name of @p object; @c false with an exception pending. */
static bool uform_js_rows_tape_set(napi_env env, napi_value object, char const* name, napi_value arena,
                                   uform_rows_tape_view_t const* tape, size_t count) {
    size_t const rows = tape->offsets ? tape->offsets[count] : 0;
    napi_value const offsets = uform_js_offsets_view(env, arena, tape->offsets, count);
    napi_value const viewed = offsets ? uform_js_rows_object(env, arena, &tape->rows, rows) : NULL;
    return viewed && napi_set_named_property(env, viewed, "offsets", offsets) == napi_ok &&
           napi_set_named_property(env, object, name, viewed) == napi_ok;
}

static void uform_js_release_encode(napi_env env, uform_js_call_t* call) {
    uform_js_encode_call_t* const encode = (uform_js_encode_call_t*)call;
    uform_js_reference_drop(env, &encode->inputs.contents_data);
    uform_js_reference_drop(env, &encode->inputs.contents_offsets);
    uform_js_reference_drop(env, &encode->inputs.heights);
    uform_js_reference_drop(env, &encode->inputs.widths);
}

static napi_value uform_js_finish_encode(napi_env env, uform_js_call_t* call, napi_value arena) {
    uform_js_encode_call_t const* const encode = (uform_js_encode_call_t const*)call;
    napi_value object = NULL, stats = NULL, embeddings = NULL;
    if (!(stats = uform_js_stats_object(env, &encode->stats.text)) || napi_create_object(env, &object) != napi_ok ||
        napi_set_named_property(env, object, "stats", stats) != napi_ok) {
        uform_js_throw(env, uform_status_internal_k, "Could not publish the outputs");
        return NULL;
    }
    if (encode->outputs & uform_js_outputs_embeddings_k) {
        embeddings = uform_js_rows_object(env, arena, &encode->embeddings, encode->count);
        if (!embeddings || napi_set_named_property(env, object, "embeddings", embeddings) != napi_ok) return NULL;
    }
    if (encode->outputs & uform_js_outputs_states_k &&
        !uform_js_rows_tape_set(env, object, "states", arena, &encode->states, encode->count))
        return NULL;
    if (encode->outputs & uform_js_outputs_token_vectors_k &&
        !uform_js_rows_tape_set(env, object, "tokenVectors", arena, &encode->token_vectors, encode->count))
        return NULL;
    return object;
}

/**
 *  @brief Opens an encode call, reading the executor, the completion, the tape in arguments two and
 *      three, and the arena, the surfaces, the scalar and the progress handler from argument
 *      @p tail on.
 *  @return The call, or @c NULL with an exception pending.
 */
static uform_js_encode_call_t* uform_js_encode_open(napi_env env, napi_callback_info info, size_t wanted,
                                                    napi_value* arguments, napi_value* self,
                                                    uform_js_encode_call_t* local, napi_typedarray_type element_type,
                                                    size_t tail, uform_model_t* model,
                                                    uform_js_encode_arguments_t* parsed) {
    uform_js_model_t* const wrapped = (uform_js_model_t*)uform_js_self(env, info, wanted, arguments, self);
    if (wrapped && !wrapped->handle) uform_js_throw(env, uform_status_uninitialized_k, "The model was freed");
    if (!wrapped || !wrapped->handle) return NULL;
    *model = wrapped->handle;
    uform_js_encode_call_t* const call = (uform_js_encode_call_t*)uform_js_call_open_on(
        env, arguments, &local->header, sizeof(*local), &parsed->executor, &parsed->completion);
    if (!call) return NULL;
    size_t outputs = 0;
    if (!uform_js_tape_from_value(env, arguments[2], arguments[3], "inputs", element_type, &call->header, &call->count,
                                  &parsed->tape) ||
        !uform_js_size_from_value(env, arguments[tail + 1], "outputs", &outputs) ||
        !uform_js_scalar_from_value(env, arguments[tail + 2], "outputsScalar", &parsed->outputs_scalar) ||
        !uform_js_progress_from_value(env, arguments[tail + 3], parsed->executor, &call->header, &parsed->progress) ||
        !uform_js_arena_from_value(env, arguments[tail], &call->header, &parsed->arena)) {
        uform_js_call_abandon(&call->header, &local->header);
        return NULL;
    }
    call->outputs = (uint32_t)outputs;
    call->header.finish = uform_js_finish_encode;
    call->header.release = uform_js_release_encode;
    parsed->embeddings = outputs & uform_js_outputs_embeddings_k ? &call->embeddings : NULL;
    parsed->states = outputs & uform_js_outputs_states_k ? &call->states : NULL;
    parsed->token_vectors = outputs & uform_js_outputs_token_vectors_k ? &call->token_vectors : NULL;
    return call;
}

#pragma endregion Calls

#pragma region Verbs

/** Which encoded-file verb a shared body serves. */
typedef enum uform_js_files_t {
    uform_js_files_text_k,
    uform_js_files_image_k,
    uform_js_files_video_k,
    uform_js_files_audio_k,
} uform_js_files_t;

/** @c textEncode, @c imageEncode, @c videoEncode and @c audioEncode(executor, completion, bytes,
 *  offsets, arena, outputs, outputsScalar, progress) → @c {embeddings, states, stats}, viewed
 *  inside @p arena. */
static napi_value uform_js_encode_files(napi_env env, napi_callback_info info, uform_js_files_t verb) {
    napi_value arguments[8], self = NULL, deferred = NULL;
    uform_js_encode_call_t local;
    uform_js_encode_arguments_t parsed;
    uform_model_t model = NULL;
    uform_js_encode_call_t* const call = uform_js_encode_open(env, info, 8, arguments, &self, &local, napi_uint8_array,
                                                              4, &model, &parsed);
    if (!call) return NULL;
    uform_js_input_t const inputs[] = {{arguments[2], &call->inputs.contents_data},
                                       {arguments[3], &call->inputs.contents_offsets}};
    if (!uform_js_call_hold(env, &call->header, &local.header, self, arguments[0], arguments[4], inputs,
                            sizeof(inputs) / sizeof(inputs[0]), &deferred))
        return NULL;
    uform_outcome_t* const outcome = &call->header.outcome;
    switch (verb) {
    case uform_js_files_text_k: {
        uform_text_encode_t encode = {.model = model,
                                      .executor = parsed.executor,
                                      .outcome = outcome,
                                      .completion = parsed.completion,
                                      .count = call->count,
                                      .texts = parsed.tape,
                                      .embeddings = parsed.embeddings,
                                      .states = parsed.states,
                                      .token_vectors = parsed.token_vectors,
                                      .arena = parsed.arena,
                                      .outputs_scalar = parsed.outputs_scalar,
                                      .progress = parsed.progress,
                                      .stats = &call->stats.text};
        uform_text_encode(&encode);
    } break;
    case uform_js_files_image_k: {
        uform_image_encode_t encode = {.model = model,
                                       .executor = parsed.executor,
                                       .outcome = outcome,
                                       .completion = parsed.completion,
                                       .count = call->count,
                                       .images = parsed.tape,
                                       .embeddings = parsed.embeddings,
                                       .states = parsed.states,
                                       .token_vectors = parsed.token_vectors,
                                       .arena = parsed.arena,
                                       .outputs_scalar = parsed.outputs_scalar,
                                       .progress = parsed.progress,
                                       .stats = &call->stats.image};
        uform_image_encode(&encode);
    } break;
    case uform_js_files_video_k: {
        uform_video_encode_t encode = {.model = model,
                                       .executor = parsed.executor,
                                       .outcome = outcome,
                                       .completion = parsed.completion,
                                       .count = call->count,
                                       .videos = parsed.tape,
                                       .embeddings = parsed.embeddings,
                                       .states = parsed.states,
                                       .token_vectors = parsed.token_vectors,
                                       .arena = parsed.arena,
                                       .outputs_scalar = parsed.outputs_scalar,
                                       .progress = parsed.progress,
                                       .stats = &call->stats.video};
        uform_video_encode(&encode);
    } break;
    case uform_js_files_audio_k: {
        uform_audio_encode_t encode = {.model = model,
                                       .executor = parsed.executor,
                                       .outcome = outcome,
                                       .completion = parsed.completion,
                                       .count = call->count,
                                       .recordings = parsed.tape,
                                       .embeddings = parsed.embeddings,
                                       .states = parsed.states,
                                       .token_vectors = parsed.token_vectors,
                                       .arena = parsed.arena,
                                       .outputs_scalar = parsed.outputs_scalar,
                                       .progress = parsed.progress,
                                       .stats = &call->stats.audio};
        uform_audio_encode(&encode);
    } break;
    }
    return uform_js_call_answer(env, &call->header, &local.header, arguments[4], deferred);
}

static napi_value uform_js_text_encode(napi_env env, napi_callback_info info) {
    return uform_js_encode_files(env, info, uform_js_files_text_k);
}

static napi_value uform_js_image_encode(napi_env env, napi_callback_info info) {
    return uform_js_encode_files(env, info, uform_js_files_image_k);
}

static napi_value uform_js_video_encode(napi_env env, napi_callback_info info) {
    return uform_js_encode_files(env, info, uform_js_files_video_k);
}

static napi_value uform_js_audio_encode(napi_env env, napi_callback_info info) {
    return uform_js_encode_files(env, info, uform_js_files_audio_k);
}

/** @c imageEncodePixels(executor, completion, rgb, offsets, heights, widths, arena, outputs,
 *  outputsScalar, progress) → @c {embeddings, states, stats}, viewed inside @p arena. */
static napi_value uform_js_image_encode_pixels(napi_env env, napi_callback_info info) {
    napi_value arguments[10], self = NULL, deferred = NULL;
    uform_js_encode_call_t local;
    uform_js_encode_arguments_t parsed;
    uform_model_t model = NULL;
    uform_js_encode_call_t* const call = uform_js_encode_open(env, info, 10, arguments, &self, &local, napi_uint8_array,
                                                              6, &model, &parsed);
    if (!call) return NULL;
    void *heights = NULL, *widths = NULL;
    size_t heights_count = 0, widths_count = 0;
    if (!uform_js_array_from_value(env, arguments[4], "heights", napi_uint32_array, &heights, &heights_count) ||
        !uform_js_array_from_value(env, arguments[5], "widths", napi_uint32_array, &widths, &widths_count)) {
        uform_js_call_abandon(&call->header, &local.header);
        return NULL;
    }
    if (heights_count != call->count || widths_count != call->count) {
        uform_js_call_abandon(&call->header, &local.header);
        uform_js_throw(env, uform_status_shape_mismatch_k, "Every image needs one height and one width");
        return NULL;
    }
    uform_js_input_t const inputs[] = {{arguments[2], &call->inputs.contents_data},
                                       {arguments[3], &call->inputs.contents_offsets},
                                       {arguments[4], &call->inputs.heights},
                                       {arguments[5], &call->inputs.widths}};
    if (!uform_js_call_hold(env, &call->header, &local.header, self, arguments[0], arguments[6], inputs,
                            sizeof(inputs) / sizeof(inputs[0]), &deferred))
        return NULL;
    uform_image_encode_pixels_t encode = {.model = model,
                                          .executor = parsed.executor,
                                          .outcome = &call->header.outcome,
                                          .completion = parsed.completion,
                                          .count = call->count,
                                          .pixels = parsed.tape,
                                          .heights = (uint32_t const*)heights,
                                          .widths = (uint32_t const*)widths,
                                          .embeddings = parsed.embeddings,
                                          .states = parsed.states,
                                          .token_vectors = parsed.token_vectors,
                                          .arena = parsed.arena,
                                          .outputs_scalar = parsed.outputs_scalar,
                                          .progress = parsed.progress,
                                          .stats = &call->stats.image};
    uform_image_encode_pixels(&encode);
    return uform_js_call_answer(env, &call->header, &local.header, arguments[6], deferred);
}

/** @c audioEncodeSamples(executor, completion, samples, offsets, sampleRate, arena, outputs,
 *  outputsScalar, progress) → @c {embeddings, states, stats}, viewed inside @p arena. */
static napi_value uform_js_audio_encode_samples(napi_env env, napi_callback_info info) {
    napi_value arguments[9], self = NULL, deferred = NULL;
    uform_js_encode_call_t local;
    uform_js_encode_arguments_t parsed;
    uform_model_t model = NULL;
    uform_js_encode_call_t* const call = uform_js_encode_open(env, info, 9, arguments, &self, &local,
                                                              napi_float32_array, 5, &model, &parsed);
    if (!call) return NULL;
    size_t sample_rate = 0;
    bool const read = uform_js_size_from_value(env, arguments[4], "sampleRate", &sample_rate) &&
                      (sample_rate <= UINT32_MAX || uform_js_throw_field(env, "sampleRate", "must fit 32 bits"));
    if (!read) {
        uform_js_call_abandon(&call->header, &local.header);
        return NULL;
    }
    uform_js_input_t const inputs[] = {{arguments[2], &call->inputs.contents_data},
                                       {arguments[3], &call->inputs.contents_offsets}};
    if (!uform_js_call_hold(env, &call->header, &local.header, self, arguments[0], arguments[5], inputs,
                            sizeof(inputs) / sizeof(inputs[0]), &deferred))
        return NULL;
    uform_audio_encode_samples_t encode = {.model = model,
                                           .executor = parsed.executor,
                                           .outcome = &call->header.outcome,
                                           .completion = parsed.completion,
                                           .count = call->count,
                                           .samples = parsed.tape,
                                           .sample_rate = (uint32_t)sample_rate,
                                           .embeddings = parsed.embeddings,
                                           .states = parsed.states,
                                           .token_vectors = parsed.token_vectors,
                                           .arena = parsed.arena,
                                           .outputs_scalar = parsed.outputs_scalar,
                                           .progress = parsed.progress,
                                           .stats = &call->stats.audio};
    uform_audio_encode_samples(&encode);
    return uform_js_call_answer(env, &call->header, &local.header, arguments[5], deferred);
}

/** A choose call: the shared header, then the probabilities and the report it lands. */
typedef struct uform_js_choose_call_t {

    /** The outcome, the answer builder and the held handles. */
    uform_js_call_t header;

    /** The inputs a deferred call holds until it is final, each @c NULL when absent. */
    struct {
        napi_ref texts_data, texts_offsets, choices_data, choices_offsets, temperature_groups;
    } inputs;

    /** One probability per choice, in the choices' order. */
    uform_tape_view_t probabilities;

    /** The report, laid out as the text encode verb's. */
    uform_text_encode_stats_t stats;

    /** Items on the batch axis. */
    size_t count;

    /** Choices across every item, read from the caller's offsets. */
    size_t choices;
} uform_js_choose_call_t;

static void uform_js_release_choose(napi_env env, uform_js_call_t* call) {
    uform_js_choose_call_t* const choose = (uform_js_choose_call_t*)call;
    uform_js_reference_drop(env, &choose->inputs.texts_data);
    uform_js_reference_drop(env, &choose->inputs.texts_offsets);
    uform_js_reference_drop(env, &choose->inputs.choices_data);
    uform_js_reference_drop(env, &choose->inputs.choices_offsets);
    uform_js_reference_drop(env, &choose->inputs.temperature_groups);
}

static napi_value uform_js_finish_choose(napi_env env, uform_js_call_t* call, napi_value arena) {
    uform_js_choose_call_t const* const choose = (uform_js_choose_call_t const*)call;
    napi_value const offsets = uform_js_offsets_view(env, arena, choose->probabilities.offsets, choose->count);
    napi_value const probabilities = offsets ? uform_js_arena_view(env, arena, napi_float32_array,
                                                                   choose->probabilities.data,
                                                                   choose->choices * sizeof(float), choose->choices)
                                             : NULL;
    napi_value const stats = probabilities ? uform_js_stats_object(env, &choose->stats) : NULL;
    if (!stats) return NULL;
    static char const* const names[] = {"probabilities", "offsets", "stats"};
    napi_value const values[] = {probabilities, offsets, stats};
    return uform_js_object(env, sizeof(names) / sizeof(names[0]), names, values);
}

/** @c textChoose(executor, completion, bytes, offsets, choices, choiceOffsets, temperatureGroups,
 *  arena, progress) → @c {probabilities, offsets, stats}, viewed inside @p arena. */
static napi_value uform_js_text_choose(napi_env env, napi_callback_info info) {
    napi_value arguments[9], self = NULL, deferred = NULL;
    uform_js_model_t* const model = (uform_js_model_t*)uform_js_self(env, info, 9, arguments, &self);
    if (model && !model->handle) uform_js_throw(env, uform_status_uninitialized_k, "The model was freed");
    if (!model || !model->handle) return NULL;
    uform_js_choose_call_t local;
    uform_text_choose_t choose = {.model = model->handle};
    uform_js_choose_call_t* const call = (uform_js_choose_call_t*)uform_js_call_open_on(
        env, arguments, &local.header, sizeof(local), &choose.executor, &choose.completion);
    if (!call) return NULL;
    size_t choices_count = 0;
    bool const parsed =
        uform_js_tape_from_value(env, arguments[2], arguments[3], "texts", napi_uint8_array, &call->header,
                                 &call->count, &choose.texts) &&
        uform_js_tape_from_value(env, arguments[4], arguments[5], "choices", napi_uint8_array, &call->header,
                                 &choices_count, &choose.choices) &&
        (choices_count == call->count ||
         uform_js_throw(env, uform_status_shape_mismatch_k, "Every text needs one run of choices")) &&
        uform_js_per_item_from_value(env, arguments[6], "temperatureGroups", call->count, &choose.temperature_groups) &&
        uform_js_progress_from_value(env, arguments[8], choose.executor, &call->header, &choose.progress) &&
        uform_js_arena_from_value(env, arguments[7], &call->header, &choose.arena);
    if (!parsed) {
        uform_js_call_abandon(&call->header, &local.header);
        return NULL;
    }
    uform_js_input_t const inputs[] = {{arguments[2], &call->inputs.texts_data},
                                       {arguments[3], &call->inputs.texts_offsets},
                                       {arguments[4], &call->inputs.choices_data},
                                       {arguments[5], &call->inputs.choices_offsets},
                                       {arguments[6], &call->inputs.temperature_groups}};
    call->header.finish = uform_js_finish_choose;
    call->header.release = uform_js_release_choose;
    call->choices = choose.choices.offsets[choices_count];
    choose.count = call->count;
    choose.outcome = &call->header.outcome;
    choose.probabilities = &call->probabilities;
    choose.stats = &call->stats;
    if (!uform_js_call_hold(env, &call->header, &local.header, self, arguments[0], arguments[7], inputs,
                            sizeof(inputs) / sizeof(inputs[0]), &deferred))
        return NULL;
    uform_text_choose(&choose);
    return uform_js_call_answer(env, &call->header, &local.header, arguments[7], deferred);
}

#pragma endregion Verbs

napi_property_descriptor const* uform_js_encode_properties(size_t* count) {
    static napi_property_descriptor const properties[] = {
        {"textEncode", NULL, uform_js_text_encode, NULL, NULL, NULL, napi_default_method, NULL},
        {"imageEncode", NULL, uform_js_image_encode, NULL, NULL, NULL, napi_default_method, NULL},
        {"imageEncodePixels", NULL, uform_js_image_encode_pixels, NULL, NULL, NULL, napi_default_method, NULL},
        {"videoEncode", NULL, uform_js_video_encode, NULL, NULL, NULL, napi_default_method, NULL},
        {"audioEncode", NULL, uform_js_audio_encode, NULL, NULL, NULL, napi_default_method, NULL},
        {"audioEncodeSamples", NULL, uform_js_audio_encode_samples, NULL, NULL, NULL, napi_default_method, NULL},
        {"textChoose", NULL, uform_js_text_choose, NULL, NULL, NULL, napi_default_method, NULL},
    };
    *count = sizeof(properties) / sizeof(properties[0]);
    return properties;
}
