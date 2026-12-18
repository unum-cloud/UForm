/**
 *  @file test/vram.c
 *  @author Ash Vardanian
 *  @date October 18, 2026
 *  @brief The C interface on one NVIDIA GPU against the same checkpoint on the host: text, pixels
 *      and samples, blocking, deferred and split into slices, each landing within the BFloat16
 *      floor of the RAM outputs.
 *
 *  The token head's vectors and the byte decoder's choices over the same texts land within it too.
 *  A one-process mesh over every visible GPU must report the class they dispatch as. The outputs of
 *  a VRAM call stay on the device, so only this test copies them back, with the CUDA driver API.
 *  The checkpoint comes from @c --checkpoint or @c UFORM_TEST_CHECKPOINT, as written by
 *  @c test/tiny_checkpoint.cpp.
 */
#undef NDEBUG // ! A test's oracle must stay live in every build

#define _GNU_SOURCE // `sched_getaffinity` and `CPU_COUNT`

#include <stdio.h>  // `printf`, `snprintf`
#include <stdlib.h> // `exit`, `getenv`, `strtod`, `strtoull`, `malloc`, `free`
#include <string.h> // `memset`, `strlen`
#include <time.h>   // `time` - the seed a random run draws

#include <float.h>    // `FLT_MAX`, `FLT_EPSILON`
#include <inttypes.h> // `PRIu64`
#include <math.h>     // `fabsf`, `isfinite`, `isinf`, `INFINITY`, `NAN`
#include <stdbool.h>  // `bool`
#include <stdint.h>   // `uint8_t`, `uint32_t`

#include <cuda.h> // `cuMemcpyDtoH`, the primary context the executor's streams ride

#include "uform/uform.h"

#if UFORM_OS_LINUX_
#include <sched.h> // `sched_getaffinity`, `CPU_COUNT`
#endif
#if UFORM_OS_WINDOWS_
#include <io.h> // `_write`
#else
#include <unistd.h> // `write`, `STDERR_FILENO`
#endif

/*  region Shared C Checks  */
static size_t failed_checks = 0;
static size_t failed_checks_before_case = 0;
static size_t passed_cases = 0;
static size_t failed_cases = 0;
static size_t skipped_cases = 0;
static char const* current_case = NULL;
static char const* program_name = "";
static uint64_t test_seed = 42;
static double test_scale = 1.0;
static bool refuse_skips = false;

/** Fills the settings above from the file's own spelled-out variables and flags. */
static void read_test_settings(int argc, char** argv);

/** SplitMix64's finalizer, a bijection that spreads every input bit over all 64 output bits. */
static inline uint64_t split_mix_bits(uint64_t value) {
    value = (value ^ (value >> 30)) * 0xBF58476D1CE4E5B9ull;
    value = (value ^ (value >> 27)) * 0x94D049BB133111EBull;
    return value ^ (value >> 31);
}

/** Writes @p text to the standard error through a raw @c write, which a signal handler may call. */
static void write_text(char const* text) {
#if UFORM_OS_WINDOWS_
    (void)!_write(2, text, (unsigned)strlen(text));
#else
    (void)!write(STDERR_FILENO, text, strlen(text));
#endif
}

/** Counts a failed check at @p file : @p line without stopping, so one run lists every mismatch. */
static inline bool expect_at(bool is_met, char const* file, int line, char const* what) {
    if (is_met) return true;
    fflush(stdout);
    char message[512];
    snprintf(message, sizeof message, "  check failed at %s:%d\n    %s\n", file, line, what);
    write_text(message);
    ++failed_checks;
    return false;
}

/** The text of a setting: its @p flag when given, else its environment @p variable , else NULL. */
static inline char const* setting_text(int argc, char** argv, char const* variable, char const* flag) {
    size_t const flag_length = strlen(flag);
    for (int index = 1; index < argc; ++index) {
        if (strcmp(argv[index], flag) == 0)
            return index + 1 < argc && strncmp(argv[index + 1], "--", 2) != 0 ? argv[index + 1] : "1";
        if (strncmp(argv[index], flag, flag_length) == 0 && argv[index][flag_length] == '=')
            return argv[index] + flag_length + 1;
    }
    char const* text = getenv(variable);
    return text && *text ? text : NULL;
}

/** Exits with one line naming a setting that does not parse, so a bad value never runs anything. */
static inline void exit_unparsed(char const* variable, char const* text, char const* expected) {
    char message[512];
    snprintf(message, sizeof message, "%s=\"%s\" does not parse, expected %s\n", variable, text, expected);
    write_text(message);
    exit(1);
}

/** The run's seed: 42 when unset, drawn afresh for @c random , else any unsigned 64-bit value. */
static inline uint64_t read_seed_setting(int argc, char** argv, char const* variable, char const* flag) {
    char const* text = setting_text(argc, argv, variable, flag);
    char* end = NULL;
    if (!text) return 42;
    if (strcmp(text, "random") == 0) return split_mix_bits((uint64_t)time(NULL));
    uint64_t const seed = (uint64_t)strtoull(text, &end, 10);
    if (*end != '\0' || *text == '-') exit_unparsed(variable, text, "an unsigned integer or random");
    return seed;
}

/** A positive real, @p fallback when unset. */
static inline double read_real_setting(int argc, char** argv, char const* variable, char const* flag, double fallback) {
    char const* text = setting_text(argc, argv, variable, flag);
    char* end = NULL;
    if (!text) return fallback;
    double const value = strtod(text, &end);
    if (*end != '\0' || !(value > 0)) exit_unparsed(variable, text, "a positive number like 0.1 or 10");
    return value;
}

/** A switch, @p fallback when unset: 0, false, off and no turn it off, anything else on. */
static inline bool read_flag_setting(int argc, char** argv, char const* variable, char const* flag, bool fallback) {
    char const* text = setting_text(argc, argv, variable, flag);
    if (!text) return fallback;
    return strcmp(text, "0") != 0 && strcmp(text, "false") != 0 && strcmp(text, "off") != 0 && strcmp(text, "no") != 0;
}

/** Reads the settings and prints the settings line, before the first case. */
static inline void start_test_run(int argc, char** argv) {
    program_name = argc != 0 ? argv[0] : "";
    read_test_settings(argc, argv);
    printf("- Seed: %" PRIu64 ", scale: %g\n", test_seed, test_scale);
}

/** Starts the case @p label, which every run runs. */
static inline void start_test_case(char const* label) {
    current_case = label;
    failed_checks_before_case = failed_checks;
}

/** Ends the case @ref start_test_case began: @p skip_reason when it skipped, NULL when it ran. */
static inline void finish_test_case(char const* skip_reason) {
    size_t const failed = failed_checks - failed_checks_before_case;
    if (skip_reason) {
        ++skipped_cases;
        printf("- %s ... skipped: %s\n", current_case, skip_reason);
    }
    else if (failed == 0) {
        ++passed_cases;
        printf("- %s ... ok\n", current_case);
    }
    else {
        ++failed_cases;
        fflush(stdout);
        char message[512];
        snprintf(message, sizeof message, "- %s ... FAILED: %zu failed check(s)\n", current_case, failed);
        write_text(message);
        snprintf(message, sizeof message, "  rerun: %s --seed %" PRIu64 "\n", program_name, test_seed);
        write_text(message);
    }
    current_case = NULL;
}

/** The exit code: 1 when a case or a check outside any case failed, or nothing ran; 3 when
 *  skips are refused and one happened; else 0. */
static inline int finish_test_run(void) {
    printf("%zu passed, %zu failed, %zu skipped, seed %" PRIu64 "\n", passed_cases, failed_cases, skipped_cases,
           test_seed);
    if (failed_cases != 0 || failed_checks != 0 || passed_cases + skipped_cases == 0) return 1;
    if (skipped_cases != 0 && refuse_skips) return 3;
    return 0;
}
/*  endregion Shared C Checks  */

static void read_test_settings(int argc, char** argv) {
    test_seed = read_seed_setting(argc, argv, "UFORM_SEED", "--seed");
    test_scale = read_real_setting(argc, argv, "UFORM_SCALE", "--scale", 1.0);
    refuse_skips = read_flag_setting(argc, argv, "UFORM_NO_SKIPS", "--no-skips", false);
}

#define expect_(condition) expect_at((condition), __FILE__, __LINE__, #condition)

/** Counts a failed check at @p file : @p line unless @p outcome succeeded, naming why not. */
static bool expect_success_at(uform_outcome_t const* outcome, char const* file, int line) {
    return expect_at(outcome->status == uform_status_success_k, file, line,
                     outcome->message ? outcome->message : uform_status_name(outcome->status));
}

/** The largest relative difference a GPU output may show against the host's, from
 *  BFloat16 rounding alone. */
static float const tolerance = 0.05f;

/** The cores the calling thread may run on, or zero where the OS keeps no per-thread mask. */
static int caller_cores(void) {
#if UFORM_OS_LINUX_
    cpu_set_t cores;
    return sched_getaffinity(0, sizeof(cores), &cores) == 0 ? CPU_COUNT(&cores) : 0;
#else
    return 0;
#endif
}

/** The verbs this test drives, all over decoded inputs. */
typedef enum verb_t { verb_text_k, verb_pixels_k, verb_samples_k } verb_t;

static char const* const verb_names[] = {"text", "pixels", "samples"};

enum { items_count = 4, image_bytes = 17 * 9 * 3 + 40 * 24 * 3 + 64 * 64 * 3 + 5 * 3 * 3 };
enum { samples_count = 1000 + 3000 + 256 + 7 };

/** Every verb's four items, laid as the tapes take them. */
typedef struct inputs_t {
    char texts[700];
    size_t text_offsets[items_count + 1];
    uint8_t pixels[image_bytes];
    size_t pixel_offsets[items_count + 1];
    uint32_t heights[items_count], widths[items_count];
    float samples[samples_count];
    size_t sample_offsets[items_count + 1];
} inputs_t;

static void fill_inputs(inputs_t* inputs) {
    char const* const texts[items_count] = {"hello", "", NULL, "the quick brown fox jumps over the lazy dog"};
    size_t cursor = 0;
    for (size_t item = 0; item != items_count; ++item) {
        inputs->text_offsets[item] = cursor;
        if (texts[item])
            memcpy(inputs->texts + cursor, texts[item], strlen(texts[item])), cursor += strlen(texts[item]);
        else memset(inputs->texts + cursor, 'a', 600), cursor += 600;
    }
    inputs->text_offsets[items_count] = cursor;

    uint32_t const heights[items_count] = {9, 24, 64, 3}, widths[items_count] = {17, 40, 64, 5};
    cursor = 0;
    for (size_t item = 0; item != items_count; ++item) {
        inputs->heights[item] = heights[item], inputs->widths[item] = widths[item];
        inputs->pixel_offsets[item] = cursor;
        cursor += (size_t)heights[item] * widths[item] * 3;
    }
    inputs->pixel_offsets[items_count] = cursor;
    for (size_t byte = 0; byte != image_bytes; ++byte) inputs->pixels[byte] = (uint8_t)(byte * 31 + byte / 97);

    size_t const lengths[items_count] = {1000, 3000, 256, 7};
    cursor = 0;
    for (size_t item = 0; item != items_count; ++item) inputs->sample_offsets[item] = cursor, cursor += lengths[item];
    inputs->sample_offsets[items_count] = cursor;
    for (size_t sample = 0; sample != samples_count; ++sample)
        inputs->samples[sample] = (float)((sample * 37) % 101) / 101.0f - 0.5f;
}

/** One call's outputs as it lands them, in host or device memory. */
typedef struct landed_t {
    uform_outcome_t outcome;
    uform_rows_view_t embeddings;
    uform_rows_tape_view_t states;
    size_t tokens;
} landed_t;

/** Runs @p verb over @p inputs into @p landed and returns with the call final: a blocking call runs
 *  inline, and a deferred one on one GPU, finished by the stream, is waited on before its stats,
 *  which live in this frame, go out of scope. */
static void encode(verb_t verb, inputs_t const* inputs, uform_model_t model, uform_executor_t executor,
                   uform_arena_t arena, uform_completion_t completion, uform_progress_t progress, landed_t* landed) {
    memset(landed, 0, sizeof(*landed));
    uform_text_encode_stats_t text_stats = {0};
    uform_image_encode_stats_t image_stats = {0};
    uform_audio_encode_stats_t audio_stats = {0};
    switch (verb) {
    case verb_text_k:
        uform_text_encode(&(uform_text_encode_t) {.model = model,
                                                  .executor = executor,
                                                  .outcome = &landed->outcome,
                                                  .completion = completion,
                                                  .count = items_count,
                                                  .texts = {inputs->texts, inputs->text_offsets, uform_scalar_u8_k},
                                                  .embeddings = &landed->embeddings,
                                                  .states = &landed->states,
                                                  .arena = arena,
                                                  .outputs_scalar = uform_scalar_f32_k,
                                                  .progress = progress,
                                                  .stats = &text_stats});
        break;
    case verb_pixels_k:
        uform_image_encode_pixels(
            &(uform_image_encode_pixels_t) {.model = model,
                                            .executor = executor,
                                            .outcome = &landed->outcome,
                                            .completion = completion,
                                            .count = items_count,
                                            .pixels = {inputs->pixels, inputs->pixel_offsets, uform_scalar_u8_k},
                                            .heights = inputs->heights,
                                            .widths = inputs->widths,
                                            .embeddings = &landed->embeddings,
                                            .states = &landed->states,
                                            .arena = arena,
                                            .outputs_scalar = uform_scalar_f32_k,
                                            .progress = progress,
                                            .stats = &image_stats});
        break;
    case verb_samples_k:
        uform_audio_encode_samples(
            &(uform_audio_encode_samples_t) {.model = model,
                                             .executor = executor,
                                             .outcome = &landed->outcome,
                                             .completion = completion,
                                             .count = items_count,
                                             .samples = {inputs->samples, inputs->sample_offsets, uform_scalar_f32_k},
                                             .sample_rate = 16000,
                                             .embeddings = &landed->embeddings,
                                             .states = &landed->states,
                                             .arena = arena,
                                             .outputs_scalar = uform_scalar_f32_k,
                                             .progress = progress,
                                             .stats = &audio_stats});
        break;
    }
    // A deferred encode may still read deferred until its stream finishes it
    if (completion == uform_completion_deferred_k) {
        uform_status_t const submitted = uform_outcome_status(&landed->outcome);
        expect_(submitted == uform_status_deferred_k || submitted == uform_status_success_k);
        uform_outcome_wait(&landed->outcome);
    }
    expect_(landed->outcome.status != uform_status_deferred_k);
    landed->tokens = text_stats.tokens + image_stats.tokens + audio_stats.tokens;
}

/** One call's outputs copied into host memory. */
typedef struct fetched_t {
    float* embeddings;
    float* states;
    size_t offsets[items_count + 1];
    size_t tokens;
} fetched_t;

/** Copies @p bytes to the host, false and a failed check on a null pointer or a failed copy. */
static bool copy_out(void* target, void const* source, size_t bytes, bool is_on_device) {
    if (!bytes) return true;
    if (!expect_(target != NULL && source != NULL)) return false;
    if (!is_on_device) {
        memcpy(target, source, bytes);
        return true;
    }
    return expect_(cuMemcpyDtoH(target, (CUdeviceptr)source, bytes) == CUDA_SUCCESS);
}

/** The landed outputs on the host, or all null when any read failed. */
static fetched_t fetch(landed_t const* landed, size_t dimensions, bool is_on_device) {
    fetched_t fetched = {0};
    if (!expect_(landed->tokens != 0)) return fetched;
    fetched.tokens = landed->tokens;
    fetched.embeddings = malloc(items_count * dimensions * sizeof(float));
    fetched.states = malloc(landed->tokens * dimensions * sizeof(float));
    size_t const row_bytes = dimensions * sizeof(float);
    uform_rows_view_t const embeddings = landed->embeddings, states = landed->states.rows;
    bool const is_read = expect_(embeddings.stride == row_bytes && embeddings.columns == dimensions &&
                                 embeddings.scalar == uform_scalar_f32_k) &&
                         expect_(states.stride == row_bytes && states.columns == dimensions &&
                                 states.scalar == uform_scalar_f32_k) &&
                         copy_out(fetched.offsets, landed->states.offsets, sizeof(fetched.offsets), is_on_device) &&
                         expect_(fetched.offsets[items_count] == landed->tokens) &&
                         copy_out(fetched.embeddings, landed->embeddings.data, items_count * row_bytes, is_on_device) &&
                         copy_out(fetched.states, landed->states.rows.data, landed->tokens * row_bytes, is_on_device);
    if (is_read) return fetched;
    free(fetched.embeddings), free(fetched.states);
    return (fetched_t) {0};
}

/** The largest over rows of the row's largest absolute difference relative to the reference
 *  row's largest value. */
static float relative_error(float const* rows, float const* reference, size_t count, size_t dimensions) {
    float worst = 0.0f;
    for (size_t row = 0; row != count; ++row) {
        float difference = 0.0f, scale = 0.0f;
        for (size_t column = 0; column != dimensions; ++column) {
            float const actual = rows[row * dimensions + column], expected = reference[row * dimensions + column];
            if (!isfinite(actual) || !isfinite(expected)) return INFINITY;
            float const delta = fabsf(actual - expected);
            difference = delta > difference ? delta : difference;
            scale = fabsf(expected) > scale ? fabsf(expected) : scale;
        }
        // Halving rows and scale keeps the ratio and brings a difference past FLT_MAX back in range
        if (isinf(difference)) {
            difference = 0.0f;
            for (size_t column = 0; column != dimensions; ++column) {
                size_t const index = row * dimensions + column;
                float const delta = fabsf(0.5f * rows[index] - 0.5f * reference[index]);
                difference = delta > difference ? delta : difference;
            }
            scale *= 0.5f;
        }
        float const relative = scale > 0.0f ? difference / scale : difference;
        worst = relative > worst ? relative : worst;
    }
    return worst;
}

enum { choices_count = 2 + 3 + 4 + 2 };
static uint8_t const choice_bytes[choices_count] = {'y', 'n', 'A', 'B', 'C', '0', '1', '2', '3', 's', 't'};
static size_t const choice_offsets[items_count + 1] = {0, 2, 5, 9, 11};

/** The token head's vectors and the byte decoder's choices over the texts, copied to the host. */
typedef struct heads_t {
    float* token_vectors;
    size_t token_offsets[items_count + 1];
    float probabilities[choices_count];
} heads_t;

static heads_t read_heads(inputs_t const* inputs, uform_model_t model, uform_executor_t executor, uform_arena_t arena,
                          size_t token_width, bool is_on_device) {
    heads_t heads = {0};
    uform_outcome_t outcome = {0};
    uform_tape_view_t const texts = {inputs->texts, inputs->text_offsets, uform_scalar_u8_k};
    uform_rows_tape_view_t token_vectors = {0};
    uform_text_encode_stats_t stats = {0};
    uform_text_encode(&(uform_text_encode_t) {.model = model,
                                              .executor = executor,
                                              .outcome = &outcome,
                                              .count = items_count,
                                              .texts = texts,
                                              .token_vectors = &token_vectors,
                                              .arena = arena,
                                              .outputs_scalar = uform_scalar_f32_k,
                                              .stats = &stats});
    if (!expect_success_at(&outcome, __FILE__, __LINE__)) return heads;
    bool is_read = expect_(token_vectors.rows.stride == token_width * sizeof(float) &&
                           token_vectors.rows.columns == token_width &&
                           token_vectors.rows.scalar == uform_scalar_f32_k) &&
                   copy_out(heads.token_offsets, token_vectors.offsets, sizeof(heads.token_offsets), is_on_device) &&
                   expect_(stats.tokens != 0 && heads.token_offsets[items_count] == stats.tokens);
    if (is_read) {
        size_t const tokens = stats.tokens;
        heads.token_vectors = malloc(tokens * token_width * sizeof(float));
        is_read = expect_(heads.token_vectors != NULL) && copy_out(heads.token_vectors, token_vectors.rows.data,
                                                                   tokens * token_width * sizeof(float), is_on_device);
    }
    if (!is_read) {
        free(heads.token_vectors);
        return (heads_t) {0};
    }

    uform_tape_view_t probabilities = {0};
    uform_text_choose(&(uform_text_choose_t) {.model = model,
                                              .executor = executor,
                                              .outcome = &outcome,
                                              .count = items_count,
                                              .texts = texts,
                                              .choices = {choice_bytes, choice_offsets, uform_scalar_u8_k},
                                              .probabilities = &probabilities,
                                              .arena = arena});
    size_t probability_offsets[items_count + 1];
    if (!expect_success_at(&outcome, __FILE__, __LINE__) || !expect_(probabilities.scalar == uform_scalar_f32_k) ||
        !copy_out(probability_offsets, probabilities.offsets, sizeof(probability_offsets), is_on_device) ||
        !expect_(memcmp(probability_offsets, choice_offsets, sizeof(choice_offsets)) == 0) ||
        !copy_out(heads.probabilities, probabilities.data, sizeof(heads.probabilities), is_on_device)) {
        free(heads.token_vectors);
        return (heads_t) {0};
    }
    return heads;
}

static uform_continuation_t carry_on(size_t completed, size_t total, void* state) {
    (void)completed, (void)total;
    ++*(size_t*)state;
    return uform_continue_k;
}

/** A model with the executor and arena that run it. */
typedef struct {
    uform_model_t model;
    uform_executor_t executor;
    uform_arena_t arena;
} loaded_model_t;

static void test_executor_leaves_its_creator_cores(void) {
    int32_t const device = 0;
    uform_outcome_t outcome = {0};
    uform_executor_t executor = NULL;
    int const cores = caller_cores();
    uform_executor_for_vram(
        &(uform_executor_for_vram_t) {.executor = &executor, .outcome = &outcome, .vram = {&device, 1}});
    expect_success_at(&outcome, __FILE__, __LINE__);
    expect_(caller_cores() == cores);
    uform_executor_free(executor);
}

/** A mesh spans every visible GPU, so it gets an executor of its own over all of them; a build
 *  without the trainer has no mesh and refuses one as unsupported. */
static char const* test_mesh_dispatches_as_a_known_class(void) {
    uform_outcome_t outcome = {0};
    int visible = 0;
    int32_t members[64];
    expect_(cuDeviceGetCount(&visible) == CUDA_SUCCESS && visible <= 64);
    for (int member = 0; member != visible; ++member) members[member] = member;
    uform_executor_t box = NULL;
    uform_executor_for_vram(
        &(uform_executor_for_vram_t) {.executor = &box, .outcome = &outcome, .vram = {members, (size_t)visible}});
    expect_success_at(&outcome, __FILE__, __LINE__);
    uform_mesh_t mesh = NULL;
    uform_mesh_bootstrap(&(uform_mesh_bootstrap_t) {.mesh = &mesh, .executor = box, .outcome = &outcome});
    bool const trains = outcome.status != uform_status_unsupported_k;
    if (trains) {
        expect_success_at(&outcome, __FILE__, __LINE__);
        uform_mesh_description_t layout = {0};
        uform_mesh_describe(&(uform_mesh_describe_t) {.mesh = mesh, .outcome = &outcome, .description = &layout});
        expect_success_at(&outcome, __FILE__, __LINE__);
        expect_(layout.gpu_class != uform_gpu_class_unknown_k);
        printf("- Mesh: %zu GPUs dispatching as %s\n", layout.gpus_per_host_domain,
               uform_gpu_class_name(layout.gpu_class));
        // One step trains on two texts, then a closed trainer refuses every later step and a second
        // close does nothing
        char const texts[] = "The quick brown fox jumps over the lazy dogPack my box with five dozen liquor jugs";
        size_t const offsets[] = {0, 43, sizeof(texts) - 1};
        uform_modality_t const modalities[] = {uform_modality_text_k, uform_modality_text_k};
        uform_trainer_step_stats_t stats = {0};
        uform_trainer_t trainer = NULL;
        uform_trainer_init_vram_t init = {
            .trainer = &trainer,
            .executor = box,
            .outcome = &outcome,
            .depth = 2,
            .hidden = 128,
            .batch = {.max_rows_per_device = 2, .max_segments_per_device = 4, .max_columns_per_row = 64},
            .objective = (uform_objective_t)-1,
            .schedule = {.steps = 1},
            .mesh = mesh};
        uform_trainer_init_vram(&init);
        expect_(outcome.status == uform_status_invalid_argument_k && trainer == NULL);
        init.objective = uform_objective_masked_k;
        uform_trainer_init_vram(&init);
        if (expect_success_at(&outcome, __FILE__, __LINE__)) {
            uform_trainer_step(&(uform_trainer_step_t) {.trainer = trainer,
                                                        .executor = box,
                                                        .outcome = &outcome,
                                                        .count = 2,
                                                        .modalities = modalities,
                                                        .contents = {texts, offsets, uform_scalar_u8_k},
                                                        .stats = &stats});
            expect_success_at(&outcome, __FILE__, __LINE__);
            expect_(stats.step == 1 && isfinite(stats.loss) && stats.loss > 0.0f);
            printf("- Trained: step %zu, loss %.3f\n", stats.step, stats.loss);
            uform_trainer_close(trainer);
            uform_trainer_step(&(uform_trainer_step_t) {.trainer = trainer, .executor = box, .outcome = &outcome});
            expect_(outcome.status == uform_status_uninitialized_k);
            uform_trainer_close(trainer);
            uform_trainer_free(trainer);
        }
        uform_mesh_free(mesh);
    }
    uform_executor_free(box);
    return trains ? NULL : "built without UFORM_BUILD_TRAIN";
}

/** A load names its device by the UForm ordinal, which counts AMD devices after NVIDIA's. */
static void test_model_loads_on_every_listed_ordinal(uform_bytes_view_t path) {
    uform_outcome_t outcome = {0};
    uform_gpu_device_t listed[64];
    size_t listed_count = 0;
    uform_gpu_devices(&(uform_gpu_devices_t) {.outcome = &outcome,
                                              .devices = listed,
                                              .devices_capacity = 64,
                                              .devices_count = &listed_count});
    expect_success_at(&outcome, __FILE__, __LINE__);
    for (size_t position = 0; position != listed_count && position != 64; ++position) {
        int32_t const ordinal = (int32_t)position;
        uform_executor_t single = NULL;
        uform_model_t replica = NULL;
        uform_executor_for_vram(
            &(uform_executor_for_vram_t) {.executor = &single, .outcome = &outcome, .vram = {&ordinal, 1}});
        expect_success_at(&outcome, __FILE__, __LINE__);
        uform_model_load_vram_t load = {.model = &replica,
                                        .executor = single,
                                        .outcome = &outcome,
                                        .path = path,
                                        .vram = {&ordinal, 1},
                                        .gpu_class_ceiling = (uform_gpu_class_t)-1,
                                        .quantization = uform_scalar_bf16_k};
        uform_model_load_vram(&load);
        expect_(outcome.status == uform_status_invalid_argument_k && replica == NULL);
        load.gpu_class_ceiling = uform_gpu_class_unknown_k;
        uform_model_load_vram(&load);
        expect_success_at(&outcome, __FILE__, __LINE__);
        uform_model_free(replica);
        uform_executor_free(single);
    }
}

static void test_vram_matches_ram_within_the_bfloat16_floor(loaded_model_t host, loaded_model_t gpu,
                                                            uform_model_description_t const* description) {
    float const finite = 1.0f, not_a_number = NAN, infinity = INFINITY, negative_infinity = -INFINITY;
    expect_(relative_error(&not_a_number, &finite, 1, 1) == INFINITY);
    expect_(relative_error(&finite, &infinity, 1, 1) == INFINITY);
    expect_(relative_error(&negative_infinity, &negative_infinity, 1, 1) == INFINITY);
    float const extreme_row[] = {FLT_MAX, 0.0f}, extreme_reference[] = {-FLT_MAX / 2.0f, FLT_MAX};
    expect_(fabsf(relative_error(extreme_row, extreme_reference, 1, 2) - 1.5f) <= FLT_EPSILON);

    static inputs_t inputs;
    fill_inputs(&inputs);
    size_t const dimensions = description->dimensions;
    float worst = 0.0f;
    for (verb_t verb = verb_text_k; verb <= verb_samples_k; ++verb) {
        landed_t landed;
        uform_progress_t const quiet = {0};
        encode(verb, &inputs, host.model, host.executor, host.arena, uform_completion_blocking_k, quiet, &landed);
        if (!expect_success_at(&landed.outcome, __FILE__, __LINE__)) return;
        fetched_t const reference = fetch(&landed, dimensions, false);
        if (!reference.embeddings) return;

        char const* const runs[] = {"blocking", "deferred", "two slices"};
        for (size_t run = 0; run != 3; ++run) {
            size_t reports = 0;
            uform_progress_t const progress = {run == 2 ? carry_on : NULL, &reports, 2};
            uform_completion_t const completion = run == 1 ? uform_completion_deferred_k : uform_completion_blocking_k;
            encode(verb, &inputs, gpu.model, gpu.executor, gpu.arena, completion, progress, &landed);
            // A shorter device output would be read past its end below
            if (!expect_success_at(&landed.outcome, __FILE__, __LINE__) ||
                !expect_(landed.tokens == reference.tokens)) {
                free(reference.embeddings), free(reference.states);
                return;
            }
            fetched_t const fetched = fetch(&landed, dimensions, true);
            if (!fetched.embeddings) {
                free(reference.embeddings), free(reference.states);
                return;
            }
            expect_(memcmp(fetched.offsets, reference.offsets, sizeof(fetched.offsets)) == 0);
            expect_(run != 2 || reports == 2);
            float const embeddings = relative_error(fetched.embeddings, reference.embeddings, items_count, dimensions);
            float const states = relative_error(fetched.states, reference.states, reference.tokens, dimensions);
            printf("%-8s %-10s tokens %4zu: max relative error embeddings %.5f, states %.5f\n", verb_names[verb],
                   runs[run], fetched.tokens, embeddings, states);
            worst = embeddings > worst ? embeddings : worst;
            worst = states > worst ? states : worst;
            free(fetched.embeddings), free(fetched.states);
        }
        free(reference.embeddings), free(reference.states);
    }

    size_t const token_width = description->token_width;
    heads_t const reference = read_heads(&inputs, host.model, host.executor, host.arena, token_width, false);
    if (!reference.token_vectors) return;
    heads_t const fetched = read_heads(&inputs, gpu.model, gpu.executor, gpu.arena, token_width, true);
    if (!fetched.token_vectors ||
        !expect_(memcmp(fetched.token_offsets, reference.token_offsets, sizeof(fetched.token_offsets)) == 0)) {
        free(fetched.token_vectors), free(reference.token_vectors);
        return;
    }
    float const token_vectors = relative_error(fetched.token_vectors, reference.token_vectors,
                                               reference.token_offsets[items_count], token_width);
    float probabilities = 0.0f;
    for (size_t item = 0; item != items_count; ++item) {
        float fetched_sum = 0.0f, reference_sum = 0.0f;
        for (size_t choice = choice_offsets[item]; choice != choice_offsets[item + 1]; ++choice) {
            float const delta = fabsf(fetched.probabilities[choice] - reference.probabilities[choice]);
            probabilities = delta > probabilities ? delta : probabilities;
            fetched_sum += fetched.probabilities[choice], reference_sum += reference.probabilities[choice];
        }
        expect_(fabsf(fetched_sum - 1.0f) < 1e-3f && fabsf(reference_sum - 1.0f) < 1e-3f);
    }
    printf("heads    blocking   tokens %4zu: max relative error token vectors %.5f, probabilities %.5f\n",
           reference.token_offsets[items_count], token_vectors, probabilities);
    worst = token_vectors > worst ? token_vectors : worst;
    worst = probabilities > worst ? probabilities : worst;
    free(fetched.token_vectors), free(reference.token_vectors);
    expect_(worst <= tolerance);
}

int main(int argc, char* argv[]) {
    printf("UForm %s\n- Compiled for: %s\n- This machine: %s\n", uform_version_name(), uform_capabilities_compiled(),
           uform_capabilities_available());
    start_test_run(argc, argv);
    char const* const checkpoint = setting_text(argc, argv, "UFORM_TEST_CHECKPOINT", "--checkpoint");
    if (!expect_(checkpoint != NULL)) return finish_test_run();
    uform_bytes_view_t const path = {(uint8_t const*)checkpoint, strlen(checkpoint)};
    int32_t const device = 0;
    uform_outcome_t outcome = {0};

    loaded_model_t host = {0}, gpu = {0};
    uform_executor_for_ram(&(uform_executor_for_ram_t) {.executor = &host.executor, .outcome = &outcome, .threads = 2});
    expect_success_at(&outcome, __FILE__, __LINE__);
    uform_executor_for_vram(
        &(uform_executor_for_vram_t) {.executor = &gpu.executor, .outcome = &outcome, .vram = {&device, 1}});
    expect_success_at(&outcome, __FILE__, __LINE__);

    CUcontext context = NULL;
    CUdevice handle = 0;
    expect_(cuInit(0) == CUDA_SUCCESS && cuDeviceGet(&handle, device) == CUDA_SUCCESS);
    expect_(cuDevicePrimaryCtxRetain(&context, handle) == CUDA_SUCCESS);
    expect_(cuCtxSetCurrent(context) == CUDA_SUCCESS);
    // Every case below needs the executors and context; a failed setup ends the run.
    if (failed_checks != 0) return finish_test_run();

    // These cases need no model, so they run whichever encoder dtypes the build keeps
    start_test_case("test_executor_leaves_its_creator_cores"), test_executor_leaves_its_creator_cores(),
        finish_test_case(NULL);
    start_test_case("test_mesh_dispatches_as_a_known_class"), finish_test_case(test_mesh_dispatches_as_a_known_class());

    // A build without BFloat16 blocks refuses the BFloat16 model, and the cases needing it skip
    int const is_bf16_compiled = (int)((uform_encoder_dtypes_compiled() >> uform_scalar_bf16_k) & 1u);
    start_test_case("test_model_loads_where_bfloat16_compiled");
    uform_model_load_ram(&(uform_model_load_ram_t) {.model = &host.model,
                                                    .executor = host.executor,
                                                    .outcome = &outcome,
                                                    .path = path,
                                                    .quantization = uform_scalar_bf16_k});
    if (is_bf16_compiled) expect_success_at(&outcome, __FILE__, __LINE__);
    else expect_(outcome.status == uform_status_unsupported_k && !host.model);
    uform_model_load_vram(&(uform_model_load_vram_t) {.model = &gpu.model,
                                                      .executor = gpu.executor,
                                                      .outcome = &outcome,
                                                      .path = path,
                                                      .vram = {&device, 1},
                                                      .quantization = uform_scalar_bf16_k});
    if (is_bf16_compiled) expect_success_at(&outcome, __FILE__, __LINE__);
    else expect_(outcome.status == uform_status_unsupported_k && !gpu.model);
    finish_test_case(NULL);

    uform_model_description_t description = {0};
    if (host.model && gpu.model) {
        uform_model_describe(&(uform_model_describe_t) {.model = gpu.model,
                                                        .executor = gpu.executor,
                                                        .outcome = &outcome,
                                                        .description = &description});
        expect_success_at(&outcome, __FILE__, __LINE__);
        printf("- VRAM model: %zu dimensions, %zu context, %s\n", description.dimensions, description.context,
               uform_gpu_class_name(description.gpu_class));
        uform_arena_init(&(uform_arena_init_t) {.arena = &host.arena, .executor = host.executor, .outcome = &outcome});
        expect_success_at(&outcome, __FILE__, __LINE__);
        uform_arena_init(&(uform_arena_init_t) {.arena = &gpu.arena, .executor = gpu.executor, .outcome = &outcome});
        expect_success_at(&outcome, __FILE__, __LINE__);
    }

    char const* const model_skip = is_bf16_compiled ? NULL : "needs bf16 in UFORM_ENCODER_DTYPES";
    start_test_case("test_model_loads_on_every_listed_ordinal");
    if (!model_skip) test_model_loads_on_every_listed_ordinal(path);
    finish_test_case(model_skip);
    start_test_case("test_vram_matches_ram_within_the_bfloat16_floor");
    if (!model_skip && expect_(host.arena && gpu.arena && description.dimensions != 0))
        test_vram_matches_ram_within_the_bfloat16_floor(host, gpu, &description);
    finish_test_case(model_skip);

    uform_arena_free(gpu.arena);
    uform_arena_free(host.arena);
    uform_model_free(gpu.model);
    uform_model_free(host.model);
    uform_executor_free(gpu.executor);
    uform_executor_free(host.executor);
    cuDevicePrimaryCtxRelease(handle);
    return finish_test_run();
}

#undef expect_
