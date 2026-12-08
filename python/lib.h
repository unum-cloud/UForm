/**
 *  @file python/lib.h
 *  @author Ash Vardanian
 *  @date October 17, 2026
 *  @brief Declarations shared by every UForm CPython translation unit.
 *
 *  One extension, one file per header of the C interface: @c types.c owns the vocabulary every
 *  header shares, @c model.c, @c encode.c and @c train.c own their verbs, and @c lib.c owns the
 *  module glue alone. Types are defined once here and readied once in @c lib.c, so an @c Arena made
 *  for an encoding is the very object a training step accepts.
 *
 *  @section python_calling_convention Latency, Quality, and Arguments Parsing
 *
 *  No PyBind11, NanoBind, or SWIG - only the CPython API, and never
 *  @c PyArg_ParseTupleAndKeywords, whose format specifiers are parsed at runtime and which cannot
 *  use the fast calling convention. Every verb is @c METH_FASTCALL | @c METH_KEYWORDS and binds
 *  its arguments through one table of names, @c uform_py_arguments_parse.
 *
 *  @section python_receivers Receivers and Deferred Calls
 *
 *  The type of the object a verb is called on chooses where its call runs and how it completes: a
 *  model runs it on the calling thread, a trainer blocks on the executor it was created on, an
 *  @c On blocks on its executor, and a @c DeferredOn submits it there and answers a @c Deferred. A
 *  verb fills one call structure, kept on the stack while it blocks and inside its @c Deferred once
 *  submitted, so one body serves every receiver and nothing the library points at ever moves. A
 *  report or description is the output slot the library writes into, so a deferred call answers it
 *  as a blocking one does. The binding starts no threads, takes no locks and re-checks nothing the
 *  library refuses, an arena serving two calls included; it counts only the GPU arenas an executor
 *  made, since each frees on the executor's stream, so a close leaves its handle to the last of
 *  them. Callbacks never raise into the library: an exception escaping one goes to
 *  @c sys.unraisablehook and the callback answers cancel. Dropping a @c Deferred waits on its
 *  outcome, and @c await polls it through the running event loop; any other wait is the C library's
 *  own, inside @c uform_outcome_wait .
 *
 *  @section python_buffers Buffer Protocol
 *
 *  Every input arrives through PEP 3118, so NumPy is never a build-time or a runtime dependency. A
 *  batch of separate objects is gathered into one tape the call owns, and a @c (data, offsets) pair
 *  of buffers is read in place as a tape without a copy, so both must stay alive and unchanged
 *  until the call is final. Every output whose length scales with the call lands in the @c Arena
 *  the caller passes and leaves as zero-copy results over it. A result views its arena until the
 *  next call on that arena rewinds it, as a C view does.
 *
 *  @section python_naming Naming
 *
 *  A Python object's structure takes its class name, @c Model for @c uform.Model, its type
 *  object @c ModelType, and the spec that type is made from @c ModelSpec. A C helper shared
 *  through this header takes the @c uform_py_ prefix and the @c _t suffix, since C has no
 *  namespaces. A helper one file keeps to itself takes only @c _t.
 */
#ifndef UNUM_UFORM_PYTHON_LIB_H
#define UNUM_UFORM_PYTHON_LIB_H

/*  CPython defines preprocessor macros that reach into the standard headers, so it leads rather
 *  than joining the third-party group; every unit here includes this file before anything else. */
#define PY_SSIZE_T_CLEAN
#include <Python.h>

#include <errno.h>     // `EIO` - the failure an Arrow stream reports
#include <stdarg.h>    // `va_list` - the formatted raise
#include <stdatomic.h> // `atomic_load_explicit`, `atomic_compare_exchange_strong`
#include <stddef.h>    // `size_t`, `offsetof`
#include <stdint.h>    // `uint32_t`, `uint64_t`, `PTRDIFF_MAX`
#include <stdio.h>     // `snprintf` - the Arrow format strings
#include <stdlib.h>    // `calloc`, `free` - the Arrow exports a consumer releases from any thread
#include <string.h>    // `memcpy`, `memset`

#include <dlpack.h> // the DLPack ABI, vendored beside this header byte-identical in every engine

#include "uform/arrow_abi.h" // the Arrow C data, device and stream interfaces, vendored likewise
#include "uform/uform.h"

#ifdef __cplusplus
extern "C" {
#endif

#pragma region Calling Convention

/** Compile-time constants of the binding layer. */
enum {

    /** Fast-call plus keywords, the calling convention every verb uses. */
    uform_py_method_flags_k = METH_FASTCALL | METH_KEYWORDS,

    /** Fields the widest keyword-built structure holds, `Masking`. */
    uform_py_fields_max_k = 12,
};

/** One argument a verb takes and where its value lands, left NULL when the caller skipped it. */
typedef struct uform_py_argument_t {

    /** The keyword spelling, which also names the argument in every refusal. */
    char const* name;

    /** Where the value lands, a reference the caller's arguments own. */
    PyObject** value;
} uform_py_argument_t;

/**
 *  @brief Binds a fast-call's arguments to @p arguments, refusing unknown names, duplicates
 *      and missing ones.
 *
 *  The first @p positional_only arguments bind by position alone and must be given; the ones after
 *  them up to @p positional_max bind by position or by name; the rest bind by name alone.
 *
 *  @return 0 on success, -1 with a @c TypeError set otherwise.
 */
int uform_py_arguments_parse(char const* verb, PyObject* const* args, Py_ssize_t positional_args_count,
                             PyObject* args_names_tuple, Py_ssize_t positional_only, Py_ssize_t positional_max,
                             uform_py_argument_t const* arguments, size_t count);

#pragma endregion Calling Convention

#pragma region Shared Types

/** Every type is a heap type, as the stable ABI requires, made from its spec once by @c lib.c. */
extern PyTypeObject* ExecutorType;
extern PyTypeObject* ArenaType;
extern PyTypeObject* ArenaBufferType;
extern PyTypeObject* RowsTapeType;
extern PyTypeObject* DeferredType;
extern PyTypeObject* OnType;
extern PyTypeObject* DeferredOnType;

extern PyTypeObject* GPUDeviceType;

extern PyTypeObject* ModelType;
extern PyTypeObject* ModelDescriptionType;

extern PyTypeObject* EncodedType;
extern PyTypeObject* TextEncodeStatsType;
extern PyTypeObject* ImageEncodeStatsType;
extern PyTypeObject* VideoEncodeStatsType;
extern PyTypeObject* AudioEncodeStatsType;

extern PyTypeObject* MeshType;
extern PyTypeObject* MeshDescriptionType;
extern PyTypeObject* TrainerType;
extern PyTypeObject* TrainerStepStatsType;

extern PyType_Spec ExecutorSpec, ArenaSpec, ArenaBufferSpec, RowsTapeSpec, DeferredSpec, OnSpec, DeferredOnSpec,
    GPUDeviceSpec, ModelSpec, ModelDescriptionSpec, TextEncodeStatsSpec, ImageEncodeStatsSpec, VideoEncodeStatsSpec,
    AudioEncodeStatsSpec, MeshSpec, MeshDescriptionSpec, TrainerSpec, TrainerStepStatsSpec;

/** The layout of the one struct sequence, which @c lib.c makes its type from. */
extern PyStructSequence_Desc uform_py_encoded_desc;

/** The base of the one exception class per failing status, subclassing @c RuntimeError. */
extern PyObject* ErrorType;

/** The threads or streams a verb runs on, owned apart from any model so one
 *  executor serves many. */
typedef struct Executor {
    PyObject ob_base;

    /** The library's executor, closed by @c close and freed as this object dies, which no verb,
     *  arena or result can race, as each holds the object. */
    uform_executor_t handle;
} Executor;

struct dlpack_export_t;

/** The memory every output whose length scales with a call lands in, rewound by the next call
 *  handed it. */
typedef struct Arena {
    PyObject ob_base;
    uform_arena_t handle;

    /** The @c Executor the arena serves, held until the arena is freed, which counts it among its
     *  holds; NULL for an arena of the calling thread. */
    PyObject* executor;

    /** Dropped DLPack exports whose consumer stream the arena's stream could not follow yet, still
     *  open, which the next call naming the arena or its dealloc follows and closes first. */
    _Atomic(struct dlpack_export_t*) unfollowed;
} Arena;

/** A loaded encoder, serving every modality it was trained on. */
typedef struct Model {
    PyObject ob_base;
    uform_model_t handle;
} Model;

/** A C enum mirrored as an `enum.IntEnum`, or a binding flag set as an `enum.IntFlag`, spelled by
 *  a name table. */
typedef struct uform_py_enum_t {

    /** The class name, as `uform` exports it, such as "Status". */
    char const* name;

    /** The base class in the `enum` module, "IntEnum" or "IntFlag". */
    char const* base;

    /** The lowest and highest values spelled; a gap spelling NULL, "unknown" or "unrecognized"
     *  is no member. */
    int first, last;

    /** A one-line wrapper over `uform_status_name` and its siblings. */
    char const* (*spell)(int);

    /** The class, built once at module init and never written again. */
    PyObject* type;
} uform_py_enum_t;

extern uform_py_enum_t uform_py_status, uform_py_scalar, uform_py_mood, uform_py_cpu_class, uform_py_gpu_class,
    uform_py_gpu_vendor, uform_py_outputs, uform_py_modality, uform_py_objective, uform_py_negatives,
    uform_py_pair_loss_form, uform_py_late_interaction_side, uform_py_multimem_tier;

/**
 *  @brief Builds every mirrored enum's class and adds it to @p module, one member per value
 *      spelled, `out-of-memory` becoming `OUT_OF_MEMORY`.
 *  @return 0 on success, -1 with an exception set otherwise.
 */
int uform_py_register_enums(PyObject* module);

/**
 *  @brief Reads any @c int as a value of @p mirrored, refusing a @c bool and text; the library
 *      refuses a value no member holds.
 *  @return 0 on success, -1 with an exception set otherwise.
 */
int uform_py_enum_from_object(PyObject* object, char const* field, uform_py_enum_t const* mirrored, int* value);

/** The member of @p mirrored valued @p value, or a plain @c int for a value no member holds;
 *  returns a new reference, or @c NULL with an exception set. */
PyObject* uform_py_enum_to_object(uform_py_enum_t const* mirrored, int value);

/**
 *  @brief Reads an optional @c CPUClass or @c GPUClass pin, as @p classes names; NULL or None
 *      leaves @p value at zero, the unknown class of either kind, which derives the hardware's own.
 *  @return 0 on success, -1 with an exception set otherwise.
 */
int uform_py_class_from_object(PyObject* object, char const* field, uform_py_enum_t const* classes, int* value);

/** The member of @p classes valued @p value, or None for zero; NULL on failure. */
PyObject* uform_py_class_to_object(uform_py_enum_t const* classes, int value);

/** What one field of a keyword-built structure holds, and how it reaches the C structure. */
typedef enum uform_py_field_kind_t {

    /** A non-negative `int`, written as a @c size_t. */
    uform_py_field_size_k,

    /** A `float`, written as a @c float. */
    uform_py_field_float_k,

    /** A `float`, written as a @c double. */
    uform_py_field_double_k,

    /** A member of the @c uform_py_enum_t the field's detail names, written as an @c int. */
    uform_py_field_enum_k,

    /** Another keyword-built structure, of the type the field's detail names, written in place; a
     *  tuple fills its fields in order. */
    uform_py_field_struct_k,

    /** Any object, kept as given, which the verb reading the structure converts itself. */
    uform_py_field_object_k,
} uform_py_field_kind_t;

/** One field of a keyword-built structure. */
typedef struct uform_py_field_t {
    char const* name;
    uform_py_field_kind_t kind;

    /** Where the field lands inside the C structure; unused for an object field. */
    size_t offset;

    /** The @c uform_py_enum_t of an enum field, or the @c uform_py_fields_t of
     *  a structure field. */
    void const* detail;
    char const* doc;
} uform_py_field_t;

/** A keyword-built structure: its type's name and doc, its fields, and the type made of them. */
typedef struct uform_py_fields_t {
    char const* name;
    char const* doc;
    uform_py_field_t const* fields;
    size_t count;

    /** The type @c uform_py_fields_ready made, kept apart as the stable ABI embeds none. */
    PyTypeObject* type;

    /** The structure readied before this one, through which an instance's type finds its fields. */
    struct uform_py_fields_t const* next;
} uform_py_fields_t;

/** An instance of a keyword-built structure: the value of each field, in the order its
 *  type lists them. */
typedef struct Fields {
    PyObject ob_base;
    PyObject* values[uform_py_fields_max_k];
} Fields;

extern uform_py_fields_t ImageShapeType, VideoShapeType, AudioShapeType, BatchShapeType, MaskingType, ContrastiveType,
    LateInteractionType, ChoicesType, ScheduleType, MeshOptionsType, EdgesType, RelationsType;

/** Makes the type of @p fields, its members generated from its field table and kept as long as the
 *  process, like the module; returns 0 or -1 with an exception set. */
int uform_py_fields_ready(uform_py_fields_t* fields);

/**
 *  @brief Writes every field of @p object but its object fields into the C structure at @p target,
 *      nested structures included; @c None or a NULL @p object leaves @p target zeroed.
 *  @return 0 on success, -1 with a @c TypeError set when @p object is not of @p fields.
 */
int uform_py_fields_write(PyObject* object, char const* field, uform_py_fields_t const* fields, void* target);

/** The value of field @p index of @p object, a reference @p object owns. */
static inline PyObject* uform_py_fields_value(PyObject* object, size_t index) {
    return ((Fields*)object)->values[index];
}

#pragma endregion Shared Types

#pragma region Calls

/** What a verb's receiver names: the handle, the executor the call runs on and how it completes. */
typedef struct uform_py_receiver_t {

    /** The receiver object, which a deferred call holds so its handle and executor
     *  outlive the call. */
    PyObject* origin;

    /** The model or trainer the verb addresses, a reference @c origin owns. */
    PyObject* target;

    /** The executor the call runs on; NULL runs it on the calling thread. */
    uform_executor_t executor;

    /** Blocking for a model, a trainer or an @c On, deferred for a @c DeferredOn. */
    uform_completion_t completion;
} uform_py_receiver_t;

/** The verbs a model or trainer shares with its receivers, which @c lib.c merges into the target
 *  type's methods and @c On and @c DeferredOn bind by the type of the target they hold. */
extern PyMethodDef uform_py_model_verbs[];
extern PyMethodDef uform_py_encode_verbs[];
extern PyMethodDef uform_py_trainer_verbs[];

/** The constructors and receivers a model or trainer alone offers. */
extern PyMethodDef uform_py_model_methods[];
extern PyMethodDef uform_py_trainer_methods[];

/** The methods of the model and trainer types, which @c lib.c merges from the tables above before
 *  it makes the types. */
extern PyMethodDef Model_methods[], Trainer_methods[];

/**
 *  @brief Reads what @p self names, a model or trainer on the calling thread, or an @c On or a
 *      @c DeferredOn on its executor, refusing a receiver over another type than @p type.
 *  @return 0 on success, -1 with an exception set when the receiver's executor was closed or
 *      names another type.
 */
int uform_py_receiver_from_object(PyObject* self, PyTypeObject* type, uform_py_receiver_t* receiver);

/** A new @c On or @c DeferredOn, as @p type names, holding @p target and the @c Executor
 *  @p executor; NULL on failure. */
PyObject* uform_py_on_new(PyTypeObject* type, PyObject* target, PyObject* executor);

/** What every call keeps until it is final, leading its verb's call structure: on the stack while
 *  it blocks, inside its @c Deferred once submitted. */
typedef struct uform_py_call_t {

    /** The outcome the library finishes. */
    uform_outcome_t outcome;

    /** The @c Arena the call's outputs land in, held, or NULL for a verb with none. */
    PyObject* arena;

    /** The generation the call advances @c arena to as it takes it, which its results carry, so a
     *  later call's take marks them stale however late they are built. */
    uint64_t generation;

    /** The report the library writes into and the call answers, held, or NULL for a verb whose
     *  answer is built over its arena. */
    PyObject* result;
} uform_py_call_t;

/** How a verb runs a call it filled: the bytes of its call, how it reaches the library, answers
 *  and lets go. */
typedef struct uform_py_verb_t {

    /** Bytes of the verb's call structure, which leads with a @c uform_py_call_t. */
    size_t call_bytes;

    /** Hands the call to the library, with the thread state detached around it. */
    void (*submit)(void* call);

    /** Builds the answer of a call whose outcome succeeded, over the arena it holds. */
    PyObject* (*answer)(void* call);

    /** Lets go of whatever the fill gathered and the answer did not take. */
    void (*release)(void* call);

    /** Visits the callables and reports the call holds beyond its header, for the collector;
     *  NULL when none. */
    int (*traverse)(void* call, visitproc visit, void* arg);
} uform_py_verb_t;

/** A deferred call owning everything the library touches until it is final, the object being the
 *  allocation, so nothing the library points at ever moves. */
typedef struct Deferred {

    /** The object header, sized in bytes of the verb's call. */
    PyVarObject ob_base;

    /** How the call answers and lets go. */
    uform_py_verb_t const* verb;

    /** The receiver the call was made through, held so its handle and executor outlive the call. */
    PyObject* origin;

    /** Nonzero once a thread took the call to answer it, and let go of its inputs. */
    atomic_int answering;

    /** The answer, once the call finished without raising. */
    _Atomic(PyObject*) answer;

    /** The exception, once the call finished raising it. */
    _Atomic(PyObject*) raised;

    /** The verb's call, led by a @c uform_py_call_t, which the outcome lives in. */
    uint64_t call[];
} Deferred;

/**
 *  @brief Opens the call of @p verb: the zeroed @p stack for a blocking receiver, or the storage of
 *      a new @c Deferred holding @p receiver for a deferred one.
 *  @return The call to fill, or NULL with an exception set.
 */
void* uform_py_call_open(uform_py_receiver_t const* receiver, uform_py_verb_t const* verb, void* stack);

/** Runs a filled @p call: blocks and answers for a blocking receiver, or submits and answers
 *  its @c Deferred. */
PyObject* uform_py_call_run(uform_py_receiver_t const* receiver, uform_py_verb_t const* verb, void* call);

/** Lets go of a call whose fill failed, keeping the exception set; always returns NULL. */
PyObject* uform_py_call_discard(uform_py_receiver_t const* receiver, uform_py_verb_t const* verb, void* call);

/** Lets go of the arena and the report every call header holds. */
void uform_py_call_release(void* call);

/** A new zeroed report of @p type, held by @p call as the slot the library writes into; NULL with
 *  an exception set. */
void* uform_py_call_result(uform_py_call_t* call, PyTypeObject* type);

/** The answer of a verb whose answer is its report, or None when it has none. */
PyObject* uform_py_call_answer_result(void* call);

/**
 *  @brief Reads an optional callable into @p callable, held; NULL or None leaves it NULL.
 *  @return 0 on success, -1 with a @c TypeError set when @p object is neither callable nor None.
 */
int uform_py_callable_from_object(PyObject* object, char const* field, PyObject** callable);

/** The progress to register for @p callable and @p steps; its trampoline is NULL when the caller
 *  passed no handler. An exception the handler raises goes to @c sys.unraisablehook and cancels. */
uform_progress_t uform_py_progress_registered(PyObject* callable, size_t steps);

#pragma endregion Calls

#pragma region Shared Helpers

/**
 *  @brief Raises the class @p outcome 's status maps to when it holds a failure.
 *  @return -1 with an exception set when @p outcome failed, 0 otherwise.
 */
int uform_py_raise_on_outcome(uform_outcome_t const* outcome);

/** Raises the @c Error subclass @p status maps to, with a formatted message, its @c status a
 *  @c Status member; always returns -1. */
int uform_py_raise(uform_status_t status, char const* format, ...);

/** Readies and registers @c ErrorType and one subclass per failing status on @p module; returns
 *  0 or -1. */
int uform_py_register_error_types(PyObject* module);

/**
 *  @brief Stores @p value under @p key in @p dict and drops the caller's reference to it, whether
 *      or not the store succeeds.
 *  @return -1 with an exception set when @p value is null or the store failed, 0 otherwise.
 */
int uform_py_dict_steal_item(PyObject* dict, char const* key, PyObject* value);

/** A new struct sequence of @p type taking every one of @p fields, or NULL dropping them all when
 *  any is NULL. */
PyObject* uform_py_struct_sequence_steal(PyTypeObject* type, PyObject** fields, Py_ssize_t count);

/** A getter reading the @c size_t at the byte offset @p closure names inside the object @p self,
 *  for a report's @c PyGetSetDef table. */
PyObject* uform_py_size_getter(PyObject* self, void* closure);

/**
 *  @brief Reads a @c Scalar member, leaving @p kind alone when @p object is NULL.
 *  @return 0 on success, -1 with an exception set otherwise.
 */
int uform_py_scalar_from_object(PyObject* object, char const* field, uform_scalar_t* kind);

/** Reads a non-negative count, leaving @p value alone when @p object is NULL; returns 0 or -1 with
 *  an exception set. */
int uform_py_size_from_object(PyObject* object, char const* field, size_t* value);

/**
 *  @brief Reads a sequence of NUMA node IDs or device ordinals into a caller-freed array.
 *  @param[out] ordinals Receives a @c PyMem_Free -able array; @c NULL when @p object is NULL
 *      or @c None.
 *  @return 0 on success, -1 with an exception set otherwise.
 */
int uform_py_ordinals_from_object(PyObject* object, char const* field, int32_t** ordinals, size_t* count);

/**
 *  @brief Reads a filesystem path from a @c str, @c bytes, or @c os.PathLike, as the
 *      OS's own bytes that @c os.fsencode gives, not necessarily UTF-8; an embedded NUL
 *      raises @c ValueError.
 *  @param[out] decoded A new reference the caller must release once @p path is spent.
 *  @return 0 on success, -1 with an exception set otherwise.
 */
int uform_py_path_from_object(PyObject* object, char const* field, uform_bytes_view_t* path, PyObject** decoded);

/**
 *  @brief The handle of the @c Executor @p object, refusing anything else and a closed one.
 *  @return 0 on success, -1 with an exception set otherwise.
 */
int uform_py_executor_from_object(PyObject* object, uform_executor_t* executor);

/** Reads an optional `executor`: NULL or @c None runs on the calling thread. Returns 0 or -1 with an exception
 *  set. */
int uform_py_executor_optional(PyObject* object, uform_executor_t* executor);

/** What the elements of a tape are, and so which inputs gather into it. */
typedef enum uform_py_element_t {

    /** UTF-8 bytes: a `str` encodes, a bytes-like object is taken as it is. */
    uform_py_element_text_k,

    /** The bytes of an encoded file, from a bytes-like object. */
    uform_py_element_bytes_k,

    /** Mono `float32` samples, from a 1-D buffer of format 'f'. */
    uform_py_element_samples_k,

    /** Interleaved 8-bit RGB, from a C-contiguous `[height, width, 3]` buffer of format 'B'. */
    uform_py_element_pixels_k,
} uform_py_element_t;

/** A batch as the library reads it, gathered into one block the call owns, or read in place from
 *  a pair of buffers the caller owns. */
typedef struct uform_py_tape_t {

    /** What the library reads. */
    uform_tape_view_t view;

    /** Entries the tape holds, one fewer than its offsets. */
    size_t count;

    /** For pixels, the @c count heights followed by the @c count widths, inside @c gathered. */
    uint32_t* extents;

    /** The @c PyMem block holding the offsets, the extents and the elements; NULL when read in
     *  place. */
    void* gathered;

    /** The caller's buffers read in place, zeroed when gathered. */
    Py_buffer data, offsets;
} uform_py_tape_t;

/**
 *  @brief Reads a batch of @p element entries: a sequence of separate objects, gathered with one
 *      copy, or, for every element but pixels, a @c (data, offsets) tuple whose offsets buffer
 *      holds @c size_t words, or an Apache Arrow array or stream of strings, binaries or lists of
 *      @c float32, read in place.
 *  @param[in] arena The @c Arena the call writes into, whose GPU the pair's data may live on; NULL
 *      takes host memory alone.
 *  @return 0 on success, -1 with an exception set otherwise; release @p tape either way.
 *
 *  A pair's data crosses through DLPack, versioned first, then the CUDA Array Interface on a CUDA
 *  arena, then the buffer protocol. Arrow arrays cross through their device export first, from
 *  memory the host may read, as their offsets drive host-side dispatch: in place with 64-bit
 *  offsets, with only the offsets widened with 32-bit ones, and gathered once from a stream of
 *  several chunks, as a sequence of separate objects is.
 */
int uform_py_tape_from_object(PyObject* object, char const* field, uform_py_element_t element, PyObject* arena,
                              uform_py_tape_t* tape);

/** Releases whatever @c uform_py_tape_from_object acquired; a zeroed tape is a no-op. */
void uform_py_tape_release(uform_py_tape_t* tape);

/** A run of @c uint32_t words, read in place from a buffer of format 'I' or gathered from
 *  integers. */
typedef struct uform_py_words_t {
    uint32_t const* data;
    uint32_t* gathered;
    Py_buffer buffer;
} uform_py_words_t;

/** Reads @p count words from @p object; None leaves them NULL. Returns 0 or -1 with an exception
 *  set, and @p words is released either way by @c uform_py_words_release. */
int uform_py_words_from_object(PyObject* object, char const* field, size_t count, uform_py_words_t* words);

/** Releases whatever @c uform_py_words_from_object acquired; a zeroed run is a no-op. */
void uform_py_words_release(uform_py_words_t* words);

/**
 *  @brief Holds the @c Arena @p object as the one @p call writes into, whose take advances its
 *      generation so results of earlier calls on it read as stale; the library refuses an arena
 *      another call holds with @c uform_status_contended_k.
 *  @param[in] object The caller's arena; NULL or @c None makes a fresh one on the executor of
 *      @p receiver, which the call's result then owns alone.
 *  @return 0 on success, -1 with a @c TypeError set when @p object is no @c Arena.
 */
int uform_py_call_hold_arena(uform_py_call_t* call, uform_py_receiver_t const* receiver, PyObject* object);

/**
 *  @brief An @c ArenaBuffer over the @p count rows a call wrote packed into the @c Arena
 *      @p arena it holds.
 *
 *  Scalars a @c memoryview can format leave as a @c (count, columns) matrix, and the rest - @c bf16
 *  and the mini-floats among them - as a @c (count, stride) run of @c 'B'.
 *
 *  @param[in] type @c ArenaBufferType or a subtype.
 *  @return A new reference, or NULL with an exception set.
 */
PyObject* uform_py_rows_answer(PyTypeObject* type, uform_py_call_t const* call, uform_rows_view_t const* rows,
                               size_t count);

/**
 *  @brief A @c RowsTape over the @p tokens rows of @p states @p call wrote into its arena, its
 *      @c offsets an @c ArenaBuffer of the @p count + 1 @c 'N' words beside them.
 *  @return A new reference, or NULL with an exception set.
 */
PyObject* uform_py_rows_tape_answer(uform_py_call_t const* call, uform_rows_tape_view_t const* states, size_t count,
                                    size_t tokens);

/**
 *  @brief A @c RowsTape over the flat run of @p elements @c f32 values of @p tape @p call wrote
 *      into its arena, its @c offsets an @c ArenaBuffer of the @p count + 1 @c 'N' words.
 *  @return A new reference, or NULL with an exception set.
 */
PyObject* uform_py_tape_answer(uform_py_call_t const* call, uform_tape_view_t const* tape, size_t count,
                               size_t elements);

extern char const doc_version[];
extern char const doc_capabilities_compiled[];
extern char const doc_training_compiled[];
extern char const doc_encoder_dtypes_compiled[];
extern char const doc_capabilities_available[];
extern char const doc_gpu_devices[];

PyObject* api_version(PyObject* self, PyObject* unused);
PyObject* api_capabilities_compiled(PyObject* self, PyObject* unused);
PyObject* api_training_compiled(PyObject* self, PyObject* unused);
PyObject* api_encoder_dtypes_compiled(PyObject* self, PyObject* unused);
PyObject* api_capabilities_available(PyObject* self, PyObject* unused);
PyObject* api_gpu_devices(PyObject* self, PyObject* unused);

#pragma endregion Shared Helpers

#ifdef __cplusplus
}
#endif

#endif // UNUM_UFORM_PYTHON_LIB_H
