/**
 *  @file python/lib.c
 *  @author Ash Vardanian
 *  @date October 17, 2026
 *  @brief The module-init glue - `PyModuleDef`, method merging, type
 *      registration, and `PyInit_lib`.
 *
 *  Each header's file contributes its verbs as one table, and this file merges them into the
 *  methods of the model and the trainer, while both receivers bind them by the type of the target
 *  they hold, so a verb is written once and every receiver offers it.
 */
#include "lib.h"

static char const doc_module[] =                                                             //
    "Distributed training and inference engine for multi-modal perception.\n"                //
    "\n"                                                                                     //
    "Models, executors and trainers sitting directly on the stable C ABI. Every verb is a\n" //
    "batch over buffer-protocol inputs, every output lands in an arena the caller reuses,\n" //
    "and NumPy is never required.";

/** One type the module makes, the name it exports it under, and the spec and base it is made of. */
static struct {
    char const* name;
    PyTypeObject** type;

    /** NULL for the one struct sequence, @c Encoded, made from its layout. */
    PyType_Spec* spec;

    /** NULL for every type but a subclass. */
    PyTypeObject** base;
} const module_types[] = {
    {"Executor", &ExecutorType, &ExecutorSpec, NULL},
    {"Arena", &ArenaType, &ArenaSpec, NULL},
    {"ArenaBuffer", &ArenaBufferType, &ArenaBufferSpec, NULL},
    {"RowsTape", &RowsTapeType, &RowsTapeSpec, &ArenaBufferType},
    {"Deferred", &DeferredType, &DeferredSpec, NULL},
    {"On", &OnType, &OnSpec, NULL},
    {"DeferredOn", &DeferredOnType, &DeferredOnSpec, NULL},
    {"GPUDevice", &GPUDeviceType, &GPUDeviceSpec, NULL},

    {"Model", &ModelType, &ModelSpec, NULL},
    {"ModelDescription", &ModelDescriptionType, &ModelDescriptionSpec, NULL},

    {"Encoded", &EncodedType, NULL, NULL},
    {"TextEncodeStats", &TextEncodeStatsType, &TextEncodeStatsSpec, NULL},
    {"ImageEncodeStats", &ImageEncodeStatsType, &ImageEncodeStatsSpec, NULL},
    {"VideoEncodeStats", &VideoEncodeStatsType, &VideoEncodeStatsSpec, NULL},
    {"AudioEncodeStats", &AudioEncodeStatsType, &AudioEncodeStatsSpec, NULL},

    {"Mesh", &MeshType, &MeshSpec, NULL},
    {"MeshDescription", &MeshDescriptionType, &MeshDescriptionSpec, NULL},
    {"Trainer", &TrainerType, &TrainerSpec, NULL},
    {"TrainerStepStats", &TrainerStepStatsType, &TrainerStepStatsSpec, NULL},
};

/** The keyword-built structures, readied from their field tables; nested ones before the
 *  ones holding them. */
static uform_py_fields_t* const module_fields[] = {
    &ImageShapeType,      &VideoShapeType, &AudioShapeType, &BatchShapeType,  &MaskingType, &ContrastiveType,
    &LateInteractionType, &ChoicesType,    &ScheduleType,   &MeshOptionsType, &EdgesType,   &RelationsType,
};

/** Rows of the merged tables: a model offers seventeen methods, a trainer eight. */
enum { merged_methods_max_k = 24 };

PyMethodDef Model_methods[merged_methods_max_k], Trainer_methods[merged_methods_max_k];

/** Copies the rows of the @p count NULL-terminated @p tables into @p merged, ending it
 *  with a sentinel. */
static void methods_merge(PyMethodDef* merged, PyMethodDef const* const* tables, size_t count) {
    size_t written = 0;
    for (size_t table = 0; table != count; ++table)
        for (PyMethodDef const* row = tables[table]; row->ml_name; ++row) merged[written++] = *row;
    merged[written] = (PyMethodDef) {NULL, NULL, 0, NULL};
}

static PyMethodDef module_methods[] = {
    {"version", (PyCFunction)api_version, METH_NOARGS, doc_version},
    {"capabilities_compiled", (PyCFunction)api_capabilities_compiled, METH_NOARGS, doc_capabilities_compiled},
    {"training_compiled", (PyCFunction)api_training_compiled, METH_NOARGS, doc_training_compiled},
    {"encoder_dtypes_compiled", (PyCFunction)api_encoder_dtypes_compiled, METH_NOARGS, doc_encoder_dtypes_compiled},
    {"capabilities_available", (PyCFunction)api_capabilities_available, METH_NOARGS, doc_capabilities_available},
    {"gpu_devices", (PyCFunction)api_gpu_devices, METH_NOARGS, doc_gpu_devices},
    {NULL, NULL, 0, NULL},
};

/** Named with the dotted name the extension is built as, where the import machinery finds
 *  it, while the types keep the undotted <tt>uform.</tt> prefix in their spec's name, where the
 *  package re-exports them. */
static PyModuleDef module_definition = {
    PyModuleDef_HEAD_INIT, .m_name = "uform.lib", .m_doc = doc_module, .m_size = -1, .m_methods = module_methods,
};

PyMODINIT_FUNC PyInit_lib(void) {
    PyMethodDef const* const model_tables[] = {uform_py_model_methods, uform_py_model_verbs, uform_py_encode_verbs};
    PyMethodDef const* const trainer_tables[] = {uform_py_trainer_methods, uform_py_trainer_verbs};
    methods_merge(Model_methods, model_tables, sizeof(model_tables) / sizeof(*model_tables));
    methods_merge(Trainer_methods, trainer_tables, sizeof(trainer_tables) / sizeof(*trainer_tables));

    size_t const types_count = sizeof(module_types) / sizeof(*module_types);
    for (size_t type_index = 0; type_index != types_count; ++type_index) {
        PyType_Spec* const spec = module_types[type_index].spec;
        PyTypeObject** const base = module_types[type_index].base;
        PyTypeObject* const type = spec ? (PyTypeObject*)PyType_FromSpecWithBases(spec, base ? (PyObject*)*base : NULL)
                                        : PyStructSequence_NewType(&uform_py_encoded_desc);
        if (!type) return NULL;
        *module_types[type_index].type = type;
    }
    size_t const fields_count = sizeof(module_fields) / sizeof(*module_fields);
    for (size_t fields_index = 0; fields_index != fields_count; ++fields_index)
        if (uform_py_fields_ready(module_fields[fields_index]) < 0) return NULL;

    PyObject* const module = PyModule_Create(&module_definition);
    if (!module) return NULL;

#ifdef Py_GIL_DISABLED
    PyUnstable_Module_SetGIL(module, Py_MOD_GIL_NOT_USED); // every call detaches its thread state around the library
#endif

    if (uform_py_register_error_types(module) < 0 || uform_py_register_enums(module) < 0 ||
        PyModule_AddStringConstant(module, "__version__", uform_version_name()) < 0)
        goto failed;
    for (size_t type_index = 0; type_index != types_count; ++type_index)
        if (PyModule_AddObjectRef(module, module_types[type_index].name, (PyObject*)*module_types[type_index].type) < 0)
            goto failed;
    for (size_t fields_index = 0; fields_index != fields_count; ++fields_index) {
        uform_py_fields_t const* const fields = module_fields[fields_index];
        if (PyModule_AddObjectRef(module, fields->name + sizeof("uform.") - 1, (PyObject*)fields->type) < 0)
            goto failed;
    }
    return module;

failed:
    Py_DECREF(module);
    return NULL;
}
