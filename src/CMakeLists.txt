# `uform_host` → the verbs and handles every build carries, compiled once into objects this file assembles into
# `uform_static` and `uform_shared`. `src/`, `include/` and `c/` are its include roots, so sources include
# `"uform/utilities/vram_nvidia_schedule.cuh"`, `"uform/types.h"` and the flat `"lib.hpp"`. Only `UFORM_EXPORT` symbols leave the shared
# library.
add_library(
    uform_host OBJECT
    types.cpp
    model.cpp
    encode.cpp
    utilities/safetensors_format.cpp
    encoder/geometry.cpp
    media/planning.cpp
    media/resize.cpp
)
target_include_directories(
    uform_host PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}" "${PROJECT_SOURCE_DIR}/include" "${PROJECT_SOURCE_DIR}/c"
)

# Compiles @p source_ device-only into a bundle for @p vendor_ - a CUDA fatbin through NVCC for "nvidia", a HIP offload
# bundle through HIP-Clang for "amd" - of the codes after `CODES`, with @p target_'s includes, definitions and options,
# and links it into @p target_ in a read-only section through an assembler stub, under `<name>_bundle_start` and
# `<name>_bundle_end`, so it travels into archives too. No pass registers it with a GPU runtime: the host unit loads it
# by name. With no codes the bundle is empty, and every device refuses to load it.
function (uform_gpu_bundle target_ vendor_ name_ source_)
    cmake_parse_arguments(PARSE_ARGV 4 arg "" "" "CODES")
    set(bundle_ ${CMAKE_CURRENT_BINARY_DIR}/bundles/${name_}.bundle)
    if (arg_CODES AND vendor_ STREQUAL "nvidia")
        add_library(${name_}_device OBJECT ${source_})
        set_target_properties(${name_}_device PROPERTIES CUDA_ARCHITECTURES "${arg_CODES}" CUDA_FATBIN_COMPILATION ON)
        target_include_directories(${name_}_device PRIVATE $<TARGET_PROPERTY:${target_},INCLUDE_DIRECTORIES>)
        target_compile_definitions(${name_}_device PRIVATE $<TARGET_PROPERTY:${target_},COMPILE_DEFINITIONS>)
        target_compile_options(${name_}_device PRIVATE $<TARGET_PROPERTY:${target_},COMPILE_OPTIONS>)
        add_dependencies(${target_} ${name_}_device)
        # The fatbin lands at the one path the stub includes and depends on, as neither takes a generator expression.
        add_custom_command(
            OUTPUT ${bundle_}
            COMMAND ${CMAKE_COMMAND} -E copy $<TARGET_OBJECTS:${name_}_device> ${bundle_}
            DEPENDS $<TARGET_OBJECTS:${name_}_device>
            VERBATIM
        )
    elseif (arg_CODES)
        # Never through CMake's HIP language, whose fat binaries would register with `libamdhip64`.
        set(offload_)
        foreach (code_ IN LISTS arg_CODES)
            list(APPEND offload_ --offload-arch=${code_})
        endforeach ()
        set(includes_ "-I$<JOIN:$<TARGET_PROPERTY:${target_},INCLUDE_DIRECTORIES>,$<SEMICOLON>-I>")
        set(definitions_ "-D$<JOIN:$<TARGET_PROPERTY:${target_},COMPILE_DEFINITIONS>,$<SEMICOLON>-D>")
        # Clang writes no dependencies from a device-only pass, so a preprocessing pass of both sides writes them first
        add_custom_command(
            OUTPUT ${bundle_}
            COMMAND ${CMAKE_HIP_COMPILER} -x hip -std=c++23 ${offload_} ${includes_} ${definitions_} -M -MT ${bundle_}
                    -MF ${bundle_}.d ${CMAKE_CURRENT_SOURCE_DIR}/${source_}
            COMMAND ${CMAKE_HIP_COMPILER} -x hip --cuda-device-only -c -std=c++23 -O3
                    $<$<BOOL:${UFORM_WERROR}>:-Werror=pass-failed> ${offload_} ${includes_} ${definitions_}
                    ${CMAKE_CURRENT_SOURCE_DIR}/${source_} -o ${bundle_}
            DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/${source_}
            DEPFILE ${bundle_}.d
            COMMENT "Compiling the ${name_} kernels"
            COMMAND_EXPAND_LISTS VERBATIM
        )
    else ()
        file(WRITE ${bundle_} "")
    endif ()
    set(stub_ ${CMAKE_CURRENT_BINARY_DIR}/bundles/${name_}_bundle.S)
    file(
        WRITE ${stub_}
        ".section .rodata\n.balign 4096\n.globl ${name_}_bundle_start\n${name_}_bundle_start:\n"
        ".incbin \"${bundle_}\"\n.globl ${name_}_bundle_end\n${name_}_bundle_end:\n"
        ".section .note.GNU-stack,\"\",@progbits\n"
    )
    set_source_files_properties(${stub_} PROPERTIES LANGUAGE ASM OBJECT_DEPENDS ${bundle_})
    target_sources(${target_} PRIVATE ${stub_})
endfunction ()

# The encoder's RAM variants compile per CPU class. A variant inlines its class's kits and host entries and runs on
# nothing older, so its unit takes the class's instruction set outright. A class is its parent plus a delta, the NumKong
# capabilities `numkong_capabilities_of` adds over `parent_class_of`, restated here row for row, and after `FORKUNION`
# the ForkUnion capabilities its waiter or atomic reference adds, and exists only when its parent does and every delta is
# enabled, the switches after the probes included. Its unit compiles at the floor, as NumKong's kernels carry their own
# targets; each NumKong capability it holds reaches the unit as `NUMKONG_TARGET_<CAPABILITY>=1`, which picks its kits.
# Capabilities follow `OVER` as `name MACRO` pairs. The `serial` class is the floor every CPU runs.
#
# A multiversioned build keeps every class that exists. A monoversioned one keeps none of them, `serial` included, and
# compiles the `monoversioned` class instead. `uform_host` and the variant units read each declared class as
# `UFORM_TARGET_<CLASS>`, 1 for a kept one and 0 otherwise.
set(uform_class_serial_exists_ TRUE)
set(uform_class_serial_kept_ ${UFORM_MULTIVERSIONED})
set(uform_class_serial_macro_ SERIAL)
set(uform_cpu_rows_ serial)

# A WebAssembly module carries the one SIMD capability UFORM_MARCH declares, so its verdicts read the compiler's own
# macros under the floor's flags rather than a NumKong probe.
if (CMAKE_SYSTEM_NAME STREQUAL "Emscripten" OR CMAKE_SYSTEM_NAME STREQUAL "WASI")
    include(CheckCXXSourceCompiles)
    # A list of flags, which the probes pass through as they do definitions
    set(CMAKE_REQUIRED_DEFINITIONS ${uform_target_arch_flags_})
    check_cxx_source_compiles(
        "#if !defined(__wasm_simd128__)\n#error\n#endif\nint main() { return 0; }" uform_target_v128_compiles_
    )
    check_cxx_source_compiles(
        "#if !defined(__wasm_relaxed_simd__)\n#error\n#endif\nint main() { return 0; }"
        uform_target_v128relaxed_compiles_
    )
endif ()

# Declares the CPU class @p class_, gated as `UFORM_TARGET_<target_macro>`, over the class named after `OVER`.
function (uform_cpu_class class_ target_macro_)
    cmake_parse_arguments(PARSE_ARGV 2 arg "" "OVER" "FORKUNION")
    set(definitions_ ${uform_class_${arg_OVER}_definitions_})
    set(exists_ ${uform_class_${arg_OVER}_exists_})
    list(LENGTH arg_UNPARSED_ARGUMENTS entries_)
    if (entries_)
        math(EXPR last_ "${entries_} - 1")
        foreach (index_ RANGE 0 ${last_} 2)
            math(EXPR macro_index_ "${index_} + 1")
            list(GET arg_UNPARSED_ARGUMENTS ${index_} capability_)
            list(GET arg_UNPARSED_ARGUMENTS ${macro_index_} capability_macro_)
            if (numkong_target_${capability_}_compiled OR uform_target_${capability_}_compiles_)
                list(APPEND definitions_ NUMKONG_TARGET_${capability_macro_}=1)
            else ()
                set(exists_ FALSE)
            endif ()
        endforeach ()
    endif ()
    # ForkUnion's verdicts reach every class unit through `forkunion::cpu_capabilities_compiled`, so they add no flags.
    foreach (capability_ IN LISTS arg_FORKUNION)
        if (NOT forkunion_target_${capability_}_compiled)
            set(exists_ FALSE)
        endif ()
    endforeach ()
    set(kept_ FALSE)
    if (UFORM_MULTIVERSIONED)
        set(kept_ ${exists_})
    endif ()
    set(uform_class_${class_}_definitions_
        "${definitions_}"
        PARENT_SCOPE
    )
    set(uform_class_${class_}_exists_
        ${exists_}
        PARENT_SCOPE
    )
    set(uform_class_${class_}_kept_
        ${kept_}
        PARENT_SCOPE
    )
    set(uform_class_${class_}_macro_
        ${target_macro_}
        PARENT_SCOPE
    )
    set(uform_cpu_rows_
        ${uform_cpu_rows_} ${class_}
        PARENT_SCOPE
    )
endfunction ()

uform_cpu_class(intel_haswell INTEL_HASWELL OVER serial haswell HASWELL)
uform_cpu_class(
    intel_sierra INTEL_SIERRA
    OVER intel_haswell alder ALDER sierra SIERRA
    FORKUNION x86_tpause x86_cmpccxadd
)
uform_cpu_class(intel_skylake INTEL_SKYLAKE OVER intel_haswell skylake SKYLAKE)
uform_cpu_class(intel_icelake INTEL_ICELAKE OVER intel_skylake icelake ICELAKE)
uform_cpu_class(amd_genoa AMD_GENOA OVER intel_icelake genoa GENOA)
uform_cpu_class(intel_sapphire INTEL_SAPPHIRE OVER amd_genoa sapphire SAPPHIRE sapphireamx SAPPHIREAMX)
# no intel_granite row: it adds no kit over Sapphire until UForm multiplies f16 or e5m2
uform_cpu_class(
    intel_diamond INTEL_DIAMOND
    OVER intel_sapphire
         graniteamx
         GRANITEAMX
         alder
         ALDER
         sierra
         SIERRA
         diamond
         DIAMOND
)
uform_cpu_class(aws_g2 AWS_G2 OVER serial neon NEON)
uform_cpu_class(apple_m2 APPLE_M2 OVER aws_g2 neonsdot NEONSDOT neonbfdot NEONBFDOT neonfhm NEONFHM)
uform_cpu_class(apple_m4 APPLE_M4 OVER apple_m2 sme SME smebi32 SMEBI32)
uform_cpu_class(aws_g5 AWS_G5 OVER apple_m2)
uform_cpu_class(nvidia_vera NVIDIA_VERA OVER apple_m2 neonfp8 NEONFP8)
uform_cpu_class(alibaba_c930 ALIBABA_C930 OVER serial rvv RVV rvvbb RVVBB)
uform_cpu_class(
    ibm_power10 IBM_POWER10
    OVER serial powervsx POWERVSX powermma POWERMMA
    FORKUNION ppc64_pause ppc64_amo
)
uform_cpu_class(wasm32_v128 WASM32_V128 OVER serial v128 V128)
uform_cpu_class(wasm64_extended WASM64_EXTENDED OVER wasm32_v128 v128relaxed V128RELAXED)

# A monoversioned build compiles one class: every CPU capability NumKong and ForkUnion enabled, which is what
# `UFORM_MARCH` implies plus what a preset vouches for, with NumKong's verdicts as its definitions.
set(uform_class_monoversioned_macro_ MONOVERSIONED)
list(APPEND uform_cpu_rows_ monoversioned)
if (NOT UFORM_MULTIVERSIONED)
    get_property(uform_capabilities_compiled_ GLOBAL PROPERTY numkong_capabilities_compiled)
    get_property(forkunion_capabilities_compiled_ GLOBAL PROPERTY forkunion_capabilities_compiled)
    list(APPEND uform_capabilities_compiled_ ${forkunion_capabilities_compiled_})
    set(uform_class_monoversioned_kept_ TRUE)
    set(uform_class_monoversioned_definitions_
        "$<TARGET_PROPERTY:numkong::cpu_capabilities_compiled,INTERFACE_COMPILE_DEFINITIONS>"
    )
endif ()

set(uform_cpu_classes_)
set(uform_cpu_gates_)
foreach (class_ IN LISTS uform_cpu_rows_)
    if (uform_class_${class_}_kept_)
        list(APPEND uform_cpu_classes_ ${class_})
    endif ()
    list(APPEND uform_cpu_gates_ "UFORM_TARGET_${uform_class_${class_}_macro_}=$<BOOL:${uform_class_${class_}_kept_}>")
endforeach ()

# The GPU classes compile no device code of their own: NumKong's libraries carry every generation's kernels, and one
# bundle per vendor carries UForm's entries. So a class is a host unit picking its generation's kits, and exists where
# NumKong enabled the capability after its name for some code UForm names; each vendor's oldest class is its floor, and
# configure stops on a code no class claims. A monoversioned build keeps one class per vendor, the newest that exists.
# Their units link NumKong's published `numkong::<vendor>_capabilities_compiled`, which declares the generations its
# library compiled, and `uform_host` reads each vendor as `UFORM_ARCH_CUDA_`, `UFORM_ARCH_ROCM_` or `UFORM_ARCH_METAL_`
# and each class as `UFORM_TARGET_<CLASS>`, 1 when built and 0 otherwise. A device runs a class where NumKong's loader
# runs all its kits. Rubin runs the Blackwell class through `parent_class_of`, so it compiles nothing of its own.
set(uform_gpu_gates_ "UFORM_ARCH_CUDA_=$<BOOL:${UFORM_CUDA_ARCH}>" "UFORM_ARCH_ROCM_=$<BOOL:${UFORM_ROCM_ARCH}>"
                     "UFORM_ARCH_METAL_=$<BOOL:${UFORM_METAL_ARCH}>"
)
# Declares the GPU class @p class_ of @p vendor_, gated as `UFORM_TARGET_<target_macro>`, over NumKong's @p capability_,
# or over the vendor's `baseline`, which every build of the vendor compiles; classes are declared oldest first, so in a
# monoversioned build each one that exists drops the ones before it.
function (uform_gpu_class vendor_ class_ target_macro_ capability_)
    if (capability_ STREQUAL "baseline")
        set(kept_ TRUE)
    else ()
        set(kept_ ${numkong_target_${capability_}_compiled})
    endif ()
    if (kept_)
        set(uform_${vendor_}_claimed_
            ${uform_${vendor_}_claimed_} ${numkong_target_${capability_}_architectures}
            PARENT_SCOPE
        )
    endif ()
    if (kept_ AND NOT UFORM_MULTIVERSIONED)
        foreach (older_ IN LISTS uform_${vendor_}_classes_)
            set(uform_class_${older_}_kept_
                FALSE
                PARENT_SCOPE
            )
        endforeach ()
    endif ()
    set(uform_class_${class_}_kept_
        ${kept_}
        PARENT_SCOPE
    )
    set(uform_class_${class_}_macro_
        ${target_macro_}
        PARENT_SCOPE
    )
    set(uform_${vendor_}_classes_
        ${uform_${vendor_}_classes_} ${class_}
        PARENT_SCOPE
    )
endfunction ()
# Stops configure on a code of @p vendor_ after it, without CMake's "-real" or "-virtual" or a ROCm target ID's
# ":xnack-", that no class of the vendor claims, as no device could pick a class for it.
function (uform_gpu_codes_claimed vendor_)
    foreach (code_ IN LISTS ARGN)
        if (code_ MATCHES "^([^-:]+)")
            set(architecture_ ${CMAKE_MATCH_1})
        endif ()
        if (NOT architecture_ IN_LIST uform_${vendor_}_claimed_)
            message(FATAL_ERROR "UForm: no GPU class runs ${code_}; name an architecture a class claims")
        endif ()
    endforeach ()
endfunction ()
if (UFORM_CUDA_ARCH)
    set(uform_nvidia_classes_)
    set(uform_nvidia_claimed_)
    uform_gpu_class(nvidia nvidia_ampere NVIDIA_AMPERE ampere)
    uform_gpu_class(nvidia nvidia_ada NVIDIA_ADA ada)
    uform_gpu_class(nvidia nvidia_hopper NVIDIA_HOPPER hopper)
    uform_gpu_class(nvidia nvidia_blackwell NVIDIA_BLACKWELL blackwell)
    uform_gpu_class(nvidia nvidia_blackwellrtx NVIDIA_BLACKWELLRTX blackwellrtx)
    uform_gpu_codes_claimed(nvidia ${CMAKE_CUDA_ARCHITECTURES})
endif ()
if (UFORM_ROCM_ARCH)
    enable_language(ASM)
    set(uform_amd_classes_)
    set(uform_amd_claimed_)
    uform_gpu_class(amd amd_cdna3 AMD_CDNA3 cdna3)
    uform_gpu_class(amd amd_cdna4 AMD_CDNA4 cdna4)
    uform_gpu_class(amd amd_cdna5 AMD_CDNA5 cdna5)
    uform_gpu_codes_claimed(amd ${CMAKE_HIP_ARCHITECTURES})
endif ()
# Metal compiles on the device, so the Apple classes claim no code: the baseline serves every family from Apple7 on,
# and each later class exists where NumKong embedded its family's kernels.
if (UFORM_METAL_ARCH)
    set(uform_apple_classes_)
    uform_gpu_class(apple apple_metal7 APPLE_METAL7 baseline)
    uform_gpu_class(apple apple_metal9 APPLE_METAL9 apple9)
    uform_gpu_class(apple apple_metal10 APPLE_METAL10 apple10)
endif ()
foreach (class_ IN LISTS uform_nvidia_classes_ uform_amd_classes_ uform_apple_classes_)
    list(APPEND uform_gpu_gates_ "UFORM_TARGET_${uform_class_${class_}_macro_}=$<BOOL:${uform_class_${class_}_kept_}>")
endforeach ()
if (UFORM_MARCH)
    set(uform_floor_ "${UFORM_MARCH}")
else ()
    set(uform_floor_ "the portable floor")
endif ()
if (UFORM_MULTIVERSIONED)
    message(STATUS "UForm: multiversioned above ${uform_floor_}")
else ()
    message(STATUS "UForm: monoversioned for ${uform_floor_}: ${uform_capabilities_compiled_}")
endif ()

# Declares the @p modality_ variants resident in @p residency_ on @p backend_, over the kept classes after it, as
# one object library of a unit per class, `<modality>/<residency>_variants_<class>.cpp`, compiled with its class's
# flags and definitions: `uform_<modality>_<residency>_variants` on the CPU, `uform_<modality>_<residency>_<backend>_variants`
# on a GPU vendor, whose classes share that vendor's bundle. The library joins `uform_<modality>_variants_`, which every
# consumer of `uform_host` links after it, so the baseline's copy of any shared inline function comes first.
function (uform_variants modality_ residency_ backend_)
    set(library_ uform_${modality_}_${residency_}_variants)
    if (NOT backend_ STREQUAL "cpu")
        set(library_ uform_${modality_}_${residency_}_${backend_}_variants)
    endif ()
    add_library(${library_} OBJECT)
    foreach (class_ IN LISTS ARGN)
        if (uform_class_${class_}_kept_)
            set(unit_ ${modality_}/${residency_}_variants_${class_}.cpp)
            target_sources(${library_} PRIVATE ${unit_})
            set_source_files_properties(${unit_} PROPERTIES COMPILE_DEFINITIONS "${uform_class_${class_}_definitions_}")
        endif ()
    endforeach ()
    target_include_directories(
        ${library_} PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}" "${PROJECT_SOURCE_DIR}/include" "${PROJECT_SOURCE_DIR}/c"
    )
    target_compile_definitions(
        ${library_} PRIVATE ${uform_cpu_gates_} ${uform_gpu_gates_} ${uform_large_file_definitions_}
    )
    target_link_libraries(
        ${library_}
        PRIVATE numkong::types
                numkong::static
                forkunion::cpp
                stringzilla::types
                stringzilla::static
                smashtable::header
                yyjson
                $<BUILD_INTERFACE:forkunion::cpu_capabilities_compiled>
    )
    target_compile_features(${library_} PRIVATE cxx_std_23)
    set_target_properties(${library_} PROPERTIES CXX_VISIBILITY_PRESET hidden VISIBILITY_INLINES_HIDDEN ON)
    set(uform_${modality_}_variants_
        ${uform_${modality_}_variants_} ${library_}
        PARENT_SCOPE
    )
endfunction ()

# The encoder's variant libraries, and each GPU vendor's entries: one host unit launching by name the kernels its
# bundle carries for every configured architecture, through the driver it opens at first use rather than links. Those
# kernels are generic SIMT code needing nothing past Turing, so the release set carries them as `compute_75` PTX alone,
# which every later generation compiles at load, and a named code as its SASS alone.
set(uform_encoder_variants_)
if (UFORM_CUDA_ARCH STREQUAL "all")
    set(uform_encoder_nvidia_codes_ 75-virtual)
else ()
    set(uform_encoder_nvidia_codes_ ${CMAKE_CUDA_ARCHITECTURES})
endif ()
uform_variants(encoder ram cpu ${uform_cpu_classes_})
if (UFORM_CUDA_ARCH)
    uform_variants(encoder vram nvidia ${uform_nvidia_classes_})
    target_sources(uform_encoder_vram_nvidia_variants PRIVATE encoder/vram_entries_nvidia.cpp)
    target_link_libraries(
        uform_encoder_vram_nvidia_variants
        PRIVATE $<BUILD_INTERFACE:numkong::cuda_capabilities_compiled>
        PUBLIC ${CMAKE_DL_LIBS}
    )
    # A build leaving E4M3 out compiles no device code for it.
    set(uform_encoder_nvidia_kernels_ encoder/vram_kernels_nvidia.cu)
    if ("e4m3" IN_LIST UFORM_ENCODER_DTYPES)
        set(uform_encoder_nvidia_kernels_ encoder/vram_kernels_nvidia_e4m3.cu)
    endif ()
    uform_gpu_bundle(
        uform_encoder_vram_nvidia_variants nvidia uform_encoder_nvidia ${uform_encoder_nvidia_kernels_}
        CODES ${uform_encoder_nvidia_codes_}
    )
    target_link_libraries(
        uform_encoder_nvidia_device PRIVATE numkong::types numkong::static forkunion::header stringzilla::types
                                            stringzilla::static smashtable::header
    )
    target_compile_options(uform_encoder_nvidia_device PRIVATE --expt-relaxed-constexpr)
    # The fused products run Ampere's `mma.sync`, so their bundle takes the configured codes Ampere runs, and only training
    # calls them, so a build without UFORM_BUILD_TRAIN leaves the bundle empty. The release set carries `compute_80` PTX,
    # and a `120f` cubin where E4M3 is kept, as the consumer Blackwell FP8 MMA needs the family feature the driver leaves
    # out when it compiles that PTX at load.
    set(uform_products_nvidia_codes_)
    set(uform_products_nvidia_source_ encoder/vram_products_nvidia.cu)
    if ("e4m3" IN_LIST UFORM_ENCODER_DTYPES)
        set(uform_products_nvidia_source_ encoder/vram_products_nvidia_e4m3.cu)
    endif ()
    if (UFORM_BUILD_TRAIN AND UFORM_CUDA_ARCH STREQUAL "all")
        set(uform_products_nvidia_codes_ 80-virtual)
        if ("e4m3" IN_LIST UFORM_ENCODER_DTYPES)
            list(APPEND uform_products_nvidia_codes_ 120f-real)
        endif ()
    elseif (UFORM_BUILD_TRAIN)
        foreach (code_ IN LISTS CMAKE_CUDA_ARCHITECTURES)
            foreach (ampere_architecture_ IN LISTS numkong_target_ampere_architectures)
                if (code_ MATCHES "^${ampere_architecture_}(-real|-virtual)?$")
                    list(APPEND uform_products_nvidia_codes_ ${code_})
                endif ()
            endforeach ()
        endforeach ()
    endif ()
    uform_gpu_bundle(
        uform_encoder_vram_nvidia_variants nvidia uform_products_nvidia ${uform_products_nvidia_source_}
        CODES ${uform_products_nvidia_codes_}
    )
    if (TARGET uform_products_nvidia_device)
        target_link_libraries(
            uform_products_nvidia_device PRIVATE numkong::types numkong::static forkunion::header stringzilla::types
                                                 stringzilla::static smashtable::header
        )
        target_compile_options(uform_products_nvidia_device PRIVATE --expt-relaxed-constexpr)
    endif ()
endif ()
if (UFORM_ROCM_ARCH)
    uform_variants(encoder vram amd ${uform_amd_classes_})
    target_sources(uform_encoder_vram_amd_variants PRIVATE encoder/vram_entries_amd.cpp)
    target_link_libraries(
        uform_encoder_vram_amd_variants
        PRIVATE $<BUILD_INTERFACE:numkong::rocm_capabilities_compiled>
        PUBLIC ${CMAKE_DL_LIBS}
    )
    set(uform_encoder_amd_kernels_ encoder/vram_kernels_amd.hip)
    if ("e4m3" IN_LIST UFORM_ENCODER_DTYPES)
        set(uform_encoder_amd_kernels_ encoder/vram_kernels_amd_e4m3.hip)
    endif ()
    uform_gpu_bundle(
        uform_encoder_vram_amd_variants amd uform_encoder_amd ${uform_encoder_amd_kernels_}
        CODES ${CMAKE_HIP_ARCHITECTURES}
    )
endif ()
# Apple's kernels travel as source, NumKong's MSL and UForm's embedded alike, and every device compiles them at first
# use, so no Metal toolchain builds them. Metal, Foundation, I/O Kit and the Objective-C runtime are opened at first
# use, as the CUDA driver and the HIP runtime are, so the entries link no framework.
if (UFORM_METAL_ARCH)
    uform_variants(encoder vram apple ${uform_apple_classes_})
    target_sources(uform_encoder_vram_apple_variants PRIVATE encoder/vram_entries_apple.cpp vram/metal_handler.cpp)
    # The completion handler is a block literal, which Clang spells only with its blocks extension
    set_source_files_properties(vram/metal_handler.cpp PROPERTIES COMPILE_OPTIONS "-fblocks")
    target_link_libraries(
        uform_encoder_vram_apple_variants
        PRIVATE $<BUILD_INTERFACE:numkong::metal_capabilities_compiled>
        PUBLIC ${CMAKE_DL_LIBS}
    )
    target_compile_options(uform_encoder_vram_apple_variants PRIVATE "--embed-dir=${numkong_SOURCE_DIR}/include")
endif ()
target_compile_definitions(uform_host PUBLIC ${uform_cpu_gates_} ${uform_gpu_gates_})
# Training runs on NVIDIA alone: without UFORM_BUILD_TRAIN its verbs refuse, and with it `uform_nvidia_train` below
# serves them.
if (NOT UFORM_BUILD_TRAIN)
    target_sources(uform_host PRIVATE train_absent.cpp)
endif ()
target_link_libraries(
    uform_host PUBLIC numkong::types numkong::static forkunion::cpp stringzilla::cpp smashtable::header yyjson
)
# Every unit naming a class's waiter or atomic reference reads ForkUnion's probe verdicts rather than its own flags, so
# the class units and the dispatch unit name the same rungs, and the dispatch unit admits them at run time.
target_link_libraries(uform_host PUBLIC $<BUILD_INTERFACE:forkunion::cpu_capabilities_compiled>)
# A monoversioned dispatch unit reads NumKong's verdicts too, so its one class asks for what the class unit compiled.
if (NOT UFORM_MULTIVERSIONED)
    target_link_libraries(uform_host PUBLIC $<BUILD_INTERFACE:numkong::cpu_capabilities_compiled>)
endif ()

# The host decoders and the verbs over encoded files, over the codec headers the top-level file fetches; the decoders
# open the libraries themselves at first use. Without UFORM_WITH_CODECS a build takes already-decoded media instead, and
# its verbs over files report themselves unsupported.
if (UFORM_WITH_CODECS)
    target_sources(uform_host PRIVATE encode_media.cpp media/image.cpp media/video.cpp media/audio.cpp)
    target_include_directories(uform_host SYSTEM PRIVATE ${uform_codec_includes_})
else ()
    target_sources(uform_host PRIVATE encode_media_absent.cpp)
endif ()
target_compile_features(uform_host PUBLIC cxx_std_23)
target_compile_definitions(uform_host PRIVATE UFORM_EXPORTING=1 UFORM_VERSION_NAME="${uform_version_name_}")
target_compile_definitions(uform_host PUBLIC ${uform_large_file_definitions_})
set_target_properties(
    uform_host
    PROPERTIES C_VISIBILITY_PRESET hidden
               CXX_VISIBILITY_PRESET hidden
               VISIBILITY_INLINES_HIDDEN ON
)

# The training stack is the one part exempt from the vendor boundary: the trainer, the mesh and the loaders link the
# CUDA driver, NVML, nvJPEG, NPP, NVDEC and cuDF outright, so they build only under UFORM_BUILD_TRAIN, and the
# inference library, whose encoder variants open their drivers at first use, links them only then.
if (UFORM_BUILD_TRAIN)
    set(CMAKE_JOB_POOL_COMPILE uform_cuda_units)

    # The codes that run `multimem`, which needs nothing past plain Hopper: in the release set one `90` cubin with its
    # PTX, which later generations compile at load, and otherwise the resolved codes NumKong's cached Hopper and
    # datacenter-Blackwell capabilities list, with or without CMake's "-real" or "-virtual", each as its SASS alone.
    if (UFORM_CUDA_ARCH STREQUAL "all")
        set(uform_multicast_codes_ 90-real 90-virtual)
    else ()
        set(uform_multicast_codes_)
        foreach (multicast_architecture_ IN LISTS numkong_target_hopper_architectures
                                                  numkong_target_blackwell_architectures
        )
            foreach (architecture_ IN LISTS CMAKE_CUDA_ARCHITECTURES)
                if (architecture_ MATCHES "^${multicast_architecture_}(-real|-virtual)?$"
                    AND NOT "${multicast_architecture_}-real" IN_LIST uform_multicast_codes_
                )
                    list(APPEND uform_multicast_codes_ ${multicast_architecture_}-real)
                endif ()
            endforeach ()
        endforeach ()
    endif ()

    # `src/train` → `uform::train`: the training stack compiled once, never per consumer, linked by the `uform_base`
    # tool and the conformance suites alike.
    # Dependencies stay lean: NumKong, StringZilla, ForkUnion, yyjson and the CUDA Driver API, with no NCCL or NVSHMEM;
    # the runtime arrives only through NumKong's kernel units. `src/` and `include/` are the include roots of all three libraries,
    # so sources include `"uform/utilities/vram_nvidia_schedule.cuh"` and `"uform/utilities/types.hpp"`.
    add_library(
        uform_train STATIC
        utilities/vram_nvidia_schedule.cu
        train/introspect.cu
        utilities/multimem_collectives.cu
        utilities/infiniband_collectives.cu
        utilities/mesh.cpp
        train/multimodal_masking.cu
        utilities/safetensors_format.cpp
        encoder/multimodal_batch.cu
        train/contrastive_segments.cu
        train/contrastive_tokens.cu
        train/pooled_spectrum.cu
        train/optimizer.cu
        train/transformer_block.cu
        train/encoder_tower.cu
        train/base.cu
        train/trainer.cu
    )
    add_library(uform::train ALIAS uform_train)
    target_include_directories(
        uform_train PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}" "${PROJECT_SOURCE_DIR}/include" "${PROJECT_SOURCE_DIR}/c"
    )
    target_link_libraries(
        uform_train
        PUBLIC numkong::types
               numkong::static
               stringzilla::cpp
               forkunion::cpp
               smashtable::header
               yyjson
               CUDA::cuda_driver
    )
    target_compile_features(uform_train PUBLIC cxx_std_23)
    # NumKong accessors are `constexpr` for device-callability; `nvcc` needs the (long-stable) flag to allow it.
    target_compile_options(uform_train PUBLIC $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr>)
    if (uform_infiniband_enabled_)
        target_compile_definitions(uform_train PUBLIC UFORM_WITH_INFINIBAND=1)
        target_include_directories(uform_train PUBLIC "${UFORM_IBVERBS_INCLUDE_DIR}")
        target_link_libraries(uform_train PUBLIC "${UFORM_IBVERBS_LIBRARY}" "${UFORM_MLX5_LIBRARY}")
    endif ()
    # The `multimem` kernels compile for the multicast-capable codes alone, and a domain loads them by name.
    uform_gpu_bundle(
        uform_train nvidia uform_multimem_switch utilities/multimem_switch.cu CODES ${uform_multicast_codes_}
    )
    # The envelope probe reads this process's device bytes from NVML, which ships with the driver like libcuda.
    target_link_libraries(uform_train PRIVATE CUDA::nvml)
    # `gpu_numerics_of` fills each GPU class's table from the rungs NumKong compiled.
    target_link_libraries(uform_train PRIVATE $<BUILD_INTERFACE:numkong::cuda_capabilities_compiled>)
    # The items source plans and decodes caller media through the host decoders `uform_host` compiled, and those
    # objects name the encoder's variants, so the archive carries them too.
    target_link_libraries(uform_train PRIVATE uform_host ${uform_encoder_variants_})

    # `train.cpp` → the training verbs, which join both library flavors below. They hold the composition by
    # value, so they compile as CUDA like the composition itself.
    add_library(uform_nvidia_train OBJECT train.cpp)
    set_source_files_properties(train.cpp PROPERTIES LANGUAGE CUDA)
    target_link_libraries(uform_nvidia_train PRIVATE uform_host uform::train)
    target_compile_definitions(uform_nvidia_train PRIVATE UFORM_EXPORTING=1)
    set_target_properties(uform_nvidia_train PROPERTIES CUDA_VISIBILITY_PRESET hidden)

    # `src/loaders` → `uform::loaders`: GPU-native data ingestion, one translation unit per format / modality cell,
    # over the vendor libraries the top-level file discovers.
    add_library(
        uform_loaders STATIC
        loaders/dataset_shards.cpp
        loaders/direct_storage.cpp
        loaders/tokens_loader.cu
        loaders/image_loader.cu
        loaders/video_loader.cu
        loaders/audio_loader.cu
        loaders/paired_loader.cu
        loaders/choices_loader.cu
    )
    add_library(uform::loaders ALIAS uform_loaders)
    target_link_libraries(uform_loaders PUBLIC uform::train)
    # The loaders call the host decoders, so the archive takes the objects `uform_host` compiled rather than its own,
    # with the encoder's variants they name.
    target_link_libraries(uform_loaders PRIVATE uform_host ${uform_encoder_variants_})

    # libcudf: `BEFORE`, and on the consumer directly — the wheels bundle their own CCCL 3.3 under `include/rapids`,
    # which must precede the CUDA toolkit's older copy (propagated via the `CUDA::` imported targets) or every RMM
    # header fails its version gate.
    target_link_libraries(uform_loaders PRIVATE uform_cudf)
    target_include_directories(
        uform_loaders SYSTEM BEFORE
        PRIVATE "${uform_cudf_prefix_}/libcudf/include/rapids" "${uform_cudf_prefix_}/libcudf/include"
                "${uform_cudf_prefix_}/librmm/include" "${uform_cudf_prefix_}/libkvikio/include"
                "${uform_cudf_prefix_}/rapids_logger/include"
    )

    # Image decode: nvJPEG + NPP on the GPU; the CPU fallback and the host audio and video demux reach the codecs through
    # `uform_host`, which opens them at first use.
    target_link_libraries(uform_loaders PRIVATE CUDA::nvjpeg CUDA::nppig CUDA::nppc)

    # Video: NVDEC decode over the host demux to Annex-B (the nv-codec-headers carry the `cuvid*` decls).
    target_include_directories(uform_loaders SYSTEM PRIVATE "${ffnvcodec_SOURCE_DIR}/include")
    target_link_libraries(uform_loaders PRIVATE "${UFORM_NVCUVID_LIBRARY}")

    # The host-side media demux and decode run on ForkUnion pools, public because the loader headers take `fu::pool_t`.
    target_link_libraries(uform_loaders PUBLIC forkunion::cpp)

    # `train/datasets.cu` → `uform::datasets`: the mixtures and the batch source over the loaders, kept out of
    # `uform::train`, which the C library links without the loaders or cuDF.
    add_library(uform_datasets STATIC train/datasets.cu)
    add_library(uform::datasets ALIAS uform_datasets)
    target_link_libraries(uform_datasets PUBLIC uform::train uform::loaders)
endif ()


# Both library flavors take the objects compiled above rather than compiling a boundary of their own.
#
# The shared flavor links the object libraries and inherits their dependencies; the archive takes the objects
# themselves, since an archive links nothing - and linking a library instead would drop every symbol nothing inside
# referenced, which is the entire C interface. For the same reason the archive carries its dependencies' objects, so
# no consumer hunts yyjson, NumKong or StringZilla archives out of the dependency tree to link one of ours.
# Without `UFORM_BUILD_LIBRARIES`, the libraries build only for the targets that link them
if (NOT UFORM_BUILD_LIBRARIES)
    set(uform_library_exclusion_ EXCLUDE_FROM_ALL)
endif ()
# Both flavors start ForkUnion's pools, whose `pthread_*` glibc before 2.34 keeps in `libpthread`.
find_package(Threads REQUIRED)
# WASI SDK's `libc++.a` is not position-independent, so WASI builds the static flavor alone.
if (CMAKE_SYSTEM_NAME STREQUAL "WASI")
    set(uform_libraries_ uform_static)
else ()
    add_library(uform_shared SHARED ${uform_library_exclusion_})
    add_library(uform::shared ALIAS uform_shared)
    set_target_properties(uform_shared PROPERTIES EXPORT_NAME shared)
    # The encoder's variants follow `uform_host`, so the baseline's copy of an inline function they share comes first.
    target_link_libraries(uform_shared PRIVATE uform_host ${uform_encoder_variants_})
    target_link_libraries(
        uform_shared PUBLIC uform_abi PRIVATE $<BUILD_INTERFACE:uform_engine_> Threads::Threads ${CMAKE_DL_LIBS}
    )
    if (TARGET uform_nvidia_train)
        target_link_libraries(uform_shared PRIVATE uform_nvidia_train uform::train)
    endif ()
    # A consumer of the shared library imports its symbols on Windows, where the archive needs no such marking.
    target_compile_definitions(uform_shared INTERFACE UFORM_SHARED=1)
    # The archives it links, NumKong's, ForkUnion's and yyjson's among them, were compiled with default visibility, and
    # the standard library headers declare their templates visible, so only the linker can keep those symbols in.
    if (APPLE)
        target_link_options(uform_shared PRIVATE "LINKER:-exported_symbol,_uform_*")
    elseif (CMAKE_SYSTEM_NAME MATCHES "^(Linux|Android|FreeBSD)$")
        file(WRITE "${PROJECT_BINARY_DIR}/uform_shared.map" "{\n  global: uform_*;\n  local: *;\n};\n")
        target_link_options(uform_shared PRIVATE "LINKER:--version-script=${PROJECT_BINARY_DIR}/uform_shared.map")
    endif ()
    # `SOVERSION` carries the major alone, the only break the C ABI admits.
    set_target_properties(uform_shared PROPERTIES VERSION ${PROJECT_VERSION} SOVERSION ${PROJECT_VERSION_MAJOR})
    set(uform_libraries_ uform_static uform_shared)
endif ()
set(uform_variant_objects_)
foreach (library_ IN LISTS uform_encoder_variants_)
    list(APPEND uform_variant_objects_ $<TARGET_OBJECTS:${library_}>)
endforeach ()
add_library(
    uform_static STATIC
    ${uform_library_exclusion_}
    $<TARGET_OBJECTS:uform_host>
    ${uform_variant_objects_}
    $<TARGET_OBJECTS:yyjson>
    $<TARGET_OBJECTS:numkong_static>
    $<TARGET_OBJECTS:stringzilla_static>
    $<TARGET_OBJECTS:forkunion_static>
)
add_library(uform::static ALIAS uform_static)
set_target_properties(uform_static PROPERTIES EXPORT_NAME static)
# NumKong's objects are bitcode when its archive optimizes at link time, so this archive indexes and links them alike.
get_target_property(uform_numkong_ipo_ numkong_static INTERPROCEDURAL_OPTIMIZATION)
if (uform_numkong_ipo_)
    set_target_properties(uform_static PROPERTIES INTERPROCEDURAL_OPTIMIZATION TRUE)
    target_link_options(uform_static INTERFACE ${CMAKE_C_COMPILE_OPTIONS_IPO} ${CMAKE_C_LINK_OPTIONS_IPO})
endif ()
target_link_libraries(uform_static PUBLIC uform_abi Threads::Threads PRIVATE $<BUILD_INTERFACE:uform_engine_>)
# NumKong compiles each GPU generation into an object library of its own beside its archive's objects, which the
# archive therefore takes one by one, naming to its consumers the vendor runtime those units launch through.
foreach (
    numkong_unit_ IN
    ITEMS cuda
          ampere
          ada
          hopper
          blackwell
          blackwellrtx
          blackwellultra
          rocm
          cdna3
          cdna4
          cdna5
          metal
)
    if (TARGET numkong_${numkong_unit_}_)
        target_sources(uform_static PRIVATE $<TARGET_OBJECTS:numkong_${numkong_unit_}_>)
    endif ()
endforeach ()
if (TARGET numkong_cuda_)
    target_link_libraries(uform_static INTERFACE CUDA::cudart)
endif ()
if (TARGET numkong_rocm_)
    target_link_libraries(uform_static INTERFACE hip::host)
endif ()
if (TARGET numkong_metal_)
    target_link_libraries(uform_static INTERFACE "-framework Metal" "-framework Foundation")
endif ()
# The host code opens each GPU vendor's driver and each codec at first use, linking none, and glibc before 2.34 keeps
# `dlopen` in libdl.
target_link_libraries(uform_static INTERFACE ${CMAKE_DL_LIBS})
# The training verbs join both flavors with UFORM_BUILD_TRAIN, and the archive names the training stack to its
# consumers.
if (TARGET uform_nvidia_train)
    target_sources(uform_static PRIVATE $<TARGET_OBJECTS:uform_nvidia_train>)
    target_link_libraries(uform_static INTERFACE $<BUILD_INTERFACE:uform::train>)
endif ()
set_target_properties(
    ${uform_libraries_}
    PROPERTIES LINKER_LANGUAGE CXX
               C_VISIBILITY_PRESET hidden
               CXX_VISIBILITY_PRESET hidden
               VISIBILITY_INLINES_HIDDEN ON
)


# Objects never travel through another object library, so every consumer of `uform_host` names the variants too.
return(PROPAGATE uform_encoder_variants_ uform_libraries_)
