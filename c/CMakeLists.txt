# The C interface lives in `c/uform/*.h` and its implementation in `src/`, so this directory holds only the headers and
# the test that proves the two agree.
include(GNUInstallDirs)
add_library(uform_abi INTERFACE)
add_library(uform::abi ALIAS uform_abi)
set_target_properties(uform_abi PROPERTIES EXPORT_NAME abi)
# MSVC reads BOM-less UTF-8 in the system code page, so consumers of these Unicode-commented headers need `/utf-8`.
target_compile_options(
    uform_abi INTERFACE "$<$<OR:$<COMPILE_LANG_AND_ID:C,MSVC>,$<COMPILE_LANG_AND_ID:CXX,MSVC>>:/utf-8>"
)
target_include_directories(
    uform_abi INTERFACE $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}> $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
)

# The test is C, so it reaches the C++ runtime and the host's thread library through the archive's link language.
if (UFORM_BUILD_TEST)
    add_executable(uform_test_c test.c)
    if (CMAKE_SYSTEM_NAME STREQUAL "Linux" AND TARGET uform_shared)
        target_link_libraries(uform_test_c PRIVATE uform_shared forkunion::header)
    else ()
        target_link_libraries(uform_test_c PRIVATE uform_static forkunion::header)
    endif ()
    # `<stdatomic.h>` needs C11, which MSVC also keeps behind an experimental switch
    set_target_properties(
        uform_test_c
        PROPERTIES LINKER_LANGUAGE CXX
                   C_STANDARD 11
                   C_STANDARD_REQUIRED ON
    )
    target_compile_options(uform_test_c PRIVATE $<$<C_COMPILER_ID:MSVC>:/experimental:c11atomics>)
    if (EMSCRIPTEN)
        target_link_options(uform_test_c PRIVATE "-sNODERAWFS")
    endif ()
    # The engine loads only a real checkpoint, so the test takes the seeded one whenever the suites are built.
    if (TARGET uform_tiny_checkpoint)
        add_test(NAME uform_test_c COMMAND uform_test_c --checkpoint "${PROJECT_BINARY_DIR}/tiny.safetensors")
        set_tests_properties(uform_test_c PROPERTIES FIXTURES_REQUIRED uform_tiny_checkpoint)
        add_dependencies(uform_test_c uform_tiny_checkpoint)
    else ()
        add_test(NAME uform_test_c COMMAND uform_test_c)
    endif ()
endif ()

# The same checkpoint on an NVIDIA GPU against the host, which only a build with the NVIDIA kernels and the suites runs.
if (TARGET uform_encoder_vram_nvidia_variants AND TARGET uform_tiny_checkpoint)
    add_executable(uform_test_vram "${PROJECT_SOURCE_DIR}/test/vram.c")
    target_link_libraries(uform_test_vram PRIVATE uform_static CUDA::cuda_driver)
    set_target_properties(uform_test_vram PROPERTIES LINKER_LANGUAGE CXX)
    add_test(NAME uform_test_vram COMMAND uform_test_vram --checkpoint "${PROJECT_BINARY_DIR}/tiny.safetensors")
    set_tests_properties(uform_test_vram PROPERTIES FIXTURES_REQUIRED uform_tiny_checkpoint)
    add_dependencies(uform_test_vram uform_tiny_checkpoint)
endif ()
