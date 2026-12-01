# The synchronous stand-in for the C interface: a separate library defining the same symbols a different way, so any
# consumer - a binding suite, a downstream SDK, a bisect - runs in seconds against the ABI instead of waiting on a build
# of the engine. It needs the C headers, the C++ standard library and ForkUnion's header-only waiters and atomic
# references, and nothing else - no NumKong, no CUDA - so it sets by hand the few properties consumers depend on. The
# one runtime it resolves is the platform's threads, since a caller may wait on another thread's deferred call.
#
# The file names match what `src/` produces - `libuform_shared` and `libuform_static` - and land in a directory of their
# own, so a suite chooses an implementation with one `-L` and the two libraries can never shadow one another.
set(uform_stub_sources_ types.cpp model.cpp encode.cpp train.cpp)

find_package(Threads REQUIRED)

add_library(uform_shared_stub SHARED ${uform_stub_sources_})
add_library(uform_static_stub STATIC ${uform_stub_sources_})
add_library(${PROJECT_NAME}::shared_stub ALIAS uform_shared_stub)
add_library(${PROJECT_NAME}::static_stub ALIAS uform_static_stub)

foreach (target_ uform_shared_stub uform_static_stub)
    target_include_directories(
        ${target_}
        PUBLIC ${PROJECT_SOURCE_DIR}/c
        PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}
    )
    target_link_libraries(${target_} PRIVATE Threads::Threads forkunion::header)
    target_compile_features(${target_} PRIVATE cxx_std_23)
    target_compile_definitions(${target_} PRIVATE UFORM_EXPORTING=1 UFORM_VERSION_NAME="${uform_version_name_}")
    set_target_properties(
        ${target_}
        PROPERTIES PREFIX "lib"
                   POSITION_INDEPENDENT_CODE ON
                   CXX_VISIBILITY_PRESET hidden
                   LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/stub"
                   ARCHIVE_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/stub"
                   RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/stub"
    )
    # A root may pin every configuration's directory too, and those outrank the plain ones above.
    foreach (configuration_ DEBUG RELEASE RELWITHDEBINFO MINSIZEREL)
        set_target_properties(
            ${target_}
            PROPERTIES LIBRARY_OUTPUT_DIRECTORY_${configuration_} "${CMAKE_BINARY_DIR}/stub"
                       ARCHIVE_OUTPUT_DIRECTORY_${configuration_} "${CMAKE_BINARY_DIR}/stub"
                       RUNTIME_OUTPUT_DIRECTORY_${configuration_} "${CMAKE_BINARY_DIR}/stub"
        )
    endforeach ()
endforeach ()

set_target_properties(uform_shared_stub PROPERTIES OUTPUT_NAME "uform_shared")
target_compile_definitions(uform_shared_stub INTERFACE UFORM_SHARED=1)
set_target_properties(uform_static_stub PROPERTIES OUTPUT_NAME "uform_static")

# The C suite the engine's library runs too, linked against the static stand-in. It is written in C, but the library
# it links is C++, so the C++ driver links it and brings the standard library along.
if (UFORM_BUILD_TEST)
    add_executable(uform_test_c_stub ${PROJECT_SOURCE_DIR}/c/test.c)
    target_link_libraries(uform_test_c_stub PRIVATE uform_static_stub forkunion::static)
    target_compile_definitions(uform_test_c_stub PRIVATE UFORM_TEST_STUB=1)
    set_target_properties(
        uform_test_c_stub
        PROPERTIES C_STANDARD 99
                   C_STANDARD_REQUIRED ON
                   LINKER_LANGUAGE CXX
                   RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/stub"
    )
    add_test(NAME uform_test_c_stub COMMAND uform_test_c_stub)
endif ()
