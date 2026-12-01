# GPU languages, and the C++23 dialect every CUDA unit compiles at.

if (UFORM_CUDA_ARCH)
    if (CMAKE_VERSION VERSION_LESS 4.4)
        message(FATAL_ERROR "CUDA builds need CMake 4.4, the first to pass CUDA_STANDARD 23 to nvcc")
    endif ()
    enable_language(CUDA)
    if (CMAKE_CUDA_COMPILER_VERSION VERSION_LESS 13.5)
        message(FATAL_ERROR "UForm needs CUDA 13.5 or newer, found ${CMAKE_CUDA_COMPILER_VERSION}")
    endif ()
    # The assembler embeds device-only bundles, see `uform_gpu_bundle`.
    enable_language(ASM)
    find_package(CUDAToolkit 13.5 REQUIRED)
    # C++23: the multidimensional subscript `tensor[row, column]` is the project's indexing default, device code included.
    set(CMAKE_CUDA_STANDARD 23)
    set(CMAKE_CUDA_STANDARD_REQUIRED ON)
endif ()
# One code object per listed target; `native` leaves CMake to list the visible GPUs through `rocm_agent_enumerator`.
if (UFORM_ROCM_ARCH)
    if (UFORM_ROCM_ARCH STREQUAL "all")
        set(CMAKE_HIP_ARCHITECTURES gfx942 gfx950 gfx1250 gfx1251)
    elseif (NOT UFORM_ROCM_ARCH STREQUAL "native")
        set(CMAKE_HIP_ARCHITECTURES ${UFORM_ROCM_ARCH})
    endif ()
    enable_language(HIP)
endif ()
# Metal compiles its kernels on the device, so a family only names the Apple classes the build serves.
if (UFORM_METAL_ARCH AND NOT UFORM_METAL_ARCH MATCHES "^(all|apple7|apple9|apple10)$")
    message(FATAL_ERROR "UFORM_METAL_ARCH takes all or one family like apple9, not `${UFORM_METAL_ARCH}`")
endif ()
# NumKong embeds one Apple family's kernels in a monoversioned build, so `all` needs every class kept.
if (UFORM_METAL_ARCH STREQUAL "all" AND NOT UFORM_MULTIVERSIONED)
    message(FATAL_ERROR "UFORM_METAL_ARCH=all requires UFORM_MULTIVERSIONED=ON; name one family like apple9")
endif ()
# NumKong's Metal objects read the Apple SDK, so only an Apple platform builds the residency.
if (UFORM_METAL_ARCH AND NOT APPLE)
    message(FATAL_ERROR "UFORM_METAL_ARCH builds the Apple residency, which needs an Apple platform")
endif ()
