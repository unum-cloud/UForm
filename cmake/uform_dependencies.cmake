# Host codecs, InfiniBand, and the vendor libraries the loaders link: cuDF and NVDEC.

# Host codecs: libjpeg-turbo / libpng / libwebp decode images on the CPU, FFmpeg demuxes video and decodes audio (no GPU
# audio codec exists). The media units open each library with `dlopen` at first use, so a build takes only the headers of
# the majors they name, from release tarballs pinned by checksum; FFmpeg's one generated header, `avconfig.h`, is
# vendored. Without UFORM_WITH_CODECS, as on WebAssembly, a build takes already-decoded media and fetches none of them.
if (UFORM_WITH_CODECS)
    # The `SOURCE_SUBDIR` holds no `CMakeLists.txt`, so each release is unpacked and never built.
    FetchContent_Declare(
        uform_ffmpeg_headers
        URL https://ffmpeg.org/releases/ffmpeg-8.1.4.tar.xz
        URL_HASH SHA256=8155bdaf6640bfcec206d543a152832d1737a225eb64edf7d9e4f912f0f04bac
        SOURCE_SUBDIR headers-only
    )
    FetchContent_Declare(
        uform_turbojpeg_headers
        URL https://github.com/libjpeg-turbo/libjpeg-turbo/releases/download/3.2.1/libjpeg-turbo-3.2.1.tar.gz
        URL_HASH SHA256=c27ad72a68da151177929aa969ae773a2da5ac2af9ce946079314fdac8cece7f
        SOURCE_SUBDIR headers-only
    )
    FetchContent_Declare(
        uform_png_headers
        URL https://download.sourceforge.net/libpng/libpng-1.6.59.tar.xz
        URL_HASH SHA256=d80dd2a38a37f803cb9b6ac7b14bd6e74ddc3b654780a8380bdf93523fdb4389
        SOURCE_SUBDIR headers-only
    )
    FetchContent_Declare(
        uform_webp_headers
        URL https://storage.googleapis.com/downloads.webmproject.org/releases/webp/libwebp-1.6.0.tar.gz
        URL_HASH SHA256=e4ab7009bf0629fd11982d4c2aa83964cf244cffba7347ecd39019a9e38c4564
        SOURCE_SUBDIR headers-only
    )
    FetchContent_MakeAvailable(uform_ffmpeg_headers uform_turbojpeg_headers uform_png_headers uform_webp_headers)
    # libpng's build generates `pnglibconf.h`; the release's prebuilt copy is the default configuration it would write.
    configure_file(
        "${uform_png_headers_SOURCE_DIR}/scripts/pnglibconf.h.prebuilt" "${PROJECT_BINARY_DIR}/codecs/pnglibconf.h"
        COPYONLY
    )
    # FFmpeg's tarball root holds `VERSION`, which shadows `<version>` on case-insensitive file systems.
    foreach (library_ libavcodec libavformat libavutil libswresample libswscale)
        file(
            COPY "${uform_ffmpeg_headers_SOURCE_DIR}/${library_}"
            DESTINATION "${PROJECT_BINARY_DIR}/codecs"
            FILES_MATCHING
            PATTERN "*.h"
        )
    endforeach ()
    set(uform_codec_includes_
        "${PROJECT_SOURCE_DIR}/cmake/ffmpeg" "${uform_turbojpeg_headers_SOURCE_DIR}/src"
        "${uform_png_headers_SOURCE_DIR}" "${PROJECT_BINARY_DIR}/codecs" "${uform_webp_headers_SOURCE_DIR}/src"
    )
endif ()

# InfiniBand: the one optional transport (absent on consumer / workstation cards). Tri-state probe, see the module.
set(UFORM_WITH_INFINIBAND
    "AUTO"
    CACHE STRING "InfiniBand transport: ON (require), OFF (disable), AUTO (probe and enable when present)"
)
set_property(CACHE UFORM_WITH_INFINIBAND PROPERTY STRINGS ON OFF AUTO)

if (UFORM_BUILD_TRAIN)
    include(cmake/infiniband.cmake)
    uform_find_infiniband(uform_infiniband_enabled_)

    # The loaders' vendor dependencies below are available on every NVIDIA target and are hard-required, discovered
    # through the layered `uform_find_library` search (the RAPIDS / NVIDIA cu13 Python wheels, then system paths). A
    # missing dependency fails the configure loudly naming the install.

    # libcudf: GPU-side Parquet reads on explicit per-loader streams. Deliberately not `find_package(cudf)` — its config
    # drags a CCCL that conflicts with the CUDA toolkit's; the wheels ship self-contained `.so`s and headers.
    set(UFORM_CUDF_ROOT
        ""
        CACHE PATH "Directory holding libcudf/lib64, librmm/lib64, ... overriding the wheel discovery"
    )
    if (UFORM_CUDF_ROOT)
        set(uform_cudf_prefix_ "${UFORM_CUDF_ROOT}")
    else ()
        set(uform_cudf_prefix_ "${uform_wheel_site_packages_}")
    endif ()
    if (NOT (uform_cudf_prefix_ AND EXISTS "${uform_cudf_prefix_}/libcudf/lib64/libcudf.so"))
        message(
            FATAL_ERROR
                "uform: libcudf not found under '${uform_cudf_prefix_}'. Install the RAPIDS cu13 wheel:\n"
                "  uv venv .venv && uv pip install --python .venv --extra-index-url https://pypi.nvidia.com libcudf-cu13\n"
                "or pass -DUFORM_CUDF_ROOT=<prefix holding libcudf/lib64>."
        )
    endif ()
    add_library(uform_cudf INTERFACE)
    # `--no-as-needed` keeps the transitively-dlopened RAPIDS runtime libraries in the link closure.
    target_link_options(uform_cudf INTERFACE "LINKER:--no-as-needed" "LINKER:--disable-new-dtags")
    target_link_libraries(
        uform_cudf
        INTERFACE "${uform_cudf_prefix_}/libcudf/lib64/libcudf.so"
                  "${uform_cudf_prefix_}/librmm/lib64/librmm.so"
                  "${uform_cudf_prefix_}/libkvikio/lib64/libkvikio.so"
                  "${uform_cudf_prefix_}/nvidia/libnvcomp/lib64/libnvcomp.so.5"
                  "${uform_cudf_prefix_}/rapids_logger/lib64/librapids_logger.so"
    )
    message(STATUS "uform: libcudf loaders from ${uform_cudf_prefix_}/libcudf")

    # NVDEC: nv-codec-headers carry the `cuvid*` declarations without the Video Codec SDK EULA download; libnvcuvid is
    # part of the NVIDIA driver, present on every target. (Loader wired now; video sources consumed later.) nvJPEG and
    # NPP, the image half, come with the CUDA toolkit as `CUDA::` targets.
    uform_find_library(UFORM_NVCUVID_LIBRARY nvcuvid EXTRA_NAMES libnvcuvid.so.1)
    if (NOT UFORM_NVCUVID_LIBRARY)
        message(
            FATAL_ERROR "uform: libnvcuvid not found — it is part of the NVIDIA driver; ensure the driver is installed."
        )
    endif ()
    FetchContent_Declare(
        ffnvcodec
        GIT_REPOSITORY https://github.com/FFmpeg/nv-codec-headers.git
        GIT_TAG e844e5b26f46bb77479f063029595293aa8f812d # n13.0.19.0
        SOURCE_SUBDIR include
    )
    FetchContent_MakeAvailable(ffnvcodec)
endif ()
