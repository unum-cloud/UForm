# Build Controls

Every switch that decides what a UForm build compiles, links and installs, gathered for packagers and contributors.
UForm grows with the parts pulled in, and every part left out answers `uform_status_unsupported_k` rather than failing to link.

## Targets

One CMake tree builds the C library, the headers above it and every binding, and each target names what a consumer links:

| Target               | What it holds                                                              |
| :------------------- | :------------------------------------------------------------------------- |
| `uform::static`      | The C library as an archive, with the objects of its bundled siblings      |
| `uform::shared`      | The C library as a shared library exporting only `uform_*`, absent on WASI |
| `uform::abi`         | The C headers of `c/uform/` alone                                          |
| `uform::header`      | The templates of `include/uform/` and the siblings' header targets         |
| `uform::cpp`         | The header-only C++ SDK of `cpp/uform/`, linking the archive               |
| `uform::static_stub` | The stand-in archive of `src_stub/`, named as the engine's                 |
| `uform::shared_stub` | The stand-in shared library, named as the engine's                         |

The archive carries the objects of yyjson, NumKong, StringZilla and ForkUnion, so no consumer hunts sibling archives out of the dependency tree, while the system codecs stay shared libraries.
The stand-ins build with `UFORM_BUILD_STUB` and answer every verb over the standard library alone, so one `-L` swaps them for the engine.
Without `UFORM_BUILD_LIBRARIES`, both libraries build only for the targets that link them.
[`include/uform/README.md`](../include/uform/README.md) covers vendoring `uform::header`, and [`cpp/README.md`](../cpp/README.md) covers `uform::cpp`.

## Library Contents

`UFORM_ENCODER_DTYPES` lists the block-product dtypes the encoder compiles, `bf16;e4m3` by default and in every package.
A model load in a dtype left out answers `uform_status_unsupported_k`, and `uform_encoder_dtypes_compiled()` reports the kept ones as a mask.
The variable seeds from the environment at the first configure, so `pip`, `cargo` and other wrappers honor it, and an empty list is a real choice:

| Preset             | `UFORM_ENCODER_DTYPES` | For                                          |
| :----------------- | :--------------------- | :------------------------------------------- |
| `features_empty`   | empty                  | Every model load answers `unsupported`       |
| `features_minimal` | `bf16`                 | BFloat16 blocks alone                        |
| `features_default` | `bf16;e4m3`            | A plain configure, every package and release |
| `features_full`    | `bf16;e4m3`            | Development, sanitizer and benchmark trees   |

`UFORM_WITH_CODECS`, on by default outside WebAssembly, links the system's libjpeg-turbo, libpng, libwebp and FFmpeg for the verbs over encoded files.
Off, as the WebAssembly, Android and Windows presets set it, the library needs no system package and takes decoded pixels and samples alone.

## GPU Kernels

Each vendor's switch embeds device kernels and loads the vendor's runtime only when a device is used, growing the binary and the compile time but adding no runtime dependency:

- `UFORM_CUDA_ARCH` takes `all`, `native` or one code like `100f`.
  `all` is the release set, one cubin per generation from Ampere to Blackwell plus an Ampere PTX tail, and `native` maps each visible GPU to the code its capability needs.
- `UFORM_ROCM_ARCH` takes `all`, `native` or one target, `all` covering `gfx942`, `gfx950`, `gfx1250` and `gfx1251`.
- `UFORM_METAL_ARCH` takes `all` or one family of `apple7`, `apple9` and `apple10`.
  The kernels travel as Metal source and compile on each GPU at first use, so no Metal toolchain builds them, and `all` needs a multiversioned build.

## CPU Classes

UForm compiles in one of two shapes, picked by `UFORM_MULTIVERSIONED`.
A multiversioned build is for distribution: one binary runs well across diverse machines, because each CPU and each GPU picks its own class at runtime.
It is the default, and the shape of the Python wheels, the Rust crate and the JavaScript and Swift packages.
A monoversioned build is for throughput: the binary holds only the best code for one machine, starts fast and takes little memory and disk.
Outside that machine it refuses cleanly with `uform_status_unsupported_k`, never crashing and never falling back to slower code in silence.

`UFORM_MARCH` names the `-march` floor of UForm and its libraries: empty, `native`, a CPU, or `serial`, `v128` or `v128relaxed` on WebAssembly.
It seeds from the environment at the first configure, like the dtype list.
A monoversioned build compiles the single `monoversioned` CPU class in place of the ladder of named ones, and [`src/README.md`](../src/README.md#classes-and-ladders) lists the ladders.

## Optional Builds

The `UFORM_BUILD_*` switches add parts beside the C library, all off by default:

| Switch                  | Adds                                                                                         |
| :---------------------- | :------------------------------------------------------------------------------------------- |
| `UFORM_BUILD_LIBRARIES` | Both libraries in the default build and the install                                          |
| `UFORM_BUILD_TRAIN`     | The NVIDIA trainer, the mesh and the loaders                                                 |
| `UFORM_BUILD_TEST`      | The conformance suites of [`test/`](../test/README.md) and the binding tests                 |
| `UFORM_BUILD_TOOLS`     | The trainer, evaluation and growth binaries of [`tools/`](../tools/README.md), with training |
| `UFORM_BUILD_BENCH`     | The benchmarks of [`bench/`](../bench/README.md)                                             |
| `UFORM_BUILD_STUB`      | The stand-in libraries, answering every verb over the standard library                       |
| `UFORM_BUILD_PYTHON`    | The CPython extension, set by scikit-build-core                                              |
| `UFORM_BUILD_NODE`      | The Node-API addon, set by cmake-js                                                          |
| `UFORM_BUILD_SWIFT`     | The XCFramework or artifact bundle SwiftPM links                                             |

Training is by far the heaviest part.
It needs `UFORM_CUDA_ARCH` and the codecs, links the CUDA driver, NVML, cuDF, nvJPEG, NPP and NVDEC, and refuses to configure without either.
`UFORM_CUDF_ROOT` names a cuDF prefix in place of the RAPIDS wheel in a virtual environment, and `UFORM_WITH_INFINIBAND` decides the transport between NVLink domains: `AUTO` probes for libibverbs and libmlx5, `ON` fails without them, and `OFF` skips the probe.
`UFORM_BUILD_SANITIZERS` takes `off`, `address`, which brings UndefinedBehaviorSanitizer along, or `thread`, applied to UForm's own targets alone, and `UFORM_WERROR` treats warnings as errors.
A build with training also offers `uform_bundle`, which copies the executables and their shared-library closure, glibc excepted, into `runtime-bundle/` for clusters whose nodes are not package-identical.

## Installing

An install carries the C headers always, and the libraries, the C++ SDK and the CMake package where `UFORM_BUILD_LIBRARIES` compiled them, all in one `sdk` component:

```sh
cmake -B build_release -D CMAKE_BUILD_TYPE=Release -D UFORM_BUILD_LIBRARIES=ON
cmake --build build_release && cmake --install build_release
```

`find_package(uform)` then names `uform::static`, `uform::shared`, `uform::abi` and `uform::cpp`, and `pkg-config --libs uform` names the shared library.
`UFORM_INSTALL_HEADER=ON` adds `include/uform/` with the generated `uform_features.h`, and `find_package(uform COMPONENTS header)` brings the header packages of NumKong, ForkUnion, StringZilla and SmashTable beside `uform::header`.
The package accepts any later minor of the major a consumer asks for, the only break the C ABI admits.
`cpack --config <build>/CPackConfig.cmake` archives the `sdk` component as `uform-<version>-<platform>-sdk.tar.gz`, or a `.zip` on Windows.

## Machine Presets

Every preset in `CMakePresets.json` builds into `build_<preset>` with Ninja, Clang compiling the host code and hosting `nvcc`.
The general ones cover the configurations most work needs:

- `library` builds the C library for the host, and `stub_library` the stand-in.
- `debug`, `check`, `relwithdebinfo` and `release` add every host library, tool and suite, `check` with warnings as errors.
- `profile`, `asan` and `tsan` build for `perf`, AddressSanitizer and ThreadSanitizer.
- `cuda`, `rocm`, `cuda_rocm_library`, `linux_cuda_rocm` and `darwin_metal` add the GPU residencies, the first and third with the trainer.
- The `wasm*`, `android_*`, `msvc2026_*` and `linux_*` presets cross-compile through `cmake/toolchain-<target>.cmake`, each file opening with the commands that install its compiler and runner.

The machine presets spell one whole machine for a monoversioned build: its CPU floor, every capability of NumKong, StringZilla and ForkUnion as 1 or 0, and its one GPU code.
`xeon4_hopper`, `xeon6_blackwell`, `grace_hopper`, `vera_rubin` and `venice_mi450` are such presets, which CI compiles without running.
A machine of one's own goes into a gitignored `CMakeUserPresets.json` on top of `machine`.

## Binding Builds

Each binding drives the same CMake tree through its own package tool, so the variables above reach it through that tool:

- __Python:__ `scikit-build-core` builds `uform_python` from `pyproject.toml`, taking `-C cmake.define.UFORM_ENCODER_DTYPES=bf16` and the like.
- __Rust:__ `build.rs` builds the archive into Cargo's output directory, with the `cuda`, `rocm`, `metal` and `stub` features.
  It reads `UFORM_ENCODER_DTYPES`, `CXX`, `WASI_SDK_PATH`, and `UFORM_LIBRARY_DIR`, which links an archive CMake already built instead.
- __JavaScript:__ `npm run build-native` runs cmake-js with `UFORM_BUILD_NODE`, and `npm run build-wasm` the `wasm32_emscripten` preset.
- __Swift:__ the `swift` preset packs the archive for SwiftPM, and `UFORM_SWIFT_ARTIFACT` points a checkout at it.
- __Go and Mojo:__ cgo links the `uform_static` the `library` preset builds, and Pixi builds the shared library through the same tree.

`UFORM_LIBRARY_DIR` given to CMake itself names the `lib/` of an installed portable core, which the Python and Node bindings wrap instead of building their own.
