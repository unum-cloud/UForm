# UForm Templates

`include/uform/` holds the header-only templates the C ABI is built from: the encoder towers, host media decoding, the GPU loaders, and the training engine with its mesh and collectives.
They serve advanced users composing their own towers, loaders or training loops rather than calling the library.
They carry no stability promise, while the C ABI of `c/uform/*.h` and the C++ SDK of `cpp/uform/*.hpp` are versioned, so pin a commit, not a version, when building on them.

## Getting Them

`uform::header` is the whole `include/uform/` tree as a header-only engine, linking `uform::abi` and the header targets of NumKong, ForkUnion, StringZilla and SmashTable that the tree includes.
Vendoring UForm through `FetchContent` fetches those siblings at the commits UForm pins, and the one target brings them all:

```cmake
FetchContent_Declare(uform GIT_REPOSITORY https://github.com/unum-cloud/UForm.git GIT_SHALLOW TRUE)
FetchContent_MakeAvailable(uform)
target_link_libraries(your_target PRIVATE uform::header)
```

An install carries the tree only when configured with `UFORM_INSTALL_HEADER=ON`, and `find_package(uform COMPONENTS header)` then finds each sibling's header package beside it.
[`cmake/README.md`](../../cmake/README.md) lists every other target and switch.

## Layers

Five folders stack in one direction, each opening `unum::uform::<folder>`, so a header reaches only the folders above it in this table:

| Folder                              | Alias  | Holds                                                                  |
| :---------------------------------- | :----- | :--------------------------------------------------------------------- |
| [`utilities/`](utilities/README.md) | `util` | Statuses, devices, allocators, schedules, the mesh and its collectives |
| [`encoder/`](encoder/README.md)     | `ue`   | The towers, their kits, entries and training batches                   |
| `media/`                            | `um`   | Patch planning and host decoding of images, clips and recordings       |
| `loaders/`                          | `ul`   | Storage sessions, shard readers and the per-modality Parquet loaders   |
| [`train/`](train/README.md)         | `ut`   | The trainable tower, its losses, Adafactor and the trainer             |

`utilities/` includes nothing from the other four, and the hook refuses a header there that does.
The mesh and its collectives include only system headers, the host types, the device allocators, the schedule and each other, so they lift out of UForm whole.
A `ram_` header includes no `vram_` one, a vendor's header includes only its own vendor's and the shared ones, and a header every vendor compiles names none.
Nothing here names a class, holds a capability mask other than a kit's own `capability_k`, owns a ForkUnion pool, or sleeps on its own schedule: a template takes the kits, atomic references and pool views that [`src/`](../../src/README.md) picks for it.

Headers are spelled `"uform/<folder>/..."` everywhere, `src/` included, and a file reaching another folder names it through its alias, declared in the namespace or unit that uses it.
`util` is declared once in `unum::uform` by `"uform/utilities/types.hpp"`, and sibling projects follow the same pattern through `fu`, `nk`, `sz` and `st`.
The full `unum::uform::` spelling appears only on alias and `using` lines, on the lines opening and closing a namespace, and in specializations of foreign templates such as `std::formatter`.
A `.cpp` or `.cu` unit never opens a namespace block of its own, reaching the one it defines through `using namespace` or an alias.

`media/` turns encoded files into a batch's layout on the host:

- `planning.hpp`: how many patches an image or a clip earns, how they factor, and what gets cropped.
- `image.hpp`, `video.hpp` and `audio.hpp`: host decoding of images, clips and recordings.

`loaders/` reads training data onto the GPUs, with its stages described beside their bodies in [`src/loaders/`](../../src/loaders/README.md):

- `direct_storage.hpp` and `dataset_shards.hpp`: one process-wide storage setup, and the GPU-native shard readers over it.
- `tokens_loader.cuh`, `image_loader.cuh`, `video_loader.cuh`, `audio_loader.cuh`, `paired_loader.cuh` and `choices_loader.cuh`: the Parquet loaders of each modality and pairing.

## Deeper Layers

Below the five folders sit the libraries every template is shaped against, each reached through its own alias:

- __[NumKong](https://github.com/ashvardanian/NumKong)__, `nk`: the tensor and span types, and every matrix product and attention, forward and backward, on every CPU and GPU class.
- __[ForkUnion](https://github.com/ashvardanian/ForkUnion)__, `fu`: the lock-free thread pool behind host-side decode and file I/O, and each class's waiter and atomic reference.
- __[StringZilla](https://github.com/ashvardanian/StringZilla)__, `sz`: SIMD byte-string operations and the Arrow strings tape that holds raw records.
- __[SmashTable](https://github.com/ashvardanian/SmashTable)__, `st`: the vectors and hash tables every host-side table grows in.
- __[yyjson](https://github.com/ibireme/yyjson)__: the exception-free parser behind JSONL records and SafeTensors headers, compiled into `src/` alone.

Vendor runtimes sit below those, never linked: the CUDA driver, the HIP runtime and Metal open at first use, so the inference library loads on a machine without any of them.
Training links its libraries outright, NVML, cuDF, nvJPEG, NPP, NVDEC and libibverbs where found, as [`cmake/README.md`](../../cmake/README.md#optional-builds) lists.
