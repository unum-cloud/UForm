# Sources and Dispatch

`src/` implements the C ABI of `c/uform/*.h` over the templates of [`include/uform/`](../include/uform/README.md), for contributors tracing a verb down to the template that serves it.
None of it is a public header.
`uform_host` compiles the verbs once at the baseline instruction set, every class unit compiles with its own class's flags, and `src/CMakeLists.txt` assembles both into `uform_static` and `uform_shared`.

## Files

Each file or folder holds one part of the path from an exported verb to a tower:

- `lib.hpp`: what every verb shares, the CPU and GPU classes with their ladders, each CPU class's waiter and atomic reference, the outcome and progress crossings, the executor, arena and model handles, and the deferred calls; it closes by aliasing `unum::uform` as `uf`.
- `types.cpp`: the verbs of `types.h`, outcomes, executors, arenas, the name tables, the probes, and the registry of deferred calls.
- `model.cpp`: the verbs of `model.h`, picking a variant at load and packing one host tower or one tower per GPU.
- `encode.hpp` and `encode.cpp`: the verbs of `encode.h` over decoded inputs, and the body every one runs once its packer is chosen.
- `encode_media.cpp`: the verbs over encoded files, decoded on the host by `media/`, replaced by `encode_media_absent.cpp` in builds without the codecs.
- `train.cpp`: the verbs of `train.h` over the mesh and the trainer, replaced by `train_absent.cpp` in builds without CUDA.
- `encoder_punned.hpp` and `encoder_specializations.hpp`: the variant tables the [Call Path](#call-path) describes.
- `encoder/`: one unit per class, `geometry.cpp`, each GPU vendor's entries in `vram_entries_<vendor>.cpp`, and `vram_kernels_nvidia.cu` and `vram_kernels_amd.hip`, compiled device-only into one bundle per vendor that the entries launch by name.
- `media/`, `utilities/`, `loaders/` and `train/`: the compiled bodies of the families of the same names, with `loaders/` described in [its own guide](loaders/README.md).

## Call Path

Every exported verb takes one argument structure and routes it to a body answering what the call reached:

```cpp
static prepared_call_t serve_text_encode(uform_text_encode_t& arguments) noexcept {
    // ...
}

UFORM_EXPORT void uform_text_encode(uform_text_encode_t* arguments) { route<&serve_text_encode>(arguments); }
```

- `route<serve>` refuses an arena with an open export, then claims the executor, enters the named handles' counts and holds the arena, advancing its generation once.
  Each body checks its own arguments, as the verbs check different fields and the engine below already refuses some values.
- A blocking call, or any call on a caller-inclusive pool, runs its body on the submitting thread; a deferred one on a caller-exclusive pool is handed to the pool, whose first thread runs `serve_delegated` over the copy of the arguments in the executor's `holding_call`.
- A body answers a `prepared_call_t`: a final outcome, or a lead stream that `hand_to_stream` arms once the body unwound, so the stream's callback finishes the call and clears the held copy's outputs on failure.
- `end_call` releases the device claim and the arena, frees the executor, and only then stores the status, so a path that forgot to report finishes `uform_status_internal_k` rather than hanging its waiters.
  It lowers the named handles' counts last, so a close waiting on one returns once the outcome is final.
- A call without an executor runs alone: `run_alone` enters the named handles' counts, holds its arena, serves it, lets go of the arena, stores the status, then lets go of the counts.
- Only the claim holder joins or parks the pool: the router joins the slice the last call's first thread may still be leaving after it holds the arena, and `uform_executor_drain`, `uform_executor_free` and the last arena's free of a closed executor take the claim through `take_idle_claim`, which joins it too.
- `rewind_arena` refuses a null arena, one of another residency or executor, and inputs inside it, then rewinds it for the call's outputs.

A verb runs the variant its model picked at load through that variant's table, and never asks which residency or vendor the model holds.
The tables are where the dispatch unit and the class units meet:

- `encoder_punned.hpp` is what the dispatch unit and the class units agree on, and includes no tower: `encoder_verbs<residency>`, the `create`, `destroy`, `scratch_bytes` and `encode` pointers one variant compiles over its tower passed as `void*`, `encoder_class_tables<residency, class>`, whose `find` answers a class's table or null, and the ladder walks.
- `encoder_specializations.hpp` is the one place variants are enumerated, and only class units include it.
  `ram_tower_of` picks each kit from its family's ladder under the class's NumKong mask, and `vram_tower_of` does the same per GPU generation beside the vendor's entries kit.
  `ram_bodies` and `vram_bodies` hold the static members each table entry points at, and `class_advances` drops a class whose tower matches its parent's, so its `find` answers null and the ladder falls through.
  A compiled class whose kits, waiter and atomic reference all match its parent's fails to compile, as `host_class_tables::find` asserts it advances.
- A class unit is two lines: `encoder/ram_variants_apple_m4.cpp` instantiates `encoder_class_tables<vendored_residency_t::ram_k, cpu_class_t::apple_m4_k>` and `host_class_tables<cpu_class_t::apple_m4_k>`, and `encoder/vram_variants_nvidia_hopper.cpp` instantiates the table of `vendored_residency_t::vram_nvidia_k`.
- `uform_model_handle_t` keeps the picked table as `encoder_residency_tables_t`, one alternative per residency, and its towers as `void*`, which only that table's entries cast back.

Every body is a static member of a template over its tower type, so no body compiled under one class's flags merges into a caller compiled for another.
The variant libraries link after `uform_host`, so the baseline's copy of any shared inline function comes first.

## Classes and Ladders

A CPU class is its parent plus a delta.
`numkong_capabilities_of` lowers a class onto NumKong's cumulative mask, `parent_class_of` names the rung it degrades to, and `forkunion_capabilities_of` names the ForkUnion bits its waiter and atomic reference need.
`cpu_ladder_t` lists every architecture's classes, each lineage newest first and `serial` last, and the walks skip the classes this build did not compile; in a monoversioned build it holds the one `monoversioned` class, whose masks are the ones the libraries compiled.
`cpu_ladder_floor_k` names the last rung, `serial` or `monoversioned`, which host-side helpers in the GPU units take their kits from:

- x86: `intel_diamond` → `intel_granite` → `intel_sapphire` → `amd_genoa` → `intel_icelake` → `intel_skylake` → `intel_sierra` → `intel_haswell`, with `intel_granite` compiled by no build until a kit takes its AMX-FP16 tiles.
- Arm: `nvidia_vera` → `apple_m4` → `apple_m2` → `aws_g2`, with `aws_g5` over `apple_m2` beside them.
- RISC-V: `alibaba_c930`, Power: `ibm_power10`, and WebAssembly: `wasm64_extended` → `wasm32_v128`.

`nvidia_ladder_t` reads `nvidia_rubin` → `nvidia_blackwellrtx` → `nvidia_blackwell` → `nvidia_hopper` → `nvidia_ada` → `nvidia_ampere`, `amd_ladder_t` reads `amd_cdna5` → `amd_cdna4` → `amd_cdna3`, and `apple_ladder_t` reads `apple_metal10` → `apple_metal9` → `apple_metal7`.
Each vendor's oldest class is its floor, and a device no class serves is listed as `unknown` and refuses work.
Rubin compiles no unit of its own, so its devices pick `nvidia_blackwell`.
A monoversioned build keeps one class per vendor, and `compiled_rungs` asserts each ladder compiles at most one rung.

- `pick_cpu_ceiling` is the one caller of NumKong's and ForkUnion's CPU detection: it reads the detected masks, grants the AMX tiles there and drops them where the kernel refuses, then intersects them with the masks of the ceiling class, refusing a value no class takes as an invalid argument and an intersection no compiled class fits as unsupported, so a ceiling above the machine runs as the machine.
- `host_verbs()` picks once per process the `host_verbs_t` of the newest class the machine admits, which every wait of the C layer goes through, while `uform_executor_for_ram` and `uform_executor_for_vram` keep their own ceiling.
- `uform_model_load_ram` walks `pick_cpu_variant` to the newest rung with `cpu_class_compiled` and `cpu_rung_fits` under the load's ceiling, which `pick_cpu_ceiling` made sure exists.
- A monoversioned build compiles no `serial` unit and no named class, so a ceiling below its masks is refused rather than run on them.
- A rung fits when its two masks are subsets of the ceiling's, so a ceiling the machine runs behaves as running on a machine of that class.
- A device's GPU class is picked by what its loader runs: `pick_gpu_class` walks its vendor's ladder for the newest class at or under the ceiling that `gpu_class_serves`, whose NumKong kits `nk_capabilities_compiled_cuda`, `nk_capabilities_compiled_rocm` or `nk_capabilities_compiled_metal` all report running on the device.
- `uform_model_load_vram` lets `visit_vram_residency` pick the vendor's residency and ladder from the devices' capabilities, and `pick_gpu_variant` walks it under the load's `gpu_class_ceiling`.
- `cpu_class_compiled`, `gpu_class_compiled` and `gpu_vendor_compiled` read the `UFORM_TARGET_<CLASS>`, `UFORM_ARCH_CUDA_`, `UFORM_ARCH_ROCM_` and `UFORM_ARCH_METAL_` definitions `src/CMakeLists.txt` passes as 1 for every unit it compiled and 0 otherwise, so a ladder never asks for a table the build lacks.

## Waiters and Atomics

`waiter_for_cpu_class` and `atomic_ref_for_cpu_class` in `lib.hpp` are the one place a CPU class meets its synchronization primitives.
Each specialization is gated by the `FORKUNION_TARGET_<BIT>` verdict of ForkUnion's probe, so the class units and the dispatch unit name the same rungs, and a class whose bit is off takes the standard yield and the standard atomic reference.
`ram_tower_of` hands the class's atomic reference to the host tower, and the waits of `host_class_tables<class>` read a word through that reference between calls of the class's waiter, which is how the callers of every executor wait on an outcome, a claim or a handle's named calls.
The C layer itself is compiled at the baseline, so the outcome words it stores go through `fu::standard_atomic_ref`, which every class's waiter reads.

## Compilation Units

`src/CMakeLists.txt` splits these sources into units by the flags each compiles under, and [`cmake/README.md`](../cmake/README.md) lists the switches that add or drop them:

- `uform_host`: the verbs, `geometry.cpp`, the checkpoint reader, and the media planning and resize, joined by the host codecs outside WebAssembly, all compiled at the baseline.
- `uform_encoder_ram_variants`: the CPU class units, each compiled with the flags its `uform_cpu_class` row computes, its parent's plus those of every delta capability NumKong compiled, and present only when its parent is and some delta compiled.
- `uform_encoder_vram_nvidia_variants`, `uform_encoder_vram_amd_variants` and `uform_encoder_vram_apple_variants`: the GPU class units and the entries, which compile no device code of their own, since NumKong's libraries include every generation's kernels.
- `uform_encoder_nvidia` and `uform_encoder_amd`: the device-only bundles of UForm's own kernels, linked into a read-only section through an assembler stub and loaded by name, so nothing registers them with a GPU runtime.
- `vram_entries_apple.cpp` embeds the source of `vram_kernels_apple.metal` behind NumKong's `types.metal` instead, which each Apple GPU compiles at its first launch, so no Metal toolchain builds it.
- `uform::train`, `uform::loaders` and `uform::datasets`: the training engine, the mesh and the loaders, built with CUDA alone, with `uform_nvidia_train` serving the verbs of `train.h`.
