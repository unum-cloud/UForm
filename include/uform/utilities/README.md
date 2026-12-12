# Utilities Headers

The bottom layer every other folder builds on: statuses and spans, host and device executors, allocators, captured schedules, the multi-level GPU mesh and its collectives.
Nothing here includes another UForm folder, so the mesh and its collectives lift out of UForm whole.

## Files

Each header holds one piece of vocabulary or transport:

- `types.hpp`: statuses, `expected`, the scalar and tensor aliases, byte spans and tapes, and the keyed hasher.
- `array.hpp`: fixed-capacity arrays with inline storage, for tables of one entry per GPU.
- `blocking_files.hpp`: files read and written at absolute offsets, whole-file mappings, and files replaced durably.
- `safetensors_format.hpp`: reading and writing SafeTensors checkpoints through NumKong views.
- `ram_device.hpp`: host memory domains and `for_n` over ForkUnion's `fu_pool_t`, on the calling thread when the pool is empty.
- `vram_device.hpp`: the vendor-neutral GPU residency, listing NVIDIA, AMD and Apple devices behind one executor.
- `vram_nvidia_device.hpp`, `vram_amd_device.hpp` and `vram_apple_device.hpp`: each vendor's runtime, opened at first use.
- `vram_nvidia_memory.hpp`: the single-GPU bump arena and stream-ordered allocator of training.
- `vram_nvidia_schedule.cuh`: the executor's streams and graphs captured once and replayed.
- `mesh.hpp`: the nested domain sizes, this rank's coordinate, and the world bootstrap.
- `multimem_collectives.cuh`: the reduce-scatter and barrier inside one NVLink domain.
- `infiniband_collectives.cuh`: the all-gather and all-reduce across NVLink domains, posted from device code.

## Per-GPU Tables

`stack_array` keeps up to a compile-time count of elements inline, never relocating one once constructed, which is how every composition root owns one object per GPU:

```cpp
#include <cstddef> // `std::size_t`

#include "uform/utilities/array.hpp" // `stack_array`

namespace util = unum::uform::utilities;

/** One record per device, constructed in place and never moved while the table lives. */
struct device_entry_t {
    int ordinal = -1;
    std::size_t free_bytes = 0;
};

int main() {
    util::stack_array<device_entry_t, 8> entries;
    for (int ordinal = 0; ordinal != 3; ++ordinal)
        if (entries.push_back({ordinal, 0}).failed()) return 1; // past 8 elements, `out_of_memory_k`
    return entries.size() == 3 && entries.capacity() == 8 ? 0 : 1;
}
```

Every fallible operation answers a `[[nodiscard]]` status, copies are deleted, and moves are `noexcept`, while growable arrays are SmashTable's `st::basic_vector`.

## Vendor Runtimes

The inference library never links `libcuda`, `libamdhip64` or Metal.
Each vendor's header spells the types, constants and prototypes it calls, copied from the runtime's stable ABI, and resolves them into one table from a library opened at first use, so any host compiler builds the launches and a machine without the runtime lists no devices of that vendor:

```cpp
util::cuda_api_t const cuda = util::cuda_api_t::load(); // opens the driver, resolving every entry
if (!cuda) return 0;                                    // no driver: the empty table, so no NVIDIA devices
```

NVIDIA devices list first, then AMD, then Apple, and a device's position in that listing is the ordinal every executor names it by.
The regions marked Shared VRAM are text every sibling engine carries word for word, which `selftest --siblings` compares.

## NVLink Collectives

A training step runs on one stream per GPU, all driven from one host thread: an eager preamble fills the batch, a captured forward region and a captured backward region replay as CUDA graphs, and the collectives and the optimizer run between them.
Every collective is a capture-safe kernel: it allocates nothing, reads no host value, and keeps monotonic round counters that never reset, so a replay needs no host write.

Inside one NVLink domain, every member's Float32 replica lives in one symmetric virtual range, each slice resident on its member's device, so a peer's address is arithmetic, never a table.
The slices bind into one multicast object, and a reduce-scatter is one `multimem.ld_reduce.add.f32` per element, the NVSwitch summing every replica in a single load with no fold order to fix.
A barrier is one `multimem.red.release.add.u32` on every replica's arrival counter, after which each member acquire-spins on its own copy until the round's target lands.
Peers read each other's embeddings over NVLink peer mappings.
Without multicast, before Hopper or on a box with the fabric disabled, the same domain runs a peer-read tier that walks the members in one fixed order, bit-identical across ranks.

Across NVLink domains, `infiniband_reach_t` runs a recursive-doubling schedule of `ceil(log2 D)` rounds over `D` domains, each round a GPUDirect Async write posted from device code into the partner's memory.
The all-gather lands the remote embeddings domain-major, and the all-reduce folds each partner's shard with one round-to-nearest-even add per element, so every domain associates identically, bit for bit.
A 4-byte flag on the same queue pair follows each payload, and in-order delivery makes its arrival proof that the payload landed.
[`verification/`](../../../verification/README.md) model-checks the barriers, the window reuse and the doubling rounds.

## Why Not NCCL?

The collectives were written to sit inside a captured graph, which NCCL is only partially safe for: a captured `ncclAllReduce` instantiates fine but does nothing on replay.

```cpp
cudaStreamBeginCapture(stream);
forward_backward(...);
ncclAllReduce(grad, grad, n, ncclBfloat16, ncclSum, comm, stream);
cudaGraphLaunch(exec, stream);   // replays, but grad is never reduced
```

The standard workaround splits the step so the reduce runs from the host between sub-graphs, which puts a host sync back into every step; it gave intermittent NaNs and stalled the multi-collective path of the sharded loss.
NVSHMEM replays correctly but bootstraps one processing element per process, so `nvshmem_n_pes()` answers 1 in a single-process trainer, and adopting it means re-architecting under MPI or `torchrun`.
`multimem.*` is the NVLink primitive both libraries dispatch to internally anyway, capture-safe and single-process, so UForm calls it directly.

## Limits

The layer refuses these cases by design:

- The collectives run on NVIDIA alone, and the multicast tier needs Hopper or newer with NVLink multicast.
- A domain refuses to form unless every local pair of members reaches each other over peer-to-peer.
- Every rank issues its barriers in one order across consumers, and a misordered barrier traps once it outwaits the domain's timeout.
- The InfiniBand transport expects one LID-routed subnet, and a domain spanning processes on a box without fabric handles cannot export its slices yet.
