# Encoder Headers

The encoder towers that every residency runs and the trainer reproduces step for step, so a checkpoint embeds the same in RAM, in VRAM and under training.
This layer adds the towers, the kits they run on, the entries NumKong has no kernel for, and the training batch layout, over the vocabulary of [`utilities/`](../utilities/README.md).

## Files

Each header holds one part of a tower or its batch:

- `geometry.hpp`: the shape and numerics of one tower, read back from a checkpoint.
- `tower.hpp`: what every tower shares, the packed weights, the activations a call reserves and the forward recipe.
- `ram_tower.hpp`: the tower in host memory, every step split across a thread pool.
- `vram_tower.hpp`: the tower in one GPU's memory, every step queued once on a stream, for NVIDIA, AMD and Apple alike.
- `ram_kits.hpp`: NumKong's CPU products, attention and element-wise kernels per capability, and a ladder per family.
- `vram_kits.hpp`: the same per NVIDIA, AMD and Apple generation, each ladder ending at the vendor's generic kit.
- `entries.hpp`: the packed batch layout, the rotary angle grids and the E4M3 scaling constants.
- `tower_kernels.cuh`: the element-wise bodies of the entries, shared by training kernels and every vendor's inference kernels.
- `multimodal_batch.hpp`: training batches, one per GPU, whose allocator decides their residency.
- `multimodal_batch.cuh`: the NVIDIA residencies of a batch, the coordinate fill, and the mixer shuffling batches across GPUs.

## Mixed Precision

Training stores and computes in BFloat16, and accumulates and normalizes in Float32.
Weights and activations are BFloat16 throughout, the forward and backward products accumulate in Float32 on the tensor cores, and gradients accumulate in Float32 before the optimizer step.
The Adafactor moments, the attention outputs and log-sum-exps, the RMSNorm inverse variances, the coding-rate Gram and the sharded loss's partial gradients are Float32 too.
Matrices round each new weight into BFloat16 stochastically, so a step far below the BFloat16 spacing still moves the weight on average.
Norm scales keep a Float32 master with a BFloat16 mirror instead: initialized at 1.0, their updates fall below the BFloat16 spacing of about 7.8e-3 and would round to zero.

Activation recomputation is always on.
Each block keeps only its Float32 input, and its backward replays the forward from that input to refill one set of stashes every block shares.
Activation memory is one block's intermediates plus one residual stream per block, bought with one extra forward of every block but the top one.

Inference runs the blocks in BFloat16 or in E4M3, fixed per model by the one `quantization` a load names, never per layer:

| Quantization | Residual stream | Block products                                                         |
| :----------- | :-------------- | :--------------------------------------------------------------------- |
| `bf16`       | Float32         | BFloat16 operands from each norm, products added back in Float32       |
| `e4m3`       | BFloat16        | Activations quantized per token against per-tensor-scaled E4M3 weights |

Entries, the attention pool and the projection head stay BFloat16 in both.
`UFORM_ENCODER_DTYPES` lists the dtypes a build compiles, and [`cmake/README.md`](../../../cmake/README.md#library-contents) covers narrowing it.
Each load packs its weights for one CPU or GPU class, the hardware's own or one the caller caps, from Haswell to Diamond Rapids on x86, Graviton 2 to Vera on Arm, POWER10, C930 on RISC-V, Ampere to Blackwell, CDNA3 to CDNA5 and Apple7 to Apple10.

## Omni Model

Every modality reaches the same blocks through a thin frontend, and the backbone stays identical: the same blocks at the same width, the same M-RoPE and the same attention pool.

| Modality | Input               | Frontend                                              | M-RoPE axes |
| :------- | :------------------ | :---------------------------------------------------- | ----------: |
| Text     | Raw UTF-8 bytes     | A byte-gather embedding, no tokenizer                 |           1 |
| Images   | 16×16 pixel patches | A patch projection to the encoder's width             |           2 |
| Video    | 16×16×2 tubes       | A tube projection, absolute time on its own axis      |           3 |
| Audio    | Raw waveform frames | A frame projection that learns its spectral transform |           1 |

Absolute time on the temporal axis lets clips sampled at any frame rate share one coordinate frame, and the audio frontend learns its spectral transform end to end rather than baking a fixed mel filterbank.
Image, video and audio pairs with text land in one pooled space, which is where cross-modal transfer between media comes from.

## Kits & Ladders

A tower names no class and no capability: the class unit instantiating it hands it its kits and its atomic reference.
A kit names NumKong's per-capability kernels directly, never a dispatcher, so a class unit compiles each call once for its class, and `capability_k` is the union of every bit the kit calls.
A ladder lists a family's kits newest first, admitting a kit only on a mask holding all its bits, and a kit this build's NumKong left out keeps its name with `compiled_k` false, so every ladder stays one list.
[`src/README.md`](../../../src/README.md#classes-and-ladders) shows how the dispatch picks a rung.

## Limits

The layer refuses these cases by design:

- Training towers run on NVIDIA alone, while the inference towers run on every CPU class and on NVIDIA, AMD and Apple GPUs.
- The E4M3 tower runs forward only, made from a trained BFloat16 tower by quantizing its weights.
- A media modality whose patch side or chunk is zero in the checkpoint is absent, and so is its projection.
