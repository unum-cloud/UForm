# UForm Benchmarks

Two binaries time UForm on the machine they run on, for anyone reproducing its numbers.
Each prints the version, the capabilities and its settings, then one row per benchmark with the median call in milliseconds, the rate, and the timed calls.

## The Suite

`uform_bench_encoder` loads one checkpoint through the C interface and times blocking calls over synthetic texts that fill the model's context:

- `encode/batch_1` and `encode/batch_64`: text encoding to pooled embeddings, in tokens per second.
- `choose/batch_1` and `choose/batch_64`: scoring 4 choices per item, in items per second, for checkpoints carrying the byte decoder.

`uform_bench_core` times the core training kernels on the first GPU at depth 6 and hidden width 384, in windows of back-to-back launches between two CUDA events:

- `tower/forward_backward`: a text-only tower forward to the pooled vertices and its backward.
- `contrastive/loss`: the rank-local contrastive loss and its forces over self-edges.
- `contrastive/tokens`: the late-interaction loss and its forces, 256 queries of 64 tokens against 256 documents of 1,024 tokens at width 128.

The contrastive loss at cluster scale, against other implementations, is measured by [ScalingContrasts](https://github.com/ashvardanian/ScalingContrasts).

## Running

The benchmarks build with `-D UFORM_BUILD_BENCH=ON`, beside the C library, and the `profile` preset adds the symbols `perf` needs:

```sh
cmake --preset cuda -D UFORM_BUILD_BENCH=ON
cmake --build build_cuda --target uform_bench_encoder uform_bench_core
build_cuda/uform_bench_encoder --checkpoint model.safetensors
build_cuda/uform_bench_encoder --checkpoint model.safetensors --cpu-class-ceiling intel-haswell --precision e4m3
build_cuda/uform_bench_encoder --checkpoint model.safetensors --residency vram --gpu-class-ceiling nvidia-hopper
```

`uform_bench_encoder` builds on every tree, the CPU-only `library` preset included, while `uform_bench_core` needs `-D UFORM_BUILD_TRAIN=ON`.

## Results

These are guidance numbers for rough expectations, not percent-accurate measurements, and each row comes from `uform_bench_encoder` as written above.

| Tokens per second of `encode/batch_64` on full contexts | RAM&nbsp;BF16 | RAM&nbsp;E4M3 | GPU&nbsp;BF16 | GPU&nbsp;E4M3 |
| :------------------------------------------------------ | ------------: | ------------: | ------------: | ------------: |
| Tiny                                                    |             - |             - |             - |             - |
| Small                                                   |             - |             - |             - |             - |
| Medium                                                  |             - |             - |             - |             - |
| Large                                                   |             - |             - |             - |             - |
| XL                                                      |             - |             - |             - |             - |

> The rows stay dashes until measured, and the hardware is named here once they are.

## Knobs

The encoder benchmark takes its checkpoint and dispatch from flags:

- `--checkpoint`: the `.safetensors` file to load, required.
- `--residency`: `ram` encodes on host threads and `vram` on the first GPU, `ram` by default.
- `--cpu-class-ceiling`: the newest CPU class to dispatch as, like `serial` or `intel-sapphire`, capped by what the machine runs, no ceiling by default.
- `--gpu-class-ceiling`: the newest GPU class to dispatch as, like `nvidia-ampere`, capped by what the device loads, no ceiling by default.
- `--precision`: the weights' quantization, `bf16` or `e4m3`, `bf16` by default.

Both binaries read the same environment variables:

- `UFORM_FILTER`: the benchmarks to run by name, as an ECMAScript regex.
- `UFORM_SEED`: the seed of the synthetic inputs, an unsigned integer or `random`, 42 by default.
- `UFORM_WARMUP`: the untimed run per benchmark, like `200ms` or `1s`, `1s` by default.
- `UFORM_TIME_LIMIT`: the timed run per benchmark, like `200ms` or `10s`, `10s` by default.

```sh
UFORM_FILTER=choose UFORM_TIME_LIMIT=2s build_cuda/uform_bench_encoder --checkpoint model.safetensors
```
