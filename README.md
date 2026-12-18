<h1 align="center">UForm</h1>
<h3 align="center">
Distributed Training &amp; Inference Engine<br/>
for Multi-Modal Perception
</h3>
<br/>

<p align="center">
<a href="https://discord.gg/4mxGrenbNt"><img height="25" src="https://github.com/unum-cloud/.github/raw/main/assets/discord.svg" alt="Discord"></a>
&nbsp;&nbsp;&nbsp;
<a href="https://www.linkedin.com/company/unum-cloud/"><img height="25" src="https://github.com/unum-cloud/.github/raw/main/assets/linkedin.svg" alt="LinkedIn"></a>
&nbsp;&nbsp;&nbsp;
<a href="https://twitter.com/unum_cloud"><img height="25" src="https://github.com/unum-cloud/.github/raw/main/assets/twitter.svg" alt="Twitter"></a>
&nbsp;&nbsp;&nbsp;
<a href="https://www.unum.cloud/blog"><img height="25" src="https://github.com/unum-cloud/.github/raw/main/assets/blog.svg" alt="Blog"></a>
&nbsp;&nbsp;&nbsp;
<a href="https://github.com/unum-cloud/UForm"><img height="25" src="https://github.com/unum-cloud/.github/raw/main/assets/github.svg" alt="GitHub"></a>
</p>

<p align="center">
Text • Images • Videos • Audio • Code • Graphs
<br/>
<a href="https://github.com/unum-cloud/UForm/blob/main/c/README.md">C</a> •
<a href="https://github.com/unum-cloud/UForm/blob/main/cpp/README.md">C++</a> •
<a href="https://github.com/unum-cloud/UForm/blob/main/python/README.md">Python</a> •
<a href="https://github.com/unum-cloud/UForm/blob/main/rust/README.md">Rust</a> •
<a href="https://github.com/unum-cloud/UForm/blob/main/javascript/README.md">JavaScript</a> •
<a href="https://github.com/unum-cloud/UForm/blob/main/swift/README.md">Swift</a> •
<a href="https://github.com/unum-cloud/UForm/blob/main/golang/README.md">Go</a> •
<a href="https://github.com/unum-cloud/UForm/blob/main/mojo/README.md">Mojo</a>
<br/>
<a href="https://www.unum.cloud/docs/uform">Documentation</a> •
<a href="https://www.unum.cloud/engines/uform">Overview</a>
<br/>
Linux • macOS • Windows
<br/>
x86 • Arm • RISC-V • POWER • WebAssembly • CUDA • ROCm • Metal
</p>

---

A contrastive encoder learns from the negatives in its batch, and that batch is bounded by how cheaply GPUs see each other's embeddings.
UForm 4 is a family of encoders trained from scratch on raw bytes of text, images, audio, video and code, mapping them all into __one shared space__.

This repository is the whole stack behind them, tuned for NVIDIA Hopper and Blackwell: custom CUDA kernels, a C++ trainer, and GPU-accelerated loaders and decoders.
Neither training nor inference depends on __PyTorch or JAX__, and the collectives run without NCCL or NVSHMEM.

- ✔ __Bandwidth Buys Quality:__ NVLink collectives grow the batch and its negatives.
- ✔ __GPU Data Path:__ bytes become batches on the GPU, decoded wherever codecs allow.
- ✔ __Lower Precision:__ BF16 training and E4M3 inference, picked by one load argument.
- ✔ __1 Uniform Encoder:__ every modality as raw bytes through the same blocks.
- ✔ __Non-Autoregressive:__ whole outputs in 1 pass, __orders of magnitude__ faster than token-by-token decoding.

## Quickstart

Every binding wraps one C library; the Python wheels install with `pip install uform`.
Encode two captions and a photo into one space, then pick the caption closest to the photo:

```python
import numpy as np
import uform

executor = uform.Executor.for_ram()  # the threads every receiver names
model = uform.Model.load_ram("model.safetensors")

captions = ["a cat on a mat", "a sunrise over the bay"]
texts = np.array(model.on(executor).text_encode(captions).embeddings)  # each call owns a fresh arena
with open("cat.png", "rb") as photo:
    image = np.array(model.on(executor).image_encode([photo.read()]).embeddings)[0]

cosines = texts @ image / (np.linalg.norm(texts, axis=1) * np.linalg.norm(image))
print(f"{captions[cosines.argmax()]!r} describes the photo best")
```

The same story opens every binding's page: [C](https://github.com/unum-cloud/UForm/blob/main/c/README.md#quickstart), [C++](https://github.com/unum-cloud/UForm/blob/main/cpp/README.md#quickstart), [Python](https://github.com/unum-cloud/UForm/blob/main/python/README.md#quickstart), [Rust](https://github.com/unum-cloud/UForm/blob/main/rust/README.md#quickstart), [JavaScript](https://github.com/unum-cloud/UForm/blob/main/javascript/README.md#quickstart), [Swift](https://github.com/unum-cloud/UForm/blob/main/swift/README.md#quickstart), [Go](https://github.com/unum-cloud/UForm/blob/main/golang/README.md#quickstart) and [Mojo](https://github.com/unum-cloud/UForm/blob/main/mojo/README.md#quickstart).

## Performance

These are guidance numbers for rough expectations, not percent-accurate measurements.
They come from [ScalingContrasts](https://github.com/ashvardanian/ScalingContrasts), the standalone study of the sharded loss behind UForm's contrastive batches, timing one SigLIP step against other implementations of the same work:

| SigLIP step on 16 GPUs in 2 boxes at 16,384 rows per GPU and 5 Matryoshka prefixes |          Step&nbsp;time | GPU&nbsp;memory |
| :--------------------------------------------------------------------------------- | ----------------------: | --------------: |
| ScalingContrasts                                                                   |                 77.7 ms |         3.02 GB |
| big_vision SigLIP                                                                  |             2.9× slower |        35× more |
| open_clip SigLIP, gather                                                           |             3.9× slower |        31× more |
| open_clip CLIP                                                                     | out&nbsp;of&nbsp;memory |               - |

> Measured on 2 boxes of 8× B300 SXM6 joined by 100 Gb/s RoCE v2 per GPU.

Inside a box, the same study's multimem all-reduce reaches 1.28× the bus bandwidth of NCCL's best, behind a 25.5 µs barrier.
UForm's own encoder throughput fills [`bench/README.md`](https://github.com/unum-cloud/UForm/blob/main/bench/README.md#results) as it is measured.

## Architecture

Every UForm 4 model has the same shape: bytes in, a stack of same-width blocks, one embedding out.
No tokenizer sits in front and nothing narrows in the middle, so text, images, audio & video pass through the same blocks.
Each block is RMSNorm, attention & a SwiGLU MLP, and M-RoPE positions bytes along 1, 2 or 3 axes.
An attention pool reads the embedding for retrieval, while the __reranker__ & __MLM__ heads read every byte.
Each head trains under its own objective, whose math lives in [`include/uform/train/README.md`](https://github.com/unum-cloud/UForm/blob/main/include/uform/train/README.md):

- __Embedder:__ the pooled embedding under a [Matryoshka](https://github.com/unum-cloud/UForm/blob/main/include/uform/train/README.md#matryoshka-embeddings) SigLIP loss, usable from its first 64 dimensions.
- __Reranker:__ one unit vector per byte, scored by [ColBERT-style MaxSim](https://github.com/unum-cloud/UForm/blob/main/include/uform/train/README.md#late-interaction) under a ranked sigmoid loss.
- __MLM:__ span-masked byte modeling on the per-byte output, the pretraining root of every tier.
- __Choices:__ the byte decoder, scoring each item's legal single-byte answers as calibrated probabilities.

Coding-rate and Lipschitz terms keep the pooled code high-rank, as [Spectral Regularization](https://github.com/unum-cloud/UForm/blob/main/include/uform/train/README.md#spectral-regularization) shows.

### Encoders Strike Back

Many "generative" tasks are not open-ended generation at all.
They are structured rewrites of a bounded input, at most a 4,096-byte window, that one forward pass can produce at encoder throughput rather than token-by-token decode speed.
Where the output is bounded and largely determined by the input, that pass stays competitive in accuracy while running 1 to 2 orders of magnitude faster.

Robotics is the sharpest case.
A control loop cannot wait on token-by-token decoding, while a non-autoregressive head emits a whole action chunk in one pass, at a fixed latency, small enough to run on the robot itself.
The same holds for redacting secrets and PII from messages before they are logged or indexed, folding log packets into one `{time}{source}{priority}{message}` schema, and bringing docstrings of many languages into one documentation form.
Media follow suit: de-identification masks faces and plates in images and video, and semantic segmentation labels every patch, a per-pixel schema-fill.
All of it rides on the backbone and scaffolding that already serve the embedders and rerankers, down to a page classifier that labels 4,096-byte process dumps by role for memory forensics.

### Tokenization-Free

There is no BPE, SentencePiece or WordPiece for text, no VQ tokenizer for images and video, and no neural codec for audio, whose spectral frontend is learned inside the encoder.
So there is no tokenizer drift across languages or versions, no out-of-vocabulary token and no vocabulary migration: a checkpoint is bytes in at deployment.
The byte-level lineage runs from [CANINE](https://arxiv.org/abs/2103.06874) and [ByT5](https://arxiv.org/abs/2105.13626) to [MEGABYTE](https://arxiv.org/abs/2305.07185) and Meta's [Byte Latent Transformer](https://arxiv.org/abs/2412.09871), which patch bytes by a fixed or entropy-driven rule.
In UForm, the learned byte embedding and the encoder are the tokenizer: attention clusters bytes into effective subwords with no fixed pooling rule, the instinct of [Charformer](https://arxiv.org/abs/2106.12672).
And because the pooled embedding is a small modality-agnostic latent, as [Perceiver IO](https://arxiv.org/abs/2107.14795) showed on bytes, pixels and audio, one backbone ingests every modality with no per-modality codec.

## Training Stack

UForm publishes the data mixtures and the code it trains with, and the trainer is GPU-accelerated end to end with neither PyTorch nor JAX underneath.

> 🚧 Training runs on NVIDIA GPUs alone, in builds with `UFORM_BUILD_TRAIN`, and its interfaces may still change.

### Mixed Precision

Training stores and computes in BFloat16, and accumulates and normalizes in Float32, with activation recomputation always on.
Inference runs its blocks in BFloat16 or in E4M3, fixed per model by the one `quantization` a load names, for pocket-sized weights and 2.5× faster Float8 products on Blackwell.
[`include/uform/encoder/README.md`](https://github.com/unum-cloud/UForm/blob/main/include/uform/encoder/README.md#mixed-precision) lists where each format lives.

### Data Loaders

Nothing leaves the GPU between fetch and forward where a codec allows it.
cuDF reads Parquet into device memory over GPUDirect Storage, nvJPEG and NVDEC decode images and video there, and host threads take only PNG, WebP, audio and container demux.
Every item becomes a segment packed onto shared rows and tagged by modality, so one encoder ingests them all, as [`src/loaders/README.md`](https://github.com/unum-cloud/UForm/blob/main/src/loaders/README.md) describes.

### NVLink Collectives

One host thread drives every GPU of a process, and the forward and backward regions of a step replay as CUDA graphs captured once.
Inside an NVLink domain the collectives are `multimem` PTX, where the NVSwitch itself sums every replica in one load, and across domains GPUs post InfiniBand writes from device code.
[`include/uform/utilities/README.md`](https://github.com/unum-cloud/UForm/blob/main/include/uform/utilities/README.md#nvlink-collectives) walks through both.

> 🚧 The multicast tier needs Hopper or Blackwell with NVLink multicast, and is validated against single-rank references at world sizes 2 and 4.

### Adafactor

UForm trains with a custom CUDA [Adafactor](https://arxiv.org/abs/1804.04235), magnitude-aware like AdamW at about half the optimizer state, under one learning rate for every tensor.
Lion's sign-only update drove the pooled embedding into rank collapse in ablation, and AdamW matched Adafactor's loss with less decorrelation, as [`include/uform/train/README.md`](https://github.com/unum-cloud/UForm/blob/main/include/uform/train/README.md#adafactor) details.

## Pretrained Models

All models share weights, not just structure, along two axes.
A larger tier warm-starts from the one below through a function-preserving Net2Net step doubling its width or depth, which [`uform_grow`](https://github.com/unum-cloud/UForm/blob/main/tools/README.md#checkpoint-growth) keeps only if it reproduces the source's embeddings.
Each scale then specializes: a reranker starts from the masked-pretraining Base, and an embedder from the reranker.
Checkpoints are Hugging Face [SafeTensors](https://github.com/safetensors/safetensors), each beside a `README.md` recording the commit, hardware, tier, recipe, datasets, warm-start source and command.

### Uniform Byte Models

Five tiers form a ladder in which each step doubles exactly one of width or depth.
A run names its tier with `--tier` and its data with `--mixture`, and the mixture picks the row width:

```bash
uform_base --tier small --mixture scripts/mixtures/text_contrastive.json --objective contrastive
```

| Tier   | Hidden&nbsp;width | Depth | Parameters | Peak&nbsp;learning&nbsp;rate | Token&nbsp;width |
| :----- | ----------------: | ----: | ---------: | ---------------------------: | ---------------: |
| tiny   |               512 |    12 |     \~51 M |                         5e-4 |              128 |
| small  |              1024 |    12 |    \~204 M |                         2e-4 |              128 |
| medium |              1024 |    24 |    \~405 M |                         2e-4 |              128 |
| large  |              2048 |    24 |    \~1.6 B |                         1e-4 |              128 |
| xl     |              2048 |    48 |    \~3.2 B |                         1e-4 |              128 |

Choose the tier that gives the best retrieval quality within the latency and memory budgets of the target hardware.
For small CPU models, the working set of weights and activations must fit the available cache or on-chip SRAM budget.
On datacenter GPUs, a wider model can use more of the Tensor Cores and finish in the same time as a narrower one.
[Comparing tiers](include/uform/train/README.md#comparing-tiers) describes how to test that tradeoff.

The pooled embedding trains the nested prefixes of 64, 128, 256, 512 and 1024 dimensions that fit the tier, plus its full width.
Every tier takes 4,096-byte rows in text-only runs and 1,024-token rows in any run with media, where an image or a 10.24 s audio clip fills half a row and a video clip a full one.
Parameters count the blocks, the byte embedding and the pooled-embedding head, without the frontends and reconstruction heads a mixture attaches, and `--learning-rate` overrides the tier's peak.
Every modality reaches the same backbone through a thin frontend, as the [Omni Model](https://github.com/unum-cloud/UForm/blob/main/include/uform/encoder/README.md#omni-model) section shows.

Every tier ships in 3 variants, each warm-started from the one before:

- __Base:__ span-masked byte modeling on the per-byte encoder output, the pretraining root.
- __Reranker:__ ColBERT-style hard MaxSim on the per-byte output, under the ranked sigmoid loss.
- __Embedder:__ the attention-pooled embedding under Matryoshka SigLIP.

The Base `i18n` mixture spans a superset of the 21 languages UForm 3 shipped, drawn from FineWeb-2's 42-language crawl and FineWiki's 29:

- __\~69% web text:__ multilingual FineWeb-2, English FineWeb and multilingual FineWiki.
- __\~18% scientific:__ peS2o full text.
- __\~9% community Q\&A:__ StackExchange and Hacker News.
- __\~4% code:__ CodeSearchNet, with StarCoder, CodeContests and ComPile-IR expanding the share.

Reranker and Embedder variants then fine-tune on retrieval and QA pairs, such as MS MARCO, AllNLI, Mr. TyDi, Natural Questions and HotpotQA, which [`scripts/data/README.md`](https://github.com/unum-cloud/UForm/blob/main/scripts/data/README.md) catalogs.
Retrieval benchmarks on COCO, MSR-VTT, Clotho and COCO-SM run in [EmbedEval](https://github.com/ashvardanian/EmbedEval), while `uform_eval` calibrates a checkpoint's choices, as [`tools/README.md`](https://github.com/unum-cloud/UForm/blob/main/tools/README.md#choice-calibration) describes.

## Differences & Limitations

UForm makes opinionated choices: bytes in, one encoder for every modality and a training stack written from scratch.

- __No tokenization:__ text enters as UTF-8 bytes and media as patches, tubes and waveform frames, so there is no vocabulary to extend.
- __No PyTorch or JAX:__ the models train and run on UForm's own C++ and CUDA, while checkpoints stay SafeTensors any reader opens.
- __Training on NVIDIA alone:__ inference runs on CPUs and on NVIDIA, AMD and Apple GPUs, while the trainer needs CUDA.

### Why No NCCL

The collectives must work inside a captured CUDA graph, and a captured `ncclAllReduce` instantiates fine but does nothing on replay.
Splitting the step around it puts a host sync back into every step, and NVSHMEM bootstraps one processing element per process, which a single-process trainer cannot use.
`multimem.*` is the NVLink primitive both libraries dispatch to anyway, so UForm calls it directly, as [`include/uform/utilities/README.md`](https://github.com/unum-cloud/UForm/blob/main/include/uform/utilities/README.md#why-not-nccl) shows with the replay that fails.

### Why No FlashAttention

[NumKong](https://github.com/ashvardanian/NumKong) already runs a [FlashAttention](https://arxiv.org/abs/2205.14135)-style ragged attention, forward and backward, on every GPU generation and on the CPU, summing each segment and head in a fixed order.
One kernel library behind the products and the attention keeps the external surface small across driver and architecture bumps, so cuDNN, xformers, FA3, ThunderKittens, CUTLASS and TransformerEngine stay out of the stack.

## Compatibility

The C ABI compiles as C11, and the engine and the C++ SDK need a C++23 compiler: GCC 15, Clang 22 with libstdc++ 15 or libc++ 22, Xcode 26 or VS 2026; CUDA code needs nvcc 13.5.
Building from source needs CMake 4.3, or 4.4 with CUDA, which `pip install cmake` provides where the system package is older.
Every binding, C, C++, Python, Rust, JavaScript, Swift, Go and Mojo, covers every verb: encoding text, images, video and audio into embeddings, states and token vectors, calibrated choices, RAM and VRAM models, the trainer and the mesh, and deferred calls.

Training runs only in a library built with `UFORM_BUILD_TRAIN`, which `uform_training_compiled()` reports.
The Python wheels and the JavaScript, Swift and Mojo packages build no CUDA, and the Rust crate's `cuda` feature builds no trainer, so their training constructors answer `unsupported`.

> 🚧 The browser build encodes text, decoded pixels and samples on the calling thread, and the verbs it refuses may change.

## Build Variants

UForm grows with the parts pulled in, and every part left out answers `uform_status_unsupported_k` rather than failing to link.
The host library, the header targets, the codecs, each GPU vendor's kernels, the trainer, and multiversioned or monoversioned CPU dispatch are all CMake switches.
[`cmake/README.md`](https://github.com/unum-cloud/UForm/blob/main/cmake/README.md) describes every one of them, with the presets that spell whole machines.

## Repository Layout

The C ABI, the templates behind it, the compiled units and each binding keep a top-level folder of their own:

```bash
uform/
├── c/                the C ABI in uform/*.h, shared by every binding, and its test
├── include/uform/    the templates and models of every component, one folder per namespace
│   ├── utilities/    vocabulary, devices, schedules, mesh, collectives, checkpoints
│   ├── encoder/      the encoder towers and kits, their geometry, entries, batches and tower kernels
│   ├── media/        image, video and audio decoding on the host
│   ├── loaders/      storage sessions, shard readers, and GPU image, video and audio decode
│   └── train/        the training engine: cells, losses, optimizer and trainer
├── src/              the instantiations, the dispatch and the per-class units behind the C ABI
│   ├── *.cpp         the verbs of each header: types, model, encode and train
│   ├── encoder/      one unit per CPU and GPU class, and each vendor's kernels
│   └── ...           the compiled bodies of the other include/uform/ folders
├── src_stub/         a stand-in answering the same verbs over the C++ standard library and ForkUnion
├── cmake/            the build switches, presets and toolchain files
├── tools/            the trainer, evaluation and growth binaries
├── bench/            the encoder and training-kernel benchmarks
├── test/             conformance suites, one file per cell, and the binding suites in python/
├── verification/     Promela models of the mesh protocols, checked with Spin
├── scripts/
│   ├── data/         dataset acquisition, repacking and mining
│   ├── mixtures/     the dataset mixtures a run trains on
│   └── slurm/        cluster runners for training, tests and acquisition
├── cpp/              the header-only C++ SDK over the C ABI
├── python/           the CPython extension over the C ABI
├── rust/             the Rust crate over the C ABI
├── javascript/       the Node-API addon and the WebAssembly module over the C ABI
├── swift/            the Swift package over the C ABI
├── golang/           the cgo package over the C ABI
├── mojo/             the Mojo package over the C ABI
└── docs/             the documentation site
```

Every binding is a thin layer over the C ABI in `c/uform/`: one module per header, one method per verb, and the same receivers, executors and arenas in each language.
Each links either the engine or the stand-in of `src_stub/`, which answers every verb with deterministic rows in seconds of build time, so the binding suites run without a checkpoint.
Conventions, hooks and the commit format are described in [`CONTRIBUTING.md`](https://github.com/unum-cloud/UForm/blob/main/CONTRIBUTING.md).

## Citation

If UForm helps your research or product, please cite it:

```bibtex
@software{Kim_UForm,
  author = {Kim, Mikhail and Orshulevich, Vladimir and Vardanian, Ash},
  title = {{UForm: Distributed Training \& Inference Engine for Multi-Modal Perception}},
  doi = {10.5281/zenodo.8204323},
  url = {https://github.com/unum-cloud/UForm},
  license = {Apache-2.0}
}
```

## License

Licensed under the Apache License, Version 2.0.
See `LICENSE` for details.
