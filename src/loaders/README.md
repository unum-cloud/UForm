# Hot-Path Loaders

The bodies of the loaders `include/uform/loaders/` declares, which move training data from storage into every GPU's batch, for contributors working on the data path.
For IO-heavy modalities like images and video, this path is worth as much optimization as the forward and backward passes, so nothing leaves the GPU between fetch and forward where a codec allows it.

## Files

Each modality and pairing has one unit, beside the storage and shard readers they share:

- `direct_storage.cpp`: the one process-wide storage session, configuring cuDF's KvikIO layer.
- `dataset_shards.cpp`: the Parquet and JSONL shard readers.
- `tokens_loader.cu`: byte-tokenizing, packing and span-masking texts on the GPU.
- `image_loader.cu`: decoding, cropping, resizing and patchifying images.
- `video_loader.cu`: the multi-engine NVDEC decoder and tube extraction.
- `audio_loader.cu`: the libav decoder session on a ForkUnion pool and waveform framing.
- `paired_loader.cu`: an anchor text and its positive, with an optional hard negative, each pair one bag.
- `choices_loader.cu`: a text state, the single-byte labels legal after it, and their target probabilities.

## Constraints

A few rules shape every loader:

- __Reproducible:__ shuffling and batch composition are part of training, keyed by the seed, so caching and pre-shuffling are avoided.
- __On the GPU:__ loading, decoding and shuffling run on GPUs wherever they can, since moving data from CPU to GPU can cost more than the task itself.
- __Mixed shards:__ one shard may hold uniform data, such as one language or one length, so each loader reads 2 or more shards and samples a batch from their mixture.
- __Sized per fill:__ shards differ wildly, 20 GB beside 100 MB, so per-file structures are allocated for one fill and reclaimed once its batches are packed, rather than reserved for the worst shard.
- __Several batches per fill:__ opening shards and allocating cost something, so a fill packs several batches that later steps peel off.

The loaders stay compatible with [`include/uform/encoder/`](../../include/uform/encoder/README.md): the towers pack short and long texts into segments of shared rows, keep media at their own aspect ratios through positional encoding, and the mixer shuffles rows across the whole mesh, so diversity comes from scaling out.

## Modalities

Parquet corpora are read into device memory by cuDF over GPUDirect Storage as Apache Arrow columns, so text takes no host-device copy in the loop.
Every item, a caption, an image or a clip, becomes a variable-width segment on one shared grid of rows and columns, tagged by modality:

- __Text:__ byte-tokenized, bucket-stratified, packed and span-masked in CUDA; paired sentences average a few hundred bytes, so packing many into one 4 KB row keeps the batch dense.
- __Images:__ JPEG decoded on the GPU by nvJPEG, PNG and WebP on host threads, into 4-channel RGBA with alpha 255 where the codec has none, then cropped and resized by one NPP batch, patchified in 2D and masked.
- __Video:__ decoded by NVDEC from NV12 to planar RGB, then extracted into 3D tubes and tube-masked.
- __Audio:__ decoded from WAV, FLAC, MP3 or Opus by a pool of libavcodec workers, then chunked into raw waveform frames on the GPU, since the spectral frontend is a learned layer of the encoder.

The binary-column path sustains 2–3 GB/s of media bytes at about 5 ms per batch, ahead of what a training step consumes, so the prefetcher rarely stalls.
NVIDIA's own libraries do the decode and I/O: [nvJPEG](https://developer.nvidia.com/nvjpeg), [NPP](https://developer.nvidia.com/npp), [NVDEC](https://developer.nvidia.com/video-codec-sdk), [cuFile](https://developer.nvidia.com/gpudirect-storage) with a buffered fallback off GDS-capable mounts, and [cuDF](https://github.com/rapidsai/cudf) on explicit per-loader streams.

## Batch Assembly

Every step, each GPU trains on a batch that went through the same five stages, and every rule below names the code that enforces it.

```
read     each GPU draws one dataset and reads its row groups from ≥2 shards
  │
decode   JPEG and video on that GPU; PNG, WebP, audio and container demux on a host pool
  │
pack     batches_per_fill batches of rows × columns, cut into segments and bags
  │
mix      every step, bags shuffle across all GPUs over multimem and InfiniBand
  │
train    relations → encoder → loss
```

Within a fill each GPU holds batches of one dataset, and only the mix spreads every dataset across every GPU:

```
loaded   GPU 0 ▣▣▣▣   GPU 1 ▤▤▤▤   GPU 2 ▥▥▥▥   GPU 3 ▦▦▦▦     one dataset per GPU
mixed    GPU 0 ▣▤▥▦   GPU 1 ▦▣▤▥   GPU 2 ▥▦▣▤   GPU 3 ▤▥▦▣     every dataset on every GPU
```

- __One dataset per GPU per fill.__
  A fill packs all its batches from one entry, so a read is paid once per period, and mixing across datasets is the mixer's job, never the fill's.
  `dataset_source_t::fill` in `src/train/datasets.cu` enforces it.
- __Staggered refills.__
  Each GPU refills on its own phase of the period, so a step pays for a share of the reads and the world's datasets rotate a few at a time.
  `dataset_source_t::phases_` holds the phases.
- __Diversity from the world.__
  The mixer routes every bag to any GPU of the colocated domain, so a post-mix batch holds segments from as many datasets as there are GPUs.
  `multimodal_batch_mixer_t` in `src/encoder/multimodal_batch.cu` routes them.
- __Capacity is latched, content varies.__
  Rows, segments and bags are fixed capacities of the batch, while how many items fill them is content.
  Whatever cannot fit drops whole and loudly, never split: a bag that cannot land on its destination drops in the mixer.
- __Segments share rows.__
  A segment never crosses a row, and several share one row back to back, so short texts and small images pack many per row.
- __Anchors trail.__
  The loader and the mixer both lay every other role out first and the anchors after them, so short captions pack together instead of each stranding a row beside full-row media.
  `route_destination_` in `src/encoder/multimodal_batch.cu` lands each bag as one run per band.
- __The post-mix batch sets the budgets.__
  The model trains on what the mixer delivers, so every capacity must hold at the destination, not only where a fill packed it.
- __Keyed and reproducible.__
  Every draw and the bijection are keyed by the seed, the step and the world coordinate, so the same seed replays the same run.
  A resume refills every GPU at its first step, so it replays its own continuation, not the uninterrupted run.
- __One driving thread.__
  The calling thread drives every GPU, so overlap comes from queuing GPU work first and reading while it runs.
  Only the host-bound decodes, PNG, WebP, audio and container demux, fan out over the ForkUnion pool `dataset_source_t` spawns once per run.
- __Freed per fill.__
  A fill's reservoir and decode scratch are allocated for that fill and freed when it ends, while tables a fill reuses across its batches are allocated once per fill.
