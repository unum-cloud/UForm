# Loaders Headers

`loaders/` turns Parquet shards on disk into training batches in GPU memory, without bouncing the bytes through the host.
A loader is tied to a dataset, not to a GPU, so one loader feeds every GPU on every step.

## Files

- `direct_storage.hpp`: `gpu_direct_storage_session_t`, the one process-wide setup of cuDF's KvikIO layer.
- `dataset_shards.hpp`: `parquet_file_t`, `jsonl_file_t` and the zero-copy `column_view_t` over a decoded shard.
- `tokens_loader.cuh`: byte-level text batches.
- `image_loader.cuh`: images decoded into the batch's patch grid.
- `audio_loader.cuh`: audio clips decoded into waveform samples.
- `video_loader.cuh`: video clips decoded into the batch's tube grid.
- `paired_loader.cuh`: an anchor text with its positive and an optional hard negative, read from the same rows.
- `choices_loader.cuh`: a text state, the labels legal after it and each label's target probability.

## Dataset, Not GPU

Replicating shard metadata per GPU wastes memory and lets ranks drift apart.
`make` reads only each shard's Parquet footer, once per dataset, and every `fill` takes the caller's stream, rank and step.
The same loader then serves a different GPU on a different step with no state of its own to synchronize.

## Mixed Shards

A batch drawn from one shard inherits that shard's bias.
Each `fill` opens as many randomly chosen files as it takes to pool the rows it needs, from at least __2__ shards unless the dataset is one file.
Files are drawn with probability proportional to their row counts, and rows by a keyed bijection over the whole pool, so the draw is reproducible from the seed, step and rank.

## Direct Storage

Shards decode straight into device memory over GPU Direct Storage where the filesystem supports it, and over threaded POSIX reads where it does not.
The decoded cuDF columns are the tape: `column_view_t` views them in place, and no payload byte is copied out.

## Limits

- __NVIDIA only:__ the loaders need cuDF, KvikIO and the NVIDIA codecs, while RAM and AMD executors decode through [`media/`](../media/README.md).
- __Parquet and JSONL:__ no other shard format is read.
- __No Apache Arrow:__ cuDF's owned columns stand in for it.
