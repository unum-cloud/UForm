# Media Headers

`media/` decodes images, audio and video on the host, and plans how each item tiles into a batch.
Every residency plans through the same functions, so an item lands on the same grid whether a CPU or a GPU decodes it.

## Files

- `planning.hpp`: how many patches an item earns, how they factor, and what gets cropped.
- `image.hpp`: `probe_image`, `decode_image_rgba` and `decode_image`, over JPEG, PNG and WebP.
- `audio.hpp`: any container libav reads, decoded to one mono Float32 clip at the model's rate.
- `video.hpp`: `demux_video` and `decode_video_frames`, a container to its elementary stream and on to frames.

## Shared Planning

If loaders and inference tiled an image differently, a model would train on one grid and serve on another.
`planning.hpp` is pure integer arithmetic over an item's native extents and the batch geometry, with no decoding and no allocation.
The NVIDIA loaders, the host decoders and inference all call it.

## Host Decoding

JPEG decodes through libjpeg-turbo, PNG through libpng and WebP through libwebp, all to interleaved RGBA.
The center crop is then resized with a Lanczos-3 filter, the same filter and extent the NVIDIA path gets from NPP.
Audio has no GPU codec, so every residency decodes it here and uploads the waveform.
The spectral frontend is a learnable layer of the encoder, not a decode step.

## Video Ingest

`demux_video` serves every residency: the NVIDIA loader feeds its Annex-B bytes to NVDEC, while RAM and AMD executors decode the same stream in software with libavcodec.
Both paths convert BT.601 limited-range YCbCr to full-range RGB, whatever the stream signals.

## Limits

- __Fixed outputs:__ every clip fills its destination exactly, truncated when long and padded with silence when short.
- __3 image formats:__ JPEG, PNG and WebP.
- __Software video on the host:__ hardware decoding lives in [`loaders/`](../loaders/README.md).
