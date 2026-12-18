/**
 *  @file include/uform/media/video.hpp
 *  @author Ash Vardanian
 *  @date July 5, 2026
 *  @brief Host video ingest: demux a container to its elementary stream, and decode it in software
 *      into a segment's tube cells.
 *
 *  @ref unum::uform::media::demux_video serves every residency: the NVIDIA loader feeds its Annex-B
 *  bytes to NVDEC, while the RAM and AMD executors hand the same @ref unum::uform::media::demuxed_t
 *  to @ref unum::uform::media::decode_video_frames , a libavcodec decode that scales each kept
 *  frame to the planned grid with libswscale.
 *
 *  Both paths convert BT.601 limited-range YCbCr to full-range RGB, whatever the stream signals.
 *  They differ in the details: NVDEC's scaler resizes NV12 and the conversion kernel reads one
 *  chroma sample per 2×2 block, while libswscale scales bilinearly from the decoder's own
 *  format, interpolates chroma, and rounds in fixed point, so pixels agree to within a few
 *  levels rather than exactly.
 */
#pragma once

#include <span> // `std::span`

#include "uform/encoder/multimodal_batch.hpp" // `video_batch_shape_t`
#include "uform/utilities/types.hpp"          // `expected`, `status_t`, the scalar aliases, `st::basic_vector`
#include "uform/media/planning.hpp"           // `image_extent_t`, `video_grid_t`

namespace unum::uform::media {

using util::b8_t;
using util::bytes_view_t;
using util::expected;
using util::expected_t;
using util::pixel_t;
using util::status_code_t;
using util::status_t;
using util::u8_t;

/** The channels every decoded video pixel has — interleaved RGB. */
inline constexpr u32_t video_channels_k = 3u;

/** A segment's tube cells
 *  @b [temporal_groups,patch_rows·patch_columns,tube_frames,patch_side,patch_side,3] , which sit
 *  contiguously in a batch row in exactly this order. */
using pixel_tubes_span_t = nk::tensor_span<pixel_t, 6>;

/** The elementary-stream codecs a container can hold; contiguous from @c h264_k so a cast indexes
 *  a per-codec table. */
enum class video_codec_t : u8_t { h264_k = 0, h265_k, vp9_k, av1_k, mpeg2_k, mpeg4_k, vc1_k };

/** Count of @ref video_codec_t enumerators. */
inline constexpr std::size_t video_codec_count_k = 7;

/** One demuxed clip: its elementary stream, where each packet starts in it, its codec, and its
 *  native extent and frame count. H.264 and H.265 arrive as Annex-B, MPEG-4 Part 2 with its VOL
 *  header ahead of each keyframe, and the others with packets as the container stored them. */
struct demuxed_t {

    /** The elementary stream, every packet back to back. */
    st::basic_vector<b8_t> annex_b {};

    /** @b [packets+1] packet boundaries into @ref annex_b ; a raw Annex-B input is one packet. */
    st::basic_vector<u64_t> packet_offsets {};

    /** @b [packets] each packet's position in display order, ranked by its presentation stamp;
     *  empty when a stamp is missing or repeated, as in a raw Annex-B input. */
    st::basic_vector<u32_t> display_order {};

    /** The elementary-stream codec. */
    video_codec_t codec = video_codec_t::h264_k;

    /** The native frame extent, zero when the input had none. */
    image_extent_t extent {};

    /** The native frame count, indexed or estimated from the duration, zero when unknown. */
    u32_t frames = 0;
};

/**
 *  @brief Demux one container's bytes in memory, through a custom AVIO context, into its video
 *      stream's packets, passing H.264 and H.265 through the @c *_mp4toannexb bitstream filters.
 *
 *  A raw Annex-B input passes through as one packet with its codec sniffed from the
 *  first NAL header.
 *
 *  @param[in] container The clip's container or raw elementary-stream bytes.
 *
 *  @par Statuses:
 *  - @c status_code_t::invalid_argument_k No video stream, an unsupported codec, or a stream that
 *    yielded no bytes.
 */
[[nodiscard]] expected<demuxed_t> demux_video(bytes_view_t container) noexcept;

/**
 *  @brief Decode @p clip in software and scatter its sampled frames into a segment's tube cells.
 *
 *  Compact frame @c tg · tube_frames+t is the displayed frame @ref video_sampled_frame picks, as
 *  the NVIDIA loader samples, and becomes tube frame @c t of temporal group @c tg , scaled to
 *  @c (patch_columns · P,patch_rows · P) and converted to RGB. Frames a short clip lacks stay zero.
 *
 *  @param[in] clip The demuxed clip.
 *  @param[in] grid The segment's factorization, from @ref unum::uform::media::video_tube_grid .
 *  @param[in] shape The video modality's geometry: patch side, tube depth and frame stride.
 *  @param[out] out The segment's cells, shaped as @ref unum::uform::media::pixel_tubes_span_t says.
 *
 *  @par Statuses:
 *  - @c status_code_t::unsupported_k @p out disagrees with @p grid and @p shape .
 *  - @c status_code_t::invalid_argument_k The stream does not decode, or decodes no frame.
 */
[[nodiscard]] expected_t decode_video_frames(demuxed_t const& clip, video_grid_t grid, video_batch_shape_t const& shape,
                                             pixel_tubes_span_t out) noexcept;

} // namespace unum::uform::media
