/**
 *  @file src/media/video.cpp
 *  @author Ash Vardanian
 *  @date July 5, 2026
 *  @brief Host video ingest — see the header for the contract.
 *
 *  Every libav handle is checked and folded into @ref expected , so no libav failure leaves this
 *  file any other way.
 */
#include <algorithm> // `std::copy`, `std::fill`, `std::sort`

extern "C" {
#include <libavcodec/avcodec.h>   // vendor-boundary: `avcodec_*`, `av_parser_*`, `AVPacket`, `AVFrame`
#include <libavcodec/bsf.h>       // vendor-boundary: `AVBSFContext`, `av_bsf_*`
#include <libavformat/avformat.h> // vendor-boundary: `AVFormatContext`, `av_read_frame`
#include <libavutil/mem.h>        // vendor-boundary: `av_malloc`, `av_free`
#include <libswscale/swscale.h>   // vendor-boundary: `sws_*`, `SwsContext`
}

#include "uform/utilities/blocking_files.hpp" // `shared_library_t` — FFmpeg opened at first use
#include "uform/media/video.hpp"

static_assert(LIBAVFORMAT_VERSION_MAJOR == 62 && LIBAVCODEC_VERSION_MAJOR == 62 && LIBAVUTIL_VERSION_MAJOR == 60 &&
                  LIBSWSCALE_VERSION_MAJOR == 9,
              "The struct layouts read here and the sonames opened are FFmpeg 8's");

namespace um = unum::uform::media;
namespace util = unum::uform::utilities;
using namespace um;
using util::bytes_view_t;
using util::i64_t;
using util::shared_library_t;

/** FFmpeg 8's libraries, at the majors whose headers the build fetches. */
struct video_libraries_t {
    util::library_names_t format {"libavformat.so.62", "libavformat.62.dylib", "avformat-62.dll",
                                  "ffmpeg@8"}; // vendor-boundary
    util::library_names_t codec {"libavcodec.so.62", "libavcodec.62.dylib", "avcodec-62.dll",
                                 "ffmpeg@8"}; // vendor-boundary
    util::library_names_t utility {"libavutil.so.60", "libavutil.60.dylib", "avutil-60.dll",
                                   "ffmpeg@8"}; // vendor-boundary
    util::library_names_t scale {"libswscale.so.9", "libswscale.9.dylib", "swscale-9.dll",
                                 "ffmpeg@8"}; // vendor-boundary
};
static constexpr video_libraries_t video_libraries_k {};

/** FFmpeg 8's entries this file calls, resolved from the system's libraries at first use; empty
 *  where any of them is absent. */
struct video_libav_t {
    AVFormatContext* (*avformat_alloc_context)() = nullptr;
    int (*avformat_open_input)(AVFormatContext**, char const*, AVInputFormat const*, AVDictionary**) = nullptr;
    int (*avformat_find_stream_info)(AVFormatContext*, AVDictionary**) = nullptr;
    void (*avformat_close_input)(AVFormatContext**) = nullptr;
    int (*av_read_frame)(AVFormatContext*, AVPacket*) = nullptr;
    AVIOContext* (*avio_alloc_context)(unsigned char*, int, int, void*, int (*)(void*, u8_t*, int),
                                       int (*)(void*, u8_t const*, int), i64_t (*)(void*, i64_t, int)) = nullptr;
    void (*avio_context_free)(AVIOContext**) = nullptr;
    AVCodec const* (*avcodec_find_decoder)(AVCodecID) = nullptr;
    AVCodecContext* (*avcodec_alloc_context3)(AVCodec const*) = nullptr;
    void (*avcodec_free_context)(AVCodecContext**) = nullptr;
    int (*avcodec_open2)(AVCodecContext*, AVCodec const*, AVDictionary**) = nullptr;
    int (*avcodec_parameters_copy)(AVCodecParameters*, AVCodecParameters const*) = nullptr;
    int (*avcodec_send_packet)(AVCodecContext*, AVPacket const*) = nullptr;
    int (*avcodec_receive_frame)(AVCodecContext*, AVFrame*) = nullptr;
    AVPacket* (*av_packet_alloc)() = nullptr;
    void (*av_packet_free)(AVPacket**) = nullptr;
    void (*av_packet_unref)(AVPacket*) = nullptr;
    AVCodecParserContext* (*av_parser_init)(int) = nullptr;
    int (*av_parser_parse2)(AVCodecParserContext*, AVCodecContext*, u8_t**, int*, u8_t const*, int, i64_t, i64_t,
                            i64_t) = nullptr;
    void (*av_parser_close)(AVCodecParserContext*) = nullptr;
    AVBitStreamFilter const* (*av_bsf_get_by_name)(char const*) = nullptr;
    int (*av_bsf_alloc)(AVBitStreamFilter const*, AVBSFContext**) = nullptr;
    int (*av_bsf_init)(AVBSFContext*) = nullptr;
    int (*av_bsf_send_packet)(AVBSFContext*, AVPacket*) = nullptr;
    int (*av_bsf_receive_packet)(AVBSFContext*, AVPacket*) = nullptr;
    void (*av_bsf_free)(AVBSFContext**) = nullptr;
    void* (*av_malloc)(std::size_t) = nullptr;
    void (*av_free)(void*) = nullptr;
    void (*av_freep)(void*) = nullptr;
    AVFrame* (*av_frame_alloc)() = nullptr;
    void (*av_frame_free)(AVFrame**) = nullptr;
    void (*av_frame_unref)(AVFrame*) = nullptr;
    SwsContext* (*sws_getCachedContext)(SwsContext*, int, int, AVPixelFormat, int, int, AVPixelFormat, int, SwsFilter*,
                                        SwsFilter*, double const*) = nullptr;
    int const* (*sws_getCoefficients)(int) = nullptr;
    int (*sws_setColorspaceDetails)(SwsContext*, int const*, int, int const*, int, int, int, int) = nullptr;
    int (*sws_scale)(SwsContext*, u8_t const* const*, int const*, int, int, u8_t* const*, int const*) = nullptr;
    void (*sws_freeContext)(SwsContext*) = nullptr;

    explicit operator bool() const noexcept { return sws_freeContext != nullptr; }

    static video_libav_t load() noexcept {
        shared_library_t const format = shared_library_t::open(video_libraries_k.format);
        shared_library_t const codec = shared_library_t::open(video_libraries_k.codec);
        shared_library_t const utility = shared_library_t::open(video_libraries_k.utility);
        shared_library_t const scale = shared_library_t::open(video_libraries_k.scale);
        video_libav_t api;
        bool const resolved = format.resolve("avformat_alloc_context", api.avformat_alloc_context) &&
                              format.resolve("avformat_open_input", api.avformat_open_input) &&
                              format.resolve("avformat_find_stream_info", api.avformat_find_stream_info) &&
                              format.resolve("avformat_close_input", api.avformat_close_input) &&
                              format.resolve("av_read_frame", api.av_read_frame) &&
                              format.resolve("avio_alloc_context", api.avio_alloc_context) &&
                              format.resolve("avio_context_free", api.avio_context_free) &&
                              codec.resolve("avcodec_find_decoder", api.avcodec_find_decoder) &&
                              codec.resolve("avcodec_alloc_context3", api.avcodec_alloc_context3) &&
                              codec.resolve("avcodec_free_context", api.avcodec_free_context) &&
                              codec.resolve("avcodec_open2", api.avcodec_open2) &&
                              codec.resolve("avcodec_parameters_copy", api.avcodec_parameters_copy) &&
                              codec.resolve("avcodec_send_packet", api.avcodec_send_packet) &&
                              codec.resolve("avcodec_receive_frame", api.avcodec_receive_frame) &&
                              codec.resolve("av_packet_alloc", api.av_packet_alloc) &&
                              codec.resolve("av_packet_free", api.av_packet_free) &&
                              codec.resolve("av_packet_unref", api.av_packet_unref) &&
                              codec.resolve("av_parser_init", api.av_parser_init) &&
                              codec.resolve("av_parser_parse2", api.av_parser_parse2) &&
                              codec.resolve("av_parser_close", api.av_parser_close) &&
                              codec.resolve("av_bsf_get_by_name", api.av_bsf_get_by_name) &&
                              codec.resolve("av_bsf_alloc", api.av_bsf_alloc) &&
                              codec.resolve("av_bsf_init", api.av_bsf_init) &&
                              codec.resolve("av_bsf_send_packet", api.av_bsf_send_packet) &&
                              codec.resolve("av_bsf_receive_packet", api.av_bsf_receive_packet) &&
                              codec.resolve("av_bsf_free", api.av_bsf_free) &&
                              utility.resolve("av_malloc", api.av_malloc) && utility.resolve("av_free", api.av_free) &&
                              utility.resolve("av_freep", api.av_freep) &&
                              utility.resolve("av_frame_alloc", api.av_frame_alloc) &&
                              utility.resolve("av_frame_free", api.av_frame_free) &&
                              utility.resolve("av_frame_unref", api.av_frame_unref) &&
                              scale.resolve("sws_getCachedContext", api.sws_getCachedContext) &&
                              scale.resolve("sws_getCoefficients", api.sws_getCoefficients) &&
                              scale.resolve("sws_setColorspaceDetails", api.sws_setColorspaceDetails) &&
                              scale.resolve("sws_scale", api.sws_scale) &&
                              scale.resolve("sws_freeContext", api.sws_freeContext);
        return resolved ? api : video_libav_t {};
    }
};

/** FFmpeg's entries, loaded once by the first caller. */
[[nodiscard]] static video_libav_t const& libav_() noexcept {
    static video_libav_t const api = video_libav_t::load();
    return api;
}

/** Why a container cannot demux or decode where FFmpeg 8 is absent. */
inline constexpr char const* video_libraries_missing_k =
    "Video demuxing and decoding need FFmpeg 8's libavformat, libavcodec, libavutil and libswscale";

/** Working buffer size of the custom @c AVIOContext ; FFmpeg's own 32 KB default. */
inline constexpr std::size_t video_avio_buffer_bytes_k = 32u * 1024u;

/** Backing state for the in-memory @c AVIOContext read and seek callbacks. */
struct video_memory_reader_t {

    /** The clip's container bytes, owned by the caller and read only during the demux; their end
     *  bounds a seek. */
    bytes_view_t bytes {};

    /** The read cursor, advanced by every read and moved by every seek. */
    std::size_t position = 0;
};

/** The @c uint8_t pointer libavcodec's parser reads elementary-stream @p bytes through. */
[[nodiscard]] static u8_t const* av_bytes_(b8_t const* bytes) noexcept {
    return reinterpret_cast<u8_t const*>(bytes); // vendor-boundary: FFmpeg reads `uint8_t`
}

/** @c AVIOContext read callback: copy up to @p buffer_size bytes, @c AVERROR_EOF at the end. */
static int video_memory_read_(void* opaque, u8_t* buffer, int buffer_size) noexcept {
    auto* reader = static_cast<video_memory_reader_t*>(opaque);
    std::size_t const remaining = reader->bytes.size() - reader->position;
    std::size_t const to_read = fu::min_of<std::size_t>(static_cast<std::size_t>(buffer_size), remaining);
    if (to_read == 0) return AVERROR_EOF;
    for (std::size_t index = 0; index != to_read; ++index)
        buffer[index] = std::to_integer<u8_t>(reader->bytes[reader->position + index]);
    reader->position += to_read;
    return static_cast<int>(to_read);
}

/** @c AVIOContext seek callback: honors @c SEEK_SET/CUR/END and the @c AVSEEK_SIZE query, @c -1
 *  out of range. */
static i64_t video_memory_seek_(void* opaque, i64_t offset, int whence) noexcept {
    auto* reader = static_cast<video_memory_reader_t*>(opaque);
    i64_t const size = static_cast<i64_t>(reader->bytes.size());
    if (whence == AVSEEK_SIZE) return size;
    i64_t position = 0;
    if (whence == SEEK_SET) position = offset;
    else if (whence == SEEK_CUR) position = static_cast<i64_t>(reader->position) + offset;
    else if (whence == SEEK_END) position = size + offset;
    else return -1;
    if (position < 0 || position > size) return -1;
    reader->position = static_cast<std::size_t>(position);
    return position;
}

/** Whether @p bytes opens with a 3- or 4-byte Annex-B NAL start code. */
[[nodiscard]] static bool looks_like_annex_b_(bytes_view_t bytes) noexcept {
    if (bytes.size() < 4u) return false;
    auto byte_at = [&](std::size_t index) { return std::to_integer<u8_t>(bytes[index]); };
    if (byte_at(0) == 0u && byte_at(1) == 0u && byte_at(2) == 0u && byte_at(3) == 1u) return true;
    return byte_at(0) == 0u && byte_at(1) == 0u && byte_at(2) == 1u;
}

/** Best-effort H.264 vs H.265 sniff from the first Annex-B NAL header. */
[[nodiscard]] static video_codec_t sniff_annex_b_codec_(bytes_view_t bytes) noexcept {
    std::size_t index = 0;
    while (index + 3u < bytes.size()) {
        auto byte_at = [&](std::size_t offset) { return std::to_integer<u8_t>(bytes[index + offset]); };
        if (byte_at(0) == 0u && byte_at(1) == 0u && byte_at(2) == 1u) {
            index += 3u;
            break;
        }
        if (byte_at(0) == 0u && byte_at(1) == 0u && byte_at(2) == 0u && byte_at(3) == 1u) {
            index += 4u;
            break;
        }
        ++index;
    }
    if (index >= bytes.size()) return video_codec_t::h264_k;
    u8_t const hevc_type = (std::to_integer<u8_t>(bytes[index]) >> 1u) & 0x3Fu;
    return hevc_type >= 32u && hevc_type <= 34u ? video_codec_t::h265_k : video_codec_t::h264_k;
}

/** Append @p packet to @p clip 's stream and record where the next one starts. */
[[nodiscard]] static status_t append_packet_(demuxed_t& clip, bytes_view_t packet) noexcept {
    std::size_t const previous = clip.annex_b.size();
    if (st::failed(clip.annex_b.resize(st::assume_uninitialized, previous + packet.size())))
        return {status_code_t::out_of_memory_k, "No room for the packet bytes"};
    std::copy(packet.begin(), packet.end(), clip.annex_b.data() + previous);
    if (st::failed(clip.packet_offsets.push_back(static_cast<u64_t>(clip.annex_b.size()))))
        return {status_code_t::out_of_memory_k, "No room for the packet offsets"};
    return status_code_t::success_k;
}

/** The payload bytes of the libav @p packet . */
[[nodiscard]] static bytes_view_t packet_bytes_(AVPacket const* packet) noexcept {
    return std::as_bytes(std::span<u8_t const> {packet->data, static_cast<std::size_t>(packet->size)});
}

/** Map an @c AVCodecID onto @ref video_codec_t ; @c false leaves @p codec untouched. */
[[nodiscard]] static bool from_av_codec_(AVCodecID av_codec_id, video_codec_t& codec) noexcept {
    switch (av_codec_id) {
    case AV_CODEC_ID_H264: codec = video_codec_t::h264_k; return true;
    case AV_CODEC_ID_HEVC: codec = video_codec_t::h265_k; return true;
    case AV_CODEC_ID_VP9: codec = video_codec_t::vp9_k; return true;
    case AV_CODEC_ID_AV1: codec = video_codec_t::av1_k; return true;
    case AV_CODEC_ID_MPEG2VIDEO: codec = video_codec_t::mpeg2_k; return true;
    case AV_CODEC_ID_MPEG4: codec = video_codec_t::mpeg4_k; return true;
    case AV_CODEC_ID_VC1: codec = video_codec_t::vc1_k; return true;
    default: return false;
    }
}

/** The @c AVCodecID libavcodec decodes @p codec with. */
[[nodiscard]] static AVCodecID to_av_codec_(video_codec_t codec) noexcept {
    switch (codec) {
    case video_codec_t::h264_k: return AV_CODEC_ID_H264;
    case video_codec_t::h265_k: return AV_CODEC_ID_HEVC;
    case video_codec_t::vp9_k: return AV_CODEC_ID_VP9;
    case video_codec_t::av1_k: return AV_CODEC_ID_AV1;
    case video_codec_t::mpeg2_k: return AV_CODEC_ID_MPEG2VIDEO;
    case video_codec_t::mpeg4_k: return AV_CODEC_ID_MPEG4;
    case video_codec_t::vc1_k: return AV_CODEC_ID_VC1;
    }
    return AV_CODEC_ID_NONE;
}

/** The bitstream filter converting a container-wrapped codec to Annex-B; @c nullptr
 *  passes packets through. */
[[nodiscard]] static char const* bitstream_filter_name_(video_codec_t codec) noexcept {
    if (codec == video_codec_t::h264_k) return "h264_mp4toannexb";
    if (codec == video_codec_t::h265_k) return "hevc_mp4toannexb";
    // MP4 keeps MPEG-4 Part 2's VOL header in extradata, which NVDEC's parser needs in the stream.
    if (codec == video_codec_t::mpeg4_k) return "dump_extra";
    return nullptr;
}

expected<demuxed_t> um::demux_video(bytes_view_t container) noexcept {
    using result_t = expected<demuxed_t>;
    demuxed_t clip;
    if (container.empty()) return result_t::fail(status_code_t::invalid_argument_k, "Empty video container");
    if (st::failed(clip.packet_offsets.push_back(0u)))
        return result_t::fail(status_code_t::out_of_memory_k, "No room for the packet table");
    if (looks_like_annex_b_(container)) {
        // A raw elementary stream has no dimensions until decoded.
        if (status_t const copied = append_packet_(clip, container); copied != status_code_t::success_k)
            return result_t::fail(copied, "elementary stream copy failed ({} bytes)", container.size());
        clip.codec = sniff_annex_b_codec_(container);
        return clip;
    }

    if (!libav_()) return result_t::fail(status_code_t::unsupported_k, video_libraries_missing_k);
    video_memory_reader_t reader {container, 0u};
    // Every libav handle is declared up front and freed exactly once by `release_libav`.
    // `avformat_open_input` frees and nulls `format` itself on failure while leaving our custom-IO
    // `avio` ours to free (AVFMT_FLAG_CUSTOM_IO).
    u8_t* avio_buffer = static_cast<u8_t*>(libav_().av_malloc(video_avio_buffer_bytes_k));
    AVIOContext* avio = nullptr;
    AVFormatContext* format = nullptr;
    AVBSFContext* bitstream_filter = nullptr;
    AVPacket* raw_packet = nullptr;
    AVPacket* filtered_packet = nullptr;
    auto release_libav = [&]() noexcept {
        if (raw_packet != nullptr) libav_().av_packet_free(&raw_packet);
        if (filtered_packet != nullptr) libav_().av_packet_free(&filtered_packet);
        if (bitstream_filter != nullptr) libav_().av_bsf_free(&bitstream_filter);
        if (format != nullptr) libav_().avformat_close_input(&format);
        if (avio != nullptr) {
            if (avio->buffer != nullptr) libav_().av_freep(&avio->buffer);
            libav_().avio_context_free(&avio);
        }
        else if (avio_buffer != nullptr) libav_().av_free(avio_buffer);
    };
    auto fail = [&](status_t status, char const* reason) noexcept {
        release_libav();
        return result_t::fail({status.code, reason}, "video demux: {}", reason);
    };
    if (avio_buffer == nullptr) return fail(status_code_t::out_of_memory_k, "No room for the AVIO buffer");
    avio = libav_().avio_alloc_context(avio_buffer, static_cast<int>(video_avio_buffer_bytes_k), 0, &reader,
                                       &video_memory_read_, nullptr, &video_memory_seek_);
    if (avio == nullptr) return fail(status_code_t::out_of_memory_k, "No room for the AVIO context");
    format = libav_().avformat_alloc_context();
    if (format == nullptr) return fail(status_code_t::out_of_memory_k, "No room for the format context");
    format->pb = avio;
    format->flags |= AVFMT_FLAG_CUSTOM_IO;
    if (libav_().avformat_open_input(&format, nullptr, nullptr, nullptr) < 0)
        return fail(status_code_t::invalid_argument_k, "unrecognized container");
    if (libav_().avformat_find_stream_info(format, nullptr) < 0)
        return fail(status_code_t::invalid_argument_k, "unreadable stream info");
    int video_stream_index = -1;
    for (unsigned stream_index = 0; stream_index != format->nb_streams; ++stream_index)
        if (format->streams[stream_index]->codecpar->codec_type == AVMEDIA_TYPE_VIDEO) {
            video_stream_index = static_cast<int>(stream_index);
            break;
        }
    if (video_stream_index < 0) return fail(status_code_t::invalid_argument_k, "no video stream");
    AVStream* video_stream = format->streams[video_stream_index];
    if (!from_av_codec_(video_stream->codecpar->codec_id, clip.codec))
        return fail(status_code_t::invalid_argument_k, "unsupported video codec");
    clip.extent.width = static_cast<u32_t>(fu::max_of(video_stream->codecpar->width, 0));
    clip.extent.height = static_cast<u32_t>(fu::max_of(video_stream->codecpar->height, 0));
    // Many mp4 / webm containers have no frame index (`nb_frames == 0`); estimate the count from
    // duration × average frame rate, in integers since `duration` is in AV_TIME_BASE units, so
    // sampled frames still spread over the clip.
    if (video_stream->nb_frames > 0) clip.frames = static_cast<u32_t>(video_stream->nb_frames);
    else {
        AVRational const rate = video_stream->avg_frame_rate;
        if (rate.num > 0 && rate.den > 0 && format->duration > 0)
            clip.frames = static_cast<u32_t>(static_cast<i64_t>(format->duration) * rate.num /
                                             (static_cast<i64_t>(rate.den) * AV_TIME_BASE));
    }

    if (char const* filter_name = bitstream_filter_name_(clip.codec); filter_name != nullptr) {
        AVBitStreamFilter const* descriptor = libav_().av_bsf_get_by_name(filter_name);
        if (descriptor == nullptr || libav_().av_bsf_alloc(descriptor, &bitstream_filter) < 0 ||
            libav_().avcodec_parameters_copy(bitstream_filter->par_in, video_stream->codecpar) < 0)
            return fail(status_code_t::out_of_memory_k, "Annex-B filter setup failed");
        bitstream_filter->time_base_in = video_stream->time_base;
        if (libav_().av_bsf_init(bitstream_filter) < 0)
            return fail(status_code_t::invalid_argument_k, "Annex-B filter rejected");
        // The filter repeats parameter sets only before IDRs, so a clip opening on a recovery point
        // needs them first.
        AVCodecParameters const* const filtered = bitstream_filter->par_out;
        bytes_view_t const parameter_sets = std::as_bytes(
            std::span<u8_t const> {filtered->extradata, static_cast<std::size_t>(filtered->extradata_size)});
        if (st::failed(clip.annex_b.resize(st::assume_uninitialized, parameter_sets.size())))
            return fail(status_code_t::out_of_memory_k, "No room for the parameter sets");
        std::copy(parameter_sets.begin(), parameter_sets.end(), clip.annex_b.data());
    }

    raw_packet = libav_().av_packet_alloc();
    filtered_packet = libav_().av_packet_alloc();
    status_t status = raw_packet != nullptr && filtered_packet != nullptr
                          ? status_t {status_code_t::success_k}
                          : status_t {status_code_t::out_of_memory_k, "No room for the libav packets"};
    st::basic_vector<i64_t> stamps;
    auto append = [&](AVPacket const* packet) noexcept {
        status = append_packet_(clip, packet_bytes_(packet));
        if (status == status_code_t::success_k && st::failed(stamps.push_back(static_cast<i64_t>(packet->pts))))
            status = {status_code_t::out_of_memory_k, "No room for the packet stamps"};
    };
    auto drain_filter = [&]() noexcept {
        while (status == status_code_t::success_k &&
               libav_().av_bsf_receive_packet(bitstream_filter, filtered_packet) == 0) {
            append(filtered_packet);
            libav_().av_packet_unref(filtered_packet);
        }
    };
    while (status == status_code_t::success_k && libav_().av_read_frame(format, raw_packet) >= 0) {
        if (raw_packet->stream_index != video_stream_index) {
            libav_().av_packet_unref(raw_packet);
            continue;
        }
        if (bitstream_filter == nullptr) append(raw_packet);
        else if (libav_().av_bsf_send_packet(bitstream_filter, raw_packet) < 0)
            status = {status_code_t::invalid_argument_k, "Bitstream filter rejected a packet"};
        else drain_filter();
        libav_().av_packet_unref(raw_packet);
    }
    if (status == status_code_t::success_k && bitstream_filter != nullptr) {
        libav_().av_bsf_send_packet(bitstream_filter, nullptr);
        drain_filter();
    }
    if (status != status_code_t::success_k) return fail(status, "packet extraction failed");
    if (stamps.empty()) return fail(status_code_t::invalid_argument_k, "the video stream holds no packets");
    release_libav();

    // Rank the packets by their stamps; a missing or repeated stamp leaves the
    // display order unknown.
    std::size_t const packets = stamps.size();
    st::basic_vector<u32_t> by_stamp;
    bool ranked = !st::failed(by_stamp.resize(packets)) && !st::failed(clip.display_order.resize(packets));
    for (std::size_t index = 0; ranked && index != packets; ++index) by_stamp[index] = static_cast<u32_t>(index);
    if (ranked)
        std::sort(by_stamp.data(), by_stamp.data() + packets,
                  [&](u32_t left, u32_t right) noexcept { return stamps[left] < stamps[right]; });
    for (std::size_t rank = 0; ranked && rank != packets; ++rank) {
        i64_t const stamp = stamps[by_stamp[rank]];
        ranked = stamp != AV_NOPTS_VALUE && (rank == 0 || stamp != stamps[by_stamp[rank - 1]]);
        clip.display_order[by_stamp[rank]] = static_cast<u32_t>(rank);
    }
    if (!ranked) clip.display_order.clear();
    else clip.frames = static_cast<u32_t>(packets);
    return clip;
}

/** One software decode's libav chain, owned as a unit so its destructor is the single unwind
 *  on every return. */
struct video_decoder_ {

    /** The decoder context, single-threaded since executors decode clips in parallel. */
    AVCodecContext* context = nullptr; // vendor-boundary

    /** The parser that splits the elementary stream into the decoder's packets. */
    AVCodecParserContext* parser = nullptr; // vendor-boundary

    /** The reusable packet the parser fills. */
    AVPacket* packet = nullptr; // vendor-boundary

    /** The reusable frame the decoder emits into. */
    AVFrame* frame = nullptr; // vendor-boundary

    /** The scaler to RGB24 at the planned grid size, rebuilt only when the
     *  decoded format changes. */
    SwsContext* scaler = nullptr; // vendor-boundary

    ~video_decoder_() noexcept {
        if (scaler != nullptr) libav_().sws_freeContext(scaler);
        if (frame != nullptr) libav_().av_frame_free(&frame);
        if (packet != nullptr) libav_().av_packet_free(&packet);
        if (parser != nullptr) libav_().av_parser_close(parser);
        if (context != nullptr) libav_().avcodec_free_context(&context);
    }
};

/** The sampling state threaded through the receive loop: which displayed frame is next, and the RGB
 *  staging of the one being scattered. */
struct frame_sampler_ {

    /** Displayed frames seen so far, matched against @ref video_sampled_frame . */
    u32_t displayed = 0;

    /** Frames scattered so far, also the compact index of the next one. */
    u32_t kept = 0;

    /** The compact frames the segment holds, @c temporal_groups · tube_frames . */
    u32_t wanted = 0;

    /** The clip's native frame count the sampling spreads over. */
    u32_t frames = 0;

    /** The shape's @c frame_stride . */
    u32_t stride = 0;

    /** Whether the clip's display order is known for a codec whose non-reference pictures the
     *  decoder can drop, so the pictures no sampled frame needs go undecoded. */
    bool skips = false;

    /** The planned frame width, @c patch_columns · P . */
    u32_t width = 0;

    /** The planned frame height, @c patch_rows · P . */
    u32_t height = 0;

    /** One planned frame as packed @b [height,width,3] RGB. */
    st::basic_vector<pixel_t> rgb {};

    /** The first failure, or @c success_k while decoding continues. */
    status_t status = status_code_t::success_k;
};

/** Convert @p frame to RGB at the planned size and scatter it as compact frame @c sampler.kept into
 *  @p out . */
static void keep_frame_(video_decoder_& decoder, frame_sampler_& sampler, AVFrame const* frame,
                        pixel_tubes_span_t out) noexcept {
    SwsContext* const scaler = libav_().sws_getCachedContext(
        decoder.scaler, frame->width, frame->height, static_cast<AVPixelFormat>(frame->format),
        static_cast<int>(sampler.width), static_cast<int>(sampler.height), AV_PIX_FMT_RGB24,
        SWS_BILINEAR | SWS_ACCURATE_RND | SWS_FULL_CHR_H_INT, nullptr, nullptr, nullptr);
    if (scaler == nullptr) {
        sampler.status = {status_code_t::invalid_argument_k, "No scaler for the frame"};
        return;
    }
    decoder.scaler = scaler;
    libav_().sws_setColorspaceDetails(scaler, libav_().sws_getCoefficients(SWS_CS_ITU601), 0,
                                      libav_().sws_getCoefficients(SWS_CS_ITU601), 1, 0, 1 << 16,
                                      1 << 16); // BT.601 limited to full range whatever the stream signals, as on GPUs
    u8_t* const planes[4] = {sampler.rgb.data(), nullptr, nullptr, nullptr};
    int const strides[4] = {static_cast<int>(sampler.width * video_channels_k), 0, 0, 0};
    if (libav_().sws_scale(scaler, frame->data, frame->linesize, 0, frame->height, planes, strides) !=
        static_cast<int>(sampler.height)) {
        sampler.status = {status_code_t::invalid_argument_k, "Frame scaled to the wrong height"};
        return;
    }
    std::size_t const tube_frames = out.extent(2), patch_side = out.extent(3);
    std::size_t const patch_columns = sampler.width / patch_side, cells = out.extent(1);
    std::size_t const temporal_group = sampler.kept / tube_frames, tube_frame = sampler.kept % tube_frames;
    nk::tensor_view<pixel_t, 5> const patches {
        sampler.rgb.data(),
        {sampler.height / patch_side, patch_side, patch_columns, patch_side, std::size_t {video_channels_k}}};
    for (std::size_t cell = 0; cell != cells; ++cell) {
        std::size_t const patch_row = cell / patch_columns, patch_column = cell % patch_columns;
        for (std::size_t y = 0; y != patch_side; ++y)
            for (std::size_t x = 0; x != patch_side; ++x)
                for (std::size_t channel = 0; channel != video_channels_k; ++channel)
                    out[temporal_group, cell, tube_frame, y, x, channel] =
                        patches[patch_row, y, patch_column, x, channel];
    }
    ++sampler.kept;
}

/** Pull every frame the decoder holds, keeping the sampled ones, until it asks for input or the
 *  segment is full. */
static void receive_frames_(video_decoder_& decoder, frame_sampler_& sampler, pixel_tubes_span_t out) noexcept {
    while (sampler.status == status_code_t::success_k && sampler.kept != sampler.wanted) {
        int const received = libav_().avcodec_receive_frame(decoder.context, decoder.frame);
        if (received == AVERROR(EAGAIN) || received == AVERROR_EOF) return;
        if (received < 0) {
            sampler.status = {status_code_t::invalid_argument_k, "Decoder could not produce a frame"};
            return;
        }
        // A known display order travels as each picture's stamp, since skipped
        // pictures never arrive.
        u32_t const shown = decoder.frame->pts != AV_NOPTS_VALUE ? static_cast<u32_t>(decoder.frame->pts)
                                                                 : sampler.displayed;
        ++sampler.displayed;
        if (shown >= video_sampled_frame(sampler.kept, sampler.wanted, sampler.frames, sampler.stride))
            keep_frame_(decoder, sampler, decoder.frame, out);
        libav_().av_frame_unref(decoder.frame);
    }
}

/** Send the parser's current packet, or the flush when it is empty, and pull what it decodes. */
static void submit_packet_(video_decoder_& decoder, frame_sampler_& sampler, AVPacket* packet,
                           pixel_tubes_span_t out) noexcept {
    if (packet != nullptr) {
        packet->pts = decoder.parser->pts;
        decoder.context->skip_frame = sampler.skips && packet->pts != AV_NOPTS_VALUE &&
                                              !video_frame_sampled(static_cast<u32_t>(packet->pts), sampler.wanted,
                                                                   sampler.frames, sampler.stride)
                                          ? AVDISCARD_NONREF
                                          : AVDISCARD_DEFAULT;
    }
    int const sent = libav_().avcodec_send_packet(decoder.context, packet);
    if (sent < 0 && sent != AVERROR(EAGAIN) && sent != AVERROR_EOF)
        sampler.status = {status_code_t::invalid_argument_k, "Decoder rejected a packet"};
    receive_frames_(decoder, sampler, out);
}

expected_t um::decode_video_frames(demuxed_t const& clip, video_grid_t grid, video_batch_shape_t const& shape,
                                   pixel_tubes_span_t out) noexcept {
    std::size_t const cells = static_cast<std::size_t>(grid.patch_rows) * grid.patch_columns;
    if (out.extent(0) != grid.temporal_groups || out.extent(1) != cells || out.extent(2) != shape.tube_frames ||
        out.extent(3) != shape.patch_side || out.extent(4) != shape.patch_side || out.extent(5) != video_channels_k ||
        shape.tube_frames == 0 || shape.patch_side == 0)
        return expected_t::fail(status_code_t::unsupported_k,
                                "tube cells [{},{},{},{},{},{}] disagree with the grid ({},{},{}) and the shape", //
                                out.extent(0), out.extent(1), out.extent(2), out.extent(3), out.extent(4),
                                out.extent(5), grid.temporal_groups, grid.patch_rows, grid.patch_columns);
    if (clip.annex_b.empty() || clip.packet_offsets.size() < 2u)
        return expected_t::fail(status_code_t::invalid_argument_k, "The clip holds no packets");
    std::size_t const elements = out.extent(0) * cells * out.extent(2) * out.extent(3) * out.extent(4) * out.extent(5);
    pixel_t* const cells_begin = out.data();
    std::fill(cells_begin, cells_begin + elements, pixel_t {0});
    if (!libav_()) return expected_t::fail(status_code_t::unsupported_k, video_libraries_missing_k);

    frame_sampler_ sampler;
    sampler.wanted = grid.temporal_groups * shape.tube_frames;
    sampler.frames = clip.frames;
    sampler.stride = shape.frame_stride;
    sampler.skips = !clip.display_order.empty() &&
                    (clip.codec == video_codec_t::h264_k || clip.codec == video_codec_t::h265_k);
    sampler.width = grid.patch_columns * shape.patch_side;
    sampler.height = grid.patch_rows * shape.patch_side;
    if (st::failed(sampler.rgb.resize(st::assume_uninitialized,
                                      static_cast<std::size_t>(sampler.width) * sampler.height * video_channels_k)))
        return expected_t::fail(status_code_t::out_of_memory_k, "RGB frame allocation failed ({}x{})", sampler.width,
                                sampler.height);

    AVCodecID const codec_id = to_av_codec_(clip.codec);
    AVCodec const* const codec = libav_().avcodec_find_decoder(codec_id);
    if (codec == nullptr)
        return expected_t::fail(status_code_t::unsupported_k, "no software decoder for codec {}",
                                static_cast<int>(clip.codec));
    video_decoder_ decoder;
    decoder.context = libav_().avcodec_alloc_context3(codec);
    decoder.parser = libav_().av_parser_init(codec_id);
    decoder.packet = libav_().av_packet_alloc();
    decoder.frame = libav_().av_frame_alloc();
    if (decoder.context == nullptr || decoder.parser == nullptr || decoder.packet == nullptr ||
        decoder.frame == nullptr)
        return expected_t::fail(status_code_t::out_of_memory_k, "video decoder setup failed (codec {})",
                                static_cast<int>(clip.codec));
    decoder.context->thread_count = 1;
    if (libav_().avcodec_open2(decoder.context, codec, nullptr) < 0)
        return expected_t::fail(status_code_t::invalid_argument_k, "video decoder open failed (codec {})",
                                static_cast<int>(clip.codec));

    std::size_t const packets = clip.packet_offsets.size() - 1u;
    for (std::size_t index = 0; index != packets && sampler.status == status_code_t::success_k; ++index) {
        u8_t const* data = av_bytes_(clip.annex_b.data() + clip.packet_offsets[index]);
        int remaining = static_cast<int>(clip.packet_offsets[index + 1] - clip.packet_offsets[index]);
        i64_t const stamp = clip.display_order.empty() ? AV_NOPTS_VALUE : clip.display_order[index];
        while (remaining > 0 && sampler.status == status_code_t::success_k && sampler.kept != sampler.wanted) {
            int const used = libav_().av_parser_parse2(decoder.parser, decoder.context, &decoder.packet->data,
                                                       &decoder.packet->size, data, remaining, stamp, AV_NOPTS_VALUE,
                                                       0);
            if (used < 0) {
                sampler.status = {status_code_t::invalid_argument_k, "Parser rejected the packet bytes"};
                break;
            }
            data += used, remaining -= used; // raw Annex-B splits into access units, container packets pass whole
            if (decoder.packet->size != 0) submit_packet_(decoder, sampler, decoder.packet, out);
        }
    }
    if (sampler.status == status_code_t::success_k && sampler.kept != sampler.wanted) {
        libav_().av_parser_parse2(decoder.parser, decoder.context, &decoder.packet->data, &decoder.packet->size,
                                  nullptr, 0, AV_NOPTS_VALUE, AV_NOPTS_VALUE,
                                  0); // flushes the access unit the parser still buffers
        if (decoder.packet->size != 0) submit_packet_(decoder, sampler, decoder.packet, out);
        submit_packet_(decoder, sampler, nullptr, out);
    }
    if (sampler.status != status_code_t::success_k)
        return expected_t::fail(sampler.status, "video decode failed after {} frames", sampler.kept);
    if (sampler.kept == 0) return expected_t::fail(status_code_t::invalid_argument_k, "The clip decoded no frames");
    return {};
}
