/**
 *  @file src/media/audio.cpp
 *  @author Ash Vardanian
 *  @date July 5, 2026
 *  @brief Host audio decoding — see the header for the contract.
 *
 *  A firewall over the libav C API: every libav and libswresample error is wrapped and can leave
 *  only as an @ref expected_t .
 */
#include <cstring> // `std::memcpy` — the in-memory AVIO read callback

#include <algorithm> // `std::fill`

extern "C" {
#include <libavcodec/avcodec.h>       // vendor-boundary: `avcodec_*`, `AVPacket`, `AVFrame`
#include <libavformat/avformat.h>     // vendor-boundary: `avformat_*`, `AVFormatContext`, `AVIOContext`
#include <libavutil/channel_layout.h> // vendor-boundary: `AVChannelLayout`, `av_channel_layout_*`
#include <libavutil/mem.h>            // vendor-boundary: `av_malloc`, `av_free`, `av_freep`
#include <libavutil/samplefmt.h>      // vendor-boundary: `AV_SAMPLE_FMT_FLT`
#include <libswresample/swresample.h> // vendor-boundary: `swr_*`, `SwrContext`
}

#include "uform/utilities/blocking_files.hpp" // `shared_library_t` — FFmpeg opened at first use
#include "uform/media/audio.hpp"

static_assert(LIBAVFORMAT_VERSION_MAJOR == 62 && LIBAVCODEC_VERSION_MAJOR == 62 && LIBAVUTIL_VERSION_MAJOR == 60 &&
                  LIBSWRESAMPLE_VERSION_MAJOR == 6,
              "The struct layouts read here and the sonames opened are FFmpeg 8's");

namespace um = unum::uform::media;
namespace util = unum::uform::utilities;
using namespace um;
using util::bytes_view_t;
using util::i64_t;
using util::shared_library_t;
using util::u8_t;

/** FFmpeg 8's libraries, at the majors whose headers the build fetches. */
struct audio_libraries_t {
    util::library_names_t format {"libavformat.so.62", "libavformat.62.dylib", "avformat-62.dll",
                                  "ffmpeg@8"}; // vendor-boundary
    util::library_names_t codec {"libavcodec.so.62", "libavcodec.62.dylib", "avcodec-62.dll",
                                 "ffmpeg@8"}; // vendor-boundary
    util::library_names_t utility {"libavutil.so.60", "libavutil.60.dylib", "avutil-60.dll",
                                   "ffmpeg@8"}; // vendor-boundary
    util::library_names_t resample {"libswresample.so.6", "libswresample.6.dylib", "swresample-6.dll",
                                    "ffmpeg@8"}; // vendor-boundary
};
static constexpr audio_libraries_t audio_libraries_k {};

/** FFmpeg 8's entries this file calls, resolved from the system's libraries at first use; empty
 *  where any of them is absent. */
struct audio_libav_t {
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
    int (*avcodec_send_packet)(AVCodecContext*, AVPacket const*) = nullptr;
    int (*avcodec_receive_frame)(AVCodecContext*, AVFrame*) = nullptr;
    int (*avcodec_parameters_to_context)(AVCodecContext*, AVCodecParameters const*) = nullptr;
    AVPacket* (*av_packet_alloc)() = nullptr;
    void (*av_packet_free)(AVPacket**) = nullptr;
    void (*av_packet_unref)(AVPacket*) = nullptr;
    void* (*av_malloc)(std::size_t) = nullptr;
    void (*av_free)(void*) = nullptr;
    void (*av_freep)(void*) = nullptr;
    AVFrame* (*av_frame_alloc)() = nullptr;
    void (*av_frame_free)(AVFrame**) = nullptr;
    void (*av_frame_unref)(AVFrame*) = nullptr;
    void (*av_channel_layout_default)(AVChannelLayout*, int) = nullptr;
    int (*av_channel_layout_copy)(AVChannelLayout*, AVChannelLayout const*) = nullptr;
    void (*av_channel_layout_uninit)(AVChannelLayout*) = nullptr;
    int (*swr_alloc_set_opts2)(SwrContext**, AVChannelLayout const*, AVSampleFormat, int, AVChannelLayout const*,
                               AVSampleFormat, int, int, void*) = nullptr;
    int (*swr_init)(SwrContext*) = nullptr;
    int (*swr_convert)(SwrContext*, u8_t* const*, int, u8_t const* const*, int) = nullptr;
    void (*swr_free)(SwrContext**) = nullptr;

    explicit operator bool() const noexcept { return swr_free != nullptr; }

    static audio_libav_t load() noexcept {
        shared_library_t const format = shared_library_t::open(audio_libraries_k.format);
        shared_library_t const codec = shared_library_t::open(audio_libraries_k.codec);
        shared_library_t const utility = shared_library_t::open(audio_libraries_k.utility);
        shared_library_t const resample = shared_library_t::open(audio_libraries_k.resample);
        audio_libav_t api;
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
                              codec.resolve("avcodec_send_packet", api.avcodec_send_packet) &&
                              codec.resolve("avcodec_receive_frame", api.avcodec_receive_frame) &&
                              codec.resolve("avcodec_parameters_to_context", api.avcodec_parameters_to_context) &&
                              codec.resolve("av_packet_alloc", api.av_packet_alloc) &&
                              codec.resolve("av_packet_free", api.av_packet_free) &&
                              codec.resolve("av_packet_unref", api.av_packet_unref) &&
                              utility.resolve("av_malloc", api.av_malloc) && utility.resolve("av_free", api.av_free) &&
                              utility.resolve("av_freep", api.av_freep) &&
                              utility.resolve("av_frame_alloc", api.av_frame_alloc) &&
                              utility.resolve("av_frame_free", api.av_frame_free) &&
                              utility.resolve("av_frame_unref", api.av_frame_unref) &&
                              utility.resolve("av_channel_layout_default", api.av_channel_layout_default) &&
                              utility.resolve("av_channel_layout_copy", api.av_channel_layout_copy) &&
                              utility.resolve("av_channel_layout_uninit", api.av_channel_layout_uninit) &&
                              resample.resolve("swr_alloc_set_opts2", api.swr_alloc_set_opts2) &&
                              resample.resolve("swr_init", api.swr_init) &&
                              resample.resolve("swr_convert", api.swr_convert) &&
                              resample.resolve("swr_free", api.swr_free);
        return resolved ? api : audio_libav_t {};
    }
};

/** FFmpeg's entries, loaded once by the first caller. */
[[nodiscard]] static audio_libav_t const& libav_() noexcept {
    static audio_libav_t const api = audio_libav_t::load();
    return api;
}

/** Why a clip cannot decode where FFmpeg 8 is absent. */
inline constexpr char const* audio_libraries_missing_k =
    "Audio decoding needs FFmpeg 8's libavformat, libavcodec, libavutil and libswresample";

/** Working buffer size of the custom @c AVIOContext ; FFmpeg's own 32 KB default. */
inline constexpr std::size_t audio_avio_buffer_bytes_k = 32u * 1024u;

/** Backing state for the in-memory AVIO read and seek callbacks over one clip's bytes. */
struct audio_memory_reader_t {

    /** The clip's bytes, owned by the caller and read only during the decode; their end is the
     *  seek's bound. */
    bytes_view_t bytes {};

    /** The read cursor, advanced by every read and moved by every seek. */
    std::size_t position = 0;
};

/** @c AVIOContext read callback: copy up to @p buffer_size bytes, @c AVERROR_EOF at the end. */
static int audio_memory_read_(void* opaque, u8_t* buffer, int buffer_size) noexcept {
    auto* reader = static_cast<audio_memory_reader_t*>(opaque);
    std::size_t const remaining = reader->bytes.size() - reader->position;
    std::size_t const requested = static_cast<std::size_t>(buffer_size);
    int const to_read = static_cast<int>(requested < remaining ? requested : remaining);
    if (to_read == 0) return AVERROR_EOF;
    std::memcpy(buffer, reader->bytes.data() + reader->position, static_cast<std::size_t>(to_read));
    reader->position += static_cast<std::size_t>(to_read);
    return to_read;
}

/** @c AVIOContext seek callback: honors @c SEEK_SET/CUR/END and the @c AVSEEK_SIZE query, @c -1
 *  out of range. */
static i64_t audio_memory_seek_(void* opaque, i64_t offset, int whence) noexcept {
    auto* reader = static_cast<audio_memory_reader_t*>(opaque);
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

/** The untyped planes libswresample writes and reads Float32 samples through. */
[[nodiscard]] static u8_t* swr_plane_(f32_t* samples) noexcept {
    return reinterpret_cast<u8_t*>(samples); // vendor-boundary: FFmpeg planes are `uint8_t`
}
[[nodiscard]] static u8_t const* swr_plane_(f32_t const* samples) noexcept {
    return reinterpret_cast<u8_t const*>(samples); // vendor-boundary: FFmpeg planes are `uint8_t`
}

/** One clip's demux + decode + resample chain, owned as a unit so its destructor is the single
 *  unwind on every return. @c format holds a context only once @c avformat_open_input succeeded, so
 *  one teardown fits every state. */
struct audio_decoder_ {

    /** Backing bytes for the in-memory AVIO callbacks; @c avio holds its address, so
     *  it lives here. */
    audio_memory_reader_t reader {};

    /** The custom in-memory @c AVIOContext feeding the demuxer the clip's bytes. */
    AVIOContext* avio = nullptr; // vendor-boundary

    /** The opened demuxer context. */
    AVFormatContext* format = nullptr; // vendor-boundary

    /** The audio decoder context bound to the picked stream's codec parameters. */
    AVCodecContext* decoder = nullptr; // vendor-boundary

    /** The libswresample context converting the decoded audio to mono Float32 at
     *  the target rate. */
    SwrContext* resampler = nullptr; // vendor-boundary

    /** The reusable packet the demuxer reads each compressed unit into. */
    AVPacket* packet = nullptr; // vendor-boundary

    /** The reusable frame the decoder emits each PCM block into. */
    AVFrame* frame = nullptr; // vendor-boundary

    /** The picked audio stream's index in @c format->streams . */
    int audio_stream_index = -1;

    ~audio_decoder_() noexcept {
        if (frame != nullptr) libav_().av_frame_free(&frame);
        if (packet != nullptr) libav_().av_packet_free(&packet);
        if (resampler != nullptr) libav_().swr_free(&resampler);
        if (decoder != nullptr) libav_().avcodec_free_context(&decoder);
        if (format != nullptr) libav_().avformat_close_input(&format);
        if (avio != nullptr) {
            if (avio->buffer != nullptr) libav_().av_freep(&avio->buffer);
            libav_().avio_context_free(&avio);
        }
    }
};

/**
 *  @brief Build the demux + decode + resample chain for one clip's bytes into @p session .
 *
 *  Stands up its own libav stack over the in-memory bytes, so several run concurrently on a pool.
 *  On any failure the partially built @p session is left for its destructor to unwind.
 *
 *  @param[in] encoded The clip's bytes, kept alive by the caller for @p session 's whole lifetime.
 *  @param[in] sample_rate The mono rate the resampler converts to.
 *  @param[out] session The session the libav chain is built into.
 */
[[nodiscard]] static status_t open_audio_(bytes_view_t encoded, u32_t sample_rate, audio_decoder_& session) noexcept {
    session.reader = audio_memory_reader_t {encoded, 0u};
    u8_t* avio_buffer = static_cast<u8_t*>(libav_().av_malloc(audio_avio_buffer_bytes_k));
    if (avio_buffer == nullptr) return {status_code_t::out_of_memory_k, "No room for the AVIO buffer"};
    session.avio = libav_().avio_alloc_context(avio_buffer, static_cast<int>(audio_avio_buffer_bytes_k), 0,
                                               &session.reader, &audio_memory_read_, nullptr, &audio_memory_seek_);
    if (session.avio == nullptr) {
        libav_().av_free(avio_buffer);
        return {status_code_t::out_of_memory_k, "No room for the AVIO context"};
    }
    session.avio->seekable = AVIO_SEEKABLE_NORMAL; // advertise the seek callback so probing demuxers can rewind
    AVFormatContext* format = libav_().avformat_alloc_context();
    if (format == nullptr) return {status_code_t::out_of_memory_k, "No room for the format context"};
    format->pb = session.avio;
    format->flags |= AVFMT_FLAG_CUSTOM_IO;
    // On failure `avformat_open_input` frees `format` itself, so the session adopts it only once
    // it is open.
    if (libav_().avformat_open_input(&format, nullptr, nullptr, nullptr) < 0)
        return {status_code_t::io_k, "Demuxer could not open the clip"};
    session.format = format;
    if (libav_().avformat_find_stream_info(session.format, nullptr) < 0)
        return {status_code_t::io_k, "Stream info unreadable"};

    for (unsigned stream_index = 0; stream_index != session.format->nb_streams; ++stream_index)
        if (session.format->streams[stream_index]->codecpar->codec_type == AVMEDIA_TYPE_AUDIO) {
            session.audio_stream_index = static_cast<int>(stream_index);
            break;
        }
    if (session.audio_stream_index < 0) return {status_code_t::invalid_argument_k, "No audio stream in the clip"};

    AVStream* audio_stream = session.format->streams[session.audio_stream_index];
    AVCodec const* codec = libav_().avcodec_find_decoder(audio_stream->codecpar->codec_id);
    if (codec == nullptr) return {status_code_t::unsupported_k, "No decoder for the audio codec"};
    session.decoder = libav_().avcodec_alloc_context3(codec);
    if (session.decoder == nullptr) return {status_code_t::out_of_memory_k, "No room for the decoder context"};
    if (libav_().avcodec_parameters_to_context(session.decoder, audio_stream->codecpar) < 0 ||
        libav_().avcodec_open2(session.decoder, codec, nullptr) < 0)
        return {status_code_t::io_k, "Decoder could not be opened"};

    AVChannelLayout output_layout {};
    libav_().av_channel_layout_default(&output_layout, 1);
    AVChannelLayout input_layout {}; // the copy below uninitializes its destination first, so it must not be garbage
    if (session.decoder->ch_layout.nb_channels > 0) {
        if (libav_().av_channel_layout_copy(&input_layout, &session.decoder->ch_layout) < 0) {
            libav_().av_channel_layout_uninit(&output_layout);
            return {status_code_t::io_k, "Channel layout copy failed"};
        }
    }
    else
        libav_().av_channel_layout_default(&input_layout, audio_stream->codecpar->ch_layout.nb_channels > 0
                                                              ? audio_stream->codecpar->ch_layout.nb_channels
                                                              : 1);

    int const resampler_built = libav_().swr_alloc_set_opts2(
        &session.resampler, &output_layout, AV_SAMPLE_FMT_FLT, static_cast<int>(sample_rate), &input_layout,
        session.decoder->sample_fmt, session.decoder->sample_rate, 0, nullptr);
    libav_().av_channel_layout_uninit(&input_layout);
    libav_().av_channel_layout_uninit(&output_layout);
    if (resampler_built < 0 || libav_().swr_init(session.resampler) < 0)
        return {status_code_t::io_k, "Resampler could not be built"};

    session.packet = libav_().av_packet_alloc();
    session.frame = libav_().av_frame_alloc();
    if (session.packet == nullptr || session.frame == nullptr)
        return {status_code_t::out_of_memory_k, "No room for the packet and frame"};
    return status_code_t::success_k;
}

/** The state threaded through the resample phases. */
struct resample_cursor_t {

    /** Samples already written into the fixed-length clip. */
    std::size_t written = 0;

    /** The first error seen, or @c success_k while the phases keep running. */
    status_t outcome = status_code_t::success_k;
};

/**
 *  @brief Resample one step into the fixed-length clip and advance @p cursor : real input emits its
 *      samples, a null @p input pumps the resampler's delay line, so conversion and drain share
 *      this one call.
 *
 *  @param[in,out] resampler The libswresample context to convert through.
 *  @param[in] input The input planes, or @c nullptr to drain the resampler.
 *  @param[in] input_samples The samples per input plane.
 *  @param[out] out The fixed-length clip, already silent.
 *  @param[in,out] cursor The write position and outcome, advanced in place.
 *  @return Whether the resampler may still yield output: always for real input, and for a drain
 *      only while it emitted samples.
 */
static bool feed_(SwrContext* resampler, u8_t const* const* input, int input_samples, f32r1_span_t out,
                  resample_cursor_t& cursor) noexcept {
    std::size_t const capacity = out.extent(0);
    if (cursor.outcome != status_code_t::success_k || cursor.written >= capacity) return false;
    int const room = static_cast<int>(capacity - cursor.written);
    u8_t* output_planes[1] = {swr_plane_(out.data() + cursor.written)};
    int const converted = libav_().swr_convert(resampler, output_planes, room, input,
                                               input != nullptr ? input_samples : 0);
    if (converted < 0) {
        cursor.outcome = {status_code_t::io_k, "Resampler conversion failed"};
        return false;
    }
    cursor.written += static_cast<std::size_t>(converted);
    return input != nullptr || converted != 0;
}

/** Pull every frame the decoder holds and resample each into the clip, until it asks for input or
 *  the clip is full. */
static void receive_frames_(audio_decoder_& session, f32r1_span_t out, resample_cursor_t& cursor) noexcept {
    while (cursor.outcome == status_code_t::success_k && cursor.written < out.extent(0)) {
        int const received = libav_().avcodec_receive_frame(session.decoder, session.frame);
        if (received == AVERROR(EAGAIN) || received == AVERROR_EOF) break;
        if (received < 0) {
            cursor.outcome = {status_code_t::io_k, "Decoder could not produce a frame"};
            break;
        }
        feed_(session.resampler, session.frame->extended_data, session.frame->nb_samples, out, cursor);
        libav_().av_frame_unref(session.frame);
    }
}

expected_t um::decode_audio(bytes_view_t encoded, u32_t sample_rate, f32r1_span_t out) noexcept {
    std::size_t const samples = out.extent(0);
    std::fill(out.data(), out.data() + samples, 0.0f);
    if (encoded.empty()) return expected_t::fail(status_code_t::invalid_argument_k, "Empty audio clip");
    if (!libav_()) return expected_t::fail(status_code_t::unsupported_k, audio_libraries_missing_k);
    if (sample_rate == 0)
        return expected_t::fail(status_code_t::invalid_argument_k, "Audio sample rate must be nonzero");

    audio_decoder_ session;
    if (status_t const opened = open_audio_(encoded, sample_rate, session); opened != status_code_t::success_k)
        return expected_t::fail(opened, "audio clip of {} bytes failed to open", encoded.size());

    resample_cursor_t cursor;
    while (cursor.outcome == status_code_t::success_k && cursor.written < samples) {
        int const read = libav_().av_read_frame(session.format, session.packet);
        if (read == AVERROR_EOF) break;
        if (read < 0) {
            cursor.outcome = {status_code_t::io_k, "Demuxer could not read a packet"};
            break;
        }
        if (session.packet->stream_index != session.audio_stream_index) {
            libav_().av_packet_unref(session.packet);
            continue;
        }
        int const sent = libav_().avcodec_send_packet(session.decoder, session.packet);
        libav_().av_packet_unref(session.packet);
        if (sent < 0 && sent != AVERROR(EAGAIN)) {
            cursor.outcome = {status_code_t::io_k, "Decoder rejected a packet"};
            break;
        }
        receive_frames_(session, out, cursor);
    }

    // Flush the decoder's tail frames, then drain the resampler's delay line — mandatory for codecs
    // (MP3, AAC) that hold priming or look-ahead samples.
    if (cursor.outcome == status_code_t::success_k) {
        libav_().avcodec_send_packet(session.decoder, nullptr);
        receive_frames_(session, out, cursor);
    }
    while (feed_(session.resampler, nullptr, 0, out, cursor)) {}
    if (cursor.outcome != status_code_t::success_k) {
        std::fill(out.data(), out.data() + samples, 0.0f);
        return expected_t::fail(cursor.outcome, "audio decode failed after {} samples", cursor.written);
    }
    return {};
}

expected_t um::resample_mono(std::span<f32_t const> samples, u32_t from_rate, u32_t to_rate,
                             f32r1_span_t out) noexcept {
    std::fill(out.data(), out.data() + out.extent(0), 0.0f);
    if (!libav_()) return expected_t::fail(status_code_t::unsupported_k, audio_libraries_missing_k);
    if (from_rate == 0 || to_rate == 0)
        return expected_t::fail(status_code_t::invalid_argument_k, "resample rates must be nonzero ({} → {})",
                                from_rate, to_rate);
    AVChannelLayout mono {};
    libav_().av_channel_layout_default(&mono, 1);
    SwrContext* resampler = nullptr;
    int const built = libav_().swr_alloc_set_opts2(&resampler, &mono, AV_SAMPLE_FMT_FLT, static_cast<int>(to_rate),
                                                   &mono, AV_SAMPLE_FMT_FLT, static_cast<int>(from_rate), 0, nullptr);
    libav_().av_channel_layout_uninit(&mono);
    if (built < 0 || libav_().swr_init(resampler) < 0) {
        libav_().swr_free(&resampler);
        return expected_t::fail(status_code_t::io_k, "resampler setup failed ({} → {})", from_rate, to_rate);
    }
    resample_cursor_t cursor;
    u8_t const* const input[1] = {swr_plane_(samples.data())};
    feed_(resampler, input, static_cast<int>(samples.size()), out, cursor);
    while (feed_(resampler, nullptr, 0, out, cursor)) {}
    libav_().swr_free(&resampler);
    if (cursor.outcome != status_code_t::success_k)
        return expected_t::fail(cursor.outcome, "resample failed after {} samples", cursor.written);
    return {};
}
