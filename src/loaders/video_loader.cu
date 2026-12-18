/**
 *  @file src/loaders/video_loader.cu
 *  @author Ash Vardanian
 *  @date July 5, 2026
 *  @brief The video loader's bodies: the multi-engine NVDEC decoder plus the draw → stage → demux →
 *      decode → tile batch path — see the header for the contract.
 *
 *  Two firewalls live here. The NVDEC path ( libnvcuvid via the FFmpeg @c nv-codec-headers dynamic
 *  loader ) and the host demux ( libavformat ) are C APIs that never throw across this boundary:
 *  every call is checked and folded into @ref expected_t . Container parsing is the one host-bound,
 *  parallel stage, so it runs over the run's CPU pool — the pool's @b only job here. The NVDEC
 *  decode is @b not a thread-per-engine fan-out: a @b single host thread drives an @b interleaved
 *  small-chunk feed across the @c engine_count engines, so decode work stays submitted to every
 *  physical engine at once while the silicon runs it asynchronously — the GPU is the master, the
 *  pool a slave that only demuxes. The engines own @b no streams: the whole GPU tail (the NV12 →
 *  interleaved-RGB conversion and the tube tiling) rides the caller's one stream.
 */
#include <cmath> // `std::fmin`, `std::fmax` — the RGB channels clamped to a byte

#include <unistd.h> // `::write`, `STDERR_FILENO`

#include <cuda.h> // vendor-boundary: the Driver API types (`CUstream`, `CUresult`) the NVDEC headers build on

#include <ffnvcodec/dynlink_nvcuvid.h> // vendor-boundary: NVDEC parser / decoder structs + typedefs
#include <ffnvcodec/dynlink_loader.h>  // vendor-boundary: `CuvidFunctions`, `cuvid_load_functions`

#include "uform/loaders/video_loader.cuh"
#include "uform/media/planning.hpp" // `video_tube_grid` — each segment's 3-D factorization
#include "uform/media/video.hpp"    // `demux_video`, `demuxed_t`, `video_codec_t`

namespace ue = unum::uform::encoder;
namespace ul = unum::uform::loaders;
namespace um = unum::uform::media;
using namespace ue;
namespace util = unum::uform::utilities;
using namespace ul;
using um::demuxed_t;
using um::video_codec_count_k;
using um::video_codec_t;
using um::video_grid_t;

/** One codec's NVDEC parser + decoder within one engine. The @b parser is built once and persists
 *  across clips; the @b decoder is reconfigured in place to each clip's coded extent and grid
 *  target on its sequence header, and created again only when a clip outgrows it. */
struct codec_entry_t {

    /** The persistent NVDEC parser for this codec — built lazily on first use, reused
     *  across every clip. */
    CUvideoparser parser = nullptr;

    /** The NVDEC decoder, sized to the largest coded extent and surface count this engine
     *  has met in this codec. */
    CUvideodecoder decoder = nullptr;

    /** The coded width the decoder reconfigures up to. */
    unsigned long max_width = 0;

    /** The coded height the decoder reconfigures up to. */
    unsigned long max_height = 0;

    /** The decode surfaces the decoder holds. */
    unsigned long decode_surfaces = 0;
};

/** Ceiling on a decoder's decode-surface pool — the depth every engine's parser is built to
 *  index, so the sequence callback can honor a stream's @c min_num_decode_surfaces without the
 *  parser re-clamping it. Covers the deepest DPB the mainstream HEVC / AV1 profiles this loader
 *  targets ever request. */
inline constexpr int nvdec_max_decode_surfaces_k = 32;

/** Flat interleaved-RGB frames of the shared decode scratch. */
using pixel_frames_span_t = nk::tensor_span<util::pixel_t, 1>;

/** Per-clip mutable state the three NVDEC parser callbacks reach through the engine's
 *  @c current pointer — the destination frames, the frame budget and sampling, and the
 *  grid-scaled geometry. */
struct video_decode_context_t {

    /** This decode group's frames in the shared scratch — the NV12 → RGB destination. */
    pixel_frames_span_t frames {};

    /** The caller's stream every display-callback conversion enqueues on (the engines own none). */
    util::executor_stream_t* stream = nullptr;

    /** The frame budget this job keeps — the display callback stops once this many are decoded. */
    std::size_t frames_requested = 0;

    /** Frames converted and written so far — the running index into @c frames . */
    std::size_t frames_decoded = 0;

    /** Frames the parser has displayed so far, matched against @ref um::video_sampled_frame . */
    util::u32_t frames_displayed = 0;

    /** The clip's native frame count the sampling spreads over. */
    util::u32_t source_frames = 0;

    /** The representation's @c frame_stride . */
    util::u32_t frame_stride = 0;

    /** Each packet's display position, from the demux; empty when unknown. */
    std::span<util::u32_t const> display_order {};

    /** Frames the parser has handed to the decode callback so far, in decode order. */
    util::u32_t pictures = 0;

    /** Whether pictures no sampled frame needs go undecoded — while the display order holds. */
    bool skips = false;

    /** Whether a displayed frame landed off its predicted position, so the clip decodes
     *  again in full. */
    bool misordered = false;

    /** Each decode surface's predicted display position, checked as it is displayed. */
    util::u32_t surface_display[nvdec_max_decode_surfaces_k] {};

    /** The clip's grid target height in pixels: @c patch_rows · P . */
    std::size_t height = 0;

    /** The clip's grid target width in pixels: @c patch_cols · P . */
    std::size_t width = 0;

    /** Rows of the mapped NV12 luma plane, which the chroma plane follows. */
    std::size_t mapped_height = 0;

    /** The region of the mapped frame the conversion scales to the grid target. */
    um::crop_t source {};

    /** The resolved codec — selects this engine's @ref codec_entry_t for the parser / decoder. */
    video_codec_t codec = video_codec_t::h264_k;

    /** The first fault the callbacks hit — kept so the drive can mark-and-continue past
     *  a bad job. */
    util::status_t status = util::status_code_t::success_k;
};

/** One decode engine, self-sufficient for the NVDEC callbacks: its own per-codec parser / decoder
 *  entry table, plus copies of the shared @c cuvid handle and context lock (aliases, not owned —
 *  @ref nvdec_state_t frees the underlying resources). The callbacks reach everything through the
 *  engine, so no back-pointer to the session is needed. An engine owns no stream: the whole GPU
 *  tail rides the caller's one stream, and NVDEC engine parallelism comes from the distinct
 *  decoders, not from streams. */
struct nvdec_engine_t {

    /** Shared cuvid function table owned by @ref nvdec_state_t — a copy so the
     *  callbacks reach it. */
    CuvidFunctions* cuvid = nullptr;

    /** Shared context lock, aliased — serializes the context-critical cuvid
     *  calls across engines. */
    CUvideoctxlock context_lock = nullptr;

    /** The per-codec parser / decoder entries, indexed by @ref video_codec_t — built
     *  lazily per codec. */
    codec_entry_t entries[video_codec_count_k] {};

    /** The job the callbacks are serving right now — set before each feed, cleared when
     *  the job retires. */
    video_decode_context_t* current = nullptr;
};

/** The session's owned NVDEC state and sole resource owner: the cuvid loader, the CUDA context, the
 *  shared context lock, and the decode @ref nvdec_engine_t engines. Defined at global scope (the
 *  header forward-declares it there) so this translation unit needs no namespace block. */
struct nvdec_state_t {

    /** The dynamically loaded libnvcuvid function table — the one owner, freed
     *  in the destructor. */
    CuvidFunctions* cuvid = nullptr;

    /** The CUDA context the session was made against — captured from the current context at
     *  @c make . */
    CUcontext context = nullptr;

    /** The shared context lock serializing the context-critical cuvid calls across every engine. */
    CUvideoctxlock context_lock = nullptr;

    /** The owned decode engines, each with its own per-codec parser / decoder entries. */
    st::basic_vector<nvdec_engine_t> engines {};

    ~nvdec_state_t() noexcept {
        if (cuvid == nullptr) return;
        for (std::size_t index = 0; index != engines.size(); ++index)
            for (codec_entry_t& entry : engines[index].entries) {
                if (entry.parser != nullptr) cuvid->cuvidDestroyVideoParser(entry.parser);
                if (entry.decoder != nullptr) cuvid->cuvidDestroyDecoder(entry.decoder);
            }
        if (context_lock != nullptr) cuvid->cuvidCtxLockDestroy(context_lock);
        CuvidFunctions* functions = cuvid;
        cuvid_free_functions(&functions);
    }
};

/**
 *  @brief NV12 → interleaved-RGB UInt8 conversion of one decoded frame's @p source region into its
 *      @b [height,width,3] destination slice, BT.601 limited-range coefficients.
 *
 *  __grid_size__ grid-stride over the frame's @c height · width pixels; no dynamic shared memory.
 *  NVDEC surfaces are pitch-strided ( @p pitch >= width ), and the shared-pitch chroma plane sits
 *  apart from luma; the destination is tightly packed at @c width · 3 . Luma is sampled bilinearly
 *  and chroma at the nearest sample, so a @p source of the destination's own extent copies exactly.
 */
static __global__ void nv12_to_interleaved_rgb_kernel_(util::pixel_t const* nv12_luma, util::pixel_t const* nv12_chroma,
                                                       util::pixel_t* rgb_out, std::size_t height, std::size_t width,
                                                       std::size_t pitch, um::crop_t source) {
    std::size_t const total_pixels = height * width;
    std::size_t const stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;
    float const row_scale = static_cast<float>(source.height) / static_cast<float>(height);
    float const column_scale = static_cast<float>(source.width) / static_cast<float>(width);
    nk::tensor_view<util::pixel_t, 2> const luma_plane {
        nv12_luma, std::array<std::size_t, 2> {source.y + source.height, source.x + source.width},
        std::array<std::ptrdiff_t, 2> {static_cast<std::ptrdiff_t>(pitch), 1}};
    for (std::size_t pixel_index = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         pixel_index < total_pixels; pixel_index += stride) {
        std::size_t const pixel_row = pixel_index / width;
        std::size_t const pixel_column = pixel_index - pixel_row * width;
        float const source_row = std::fmin(std::fmax((pixel_row + 0.5f) * row_scale - 0.5f, 0.0f), source.height - 1.0f);
        float const source_column =
            std::fmin(std::fmax((pixel_column + 0.5f) * column_scale - 0.5f, 0.0f), source.width - 1.0f);
        std::size_t const top = static_cast<std::size_t>(source_row), left = static_cast<std::size_t>(source_column);
        std::size_t const bottom = fu::min_of<std::size_t>(top + 1u, source.height - 1u);
        std::size_t const right = fu::min_of<std::size_t>(left + 1u, source.width - 1u);
        float const down = source_row - top, across = source_column - left;
        auto sample = [&](std::size_t row, std::size_t column) noexcept {
            return static_cast<float>(luma_plane[source.y + row, source.x + column]);
        };
        float const sampled = (sample(top, left) * (1.0f - across) + sample(top, right) * across) * (1.0f - down) +
                              (sample(bottom, left) * (1.0f - across) + sample(bottom, right) * across) * down;
        std::size_t const chroma_offset = ((source.y + __float2uint_rn(source_row)) >> 1u) * pitch +
                                          ((source.x + __float2uint_rn(source_column)) >> 1u) * 2u;
        float const luma = 1.164383f * (sampled - 16.0f);
        float const chroma_blue = static_cast<float>(nv12_chroma[chroma_offset + 0u]) - 128.0f;
        float const chroma_red = static_cast<float>(nv12_chroma[chroma_offset + 1u]) - 128.0f;
        auto clamp_to_uint8 = [](float value) -> pixel_t {
            return static_cast<util::pixel_t>(__float2int_rn(std::fmin(std::fmax(value, 0.0f), 255.0f)));
        };
        util::pixel_t* destination = rgb_out + pixel_index * 3u;
        destination[0] = clamp_to_uint8(luma + 1.792741f * chroma_red);
        destination[1] = clamp_to_uint8(luma - 0.213249f * chroma_blue - 0.532909f * chroma_red);
        destination[2] = clamp_to_uint8(luma + 2.112402f * chroma_blue);
    }
}

/** Per-job source bookkeeping for the sub-row tube scatter — one entry per (clip,representation)
 *  segment. Its sampled frames live in its decode-group buffer at @c frames_offset , at this
 *  segment's @c (pr · P,pc · P) spatial target, and its tubes land at
 *  @b (dest_row,dest_column_begin) in the batch grid. A dropped/short segment holds @c length==0
 *  and contributes nothing. */
struct tile_job_t {

    /** Element offset of this job's decode-group buffer in the shared frame scratch — the group
     *  holds the segment's sampled frames at its @c (pr · P,pc · P) spatial target. */
    util::u64_t frames_offset;

    /** The segment's column span = @c temporal_groups · patch_rows · patch_cols ;
     *  0 means dropped/short. */
    util::u32_t length;

    /** The grid row this segment lands in: @c segment_offset / columns_per_row . */
    util::u32_t dest_row;

    /** The first grid column of this segment's span: @c segment_offset % columns_per_row . */
    util::u32_t dest_column_begin;

    /** Spatial patch rows of this segment's factorization — the tile kernel's inner geometry. */
    util::u16_t patch_rows;

    /** Spatial patch columns of this segment's factorization — the tile kernel's inner geometry. */
    util::u16_t patch_cols;
};

/** Least @p index in @c [0,count] with @c prefix[index] > @p value — an in-register upper_bound so
 *  each output element finds its job in @c O(log jobs) . Zero-length jobs leave equal consecutive
 *  prefixes and so are never selected as an owner. */
[[nodiscard]] static __device__ util::u32_t upper_bound_prefix_(util::u64_t const* prefix, util::u32_t count,
                                                                util::u64_t value) noexcept {
    util::u32_t low = 0, high = count;
    while (low < high) {
        util::u32_t const mid = low + ((high - low) >> 1u);
        if (prefix[mid] <= value) low = mid + 1u;
        else high = mid;
    }
    return low;
}

/**
 *  @brief Scatter every segment's tubes, drawn from its clip's shared decode-group buffer
 *      @b [frames,pr·P,pc·P,C], into the batch tube grid
 *      @b [rows,columns_per_row,tube_frames,P,P,C] at the segment's
 *      @c [dest_column_begin,dest_column_begin+length) cells of row @c dest_row .
 *
 *  A segment's column is <tt>(tg · pr + patch_row) · pc + patch_col</tt> , and its tube frame @c t is the
 *  group buffer's frame <tt>tg · tube_frames + t</tt> . NVDEC already sampled and scaled each frame to the
 *  <tt>(pc · P,pr · P)</tt> target, so this is a pure gather; a short clip's missing frames and every
 *  unwritten grid cell stay PAD-zero (the grid is memset ahead of this on the same stream).
 *
 *  __grid_size__ grid-stride over the union of every job's output elements; each element
 *  locates its job by an upper_bound on the contiguous @p element_prefix @b [job_count+1] . No
 *  dynamic shared memory.
 */
static __global__ void tile_tubes_kernel_(util::pixel_t* tiled, util::pixel_t const* frames, tile_job_t const* jobs,
                                          util::u64_t const* element_prefix, util::u32_t job_count,
                                          util::u32_t columns_per_row, util::u32_t tube_frames, util::u32_t patch_size,
                                          util::u32_t channels) {
    util::u64_t const total_elements = element_prefix[job_count];
    std::size_t const stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;
    for (util::u64_t element = static_cast<util::u64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         element < total_elements; element += stride) {
        // upper_bound returns the first prefix strictly greater than `element`; the owning job is
        // the one before it.
        util::u32_t const upper = upper_bound_prefix_(element_prefix, job_count, element);
        util::u32_t const job = upper == 0u ? 0u : upper - 1u;
        tile_job_t const info = jobs[job];
        if (info.length == 0u) continue;
        util::u64_t local = element - element_prefix[job];
        util::u32_t const channel = static_cast<util::u32_t>(local % channels);
        local /= channels;
        util::u32_t const patch_x = static_cast<util::u32_t>(local % patch_size);
        local /= patch_size;
        util::u32_t const patch_y = static_cast<util::u32_t>(local % patch_size);
        local /= patch_size;
        util::u32_t const tube_frame = static_cast<util::u32_t>(local % tube_frames);
        local /= tube_frames;
        util::u32_t const column = static_cast<util::u32_t>(local); // in [0,length)
        util::u32_t const patch_rows = info.patch_rows;
        util::u32_t const patch_cols = info.patch_cols;
        util::u32_t const spatial = patch_rows * patch_cols;
        util::u32_t const temporal_group = column / spatial;
        util::u32_t const spatial_index = column - temporal_group * spatial;
        util::u32_t const patch_row = spatial_index / patch_cols;
        util::u32_t const patch_col = spatial_index - patch_row * patch_cols;
        std::size_t const source_frame = static_cast<std::size_t>(temporal_group) * tube_frames + tube_frame;
        std::size_t const frame_width = static_cast<std::size_t>(patch_cols) * patch_size;
        std::size_t const frame_pixels = static_cast<std::size_t>(patch_rows) * patch_size * frame_width;
        std::size_t const source_y = static_cast<std::size_t>(patch_row) * patch_size + patch_y;
        std::size_t const source_x = static_cast<std::size_t>(patch_col) * patch_size + patch_x;
        std::size_t const source = info.frames_offset +
                                   (source_frame * frame_pixels + source_y * frame_width + source_x) * channels +
                                   channel;
        std::size_t const grid_column = static_cast<std::size_t>(info.dest_column_begin) + column;
        std::size_t const cell = static_cast<std::size_t>(info.dest_row) * columns_per_row + grid_column;
        std::size_t const destination = ((cell * tube_frames + tube_frame) * patch_size + patch_y) * patch_size *
                                            channels +
                                        static_cast<std::size_t>(patch_x) * channels + channel;
        tiled[destination] = frames[source];
    }
}

/** Map a resolved codec onto the NVDEC codec enum. */
[[nodiscard]] static cudaVideoCodec to_nvdec_codec(video_codec_t codec) noexcept {
    switch (codec) {
    case video_codec_t::h264_k: return cudaVideoCodec_H264;
    case video_codec_t::h265_k: return cudaVideoCodec_HEVC;
    case video_codec_t::vp9_k: return cudaVideoCodec_VP9;
    case video_codec_t::av1_k: return cudaVideoCodec_AV1;
    case video_codec_t::mpeg2_k: return cudaVideoCodec_MPEG2;
    case video_codec_t::mpeg4_k: return cudaVideoCodec_MPEG4;
    case video_codec_t::vc1_k: return cudaVideoCodec_VC1;
    }
    return cudaVideoCodec_H264;
}

/** Baseline decode-surface count — covers the reordering depth of the mainstream profiles when a
 *  stream's own @c min_num_decode_surfaces is smaller. */
inline constexpr int default_decode_surface_count_k = 20;

/** The one decoder-create recipe: 8-bit NV12 4:2:0, scaling each coded frame to the
 *  clip's grid target. */
[[nodiscard]] static CUVIDDECODECREATEINFO make_decoder_create_info(
    cudaVideoCodec codec, cudaVideoChromaFormat chroma, CUvideoctxlock context_lock, unsigned long coded_width,
    unsigned long coded_height, unsigned long target_width, unsigned long target_height, unsigned long max_width,
    unsigned long max_height) noexcept {
    CUVIDDECODECREATEINFO create_info {};
    create_info.CodecType = codec;
    create_info.ChromaFormat = chroma;
    create_info.OutputFormat = cudaVideoSurfaceFormat_NV12;
    create_info.bitDepthMinus8 = 0;
    create_info.DeinterlaceMode = cudaVideoDeinterlaceMode_Weave;
    create_info.ulNumOutputSurfaces = 2u;
    create_info.ulCreationFlags = cudaVideoCreate_PreferCUVID;
    create_info.ulNumDecodeSurfaces = default_decode_surface_count_k;
    create_info.vidLock = context_lock;
    create_info.ulWidth = coded_width;
    create_info.ulHeight = coded_height;
    create_info.ulMaxWidth = max_width;
    create_info.ulMaxHeight = max_height;
    create_info.ulTargetWidth = target_width;
    create_info.ulTargetHeight = target_height;
    return create_info;
}

/** NVDEC sequence callback: reject non-8-bit / non-4:2:0 streams, else point this engine's
 *  codec-entry decoder at the clip's coded extent and grid target — in place when the clip fits the
 *  decoder, through a new decoder grown to cover it otherwise. */
extern "C" int CUDAAPI on_video_sequence(void* user_data, CUVIDEOFORMAT* format) noexcept {
    auto* engine = static_cast<nvdec_engine_t*>(user_data);
    if (engine == nullptr || engine->current == nullptr || format == nullptr) return 0;
    video_decode_context_t* context = engine->current;
    if (format->bit_depth_luma_minus8 != 0 || format->bit_depth_chroma_minus8 != 0 ||
        format->chroma_format != cudaVideoChromaFormat_420) {
        context->status = util::status_code_t::unsupported_k;
        return 0;
    }
    codec_entry_t& entry = engine->entries[static_cast<std::size_t>(context->codec)];
    // NVDEC scales and reconfigures only these codecs; the others map at their coded extent and
    // the conversion scales.
    bool const resizable = context->codec == video_codec_t::h264_k || context->codec == video_codec_t::h265_k ||
                           context->codec == video_codec_t::vp9_k || context->codec == video_codec_t::av1_k;
    unsigned long const target_width = resizable ? context->width : format->coded_width;
    unsigned long const target_height = resizable ? context->height : format->coded_height;
    context->mapped_height = target_height;
    context->source = resizable ? um::crop_t {0u, 0u, static_cast<util::u32_t>(context->width),
                                              static_cast<util::u32_t>(context->height)}
                                : um::crop_t {static_cast<util::u32_t>(format->display_area.left),
                                              static_cast<util::u32_t>(format->display_area.top),
                                              static_cast<util::u32_t>(format->display_area.right -
                                                                       format->display_area.left),
                                              static_cast<util::u32_t>(format->display_area.bottom -
                                                                       format->display_area.top)};
    // Honor the stream's minimum DPB depth — high-reference HEVC / AV1 needs more surfaces than the
    // baseline, and a decoder built below `min_num_decode_surfaces` faults. Cap at the ceiling the
    // engine's parser was built to index so decoder and parser never disagree.
    unsigned long const decode_surfaces = fu::min_of<unsigned long>(
        fu::max_of<unsigned long>(default_decode_surface_count_k, format->min_num_decode_surfaces),
        nvdec_max_decode_surfaces_k);
    if (resizable && entry.decoder != nullptr && format->coded_width <= entry.max_width &&
        format->coded_height <= entry.max_height && decode_surfaces <= entry.decode_surfaces) {
        CUVIDRECONFIGUREDECODERINFO reconfigure {};
        reconfigure.ulWidth = format->coded_width;
        reconfigure.ulHeight = format->coded_height;
        reconfigure.ulTargetWidth = static_cast<unsigned int>(target_width);
        reconfigure.ulTargetHeight = static_cast<unsigned int>(target_height);
        reconfigure.ulNumDecodeSurfaces = static_cast<unsigned int>(entry.decode_surfaces);
        if (engine->cuvid->cuvidReconfigureDecoder(entry.decoder, &reconfigure) == CUDA_SUCCESS)
            return static_cast<int>(entry.decode_surfaces);
    }
    if (entry.decoder != nullptr) {
        engine->cuvid->cuvidDestroyDecoder(entry.decoder);
        entry.decoder = nullptr;
    }
    CUVIDDECODECAPS caps {};
    caps.eCodecType = to_nvdec_codec(context->codec);
    caps.eChromaFormat = format->chroma_format;
    caps.nBitDepthMinus8 = format->bit_depth_luma_minus8;
    if (engine->cuvid->cuvidGetDecoderCaps(&caps) != CUDA_SUCCESS || !caps.bIsSupported ||
        format->coded_width > caps.nMaxWidth || format->coded_height > caps.nMaxHeight) {
        context->status = util::status_code_t::unsupported_k;
        return 0;
    }
    entry.max_width = resizable ? fu::max_of<unsigned long>(entry.max_width, format->coded_width) : format->coded_width;
    entry.max_height = resizable ? fu::max_of<unsigned long>(entry.max_height, format->coded_height)
                                 : format->coded_height;
    entry.decode_surfaces = fu::max_of(entry.decode_surfaces, decode_surfaces);
    CUVIDDECODECREATEINFO create_info = make_decoder_create_info(
        to_nvdec_codec(context->codec), format->chroma_format, engine->context_lock, format->coded_width,
        format->coded_height, target_width, target_height, entry.max_width, entry.max_height);
    create_info.ulNumDecodeSurfaces = entry.decode_surfaces;
    if (engine->cuvid->cuvidCreateDecoder(&entry.decoder, &create_info) != CUDA_SUCCESS) {
        entry = codec_entry_t {entry.parser};
        context->status = util::status_code_t::device_k;
        return 0;
    }
    return static_cast<int>(entry.decode_surfaces);
}

/** NVDEC decode callback: schedule the picture, unless nothing references it and the sampler
 *  will not display it. */
extern "C" int CUDAAPI on_picture_decode(void* user_data, CUVIDPICPARAMS* params) noexcept {
    auto* engine = static_cast<nvdec_engine_t*>(user_data);
    if (engine == nullptr || engine->current == nullptr) return 0;
    video_decode_context_t* context = engine->current;
    codec_entry_t& entry = engine->entries[static_cast<std::size_t>(context->codec)];
    if (entry.decoder == nullptr) return 0;
    // A field pair is one frame, and one packet, in decode order.
    util::u32_t const frame = params->second_field && context->pictures != 0 ? context->pictures - 1u
                                                                              : context->pictures++;
    if (context->skips && frame < context->display_order.size() && params->CurrPicIdx >= 0 &&
        params->CurrPicIdx < nvdec_max_decode_surfaces_k) {
        util::u32_t const shown = context->display_order[frame];
        context->surface_display[params->CurrPicIdx] = shown;
        if (!params->ref_pic_flag &&
            !um::video_frame_sampled(shown, static_cast<util::u32_t>(context->frames_requested),
                                     context->source_frames, context->frame_stride))
            return 1;
    }
    if (engine->cuvid->cuvidDecodePicture(entry.decoder, params) != CUDA_SUCCESS) {
        engine->current->status = util::status_code_t::device_k;
        return 0;
    }
    return 1;
}

/** NVDEC display callback: for a sampled frame, map the NV12 surface, launch its interleaved-RGB
 *  conversion onto the engine's stream, unmap. */
extern "C" int CUDAAPI on_picture_display(void* user_data, CUVIDPARSERDISPINFO* display_info) noexcept {
    auto* engine = static_cast<nvdec_engine_t*>(user_data);
    if (engine == nullptr || engine->current == nullptr) return 0;
    video_decode_context_t* context = engine->current;
    codec_entry_t& entry = engine->entries[static_cast<std::size_t>(context->codec)];
    if (entry.decoder == nullptr) return 0;
    if (context->frames_decoded >= context->frames_requested) return 1;
    util::u32_t const displayed = context->frames_displayed++;
    if (context->skips && display_info->picture_index >= 0 &&
        display_info->picture_index < nvdec_max_decode_surfaces_k &&
        context->surface_display[display_info->picture_index] != displayed)
        context->misordered = true;
    if (displayed != um::video_sampled_frame(static_cast<util::u32_t>(context->frames_decoded),
                                             static_cast<util::u32_t>(context->frames_requested),
                                             context->source_frames, context->frame_stride))
        return 1;

    CUVIDPROCPARAMS proc_params {};
    proc_params.progressive_frame = display_info->progressive_frame;
    proc_params.second_field = display_info->repeat_first_field + 1;
    proc_params.top_field_first = display_info->top_field_first;
    proc_params.unpaired_field = display_info->repeat_first_field < 0;
    proc_params.output_stream = util::native_stream(*context->stream);

    unsigned long long nv12_pointer = 0;
    unsigned int nv12_pitch = 0;
    if (engine->cuvid->cuvidMapVideoFrame(entry.decoder, display_info->picture_index, &nv12_pointer, &nv12_pitch,
                                          &proc_params) != CUDA_SUCCESS) {
        context->status = util::status_code_t::device_k;
        return 0;
    }
    util::pixel_t const* nv12_luma = util::device_pointer<util::pixel_t const>(nv12_pointer);
    util::pixel_t const* nv12_chroma = nv12_luma + static_cast<std::size_t>(nv12_pitch) * context->mapped_height;
    std::size_t const per_frame_pixels = context->height * context->width;
    util::pixel_t* frame_destination = context->frames.data() + context->frames_decoded * per_frame_pixels * 3u;
    util::expected_t launched = util::launch_kernel(
        &nv12_to_interleaved_rgb_kernel_, dim3 {util::grid_size_for(per_frame_pixels), 1u, 1u},
        dim3 {util::kernel_block_size_default_k, 1u, 1u}, *context->stream, nv12_luma, nv12_chroma, frame_destination,
        context->height, context->width, static_cast<std::size_t>(nv12_pitch), context->source);
    // The RGB read and the mapped surface both live on `context->stream`; unmap only returns
    // cuvid's host-side surface handle, whose device reuse is re-enqueued behind this kernel on the
    // SAME stream. Serial per-engine stream order is therefore the fence against surface recycling
    // — do NOT move this launch to another stream.
    engine->cuvid->cuvidUnmapVideoFrame(entry.decoder, nv12_pointer);
    if (!launched) {
        context->status = launched.status_;
        return 0;
    }
    ++context->frames_decoded;
    return 1;
}

/** The @c unsigned @c char payload pointer NVDEC's parser reads @p bytes through. */
[[nodiscard]] static unsigned char const* cuvid_payload_(util::b8_t const* bytes) noexcept {
    return reinterpret_cast<unsigned char const*>(bytes); // vendor-boundary: NVDEC reads `unsigned char`
}

/** Feed an AV1 low-overhead OBU stream to the parser one temporal unit at a time — submitting the
 *  whole clip at once faults inside libnvcuvid after the first frame. */
[[nodiscard]] static CUresult feed_av1_temporal_units(CuvidFunctions* cuvid, CUvideoparser parser,
                                                      util::bytes_view_t stream) noexcept {
    auto feed_unit = [&](std::size_t begin, std::size_t end, unsigned long flags) -> CUresult {
        if (end <= begin) return CUDA_SUCCESS;
        CUVIDSOURCEDATAPACKET packet {};
        packet.payload = cuvid_payload_(stream.data() + begin);
        packet.payload_size = static_cast<unsigned long>(end - begin);
        packet.flags = flags;
        return cuvid->cuvidParseVideoData(parser, &packet);
    };
    std::size_t temporal_unit_start = 0;
    std::size_t offset = 0;
    while (offset < stream.size()) {
        util::u8_t const obu_header = std::to_integer<util::u8_t>(stream[offset]);
        util::u8_t const obu_type = (obu_header >> 3u) & 0x0Fu;
        bool const has_extension = ((obu_header >> 2u) & 0x01u) != 0u;
        bool const has_size_field = ((obu_header >> 1u) & 0x01u) != 0u;
        std::size_t cursor = offset + 1u + (has_extension ? 1u : 0u);
        if (!has_size_field || cursor > stream.size()) return CUDA_ERROR_INVALID_VALUE;
        std::size_t obu_size = 0;
        std::size_t shift = 0;
        bool size_complete = false;
        while (cursor < stream.size() && shift < 56u) {
            util::u8_t const leb_byte = std::to_integer<util::u8_t>(stream[cursor++]);
            obu_size |= static_cast<std::size_t>(leb_byte & 0x7Fu) << shift;
            if ((leb_byte & 0x80u) == 0u) {
                size_complete = true;
                break;
            }
            shift += 7u;
        }
        std::size_t const obu_end = cursor + obu_size;
        if (!size_complete || obu_end > stream.size()) return CUDA_ERROR_INVALID_VALUE;
        if (obu_type == 2u && offset != temporal_unit_start) {
            if (CUresult status = feed_unit(temporal_unit_start, offset, 0u); status != CUDA_SUCCESS) return status;
            temporal_unit_start = offset;
        }
        offset = obu_end;
    }
    return feed_unit(temporal_unit_start, stream.size(), CUVID_PKT_ENDOFSTREAM);
}

#pragma region Host Container Demux

/** Build the parser for @p codec 's entry in @p engine on first use — @c pUserData is the engine so
 *  the callbacks reach its entries and in-flight context. */
[[nodiscard]] static util::expected_t ensure_parser(nvdec_engine_t& engine, video_codec_t codec) noexcept {
    codec_entry_t& entry = engine.entries[static_cast<std::size_t>(codec)];
    if (entry.parser != nullptr) return {};
    CUVIDPARSERPARAMS parser_params {};
    parser_params.CodecType = to_nvdec_codec(codec);
    parser_params.ulMaxNumDecodeSurfaces = nvdec_max_decode_surfaces_k;
    parser_params.ulMaxDisplayDelay = 0;
    parser_params.pUserData = &engine;
    parser_params.pfnSequenceCallback = &on_video_sequence;
    parser_params.pfnDecodePicture = &on_picture_decode;
    parser_params.pfnDisplayPicture = &on_picture_display;
    if (engine.cuvid->cuvidCreateVideoParser(&entry.parser, &parser_params) != CUDA_SUCCESS) {
        entry.parser = nullptr;
        return util::expected_t::fail(util::status_code_t::device_k, "NVDEC parser creation failed (codec {})",
                                      static_cast<int>(codec));
    }
    return {};
}

/** The feed granularity of the interleaved decode drive — small enough that no single parse call
 *  monopolizes the one host thread, so decode work stays submitted across every engine at once.
 *  Measured on a 7-engine H100: a whole-clip-per-call feed uses one engine and runs slower than a
 *  single decoder, while 64 KB chunks reach ~6x — near the engine count. */
inline constexpr std::size_t nvdec_feed_chunk_bytes_k = 64u * 1024u;

nvdec_session_t::nvdec_session_t() noexcept = default;
nvdec_session_t::nvdec_session_t(util::allocated_pointer<nvdec_state_t, st::default_allocator_t> state) noexcept
    : state_(std::move(state)) {}
nvdec_session_t::nvdec_session_t(nvdec_session_t&&) noexcept = default;
nvdec_session_t& nvdec_session_t::operator=(nvdec_session_t&&) noexcept = default;
nvdec_session_t::~nvdec_session_t() noexcept = default;

util::expected<nvdec_session_t> nvdec_session_t::make(nvdec_config_t config) noexcept {
    using result_t = util::expected<nvdec_session_t>;
    // There is no runtime query for a GPU's NVDEC engine count (NVML exposes only decoder
    // utilization), so the caller — which knows the deployment GPU — states how many concurrent
    // decode engines to run. Each engine holds a real decoder with a surface pool, so this is not
    // free to over-provision; it is not defaulted.
    if (config.engine_count == 0)
        return result_t::fail(util::status_code_t::invalid_argument_k,
                              "need engine_count>0 — the concurrent decode-engine count; set it to the target GPU's " //
                              "NVDEC engine count (no runtime query for it exists)");
    util::u32_t const engine_count = config.engine_count;

    util::allocated_pointer<nvdec_state_t, st::default_allocator_t> state = util::allocate_unique<nvdec_state_t>(
        st::default_allocator_t {});
    if (state == nullptr)
        return result_t::fail(util::status_code_t::out_of_memory_k, "No room for the NVDEC session state");

    if (cuCtxGetCurrent(&state->context) != CUDA_SUCCESS || state->context == nullptr)
        return result_t::fail(util::status_code_t::invalid_argument_k, "No current CUDA context for the NVDEC session");
    if (cuvid_load_functions(&state->cuvid, nullptr) != 0 || state->cuvid == nullptr)
        return result_t::fail(util::status_code_t::device_k, "libnvcuvid dynamic load failed");
    if (state->cuvid->cuvidCtxLockCreate(&state->context_lock, state->context) != CUDA_SUCCESS)
        return result_t::fail(util::status_code_t::device_k, "NVDEC context lock creation failed");
    if (st::failed(state->engines.resize(engine_count)))
        return result_t::fail(util::status_code_t::out_of_memory_k, "NVDEC engine table allocation failed ({} engines)",
                              engine_count);
    // Alias the shared handles into each engine so the parser callbacks reach them without a
    // back-pointer; the engines own only their per-codec decoders (freed by ~nvdec_state_t). No
    // streams — decode rides the caller's stream.
    for (std::size_t engine_index = 0; engine_index != engine_count; ++engine_index) {
        nvdec_engine_t& engine = state->engines[engine_index];
        engine.cuvid = state->cuvid;
        engine.context_lock = state->context_lock;
    }
    return result_t {nvdec_session_t {std::move(state)}};
}

/** The batch grid's decode geometry, read once from the
 *  @b [rows,columns,tube_frames,P,P,C] videos span. */
struct video_grid_geometry_t {

    /** Grid rows — the number of tube rows the segments pack across. */
    util::u32_t rows = 0;

    /** Grid columns per row — a row's cell budget the token cursor never lets a segment cross. */
    util::u32_t columns = 0;

    /** Tube depth in frames — the temporal extent of one grid cell. */
    util::u32_t tube_frames = 0;

    /** Patch edge P in pixels — a cell's spatial P × P footprint. */
    util::u32_t patch_size = 0;

    /** Channel count C — fixed at 3, the NV12 → RGB conversion's output. */
    util::u32_t channels = 0;

    /** Elements per grid cell — @c tube_frames · P · P · C , the compact-frame and grid stride. */
    std::size_t per_cell = 0;
};

/** Read and validate the batch grid geometry from @p videos — the NV12 → RGB path emits exactly 3
 *  channels and the grid needs a nonzero tube depth, both hard failures. */
[[nodiscard]] static util::expected<video_grid_geometry_t> decode_geometry_(pixel_tubes_span_t videos) noexcept {
    using result_t = util::expected<video_grid_geometry_t>;
    util::u32_t const channels = static_cast<util::u32_t>(videos.extent(5));
    if (channels != 3u)
        return result_t::fail(util::status_code_t::unsupported_k,
                              "the NV12 → RGB conversion emits 3 channels, but videos wants {}", channels);
    util::u32_t const tube_frames = static_cast<util::u32_t>(videos.extent(2));
    if (tube_frames == 0)
        return result_t::fail(util::status_code_t::unsupported_k, "The video grid needs a nonzero tube depth");
    util::u32_t const patch_size = static_cast<util::u32_t>(videos.extent(3));
    video_grid_geometry_t geometry;
    geometry.rows = static_cast<util::u32_t>(videos.extent(0));
    geometry.columns = static_cast<util::u32_t>(videos.extent(1));
    geometry.tube_frames = tube_frames;
    geometry.patch_size = patch_size;
    geometry.channels = channels;
    geometry.per_cell = static_cast<std::size_t>(tube_frames) * patch_size * patch_size * channels;
    return result_t {std::move(geometry)};
}

/** One decode unit: a clip decoded once for a distinct grid and sampling, shared by every
 *  representation of that clip that lands on both. The group owns a contiguous frame buffer holding
 *  its @c frames_to_decode sampled frames at @c (patch_rows · P,patch_cols · P,C) ; the drive
 *  decodes the clip's elementary stream into it once, and each of the clip's tile jobs on it reads
 *  back through it. */
struct decode_group_t {

    /** Index of the clip whose one elementary stream this group decodes — into the
     *  demux result table. */
    util::u32_t clip;

    /** Element offset of this group's frame buffer in the shared frame scratch — the tile jobs'
     *  @c frames_offset and the frame-scratch accumulator's running total. */
    util::u64_t frames_offset;

    /** Sampled frames to decode / buffer for this group — @c temporal_groups · tube_frames . A
     *  short stream leaves the tail PAD-zero. */
    util::u32_t frames_to_decode;

    /** The representation's @c frame_stride the frames are sampled by. */
    util::u32_t frame_stride;

    /** Spatial patch rows of this group's target — NVDEC scales each frame to
     *  @c patch_rows · P tall. */
    util::u16_t patch_rows;

    /** Spatial patch columns of this group's target — NVDEC scales each frame to
     *  @c patch_cols · P wide. */
    util::u16_t patch_cols;
};

/** The host repack scan's whole output: the per-segment grid geometry (offsets/lengths/modality),
 *  the per-job tile placement and spatial factors, the output-element prefix, and the per-clip
 *  decode groups — everything the device uploads, the decode drive, and the tile stage read. Owns
 *  its scratch so one scan fills it and the later stages read spans into it. */
struct cursor_plan_t {

    /** Segment start columns @b [max_segments+1] — element @c max_segments is the packed total. */
    st::basic_vector<util::u32_t> offsets {};

    /** Per-segment column span @b [max_segments] ; 0 for a PAD, dropped, or overflowing segment. */
    st::basic_vector<util::u32_t> lengths {};

    /** Per-segment modality @b [max_segments] — @c video_k for a live segment, else
     *  @c text_k PAD. */
    st::basic_vector<modality_t> modality {};

    /** Per-job (tg,pr,pc) factor triple @b [job_count·3] — the device video-shape descriptor. */
    st::basic_vector<util::u16_t> shapes {};

    /** Per-job tile placement + spatial factors @b [job_count] — the tile kernel's source table;
     *  each job's @c frames_offset points at its clip's decode group. */
    st::basic_vector<tile_job_t> jobs {};

    /** Output-element prefix @b [job_count+1] — the tile kernel's grid-stride owner search;
     *  independent of the shared frame buffers, whose sizing lives on the decode groups. */
    st::basic_vector<util::u64_t> prefix {};

    /** The decode groups @b [group_count] — one clip decode per distinct grid and sampling. */
    st::basic_vector<decode_group_t> groups {};

    /** Per-group NVDEC callback context @b [group_count] — the drive publishes and the
     *  callbacks fill it. */
    st::basic_vector<video_decode_context_t> contexts {};

    /** Total shared-frame-buffer bytes across every decode group — the frame-scratch size. */
    util::u64_t frame_prefix = 0;
};

/** Bind clip @p clip 's job of @p sampled frames at @p grid 's spatial factors and @p frame_stride
 *  to its decode group in @p groups , appending one when none matches; returns its index. Segments
 *  run clip by clip, so only the table's tail can hold this clip's groups. */
[[nodiscard]] static util::expected<util::u32_t> bind_decode_group_(st::basic_vector<decode_group_t>& groups,
                                                                    util::u32_t clip, video_grid_t const& grid,
                                                                    util::u32_t sampled,
                                                                    util::u32_t frame_stride) noexcept {
    using result_t = util::expected<util::u32_t>;
    for (std::size_t tail = groups.size(); tail != 0 && groups[tail - 1].clip == clip; --tail) {
        decode_group_t const& group = groups[tail - 1];
        if (group.patch_rows == grid.patch_rows && group.patch_cols == grid.patch_columns &&
            group.frames_to_decode == sampled && group.frame_stride == frame_stride)
            return result_t {static_cast<util::u32_t>(tail - 1)};
    }
    decode_group_t new_group;
    new_group.clip = clip;
    // Pass 2 assigns the offset once every group's budget is known.
    new_group.frames_offset = 0;
    new_group.frames_to_decode = sampled;
    new_group.frame_stride = frame_stride;
    new_group.patch_rows = grid.patch_rows;
    new_group.patch_cols = grid.patch_columns;
    if (st::failed(groups.push_back(std::move(new_group))))
        return result_t::fail(util::status_code_t::out_of_memory_k, "No room for the video decode-group table");
    return result_t {static_cast<util::u32_t>(groups.size() - 1u)};
}

/**
 *  @brief Stage 2 — the serial token-cursor repack scan.
 *
 *  Walk every segment: derive each live (clip,representation) segment's footprint from the clip's
 *  decoded native resolution, clamped to a row ( @ref um::video_tube_grid ), jump the cursor past a
 *  row boundary it would cross, drop-with-diagnostic a segment once the grid is full, and record
 *  the segment geometry plus the per-job tile placement. Each live job binds to its clip's decode
 *  group ( @ref decode_group_t ) — one NVDEC decode per distinct grid and sampling, shared across
 *  the clip's representations that agree on both. A second pass lays the groups out in the shared
 *  frame scratch and a third resolves each job's @c frames_offset to its group's buffer. Segments
 *  past the drawn ones PAD. Returns the fully populated @ref cursor_plan_t .
 */
[[nodiscard]] static util::expected<cursor_plan_t> build_token_cursor_(
    video_grid_geometry_t const& geometry, std::span<video_batch_shape_t const> representations,
    std::span<demuxed_t const> demuxed, std::size_t max_segments) noexcept {
    using result_t = util::expected<cursor_plan_t>;
    util::u32_t const reps_count = static_cast<util::u32_t>(representations.size());
    std::size_t const job_count = demuxed.size() * reps_count;
    cursor_plan_t plan;
    st::basic_vector<util::u32_t>
        job_group; // per-job index into `plan.groups`, meaningful only where the job's length is nonzero
    if (st::failed(plan.offsets.resize(max_segments + 1u)) || st::failed(plan.lengths.resize(max_segments)) ||
        st::failed(plan.modality.resize(max_segments)) || st::failed(plan.shapes.resize(job_count * 3u)) ||
        st::failed(plan.jobs.resize(job_count)) || st::failed(plan.prefix.resize(job_count + 1u)) ||
        st::failed(job_group.resize(job_count)))
        return result_t::fail(util::status_code_t::out_of_memory_k,
                              "video geometry scratch allocation failed ({} segments)", max_segments);
    nk::tensor_span<util::u16_t, 2> const shapes {plan.shapes.data(), job_count, 3};

    util::u32_t const columns = geometry.columns;
    util::u32_t const capacity = geometry.rows * geometry.columns;
    util::u32_t const patch_size = geometry.patch_size;
    util::u32_t const tube_frames = geometry.tube_frames;
    std::size_t const per_cell = geometry.per_cell;
    util::u32_t cursor = 0;
    util::u64_t output_elements = 0; // the tile's output-element prefix — independent of the shared frame buffers
    // Pass 1: place each segment on the grid, record its tile job, and bind a live job to its
    // clip's decode group.
    for (std::size_t segment = 0; segment != max_segments; ++segment) {
        util::u32_t length = 0;
        modality_t modality = modality_t::text_k;
        if (segment < job_count) {
            // A segment/job is (clip, rep): clip = segment / reps_count, rep =
            // segment % reps_count.
            std::size_t const clip = segment / reps_count;
            video_batch_shape_t const& rep = representations[segment % reps_count];
            demuxed_t const& decoded = demuxed[clip];
            video_grid_t const grid = um::video_tube_grid(decoded.frames, decoded.extent, rep, columns);
            length = static_cast<util::u32_t>(grid.temporal_groups) * grid.patch_rows * grid.patch_columns;
            modality = modality_t::video_k;
            // Every clip owns one row from its start. `video_tube_grid` already clamped `length` to
            // one row, so a drop here means the grid ran out of rows, not an oversized clip.
            cursor = static_cast<util::u32_t>(util::divide_round_up(cursor, columns) * columns);
            if (cursor + length > capacity) {
                sz::string_t line;
                if (util::format_into(line, "uform: loaded video batch full at segment {} — dropped\n", segment)) {
                    ssize_t const written = ::write(STDERR_FILENO, line.data(), line.size());
                    (void)written;
                }
                length = 0;
            }
            shapes[segment, 0] = grid.temporal_groups;
            shapes[segment, 1] = grid.patch_rows;
            shapes[segment, 2] = grid.patch_columns;
            tile_job_t job;
            job.frames_offset = 0; // resolved in pass 3, once the group buffers have addresses
            job.length = length;
            job.dest_row = cursor / columns;
            job.dest_column_begin = cursor % columns;
            job.patch_rows = grid.patch_rows;
            job.patch_cols = grid.patch_columns;
            plan.jobs[segment] = job;
            plan.prefix[segment] = output_elements;
            output_elements += static_cast<util::u64_t>(length) * per_cell;
            util::u32_t const sampled = static_cast<util::u32_t>(grid.temporal_groups) * tube_frames;
            auto [group_index, bind_status] = length != 0u
                                                  ? bind_decode_group_(plan.groups, static_cast<util::u32_t>(clip),
                                                                       grid, sampled, rep.frame_stride)
                                                  : util::expected<util::u32_t> {0u};
            if (!bind_status) return result_t::fail(std::move(bind_status));
            job_group[segment] = group_index;
        }
        plan.offsets[segment] = cursor;
        plan.lengths[segment] = length;
        plan.modality[segment] = modality;
        cursor += length;
    }
    plan.offsets[max_segments] = cursor;
    plan.prefix[job_count] = output_elements;

    // Pass 2: lay the decode groups out contiguously in the shared frame scratch, each sized
    // to hold its frame budget at its (pr·P,pc·P,C) spatial target; the running total is the
    // whole scratch size.
    util::u64_t frame_prefix = 0;
    for (std::size_t g = 0; g != plan.groups.size(); ++g) {
        decode_group_t& group = plan.groups[g];
        group.frames_offset = frame_prefix;
        std::size_t const per_frame = static_cast<std::size_t>(group.patch_rows) * patch_size *
                                      static_cast<std::size_t>(group.patch_cols) * patch_size * geometry.channels;
        frame_prefix += static_cast<util::u64_t>(group.frames_to_decode) * per_frame;
    }
    plan.frame_prefix = frame_prefix;

    // Pass 3: the group buffers now have addresses — point each live job at its group, and size the
    // per-group context table the drive publishes and the callbacks fill.
    for (std::size_t job = 0; job != job_count; ++job)
        if (plan.jobs[job].length != 0u) plan.jobs[job].frames_offset = plan.groups[job_group[job]].frames_offset;
    if (st::failed(plan.contexts.resize(plan.groups.size())))
        return result_t::fail(util::status_code_t::out_of_memory_k,
                              "video decode context table allocation failed ({} groups)", plan.groups.size());
    return result_t {std::move(plan)};
}

/** Stage 2's device side — upload the per-segment geometry (offsets/lengths/modality) and the
 *  per-job (tg,pr,pc) descriptor to the batch's device spans, then zero the whole tube grid so PAD
 *  cells and every failed/short clip stay PAD-zero. The tile and NV12 → RGB kernels write on the
 *  same stream, so this memset is their fence — no event. */
[[nodiscard]] static util::expected_t upload_geometry_(
    cursor_plan_t const& plan, pixel_tubes_span_t videos, video_shape_span_t video_shapes,
    util::u32r1_span_t segment_offsets, util::u32r1_span_t segment_lengths, modality_span_t segment_modality,
    std::size_t job_count, std::size_t max_segments, util::executor_stream_t& stream) noexcept {
    util::expected_t uploaded = util::copy_host_to_device(
        std::span<util::u32_t const> {plan.offsets}.first(max_segments + 1u), segment_offsets, stream);
    if (uploaded)
        uploaded = util::copy_host_to_device(std::span<util::u32_t const> {plan.lengths}.first(max_segments),
                                             segment_lengths, stream);
    if (uploaded)
        uploaded = util::copy_host_to_device(std::span<modality_t const> {plan.modality}.first(max_segments),
                                             segment_modality, stream);
    nk::tensor_span<util::u16_t, 2> const job_shapes = video_shapes[nk::range(0, job_count), nk::slice];
    if (uploaded)
        uploaded = util::copy_host_to_device(std::span<util::u16_t const> {plan.shapes}.first(job_shapes.numel()),
                                             job_shapes.flatten<1>(), stream);
    if (!uploaded) return uploaded;
    return util::zero_async(videos.flatten<1>(), stream);
}

/** The interleaved decode drive's shared inputs — the engine table, the per-clip demux results, and
 *  the per-group decode targets the drive publishes onto an engine before feeding it. A bundle of
 *  views: every span of scratch the caller keeps alive across the whole drive. The decode unit is a
 *  @ref decode_group_t — one clip decoded once per distinct grid and sampling, its frames shared by
 *  that clip's representations that agree on both. */
struct decode_jobs_t {

    /** The owned NVDEC state — its engines' persistent parsers and per-clip decoders
     *  the drive feeds. */
    nvdec_state_t* state = nullptr;

    /** Per-clip demux results @b [clip_count] — the codec and Annex-B bytes, empty for
     *  a failed clip. */
    std::span<demuxed_t const> demuxed {};

    /** The decode groups @b [group_count] — each a clip decoded once to a distinct
     *  @c (pr,pc) target. */
    std::span<decode_group_t const> groups {};

    /** Per-group NVDEC callback context @b [group_count] — published on an engine, filled
     *  by the callbacks. */
    std::span<video_decode_context_t> contexts {};

    /** The shared frame scratch — group @c g lands at @c frames+groups[g].frames_offset . */
    pixel_frames_span_t frames {};

    /** Patch edge P — a group's decode target is @c patch_rows · P by @c patch_cols · P . */
    util::u32_t patch_size = 0;

    /** The caller's stream every NV12 → RGB conversion enqueues on. */
    util::executor_stream_t* stream = nullptr;
};

/** The outcome of opening one group on an engine: a chunk-fed clip is @c opened (its Annex-B tail
 *  follows), an AV1 clip is @c av1_done (its OBU temporal units were fed inline, so the engine
 *  advances), and a spent stripe is @c drained . Replaces the old empty-span return that conflated
 *  @c av1_done with @c drained . */
enum class feed_state_ : util::u8_t { opened, av1_done, drained };

/** @ref open_clip_ 's return — the feed outcome plus, when @c opened , the Annex-B
 *  tail to chunk-feed. */
struct clip_feed_t {

    /** Which of the three feed outcomes @ref open_clip_ reached. */
    feed_state_ state = feed_state_::drained;

    /** The opened group's Annex-B tail to chunk-feed; nonempty only when @c state==opened . */
    util::bytes_view_t pending {};
};

/** One engine's live position in the interleaved feed: the decode group it is on and that group's
 *  still-unsubmitted Annex-B tail. The tail empties once the group's final chunk is fed, cueing the
 *  engine to its next group. */
struct engine_cursor_t {

    /** The group index this engine is on — its @c {e,e+N,…} stripe of the decode groups. */
    std::size_t group_index = 0;

    /** The current group's Annex-B bytes still to submit; empty once the engine is drained. */
    util::bytes_view_t pending {};
};

/** Advance engine @p e to its next feedable group at/after @p group (skipping demux-failed, empty,
 *  and parser-build-failed groups), publish that group's decode context on the engine, and report
 *  the feed outcome. A non-AV1 clip returns @c opened with its Annex-B tail for the caller to
 *  chunk-feed; an AV1 clip is fed inline here (its OBU temporal units must not be split) and
 *  returns @c av1_done ; a spent stripe returns @c drained . @p group is left pointing at the group
 *  that was opened or fed inline. */
[[nodiscard]] static clip_feed_t open_clip_(decode_jobs_t& drive, std::size_t e, std::size_t& group) noexcept {
    nvdec_state_t* const state = drive.state;
    std::size_t const engine_count = state->engines.size();
    std::size_t const group_count = drive.groups.size();
    nvdec_engine_t& engine = state->engines[e];
    for (; group < group_count; group += engine_count) {
        decode_group_t const& unit = drive.groups[group];
        demuxed_t const& decoded = drive.demuxed[unit.clip];
        if (decoded.annex_b.empty() || unit.frames_to_decode == 0u) continue;
        if (!ensure_parser(engine, decoded.codec)) {
            drive.contexts[group].status = util::status_code_t::device_k;
            continue;
        }
        video_decode_context_t& context = drive.contexts[group];
        context.frames = {drive.frames.data() + unit.frames_offset, drive.frames.extent(0) - unit.frames_offset};
        context.frames_requested = unit.frames_to_decode;
        context.source_frames = decoded.frames;
        context.frame_stride = unit.frame_stride;
        context.frames_decoded = 0, context.frames_displayed = 0, context.pictures = 0;
        context.display_order = decoded.display_order;
        context.skips = !context.misordered && !decoded.display_order.empty() &&
                        (decoded.codec == video_codec_t::h264_k || decoded.codec == video_codec_t::h265_k);
        context.height = static_cast<std::size_t>(unit.patch_rows) * drive.patch_size;
        context.width = static_cast<std::size_t>(unit.patch_cols) * drive.patch_size;
        context.codec = decoded.codec;
        context.stream = drive.stream;
        engine.current = &context;
        util::bytes_view_t const bytes = decoded.annex_b;
        if (decoded.codec != video_codec_t::av1_k) return clip_feed_t {feed_state_::opened, bytes}; // chunk-fed
        CUvideoparser const parser = engine.entries[static_cast<std::size_t>(decoded.codec)].parser;
        if (feed_av1_temporal_units(engine.cuvid, parser, bytes) != CUDA_SUCCESS &&
            context.status == util::status_code_t::success_k)
            context.status = util::status_code_t::device_k;
        engine.current = nullptr; // retire the AV1 group — the caller advances and re-opens this engine
        return clip_feed_t {feed_state_::av1_done, {}};
    }
    return clip_feed_t {feed_state_::drained, {}};
}

/** Drive engine @p e forward until it opens a chunk-fed group or drains, retrying past every AV1
 *  group it decodes inline. Returns the Annex-B tail to feed — empty exactly once the engine's
 *  @c {e,e+N,…} stripe is spent. */
[[nodiscard]] static util::bytes_view_t advance_engine_(decode_jobs_t& drive, std::size_t e,
                                                        std::size_t& group) noexcept {
    for (;;) {
        clip_feed_t const feed = open_clip_(drive, e, group);
        if (feed.state == feed_state_::opened) return feed.pending;
        if (feed.state == feed_state_::drained) return {};
        group += drive.state->engines.size(); // av1_done: this AV1 group is decoded — advance and retry the engine
    }
}

/** Retire engine @p e's fed group and advance @p cursor to its next, returning whether it drained.
 *  A clip whose display order broke decodes again, every picture, before the engine moves on. */
[[nodiscard]] static bool retire_group_(decode_jobs_t& drive, std::size_t e, engine_cursor_t& cursor) noexcept {
    nvdec_engine_t& engine = drive.state->engines[e];
    if (!engine.current->misordered || !engine.current->skips) cursor.group_index += drive.state->engines.size();
    engine.current = nullptr;
    cursor.pending = advance_engine_(drive, e, cursor.group_index);
    return cursor.pending.empty();
}

/**
 *  @brief Stage 3 — decode from this single host thread, chunk-interleaved across the engines: the
 *      GPU is the master, not a thread pool.
 *
 *  Engine @c e owns groups @c {e,e+N,…} (a group is one clip decoded once for a distinct grid and
 *  sampling) and works them in order; each round feeds one @ref nvdec_feed_chunk_bytes_k chunk of
 *  every live engine's current group so decode work stays submitted across every physical NVDEC
 *  unit at once (a whole-clip-per-call feed uses only one). The decode is hardware-async and every
 *  NV12 → RGB conversion enqueues on the caller's one stream, so there are no per-engine streams,
 *  events, or workers.
 */
[[nodiscard]] static util::expected_t drive_decode_(decode_jobs_t& drive, util::executor_stream_t& stream) noexcept {
    nvdec_state_t* const state = drive.state;
    std::size_t const engine_count = state->engines.size();
    st::basic_vector<engine_cursor_t> cursors;
    if (st::failed(cursors.resize(engine_count)))
        return util::expected_t::fail(util::status_code_t::out_of_memory_k,
                                      "decode cursor allocation failed ({} engines)", engine_count);

    // Prime each engine on its stripe's first feedable group, then count the live engines once.
    // `live` only ever decrements from here — when an engine feeds its final chunk and its next
    // advance drains its stripe.
    util::u32_t live = 0;
    for (std::size_t e = 0; e != engine_count; ++e) {
        cursors[e].group_index = e;
        cursors[e].pending = advance_engine_(drive, e, cursors[e].group_index);
        live += !cursors[e].pending.empty();
    }
    while (live != 0)
        for (std::size_t e = 0; e != engine_count; ++e) {
            engine_cursor_t& cursor = cursors[e];
            if (cursor.pending.empty()) continue; // this engine drained its queue
            nvdec_engine_t& engine = state->engines[e];
            std::size_t const take = fu::min_of(nvdec_feed_chunk_bytes_k, cursor.pending.size());
            CUVIDSOURCEDATAPACKET packet {};
            packet.payload = cuvid_payload_(cursor.pending.data());
            packet.payload_size = static_cast<unsigned long>(take);
            packet.flags = take == cursor.pending.size() ? CUVID_PKT_ENDOFSTREAM : 0u; // EOS on the final chunk
            CUvideoparser const parser = engine.entries[static_cast<std::size_t>(engine.current->codec)].parser;
            engine.cuvid->cuvidParseVideoData(parser, &packet);
            cursor.pending = cursor.pending.subspan(take);
            // A clip with every requested frame ends here; the rest would decode to be dropped.
            if (!cursor.pending.empty() && engine.current->frames_decoded >= engine.current->frames_requested) {
                CUVIDSOURCEDATAPACKET end {};
                end.flags = CUVID_PKT_ENDOFSTREAM;
                engine.cuvid->cuvidParseVideoData(parser, &end);
                cursor.pending = {};
            }
            if (cursor.pending.empty()) // fed EOS — retire this group, advance to the engine's next (or drain)
                live -= retire_group_(drive, e, cursor);
        }
    return {};
}

/** A wholly black batch is a systematic failure (unsupported codec, driver fault), not graceful
 *  degradation, so fail loud when every decodable group produced no frames; a lone bad clip stays
 *  PAD-zero and the drive mark-and-continues past it. */
[[nodiscard]] static util::expected_t audit_black_batch_(std::span<demuxed_t const> demuxed,
                                                         std::span<decode_group_t const> groups,
                                                         std::span<video_decode_context_t const> contexts) noexcept {
    std::size_t const group_count = groups.size();
    std::size_t attempted = 0, produced = 0, hard_failures = 0;
    for (std::size_t group = 0; group != group_count; ++group)
        if (!demuxed[groups[group].clip].annex_b.empty() && groups[group].frames_to_decode != 0u) {
            ++attempted;
            if (contexts[group].frames_decoded != 0) ++produced;
            if (contexts[group].status != util::status_code_t::success_k) ++hard_failures;
        }
    if (attempted != 0 && produced == 0)
        return util::expected_t::fail(util::status_code_t::device_k,
                                      "every one of {} decodable clips produced no frames ({} hard decode errors)",
                                      attempted, hard_failures);
    return {};
}

/**
 *  @brief Stage 4 — scatter every job's frames into the grid at its segment
 *      placement, then synchronize.
 *
 *  Upload the per-job tile table plus the output-element prefix, launch one grid-strided tile
 *  kernel over the union of the jobs' output elements (each reading its decode-group buffer), and
 *  block until the grid is complete.
 */
[[nodiscard]] static util::expected_t tile_and_sync_(video_grid_geometry_t const& geometry, pixel_tubes_span_t videos,
                                                     util::pixel_t* frames_base, std::span<tile_job_t const> jobs,
                                                     std::span<util::u64_t const> prefix,
                                                     util::executor_stream_t& stream) noexcept {
    std::size_t const job_count = jobs.size();
    util::u64_t const output_elements = prefix[job_count]; // the tile's total output-element count, the grid's extent
    st::basic_vector<tile_job_t, util::gpu_alloc<tile_job_t>> device_jobs {
        util::gpu_alloc<tile_job_t> {util::native_stream(stream)}};
    st::basic_vector<util::u64_t, util::gpu_alloc<util::u64_t>> device_prefix {
        util::gpu_alloc<util::u64_t> {util::native_stream(stream)}};
    if (st::failed(device_jobs.resize(st::assume_uninitialized, job_count)) ||
        st::failed(device_prefix.resize(st::assume_uninitialized, job_count + 1u)))
        return util::expected_t::fail(util::status_code_t::out_of_memory_k, "No room for the tile job device");
    util::expected_t uploaded = util::copy_host_to_device<tile_job_t>(jobs, std::span<tile_job_t> {device_jobs},
                                                                      stream);
    if (uploaded)
        uploaded = util::copy_host_to_device<util::u64_t>(prefix, std::span<util::u64_t> {device_prefix}, stream);
    if (!uploaded) return uploaded;
    if (output_elements != 0)
        if (util::expected_t tiled = util::launch_kernel(
                &tile_tubes_kernel_, dim3 {util::grid_size_for(output_elements), 1u, 1u},
                dim3 {util::kernel_block_size_default_k, 1u, 1u}, stream, videos.data(), frames_base,
                device_jobs.data(), device_prefix.data(), static_cast<util::u32_t>(job_count), geometry.columns,
                geometry.tube_frames, geometry.patch_size, geometry.channels);
            !tiled)
            return tiled;
    if (cuStreamSynchronize(util::native_stream(stream)) != CUDA_SUCCESS)
        return util::expected_t::fail(util::status_code_t::device_k, "Tube tile synchronization failed");
    return {};
}

util::expected_t nvdec_session_t::decode_into(fu_pool_t pool, column_view_t clips,
                                              std::span<video_batch_shape_t const> representations,
                                              pixel_tubes_span_t videos, video_shape_span_t video_shapes,
                                              util::u32r1_span_t segment_offsets, util::u32r1_span_t segment_lengths,
                                              modality_span_t segment_modality,
                                              util::executor_stream_t& stream) noexcept {
    if (state_ == nullptr)
        return util::expected_t::fail(util::status_code_t::invalid_argument_k, "Moved-from NVDEC session");
    std::size_t const clip_count = clips.size();
    if (clip_count == 0) return {};

    // The batch's [rows,columns,tube_frames,P,P,C] tensor names the grid. A clip no longer fills a
    // whole row: each representation emits one segment whose footprint is derived from the clip's
    // decoded native (frames,width,height).
    auto [geometry, decode_status] = decode_geometry_(videos);
    if (!decode_status) return util::expected_t::fail(std::move(decode_status));

    // The loader's `fill` always hands a non-empty representations span (defaulting to the loader's
    // one shape). An empty span here is therefore a contract breach — fail loudly rather than
    // silently produce zero jobs.
    if (representations.empty())
        return util::expected_t::fail(util::status_code_t::invalid_argument_k,
                                      "decode_into requires a non-empty representations span from fill");
    // The shape is the single source of geometry; every representation must match the grid's
    // patch geometry (they vary only in frame_stride, the temporal sampling the display callback
    // reads off each representation).
    for (video_batch_shape_t const& representation : representations)
        if (representation.patch_side != geometry.patch_size || representation.tube_frames != geometry.tube_frames ||
            representation.channels != geometry.channels)
            return util::expected_t::fail(
                util::status_code_t::unsupported_k, "representation ({},{},{}) must match the video grid ({},{},{})",
                representation.patch_side, representation.tube_frames, representation.channels, geometry.patch_size,
                geometry.tube_frames, geometry.channels);
    util::u32_t const reps_count = static_cast<util::u32_t>(representations.size());
    std::size_t const job_count = clip_count * reps_count;
    std::size_t const max_segments = segment_lengths.extent(0);
    if (job_count > max_segments || segment_offsets.extent(0) < max_segments + 1u ||
        segment_modality.extent(0) < max_segments || video_shapes.extent(0) < job_count)
        return util::expected_t::fail(util::status_code_t::unsupported_k, "batch cannot hold {} segments (cap {})",
                                      job_count, max_segments);

    // Stage 1: parallel host demux over the run's pool — the one host-bound, embarrassingly
    // parallel step. A clip that fails to demux keeps an empty stream, contributes nothing,
    // and stays PAD-zero.
    st::basic_vector<demuxed_t> demuxed;
    if (st::failed(demuxed.resize(clip_count)))
        return util::expected_t::fail(util::status_code_t::out_of_memory_k,
                                      "demux result table allocation failed ({} clips)", clip_count);
    demuxed_t* const demuxed_data = demuxed.data();
    column_view_t const clips_tape = clips;
    fu::status_t const dispatched = util::for_n(
        pool, clip_count, [demuxed_data, clips_tape](std::size_t clip_index, std::size_t) noexcept {
            auto [clip, status] = um::demux_video(clips_tape[clip_index]);
            if (status) demuxed_data[clip_index] = std::move(clip);
        });
    if (fu::failed(dispatched))
        return util::expected_t::fail(util::status_from_(dispatched), "the decode pool refused {} clip demuxes",
                                      clip_count);
    std::span<demuxed_t const> const demuxed_view = std::span<demuxed_t const> {demuxed}.first(clip_count);

    // Stage 2: the token cursor — the serial repack scan writing the segment geometry plus the
    // per-job tile placement and decode parameters.
    auto [plan, build_status] = build_token_cursor_(geometry, representations, demuxed_view, max_segments);
    if (!build_status) return util::expected_t::fail(std::move(build_status));

    [[maybe_unused]] util::status_t const gpu_scope = (stream).bind();
    if (gpu_scope.failed())
        return util::expected_t::fail(util::status_code_t::device_k, "Context entry failed for the loader stream");

    if (util::expected_t staged = upload_geometry_(plan, videos, video_shapes, segment_offsets, segment_lengths,
                                                   segment_modality, job_count, max_segments, stream);
        !staged)
        return staged;

    // Shared frame scratch: one contiguous [frames_to_decode,pr·P,pc·P,C] block per decode
    // group, at `plan.groups[g].frames_offset`. Zeroed so a short clip's missing frames stay
    // PAD-zero once tiled.
    st::basic_vector<util::u8_t, util::gpu_alloc<util::u8_t>> frames {
        util::gpu_alloc<util::u8_t> {util::native_stream(stream)}};
    std::size_t const frames_bytes = static_cast<std::size_t>(plan.frame_prefix);
    if (st::failed(frames.resize(st::assume_uninitialized, frames_bytes == 0 ? 1u : frames_bytes)))
        return util::expected_t::fail(util::status_code_t::out_of_memory_k,
                                      "frame scratch allocation failed ({} bytes)", frames_bytes);
    if (util::expected_t cleared = util::zero_async<util::u8_t, 1>(std::span<util::u8_t> {frames}, stream); !cleared)
        return cleared;

    // Stage 3: decode from this single host thread, chunk-interleaved across the engines — one
    // decode per group.
    std::size_t const group_count = plan.groups.size();
    decode_jobs_t drive;
    drive.state = state_.get();
    drive.demuxed = demuxed_view;
    drive.groups = plan.groups;
    drive.contexts = std::span<video_decode_context_t> {plan.contexts}.first(group_count);
    drive.frames = pixel_frames_span_t {std::span<util::pixel_t> {frames}};
    drive.patch_size = geometry.patch_size;
    drive.stream = &stream;
    if (util::expected_t decoded = drive_decode_(drive, stream); !decoded) return decoded;

    if (util::expected_t audited = audit_black_batch_(demuxed_view, drive.groups, drive.contexts); !audited)
        return audited;

    // Stage 4: scatter every job's frames into the grid at its segment placement, then synchronize.
    return tile_and_sync_(geometry, videos, frames.data(), std::span<tile_job_t const> {plan.jobs}.first(job_count),
                          std::span<util::u64_t const> {plan.prefix}.first(job_count + 1u), stream);
}

#pragma endregion Host Container Demux

#pragma region Decode Orchestrator and Dataset Loader

util::expected_t ul::decode_videos(nvdec_session_t& nvdec, fu_pool_t pool, column_view_t tape,
                                   util::u64r1_view_t drawn_rows, std::span<video_batch_shape_t const> representations,
                                   pixel_tubes_span_t videos, video_shape_span_t video_shapes,
                                   util::u32r1_span_t segment_offsets, util::u32r1_span_t segment_lengths,
                                   modality_span_t segment_modality, util::executor_stream_t& stream) noexcept {
    std::size_t const clips = drawn_rows.size();
    if (clips == 0) return {};

    // Hop each drawn clip's container bytes device → pinned into a terminator-free tape (buffer +
    // offsets, so `tape[i]` is exactly the clip's bytes) — the demuxer's host-side source, one tape
    // type end to end rather than a caller-built table of spans. The demuxer reads by size, so no
    // clip needs a delimiter.
    st::basic_vector<util::b8_t, util::pinned_alloc<util::b8_t>> encoded;
    st::basic_vector<util::u64_t> offsets;
    std::size_t total_bytes = 0;
    for (std::size_t index = 0; index != clips; ++index) total_bytes += tape[drawn_rows[index]].size();
    if (st::failed(encoded.resize(st::assume_uninitialized, total_bytes)) || st::failed(offsets.resize(clips + 1u)))
        return util::expected_t::fail(util::status_code_t::out_of_memory_k, "clip staging allocation failed ({} bytes)",
                                      total_bytes);
    std::size_t cursor = 0;
    offsets[0] = 0;
    for (std::size_t index = 0; index != clips; ++index) {
        auto const blob = tape[drawn_rows[index]];
        if (util::expected_t hopped = util::copy_device_to_host(
                util::b8r1_view_t {blob}, util::bytes_span_t {encoded}.subspan(cursor, blob.size()), stream);
            !hopped)
            return hopped;
        cursor += blob.size();
        offsets[index + 1] = static_cast<util::u64_t>(cursor);
    }
    if (cuStreamSynchronize(util::native_stream(stream)) != CUDA_SUCCESS)
        return util::expected_t::fail(util::status_code_t::device_k, "Clip byte staging synchronization failed");

    column_view_t const pinned {util::bytes_view_t {encoded}, std::span<util::u64_t const> {offsets}};
    return nvdec.decode_into(pool, pinned, representations, videos, video_shapes, segment_offsets, segment_lengths,
                             segment_modality, stream);
}

util::expected<video_loader_parquet_t> video_loader_parquet_t::make(gpu_direct_storage_session_t& session,
                                                                    sz::string_view_t path_or_glob, util::u64_t seed,
                                                                    fu_pool_t pool,
                                                                    video_batch_shape_t video) noexcept {
    using result_t = util::expected<video_loader_parquet_t>;
    auto [paths, status] = expand_glob(path_or_glob);
    if (!status) return result_t::fail(std::move(status));

    video_loader_parquet_t loader;
    loader.storage_ = &session;
    loader.pool_ = pool;
    loader.seed_ = seed;
    loader.video_ = video;

    // Footer only, host-side: every shard's row groups, the weighted draw's table.
    std::size_t groups = 0;
    for (sz::string_t const& path : paths) {
        auto [metadata, read_status] = parquet_file_t::table_metadata(session, path);
        if (!read_status) return result_t::fail(std::move(read_status));
        if (metadata.rows == 0)
            return result_t::fail(util::status_code_t::invalid_argument_k, "shard {} is empty", path);
        if (util::expected_t appended = loader.groups_.append_shard(path, metadata); !appended)
            return result_t::fail(std::move(appended));
        groups += metadata.group_rows.size();
    }
    if (util::expected_t reserved = loader.groups_.reserve(groups); !reserved)
        return result_t::fail(std::move(reserved));
    return result_t {std::move(loader)};
}

util::expected_t video_loader_parquet_t::fill(util::executor_stream_t& gpu_stream, nvdec_session_t& decoder,
                                              video_loader_parquet_config_t config, util::u32_t gpu_rank,
                                              util::u32_t training_step,
                                              std::span<multimodal_batch_on_gpu_t> batches) noexcept {
    if (batches.empty()) return {};
    std::size_t const unroll = batches.size();
    std::size_t const rows = batches[0].videos.extent(0);
    std::size_t const columns_per_row = batches[0].videos.extent(1);
    std::size_t const max_segments = batches[0].segment_lengths.extent(0);
    if (rows == 0 || columns_per_row == 0)
        return util::expected_t::fail(util::status_code_t::unsupported_k, "Batch has no video");

    // The loader's single flat `video_batch_shape_t` is the one representation (the shape is the
    // single source of a step's geometry) — a size-1 span today, cross-product-ready for a future
    // multi-representation config. Each drawn clip emits one segment per representation, sized from
    // its decoded native resolution; conservatively budget each representation-segment at a whole
    // row so the token cursor never overflows (a small clip leaves its row slack — pack density is
    // a production-tuning knob, not a correctness one).
    std::span<video_batch_shape_t const> const representations {&video_, 1};
    std::size_t const per_clip_estimate = representations.size() * columns_per_row; // worst case: each rep fills a row
    std::size_t const clips_per_batch = fu::min_of(max_segments / representations.size(),
                                                   (rows * columns_per_row) / per_clip_estimate);
    if (clips_per_batch == 0)
        return util::expected_t::fail(util::status_code_t::unsupported_k,
                                      "the batch's {} segments / {} cells cannot hold one clip's {} representations",
                                      max_segments, rows * columns_per_row, representations.size());
    std::size_t const total_clips = unroll * clips_per_batch;

    // Row groups, drawn by their rows and keyed by (seed,step,rank), until they cover the fill;
    // from at least two shards unless the dataset is one.
    if (util::expected_t picked = groups_.draw(seed_, training_step, gpu_rank, file_draw_salt_k, total_clips, 2);
        !picked)
        return picked;
    constexpr util::splitmix64_hash_t hash {};
    auto [reservoir, status] = parquet_file_t::make(*storage_, groups_.picked_paths(),
                                                    std::span<sz::string_view_t const> {&config.clip_column, 1},
                                                    groups_.picked_groups(), gpu_stream);
    if (!status) return util::expected_t::fail(std::move(status));
    std::size_t const pooled_rows = reservoir.rows();
    if (pooled_rows < total_clips)
        return util::expected_t::fail(util::status_code_t::unsupported_k,
                                      "{} pooled rows across {} files cover fewer than the {} clips this fill needs",
                                      pooled_rows, groups_.picked_paths().size(), total_clips);

    [[maybe_unused]] util::status_t const gpu_scope = (gpu_stream).bind();
    if (gpu_scope.failed())
        return util::expected_t::fail(util::status_code_t::device_k, "Context entry failed for the loader stream");

    column_view_t const column = reservoir.column(0);
    std::size_t const offsets_count = column.size() + 1u;
    st::basic_vector<util::u64_t> reservoir_offsets;
    if (st::failed(reservoir_offsets.resize(st::assume_uninitialized, offsets_count)))
        return util::expected_t::fail(util::status_code_t::out_of_memory_k,
                                      "reservoir offsets landing failed ({} rows)", pooled_rows);
    if (util::expected_t landed = util::copy_device_to_host(column.offsets, std::span<util::u64_t> {reservoir_offsets},
                                                            gpu_stream);
        !landed)
        return landed;
    if (cuStreamSynchronize(util::native_stream(gpu_stream)) != CUDA_SUCCESS)
        return util::expected_t::fail(util::status_code_t::device_k, "Reservoir offsets readback failed");

    util::u64_t const row_key = hash(seed_, gpu_rank, row_draw_salt_k);
    st::basic_vector<util::u64_t> record_indices;
    if (st::failed(record_indices.resize(st::assume_uninitialized, total_clips)))
        return util::expected_t::fail(util::status_code_t::out_of_memory_k, "row index allocation failed ({} draws)",
                                      total_clips);
    for (std::size_t index = 0; index != total_clips; ++index)
        record_indices[index] = util::epoch_permutation(row_key, util::data_epoch_t {training_step}, index,
                                                        pooled_rows);

    column_view_t const tape {column.payload, std::span<util::u64_t const> {reservoir_offsets}};
    util::u64r2_view_t const batch_records {record_indices.data(), unroll, clips_per_batch};
    for (std::size_t batch = 0; batch != unroll; ++batch) {
        multimodal_batch_on_gpu_t& loaded = batches[batch];
        if (loaded.videos.extent(0) != rows || loaded.videos.extent(1) != columns_per_row ||
            loaded.segment_lengths.extent(0) != max_segments || loaded.video_shapes.extent(0) != max_segments)
            return util::expected_t::fail(util::status_code_t::unsupported_k,
                                          "batch {} does not match the lead batch geometry", batch);
        // The whole [rows,columns,…] grid is the scatter target now — segments land across its
        // rows, not one per row.
        if (util::expected_t decoded = decode_videos(decoder, pool_, tape, batch_records[batch, nk::slice],
                                                     representations, loaded.videos.span(), loaded.video_shapes.span(),
                                                     loaded.segment_offsets.span(), loaded.segment_lengths.span(),
                                                     loaded.segment_modality.span(), gpu_stream);
            !decoded)
            return decoded;
    }
    return {};
}

#pragma endregion Decode Orchestrator and Dataset Loader
