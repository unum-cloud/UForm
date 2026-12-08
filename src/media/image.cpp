/**
 *  @file src/media/image.cpp
 *  @author Ash Vardanian
 *  @date July 4, 2026
 *  @brief Host image decoding — see the header for the contract.
 */
#include <cstring> // `std::memcpy` — the unaligned load behind `load_big_endian_`

#include <bit> // `std::byteswap`, `std::endian`

#include <png.h>         // vendor-boundary: PNG decode
#include <turbojpeg.h>   // vendor-boundary: JPEG decode with DCT scaling, reporting corrupt streams
#include <webp/decode.h> // vendor-boundary: WebP decode

#include "uform/utilities/blocking_files.hpp" // `shared_library_t` — each codec opened at first use
#include "uform/utilities/types.hpp"          // `st::basic_vector` — the decode scratch
#include "uform/media/image.hpp"

namespace um = unum::uform::media;
namespace util = unum::uform::utilities;
using namespace um;
using util::shared_library_t;

/** The image codecs' libraries, at the majors whose headers the build fetches. */
struct image_libraries_t {
    util::library_names_t png {"libpng16.so.16", "libpng16.16.dylib", "libpng16.dll", "libpng"}; // vendor-boundary
    util::library_names_t turbojpeg {"libturbojpeg.so.0", "libturbojpeg.0.dylib", "turbojpeg.dll",
                                     "jpeg-turbo"};                                        // vendor-boundary
    util::library_names_t webp {"libwebp.so.7", "libwebp.7.dylib", "libwebp.dll", "webp"}; // vendor-boundary
};
static constexpr image_libraries_t image_libraries_k {};

/** The system's libpng 1.6, opened at first use; empty where it is absent. */
struct png_library_t {
    int (*png_image_begin_read_from_memory)(png_imagep, png_const_voidp, std::size_t) = nullptr;
    int (*png_image_finish_read)(png_imagep, png_const_colorp, void*, png_int_32, void*) = nullptr;
    void (*png_image_free)(png_imagep) = nullptr;

    explicit operator bool() const noexcept { return png_image_free != nullptr; }

    static png_library_t load() noexcept {
        shared_library_t const library = shared_library_t::open(image_libraries_k.png);
        png_library_t api;
        bool const resolved = library.resolve("png_image_begin_read_from_memory",
                                              api.png_image_begin_read_from_memory) &&
                              library.resolve("png_image_finish_read", api.png_image_finish_read) &&
                              library.resolve("png_image_free", api.png_image_free);
        return resolved ? api : png_library_t {};
    }
};

/** The system's libjpeg-turbo TurboJPEG through its 2.x calls, which 2.x and 3.x both export,
 *  opened at first use; empty where it is absent. */
struct turbojpeg_library_t {
    tjhandle (*tjInitDecompress)() = nullptr;
    int (*tjDestroy)(tjhandle) = nullptr;
    char* (*tjGetErrorStr2)(tjhandle) = nullptr;
    int (*tjDecompressHeader3)(tjhandle, unsigned char const*, unsigned long, int*, int*, int*, int*) = nullptr;
    int (*tjDecompress2)(tjhandle, unsigned char const*, unsigned long, unsigned char*, int, int, int, int,
                         int) = nullptr;

    explicit operator bool() const noexcept { return tjDecompress2 != nullptr; }

    static turbojpeg_library_t load() noexcept {
        shared_library_t const library = shared_library_t::open(image_libraries_k.turbojpeg);
        turbojpeg_library_t api;
        bool const resolved = library.resolve("tjInitDecompress", api.tjInitDecompress) &&
                              library.resolve("tjDestroy", api.tjDestroy) &&
                              library.resolve("tjGetErrorStr2", api.tjGetErrorStr2) &&
                              library.resolve("tjDecompressHeader3", api.tjDecompressHeader3) &&
                              library.resolve("tjDecompress2", api.tjDecompress2);
        return resolved ? api : turbojpeg_library_t {};
    }
};

/** The system's libwebp 1.x, opened at first use; empty where it is absent. */
struct webp_library_t {
    int (*WebPGetInfo)(std::uint8_t const*, std::size_t, int*, int*) = nullptr;
    std::uint8_t* (*WebPDecodeRGBAInto)(std::uint8_t const*, std::size_t, std::uint8_t*, std::size_t, int) = nullptr;

    explicit operator bool() const noexcept { return WebPDecodeRGBAInto != nullptr; }

    static webp_library_t load() noexcept {
        shared_library_t const library = shared_library_t::open(image_libraries_k.webp);
        webp_library_t api;
        bool const resolved = library.resolve("WebPGetInfo", api.WebPGetInfo) &&
                              library.resolve("WebPDecodeRGBAInto", api.WebPDecodeRGBAInto);
        return resolved ? api : webp_library_t {};
    }
};

/** Each codec's entries, loaded once by the first caller. */
[[nodiscard]] static png_library_t const& png_() noexcept {
    static png_library_t const api = png_library_t::load();
    return api;
}
[[nodiscard]] static turbojpeg_library_t const& turbojpeg_() noexcept {
    static turbojpeg_library_t const api = turbojpeg_library_t::load();
    return api;
}
[[nodiscard]] static webp_library_t const& webp_() noexcept {
    static webp_library_t const api = webp_library_t::load();
    return api;
}

/** Load a big-endian unsigned integer from @p bytes — one unaligned load, then a byte swap on
 *  a little-endian host. */
template <typename integer_type_>
[[nodiscard]] static integer_type_ load_big_endian_(b8_t const* bytes) noexcept {
    integer_type_ value;
    std::memcpy(&value, bytes, sizeof(value));
    if constexpr (std::endian::native == std::endian::little) value = std::byteswap(value);
    return value;
}

/** The @c unsigned @c char pointer TurboJPEG, libpng and libwebp read compressed
 *  @p bytes through. */
[[nodiscard]] static unsigned char const* codec_bytes_(b8_t const* bytes) noexcept {
    return reinterpret_cast<unsigned char const*>(bytes); // vendor-boundary: the codecs read `unsigned char`
}

/** Sniff a blob's compressed format from its leading bytes — JPEG @c FFD8FF , PNG @c 89504E47 ,
 *  WebP @c "RIFF"…"WEBP" ; anything else is unknown. */
[[nodiscard]] static image_format_t sniff_format_(bytes_view_t encoded) noexcept {
    auto const byte = [encoded](std::size_t index) noexcept { return std::to_integer<u8_t>(encoded[index]); };
    std::size_t const size = encoded.size();
    if (size >= 3 && byte(0) == 0xFF && byte(1) == 0xD8 && byte(2) == 0xFF) return format_jpeg_k;
    if (size >= 8 && byte(0) == 0x89 && byte(1) == 0x50 && byte(2) == 0x4E && byte(3) == 0x47) return format_png_k;
    if (size >= 12 && byte(0) == 'R' && byte(1) == 'I' && byte(2) == 'F' && byte(3) == 'F' && byte(8) == 'W' &&
        byte(9) == 'E' && byte(10) == 'B' && byte(11) == 'P')
        return format_webp_k;
    return format_unknown_k;
}

/** A JPEG's marker walk over @p window , the blob's bytes from @p window_offset on, for a
 *  start-of-frame (SOFn): after the 2-byte segment length come precision, then height and width as
 *  big-endian UInt16. Only the frame headers have them ( @c C0..CF except DHT @c C4 , JPG @c C8 ,
 *  DAC @c CC ). The walk starts past the SOI marker at the blob's head and at the window's first
 *  marker otherwise, and a walk leaving the window returns the offset it resumes at. */
[[nodiscard]] static expected<image_probe_t> jpeg_probe_(bytes_view_t window, std::size_t window_offset) noexcept {
    b8_t const* const bytes = window.data();
    std::size_t const size = window.size();
    std::size_t offset = window_offset == 0 ? 2 : 0;
    while (offset + 9 < size) {
        if (std::to_integer<u8_t>(bytes[offset]) != 0xFF) {
            ++offset;
            continue;
        }
        u8_t const marker = std::to_integer<u8_t>(bytes[offset + 1]);
        bool const is_frame = marker >= 0xC0 && marker <= 0xCF && marker != 0xC4 && marker != 0xC8 && marker != 0xCC;
        if (!is_frame) {
            offset += 2 + load_big_endian_<u16_t>(bytes + offset + 2); // skip this marker segment
            continue;
        }
        u32_t const height = load_big_endian_<u16_t>(bytes + offset + 5);
        u32_t const width = load_big_endian_<u16_t>(bytes + offset + 7);
        if (width == 0 || height == 0)
            return expected<image_probe_t>::fail(status_code_t::invalid_argument_k,
                                                 "JPEG start-of-frame has no extent");
        return image_probe_t {format_jpeg_k, image_extent_t {width, height}, 0};
    }
    return image_probe_t {format_jpeg_k, image_extent_t {}, window_offset + offset};
}

/** A PNG's pixel extent from its IHDR — width and height are big-endian UInt32 at byte offsets 16
 *  and 20 of the signature+IHDR prologue. */
[[nodiscard]] static expected<image_extent_t> png_dimensions_(bytes_view_t encoded) noexcept {
    b8_t const* const bytes = encoded.data();
    if (encoded.size() < 24)
        return expected<image_extent_t>::fail(status_code_t::invalid_argument_k, "PNG header prefix too short");
    u32_t const width = load_big_endian_<u32_t>(bytes + 16), height = load_big_endian_<u32_t>(bytes + 20);
    if (width == 0 || height == 0)
        return expected<image_extent_t>::fail(status_code_t::invalid_argument_k, "PNG IHDR has zero extent");
    return image_extent_t {width, height};
}

/** A WebP's pixel extent — the container's canvas size via libwebp's header parser. */
[[nodiscard]] static expected<image_extent_t> webp_dimensions_(bytes_view_t encoded) noexcept {
    if (!webp_())
        return expected<image_extent_t>::fail(status_code_t::unsupported_k, "WebP needs libwebp 1.x installed");
    int width = 0, height = 0;
    if (webp_().WebPGetInfo(codec_bytes_(encoded.data()), encoded.size(), &width, &height) == 0)
        return expected<image_extent_t>::fail(status_code_t::invalid_argument_k, "Malformed WebP header");
    return image_extent_t {static_cast<u32_t>(width), static_cast<u32_t>(height)};
}

expected<image_probe_t> um::probe_image(bytes_view_t encoded, std::size_t window_offset) noexcept {
    if (window_offset != 0) return jpeg_probe_(encoded, window_offset);
    image_format_t const format = sniff_format_(encoded);
    if (format == format_unknown_k)
        return expected<image_probe_t>::fail(status_code_t::invalid_argument_k, "Unrecognized image format");
    if (format == format_jpeg_k) return jpeg_probe_(encoded, 0);
    auto [extent, status] = format == format_png_k ? png_dimensions_(encoded) : webp_dimensions_(encoded);
    if (!status) return expected<image_probe_t>::fail(std::move(status));
    return image_probe_t {format, extent, 0};
}

expected<image_plan_t> um::plan_image(bytes_view_t encoded, u32_t patch_side, u32_t columns) noexcept {
    auto [probe, status] = probe_image(encoded);
    if (!status) return expected<image_plan_t>::fail(std::move(status));
    if (probe.extent.width == 0)
        return expected<image_plan_t>::fail(status_code_t::invalid_argument_k, "No JPEG start-of-frame in the blob");
    image_plan_t plan;
    plan.format = probe.format;
    plan.native = probe.extent;
    plan.grid = image_patch_grid(ue::media_cells(ue::modality_t::image_k, columns), plan.native);
    image_extent_t const target {u32_t(plan.grid.columns) * patch_side, u32_t(plan.grid.rows) * patch_side};
    plan.scale = plan.format == format_jpeg_k ? image_decode_scale(plan.native, target) : 0u;
    plan.decoded = image_decoded_extent(plan.native, plan.scale);
    return plan;
}

/** Decode a JPEG through @p decoder into @p out with the @c 1/2ᵏ DCT scale landing exactly on its
 *  extent. TurboJPEG reports a corrupt or truncated stream where libjpeg's default error handler
 *  exits the process; @c TJPF_RGBA emits a constant 255 alpha, so a JPEG matches the RGBA grid. */
[[nodiscard]] static expected_t decode_jpeg_(tjhandle decoder, bytes_view_t encoded, pixel_image_span_t out) noexcept {
    unsigned char const* const bytes = codec_bytes_(encoded.data());
    unsigned long const size = encoded.size();
    int native_width = 0, native_height = 0, subsampling = 0, colorspace = 0;
    if (turbojpeg_().tjDecompressHeader3(decoder, bytes, size, &native_width, &native_height, &subsampling,
                                         &colorspace) != 0)
        return expected_t::fail(status_code_t::invalid_argument_k, "malformed JPEG header: {}",
                                turbojpeg_().tjGetErrorStr2(decoder));
    int const width = static_cast<int>(out.extent(1)), height = static_cast<int>(out.extent(0));
    tjscalingfactor scale {1, 1};
    for (int denominator = 1; denominator <= 8; denominator *= 2) {
        scale = {1, denominator};
        if (TJSCALED(native_width, scale) == width && TJSCALED(native_height, scale) == height) break;
    }
    if (TJSCALED(native_width, scale) != width || TJSCALED(native_height, scale) != height)
        return expected_t::fail(status_code_t::invalid_argument_k, "no DCT scale takes a {}x{} JPEG to {}x{}",
                                native_width, native_height, width, height);
    // Asked for the scaled extent, TurboJPEG picks the DCT scale that lands on it.
    if (turbojpeg_().tjDecompress2(decoder, bytes, size, out.data(), width, width * static_cast<int>(image_channels_k),
                                   height, TJPF_RGBA, 0) != 0)
        return expected_t::fail(status_code_t::invalid_argument_k, "corrupt JPEG: {}",
                                turbojpeg_().tjGetErrorStr2(decoder));
    return {};
}

expected_t um::decode_image_rgba(bytes_view_t encoded, image_format_t format, pixel_image_span_t out) noexcept {
    unsigned char const* const bytes = codec_bytes_(encoded.data());
    std::size_t const size = encoded.size();
    u32_t const height = static_cast<u32_t>(out.extent(0)), width = static_cast<u32_t>(out.extent(1));
    pixel_t* const pixels = out.data();
    std::size_t const stride = static_cast<std::size_t>(width) * image_channels_k;
    if (out.extent(2) != image_channels_k)
        return expected_t::fail(status_code_t::unsupported_k, "RGBA decode needs 4 channels, got {}", out.extent(2));
    if (format == format_webp_k) {
        if (!webp_()) return expected_t::fail(status_code_t::unsupported_k, "WebP needs libwebp 1.x installed");
        return webp_().WebPDecodeRGBAInto(bytes, size, pixels, stride * height, static_cast<int>(stride)) != nullptr
                   ? expected_t {}
                   : expected_t::fail(status_code_t::invalid_argument_k, "Corrupt WebP bitstream or extent mismatch");
    }
    if (format == format_png_k) {
        if (!png_()) return expected_t::fail(status_code_t::unsupported_k, "PNG needs libpng 1.6 installed");
        png_image image {};
        image.version = PNG_IMAGE_VERSION;
        if (png_().png_image_begin_read_from_memory(&image, bytes, size) == 0)
            return expected_t::fail(status_code_t::invalid_argument_k, "Malformed PNG header");
        bool const fits = image.width == width && image.height == height;
        image.format = PNG_FORMAT_RGBA;
        bool const ok = fits && png_().png_image_finish_read(&image, nullptr, pixels, static_cast<png_int_32>(stride),
                                                             nullptr) != 0;
        png_().png_image_free(&image);
        return ok ? expected_t {}
                  : expected_t::fail(status_code_t::invalid_argument_k, "Corrupt PNG or extent mismatch");
    }
    if (format != format_jpeg_k)
        return expected_t::fail(status_code_t::invalid_argument_k, "Unrecognized image format");
    if (!turbojpeg_())
        return expected_t::fail(status_code_t::unsupported_k, "JPEG needs libjpeg-turbo's TurboJPEG installed");
    tjhandle const decoder = turbojpeg_().tjInitDecompress();
    if (!decoder) return expected_t::fail(status_code_t::out_of_memory_k, "No room for the JPEG decoder");
    expected_t decoded = decode_jpeg_(decoder, encoded, out);
    turbojpeg_().tjDestroy(decoder);
    return decoded;
}

expected_t um::decode_image(bytes_view_t encoded, image_plan_t const& plan, pixel_patches_span_t out) noexcept {
    if (out.extent(0) != plan.grid.rows || out.extent(1) != plan.grid.columns)
        return expected_t::fail(status_code_t::unsupported_k, "cells [{},{}] do not match the planned grid [{},{}]",
                                out.extent(0), out.extent(1), plan.grid.rows, plan.grid.columns);
    std::size_t const bytes = static_cast<std::size_t>(plan.decoded.width) * plan.decoded.height * image_channels_k;
    st::basic_vector<pixel_t> decoded;
    if (st::failed(decoded.resize(st::assume_uninitialized, bytes)))
        return expected_t::fail(status_code_t::out_of_memory_k, "decoded pixel allocation failed ({} bytes)", bytes);
    pixel_image_span_t const pixels {decoded.data(), {plan.decoded.height, plan.decoded.width, image_channels_k}};
    if (expected_t decoded_rgba = decode_image_rgba(encoded, plan.format, pixels); !decoded_rgba) return decoded_rgba;
    return resize_image(
        pixel_image_view_t {decoded.data(), {plan.decoded.height, plan.decoded.width, image_channels_k}}, out);
}
