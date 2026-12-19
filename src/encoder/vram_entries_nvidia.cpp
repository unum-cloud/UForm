/**
 *  @file src/encoder/vram_entries_nvidia.cpp
 *  @author Ash Vardanian
 *  @date October 25, 2026
 *  @brief The NVIDIA entries kit @ref vram_nvidia_entries_kit_t : copies and fills through the CUDA
 *      driver, and launches by name of the kernels @c vram_kernels_nvidia.cu and
 *      @c vram_products_nvidia.cu compile device-only.
 *
 *  Compiled host-only, so no NVCC host pass registers a fatbin with the CUDA runtime, and every
 *  call goes through the driver table this unit loads at its first entry, so nothing links
 *  @c libcuda . Each device loads the bundle once, into its primary context at the first launch on
 *  it, and keeps it for the life of the process, as the runtime keeps a registered fatbin, while
 *  the fused products' bundle loads into tables its caller owns and unloads with them. Every entry
 *  runs in the current context, the primary context of the device the executor selected, where the
 *  executor also opened or adopted its stream for that device, and every allocation the executor's
 *  policies make or free lands on that device too.
 */
#include <cstdint> // `std::uintptr_t` — the operands' alignment

#include <bit> // `std::bit_cast` — device addresses

#include <numkong/capabilities.h> // `nk_capabilities_detected_cuda`, `nk_capabilities_compiled_cuda`
#include <numkong/dots/serial.h>  // `nk_cross_packed_buffer_header_t` — the packed operands' sizes

#include "uform/encoder/vram_kits.hpp" // `vram_nvidia_entries_kit_t`, `segment_layout_t`, `entries_block_threads_k`

#include "lib.hpp" // `gpu_runtime` - the driver and the bundle's tables

namespace fu = ashvardanian::forkunion;
namespace ue = unum::uform::encoder;
namespace util = unum::uform::utilities;
using namespace ue;
using util::b8_t;
using util::bytes_span_t;
using util::bytes_view_t;
using util::cuda_api_t;
using util::cuda_context_handle_t;
using util::cuda_device_address_t;
using util::cuda_function_handle_t;
using util::cuda_result_t;
using util::cuda_stream_handle_t;
using util::divide_round_up;
using util::u8_t;

/** The bundle's bytes, linked in by the assembler stub @c uform_gpu_bundle writes. */
extern "C" b8_t const uform_encoder_nvidia_bundle_start[], uform_encoder_nvidia_bundle_end[];

/** The bundle's kernels, in the order of @ref kernel_names_k . */
enum class kernel_t : std::size_t {
    fill_layout_k,
    fill_coords_k,
    gather_bytes_k,
    stage_patches_k,
    stage_frames_k,
    mrope_k,
    quantize_bf16_tokens_k,
    quantize_f32_tokens_k,
    rescale_tokens_k,
    count_k,
};

static char const* const kernel_names_k[] = {
    "uform_fill_layout_kernel",          "uform_fill_coords_kernel",         "uform_gather_bytes_kernel",
    "uform_stage_patches_kernel",        "uform_stage_frames_kernel",        "uform_mrope_kernel",
    "uform_quantize_bf16_tokens_kernel", "uform_quantize_f32_tokens_kernel", "uform_rescale_tokens_kernel",
};

/** The leading kernels of @ref kernel_names_k the bundle carries, the E4M3 ones only when kept. */
static constexpr std::size_t bundled_kernels_k = uf::encoder_dtype_compiled(uform_scalar_e4m3_k)
                                                     ? std::size(kernel_names_k)
                                                     : static_cast<std::size_t>(kernel_t::quantize_bf16_tokens_k);

/** The driver every entry calls through, the GPU runtime's; empty without one. */
[[nodiscard]] static cuda_api_t const& driver_() noexcept { return uf::gpu_drivers().cuda; }

using stream_t = vram_nvidia_entries_kit_t::stream_t;

/** Run @p enqueue on @p stream in the current context, the bound device's, and report its
 *  result. */
template <typename enqueue_type_>
[[nodiscard]] static nk_status_t in_context_(stream_t& stream, enqueue_type_ const& enqueue) noexcept {
    cuda_api_t const& driver = stream.handle.api();
    if (!driver) return nk_device_code_mismatch_k;
    return enqueue(driver, static_cast<cuda_stream_handle_t>(stream.handle)) == util::cuda_success_k
               ? nk_success_k
               : nk_device_code_mismatch_k;
}

/** Load @p bundle on @p device into @p module , and the function of each of @p names into
 *  @p into . */
[[nodiscard]] static util::status_t load_bundle_(cuda_api_t const& driver, int device, bytes_view_t bundle,
                                                 std::span<char const* const> names, util::cuda_module_t& module,
                                                 std::span<cuda_function_handle_t> into) noexcept {
    auto [loaded, status] = util::cuda_module_t::load(driver, device, bundle);
    if (status.failed()) return util::status_t {status};
    module = std::move(loaded);
    for (std::size_t index = 0; index != names.size(); ++index)
        if (!(into[index] = module.function(names[index])))
            return util::status_t {util::status_code_t::device_k, "The bundle lacks a kernel"};
    return util::status_t {};
}

/** The functions of the bundle on @p stream 's device, which its kernel tables load there on first
 *  use. */
[[nodiscard]] static cuda_result_t functions_of_(stream_t& stream,
                                                 std::span<cuda_function_handle_t const>& functions) noexcept {
    cuda_api_t const& driver = stream.handle.api();
    int const device = static_cast<int>(stream.ordinal);
    auto const load = [&](util::cuda_module_t& module, std::span<cuda_function_handle_t> into) noexcept {
        bytes_view_t const bundle {uform_encoder_nvidia_bundle_start, uform_encoder_nvidia_bundle_end};
        return load_bundle_(driver, device, bundle, std::span {kernel_names_k}.first(bundled_kernels_k), module, into);
    };
    if (!stream.kernels || stream.kernels->on(stream.ordinal, load, functions).failed())
        return util::cuda_error_no_binary_for_gpu_k;
    return util::cuda_success_k;
}

/** Launch @p kernel over @p blocks blocks of @p threads on @p stream ; each argument is passed as
 *  the exact type of the kernel's parameter, as the driver copies its bytes. */
template <typename... argument_types_>
[[nodiscard]] static nk_status_t launch_(kernel_t kernel, unsigned blocks, unsigned threads, stream_t& stream,
                                         argument_types_... arguments) noexcept {
    void* addresses[] = {static_cast<void*>(&arguments)...}; // vendor-boundary: the launch takes argument addresses
    return in_context_(stream, [&](cuda_api_t const& driver, cuda_stream_handle_t native) {
        std::span<cuda_function_handle_t const> functions;
        if (cuda_result_t const result = functions_of_(stream, functions); result != util::cuda_success_k)
            return result;
        util::cuda_launch_config_t config;
        config.grid_x = blocks, config.block_x = threads, config.stream = native;
        return driver.launch_kernel(&config, functions[std::size_t(kernel)], addresses, nullptr);
    });
}

/** The products bundle's bytes, linked in by the assembler stub @c uform_gpu_bundle writes. */
extern "C" b8_t const uform_products_nvidia_bundle_start[], uform_products_nvidia_bundle_end[];

/** The products bundle's kernels, in the order of @ref product_names_k . */
enum class product_t : std::size_t {
    swiglu_k,
    residual_k,
    qk_norm_rope_k,
    swiglu_backward_k,
    swiglu_e4m3_k,
    residual_e4m3_k,
    qk_norm_rope_e4m3_k,
};

static char const* const product_names_k[] = {
    "uform_swiglu_product_kernel",           "uform_residual_product_kernel",    "uform_qk_norm_rope_product_kernel",
    "uform_swiglu_backward_product_kernel",  "uform_swiglu_product_e4m3_kernel", "uform_residual_product_e4m3_kernel",
    "uform_qk_norm_rope_product_e4m3_kernel"};

/** The leading products of @ref product_names_k the bundle carries, with E4M3 only when kept. */
static constexpr std::size_t bundled_products_k = uf::encoder_dtype_compiled(uform_scalar_e4m3_k)
                                                      ? std::size(product_names_k)
                                                      : static_cast<std::size_t>(product_t::swiglu_e4m3_k);

/** Columns of one output tile of the fused products, as four warps of NumKong's Ampere tile own. */
static constexpr std::size_t product_tile_k = 128;

/** Threads of a fused product's block, NumKong's Ampere tile's four warps. */
static constexpr unsigned product_threads_k = 128;

/** Blocks of a fused product over @p rows rows and @p columns columns, one per output tile. */
[[nodiscard]] static unsigned product_blocks_(std::size_t rows, std::size_t columns) noexcept {
    return static_cast<unsigned>(divide_round_up(rows, product_tile_k) * (columns / product_tile_k));
}

/** Whether a packed B operand of @p packed bytes holds at least NumKong's header, and every one of
 *  @p views starts and strides its rows on 16 bytes, as the products' copies need. */
template <typename... view_types_>
[[nodiscard]] static nk_status_t product_operands_(util::b8r1_view_t packed, view_types_ const&... views) noexcept {
    if (packed.extent(0) < sizeof(nk_cross_packed_buffer_header_t)) return nk_unexpected_dimensions_k;
    std::uintptr_t const addresses = (std::bit_cast<std::uintptr_t>(packed.data()) | ... |
                                      (std::bit_cast<std::uintptr_t>(views.data()) | views.stride_bytes(0)));
    return addresses & 15 ? nk_misaligned_k : nk_success_k;
}

/** The functions of the products bundle on @p stream 's device, which @p products loads there on
 *  first use. */
[[nodiscard]] static nk_status_t product_functions_(vram_nvidia_entries_kit_t::products_t& products,
                                                    stream_t const& stream,
                                                    std::span<cuda_function_handle_t const>& functions) noexcept {
    cuda_api_t const& driver = stream.handle.api();
    int const device = static_cast<int>(stream.ordinal);
    auto const load = [&](util::cuda_module_t& module, std::span<cuda_function_handle_t> into) noexcept {
        bytes_view_t const bundle {uform_products_nvidia_bundle_start, uform_products_nvidia_bundle_end};
        return load_bundle_(driver, device, bundle, std::span {product_names_k}.first(bundled_products_k), module,
                            into);
    };
    if (!driver || products.on(stream.ordinal, load, functions).failed()) return nk_device_code_mismatch_k;
    return nk_success_k;
}

/** Launch product @p product of @p products on @p stream 's device over @p blocks blocks of
 *  NumKong's Ampere tile; each argument is passed as the exact type of the kernel's parameter. */
template <typename... argument_types_>
[[nodiscard]] static nk_status_t launch_product_(vram_nvidia_entries_kit_t::products_t& products, product_t product,
                                                 unsigned blocks, stream_t& stream,
                                                 argument_types_... arguments) noexcept {
    void* addresses[] = {static_cast<void*>(&arguments)...}; // vendor-boundary: the launch takes argument addresses
    return in_context_(stream, [&](cuda_api_t const& driver, cuda_stream_handle_t native) {
        std::span<cuda_function_handle_t const> functions;
        if (product_functions_(products, stream, functions) != nk_success_k)
            return util::cuda_error_no_binary_for_gpu_k;
        util::cuda_launch_config_t config;
        config.grid_x = blocks, config.block_x = product_threads_k, config.stream = native;
        return driver.launch_kernel(&config, functions[std::size_t(product)], addresses, nullptr);
    });
}

/** Blocks for a grid-stride walk over @p total items. */
[[nodiscard]] static unsigned stride_blocks_(std::size_t total) noexcept {
    std::size_t const blocks = divide_round_up(total, entries_block_threads_k);
    return static_cast<unsigned>(blocks == 0                          ? 1
                                 : blocks < entries_grid_blocks_max_k ? blocks
                                                                      : entries_grid_blocks_max_k);
}

nk_allocator_t ue::vram_nvidia_entries_kit_t::policy(stream_t&) noexcept {
    if (!driver_()) return {};
    // Weights live as long as their model, on no stream: a blocking allocation with the device
    // bound, and the blocking free that pairs with it
    nk_allocator_t policy {};
    policy.allocate = [](nk_size_t bytes, void*, nk_stream_t) noexcept -> void* {
        cuda_device_address_t address = 0;
        return driver_().allocate(&address, bytes) == util::cuda_success_k ? std::bit_cast<void*>(address) : nullptr;
    };
    policy.free = [](void* pointer, nk_size_t, void*, nk_stream_t) noexcept {
        [[maybe_unused]] cuda_result_t const freed = driver_().free(std::bit_cast<cuda_device_address_t>(pointer));
    };
    return policy;
}

void ue::vram_nvidia_entries_kit_t::bind(std::size_t vendor_ordinal) noexcept {
    [[maybe_unused]] cuda_result_t const bound = util::cuda_set_device(driver_(), static_cast<int>(vendor_ordinal));
}

nk_capability_t ue::vram_nvidia_entries_kit_t::capabilities_compiled(util::gpu_device_t const& device) noexcept {
    nk_capability_t compiled = 0;
    return nk_capabilities_compiled_cuda(device.vendor_ordinal, &compiled) == nk_success_k ? compiled : 0;
}

nk_status_t ue::vram_nvidia_entries_kit_t::copy(bytes_span_t target, bytes_view_t source, stream_t& stream) noexcept {
    return in_context_(stream, [&](cuda_api_t const& driver, cuda_stream_handle_t native) {
        return driver.copy_async(std::bit_cast<cuda_device_address_t>(target.data()),
                                 std::bit_cast<cuda_device_address_t>(source.data()), source.size(), native);
    });
}

nk_status_t ue::vram_nvidia_entries_kit_t::zero(bytes_span_t target, stream_t& stream) noexcept {
    return in_context_(stream, [&](cuda_api_t const& driver, cuda_stream_handle_t native) {
        return driver.fill_async(std::bit_cast<cuda_device_address_t>(target.data()), 0, target.size(), native);
    });
}

nk_status_t ue::vram_nvidia_entries_kit_t::fill_layout(u32r1_view_t lengths, u32r1_span_t packed_offsets,
                                                       u32r1_span_t pool_offsets, stream_t& stream) noexcept {
    return launch_(kernel_t::fill_layout_k, 1, 1, stream, lengths, packed_offsets, pool_offsets);
}

nk_status_t ue::vram_nvidia_entries_kit_t::fill_coords(segment_layout_t layout, nk::tensor_view<u16_t, 2> image_shapes,
                                                       nk::tensor_view<u16_t, 2> video_shapes, u32_t tube_frames,
                                                       u32_t positions, i16r2_span_t coords,
                                                       stream_t& stream) noexcept {
    return launch_(kernel_t::fill_coords_k, static_cast<unsigned>(layout.lengths.extent(0)), entries_block_threads_k,
                   stream, layout, image_shapes, video_shapes, tube_frames, positions, coords);
}

nk_status_t ue::vram_nvidia_entries_kit_t::gather_bytes(segment_layout_t layout, nk::tensor_view<token_id_t, 1> tokens,
                                                        bf16r2_view_t table, bf16r2_span_t rows,
                                                        stream_t& stream) noexcept {
    return launch_(kernel_t::gather_bytes_k, static_cast<unsigned>(layout.lengths.extent(0)), entries_block_threads_k,
                   stream, layout, tokens, table, rows);
}

nk_status_t ue::vram_nvidia_entries_kit_t::stage_patches(segment_layout_t layout, modality_t target,
                                                         nk::tensor_view<pixel_t, 3> pixels, f32r1_view_t mean,
                                                         f32r1_view_t inverse_std, bf16r2_span_t patches,
                                                         stream_t& stream) noexcept {
    nk::tensor_span<nk_bf16_t, 3> const cells {patches.data(), {patches.extent(0), pixels.extent(1), pixels.extent(2)}};
    return launch_(kernel_t::stage_patches_k, static_cast<unsigned>(layout.lengths.extent(0)), entries_block_threads_k,
                   stream, layout, target, pixels, mean, inverse_std, cells);
}

nk_status_t ue::vram_nvidia_entries_kit_t::stage_frames(segment_layout_t layout, nk::tensor_view<f32_t, 2> samples,
                                                        bf16r2_span_t frames, stream_t& stream) noexcept {
    return launch_(kernel_t::stage_frames_k, static_cast<unsigned>(layout.lengths.extent(0)), entries_block_threads_k,
                   stream, layout, samples, frames);
}

nk_status_t ue::vram_nvidia_entries_kit_t::mrope(bf16r2_span_t values, u32_t role_offset, u32_t heads, u32_t head_width,
                                                 i16r2_view_t coords, rope_grids_t angles, stream_t& stream) noexcept {
    return launch_(kernel_t::mrope_k, stride_blocks_(values.extent(0) * (head_width / 2u)), entries_block_threads_k,
                   stream, values, angles, coords, heads, head_width, role_offset);
}

nk_status_t ue::vram_nvidia_entries_kit_t::quantize_tokens_e4m3(bf16r2_view_t values, e4m3r2_span_t shadow,
                                                                f32r1_span_t token_scales, stream_t& stream) noexcept {
    if constexpr (!uf::encoder_dtype_compiled(uform_scalar_e4m3_k)) return nk_missing_kernel_k; // not in the bundle
    return launch_(kernel_t::quantize_bf16_tokens_k, static_cast<unsigned>(values.extent(0)), entries_block_threads_k,
                   stream, values, shadow, token_scales);
}

nk_status_t ue::vram_nvidia_entries_kit_t::quantize_tokens_e4m3(f32r2_view_t values, e4m3r2_span_t shadow,
                                                                f32r1_span_t token_scales, stream_t& stream) noexcept {
    if constexpr (!uf::encoder_dtype_compiled(uform_scalar_e4m3_k)) return nk_missing_kernel_k; // not in the bundle
    return launch_(kernel_t::quantize_f32_tokens_k, static_cast<unsigned>(values.extent(0)), entries_block_threads_k,
                   stream, values, shadow, token_scales);
}

nk_status_t ue::vram_nvidia_entries_kit_t::rescale_tokens(f32r2_view_t products, f32r1_view_t token_scales,
                                                          f32_t weight_descale, bf16r2_view_t residual,
                                                          bf16r2_span_t values, stream_t& stream) noexcept {
    if constexpr (!uf::encoder_dtype_compiled(uform_scalar_e4m3_k)) return nk_missing_kernel_k; // not in the bundle
    return launch_(kernel_t::rescale_tokens_k, stride_blocks_(values.extent(0) * values.extent(1)),
                   entries_block_threads_k, stream, products, token_scales, weight_descale, residual, values);
}

nk_status_t ue::vram_nvidia_entries_kit_t::load_products(products_t& products, stream_t const& stream) noexcept {
    std::span<cuda_function_handle_t const> functions;
    return product_functions_(products, stream, functions);
}

nk_status_t ue::vram_nvidia_entries_kit_t::swiglu_product_bf16(products_t& products, bf16r2_view_t a,
                                                               util::b8r1_view_t packed, bf16r2_span_t silu_up,
                                                               f32r2_span_t gate_up, stream_t& stream) noexcept {
    std::size_t const tokens = a.extent(0), features = silu_up.extent(1);
    if (silu_up.extent(0) != tokens || gate_up.extent(0) != tokens || gate_up.extent(1) != 2 * features ||
        (2 * features) % product_tile_k != 0)
        return nk_unexpected_dimensions_k;
    if (tokens == 0 || features == 0) return nk_success_k;
    if (nk_status_t const checked = product_operands_(packed, a, silu_up, gate_up); checked != nk_success_k)
        return checked;
    return launch_product_(products, product_t::swiglu_k, product_blocks_(tokens, 2 * features), stream, a, packed,
                           silu_up, gate_up);
}

nk_status_t ue::vram_nvidia_entries_kit_t::residual_product_bf16(products_t& products, bf16r2_view_t a,
                                                                 util::b8r1_view_t packed, f32r2_view_t residual,
                                                                 f32r2_span_t output, stream_t& stream) noexcept {
    std::size_t const tokens = a.extent(0), columns = output.extent(1);
    if (output.extent(0) != tokens || residual.extent(0) != tokens || residual.extent(1) != columns ||
        columns % product_tile_k != 0)
        return nk_unexpected_dimensions_k;
    if (tokens == 0 || columns == 0) return nk_success_k;
    if (nk_status_t const checked = product_operands_(packed, a, residual, output); checked != nk_success_k)
        return checked;
    return launch_product_(products, product_t::residual_k, product_blocks_(tokens, columns), stream, a, packed,
                           residual, output);
}

nk_status_t ue::vram_nvidia_entries_kit_t::qk_norm_rope_product_bf16(
    products_t& products, bf16r2_view_t a, util::b8r1_view_t packed, f32r2_view_t temporal_angles,
    f32r2_view_t height_angles, f32r2_view_t width_angles, i16r2_view_t coords, f32_t epsilon, bf16r2_span_t qkv,
    f32r2_span_t inverse_rms, stream_t& stream) noexcept {
    std::size_t const tokens = a.extent(0), heads = qkv.extent(1) / (3 * product_tile_k);
    if (qkv.extent(0) != tokens || qkv.extent(1) != 3 * heads * product_tile_k || inverse_rms.extent(0) != tokens ||
        inverse_rms.extent(1) != 2 * heads || coords.extent(0) < tokens || coords.extent(1) < 3)
        return nk_unexpected_dimensions_k;
    if (tokens == 0 || heads == 0) return nk_success_k;
    if (nk_status_t const checked = product_operands_(packed, a, qkv); checked != nk_success_k) return checked;
    return launch_product_(products, product_t::qk_norm_rope_k, product_blocks_(tokens, qkv.extent(1)), stream, a,
                           packed, rope_grids_t {temporal_angles, height_angles, width_angles}, coords, epsilon, qkv,
                           inverse_rms);
}

nk_status_t ue::vram_nvidia_entries_kit_t::swiglu_backward_product_bf16(products_t& products, bf16r2_view_t a,
                                                                        util::b8r1_view_t packed, f32r2_view_t gate_up,
                                                                        bf16r2_span_t gate_up_grad,
                                                                        stream_t& stream) noexcept {
    std::size_t const tokens = a.extent(0), features = gate_up.extent(1) / 2;
    if (gate_up.extent(0) != tokens || gate_up_grad.extent(0) != tokens || gate_up_grad.extent(1) != 2 * features ||
        features % product_tile_k != 0)
        return nk_unexpected_dimensions_k;
    if (tokens == 0 || features == 0) return nk_success_k;
    if (nk_status_t const checked = product_operands_(packed, a, gate_up, gate_up_grad); checked != nk_success_k)
        return checked;
    return launch_product_(products, product_t::swiglu_backward_k, product_blocks_(tokens, features), stream, a, packed,
                           gate_up, gate_up_grad);
}

nk_status_t ue::vram_nvidia_entries_kit_t::swiglu_product_e4m3(products_t& products, e4m3r2_view_t a,
                                                               util::b8r1_view_t packed, f32r1_view_t token_scales,
                                                               f32r1_view_t descale, bf16r2_span_t silu_up,
                                                               stream_t& stream) noexcept {
    if constexpr (!uf::encoder_dtype_compiled(uform_scalar_e4m3_k)) return nk_missing_kernel_k; // not in the bundle
    std::size_t const tokens = a.extent(0), features = silu_up.extent(1);
    if (silu_up.extent(0) != tokens || token_scales.extent(0) < tokens || descale.extent(0) != 1 ||
        (2 * features) % product_tile_k != 0)
        return nk_unexpected_dimensions_k;
    if (tokens == 0 || features == 0) return nk_success_k;
    if (nk_status_t const checked = product_operands_(packed, a, silu_up); checked != nk_success_k) return checked;
    return launch_product_(products, product_t::swiglu_e4m3_k, product_blocks_(tokens, 2 * features), stream, a, packed,
                           token_scales, descale, silu_up);
}

nk_status_t ue::vram_nvidia_entries_kit_t::residual_product_e4m3(products_t& products, e4m3r2_view_t a,
                                                                 util::b8r1_view_t packed, f32r1_view_t token_scales,
                                                                 f32r1_view_t descale, bf16r2_view_t residual,
                                                                 bf16r2_span_t output, stream_t& stream) noexcept {
    if constexpr (!uf::encoder_dtype_compiled(uform_scalar_e4m3_k)) return nk_missing_kernel_k; // not in the bundle
    std::size_t const tokens = a.extent(0), columns = output.extent(1);
    if (output.extent(0) != tokens || residual.extent(0) != tokens || residual.extent(1) != columns ||
        token_scales.extent(0) < tokens || descale.extent(0) != 1 || columns % product_tile_k != 0)
        return nk_unexpected_dimensions_k;
    if (tokens == 0 || columns == 0) return nk_success_k;
    if (nk_status_t const checked = product_operands_(packed, a, residual, output); checked != nk_success_k)
        return checked;
    return launch_product_(products, product_t::residual_e4m3_k, product_blocks_(tokens, columns), stream, a, packed,
                           token_scales, descale, residual, output);
}

nk_status_t ue::vram_nvidia_entries_kit_t::qk_norm_rope_product_e4m3(
    products_t& products, e4m3r2_view_t a, util::b8r1_view_t packed, f32r1_view_t token_scales, f32r1_view_t descale,
    f32r2_view_t temporal_angles, f32r2_view_t height_angles, f32r2_view_t width_angles, i16r2_view_t coords,
    f32_t epsilon, e4m3r2_span_t qkv, stream_t& stream) noexcept {
    if constexpr (!uf::encoder_dtype_compiled(uform_scalar_e4m3_k)) return nk_missing_kernel_k; // not in the bundle
    std::size_t const tokens = a.extent(0), heads = qkv.extent(1) / (3 * product_tile_k);
    if (qkv.extent(0) != tokens || qkv.extent(1) != 3 * heads * product_tile_k || token_scales.extent(0) < tokens ||
        descale.extent(0) != 1 || coords.extent(0) < tokens || coords.extent(1) < 3)
        return nk_unexpected_dimensions_k;
    if (tokens == 0 || heads == 0) return nk_success_k;
    if (nk_status_t const checked = product_operands_(packed, a, qkv); checked != nk_success_k) return checked;
    return launch_product_(products, product_t::qk_norm_rope_e4m3_k, product_blocks_(tokens, qkv.extent(1)), stream, a,
                           packed, token_scales, descale, rope_grids_t {temporal_angles, height_angles, width_angles},
                           coords, epsilon, qkv);
}
