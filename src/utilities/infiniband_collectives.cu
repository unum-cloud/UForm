/**
 *  @file src/utilities/infiniband_collectives.cu
 *  @author Ash Vardanian
 *  @date July 5, 2026
 *  @brief Device kernels and heavy setup/collective bodies of the InfiniBand tier declared in
 *      @ref infiniband_collectives.cuh — the translation unit compiled into the @c uform_train
 *      static library beside @ref multimem_collectives.cu and @ref optimizer.cu .
 */
#include <climits> // `PATH_MAX`
#include <cstdlib> // `::realpath` — the PCIe hierarchy above a device
#include <cstring> // `std::memcpy`, `std::memcmp`

#include <charconv> // `std::from_chars` — coordinate payload parsing

#include <cuda.h> // `cuMemGetHandleForAddressRange`, `cuMemsetD8`, `cuMemcpyHtoD`

#include <stringzilla/find.hpp> // `sz::split_characters`, `sz::partition`, `sz::strip`

#include "uform/utilities/infiniband_collectives.cuh" // the declarations these bodies define

#if UFORM_WITH_INFINIBAND
#include <unistd.h> // `::close`, `::sysconf` — dmabuf descriptors and their page granularity

#include <infiniband/mlx5dv.h> // `mlx5dv_init_obj`, `mlx5_wqe_*`, `mlx5_cqe64` — the direct-verbs layer
#include <infiniband/verbs.h>  // `ibv_context`, `ibv_pd`, `ibv_cq`, `ibv_qp` — the RC bring-up
#endif

namespace util = unum::uform::utilities;

bool util::infiniband_coordinates_t::from_text(sz::string_view_t payload,
                                               util::infiniband_coordinates_t& coordinates) noexcept {
    auto parse_number = [](sz::string_view_t token, auto& value) noexcept {
        std::from_chars_result const result = std::from_chars(token.data(), token.data() + token.size(), value);
        return result.ec == std::errc {} && result.ptr == token.data() + token.size();
    };
    sz::byteset_t const whitespaces = sz::whitespaces_set();
    bool lid_parsed = false, qpn_parsed = false, psn_parsed = false, rkey_parsed = false, addr_parsed = false,
         gid_parsed = false;
    for (sz::string_view_t line : sz::split_characters(payload, sz::newlines_set())) {
        auto [key, match, value] = sz::partition(line, ' ');
        value = sz::strip(value, whitespaces);
        if (key == "lid") lid_parsed = parse_number(value, coordinates.local_identifier);
        else if (key == "qpn") qpn_parsed = parse_number(value, coordinates.queue_pair_number);
        else if (key == "psn") psn_parsed = parse_number(value, coordinates.packet_sequence_number);
        else if (key == "rkey") rkey_parsed = parse_number(value, coordinates.remote_key);
        else if (key == "addr") addr_parsed = parse_number(value, coordinates.buffer_address);
        else if (key == "gid") {
            gid_parsed = value.size() == 2 * sizeof(coordinates.global_identifier);
            for (std::size_t byte_index = 0; gid_parsed && byte_index != sizeof(coordinates.global_identifier);
                 ++byte_index) {
                char const* pair = value.data() + 2 * byte_index;
                std::from_chars_result const result = std::from_chars(pair, pair + 2,
                                                                      coordinates.global_identifier[byte_index], 16);
                gid_parsed = result.ec == std::errc {} && result.ptr == pair + 2;
            }
        }
    }
    return lid_parsed && qpn_parsed && psn_parsed && rkey_parsed && addr_parsed && gid_parsed;
}

util::expected_t util::exchange_infiniband_coordinates(util::mesh_topology_t const& topology, sz::string_view_t key,
                                                       util::infiniband_coordinates_t const& local,
                                                       util::u32_t peer_host_domain,
                                                       util::infiniband_coordinates_t& peer,
                                                       util::f64_t timeout_seconds) noexcept {
    sz::string_t local_text;
    if (!local.to_text(local_text))
        return expected_t::fail(status_code_t::out_of_memory_k, "coordinate payload assembly failed (key={})", key);
    if (expected_t published = topology.publish_text(key, local_text.view()); !published) return published;
    sz::string_t peer_text;
    if (expected_t awaited = topology.await_text(peer_host_domain, key, peer_text, timeout_seconds); !awaited)
        return awaited;
    if (!infiniband_coordinates_t::from_text(peer_text.view(), peer))
        return expected_t::fail(status_code_t::io_k, "malformed coordinates from host_domain {} (key={}): \"{}\"",
                                peer_host_domain, key, peer_text);
    return {};
}

#if UFORM_WITH_INFINIBAND

/** Lane width of the single-block doorbell kernels; only lane 0 posts and spins. */
inline constexpr unsigned infiniband_doorbell_block_threads_k = 32u;

/**
 *  @brief Post-and-drain step of one all-reduce round: lane 0 posts this domain's shard, then the
 *      arrival flag, to the round's partner, and drains the one signaled completion.
 *
 *  The payload write is unsignaled; only the 4-byte inline flag write is signaled —
 *  exactly one completion per round is produced and drained, so the small send ring never
 *  overflows across replays.
 */
static __global__ void infiniband_allreduce_post_kernel_(util::infiniband_links_view_t links, util::u32_t round,
                                                         std::span<util::f32_t const> shard,
                                                         util::infiniband_round_view_t flag_round) {
    if (threadIdx.x != 0) return;
    util::infiniband_link_t const link = links[round];
    util::u32_t const step_parity = (flag_round[0] / static_cast<util::u32_t>(links.extent(0))) & 1u;
    util::u32_t const flag_value = flag_round[0] + round + 1u;
    util::infiniband_post_write(link.queue, shard.data(), link.local_access_key,
                                link.remote_heap_base + link.landing_offset + step_parity * link.landing_parity_stride,
                                link.remote_access_key, static_cast<util::u32_t>(shard.size_bytes()),
                                util::infiniband_signaling_t::unsignaled_k, nullptr);
    util::infiniband_post_write(link.queue, nullptr, link.local_access_key,
                                link.remote_heap_base + link.remote_flag_offset + step_parity * sizeof(util::u32_t),
                                link.remote_access_key, sizeof(util::u32_t), util::infiniband_signaling_t::signaled_k,
                                &flag_value);
    util::infiniband_drain_one(link.completion, link.wait_nanoseconds, link.fault);
}

/** Flag-wait step of one round: lane 0 acquire-spins until the inbound flag reaches the absolute
 *  target (monotonic @c >= — the flag never resets), then a system fence orders the partner's
 *  landed payload before the next kernel, propagated to the block by the closing @c __syncthreads .
 *  Traps once the spin outlasts @c link.wait_nanoseconds . */
static __global__ void infiniband_flag_wait_kernel_(util::infiniband_links_view_t links, util::u32_t round,
                                                    util::infiniband_round_view_t flag_round) {
    if (threadIdx.x == 0) {
        util::infiniband_link_t const link = links[round];
        util::u32_t const step_parity = (flag_round[0] / static_cast<util::u32_t>(links.extent(0))) & 1u;
        util::u32_t const target = flag_round[0] + round + 1u;
        util::u64_t const deadline = util::global_nanoseconds() + link.wait_nanoseconds;
        // Spin until the partner's flag write for this round lands; its payload already did.
        while (util::infiniband_load_acquire_u32(link.arrival_flag + step_parity) < target)
            if (util::global_nanoseconds() > deadline)
                util::trap_with(link.fault, util::gpu_fault_code_t::flag_deadline_k, round, target, 0u);
        __threadfence_system();
    }
    __syncthreads();
}

/** Accumulate step of one all-reduce round: fold the partner's landed shard into this domain's, one
 *  explicit round-to-nearest-even add per element — no fused-multiply-add contraction, so the
 *  SPMD-static fold order is bit-identical on every domain. The heap is symmetric with the shard at
 *  its offset 0, so the landing sits at its own offset past the shard. */
static __global__ void infiniband_accumulate_f32_kernel_(util::infiniband_links_view_t links, util::u32_t round,
                                                         std::span<util::f32_t> shard,
                                                         util::infiniband_round_view_t flag_round) {
    util::infiniband_link_t const link = links[round];
    util::u32_t const step_parity = (flag_round[0] / static_cast<util::u32_t>(links.extent(0))) & 1u;
    util::f32_t const* landing = shard.data() +
                                 (link.landing_offset + step_parity * link.landing_parity_stride) / sizeof(util::f32_t);
    std::size_t const stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;
    for (std::size_t index = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x; index < shard.size();
         index += stride)
        shard[index] = __fadd_rn(shard[index], landing[index]);
}

/**
 *  @brief Post-and-drain step of one all-gather round: lane 0 posts the contiguous run of domain
 *      blocks this domain currently holds into the partner's symmetric @c gathered buffer at the
 *      @b same byte offset, then the flag, and drains the one completion.
 *
 *  At round @c r the held run spans domains @c [base,base+2^r) with @c base=this_domain&~(2^r-1) ;
 *  symmetric buffers make identical byte offsets address identical logical cells, so the partner
 *  receives exactly the half it lacks at the right domain-major position.
 */
static __global__ void infiniband_allgather_post_kernel_(util::infiniband_links_view_t links, util::u32_t round,
                                                         util::infiniband_allgather_plan_t plan,
                                                         util::b8_t const* gathered_bytes,
                                                         util::infiniband_round_view_t flag_round) {
    if (threadIdx.x != 0) return;
    util::infiniband_link_t const link = links[round];
    // The recursive-doubling bit math keys on the link's true round; the loop index drives
    // only the table entry and the monotonic flag window. The gathered payload sits at heap
    // offset 0 on every domain — the symmetric contract — so identical byte offsets address
    // identical logical cells.
    util::u32_t const bit_round = link.round_index;
    util::u32_t const group_base = plan.this_multimem_domain & ~((1u << bit_round) - 1u);
    std::size_t const send_byte_offset = static_cast<std::size_t>(group_base) * plan.block_bytes;
    std::size_t const send_bytes = (static_cast<std::size_t>(1u) << bit_round) * plan.block_bytes;
    util::u32_t const flag_value = flag_round[0] + round + 1u;

    util::u32_t const step_parity = (flag_round[0] / static_cast<util::u32_t>(links.extent(0))) & 1u;
    util::infiniband_post_write(link.queue, gathered_bytes + send_byte_offset, link.local_access_key,
                                link.remote_heap_base + send_byte_offset, link.remote_access_key,
                                static_cast<util::u32_t>(send_bytes), util::infiniband_signaling_t::unsignaled_k,
                                nullptr);
    util::infiniband_post_write(link.queue, nullptr, link.local_access_key,
                                link.remote_heap_base + link.remote_flag_offset + step_parity * sizeof(util::u32_t),
                                link.remote_access_key, sizeof(util::u32_t), util::infiniband_signaling_t::signaled_k,
                                &flag_value);
    util::infiniband_drain_one(link.completion, link.wait_nanoseconds, link.fault);
}

/**
 *  @brief Post one all-to-all round: ship this domain's send block destined for the round's partner
 *      to that partner's landing, then a completion flag.
 *
 *  The partner is baked in @c links[round] — its @c remote_multimem_domain_index selects which send
 *  block to ship — and the symmetric heap puts each side's round landing at the same
 *  @c landing_offset , so the write needs no partner-specific arithmetic.
 *
 *  __grid_size__ @c [1,1,1] , one warp; no dynamic shared memory.
 */
static __global__ void infiniband_alltoall_post_kernel_(util::infiniband_links_view_t links, util::u32_t round,
                                                        util::infiniband_alltoall_plan_t plan,
                                                        util::b8_t const* send_bytes,
                                                        util::infiniband_round_view_t flag_round) {
    if (threadIdx.x != 0) return;
    util::infiniband_link_t const link = links[round];
    std::size_t const send_byte_offset = static_cast<std::size_t>(link.remote_multimem_domain_index) * plan.block_bytes;
    util::u32_t const step_parity = (flag_round[0] / static_cast<util::u32_t>(links.extent(0))) & 1u;
    util::u32_t const flag_value = flag_round[0] + round + 1u;

    util::infiniband_post_write(link.queue, send_bytes + send_byte_offset, link.local_access_key,
                                link.remote_heap_base + link.landing_offset + step_parity * link.landing_parity_stride,
                                link.remote_access_key, static_cast<util::u32_t>(plan.block_bytes),
                                util::infiniband_signaling_t::unsignaled_k, nullptr);
    util::infiniband_post_write(link.queue, nullptr, link.local_access_key,
                                link.remote_heap_base + link.remote_flag_offset + step_parity * sizeof(util::u32_t),
                                link.remote_access_key, sizeof(util::u32_t), util::infiniband_signaling_t::signaled_k,
                                &flag_value);
    util::infiniband_drain_one(link.completion, link.wait_nanoseconds, link.fault);
}

/** The leading 12 bytes of an IPv4-mapped IPv6 address, as a RoCEv2 GID carrying IPv4 opens. */
inline constexpr util::u8_t ipv4_mapped_prefix_k[12] = {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0xFF, 0xFF};

/** The GID table index a queue pair routes from: 0 on InfiniBand, where the LID routes, and on
 *  Ethernet the RoCEv2 entry carrying an IPv4 address, which routed rails reach; -1 otherwise. */
[[nodiscard]] static int routable_gid_index_(ibv_context* context, util::u8_t port,
                                             ibv_port_attr const& attributes) noexcept {
    if (attributes.state != IBV_PORT_ACTIVE) return -1;
    if (attributes.link_layer != IBV_LINK_LAYER_ETHERNET) return attributes.lid != 0 ? 0 : -1;
    for (int index = 0; index != attributes.gid_tbl_len; ++index) {
        ibv_gid_entry entry {};
        if (ibv_query_gid_ex(context, port, static_cast<util::u32_t>(index), &entry, 0) != 0) continue;
        if (entry.gid_type == IBV_GID_TYPE_ROCE_V2 &&
            std::memcmp(entry.gid.raw, ipv4_mapped_prefix_k, sizeof(ipv4_mapped_prefix_k)) == 0)
            return index;
    }
    return -1;
}

/** How many path components two resolved sysfs device paths share: the deeper their closest
 *  common PCIe switch, the shorter the route between the two devices. */
[[nodiscard]] static std::size_t shared_pcie_depth_(char const* first, char const* second) noexcept {
    std::size_t depth = 0;
    for (; *first != '\0' && *first == *second; ++first, ++second) depth += *first == '/';
    return depth;
}

util::expected<util::infiniband_nic_t> util::infiniband_nic_t::make(util::u32_t local_gpu_index,
                                                                    util::u8_t infiniband_port) noexcept {
    util::infiniband_nic_t nic;
    nic.port_ = infiniband_port;
    // The NIC's page registrations (`cuMemHostRegister`) are scoped to its GPU's primary context,
    // so the NIC holds one reference for its lifetime — otherwise a transient wiring stream
    // releasing the last reference resets the context and silently destroys every registration the
    // doorbell kernels still dereference.
    CUdevice paired_gpu = 0;
    if (CUresult resolved = cuDeviceGet(&paired_gpu, static_cast<int>(local_gpu_index)); resolved != CUDA_SUCCESS)
        return util::cuda_failure<util::infiniband_nic_t>(resolved, "paired GPU {} resolution failed", local_gpu_index);
    if (CUresult retained = cuDevicePrimaryCtxRetain(&nic.primary_context_, paired_gpu); retained != CUDA_SUCCESS)
        return util::cuda_failure<util::infiniband_nic_t>(retained, "primary-context retain failed (gpu={})",
                                                          local_gpu_index);
    nic.paired_gpu_ = paired_gpu;

    int pci_domain = 0, pci_bus = 0, pci_device = 0;
    CUresult located = cuDeviceGetAttribute(&pci_domain, CU_DEVICE_ATTRIBUTE_PCI_DOMAIN_ID, paired_gpu);
    if (located == CUDA_SUCCESS) located = cuDeviceGetAttribute(&pci_bus, CU_DEVICE_ATTRIBUTE_PCI_BUS_ID, paired_gpu);
    if (located == CUDA_SUCCESS)
        located = cuDeviceGetAttribute(&pci_device, CU_DEVICE_ATTRIBUTE_PCI_DEVICE_ID, paired_gpu);
    if (located != CUDA_SUCCESS)
        return util::cuda_failure<util::infiniband_nic_t>(located, "PCI address query failed (gpu={})",
                                                          local_gpu_index);
    sz::string_t gpu_link;
    char gpu_path[PATH_MAX] = {};
    if (!util::format_into(gpu_link, "/sys/bus/pci/devices/{:04x}:{:02x}:{:02x}.0", pci_domain, pci_bus, pci_device) ||
        ::realpath(gpu_link.c_str(), gpu_path) == nullptr)
        return util::expected<util::infiniband_nic_t>::fail(util::status_code_t::io_k, "GPU {} has no sysfs PCI path",
                                                            local_gpu_index);

    int device_count = 0;
    ibv_device** device_list = ibv_get_device_list(&device_count);
    if (device_list == nullptr)
        return util::expected<util::infiniband_nic_t>::fail(util::status_code_t::io_k, "No RDMA devices visible");
    // The adapter sharing the deepest PCIe switch with the GPU serves it, and among one card's
    // functions the first port that can route.
    ibv_device* chosen_device = nullptr;
    std::size_t chosen_depth = 0;
    ibv_port_attr port_attributes {};
    for (int device_index = 0; device_index != device_count; ++device_index) {
        ibv_device* const device = device_list[device_index];
        sz::string_t nic_link;
        char nic_path[PATH_MAX] = {};
        if (!util::format_into(nic_link, "{}/device", device->ibdev_path) ||
            ::realpath(nic_link.c_str(), nic_path) == nullptr)
            continue;
        std::size_t const depth = shared_pcie_depth_(gpu_path, nic_path);
        if (chosen_device != nullptr && depth <= chosen_depth) continue;
        ibv_context* const candidate = ibv_open_device(device);
        if (candidate == nullptr) continue;
        ibv_port_attr attributes {};
        int const gid_index = ibv_query_port(candidate, infiniband_port, &attributes) == 0
                                  ? routable_gid_index_(candidate, infiniband_port, attributes)
                                  : -1;
        if (gid_index < 0) {
            ibv_close_device(candidate);
            continue;
        }
        if (nic.device_context_ != nullptr) ibv_close_device(nic.device_context_);
        nic.device_context_ = candidate;
        nic.global_identifier_index_ = static_cast<util::u8_t>(gid_index);
        port_attributes = attributes;
        chosen_device = device;
        chosen_depth = depth;
    }
    sz::string_t nic_name;
    bool const named = chosen_device != nullptr &&
                       !sz::failed(nic_name.assign(sz::string_view_t {ibv_get_device_name(chosen_device)}));
    ibv_free_device_list(device_list);
    if (nic.device_context_ == nullptr)
        return util::expected<util::infiniband_nic_t>::fail(
            util::status_code_t::io_k, "no active RDMA port can route for GPU {} at {}", local_gpu_index, gpu_path);
    if (!named)
        return util::expected<util::infiniband_nic_t>::fail(util::status_code_t::out_of_memory_k,
                                                            "No room for the NIC name");

    nic.local_identifier_ = port_attributes.lid;
    nic.path_mtu_ = static_cast<unsigned>(port_attributes.active_mtu);
    ibv_gid port_gid {};
    if (ibv_query_gid(nic.device_context_, infiniband_port, nic.global_identifier_index_, &port_gid) != 0)
        return util::expected<util::infiniband_nic_t>::fail(
            util::status_code_t::io_k, "GID query failed on \"{}\" port {}", nic_name, infiniband_port);
    std::memcpy(nic.global_identifier_, port_gid.raw, sizeof(nic.global_identifier_));

    nic.protection_domain_ = ibv_alloc_pd(nic.device_context_);
    if (nic.protection_domain_ == nullptr)
        return util::expected<util::infiniband_nic_t>::fail(util::status_code_t::io_k,
                                                            "protection-domain allocation failed on {}", nic_name);
    return util::expected<util::infiniband_nic_t> {std::move(nic)};
}

util::expected<util::infiniband_endpoint_t> util::infiniband_endpoint_t::make(util::infiniband_nic_t& nic,
                                                                              util::b8r1_span_t gpu_buffer) noexcept {
    if (nic.context() == nullptr || gpu_buffer.empty())
        return util::expected<util::infiniband_endpoint_t>::fail(util::status_code_t::invalid_argument_k,
                                                                 "Endpoint needs an open NIC and buffer");
    util::infiniband_endpoint_t endpoint;
    endpoint.infiniband_port_ = nic.port();
    endpoint.global_identifier_index_ = nic.global_identifier_index();
    endpoint.path_mtu_ = nic.path_mtu();
    endpoint.gpu_buffer_ = gpu_buffer;

    endpoint.completion_queue_ = ibv_create_cq(nic.context(), util::infiniband_queue_depth_k, nullptr, nullptr, 0);
    if (endpoint.completion_queue_ == nullptr)
        return util::expected<util::infiniband_endpoint_t>::fail(util::status_code_t::io_k,
                                                                 "Completion-queue creation failed");

    ibv_qp_init_attr queue_pair_config {};
    queue_pair_config.send_cq = endpoint.completion_queue_;
    queue_pair_config.recv_cq = endpoint.completion_queue_;
    queue_pair_config.qp_type = IBV_QPT_RC;
    queue_pair_config.sq_sig_all = 0;
    queue_pair_config.cap.max_send_wr = util::infiniband_queue_depth_k;
    queue_pair_config.cap.max_recv_wr = util::infiniband_queue_depth_k;
    queue_pair_config.cap.max_send_sge = 1;
    queue_pair_config.cap.max_recv_sge = 1;
    endpoint.queue_pair_ = ibv_create_qp(nic.protection_domain(), &queue_pair_config);
    if (endpoint.queue_pair_ == nullptr)
        return util::expected<util::infiniband_endpoint_t>::fail(util::status_code_t::io_k,
                                                                 "Reliable-Connection queue-pair creation failed");

    if (util::expected_t registered = endpoint.register_gpu_memory_(nic.protection_domain()); !registered)
        return util::expected<util::infiniband_endpoint_t>::fail(std::move(registered));

    util::infiniband_coordinates_t& coordinates = endpoint.local_coordinates_;
    coordinates.local_identifier = nic.local_identifier();
    coordinates.queue_pair_number = endpoint.queue_pair_->qp_num;
    coordinates.packet_sequence_number = 0;
    coordinates.remote_key = endpoint.memory_region_->rkey;
    coordinates.buffer_address = util::device_address(gpu_buffer.data());
    std::memcpy(coordinates.global_identifier, nic.global_identifier(), sizeof(coordinates.global_identifier));
    return util::expected<util::infiniband_endpoint_t> {std::move(endpoint)};
}

util::expected_t util::infiniband_endpoint_t::connect(util::infiniband_coordinates_t const& peer) noexcept {
    peer_coordinates_ = peer;

    ibv_qp_attr to_initialized {};
    to_initialized.qp_state = IBV_QPS_INIT;
    to_initialized.pkey_index = 0;
    to_initialized.port_num = infiniband_port_;
    to_initialized.qp_access_flags = util::infiniband_access_flags_k;
    int const initialized_mask = IBV_QP_STATE | IBV_QP_PKEY_INDEX | IBV_QP_PORT | IBV_QP_ACCESS_FLAGS;
    if (ibv_modify_qp(queue_pair_, &to_initialized, initialized_mask) != 0)
        return util::expected_t::fail(util::status_code_t::io_k, "Queue-pair transition to INIT failed");

    ibv_qp_attr to_ready_to_receive {};
    to_ready_to_receive.qp_state = IBV_QPS_RTR;
    to_ready_to_receive.path_mtu = static_cast<ibv_mtu>(path_mtu_);
    to_ready_to_receive.dest_qp_num = peer.queue_pair_number;
    to_ready_to_receive.rq_psn = peer.packet_sequence_number;
    to_ready_to_receive.max_dest_rd_atomic = 1;
    to_ready_to_receive.min_rnr_timer = 12;
    // RoCE routes by the GID alone, and InfiniBand takes the same header beside the LID.
    to_ready_to_receive.ah_attr.is_global = 1;
    std::memcpy(to_ready_to_receive.ah_attr.grh.dgid.raw, peer.global_identifier, sizeof(peer.global_identifier));
    to_ready_to_receive.ah_attr.grh.sgid_index = global_identifier_index_;
    to_ready_to_receive.ah_attr.grh.hop_limit = 64;
    to_ready_to_receive.ah_attr.dlid = static_cast<util::u16_t>(peer.local_identifier);
    to_ready_to_receive.ah_attr.sl = 0;
    to_ready_to_receive.ah_attr.src_path_bits = 0;
    to_ready_to_receive.ah_attr.port_num = infiniband_port_;
    int const ready_to_receive_mask = IBV_QP_STATE | IBV_QP_AV | IBV_QP_PATH_MTU | IBV_QP_DEST_QPN | IBV_QP_RQ_PSN |
                                      IBV_QP_MAX_DEST_RD_ATOMIC | IBV_QP_MIN_RNR_TIMER;
    if (ibv_modify_qp(queue_pair_, &to_ready_to_receive, ready_to_receive_mask) != 0)
        return util::expected_t::fail(util::status_code_t::io_k,
                                      "queue-pair transition to RTR failed (peer lid={} qpn={})", peer.local_identifier,
                                      peer.queue_pair_number);

    ibv_qp_attr to_ready_to_send {};
    to_ready_to_send.qp_state = IBV_QPS_RTS;
    to_ready_to_send.sq_psn = local_coordinates_.packet_sequence_number;
    to_ready_to_send.timeout = 14;
    to_ready_to_send.retry_cnt = 7;
    to_ready_to_send.rnr_retry = 7;
    to_ready_to_send.max_rd_atomic = 1;
    int const ready_to_send_mask = IBV_QP_STATE | IBV_QP_SQ_PSN | IBV_QP_TIMEOUT | IBV_QP_RETRY_CNT | IBV_QP_RNR_RETRY |
                                   IBV_QP_MAX_QP_RD_ATOMIC;
    if (ibv_modify_qp(queue_pair_, &to_ready_to_send, ready_to_send_mask) != 0)
        return util::expected_t::fail(util::status_code_t::io_k, "Queue-pair transition to RTS failed");
    return {};
}

util::expected_t util::infiniband_endpoint_t::register_gpu_memory_(ibv_pd* protection_domain) noexcept {
    int dmabuf_descriptor = -1;
    CUdeviceptr const buffer_address = util::device_address(gpu_buffer_.data());
    // The export takes whole host pages, so it spans the pages around the buffer at its offset.
    std::size_t const page_bytes = static_cast<std::size_t>(::sysconf(_SC_PAGESIZE));
    CUdeviceptr const exported_address = buffer_address / page_bytes * page_bytes;
    std::size_t const exported_bytes = util::round_up_to_multiple(
        buffer_address - exported_address + gpu_buffer_.extent(0), page_bytes);
    CUresult const exported = cuMemGetHandleForAddressRange(&dmabuf_descriptor, exported_address, exported_bytes,
                                                            CU_MEM_RANGE_HANDLE_TYPE_DMA_BUF_FD, 0);
    if (exported == CUDA_SUCCESS && dmabuf_descriptor >= 0) {
        memory_region_ = ibv_reg_dmabuf_mr(protection_domain, buffer_address - exported_address, gpu_buffer_.extent(0),
                                           buffer_address, dmabuf_descriptor, util::infiniband_access_flags_k);
        if (memory_region_ != nullptr) {
            dmabuf_descriptor_ = dmabuf_descriptor;
            return {};
        }
        ::close(dmabuf_descriptor);
    }
    errno = 0;
    memory_region_ = ibv_reg_mr(protection_domain, gpu_buffer_.data(), gpu_buffer_.extent(0),
                                util::infiniband_access_flags_k);
    if (memory_region_ == nullptr)
        return util::expected_t::fail(util::status_code_t::io_k,
                                      "GPU memory-region registration failed: dmabuf export {} (fd={}), " //
                                      "ibv_reg_mr errno={} ({} bytes at 0x{:x})",
                                      exported == CUDA_SUCCESS ? "ok" : "unsupported", dmabuf_descriptor, errno,
                                      gpu_buffer_.extent(0), buffer_address);
    return {};
}

util::expected<util::infiniband_queue_mapping_t> util::infiniband_queue_mapping_t::make(
    ibv_qp* queue_pair, util::gpu_arena_t& arena, util::host_page_registry_t& registry) noexcept {
    if (queue_pair == nullptr)
        return util::expected<util::infiniband_queue_mapping_t>::fail(util::status_code_t::invalid_argument_k,
                                                                      "Null queue pair");
    mlx5dv_qp raw_queue {};
    mlx5dv_obj object {};
    object.qp.in = queue_pair;
    object.qp.out = &raw_queue;
    if (mlx5dv_init_obj(&object, MLX5DV_OBJ_QP) != 0)
        return util::expected<util::infiniband_queue_mapping_t>::fail(util::status_code_t::io_k,
                                                                      "The mlx5 provider refused the queue pair");
    if (raw_queue.sq.buf == nullptr || raw_queue.dbrec == nullptr || raw_queue.bf.reg == nullptr ||
        raw_queue.sq.wqe_cnt == 0)
        return util::expected<util::infiniband_queue_mapping_t>::fail(util::status_code_t::io_k,
                                                                      "The mlx5 send queue mapping is incomplete");

    util::infiniband_queue_mapping_t mapping;
    mapping.handles_.queue_pair_number = queue_pair->qp_num;
    mapping.handles_.send_queue_entry_count = raw_queue.sq.wqe_cnt;
    mapping.handles_.send_queue_stride = raw_queue.sq.stride;

    mapping.registry_ = &registry;
    std::size_t const send_queue_bytes = static_cast<std::size_t>(raw_queue.sq.wqe_cnt) *
                                         static_cast<std::size_t>(raw_queue.sq.stride);
    CUdeviceptr send_queue_device = 0;
    util::bytes_span_t const send_queue_host {static_cast<util::b8_t*>(raw_queue.sq.buf), send_queue_bytes};
    if (util::expected_t mapped = registry.acquire(send_queue_host, util::host_memory_t::dma_k, send_queue_device);
        !mapped)
        return util::expected<util::infiniband_queue_mapping_t>::fail(std::move(mapped));
    mapping.send_queue_range_ = send_queue_host;
    mapping.handles_.send_queue = {util::device_pointer<std::byte>(send_queue_device), send_queue_bytes};

    CUdeviceptr doorbell_device = 0;
    util::bytes_span_t const doorbell_host = std::as_writable_bytes(std::span<util::u32_t, 2> {raw_queue.dbrec, 2});
    if (util::expected_t mapped = registry.acquire(doorbell_host, util::host_memory_t::dma_k, doorbell_device); !mapped)
        return util::expected<util::infiniband_queue_mapping_t>::fail(std::move(mapped));
    mapping.doorbell_range_ = doorbell_host;
    mapping.handles_.doorbell_record = util::device_pointer<util::u32_t>(doorbell_device);

    std::size_t const blueflame_bytes = raw_queue.bf.size != 0 ? raw_queue.bf.size : sizeof(util::u64_t);
    CUdeviceptr blueflame_device = 0;
    util::bytes_span_t const blueflame_host {static_cast<util::b8_t*>(raw_queue.bf.reg), blueflame_bytes};
    if (util::expected_t mapped = registry.acquire(blueflame_host, util::host_memory_t::mmio_k, blueflame_device);
        !mapped)
        return util::expected<util::infiniband_queue_mapping_t>::fail( //
            util::status_code_t::io_k,
            "the BlueFlame MMIO page would not map into GPU address space (CU_MEMHOSTREGISTER_IOMEMORY) — " //
            "device-initiated GDAKI is blocked on this platform: {}",
            (mapped.description_.empty() ? sz::string_view_t {util::to_string(mapped.status_)}
                                         : mapped.description_.view()));
    mapping.blueflame_range_ = blueflame_host;
    mapping.handles_.blueflame_register = util::device_pointer<void>(blueflame_device);

    mapping.handles_.producer_index = arena.allocate_object<util::u32_t>(1);
    if (mapping.handles_.producer_index == nullptr)
        return util::expected<util::infiniband_queue_mapping_t>::fail(
            util::status_code_t::out_of_memory_k, "producer-index counter allocation failed (arena_used={})",
            arena.used());
    if (CUresult result = cuMemsetD8(util::device_address(mapping.handles_.producer_index), 0, sizeof(util::u32_t));
        result != CUDA_SUCCESS)
        return util::cuda_failure<util::infiniband_queue_mapping_t>(result, "producer-index counter reset failed");
    // The reset ran on the legacy stream, which the collectives' non-blocking streams never await.
    if (CUresult result = cuStreamSynchronize(CU_STREAM_LEGACY); result != CUDA_SUCCESS)
        return util::cuda_failure<util::infiniband_queue_mapping_t>(result,
                                                                    "producer-index counter reset drain failed");
    return util::expected<util::infiniband_queue_mapping_t> {std::move(mapping)};
}

util::expected<util::infiniband_completion_mapping_t> util::infiniband_completion_mapping_t::make(
    ibv_cq* completion_queue, util::gpu_arena_t& arena, util::host_page_registry_t& registry) noexcept {
    if (completion_queue == nullptr)
        return util::expected<util::infiniband_completion_mapping_t>::fail(util::status_code_t::invalid_argument_k,
                                                                           "Null completion queue");
    mlx5dv_cq raw_completion {};
    mlx5dv_obj object {};
    object.cq.in = completion_queue;
    object.cq.out = &raw_completion;
    if (mlx5dv_init_obj(&object, MLX5DV_OBJ_CQ) != 0)
        return util::expected<util::infiniband_completion_mapping_t>::fail(
            util::status_code_t::io_k, "The mlx5 provider refused the completion queue");
    if (raw_completion.buf == nullptr || raw_completion.dbrec == nullptr || raw_completion.cqe_cnt == 0 ||
        raw_completion.cqe_size == 0)
        return util::expected<util::infiniband_completion_mapping_t>::fail(util::status_code_t::io_k,
                                                                           "The mlx5 completion mapping is incomplete");
    if ((raw_completion.cqe_cnt & (raw_completion.cqe_cnt - 1u)) != 0)
        return util::expected<util::infiniband_completion_mapping_t>::fail(
            util::status_code_t::unsupported_k, "the completion ring must be a power of two (got {})",
            raw_completion.cqe_cnt);

    util::infiniband_completion_mapping_t mapping;
    mapping.handles_.entry_count = raw_completion.cqe_cnt;
    mapping.handles_.entry_size = raw_completion.cqe_size;
    util::u32_t log_count = 0;
    while ((raw_completion.cqe_cnt >> log_count) > 1u) ++log_count;
    mapping.handles_.entry_log_count = log_count;
    mapping.handles_.completion_queue_number = raw_completion.cqn;
    // Owner-bit polarity and compression, confirmed at the two-node bring-up gate: a fresh ring is
    // pre-initialized with the invalid opcode, so the drain separates "not yet written" by opcode;
    // owner polarity at consumer index zero is 0, and the ring is uncompressed 64-byte entries.
    mapping.handles_.initial_owner = 0u;
    mapping.handles_.compressed = 0u;

    mapping.registry_ = &registry;
    std::size_t const ring_bytes = static_cast<std::size_t>(raw_completion.cqe_cnt) *
                                   static_cast<std::size_t>(raw_completion.cqe_size);
    CUdeviceptr ring_device = 0;
    util::bytes_span_t const ring_host {static_cast<util::b8_t*>(raw_completion.buf), ring_bytes};
    if (util::expected_t mapped = registry.acquire(ring_host, util::host_memory_t::dma_k, ring_device); !mapped)
        return util::expected<util::infiniband_completion_mapping_t>::fail(std::move(mapped));
    mapping.ring_range_ = ring_host;
    mapping.handles_.ring = {util::device_pointer<std::byte>(ring_device), ring_bytes};

    CUdeviceptr doorbell_device = 0;
    util::bytes_span_t const doorbell_host = std::as_writable_bytes(
        std::span<util::u32_t, 2> {raw_completion.dbrec, 2});
    if (util::expected_t mapped = registry.acquire(doorbell_host, util::host_memory_t::dma_k, doorbell_device); !mapped)
        return util::expected<util::infiniband_completion_mapping_t>::fail(std::move(mapped));
    mapping.doorbell_range_ = doorbell_host;
    mapping.handles_.doorbell_record = util::device_pointer<util::u32_t>(doorbell_device);

    mapping.handles_.consumer_index = arena.allocate_object<util::u32_t>(1);
    if (mapping.handles_.consumer_index == nullptr)
        return util::expected<util::infiniband_completion_mapping_t>::fail(
            util::status_code_t::out_of_memory_k, "consumer-index counter allocation failed (arena_used={})",
            arena.used());
    if (CUresult result = cuMemsetD8(util::device_address(mapping.handles_.consumer_index), 0, sizeof(util::u32_t));
        result != CUDA_SUCCESS)
        return util::cuda_failure<util::infiniband_completion_mapping_t>(result, "consumer-index counter reset failed");
    // The reset ran on the legacy stream, which the collectives' non-blocking streams never await.
    if (CUresult result = cuStreamSynchronize(CU_STREAM_LEGACY); result != CUDA_SUCCESS)
        return util::cuda_failure<util::infiniband_completion_mapping_t>(result,
                                                                         "consumer-index counter reset drain failed");
    return util::expected<util::infiniband_completion_mapping_t> {std::move(mapping)};
}

util::expected<util::infiniband_reach_t> util::infiniband_reach_t::make_(
    util::mesh_topology_t const& topology, util::u32_t member_index, util::infiniband_nic_t& nic,
    util::gpu_arena_t& arena, util::executor_stream_t& stream, heap_layout_t layout, sz::string_view_t key_prefix,
    util::f64_t timeout_seconds) noexcept {
    using result_t = util::expected<util::infiniband_reach_t>;
    util::mesh_shape_t const& shape = topology.shape;
    util::u32_t const gpus = shape.gpus_per_multimem_domain;
    util::u32_t const domains = shape.multimem_domain_count();
    util::u32_t const domain_index = topology.multimem_domain_index();
    if (layout.rounds == 0 || layout.payload_bytes == 0)
        return result_t::fail(util::status_code_t::invalid_argument_k,
                              "a member needs rounds and a payload (rounds={} bytes={})", layout.rounds,
                              layout.payload_bytes);

    util::infiniband_reach_t member;
    member.layout_ = layout;
    member.multimem_domain_index_ = domain_index;
    std::size_t const heap_bytes = layout.total_bytes();
    util::gpu_registrable_alloc<util::b8_t> heap_alloc {arena};
    util::gpu_arena_alloc<util::infiniband_link_t> link_alloc {arena};
    util::gpu_arena_alloc<util::u32_t> u32_alloc {arena};
    bool const allocated = util::allocate_uninitialized(member.heap_, {heap_bytes}, heap_alloc) &&
                           util::allocate_uninitialized(member.links_, {layout.rounds}, link_alloc) &&
                           util::allocate_uninitialized(member.round_scalar_, {1}, u32_alloc);
    if (!allocated)
        return result_t::fail(util::status_code_t::out_of_memory_k,
                              "member heap / table allocation failed ({} bytes, arena_used={})", heap_bytes,
                              arena.used());
    // The heap zero and the round seed share the member's stream and land before any partner can
    // write: on the legacy stream the zero could follow the seed, so the sides disagreed on parity.
    if (cuMemsetD8Async(util::device_address(member.heap_.data()), 0, heap_bytes, util::native_stream(stream)) !=
        CUDA_SUCCESS)
        return result_t::fail(util::status_code_t::device_k, "Member heap reset failed");
    auto [counter, make_counter_status] = util::barrier_round_t::make(
        util::u32r1_span_t {member.round_scalar_.data(), 1}, layout.rounds, stream);
    if (!make_counter_status) return result_t::fail(std::move(make_counter_status));
    if (cuStreamSynchronize(util::native_stream(stream)) != CUDA_SUCCESS)
        return result_t::fail(util::status_code_t::device_k, "Member heap reset did not land");
    member.round_ = std::move(counter);
    if (st::failed(member.endpoints_.resize(layout.rounds)) || st::failed(member.queues_.resize(layout.rounds)) ||
        st::failed(member.completions_.resize(layout.rounds)))
        return result_t::fail(util::status_code_t::out_of_memory_k, "member tables failed ({} rounds)", layout.rounds);
    st::basic_vector<util::infiniband_link_t> host_links {};
    if (st::failed(host_links.resize(layout.rounds)))
        return result_t::fail(util::status_code_t::out_of_memory_k, "Host link staging failed");
    std::span<util::gpu_fault_t> const faults = topology.faults();
    util::u32_t const local_member = member_index - shape.index_in_multimem_domain(topology.first_gpu_index());
    util::gpu_fault_t* const fault = local_member < faults.size() ? &faults[local_member] : nullptr;

    util::b8r1_span_t const heap_span {member.heap_.data(), heap_bytes};
    for (util::u32_t round = 0; round != layout.rounds; ++round) {
        util::u32_t const partner_domain = domain_index ^ (1u << round);
        if (partner_domain >= domains)
            return result_t::fail(util::status_code_t::unsupported_k,
                                  "non-power-of-two domain counts are unsupported ({} domains)", domains);
        auto [endpoint, make_endpoint_status] = util::infiniband_endpoint_t::make(nic, heap_span);
        if (!make_endpoint_status) return result_t::fail(std::move(make_endpoint_status));
        member.endpoints_[round] = std::move(endpoint);
        sz::string_t key;
        if (!util::format_into(key, "{}.{}", key_prefix, round))
            return result_t::fail(util::status_code_t::out_of_memory_k, "Exchange key formatting failed");
        util::u32_t const partner_host = shape.host_domain_of(partner_domain * gpus + member_index);
        util::infiniband_coordinates_t peer;
        if (util::expected_t exchanged = util::exchange_infiniband_coordinates(
                topology, key.view(), member.endpoints_[round].local_coordinates(), partner_host, peer,
                timeout_seconds);
            !exchanged)
            return result_t::fail(std::move(exchanged));
        if (util::expected_t connected = member.endpoints_[round].connect(peer); !connected)
            return result_t::fail(std::move(connected));
        // The connect above arms only THIS side; the first post must find the partner's queue pair
        // in Ready-to-Receive too, or the responder NIC silently drops until the ~0.5s retry budget
        // dies (transport-retry-exceeded on the wire — loopback's lockstep pacing never exposes
        // it). One more tiny rendezvous proves both ends armed before either member returns wired.
        sz::string_t wired_key;
        if (!util::format_into(wired_key, "{}.{}.wired", key_prefix, round))
            return result_t::fail(util::status_code_t::out_of_memory_k, "Wired key formatting failed");
        if (util::expected_t published = topology.publish_text(wired_key.view(), "1\n"); !published)
            return result_t::fail(std::move(published));
        sz::string_t wired_ack;
        if (util::expected_t armed = topology.await_text(partner_host, wired_key.view(), wired_ack, timeout_seconds);
            !armed)
            return result_t::fail(std::move(armed));
        auto [queue, make_queue_status] = util::infiniband_queue_mapping_t::make(member.endpoints_[round].queue_pair(),
                                                                                 arena, nic.page_registry());
        if (!make_queue_status) return result_t::fail(std::move(make_queue_status));
        member.queues_[round] = std::move(queue);
        auto [completion, make_completion_status] = util::infiniband_completion_mapping_t::make(
            member.endpoints_[round].completion_queue(), arena, nic.page_registry());
        if (!make_completion_status) return result_t::fail(std::move(make_completion_status));
        member.completions_[round] = std::move(completion);

        util::infiniband_link_t link;
        link.remote_multimem_domain_index = partner_domain;
        link.round_index = round;
        link.remote_heap_base = peer.buffer_address;
        link.remote_access_key = peer.remote_key;
        link.local_access_key = member.endpoints_[round].local_key();
        link.queue = member.queues_[round].device_handles();
        link.completion = member.completions_[round].device_handles();
        if (layout.landing_bytes != 0) {
            // Each round its own even/odd landing pair, so a fast partner's next-step write
            // never lands on a buffer the slower side is still folding — the flag proves
            // arrival, not consumption.
            std::size_t const landing = layout.landings_offset() + round * 2u * layout.landing_bytes;
            link.landing_offset = landing;
            link.landing_parity_stride = static_cast<util::u32_t>(layout.landing_bytes);
        }
        else {
            // The payload doubles as the landing — the all-gather's
            // domain-major buffer, parity-free.
            link.landing_offset = 0;
            link.landing_parity_stride = 0;
        }
        link.remote_flag_offset = layout.flags_offset() + round * 2u * sizeof(util::u32_t);
        link.arrival_flag = nk::as_writable_values<util::infiniband_round_t>(member.heap_.span()).data() +
                            link.remote_flag_offset / sizeof(util::infiniband_round_t);
        link.wait_nanoseconds = static_cast<util::u64_t>(timeout_seconds * 1e9);
        link.fault = fault;
        host_links[round] = link;
    }
    if (CUresult result = cuMemcpyHtoD(util::device_address(member.links_.data()), host_links.data(),
                                       layout.rounds * sizeof(util::infiniband_link_t));
        result != CUDA_SUCCESS)
        return util::cuda_failure<util::infiniband_reach_t>(result, "link table upload failed");
    // The upload ran on the legacy stream, which the member's non-blocking streams never wait on.
    if (CUresult result = cuStreamSynchronize(CU_STREAM_LEGACY); result != CUDA_SUCCESS)
        return util::cuda_failure<util::infiniband_reach_t>(result, "link table upload drain failed");
    return result_t {std::move(member)};
}

util::expected_t util::infiniband_reach_t::allreduce_sum(util::executor_stream_t& stream) noexcept {
    if (layout_.rounds == 0) return {};
    std::span<util::f32_t> const shard {nk::as_writable_values<util::f32_t>(heap_.span()).data(),
                                        layout_.payload_bytes / sizeof(util::f32_t)};
    unsigned const accumulate_grid = util::grid_size_for(shard.size());
    dim3 const doorbell_grid {1u, 1u, 1u};
    dim3 const doorbell_block {infiniband_doorbell_block_threads_k, 1u, 1u};
    util::infiniband_links_view_t const links {links_.data(), layout_.rounds};
    util::infiniband_round_view_t const round_view {round_scalar_.data(), 1};
    for (util::u32_t round = 0; round != layout_.rounds; ++round) {
        util::expected_t launched = util::launch_kernel(&infiniband_allreduce_post_kernel_, doorbell_grid,
                                                        doorbell_block, stream, links, round,
                                                        std::span<util::f32_t const> {shard}, round_view);
        if (launched)
            launched = util::launch_kernel(&infiniband_flag_wait_kernel_, doorbell_grid, doorbell_block, stream, links,
                                           round, round_view);
        if (launched)
            launched = util::launch_kernel(&infiniband_accumulate_f32_kernel_, dim3 {accumulate_grid, 1u, 1u},
                                           dim3 {util::kernel_block_size_default_k, 1u, 1u}, stream, links, round,
                                           shard, round_view);
        if (!launched) return launched;
    }
    return {};
}

util::expected_t util::infiniband_reach_t::allgather(util::executor_stream_t& stream) noexcept {
    if (layout_.rounds == 0) return {};
    util::infiniband_allgather_plan_t plan;
    plan.block_bytes = layout_.payload_bytes >> layout_.rounds;
    plan.this_multimem_domain = multimem_domain_index_;
    util::b8_t const* payload_bytes = heap_.data();
    dim3 const doorbell_grid {1u, 1u, 1u};
    dim3 const doorbell_block {infiniband_doorbell_block_threads_k, 1u, 1u};
    util::infiniband_links_view_t const links {links_.data(), layout_.rounds};
    util::infiniband_round_view_t const round_view {round_scalar_.data(), 1};
    for (util::u32_t round = 0; round != layout_.rounds; ++round) {
        util::expected_t launched = util::launch_kernel(&infiniband_allgather_post_kernel_, doorbell_grid,
                                                        doorbell_block, stream, links, round, plan, payload_bytes,
                                                        round_view);
        if (launched)
            launched = util::launch_kernel(&infiniband_flag_wait_kernel_, doorbell_grid, doorbell_block, stream, links,
                                           round, round_view);
        if (!launched) return launched;
    }
    return {};
}

util::expected_t util::infiniband_reach_t::alltoall(util::executor_stream_t& stream) noexcept {
    if (layout_.rounds == 0) return {};
    util::infiniband_alltoall_plan_t plan;
    plan.block_bytes = layout_.landing_bytes;
    util::b8_t const* send_bytes = heap_.data();
    dim3 const doorbell_grid {1u, 1u, 1u};
    dim3 const doorbell_block {infiniband_doorbell_block_threads_k, 1u, 1u};
    util::infiniband_links_view_t const links {links_.data(), layout_.rounds};
    util::infiniband_round_view_t const round_view {round_scalar_.data(), 1};
    for (util::u32_t round = 0; round != layout_.rounds; ++round) {
        util::expected_t launched = util::launch_kernel(&infiniband_alltoall_post_kernel_, doorbell_grid,
                                                        doorbell_block, stream, links, round, plan, send_bytes,
                                                        round_view);
        if (launched)
            launched = util::launch_kernel(&infiniband_flag_wait_kernel_, doorbell_grid, doorbell_block, stream, links,
                                           round, round_view);
        if (!launched) return launched;
    }
    return {};
}

util::expected<util::colocated_domain_t> util::colocated_domain_t::make(util::mesh_topology_t& topology) noexcept {
    using result_t = util::expected<util::colocated_domain_t>;
    util::colocated_domain_t domain;
    domain.topology_ = &topology;
    // A single-domain world never posts — no adapters to open, no InfiniBand hardware required.
    if (topology.shape.multimem_domain_count() == 1) return result_t {std::move(domain)};
    util::u32_t const gpus = topology.shape.gpus_per_host_domain;
    if (domain.nics_.resize(gpus) != util::status_code_t::success_k)
        return result_t::fail(util::status_code_t::out_of_memory_k, "NIC table allocation failed ({} GPUs)", gpus);
    for (util::u32_t local = 0; local != gpus; ++local) {
        auto [nic, status] = util::infiniband_nic_t::make(local);
        if (!status) return result_t::fail(std::move(status));
        domain.nics_[local] = std::move(nic);
    }
    return result_t {std::move(domain)};
}

util::expected<util::infiniband_reach_t> util::colocated_domain_t::reach_(
    util::u32_t member_index, util::gpu_arena_t& arena, util::executor_stream_t& stream,
    util::infiniband_reach_t::heap_layout_t layout, util::f64_t timeout_seconds) noexcept {
    // The single-domain identity: no partners exist, every collective is a no-op — but the
    // rendezvous id still advances, so every rank's key sequence stays aligned whatever
    // the world's shape.
    util::u32_t const collective_id = topology_->next_collective_id();
    if (multimem_domain_count() == 1) return util::expected<util::infiniband_reach_t> {util::infiniband_reach_t {}};
    sz::string_t key;
    if (!util::format_into(key, "collective.{}", collective_id))
        return util::expected<util::infiniband_reach_t>::fail(util::status_code_t::out_of_memory_k,
                                                              "Rendezvous key formatting failed");
    layout.rounds = util::ceil_log2(topology_->shape.multimem_domain_count());
    util::u32_t const member_offset = topology_->shape.index_in_multimem_domain(topology_->first_gpu_index());
    if (member_index < member_offset || member_index - member_offset >= nics_.size()) {
        util::infiniband_reach_t unwired;
        unwired.layout_ = layout;
        return util::expected<util::infiniband_reach_t> {std::move(unwired)};
    }
    return util::infiniband_reach_t::make_(*topology_, member_index, nics_[member_index - member_offset], arena, stream,
                                           layout, key.view(), timeout_seconds);
}

#endif // UFORM_WITH_INFINIBAND
