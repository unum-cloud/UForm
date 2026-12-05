/**
 *  @file src/utilities/safetensors_format.cpp
 *  @author Ash Vardanian
 *  @date July 3, 2026
 *  @brief The checkpoint cell's implementation: yyjson header building / parsing, a durable
 *      replacement of the file and a read-only mapping — see the header for the contract.
 */
#include <cstring> // `std::memcpy` — the length prefix and the tensor bytes

#include <charconv> // `std::from_chars` — the step metadata parse
#include <limits>   // `std::numeric_limits` — the stride and size bounds
#include <utility>  // `std::move`

#include <yyjson.h> // the safetensors JSON header — exceptions-free C

#include <stringzilla/hash.hpp> // `sz::hash`

#include "uform/utilities/safetensors_format.hpp"
namespace sz = ashvardanian::stringzilla;
namespace st = ashvardanian::smashtable;
namespace nk = ashvardanian::numkong;

namespace util = unum::uform::utilities;

/** Bytes one scalar of @p dtype occupies. */
[[nodiscard]] static std::size_t scalar_bytes_(util::checkpoint_dtype_t dtype) noexcept {
    return dtype == util::checkpoint_dtype_t::f32_k ? sizeof(util::f32_t) : sizeof(nk_bf16_t);
}

/** The safetensors spelling of @p dtype . */
[[nodiscard]] static char const* dtype_name_(util::checkpoint_dtype_t dtype) noexcept {
    return dtype == util::checkpoint_dtype_t::f32_k ? "F32" : "BF16";
}

/**
 *  @brief Serialize the safetensors header for @p entries inside @p pool : the metadata first, then
 *      a <tt>name: {dtype, shape, data_offsets}</tt> record per tensor, offsets as byte prefix sums in
 *      insertion order. The returned view points into the pool's backing.
 *
 *  @par Statuses:
 *  - @c status_code_t::out_of_memory_k The pool ran dry — the caller grows it and retries.
 */
[[nodiscard]] static util::expected<sz::string_view_t> write_header_(std::span<util::checkpoint_entry_t const> entries,
                                                                     std::span<util::checkpoint_metadata_t const> pairs,
                                                                     yyjson_alc* pool) noexcept {
    using serialized_t = util::expected<sz::string_view_t>;
    yyjson_mut_doc* document = yyjson_mut_doc_new(pool);
    if (document == nullptr) return serialized_t::fail(util::status_code_t::out_of_memory_k, "Header pool ran dry");
    yyjson_mut_val* root = yyjson_mut_obj(document);
    yyjson_mut_doc_set_root(document, root);
    yyjson_mut_val* metadata = yyjson_mut_obj(document);
    bool built = root != nullptr && metadata != nullptr;
    for (std::size_t index = 0; built && index != pairs.size(); ++index) {
        util::checkpoint_metadata_t const& pair = pairs[index];
        yyjson_mut_val* key = yyjson_mut_strn(document, pair.key.data(), pair.key.size());
        yyjson_mut_val* value = yyjson_mut_strn(document, pair.value.data(), pair.value.size());
        built = key != nullptr && value != nullptr && yyjson_mut_obj_add(metadata, key, value);
    }
    built = built && yyjson_mut_obj_add_val(document, root, "__metadata__", metadata);
    std::size_t data_cursor = 0;
    for (std::size_t index = 0; built && index != entries.size(); ++index) {
        util::checkpoint_entry_t const& entry = entries[index];
        std::size_t const bytes = entry.rows * entry.cols * scalar_bytes_(entry.dtype);
        yyjson_mut_val* key = yyjson_mut_strn(document, entry.name.data(), entry.name.size());
        yyjson_mut_val* tensor = yyjson_mut_obj(document);
        yyjson_mut_val* shape = yyjson_mut_arr(document);
        yyjson_mut_val* offsets = yyjson_mut_arr(document);
        built = key != nullptr && tensor != nullptr && shape != nullptr && offsets != nullptr &&
                yyjson_mut_obj_add_str(document, tensor, "dtype", dtype_name_(entry.dtype)) &&
                yyjson_mut_arr_add_uint(document, shape, entry.rows) &&
                yyjson_mut_arr_add_uint(document, shape, entry.cols) &&
                yyjson_mut_obj_add_val(document, tensor, "shape", shape) &&
                yyjson_mut_arr_add_uint(document, offsets, data_cursor) &&
                yyjson_mut_arr_add_uint(document, offsets, data_cursor + bytes) &&
                yyjson_mut_obj_add_val(document, tensor, "data_offsets", offsets) &&
                yyjson_mut_obj_add(root, key, tensor);
        data_cursor += bytes;
    }
    std::size_t header_bytes = 0;
    char* header = built ? yyjson_mut_write_opts(document, 0, pool, &header_bytes, nullptr) : nullptr;
    if (header == nullptr) return serialized_t::fail(util::status_code_t::out_of_memory_k, "Header pool ran dry");
    return serialized_t {sz::string_view_t {header, header_bytes}};
}

/** Copy @p text into an owned string. */
[[nodiscard]] static util::expected_t own_text_(sz::string_t& owned, sz::string_view_t text) noexcept {
    if (sz::failed(owned.assign(text)))
        return util::expected_t::fail(util::status_code_t::out_of_memory_k, "text staging failed: {}", text);
    return {};
}

/** Copy every string pair of the @c __metadata__ object @p metadata into @p pairs , skipping the
 *  values that are not strings. */
[[nodiscard]] static util::expected_t read_metadata_(yyjson_val* metadata,
                                                     st::basic_vector<util::checkpoint_metadata_t>& pairs) noexcept {
    yyjson_obj_iter iterator;
    if (!yyjson_obj_iter_init(metadata, &iterator))
        return util::expected_t::fail(util::status_code_t::invalid_argument_k, "__metadata__ is not an object");
    yyjson_val* key = nullptr;
    while ((key = yyjson_obj_iter_next(&iterator)) != nullptr) {
        yyjson_val* value = yyjson_obj_iter_get_val(key);
        char const* value_chars = yyjson_get_str(value); // null for non-strings, skipped
        if (value_chars == nullptr) continue;
        util::checkpoint_metadata_t pair;
        util::expected_t owned = own_text_(pair.key, {yyjson_get_str(key), yyjson_get_len(key)});
        if (owned) owned = own_text_(pair.value, {value_chars, yyjson_get_len(value)});
        if (!owned) return owned;
        if (st::failed(pairs.push_back(std::move(pair))))
            return util::expected_t::fail(util::status_code_t::out_of_memory_k, "No room to grow the metadata table");
    }
    return {};
}

/** The mirror of @ref write_header_ : parse the @p header text inside @p pool , index every BF16
 *  and F32 record into @p entries — shapes tolerated as rank-1 @c [cols] or rank-2 @c [rows,cols] ,
 *  offsets validated against @p payload_bytes — and every string metadata pair into @p pairs .
 *  Records of other dtypes are skipped, and a lookup treats them exactly like absent names. */
[[nodiscard]] static util::expected_t read_header_(std::span<char> header, yyjson_alc* pool, util::u64_t payload_bytes,
                                                   st::basic_vector<util::checkpoint_entry_t>& entries,
                                                   st::basic_vector<util::checkpoint_metadata_t>& pairs) noexcept {
    yyjson_doc* document = // default flags skip the trailing pad spaces; the pool owns the document
        yyjson_read_opts(header.data(), header.size(), 0, pool, nullptr);
    yyjson_val* root = document != nullptr ? yyjson_doc_get_root(document) : nullptr;
    yyjson_obj_iter iterator;
    if (root == nullptr || !yyjson_obj_iter_init(root, &iterator))
        return util::expected_t::fail(util::status_code_t::invalid_argument_k, "Not a safetensors header");

    yyjson_val* key = nullptr;
    while ((key = yyjson_obj_iter_next(&iterator)) != nullptr) {
        yyjson_val* value = yyjson_obj_iter_get_val(key);
        sz::string_view_t const key_text {yyjson_get_str(key), yyjson_get_len(key)};
        if (key_text == "__metadata__") {
            if (util::expected_t read = read_metadata_(value, pairs); !read) return read;
            continue;
        }
        yyjson_val* dtype = yyjson_obj_get(value, "dtype");
        char const* dtype_chars = yyjson_get_str(dtype);
        if (dtype_chars == nullptr)
            return util::expected_t::fail(util::status_code_t::invalid_argument_k, "{} misses its dtype", key_text);
        sz::string_view_t const dtype_text {dtype_chars, yyjson_get_len(dtype)};
        util::checkpoint_dtype_t scalar_type = util::checkpoint_dtype_t::bf16_k;
        if (dtype_text == "F32") scalar_type = util::checkpoint_dtype_t::f32_k;
        else if (dtype_text != "BF16") continue;
        std::size_t const scalar_size = scalar_bytes_(scalar_type);

        yyjson_val* shape = yyjson_obj_get(value, "shape");
        std::size_t const rank = yyjson_arr_size(shape);
        if (rank == 0 || rank > 2)
            return util::expected_t::fail(util::status_code_t::unsupported_k,
                                          "{} is rank-{} — this cell stores rank-1/2", key_text, rank);
        yyjson_val* const cols_value = yyjson_arr_get(shape, rank - 1);
        yyjson_val* const rows_value = rank == 2 ? yyjson_arr_get(shape, 0) : nullptr;
        if (!yyjson_is_uint(cols_value) || (rank == 2 && !yyjson_is_uint(rows_value)))
            return util::expected_t::fail(util::status_code_t::invalid_argument_k,
                                          "{} has a negative or non-integer shape axis", key_text);
        util::u64_t const cols = yyjson_get_uint(cols_value);
        util::u64_t const rows = rank == 2 ? yyjson_get_uint(rows_value) : 1;

        yyjson_val* offsets = yyjson_obj_get(value, "data_offsets");
        yyjson_val* const begin_value = yyjson_arr_get(offsets, 0);
        yyjson_val* const end_value = yyjson_arr_get(offsets, 1);
        if (yyjson_arr_size(offsets) != 2 || !yyjson_is_uint(begin_value) || !yyjson_is_uint(end_value))
            return util::expected_t::fail(util::status_code_t::invalid_argument_k, "{} misses valid data_offsets",
                                          key_text);
        util::u64_t const begin = yyjson_get_uint(begin_value);
        util::u64_t const end = yyjson_get_uint(end_value);
        // A view's row stride must fit `std::ptrdiff_t` even when the tensor holds no bytes.
        util::u64_t const ptrdiff_max = static_cast<util::u64_t>((std::numeric_limits<std::ptrdiff_t>::max)());
        bool const in_bounds = begin <= end && end <= payload_bytes && begin % scalar_size == 0 &&
                               end - begin <= ptrdiff_max && rows <= ptrdiff_max && cols <= ptrdiff_max / scalar_size;
        util::u64_t const scalars = (end - begin) / scalar_size;
        bool const shaped = (end - begin) % scalar_size == 0 &&
                            (cols ? scalars % cols == 0 && scalars / cols == rows : scalars == 0);
        if (!in_bounds || !shaped)
            return util::expected_t::fail(util::status_code_t::invalid_argument_k,
                                          "{} holds bytes [{}, {}), its shape [{},{}] disagrees", key_text, begin, end,
                                          rows, cols);

        util::checkpoint_entry_t entry;
        if (util::expected_t owned = own_text_(entry.name, key_text); !owned) return owned;
        entry.dtype = scalar_type;
        entry.rows = static_cast<std::size_t>(rows);
        entry.cols = static_cast<std::size_t>(cols);
        entry.byte_offset = static_cast<std::size_t>(begin);
        if (st::failed(entries.push_back(std::move(entry))))
            return util::expected_t::fail(util::status_code_t::out_of_memory_k, "No room to grow the entry table");
    }
    return {};
}

util::expected_t util::checkpoint_to_save_t::reserve(util::u64_t total_bytes, util::u64_t tensor_count) noexcept {
    std::size_t const size_max = (std::numeric_limits<std::size_t>::max)();
    if (total_bytes > size_max || st::failed(payload_.reserve(static_cast<std::size_t>(total_bytes))))
        return util::expected_t::fail(util::status_code_t::out_of_memory_k, "payload reservation failed ({} bytes)",
                                      total_bytes);
    if (tensor_count > size_max || st::failed(entries_.reserve(static_cast<std::size_t>(tensor_count))))
        return util::expected_t::fail(util::status_code_t::out_of_memory_k,
                                      "entry table reservation failed ({} tensors)", tensor_count);
    return {};
}

util::expected_t util::checkpoint_to_save_t::insert(sz::string_view_t name,
                                                    nk::tensor_view<nk_bf16_t, 2> data) noexcept {
    return insert_(name, util::checkpoint_dtype_t::bf16_k, data);
}

util::expected_t util::checkpoint_to_save_t::insert(sz::string_view_t name,
                                                    nk::tensor_view<util::f32_t, 2> data) noexcept {
    return insert_(name, util::checkpoint_dtype_t::f32_k, data);
}

template <typename scalar_type_>
util::expected_t util::checkpoint_to_save_t::insert_(sz::string_view_t name, util::checkpoint_dtype_t dtype,
                                                     nk::tensor_view<scalar_type_, 2> data) noexcept {
    std::size_t const rows = data.extent(0);
    std::size_t const cols = data.extent(1);
    if (name.empty() || rows == 0 || cols == 0 || data.byte_data() == nullptr)
        return util::expected_t::fail(util::status_code_t::invalid_argument_k, "An entry needs a name and data");
    std::size_t const scalar_size = scalar_bytes_(dtype);
    std::size_t const room = (std::numeric_limits<std::size_t>::max)() - payload_.size();
    std::size_t const ptrdiff_max = static_cast<std::size_t>((std::numeric_limits<std::ptrdiff_t>::max)());
    std::size_t const bytes_max = room < ptrdiff_max ? room : ptrdiff_max;
    if (rows > bytes_max / scalar_size / cols)
        return util::expected_t::fail(util::status_code_t::out_of_memory_k, "{} exceeds the checkpoint's capacity",
                                      name);
    auto [bytes_view, status] = nk::as_bytes(data).values();
    if (nk::failed(status) || bytes_view.empty())
        return util::expected_t::fail(util::status_code_t::unsupported_k, "{} must be contiguous", name);
    std::size_t const bytes = bytes_view.size();
    if (payload_.size() % scalar_size != 0)
        return util::expected_t::fail(util::status_code_t::invalid_argument_k,
                                      "{} would start at byte {}, unaligned for {}", name, payload_.size(),
                                      dtype_name_(dtype));
    util::u64_t const key = sz::hash(name);
    if (auto const found = index_.find(key); found != index_.end()) {
        if (entries_[found.value()].name.view() == name)
            return util::expected_t::fail(util::status_code_t::invalid_argument_k, "duplicate entry: {}", name);
        return util::expected_t::fail(util::status_code_t::invalid_argument_k, "{} collides with {} in its name hash",
                                      name, entries_[found.value()].name.view());
    }

    util::checkpoint_entry_t entry;
    if (util::expected_t owned = own_text_(entry.name, name); !owned) return owned;
    entry.dtype = dtype;
    entry.rows = rows;
    entry.cols = cols;
    entry.byte_offset = payload_.size();
    if (st::failed(payload_.resize(st::assume_uninitialized, entry.byte_offset + bytes)))
        return util::expected_t::fail(util::status_code_t::out_of_memory_k, "payload growth failed ({} bytes)",
                                      entry.byte_offset + bytes);
    std::memcpy(payload_.data() + entry.byte_offset, bytes_view.data(), bytes);
    if (st::failed(entries_.push_back(std::move(entry)))) {
        (void)payload_.resize(payload_.size() - bytes); // a shrink never fails
        return util::expected_t::fail(util::status_code_t::out_of_memory_k, "No room to grow the entry table");
    }
    if (st::failed(index_.upsert(
            st::mapping<util::u64_t, util::u32_t> {key, static_cast<util::u32_t>(entries_.size() - 1)}))) {
        (void)entries_.resize(entries_.size() - 1); // a shrink never fails
        (void)payload_.resize(payload_.size() - bytes);
        return util::expected_t::fail(util::status_code_t::out_of_memory_k, "No room to grow the entry index");
    }
    return {};
}

util::expected_t util::checkpoint_to_save_t::metadata(sz::string_view_t key, sz::string_view_t value) noexcept {
    for (util::checkpoint_metadata_t& existing : metadata_)
        if (existing.key.view() == key) return own_text_(existing.value, value);
    util::checkpoint_metadata_t pair;
    util::expected_t owned = own_text_(pair.key, key);
    if (owned) owned = own_text_(pair.value, value);
    if (owned && st::failed(metadata_.push_back(std::move(pair))))
        owned = util::expected_t::fail(util::status_code_t::out_of_memory_k, "No room to grow the metadata table");
    return owned;
}

util::expected_t util::checkpoint_to_save_t::save(sz::string_view_t path) noexcept {
    if (entries_.empty())
        return util::expected_t::fail(util::status_code_t::invalid_argument_k, "A checkpoint needs tensors");

    // The header builds in the hoisted scratch through a pool allocator spanning its whole backing
    // — grown lazily, doubling when the pool runs dry, so the buffer settles after the first save
    // and a `clear`ed container re-inflates it without allocating.
    sz::string_view_t header {};
    for (;;) {
        std::size_t const pool_bytes = scratch_.capacity() != 0 ? scratch_.capacity() : 4096;
        if (st::failed(scratch_.resize(st::assume_uninitialized, pool_bytes)))
            return util::expected_t::fail(util::status_code_t::out_of_memory_k,
                                          "header scratch growth failed ({} bytes)", pool_bytes);
        yyjson_alc pool;
        if (!yyjson_alc_pool_init(&pool, scratch_.data(), scratch_.size()))
            return util::expected_t::fail(util::status_code_t::out_of_memory_k, "header pool setup failed ({} bytes)",
                                          scratch_.size());
        auto [header_json, status] = write_header_(entries_, metadata_, &pool);
        if (status) {
            header = header_json;
            break;
        }
        if (scratch_.size() > (std::numeric_limits<std::size_t>::max)() / 2 ||
            st::failed(scratch_.reserve(scratch_.size() * 2)))
            return util::expected_t::fail(std::move(status)); // a dry pool with no room left to grow
    }

    // The JSON is space-padded to the next 8-byte boundary and the recorded length counts the
    // padding, so the payload starts 8-aligned — byte-compatible with Hugging Face's own writer.
    util::u64_t const header_length = util::divide_round_up(static_cast<util::u64_t>(header.size()), 8) * 8;
    char const padding[8] = {' ', ' ', ' ', ' ', ' ', ' ', ' ', ' '};

    std::string_view const header_text = header;
    return util::replace_file_durably(path, [&](util::file_appender_t& file) noexcept {
        util::expected_t written = file.append(std::as_bytes(std::span {&header_length, 1}));
        if (written) written = file.append(std::as_bytes(std::span {header_text}));
        if (written && header_length != header.size())
            written = file.append(std::as_bytes(std::span {padding}).first(header_length - header.size()));

        // The payload is already contiguous in insertion order — one append moves all of it.
        if (written) written = file.append(payload_);
        return written;
    });
}

void util::checkpoint_to_save_t::clear() noexcept {
    entries_.clear();
    index_.clear();
    metadata_.clear();
    payload_.clear();
    scratch_.clear();
}

util::expected<util::checkpoint_to_load_t> util::checkpoint_to_load_t::make(sz::string_view_t path) noexcept {
    using loaded_t = util::expected<util::checkpoint_to_load_t>;
    auto [mapping, status] = util::mapped_file_t::map(path);
    if (!status) return loaded_t::fail(std::move(status));
    loaded_t loaded = view(mapping.bytes());
    if (loaded) loaded->mapping_ = std::move(mapping);
    return loaded;
}

util::expected<util::checkpoint_to_load_t> util::checkpoint_to_load_t::view(util::bytes_view_t buffer) noexcept {
    using loaded_t = util::expected<util::checkpoint_to_load_t>;

    // The length prefix is untrusted bytes until proven otherwise, and the image's own extent is
    // the only honest bound on it: a header the image can't hold is corruption.
    util::u64_t header_length = 0;
    if (buffer.size() < sizeof(header_length))
        return loaded_t::fail(util::status_code_t::invalid_argument_k,
                              "a {}-byte image is shorter than a length prefix", buffer.size());
    std::memcpy(&header_length, buffer.data(), sizeof(header_length));
    if (header_length == 0 || header_length > buffer.size() - sizeof(header_length))
        return loaded_t::fail(util::status_code_t::invalid_argument_k,
                              "the image declares a {}-byte header, it holds {}", header_length, buffer.size());
    util::u64_t const payload_bytes = buffer.size() - sizeof(header_length) - header_length;

    // The parse scratch holds a copy of the header up front and the yyjson pool behind it — one
    // allocation, released once the tables are indexed.
    st::basic_vector<char> scratch;
    std::size_t const header_size = static_cast<std::size_t>(header_length);
    std::size_t const pool_bytes = yyjson_read_max_memory_usage(header_size, 0);
    if (pool_bytes > (std::numeric_limits<std::size_t>::max)() - header_size ||
        st::failed(scratch.resize(st::assume_uninitialized, header_size + pool_bytes)))
        return loaded_t::fail(util::status_code_t::out_of_memory_k, "header staging failed ({} bytes)",
                              header_length + pool_bytes);
    std::memcpy(scratch.data(), buffer.data() + sizeof(header_length), header_size);
    yyjson_alc pool;
    if (!yyjson_alc_pool_init(&pool, scratch.data() + header_size, pool_bytes))
        return loaded_t::fail(util::status_code_t::out_of_memory_k, "parse pool setup failed ({} bytes)", pool_bytes);
    util::checkpoint_to_load_t loaded;
    std::span<char> const header {scratch.data(), header_size};
    if (util::expected_t parsed = read_header_(header, &pool, payload_bytes, loaded.entries_, loaded.metadata_);
        !parsed)
        return loaded_t::fail(std::move(parsed));
    for (std::size_t position = 0; position != loaded.entries_.size(); ++position) {
        sz::string_view_t const name = loaded.entries_[position].name.view();
        util::u64_t const key = sz::hash(name);
        if (auto const found = loaded.index_.find(key); found != loaded.index_.end())
            return loaded_t::fail(util::status_code_t::invalid_argument_k, "{} and {} share a name hash",
                                  loaded.entries_[found.value()].name.view(), name);
        if (st::failed(
                loaded.index_.upsert(st::mapping<util::u64_t, util::u32_t> {key, static_cast<util::u32_t>(position)})))
            return loaded_t::fail(util::status_code_t::out_of_memory_k, "No room to grow the entry index");
    }
    loaded.payload_ = buffer.subspan(sizeof(header_length) + header_size);
    return loaded_t {std::move(loaded)};
}

util::checkpoint_entry_t const* util::checkpoint_to_load_t::find_(sz::string_view_t name,
                                                                  util::checkpoint_dtype_t dtype) const noexcept {
    auto const found = index_.find(sz::hash(name));
    if (found == index_.end()) return nullptr;
    util::checkpoint_entry_t const& entry = entries_[found.value()];
    return entry.name.view() == name && entry.dtype == dtype ? &entry : nullptr;
}

nk::tensor_view<nk_bf16_t, 2> util::checkpoint_to_load_t::operator[](sz::string_view_t name) const noexcept {
    util::checkpoint_entry_t const* entry = find_(name, util::checkpoint_dtype_t::bf16_k);
    if (entry == nullptr) return {};
    std::size_t const bytes = entry->rows * entry->cols * sizeof(nk_bf16_t);
    return nk::as_values<nk_bf16_t>(payload_.subspan(entry->byte_offset, bytes)).reshape<2>({entry->rows, entry->cols});
}

nk::tensor_view<util::f32_t, 2> util::checkpoint_to_load_t::float32(sz::string_view_t name) const noexcept {
    util::checkpoint_entry_t const* entry = find_(name, util::checkpoint_dtype_t::f32_k);
    if (entry == nullptr) return {};
    std::size_t const bytes = entry->rows * entry->cols * sizeof(util::f32_t);
    return nk::as_values<util::f32_t>(payload_.subspan(entry->byte_offset, bytes))
        .reshape<2>({entry->rows, entry->cols});
}

sz::string_view_t util::checkpoint_to_load_t::metadata(sz::string_view_t key) const noexcept {
    for (util::checkpoint_metadata_t const& pair : metadata_)
        if (pair.key.view() == key) return pair.value.view();
    return {};
}

util::u64_t util::checkpoint_to_load_t::step() const noexcept {
    sz::string_view_t const text = metadata("step");
    util::u64_t step = 0;
    (void)std::from_chars(text.data(), text.data() + text.size(), step);
    return step;
}
