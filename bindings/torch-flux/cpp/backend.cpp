#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>

#include <ATen/ATen.h>
#include <ATen/ops/scaled_dot_product_attention_compositeimplicitautograd_dispatch.h>
#include <ATen/EmptyTensor.h>
#include <ATen/ExpandUtils.h>
#include <ATen/InferSize.h>
#include <ATen/TensorUtils.h>
#include <ATen/detail/PrivateUse1HooksInterface.h>
#include <c10/core/SymIntArrayRef.h>
#include <c10/core/impl/DeviceGuardImplInterface.h>
#include <torch/library.h>

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <map>
#include <memory>
#include <mutex>
#include <tuple>

#include "fluxcompute.h"

namespace {
constexpr auto device_type = c10::DeviceType::PrivateUse1;
constexpr auto dispatch_keys = c10::DispatchKeySet(c10::DispatchKey::PrivateUse1);

void check(int32_t status) {
    TORCH_CHECK(status == 0, "FluxCompute Vulkan: ", flux_last_error());
}

c10::Device flux_device() { return {device_type, 0}; }

void check_device(c10::Device device) {
    TORCH_CHECK(device.type() == device_type && device.index() <= 0,
                "FluxCompute supports one Vulkan device at flux:0");
}

struct AddressRegistry {
    std::mutex mutex;
    std::map<uintptr_t, size_t> entries;
};

AddressRegistry& address_registry() {
    static auto* registry = new AddressRegistry;
    return *registry;
}

using StorageOwner = std::unique_ptr<FluxStorage, decltype(&flux_storage_free)>;

struct Allocation {
    StorageOwner storage;
    void* address = nullptr;
    bool registered = false;
    // High word is the element size. Low word is one plus the largest index.
    // Only full CPU uploads establish this bound. All aliases share it.
    std::atomic<uint64_t> index_bound{0};

    explicit Allocation(StorageOwner storage) : storage(std::move(storage)) {}

    ~Allocation() {
        if (registered) {
            auto& registry = address_registry();
            std::lock_guard lock(registry.mutex);
            registry.entries.erase(reinterpret_cast<uintptr_t>(address));
        }
        if (address) VirtualFree(address, 0, MEM_RELEASE);
    }
};

void delete_allocation(void* context) {
    delete static_cast<Allocation*>(context);
}

c10::DataPtr make_data_ptr(StorageOwner storage, size_t bytes) {
    auto allocation = std::make_unique<Allocation>(std::move(storage));
    // Reserve an offsettable, inaccessible address range. Device bytes live in Vulkan.
    const auto length = std::max<size_t>(bytes, 1);
    auto* address = VirtualAlloc(nullptr, length, MEM_RESERVE, PAGE_NOACCESS);
    TORCH_CHECK(address, "FluxCompute could not reserve a device address, Win32 error ", GetLastError());
    allocation->address = address;
    auto& registry = address_registry();
    {
        std::lock_guard lock(registry.mutex);
        registry.entries.emplace(reinterpret_cast<uintptr_t>(address), length);
    }
    allocation->registered = true;
    return {address, allocation.release(), delete_allocation, flux_device()};
}

class Allocator final : public c10::Allocator {
public:
    c10::DataPtr allocate(size_t bytes) override {
        FluxStorage* storage = nullptr;
        check(flux_storage_alloc(bytes, &storage));
        return make_data_ptr(StorageOwner(storage, flux_storage_free), bytes);
    }

    void copy_data(void*, const void*, size_t) const override {
        TORCH_CHECK_NOT_IMPLEMENTED(false, "Raw FluxCompute copies require tensor storage metadata");
    }
};

Allocator allocator;

Allocation* allocation_of(const at::Tensor& tensor) {
    check_device(tensor.device());
    auto* context = tensor.storage().data_ptr().cast_context<Allocation>(delete_allocation);
    TORCH_CHECK(context, "FluxCompute tensor uses an unknown allocator");
    return context;
}

FluxStorage* storage_handle(const at::Tensor& tensor, bool preserve_bound = false) {
    auto* context = allocation_of(tensor);
    // Conservatively invalidate on every ordinary FFI exposure, even reads.
    if (!preserve_bound) context->index_bound.store(0);
    return context->storage.get();
}

uint32_t dtype_code(at::ScalarType dtype) {
    switch (dtype) {
        case at::kFloat: return FLUX_F32;
        case at::kHalf: return FLUX_F16;
        case at::kBFloat16: return FLUX_BF16;
        case at::kInt: return FLUX_I32;
        case at::kLong: return FLUX_I64;
        case at::kUInt32: return FLUX_U32;
        case at::kByte: return FLUX_U8;
        case at::kBool: return FLUX_BOOL;
        default: TORCH_CHECK_NOT_IMPLEMENTED(false, "FluxCompute storage dtype ", dtype);
    }
}

FluxView describe(const at::Tensor& tensor, bool preserve_bound = false) {
    return {storage_handle(tensor, preserve_bound), tensor.sizes().data(), tensor.strides().data(),
            static_cast<size_t>(tensor.dim()), tensor.storage_offset(), dtype_code(tensor.scalar_type())};
}

bool available() { return flux_device_available() == 0; }

void synchronize() { check(flux_device_synchronize()); }

std::tuple<int64_t, int64_t, int64_t, int64_t> device_stats() {
    FluxStats stats{};
    check(flux_device_stats(&stats));
    return {static_cast<int64_t>(stats.allocated_bytes), static_cast<int64_t>(stats.reserved_bytes),
            static_cast<int64_t>(stats.dispatches), static_cast<int64_t>(stats.submissions)};
}

class Guard final : public c10::impl::DeviceGuardImplInterface {
public:
    c10::DeviceType type() const override { return device_type; }
    c10::Device getDevice() const override { return flux_device(); }
    c10::Device exchangeDevice(c10::Device device) const override {
        check_device(device);
        return flux_device();
    }
    void setDevice(c10::Device device) const override { check_device(device); }
    void uncheckedSetDevice(c10::Device) const noexcept override {}
    c10::Stream getStream(c10::Device) const noexcept override {
        return c10::Stream(c10::Stream::DEFAULT, flux_device());
    }
    c10::Stream exchangeStream(c10::Stream) const noexcept override {
        return getStream(flux_device());
    }
    c10::DeviceIndex deviceCount() const noexcept override { return available() ? 1 : 0; }
    void synchronizeStream(const c10::Stream&) const override { synchronize(); }
    void synchronizeDevice(c10::DeviceIndex device) const override {
        check_device({device_type, device});
        synchronize();
    }
};

C10_REGISTER_GUARD_IMPL(PrivateUse1, Guard);

class Hooks final : public at::PrivateUse1HooksInterface {
public:
    bool isBuilt() const override { return true; }
    bool isAvailable() const override { return available(); }
    c10::DeviceIndex deviceCount() const override { return available() ? 1 : 0; }
    bool hasPrimaryContext(c10::DeviceIndex device) const override {
        return device == 0 && flux_device_initialized() != 0;
    }
    c10::DeviceIndex getCurrentDevice() const override { return 0; }
    void setCurrentDevice(c10::DeviceIndex device) const override { check_device({device_type, device}); }
    c10::DeviceIndex exchangeDevice(c10::DeviceIndex device) const override {
        setCurrentDevice(device);
        return 0;
    }
    c10::DeviceIndex maybeExchangeDevice(c10::DeviceIndex device) const override {
        return exchangeDevice(device);
    }
    at::Device getDeviceFromPtr(void* ptr) const override {
        auto& registry = address_registry();
        std::lock_guard lock(registry.mutex);
        const auto address = reinterpret_cast<uintptr_t>(ptr);
        auto allocation = registry.entries.upper_bound(address);
        TORCH_CHECK(allocation != registry.entries.begin(), "Unknown FluxCompute address");
        --allocation;
        TORCH_CHECK(address - allocation->first < allocation->second, "Unknown FluxCompute address");
        return flux_device();
    }
};

const auto register_device = [] {
    c10::SetAllocator(device_type, &allocator);
    static Hooks hooks;
    at::RegisterPrivateUse1HooksInterface(&hooks);
    return true;
}();

at::ScalarType tensor_dtype(
    std::optional<at::ScalarType> dtype, std::optional<at::Layout> layout,
    std::optional<at::Device> device, std::optional<bool> pinned) {
    check_device(device.value_or(flux_device()));
    TORCH_CHECK(layout.value_or(at::kStrided) == at::kStrided, "FluxCompute requires strided layout");
    TORCH_CHECK(!pinned.value_or(false), "FluxCompute storage cannot be pinned host memory");
    auto type = dtype.value_or(at::get_default_dtype_as_scalartype());
    dtype_code(type);
    return type;
}

at::Tensor flux_empty(c10::SymIntArrayRef size, std::optional<at::ScalarType> dtype,
                      std::optional<at::Layout> layout, std::optional<at::Device> device,
                      std::optional<bool> pinned, std::optional<at::MemoryFormat> format) {
    return at::detail::empty_generic_symint(size, &allocator, dispatch_keys,
                                           tensor_dtype(dtype, layout, device, pinned), format);
}

at::Tensor flux_empty_strided(c10::SymIntArrayRef sizes, c10::SymIntArrayRef strides,
                              std::optional<at::ScalarType> dtype, std::optional<at::Layout> layout,
                              std::optional<at::Device> device, std::optional<bool> pinned) {
    for (auto stride : C10_AS_INTARRAYREF_SLOW(strides)) {
        TORCH_CHECK(stride >= 0, "Negative FluxCompute strides are unsupported");
    }
    return at::detail::empty_strided_symint_generic(sizes, strides, &allocator, dispatch_keys,
                                                    tensor_dtype(dtype, layout, device, pinned));
}

at::Tensor alias(const at::Tensor& self, at::IntArrayRef sizes, at::IntArrayRef strides, int64_t offset) {
    TORCH_CHECK(sizes.size() == strides.size(), "FluxCompute view rank mismatch");
    const FluxView view{storage_handle(self, true), sizes.data(), strides.data(), sizes.size(),
                        offset, dtype_code(self.scalar_type())};
    check(flux_view_check(&view));
    auto result = at::detail::make_tensor<c10::TensorImpl>(
        c10::TensorImpl::VIEW, c10::Storage(self.storage()), self.key_set(), self.dtype());
    result.unsafeGetTensorImpl()->set_sizes_and_strides(sizes, strides, offset);
    return result;
}

at::Tensor flux_as_strided(const at::Tensor& self, c10::SymIntArrayRef sizes,
                           c10::SymIntArrayRef strides, std::optional<c10::SymInt> offset) {
    return alias(self, C10_AS_INTARRAYREF_SLOW(sizes), C10_AS_INTARRAYREF_SLOW(strides),
                 offset ? offset->expect_int() : self.storage_offset());
}

at::Tensor flux_view(const at::Tensor& self, c10::SymIntArrayRef sizes) {
    auto shape = at::infer_size_dv(C10_AS_INTARRAYREF_SLOW(sizes), self.numel());
    auto strides = at::detail::computeStride(self.sizes(), self.strides(), shape);
    TORCH_CHECK(strides, "FluxCompute view is incompatible with the tensor's strides");
    return alias(self, shape, *strides, self.storage_offset());
}

at::Tensor reshape_alias(const at::Tensor& self, c10::SymIntArrayRef sizes, c10::SymIntArrayRef strides) {
    return alias(self, C10_AS_INTARRAYREF_SLOW(sizes), C10_AS_INTARRAYREF_SLOW(strides),
                 self.storage_offset());
}

bool full_storage(const at::Tensor& tensor) {
    return tensor.is_contiguous() && tensor.storage_offset() == 0 &&
           tensor.nbytes() == tensor.storage().nbytes();
}

template <typename T>
uint64_t uploaded_bound(const at::Tensor& host) {
    const auto* data = host.const_data_ptr<T>();
    uint64_t maximum = 0;
    for (int64_t i = 0; i < host.numel(); ++i) {
        if (data[i] < 0 || static_cast<uint64_t>(data[i]) >= UINT32_MAX) return 0;
        maximum = std::max(maximum, static_cast<uint64_t>(data[i]));
    }
    return (uint64_t(sizeof(T)) << 32) | (maximum + 1);
}

bool covered_indices(const at::Tensor& indices, int64_t rows) {
    const auto bound = allocation_of(indices)->index_bound.load();
    return (bound >> 32) == indices.element_size() && (bound & UINT32_MAX) <= rows;
}

at::Tensor& flux_copy(at::Tensor& dst, const at::Tensor& src, bool /*non_blocking*/) {
    TORCH_CHECK(dst.sizes() == src.sizes(), "FluxCompute copy requires matching shapes");
    if (dst.device().type() == device_type && src.device().type() == device_type &&
        dst.scalar_type() != src.scalar_type()) {
        // _to_copy preserves dense transposes. Convert in physical order.
        if (!dst.is_contiguous() && dst.is_non_overlapping_and_dense() &&
            dst.strides() == src.strides()) {
            auto flat = dst.as_strided({dst.numel()}, {1});
            flux_copy(flat, src.as_strided({src.numel()}, {1}), false);
            return dst;
        }
        auto source = describe(src), dest = describe(dst);
        check(flux_cast_float(&source, &dest));
        return dst;
    }
    TORCH_CHECK(dst.scalar_type() == src.scalar_type(), "FluxCompute copy requires matching dtypes");
    if (dst.is_same(src) || dst.numel() == 0) return dst;

    if (dst.device().type() == device_type) {
        if (!full_storage(dst) && src.device().type() == device_type) {
            auto source = describe(src), dest = describe(dst);
            check(flux_copy_into_view_f32(&source, &dest));
            return dst;
        }
        TORCH_CHECK(full_storage(dst), "FluxCompute copy destination must cover contiguous storage");
        auto* storage = storage_handle(dst);
        if (src.device().is_cpu()) {
            auto host = src.contiguous();
            check(flux_storage_write(storage, static_cast<const uint8_t*>(host.const_data_ptr()), host.nbytes()));
            if (host.scalar_type() == at::kLong || host.scalar_type() == at::kInt) {
                allocation_of(dst)->index_bound.store(host.scalar_type() == at::kLong
                    ? uploaded_bound<int64_t>(host) : uploaded_bound<int32_t>(host));
            }
        } else {
            auto source = describe(src);
            check(flux_view_copy(&source, storage));
        }
        return dst;
    }

    TORCH_CHECK(dst.device().is_cpu(), "FluxCompute copy supports CPU and FluxCompute devices");
    auto source = describe(src);
    if (dst.is_contiguous()) {
        check(flux_view_read(&source, static_cast<uint8_t*>(dst.mutable_data_ptr()), dst.nbytes()));
    } else {
        auto host = at::empty(dst.sizes(), dst.options(), at::MemoryFormat::Contiguous);
        check(flux_view_read(&source, static_cast<uint8_t*>(host.mutable_data_ptr()), host.nbytes()));
        dst.copy_(host);
    }
    return dst;
}

at::Tensor copy_from(const at::Tensor& src, const at::Tensor& dst, bool non_blocking) {
    auto result = dst;
    flux_copy(result, src, non_blocking);
    return result;
}

at::Scalar local_scalar(const at::Tensor& self) {
    TORCH_CHECK(self.numel() == 1, "FluxCompute scalar read requires exactly one element");
    auto host = at::empty({}, self.options().device(at::kCPU));
    auto source = describe(self);
    check(flux_view_read(&source, static_cast<uint8_t*>(host.mutable_data_ptr()), host.nbytes()));
    return host.item();
}

at::Tensor from_storage(FluxStorage* allocation, at::IntArrayRef shape, at::ScalarType dtype) {
    auto owner = StorageOwner(allocation, flux_storage_free);
    const auto bytes = at::detail::computeStorageNbytesContiguous(shape, c10::elementSize(dtype));
    auto data = make_data_ptr(std::move(owner), bytes);
    auto storage = c10::Storage(c10::Storage::use_byte_size_t(), bytes, std::move(data), &allocator, true);
    auto tensor = at::detail::make_tensor<c10::TensorImpl>(
        std::move(storage), dispatch_keys, c10::scalarTypeToTypeMeta(dtype));
    tensor.unsafeGetTensorImpl()->set_sizes_contiguous(shape);
    return tensor;
}

template <FluxBinaryOp op>
at::Tensor binary_scalar_alpha(const at::Tensor& self, const at::Scalar& other, const at::Scalar& alpha) {
    auto input = describe(self);
    FluxStorage* result = nullptr;
    check(flux_binary_scalar_f32(op, &input, other.toFloat() * alpha.toFloat(), &result));
    return from_storage(result, self.sizes(), self.scalar_type());
}

template <FluxBinaryOp op>
at::Tensor binary_tensor_alpha(const at::Tensor& self, const at::Tensor& other, const at::Scalar& alpha) {
    if (self.scalar_type() == at::kHalf && other.scalar_type() == at::kHalf &&
        self.device() == other.device() &&
        (!full_storage(self) || !full_storage(other) || self.sizes() != other.sizes())) {
        return binary_tensor_alpha<op>(self.to(at::kFloat), other.to(at::kFloat), alpha).to(at::kHalf);
    }
    if (other.device().is_cpu() && other.dim() == 0) {
        return binary_scalar_alpha<op>(self, other.item(), alpha);
    }
    const auto left = describe(self);
    const auto right = describe(other);
    const auto shape = at::infer_size(self.sizes(), other.sizes());
    FluxStorage* result = nullptr;
    check(flux_binary_f32(op, &left, &right, alpha.toFloat(), &result));
    return from_storage(result, shape, self.scalar_type());
}

at::Tensor& flux_add_inplace(at::Tensor& self, const at::Tensor& other, const at::Scalar& alpha) {
    TORCH_CHECK(full_storage(self), "FluxCompute add_ requires full contiguous storage");
    if (self.scalar_type() == at::kHalf && other.scalar_type() == at::kHalf &&
        self.device() == other.device()) {
        return flux_copy(self, binary_tensor_alpha<FLUX_ADD>(self, other, alpha), false);
    }
    TORCH_CHECK(self.scalar_type() == at::kFloat, "FluxCompute add_ requires FP32");
    if (other.device().is_cpu() && other.dim() == 0) {
        const auto dst = describe(self);
        check(flux_update_f32(FLUX_SHIFT, &dst, nullptr, nullptr, other.item().toFloat()*alpha.toFloat()));
        return self;
    }
    auto result = binary_tensor_alpha<FLUX_ADD>(self, other, alpha);
    return flux_copy(self, result, false);
}

template <FluxBinaryOp op>
at::Tensor binary_scalar(const at::Tensor& self, const at::Scalar& other) {
    return binary_scalar_alpha<op>(self, other, 1);
}

template <FluxBinaryOp op>
at::Tensor binary_tensor(const at::Tensor& self, const at::Tensor& other) {
    return binary_tensor_alpha<op>(self, other, 1);
}

bool direct_operand(const at::Tensor& x, const at::Tensor& y) {
    return x.device() == y.device() && x.sizes() == y.sizes() && full_storage(x) &&
           full_storage(y) && !x.is_alias_of(y);
}

at::Tensor& scalar_update(at::Tensor& x, FluxUpdate op, float value) {
    const auto dst = describe(x);
    check(flux_update_f32(op, &dst, nullptr, nullptr, value));
    return x;
}

at::Tensor& update_mul(at::Tensor& x, const at::Tensor& y) {
    if (full_storage(x) && y.device().is_cpu() && y.dim() == 0)
        return scalar_update(x, FLUX_SCALE, y.item().toFloat());
    return flux_copy(x, binary_tensor<FLUX_MUL>(x, y), false);
}

at::Tensor& update_mul_scalar(at::Tensor& x, const at::Scalar& y) {
    if (full_storage(x)) return scalar_update(x, FLUX_SCALE, y.toFloat());
    return flux_copy(x, binary_scalar<FLUX_MUL>(x, y), false);
}

at::Tensor& update_add_scalar(at::Tensor& x, const at::Scalar& y, const at::Scalar& alpha) {
    if (full_storage(x)) return scalar_update(x, FLUX_SHIFT, y.toFloat() * alpha.toFloat());
    return flux_copy(x, binary_scalar_alpha<FLUX_ADD>(x, y, alpha), false);
}

at::Tensor& update_lerp(at::Tensor& x, const at::Tensor& y, const at::Scalar& weight) {
    const auto w = weight.toFloat();
    if (direct_operand(x, y)) {
        const auto dst = describe(x), a = describe(y);
        check(flux_update_f32(FLUX_LERP, &dst, &a, nullptr, w));
        return x;
    }
    auto delta = y - x;
    return flux_copy(x, std::abs(w) < 0.5f ? x + delta * w : y - delta * (1.0f - w), false);
}

template<bool divide>
at::Tensor& update_product(at::Tensor& x, const at::Tensor& a, const at::Tensor& b, const at::Scalar& value) {
    if (direct_operand(x, a) && direct_operand(x, b)) {
        const auto dst = describe(x), lhs = describe(a), rhs = describe(b);
        check(flux_update_f32(divide ? FLUX_ADDDIV : FLUX_ADDMUL, &dst, &lhs, &rhs, value.toFloat()));
        return x;
    }
    auto scaled = a * value;
    return flux_copy(x, x + (divide ? scaled / b : scaled * b), false);
}

template <FluxUnaryOp op>
at::Tensor unary(const at::Tensor& self) {
    const auto input = describe(self);
    FluxStorage* result = nullptr;
    check(flux_unary_f32(op, &input, &result));
    return from_storage(result, self.sizes(), self.scalar_type());
}
template <FluxReduceOp op>
at::Tensor reduce(const at::Tensor& self, std::optional<at::ScalarType> dtype) {
    if (self.scalar_type() == at::kHalf) {
        TORCH_CHECK_NOT_IMPLEMENTED(!dtype || *dtype == at::kHalf || *dtype == at::kFloat,
                                    "FP16 reductions require FP16 or FP32 output");
        auto result = reduce<op>(self.contiguous().to(at::kFloat), at::kFloat);
        return result.to(dtype.value_or(at::kHalf));
    }
    TORCH_CHECK_NOT_IMPLEMENTED(self.scalar_type() == at::kFloat &&
                                dtype.value_or(at::kFloat) == at::kFloat,
                                "FluxCompute sum and mean require FP32 input and output");
    const auto input = describe(self);
    FluxStorage* result = nullptr;
    check(flux_reduce_f32(op, &input, &result));
    return from_storage(result, {}, at::kFloat);
}

at::Tensor bmm(const at::Tensor& self, const at::Tensor& other) {
    const auto left = describe(self);
    const auto right = describe(other);
    FluxStorage* result = nullptr;
    if (self.scalar_type() == at::kHalf) {
        TORCH_CHECK(self.dim() == 3 && other.dim() == 3, "invalid matrix rank");
        check(flux_gemm_f16(&left, &right, nullptr, 1.0f, 0.0f, &result));
    } else {
        check(flux_bmm_f32(&left, &right, &result));
    }
    return from_storage(result, {self.size(0), self.size(1), other.size(2)}, self.scalar_type());
}
at::Tensor mm(const at::Tensor& self, const at::Tensor& other) {
    const auto left = describe(self);
    const auto right = describe(other);
    FluxStorage* result = nullptr;
    if (self.scalar_type() == at::kHalf) {
        TORCH_CHECK(self.dim() == 2 && other.dim() == 2, "invalid matrix rank");
        check(flux_gemm_f16(&left, &right, nullptr, 1.0f, 0.0f, &result));
    } else {
        check(flux_mm_f32(&left, &right, &result));
    }
    return from_storage(result, {self.size(0), other.size(1)}, self.scalar_type());
}

std::tuple<at::Tensor, int64_t> mm_profiled(const at::Tensor& self, const at::Tensor& other) {
    const auto left = describe(self);
    const auto right = describe(other);
    FluxStorage* result = nullptr;
    int64_t elapsed = -1;
    check(flux_mm_profiled_f32(&left, &right, &result, &elapsed));
    return {from_storage(result, {self.size(0), other.size(1)}, at::kFloat), elapsed};
}

at::Tensor addmm(const at::Tensor& self, const at::Tensor& left, const at::Tensor& right,
                 const at::Scalar& beta, const at::Scalar& alpha) {
    auto bias = describe(self);
    auto lhs = describe(left);
    auto rhs = describe(right);
    FluxStorage* result = nullptr;
    if (left.scalar_type() == at::kHalf) {
        check(flux_gemm_f16(&lhs, &rhs, &bias, alpha.toFloat(), beta.toFloat(), &result));
    } else {
        check(flux_addmm_f32(&bias, &lhs, &rhs, alpha.toFloat(), beta.toFloat(), &result));
    }
    return from_storage(result, {left.size(0), right.size(1)}, left.scalar_type());
}

std::tuple<at::Tensor, std::optional<at::Tensor>> short_attention(
    const at::Tensor& q, const at::Tensor& k, const at::Tensor& v, double scale, bool causal, bool save) {
    auto a = describe(q), b = describe(k), c = describe(v);
    FluxStorage *out = nullptr, *prob = nullptr;
    check(flux_attention_f32(&a, &b, &c, static_cast<float>(scale), causal, &out, save ? &prob : nullptr));
    StorageOwner owner(prob, flux_storage_free);
    auto y = from_storage(out, q.sizes(), at::kFloat);
    std::optional<at::Tensor> p;
    if (save) {
        p = from_storage(owner.release(), {q.size(0), q.size(1), q.size(2), k.size(2)}, at::kFloat);
    }
    return {y, p};
}

std::vector<at::Tensor> compact_attention(at::TensorList inputs, double scale, bool causal) {
    TORCH_CHECK(inputs.size() == 3 || inputs.size() == 6, "Expected three forward or six VJP tensors");
    const bool backward = inputs.size() == 6;
    FluxView views[6];
    for (size_t i = 0; i < inputs.size(); ++i) views[i] = describe(inputs[i]);
    FluxStorage* raw[3] = {};
    check(flux_attention_compact(views, static_cast<float>(scale), causal, backward, raw));
    if (!raw[0]) return {};
    StorageOwner a(raw[0], flux_storage_free), b(raw[1], flux_storage_free), c(raw[2], flux_storage_free);
    const auto& q = inputs[0];
    std::vector<at::Tensor> result;
    result.push_back(from_storage(a.release(), q.sizes(), at::kFloat));
    if (backward) {
        result.push_back(from_storage(b.release(), inputs[1].sizes(), at::kFloat));
        result.push_back(from_storage(c.release(), inputs[2].sizes(), at::kFloat));
    } else {
        result.push_back(from_storage(b.release(), {q.size(0), q.size(1), q.size(2), 2}, at::kFloat));
    }
    return result;
}

at::Tensor flux_index_select(const at::Tensor& x, int64_t dim, const at::Tensor& index) {
    auto axis = at::maybe_wrap_dim(dim, x.dim());
    auto input = describe(x), indices = describe(index, true);
    FluxStorage* result = nullptr;
    auto shape = x.sizes().vec();
    if (!shape.empty()) shape[axis] = index.numel();
    check(flux_index_select_f32(&input, &indices, axis, covered_indices(index, x.dim() ? x.size(axis) : 1), &result));
    return from_storage(result, shape, at::kFloat);
}

at::Tensor flux_embedding_grad(const at::Tensor& g, const at::Tensor& index,
                               c10::SymInt rows, c10::SymInt padding, bool by_freq) {
    auto grad = describe(g), indices = describe(index, true);
    TORCH_CHECK(rows.expect_int() >= 0 && g.dim() > 0, "Invalid embedding gradient shape");
    FluxStorage* result = nullptr;
    check(flux_scatter_rows_f32(&grad, &indices, rows.expect_int(), padding.expect_int(), by_freq, covered_indices(index, rows.expect_int()), &result));
    return from_storage(result, {rows.expect_int(), g.size(-1)}, at::kFloat);
}

at::Tensor flux_log_softmax(const at::Tensor& x, int64_t dim, bool promote) {
    TORCH_CHECK(!promote && x.scalar_type()==at::kFloat, "Expected FP32 log_softmax");
    auto input = describe(x);
    FluxStorage* result = nullptr;
    check(flux_log_softmax_f32(&input, nullptr, dim, &result));
    return from_storage(result, x.sizes(), at::kFloat);
}

at::Tensor flux_log_softmax_grad(const at::Tensor& grad, const at::Tensor& y, int64_t dim, at::ScalarType dtype) {
    TORCH_CHECK(dtype==at::kFloat && grad.sizes()==y.sizes() &&
                at::maybe_wrap_dim(dim,y.dim()) == std::max<int64_t>(0,y.dim()-1),
                "Expected FP32 last-axis log_softmax gradient");
    if (!y.numel()) return at::empty_like(y);
    auto output = describe(y), g = describe(grad);
    FluxStorage* result = nullptr;
    check(flux_log_softmax_f32(&output, &g, dim, &result));
    return from_storage(result, y.sizes(), at::kFloat);
}

std::tuple<at::Tensor,at::Tensor> flux_nll_forward(const at::Tensor& x, const at::Tensor& target,
    const std::optional<at::Tensor>& weight, int64_t reduction, c10::SymInt ignore) {
    TORCH_CHECK(x.dim()==2 && reduction>=0 && reduction<=2, "Expected [N,C] logits and valid reduction");
    auto input = describe(x), labels = describe(target, true);
    const bool weighted = weight && weight->defined();
    const auto w = weighted ? describe(*weight) : FluxView{};
    FluxStorage *result = nullptr, *total = nullptr;
    check(flux_nll_f32(&input, &labels, weighted ? &w : nullptr, nullptr, nullptr, ignore.expect_int(),
                       reduction, covered_indices(target, x.size(1)), &result, &total));
    StorageOwner owner(total, flux_storage_free);
    auto loss = from_storage(result, reduction==0 ? target.sizes() : at::IntArrayRef{}, at::kFloat);
    return {loss, from_storage(owner.release(), {}, at::kFloat)};
}

at::Tensor flux_nll_backward(const at::Tensor& grad, const at::Tensor& x, const at::Tensor& target,
    const std::optional<at::Tensor>& weight, int64_t reduction, c10::SymInt ignore, const at::Tensor& total) {
    TORCH_CHECK(x.dim()==2 && reduction>=0 && reduction<=2, "Invalid NLL backward arguments");
    auto input = describe(x), labels = describe(target, true), g = describe(grad), t = describe(total);
    const bool weighted = weight && weight->defined();
    const auto w = weighted ? describe(*weight) : FluxView{};
    FluxStorage* result = nullptr;
    check(flux_nll_f32(&input, &labels, weighted ? &w : nullptr, &g, &t, ignore.expect_int(),
                       reduction, false, &result, nullptr));
    return from_storage(result, x.sizes(), at::kFloat);
}

at::Tensor cat_tensors(const at::ITensorListRef& tensors, int64_t dim) {
    TORCH_CHECK(!tensors.empty(), "cat expects a non-empty list of tensors");
    std::vector<at::Tensor> inputs;
    auto dtype = tensors.front().scalar_type();
    for (const auto& x : tensors) {
        TORCH_CHECK(x.dim() > 0, "zero-dimensional tensor cannot be concatenated");
        check_device(x.device());
        dtype = at::promote_types(dtype, x.scalar_type());
        if (x.dim()!=1 || x.numel()!=0) inputs.push_back(x);
    }
    if (inputs.empty()) inputs.push_back(tensors.front());
    auto shape = inputs.front().sizes().vec();
    const auto axis = at::maybe_wrap_dim(dim, inputs.front().dim());
    std::vector<FluxView> views;
    for (auto& x : inputs) {
        if (x.scalar_type()!=dtype) {
            TORCH_CHECK_NOT_IMPLEMENTED(x.scalar_type()==at::kHalf && dtype==at::kFloat,
                                        "cat type promotion supports FP16 to FP32");
            x = x.contiguous().to(dtype);
        }
        views.push_back(describe(x, true));
    }
    FluxStorage* result = nullptr;
    check(flux_cat(views.data(), views.size(), axis, &result));
    shape[axis] = 0;
    for (const auto& x : inputs) shape[axis] += x.size(axis);
    return from_storage(result, shape, dtype);
}

template <uint32_t op>
at::Tensor compare_scalar(const at::Tensor& x, const at::Scalar& other) {
    uint64_t bits = 0;
    if (x.scalar_type() == at::kFloat) {
        float value = other.toFloat();
        std::memcpy(&bits, &value, sizeof(value));
    } else {
        TORCH_CHECK_NOT_IMPLEMENTED(other.isIntegral(true), "Expected integer comparison scalar");
        if (x.scalar_type() == at::kBool) {
            TORCH_CHECK(other.toLong()==0 || other.toLong()==1, "Expected boolean scalar");
        }
        bits = x.scalar_type()==at::kInt ? other.toInt() : other.toLong();
    }
    auto a = describe(x, true);
    FluxStorage* result = nullptr;
    check(flux_compare(&a, nullptr, op, bits, &result));
    return from_storage(result, x.sizes(), at::kBool);
}

template <uint32_t op>
at::Tensor compare_tensor(const at::Tensor& x, const at::Tensor& other) {
    if (other.device().is_cpu() && other.dim()==0) return compare_scalar<op>(x, other.item());
    auto a = describe(x, true), b = describe(other, true);
    auto shape = at::infer_size(x.sizes(), other.sizes());
    FluxStorage* result = nullptr;
    check(flux_compare(&a, &b, op, 0, &result));
    return from_storage(result, shape, at::kBool);
}

at::Tensor flux_not(const at::Tensor& x) {
    return compare_scalar<0>(x, 0);
}

at::Tensor invert_mask(const at::Tensor& x) {
    TORCH_CHECK_NOT_IMPLEMENTED(x.scalar_type()==at::kBool, "bitwise_not requires a bool mask");
    return flux_not(x);
}

template <uint32_t op>
at::Tensor combine_masks(const at::Tensor& x, const at::Tensor& other) {
    TORCH_CHECK_NOT_IMPLEMENTED(x.scalar_type()==at::kBool && other.scalar_type()==at::kBool,
                                "Expected two bool masks");
    return compare_tensor<op>(x, other);
}

at::Tensor where_tensor(const at::Tensor& mask, const at::Tensor& yes, const at::Tensor& no) {
    auto m = describe(mask);
    auto lhs = yes.device().is_cpu() && yes.dim()==0 ? yes.to(mask.device()) : yes;
    auto rhs = no.device().is_cpu() && no.dim()==0 ? no.to(mask.device()) : no;
    auto a = describe(lhs), b = describe(rhs);
    auto shape = at::infer_size(mask.sizes(), at::infer_size(yes.sizes(), no.sizes()));
    FluxStorage* result = nullptr;
    check(flux_where(&m, &a, &b, 0.f, &result));
    return from_storage(result, shape, at::kFloat);
}

at::Tensor masked_scalar(const at::Tensor& x, const at::Tensor& mask, const at::Scalar& value) {
    auto m = describe(mask), a = describe(x);
    auto shape = at::infer_size(mask.sizes(), x.sizes());
    FluxStorage* result = nullptr;
    check(flux_where(&m, nullptr, &a, value.toFloat(), &result));
    return from_storage(result, shape, at::kFloat);
}

at::Tensor& masked_inplace(at::Tensor& x, const at::Tensor& mask, const at::Scalar& value) {
    return flux_copy(x, masked_scalar(x, mask, value), false);
}

std::mutex rng_mutex;
uint64_t rng_seed = 0;
uint64_t rng_call = 0;

void set_rng(int64_t seed, int64_t counter) {
    std::lock_guard lock(rng_mutex);
    rng_seed = seed;
    rng_call = counter;
}

std::tuple<int64_t,int64_t> get_rng() {
    std::lock_guard lock(rng_mutex);
    return {static_cast<int64_t>(rng_seed), static_cast<int64_t>(rng_call)};
}

std::tuple<at::Tensor,at::Tensor> flux_dropout(const at::Tensor& x, double p, std::optional<bool> training) {
    TORCH_CHECK(p >= 0 && p <= 1, "dropout probability must be in [0,1]");
    TORCH_CHECK(x.scalar_type() == at::kFloat || x.scalar_type() == at::kHalf, "dropout requires FP32 or FP16");
    if (!training.value_or(true)) p = 0;
    uint64_t seed = 0, call = 0;
    if (p > 0 && p < 1 && x.numel()) {
        std::lock_guard lock(rng_mutex);
        seed = rng_seed;
        call = rng_call++;
    }
    auto source = x.to(at::kFloat);
    auto input = describe(source);
    FluxStorage *out = nullptr, *mask = nullptr;
    const float scale = p == 1 ? 0.f : static_cast<float>(1. / (1.-p));
    const uint32_t cutoff = p == 1 ? 0 : static_cast<uint32_t>(p * 4294967296.);
    check(flux_dropout_f32(&input, nullptr, scale, cutoff, seed, call, &out, &mask));
    StorageOwner owner(mask, flux_storage_free);
    auto y = from_storage(out, x.sizes(), at::kFloat);
    auto bits = from_storage(owner.release(), x.sizes(), at::kBool);
    return {y.to(x.scalar_type()), bits};
}

at::Tensor flux_dropout_backward(const at::Tensor& grad, const at::Tensor& mask, double scale) {
    TORCH_CHECK(grad.scalar_type() == at::kFloat || grad.scalar_type() == at::kHalf, "dropout requires FP32 or FP16");
    auto source = grad.to(at::kFloat);
    auto input = describe(source), saved = describe(mask);
    FluxStorage* out = nullptr;
    check(flux_dropout_f32(&input, &saved, static_cast<float>(scale), 0, 0, 0, &out, nullptr));
    return from_storage(out, grad.sizes(), at::kFloat).to(grad.scalar_type());
}

at::Tensor flux_gelu_backward(const at::Tensor& grad, const at::Tensor& x, c10::string_view mode) {
    TORCH_CHECK(mode == "none" || mode == "tanh", "Invalid GELU approximation mode");
    TORCH_CHECK(grad.sizes() == x.sizes() && grad.scalar_type() == at::kFloat, "Expected matching FP32 gradients");
    return mode == "none" ? binary_tensor<FLUX_GELU_BACKWARD>(grad, x)
                          : binary_tensor<FLUX_GELU_TANH_BACKWARD>(grad, x);
}

at::Tensor flux_threshold_backward(const at::Tensor& grad, const at::Tensor& x, const at::Scalar& threshold) {
    TORCH_CHECK(grad.sizes() == x.sizes() && grad.scalar_type() == at::kFloat, "Expected matching FP32 gradients");
    return binary_tensor_alpha<FLUX_THRESHOLD_BACKWARD>(grad, x, threshold);
}

at::Tensor gelu(const at::Tensor& self, c10::string_view approximate) {
    TORCH_CHECK(approximate == "none" || approximate == "tanh", "Invalid GELU approximation mode");
    const auto input = describe(self);
    FluxStorage* result = nullptr;
    check(flux_gelu_f32(&input, approximate == "tanh", &result));
    return from_storage(result, self.sizes(), at::kFloat);
}

template <FluxReduceOp op>
at::Tensor reduce_axes(const at::Tensor& self, at::OptionalIntArrayRef dims, bool keepdim,
                       std::optional<at::ScalarType> dtype) {
    if (self.scalar_type() == at::kHalf) {
        TORCH_CHECK_NOT_IMPLEMENTED(!dtype || *dtype == at::kHalf || *dtype == at::kFloat,
                                    "FP16 axis reductions require FP16 or FP32 output");
        auto promoted = self.contiguous().to(at::kFloat);
        auto result = reduce_axes<op>(promoted, dims, keepdim, at::kFloat);
        return result.to(dtype.value_or(at::kHalf));
    }
    TORCH_CHECK_NOT_IMPLEMENTED(self.scalar_type() == at::kFloat && dtype.value_or(at::kFloat) == at::kFloat,
                                "FluxCompute axis reductions require FP32");
    const auto rank = std::max<int64_t>(1, self.dim());
    TORCH_CHECK(rank <= 64, "at most 64 dimensions supported");
    uint64_t mask = 0;
    if (dims && !dims->empty()) {
        for (auto axis : *dims) {
            const auto bit = uint64_t{1} << at::maybe_wrap_dim(axis, rank);
            TORCH_CHECK(!(mask & bit), "duplicate reduction axis");
            mask |= bit;
        }
    } else {
        mask = UINT64_MAX >> (64 - rank);
    }
    if (self.dim() == 0) return reduce<op>(self, dtype);
    std::vector<int64_t> shape;
    for (int64_t i = 0; i < rank; ++i) {
        if (!(mask & (uint64_t{1} << i))) shape.push_back(self.size(i));
        else if (keepdim) shape.push_back(1);
    }
    const auto input = describe(self);
    FluxStorage* result = nullptr;
    check(flux_reduce_axes_f32(op, &input, mask, &result));
    return from_storage(result, shape, at::kFloat);
}

using OptionalTensor = std::optional<at::Tensor>;
using NormResult = std::tuple<at::Tensor, at::Tensor, at::Tensor>;

std::vector<int64_t> norm_axes(const at::Tensor& x, c10::SymIntArrayRef normalized,
                               const OptionalTensor& weight, const OptionalTensor& bias) {
    TORCH_CHECK_NOT_IMPLEMENTED(x.scalar_type() == at::kFloat, "FluxCompute LayerNorm requires FP32");
    TORCH_CHECK(!normalized.empty() && normalized.size() <= x.sizes().size(),
                "invalid normalized_shape rank");
    const auto first = x.dim() - static_cast<int64_t>(normalized.size());
    const auto shape = x.sizes().slice(first);
    std::vector<int64_t> dims;
    for (int64_t i = first; i < x.dim(); ++i) {
        TORCH_CHECK(x.size(i) == normalized[i-first].expect_int(), "normalized_shape mismatch");
        dims.push_back(i);
    }
    for (auto param : {&weight, &bias}) {
        if (*param && (*param)->defined()) {
            TORCH_CHECK((*param)->sizes() == shape && (*param)->device() == x.device() &&
                        (*param)->scalar_type() == at::kFloat, "invalid LayerNorm affine parameter");
        }
    }
    return dims;
}

NormResult flux_layer_norm(const at::Tensor& x, c10::SymIntArrayRef normalized,
                           const OptionalTensor& weight, const OptionalTensor& bias, double eps) {
    auto dims = norm_axes(x, normalized, weight, bias);
    if (x.numel() && full_storage(x) && weight && weight->defined() && full_storage(*weight) &&
        bias && bias->defined() && full_storage(*bias)) {
        const auto input = describe(x), w = describe(*weight), b = describe(*bias);
        auto stats = x.sizes().vec();
        for (auto i : dims) stats[i] = 1;
        FluxStorage* results[3] = {};
        check(flux_affine_norm_f32(&input, &w, &b, static_cast<float>(eps), &results));
        if (results[0]) {
            StorageOwner m(results[1], flux_storage_free), r(results[2], flux_storage_free);
            return {from_storage(results[0], x.sizes(), at::kFloat),
                    from_storage(m.release(), stats, at::kFloat),
                    from_storage(r.release(), stats, at::kFloat)};
        }
    }
    auto mean = x.mean(dims, true);
    auto centered = x - mean;
    auto variance = (centered * centered).mean(dims, true);
    auto rstd = at::rsqrt(variance + eps);
    auto out = centered * rstd;
    if (weight && weight->defined()) out = out * *weight;
    if (bias && bias->defined()) out = out + *bias;
    return {out, mean, rstd};
}

NormResult flux_layer_norm_backward(const at::Tensor& grad, const at::Tensor& x,
        c10::SymIntArrayRef normalized, const at::Tensor& mean, const at::Tensor& rstd,
        const OptionalTensor& weight, const OptionalTensor& bias, std::array<bool,3> mask) {
    auto dims = norm_axes(x, normalized, weight, bias);
    auto stats = x.sizes().vec();
    for (auto i : dims) stats[i] = 1;
    TORCH_CHECK(grad.sizes() == x.sizes() && mean.sizes() == stats && rstd.sizes() == stats,
                "invalid LayerNorm backward shape");
    std::vector<int64_t> outer;
    for (int64_t i = 0; i < dims.front(); ++i) outer.push_back(i);
    auto sum_outer = [&](const at::Tensor& t) {
        return outer.empty() ? t.clone() : t.sum(outer);
    };
    at::Tensor dx, dw, db, unit;
    if (mask[0] || mask[1]) unit = (x - mean) * rstd;
    if (mask[0]) {
        auto g = weight && weight->defined() ? grad * *weight : grad;
        dx = (g - g.mean(dims, true) - unit * (g * unit).mean(dims, true)) * rstd;
    }
    if (mask[1] && weight && weight->defined()) dw = sum_outer(grad * unit);
    if (mask[2] && bias && bias->defined()) db = sum_outer(grad);
    return {dx, dw, db};
}

at::Tensor flux_softmax_backward(const at::Tensor& grad, const at::Tensor& out,
                                 int64_t dim, at::ScalarType dtype) {
    TORCH_CHECK_NOT_IMPLEMENTED(dtype == at::kFloat && grad.scalar_type() == dtype &&
                                out.scalar_type() == dtype, "FluxCompute softmax backward requires FP32");
    TORCH_CHECK(grad.sizes() == out.sizes(), "softmax gradient shape mismatch");
    if (out.numel() && full_storage(grad) && full_storage(out) &&
        (dim == -1 || dim == std::max<int64_t>(1, out.dim()) - 1)) {
        const auto y = describe(out), g = describe(grad);
        FluxStorage* result = nullptr;
        check(flux_softmax_vjp_f32(&y, &g, &result));
        return from_storage(result, out.sizes(), at::kFloat);
    }
    return out * (grad - (grad * out).sum({dim}, true));
}

at::Tensor flux_cumsum(const at::Tensor& x, int64_t dim, std::optional<at::ScalarType> dtype) {
    TORCH_CHECK_NOT_IMPLEMENTED(x.scalar_type() == at::kFloat && dtype.value_or(at::kFloat) == at::kFloat,
                                "FluxCompute cumsum requires FP32");
    auto input = describe(x);
    FluxStorage* result = nullptr;
    check(flux_scan_f32(&input, at::maybe_wrap_dim(dim, x.dim()), &result));
    return from_storage(result, x.sizes(), at::kFloat);
}

at::Tensor flux_flip(const at::Tensor& x, at::IntArrayRef dims) {
    TORCH_CHECK_NOT_IMPLEMENTED(x.dim() <= 64 && x.scalar_type() == at::kFloat, "flip requires FP32 rank <= 64");
    uint64_t mask = 0;
    for (auto d : dims) {
        const auto bit = uint64_t{1} << at::maybe_wrap_dim(d, x.dim());
        TORCH_CHECK(!(mask & bit), "repeated flip axis");
        mask |= bit;
    }
    auto input = describe(x);
    FluxStorage* result = nullptr;
    check(flux_flip_f32(&input, x.dim() ? mask : 0, &result));
    return from_storage(result, x.sizes(), at::kFloat);
}

at::Tensor safe_rows(const at::Tensor& x, int64_t dim, std::optional<at::ScalarType> dtype) {
    TORCH_CHECK_NOT_IMPLEMENTED(x.scalar_type() == at::kFloat && dtype.value_or(at::kFloat) == at::kFloat,
                                "FluxCompute safe softmax requires FP32");
    const auto input = describe(x);
    FluxStorage* result = nullptr;
    check(flux_safe_softmax_f32(&input, dim, &result));
    return from_storage(result, x.sizes(), at::kFloat);
}

at::Tensor flux_softmax(const at::Tensor& self, int64_t dim, bool half_to_float) {
    TORCH_CHECK_NOT_IMPLEMENTED(self.scalar_type() == at::kFloat && !half_to_float,
                                "FluxCompute softmax requires FP32 input and output");
    const int64_t rank = std::max<int64_t>(1, self.dim());
    TORCH_CHECK_INDEX(dim >= -rank && dim < rank, "softmax dimension out of range");
    TORCH_CHECK_NOT_IMPLEMENTED(dim == -1 || dim == rank - 1,
                                "FluxCompute softmax requires the last dimension");
    const auto input = describe(self);
    FluxStorage* result = nullptr;
    check(flux_softmax_f32(&input, dim, &result));
    return from_storage(result, self.sizes(), at::kFloat);
}

at::Tensor& flux_zero(at::Tensor& self) {
    auto output = describe(self);
    check(flux_fill_f32(&output, 0.0f));
    return self;
}

at::Tensor& fill(at::Tensor& self, const at::Scalar& value) {
    auto output = describe(self);
    check(flux_fill_f32(&output, value.toFloat()));
    return self;
}
} // namespace

TORCH_LIBRARY_IMPL(aten, PrivateUse1, ops) {
    ops.impl("empty.memory_format", TORCH_FN(flux_empty));
    ops.impl("empty_strided", TORCH_FN(flux_empty_strided));
    ops.impl("as_strided", TORCH_FN(flux_as_strided));
    ops.impl("view", TORCH_FN(flux_view));
    ops.impl("_reshape_alias", TORCH_FN(reshape_alias));
    ops.impl("copy_", TORCH_FN(flux_copy));
    ops.impl("_copy_from", TORCH_FN(copy_from));
    ops.impl("_local_scalar_dense", TORCH_FN(local_scalar));
    ops.impl("add.Scalar", TORCH_FN(binary_scalar_alpha<FLUX_ADD>));
    ops.impl("add.Tensor", TORCH_FN(binary_tensor_alpha<FLUX_ADD>));
    ops.impl("mul_.Scalar", TORCH_FN(update_mul_scalar));
    ops.impl("mul_.Tensor", TORCH_FN(update_mul));
    ops.impl("add_.Scalar", TORCH_FN(update_add_scalar));
    ops.impl("lerp_.Scalar", TORCH_FN(update_lerp));
    ops.impl("addcmul_", TORCH_FN(update_product<false>));
    ops.impl("addcdiv_", TORCH_FN(update_product<true>));
    ops.impl("add_.Tensor", TORCH_FN(flux_add_inplace));
    ops.impl("sub.Scalar", TORCH_FN(binary_scalar_alpha<FLUX_SUB>));
    ops.impl("sub.Tensor", TORCH_FN(binary_tensor_alpha<FLUX_SUB>));
    ops.impl("mul.Scalar", TORCH_FN(binary_scalar<FLUX_MUL>));
    ops.impl("mul.Tensor", TORCH_FN(binary_tensor<FLUX_MUL>));
    ops.impl("div.Scalar", TORCH_FN(binary_scalar<FLUX_DIV>));
    ops.impl("div.Tensor", TORCH_FN(binary_tensor<FLUX_DIV>));
    ops.impl("relu", TORCH_FN(unary<FLUX_RELU>));
    ops.impl("silu", TORCH_FN(unary<FLUX_SILU>));
    ops.impl("tanh", TORCH_FN(unary<FLUX_TANH>));
    ops.impl("neg", TORCH_FN(unary<FLUX_NEG>));
    ops.impl("abs", TORCH_FN(unary<FLUX_ABS>));
    ops.impl("rsqrt", TORCH_FN(unary<FLUX_RSQRT>));
    ops.impl("silu_backward", TORCH_FN(binary_tensor<FLUX_SILU_BACKWARD>));
    ops.impl("sigmoid_backward", TORCH_FN(binary_tensor<FLUX_SIGMOID_BACKWARD>));
    ops.impl("tanh_backward", TORCH_FN(binary_tensor<FLUX_TANH_BACKWARD>));
    ops.impl("sigmoid", TORCH_FN(unary<FLUX_SIGMOID>));
    ops.impl("exp", TORCH_FN(unary<FLUX_EXP>));
    ops.impl("log", TORCH_FN(unary<FLUX_LOG>));
    ops.impl("sqrt", TORCH_FN(unary<FLUX_SQRT>));
    ops.impl("sin", TORCH_FN(unary<FLUX_SIN>));
    ops.impl("cos", TORCH_FN(unary<FLUX_COS>));
    ops.impl("sum.dim_IntList", TORCH_FN(reduce_axes<FLUX_SUM>));
    ops.impl("mean.dim", TORCH_FN(reduce_axes<FLUX_MEAN>));
    ops.impl("sum", TORCH_FN(reduce<FLUX_SUM>));
    ops.impl("mean", TORCH_FN(reduce<FLUX_MEAN>));
    ops.impl("bmm", TORCH_FN(bmm));
    ops.impl("mm", TORCH_FN(mm));
    ops.impl("addmm", TORCH_FN(addmm));
    ops.impl("native_dropout", TORCH_FN(flux_dropout));
    ops.impl("native_dropout_backward", TORCH_FN(flux_dropout_backward));
    ops.impl("gelu_backward", TORCH_FN(flux_gelu_backward));
    ops.impl("threshold_backward", TORCH_FN(flux_threshold_backward));
    ops.impl("index_select", TORCH_FN(flux_index_select));
    ops.impl("embedding_dense_backward", TORCH_FN(flux_embedding_grad));
    ops.impl("_log_softmax", TORCH_FN(flux_log_softmax));
    ops.impl("_log_softmax_backward_data", TORCH_FN(flux_log_softmax_grad));
    ops.impl("nll_loss_forward", TORCH_FN(flux_nll_forward));
    ops.impl("nll_loss_backward", TORCH_FN(flux_nll_backward));
    ops.impl("cat", TORCH_FN(cat_tensors));
    ops.impl("eq.Scalar", TORCH_FN(compare_scalar<0>));
    ops.impl("eq.Tensor", TORCH_FN(compare_tensor<0>));
    ops.impl("ne.Scalar", TORCH_FN(compare_scalar<1>));
    ops.impl("ne.Tensor", TORCH_FN(compare_tensor<1>));
    ops.impl("lt.Scalar", TORCH_FN(compare_scalar<2>));
    ops.impl("lt.Tensor", TORCH_FN(compare_tensor<2>));
    ops.impl("le.Scalar", TORCH_FN(compare_scalar<3>));
    ops.impl("le.Tensor", TORCH_FN(compare_tensor<3>));
    ops.impl("gt.Scalar", TORCH_FN(compare_scalar<4>));
    ops.impl("gt.Tensor", TORCH_FN(compare_tensor<4>));
    ops.impl("ge.Scalar", TORCH_FN(compare_scalar<5>));
    ops.impl("ge.Tensor", TORCH_FN(compare_tensor<5>));
    ops.impl("where.self", TORCH_FN(where_tensor));
    ops.impl("bitwise_and.Tensor", TORCH_FN(combine_masks<6>));
    ops.impl("logical_and", TORCH_FN(combine_masks<6>));
    ops.impl("bitwise_or.Tensor", TORCH_FN(combine_masks<7>));
    ops.impl("logical_or", TORCH_FN(combine_masks<7>));
    ops.impl("bitwise_xor.Tensor", TORCH_FN(combine_masks<8>));
    ops.impl("logical_xor", TORCH_FN(combine_masks<8>));
    ops.impl("bitwise_not", TORCH_FN(invert_mask));
    ops.impl("logical_not", TORCH_FN(flux_not));
    ops.impl("masked_fill.Scalar", TORCH_FN(masked_scalar));
    ops.impl("masked_fill_.Scalar", TORCH_FN(masked_inplace));
    ops.impl("gelu", TORCH_FN(gelu));
    ops.impl("native_layer_norm", TORCH_FN(flux_layer_norm));
    ops.impl("native_layer_norm_backward", TORCH_FN(flux_layer_norm_backward));
    ops.impl("_softmax_backward_data", TORCH_FN(flux_softmax_backward));
    ops.impl("cumsum", TORCH_FN(flux_cumsum));
    ops.impl("flip", TORCH_FN(flux_flip));
    ops.impl("_safe_softmax", TORCH_FN(safe_rows));
    ops.impl("_softmax", TORCH_FN(flux_softmax));
    ops.impl("zero_", TORCH_FN(flux_zero));
    ops.impl("fill_.Scalar", TORCH_FN(fill));
}

TORCH_LIBRARY(flux_compute, ops) {
    ops.def("attention_training_available() -> bool", []() { return flux_attention_training_available() == 0; });
    ops.def("composite_sdpa(Tensor q, Tensor k, Tensor v, Tensor? mask, float dropout, bool causal, float? scale, bool gqa) -> Tensor",
            TORCH_FN(at::compositeimplicitautograd::scaled_dot_product_attention));
    ops.def("compact_attention(Tensor[] inputs, float scale, bool causal) -> Tensor[]", TORCH_FN(compact_attention));
    ops.def("short_attention(Tensor q, Tensor k, Tensor v, float scale, bool causal, bool save) -> (Tensor, Tensor?)", TORCH_FN(short_attention));
    ops.def("set_rng(int seed, int counter) -> ()", TORCH_FN(set_rng));
    ops.def("get_rng() -> (int, int)", TORCH_FN(get_rng));
    ops.def("is_available() -> bool", TORCH_FN(available));
    ops.def("synchronize() -> ()", TORCH_FN(synchronize));
    ops.def("stats() -> (int, int, int, int)", TORCH_FN(device_stats));
    ops.def("mm_profiled(Tensor left, Tensor right) -> (Tensor, int)", TORCH_FN(mm_profiled));
}

#include <ATen/autocast_mode.h>

namespace at::autocast {
static Tensor flux_amp_linear(const Tensor& input, const Tensor& weight,
                              const std::optional<Tensor>& bias) {
    c10::impl::ExcludeDispatchKeyGuard guard(c10::DispatchKey::AutocastPrivateUse1);
    constexpr auto device = c10::DeviceType::PrivateUse1;
    const auto dtype = get_autocast_dtype(device);
    auto x = cached_cast(dtype, input, device);
    // Allow linear to flatten batch dimensions and use the addmm bias epilogue.
    if (bias && x.dim() > 2) x = x.contiguous();
    return at::linear(x, cached_cast(dtype, weight, device), cached_cast(dtype, bias, device));
}

TORCH_LIBRARY_IMPL(aten, AutocastPrivateUse1, m) {
    KERNEL_PRIVATEUSEONE(mm, lower_precision_fp)
    KERNEL_PRIVATEUSEONE(bmm, lower_precision_fp)
    KERNEL_PRIVATEUSEONE(matmul, lower_precision_fp)
    KERNEL_PRIVATEUSEONE(addmm, lower_precision_fp)
    m.impl("linear", TORCH_FN(flux_amp_linear));
    KERNEL_PRIVATEUSEONE(scaled_dot_product_attention, fp32)
    KERNEL_PRIVATEUSEONE(add, Tensor, promote)
    KERNEL_PRIVATEUSEONE(cross_entropy_loss, fp32)
    KERNEL_PRIVATEUSEONE(log_softmax, int, fp32_set_opt_dtype)
    KERNEL_PRIVATEUSEONE(silu, fp32)
    KERNEL_PRIVATEUSEONE(relu, fp32)
    KERNEL_PRIVATEUSEONE(gelu, fp32)
    KERNEL_PRIVATEUSEONE(layer_norm, fp32)
    KERNEL_PRIVATEUSEONE(native_layer_norm, fp32)
    KERNEL_PRIVATEUSEONE(softmax, int, fp32_set_opt_dtype)
    KERNEL_PRIVATEUSEONE(sum, fp32_set_opt_dtype)
    KERNEL_PRIVATEUSEONE(sum, dim_IntList, fp32_set_opt_dtype)
    KERNEL_PRIVATEUSEONE(mean, fp32_set_opt_dtype)
    KERNEL_PRIVATEUSEONE(mean, dim, fp32_set_opt_dtype)
}
} // namespace at::autocast

TORCH_LIBRARY_IMPL(_, AutocastPrivateUse1, m) {
    m.fallback(torch::CppFunction::makeFallthrough());
}
