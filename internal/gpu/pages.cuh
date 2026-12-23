// Stable virtual addresses keep attention kernels and captured CUDA graphs
// usable across page changes. Each mapping is one physical allocation so
// shrinking an edited prompt never needs to copy its retained prefix.
#include <cuda.h>

static CUmemAllocationProp wm_kv_properties() {
    CUmemAllocationProp props = {};
    props.type = CU_MEM_ALLOCATION_TYPE_PINNED;
    props.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    props.location.id = 0;
    return props;
}

size_t wm_kv_granularity() {
    int supported = 0;
    size_t page = 0;
    CUmemAllocationProp props = wm_kv_properties();
    if (cudaSetDevice(0) != cudaSuccess ||
        cuDeviceGetAttribute(&supported, CU_DEVICE_ATTRIBUTE_VIRTUAL_ADDRESS_MANAGEMENT_SUPPORTED, 0) != CUDA_SUCCESS ||
        !supported || cuMemGetAllocationGranularity(&page, &props, CU_MEM_ALLOC_GRANULARITY_MINIMUM) != CUDA_SUCCESS)
        return 0;
    return page;
}

void *wm_kv_reserve(size_t bytes) {
    CUdeviceptr address;
    if (cudaSetDevice(0) != cudaSuccess || cuMemAddressReserve(&address, bytes, 0, 0, 0) != CUDA_SUCCESS)
        return nullptr;
    return (void *)address;
}

static size_t wm_kv_trim(CUdeviceptr address, size_t old, size_t next, size_t page) {
    while (old > next && cuMemUnmap(address + old - page, page) == CUDA_SUCCESS)
        old -= page;
    return old;
}

size_t wm_kv_resize(void *base, size_t old, size_t next, size_t page) {
    // Each call can arrive on a different Go worker thread.
    if (cudaSetDevice(0) != cudaSuccess) return old;
    CUdeviceptr address = (CUdeviceptr)base;
    if (next <= old) return wm_kv_trim(address, old, next, page);
    CUmemAllocationProp props = wm_kv_properties();
    size_t end = old;
    for (; end < next; end += page) {
        CUmemGenericAllocationHandle handle;
        if (cuMemCreate(&handle, page, &props, 0) != CUDA_SUCCESS) break;
        CUresult rc = cuMemMap(address + end, page, 0, handle, 0);
        cuMemRelease(handle); // the mapping holds its own reference
        if (rc != CUDA_SUCCESS) break;
    }
    CUmemAccessDesc access = {};
    access.location = props.location;
    access.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
    if (end == next && cuMemSetAccess(address + old, next - old, &access, 1) == CUDA_SUCCESS)
        return end;
    wm_kv_trim(address, end, old, page);
    return old;
}

void wm_kv_release(void *base, size_t bytes, size_t capacity, size_t page) {
    if (cudaSetDevice(0) != cudaSuccess) return;
    wm_kv_trim((CUdeviceptr)base, bytes, 0, page);
    cuMemAddressFree((CUdeviceptr)base, capacity);
}

// A mapping retains the physical allocation independently of the source.
// The decoder detaches a page before a branch writes to any of its rows.
int wm_kv_alias(void *base, void *src, size_t bytes, size_t page) {
    if (cudaSetDevice(0) != cudaSuccess) return -1;
    CUdeviceptr address = (CUdeviceptr)base;
    size_t end = 0;
    for (; end < bytes; end += page) {
        CUmemGenericAllocationHandle handle;
        if (cuMemRetainAllocationHandle(&handle, (char *)src + end) != CUDA_SUCCESS) break;
        CUresult rc = cuMemMap(address + end, page, 0, handle, 0);
        cuMemRelease(handle);
        if (rc != CUDA_SUCCESS) break;
    }
    CUmemAccessDesc access = {};
    access.location = wm_kv_properties().location;
    access.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
    if (end == bytes && cuMemSetAccess(address, bytes, &access, 1) == CUDA_SUCCESS) return 0;
    wm_kv_trim(address, end, 0, page);
    return -1;
}
