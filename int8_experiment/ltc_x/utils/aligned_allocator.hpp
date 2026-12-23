#pragma once

#include <cstddef>
#include <cstdlib>
#include <malloc.h>
// Release portability patch: Windows aligned allocation or POSIX equivalent.
#include <new>

namespace ltc_x {

/**
 * @brief STL-compatible allocator for aligned memory.
 * 
 * @tparam T Type of elements
 * @tparam Alignment Alignment in bytes (must be power of 2)
 */
template <typename T, std::size_t Alignment>
struct AlignedAllocator {
    using value_type = T;

    AlignedAllocator() noexcept = default;

    template <typename U>
    AlignedAllocator(const AlignedAllocator<U, Alignment>&) noexcept {}

    T* allocate(std::size_t n) {
        if (n == 0) return nullptr;
        
        // Ensure we don't overflow during size calculation
        if (n > static_cast<std::size_t>(-1) / sizeof(T)) {
            throw std::bad_alloc();
        }

        void* ptr = nullptr;
#ifdef _WIN32
        ptr = _aligned_malloc(n * sizeof(T), Alignment);
#else
        static_assert(Alignment >= alignof(void*) && (Alignment & (Alignment - 1)) == 0,
                      "Alignment must be a power of two and at least pointer alignment");
        if (posix_memalign(&ptr, Alignment, n * sizeof(T)) != 0) ptr = nullptr;
#endif
        if (!ptr) {
            throw std::bad_alloc();
        }

        return static_cast<T*>(ptr);
    }

    void deallocate(T* p, std::size_t /*n*/) noexcept {
        #ifdef _WIN32
        _aligned_free(p);
#else
        std::free(p);
#endif
    }

    template <typename U>
    struct rebind {
        using other = AlignedAllocator<U, Alignment>;
    };

    bool operator==(const AlignedAllocator&) const noexcept { return true; }
    bool operator!=(const AlignedAllocator&) const noexcept { return false; }
};

} // namespace ltc_x
