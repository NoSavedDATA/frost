#pragma once

#include "../../../src/nsk_cpp.h"
#include <filesystem>

constexpr int CacheSPANS = 64;


struct TensorStack {
    TensorStack *prev=nullptr;
    void *tensor_ptr=nullptr;
};

struct TensorCache {
    std::array<TensorStack*, CacheSPANS> cur;

    TensorCache() {
        for (int i=0;i<CacheSPANS;++i)
            cur[i]=nullptr;
    }

    template<typename T>
    inline T *Allocate(size_t size) {
        size_t bytes = size * sizeof(T);
        int exp = round_up_pow2_exp(bytes);
        size_t rsize = 1ULL << exp;

        T *tensor_ptr;
        if (!cur[exp]) {
            cudaError_t err = cudaMalloc(&tensor_ptr, rsize);
            if (err != cudaSuccess) {
                size_t free_mem = 0, total_mem = 0;
                cudaMemGetInfo(&free_mem, &total_mem);
                // std::cout << "\n\t\033[33m" << << "\033[0m\n\n";
                std::cout << "\n\n\033[31mGPU memory allocation failed: " << cudaGetErrorString(err) << "\033[0m\n\n";
                std::cout << "\n\trequested " << (rsize >> 20) << " MB\n\tfree " << (free_mem >> 20) << " MB\n\ttotal " << (total_mem >> 20) << " MB\n";
                std::exit(0);
            }
        } else {
            tensor_ptr = (T*)cur[exp]->tensor_ptr;
            TensorStack *_cur = cur[exp];
            cur[exp] = cur[exp]->prev;
            delete _cur;
        }
        // std::cout << "alloc size " << size << "\n";
        // std::cout << "alloc exp " << exp << "\n";
        // std::cout << "alloc rsize " << rsize << "\n";
        // std::cout << "ptr " << tensor_ptr<< "\n";
        // std::cout << "\n";
        return tensor_ptr;
    }

    inline void Free(void *ptr, size_t size) {
        // std::cout << "free in cache: " << ptr << "\n";
        // std::cout << "size: " << size << "\n";
        int exp = round_up_pow2_exp(size);
        // std::cout << "exp: " << exp << "\n";

        if (!cur[exp]) {
            cur[exp] = new TensorStack();
        } else {
            TensorStack *_cur = new TensorStack();
            _cur->prev = cur[exp];
            cur[exp] = _cur;
        }

        cur[exp]->tensor_ptr = ptr;
    }
};


extern TensorCache __tcache__;
