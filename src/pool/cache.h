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
    inline T *Allocate(int size) {
        size = size*sizeof(T);
        int exp = round_up_pow2_exp(size);
        int rsize = 1u << exp;

        T *tensor_ptr;
        if (!cur[exp]) {
            cudaMalloc(&tensor_ptr, rsize);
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

    inline void Free(void *ptr, int size) {
        int exp = round_up_pow2_exp(size);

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
