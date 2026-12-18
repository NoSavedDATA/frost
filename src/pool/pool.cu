#include "pool.h"

TensorArena tarena;

TensorSpan::TensorSpan(size_t elem_size) : elem_size(elem_size) {
    // pages = std::max(1, (elem_size + page_size - 1) / page_size);
    pages = std::max<size_t>(1, (elem_size + page_size - 1) / page_size);
    size_t total_bytes = pages * page_size;
    N = total_bytes / elem_size;
    if (N==0) {
        std::cout << "\n\t\033[31mBad Tensor Span" << "\033[0m\n\n";
        std::cout << "total_bytes: " << total_bytes << "\n"; 
        std::cout << "elem_size: " << elem_size << "\n"; 
        std::cout << "pages: " << pages << "\n"; 
        std::exit(1);
    }

    cudaMalloc(&addr, total_bytes);

    cudaError_t err = cudaMalloc(&addr, total_bytes);
    if (err != cudaSuccess) {
        size_t free_mem = 0, total_mem = 0;
        cudaMemGetInfo(&free_mem, &total_mem);
        std::cout << "\n\n\033[31mGPU memory allocation failed: " << cudaGetErrorString(err) << "\033[0m\n\n";
        std::cout << "\n\trequested " << (total_bytes >> 20) << " MB\n\tfree " << (free_mem >> 20) << " MB\n\ttotal " << (total_mem >> 20) << " MB\n";
        std::exit(1);
    }
}


TensorArena::TensorArena() {}

void TensorArena::Reset() {
    for (int i=0; i<TSPANS; ++i) {
        TensorSpan *span = cur_span[i];
        TensorSpan *head = span;
        int j=0;
        while (span) {
            span->free_idx=0;
            head = span;
            span=span->prev;
            if (j++>99999) {
                std::cout << "TArena POST J>10" << "\n";
                std::exit(1);
            }
        }
        cur_span[i] = head;
    }
}

extern "C" float tarena_reset(Scope_Struct *ctx) {
    tarena.Reset();
    return 0;
}


extern "C" void *pool_alloc_float_pp(Scope_Struct *ctx, int size) {
    return (void*)tarena.Allocate<float>(size);
}
extern "C" void *pool_alloc_bf16_pp(Scope_Struct *ctx, int size) {
    return (void*)tarena.Allocate<uint16_t>(size);
}

extern "C" float float_pp_protect(Scope_Struct *ctx, void *ptr, int size) {
    float *tensor_ptr;
    cudaMalloc(&tensor_ptr, size*4);
    cudaMemcpy(tensor_ptr, *(float**)ptr, size*4, cudaMemcpyDeviceToDevice);
    *(void**)ptr = tensor_ptr;
    return 0;
}

