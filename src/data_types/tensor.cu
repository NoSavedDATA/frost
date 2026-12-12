
#include <cstdint>
#include<string>
#include<vector>
#include<map>
#include<cstring>
#include<random>
#include<thread>
#include<cstdarg>

#include "../pool/include.h"
#include "../common/cu_commons.h"
#include "../cuda_kernels/calculate_grids.h"
#include "../cuda_threads/include.h"
#include "../tensor/include.h"
#include "../../src/nsk_cpp.h"
#include "include.h"


extern "C" float *zeros_cuda_pool(Scope_Struct *scope_struct, int size){
    float *tensor_ptr = tarena.Allocate<float>(size);
    cudaCheck(cudaMemsetAsync(tensor_ptr, 0, size*4, ThreadsStream[scope_struct->thread_id]));

    return tensor_ptr;
}


extern "C" float *cupool(Scope_Struct *scope_struct, int size){
    return tarena.Allocate<float>(size);
}




extern "C" float *randu_cpu(Scope_Struct *scope_struct, int size){
    return make_random_float_uniform(size);
}
extern "C" float *xavu_cuda(Scope_Struct *scope_struct, int size, int m, int n){
    float *tensor_cpu = make_xavier_uniform_float(size, m, n);
    float *tensor_ptr;
    cudaMalloc(&tensor_ptr, size*4);
    // float *tensor_ptr = tarena.Allocate<float>(size);
    cudaCheck(cudaMemcpyAsync(tensor_ptr, tensor_cpu, size*4, cudaMemcpyHostToDevice, ThreadsStream[scope_struct->thread_id]));
    free(tensor_cpu);
    return tensor_ptr;
}
extern "C" float *xavu_relu_cuda(Scope_Struct *scope_struct, int size, int m, int n){
    float *tensor_cpu = make_xavier_uniform_float_relu(size, m, n);

    float *tensor_ptr;
    cudaMalloc(&tensor_ptr, size*4);
    // float *tensor_ptr = tarena.Allocate<float>(size);
    cudaCheck(cudaMemcpyAsync(tensor_ptr, tensor_cpu, size*4, cudaMemcpyHostToDevice, ThreadsStream[scope_struct->thread_id]));
    free(tensor_cpu);
    return tensor_ptr;
}

extern "C" float *gpt_init_cuda(Scope_Struct *scope_struct, int size){
    float *tensor_cpu = make_gpt_init_float(size);
    float *tensor_ptr;
    cudaMalloc(&tensor_ptr, size*4);
    // float *tensor_ptr = tarena.Allocate<float>(size);
    cudaCheck(cudaMemcpyAsync(tensor_ptr, tensor_cpu, size*4, cudaMemcpyHostToDevice, ThreadsStream[scope_struct->thread_id]));
    free(tensor_cpu);
    return tensor_ptr;
}


extern "C" float *kaiming_cuda(Scope_Struct *scope_struct, int size, int m, int n, float scale){
    float *tensor_cpu = make_kaiming_uniform_float(size, m, n, scale);

    float *tensor_ptr;
    cudaMalloc(&tensor_ptr, size*4);
    // float *tensor_ptr = tarena.Allocate<float>(size);
    cudaCheck(cudaMemcpyAsync(tensor_ptr, tensor_cpu, size*4, cudaMemcpyHostToDevice, ThreadsStream[scope_struct->thread_id]));
    free(tensor_cpu);
    return tensor_ptr;
}
extern "C" float *conv_w_cuda(Scope_Struct *scope_struct, int size, int m, int n, float scale){
    float *tensor_cpu = make_conv_kaiming_float(size, m, n, scale);

    float *tensor_ptr;
    cudaMalloc(&tensor_ptr, size*4);
    // float *tensor_ptr = tarena.Allocate<float>(size);
    cudaCheck(cudaMemcpyAsync(tensor_ptr, tensor_cpu, size*4, cudaMemcpyHostToDevice, ThreadsStream[scope_struct->thread_id]));
    free(tensor_cpu);
    return tensor_ptr;
}
extern "C" float *randu_cuda(Scope_Struct *scope_struct, int size){
    float *tensor_cpu = make_random_float_uniform(size);

    float *tensor_ptr;
    cudaMalloc(&tensor_ptr, size*4);
    cudaCheck(cudaMemcpyAsync(tensor_ptr, tensor_cpu, size*4, cudaMemcpyHostToDevice, ThreadsStream[scope_struct->thread_id]));
    free(tensor_cpu);
    return tensor_ptr;
}
extern "C" float *zeros_cuda(Scope_Struct *scope_struct, int size){
    float *tensor_ptr;
    cudaMalloc(&tensor_ptr, size*4);
    cudaCheck(cudaMemsetAsync(tensor_ptr, 0, size*4, ThreadsStream[scope_struct->thread_id]));
    return tensor_ptr;
}
extern "C" float *zeros_cucache(Scope_Struct *scope_struct, int size){
    float *tensor_ptr = __tcache__.Allocate<float>(size);
    cudaCheck(cudaMemsetAsync(tensor_ptr, 0, size*4, ThreadsStream[scope_struct->thread_id]));
    return tensor_ptr;
}
extern "C" float *ones_cuda(Scope_Struct *scope_struct, int size){

    float *tensor_ptr;
    cudaMalloc(&tensor_ptr, size*4);

    float *tensor_cpu = make_ones_float(size);
    cudaCheck(cudaMemcpyAsync(tensor_ptr, tensor_cpu, size*4, cudaMemcpyHostToDevice, ThreadsStream[scope_struct->thread_id]));
    free(tensor_cpu);

    // cudaCheck(cudaMemsetAsync(tensor_ptr, 0, size*4, ThreadsStream[scope_struct->thread_id]));
    return tensor_ptr;
}


extern "C" void *randu_bf16_cuda(Scope_Struct *scope_struct, int size){
    uint16_t *tensor_cpu = make_random_bf16_uniform(size);

    uint16_t *tensor_ptr;
    cudaMalloc(&tensor_ptr, size*2);
    // float *tensor_ptr = tarena.Allocate<float>(size);
    cudaCheck(cudaMemcpyAsync(tensor_ptr, tensor_cpu, size*2, cudaMemcpyHostToDevice, ThreadsStream[scope_struct->thread_id]));
    free(tensor_cpu);
    return tensor_ptr;
}
extern "C" void *zeros_bf16_cuda(Scope_Struct *scope_struct, int size){
    uint16_t *tensor_ptr = __tcache__.Allocate<uint16_t>(size);
    // uint16_t *tensor_ptr = tarena.Allocate<uint16_t>(size);
    cudaCheck(cudaMemsetAsync(tensor_ptr, 0, size*2, ThreadsStream[scope_struct->thread_id]));
    return tensor_ptr;
}
extern "C" void *zeros_bf16_cuda_pool(Scope_Struct *scope_struct, int size){
    uint16_t *tensor_ptr = tarena.Allocate<uint16_t>(size);
    cudaCheck(cudaMemsetAsync(tensor_ptr, 0, size*2, ThreadsStream[scope_struct->thread_id]));
    return tensor_ptr;
}

extern "C" void *bf16_cucache(Scope_Struct *scope_struct, int size){
    return __tcache__.Allocate<uint16_t>(size);
}
extern "C" void *bf16_cupool(Scope_Struct *scope_struct, int size){
    return tarena.Allocate<uint16_t>(size);
}



extern "C" void float_pp_Clean_Up(void *ptr, int tid) {
    // std::cout << "" << ptr << "\n";
    // float *fptr = *(float**)ptr;
    // if (fptr)
    //     cudaFree(fptr);
}
extern "C" void float_cpu_Clean_Up(void *ptr, int tid) {
    // std::cout << "float cpu" << ptr << "\n";
    float *fptr = *(float**)ptr;
    if (fptr)
        cudaFree(fptr);
}


