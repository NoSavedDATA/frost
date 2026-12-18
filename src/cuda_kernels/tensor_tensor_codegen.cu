#include <vector>
#include <iostream>
#include <cuda_runtime.h>

#include <execinfo.h>
#include <unistd.h>

#include "../../../src/nsk_cpp.h"


#include "../pool/include.h"
#include "../common/cu_commons.h"
#include "../cuda_threads/include.h"
#include "../mma/general.h"
#include "../tensor/include.h"
#include "activation_functions/activation_kernels.h"
#include "include.h"

extern "C" float *add_tensors(Scope_Struct *scope_struct, float *x, float *y, int dims) {
    int tid = scope_struct->thread_id;
    cudaStream_t stream = ThreadsStream[tid];
    // float *tensor_ptr = tarena.Allocate<float>(dims);
    float *z = __tcache__.Allocate<float>(dims);

    add_forward<<<(dims+255)/256, 256, 0, stream>>>(z, x, y, dims);
    return z;
}

extern "C" float acc_tensors(Scope_Struct *scope_struct, float *x, float *y, int dims) {
    int tid = scope_struct->thread_id;
    cudaStream_t stream = ThreadsStream[tid];

    add_inplace<<<(dims+255)/256, 256, 0, stream>>>(x, y, dims);
    return 0;
}

extern "C" uint16_t *mma_tensors_bf16(Scope_Struct *scope_struct, uint16_t *x, uint16_t *y, int m, int n, int p) {
    int tid = scope_struct->thread_id;
    cudaStream_t stream = ThreadsStream[tid];
    // uint16_t *z = tarena.Allocate<uint16_t>(m*p);
    uint16_t *z = __tcache__.Allocate<uint16_t>(m*p);
    matmul_forward_bf16(z, x, y,
                  m, n, p, tid);
    return z;
}
extern "C" float *mma_tensors(Scope_Struct *scope_struct, float *x, float *y, int m, int n, int p) {
    int tid = scope_struct->thread_id;
    cudaStream_t stream = ThreadsStream[tid];
    // float *z = tarena.Allocate<float>(m*p);
    float *z = __tcache__.Allocate<float>(m*p);
    matmul_forward(z, x, y,
                  m, n, p, tid);
    return z;
}


extern "C" float *relu_k(Scope_Struct *scope_struct, float *x, int dims_prod) {
  int tid = scope_struct->thread_id;
  cudaStream_t stream = ThreadsStream[tid];

  int grid_size, block_size;
  CalculateGridAndBlockSizes(dims_prod, grid_size, block_size);
  float *out = tarena.Allocate<float>(dims_prod);
  
  relu_forward<<<grid_size, block_size, 0, stream>>>(x, out, dims_prod);

  return out;
}
extern "C" int relu_backward_k(Scope_Struct *scope_struct,
                               float *y, float *dinp, float *dout,
                               int dims_prod) {
  int tid = scope_struct->thread_id;
  cudaStream_t stream = ThreadsStream[tid];

  int grid_size, block_size;
  CalculateGridAndBlockSizes(dims_prod, grid_size, block_size);
  
  relu_backward1<<<grid_size, block_size, 0, stream>>>(y, dinp, dout, dims_prod);

  return 0;
}

extern "C" float *softmax_k(Scope_Struct *scope_struct, float *x, int M, int N) {
  int tid = scope_struct->thread_id;
  cudaStream_t stream = ThreadsStream[tid];
  int dims_prod = M*N;

  std::vector<int> grid_block_mem_sizes;
  grid_block_mem_sizes = CalculateGridAndBlockSizes(dims_prod);
  int grid_size  = M;
  int block_size = grid_block_mem_sizes[1];
  int shared_mem_size = 2 * block_size / 32 * sizeof(float);
  float *probs = tarena.Allocate<float>(dims_prod);

  
  softmax_forward_kernel4<<<grid_size, block_size, shared_mem_size, stream>>>(x, probs, M, N);

  return probs;
}


static bool is_ident_char(char c) {
    return std::isalnum(static_cast<unsigned char>(c)) || c == '_' || c == '$';
}

static bool header_matches_name(const std::string& header, const std::string& target) {
    size_t pos = 0;
    while ((pos = header.find(target, pos)) != std::string::npos) {
        bool left_ok = (pos == 0) || !is_ident_char(header[pos - 1]);
        size_t end = pos + target.size();
        bool right_ok = (end == header.size()) || !is_ident_char(header[end]);
        if (left_ok && right_ok) {
            return true;
        }
        pos = end;
    }
    return false;
}

std::string extract_ptx_functions(const std::string& ptx, const std::vector<std::string>& targets) {
    std::istringstream iss(ptx);
    std::string line;
    std::string output;
    std::string current_func;

    enum State { IDLE, IN_HEADER, IN_BODY };
    State state = IDLE;
    bool keep = false;
    int brace_depth = 0;

    while (std::getline(iss, line)) {
        // Strip single-line comments for brace/keyword scanning
        std::string code = line.substr(0, line.find("//"));

        // Trim leading whitespace
        size_t first = code.find_first_not_of(" \t\r");
        std::string trimmed = (first == std::string::npos) ? "" : code.substr(first);

        if (state == IDLE) {
            bool is_decl =
                trimmed.rfind(".entry", 0) == 0 ||
                trimmed.rfind(".visible .entry", 0) == 0 ||
                trimmed.rfind(".func", 0) == 0 ||
                trimmed.rfind(".visible .func", 0) == 0;

            if (is_decl) {
                current_func = line + "\n";
                state = IN_HEADER;
                // Fall through in case '{' or ';' is on the same line
            } else {
                continue;
            }
        } else if (state == IN_HEADER) {
            current_func += line + "\n";
        } else if (state == IN_BODY) {
            if (keep) {
                current_func += line + "\n";
            }
        }

        if (state == IN_HEADER) {
            size_t brace_pos = code.find('{');
            size_t semi_pos = code.find(';');

            // Forward declaration (ends with ';' before any '{')
            if (semi_pos != std::string::npos && (brace_pos == std::string::npos || semi_pos < brace_pos)) {
                current_func.clear();
                state = IDLE;
                continue;
            }

            if (brace_pos != std::string::npos) {
                keep = false;
                for (const auto& t : targets) {
                    if (!t.empty() && header_matches_name(current_func, t)) {
                        keep = true;
                        break;
                    }
                }
                brace_depth = 0;
                state = IN_BODY;
            }
        }

        if (state == IN_BODY) {
            for (char c : code) {
                if (c == '{') brace_depth++;
                else if (c == '}') brace_depth--;
            }

            if (brace_depth <= 0) {
                if (keep) {
                    output += current_func + "\n";
                }
                current_func.clear();
                keep = false;
                state = IDLE;
            }
        }
    }

    return output.empty() ? "// No matching PTX functions found\n" : output;
}


static std::unordered_map<std::string, CUfunction> kernel_cache;
static std::mutex cache_mutex;


// extern "C" void neve_gpu_launch(char *fn, char *ptx,
//         int tid,
//         int gx, int gy, int gz, int bx, int by, int bz,
//         int smem,
//         void **args) {
//
//     auto check_cuda = [&](CUresult r, const char* stage) {
//         if (r != CUDA_SUCCESS) {
//             const char *name, *str;
//             cuGetErrorName(r, &name);
//             cuGetErrorString(r, &str);
//             fprintf(stderr, "[%s] %s ERROR: %s - %s\n", fn, stage, name, str);
//             // fprintf(stderr, "--- PTX ---\n%s\n-----------\n", ptx);
//             FILE* f = fopen("failed_kernel.ptx", "w");
//             if (f) { fputs(ptx, f); fclose(f); }
//             abort();
//         }
//     };
//
//     cuInit(0);
//     CUcontext ctx;
//     cuCtxGetCurrent(&ctx);
//     if (!ctx) { fprintf(stderr, "No active CUDA context\n"); abort(); }
//
//     CUfunction kernel = nullptr;
//     std::string cache_key = std::string(fn) + ptx;
//
//     {
//         std::lock_guard<std::mutex> lock(cache_mutex);
//         auto it = kernel_cache.find(cache_key);
//         if (it != kernel_cache.end()) {
//             kernel = it->second;
//         } else {
//             CUmodule gpuModule = nullptr;
//             check_cuda(cuModuleLoadDataEx(&gpuModule, ptx, 0, nullptr, nullptr), "LOAD");
//             check_cuda(cuModuleGetFunction(&kernel, gpuModule, fn), "GET_FN");
//             kernel_cache[cache_key] = kernel;
//         }
//     }
//
//     check_cuda(cuLaunchKernel(kernel, gx, gy, gz, bx, by, bz, smem, ThreadsStream[tid], args, nullptr), "LAUNCH");
//     check_cuda(cuStreamSynchronize(ThreadsStream[tid]), "SYNC");
//
// }

extern "C" void neve_gpu_launch(char *fn, char *ptx,
        int tid,
        int gx, int gy, int gz, int bx, int by, int bz,
        int smem,
        void **args) {

    cuInit(0);

    CUcontext ctx;
    cuCtxGetCurrent(&ctx);

    if (!ctx) {
        fprintf(stderr, "No active CUDA context\n");
        abort();
    }

    CUfunction kernel = nullptr;
    std::string cache_key = std::string(fn) + ptx;

    {
        std::lock_guard<std::mutex> lock(cache_mutex);
        auto it = kernel_cache.find(cache_key);

        if (it != kernel_cache.end()) {
            kernel = it->second; // Use cached kernel
        } else {
            std::cout << "NOT IN CACHE " << fn << "\n";
            CUmodule gpuModule;
            cuModuleLoadDataEx(&gpuModule, ptx, 0, nullptr, nullptr);

            CUresult res = cuModuleGetFunction(&kernel, gpuModule, fn);
            if (res != CUDA_SUCCESS) {
                const char *name;
                const char *str;

                cuGetErrorName(res, &name);
                cuGetErrorString(res, &str);

                std::cout << "LAUNCH ERROR" << "\n";
                printf("%s: %s\n", name, str);
                // std::cout << ptx << "\n";
                FILE* f = fopen("failed_kernel.ptx", "w");
                if (f) { fputs(ptx, f); fclose(f); }
                abort();
            }

            // Save to cache (leak is prevented because we reuse this one module)
            kernel_cache[cache_key] = kernel; 
        }
    }


    CUresult res = cuLaunchKernel(
        kernel,
        gx, gy, gz,
        bx, by, bz,
        smem,
        ThreadsStream[tid],
        args,
        nullptr
    );

        // std::cout << ptx << "\n";
    // std::cout << "kernel stream: " << fn << ": " << tid << "\n";


    if (res != CUDA_SUCCESS) {
        std::cout << "--KERNEL ERROR " << res << "\n";
        const char *name;
        const char *str;

        cuGetErrorName(res, &name);
        cuGetErrorString(res, &str);

        printf("%s: %s\n", name, str);
        abort();
        std::exit(0);
    }

}


extern "C" int smem_size_fn(Scope_Struct *ctx) {
  return deviceProp.sharedMemPerBlock;
  // return deviceProp.sharedMemPerBlockOptin;
}
extern "C" int sm_count_fn(Scope_Struct *ctx) {
  return deviceProp.multiProcessorCount;
}
