
#include "cache.h"

TensorCache __tcache__;


extern "C" void *cucache_alloc_float(Scope_Struct *ctx, int size) {
    return __tcache__.Allocate<float>(size);
}

extern "C" void cucachefree(Scope_Struct *ctx, void *ptr, int size) {
    // std::cout << "cucache free: " << ptr << "\n";
    // std::cout << "size: " << size << "\n";
    __tcache__.Free(ptr, size);
    // std::exit(0);
}


extern "C" void cucachefree_print(Scope_Struct *ctx, void *ptr, int size) {
    std::cout << "cucache free: " << ptr << "\n";
    std::cout << "size: " << size << "\n";
    __tcache__.Free(ptr, size);
    // std::exit(0);
}
