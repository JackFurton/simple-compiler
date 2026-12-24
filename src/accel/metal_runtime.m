/*
 * Minimal Apple Silicon Metal Compute Runtime (shared library loaded via ctypes).
 * Compiles Metal Shading Language (.metal) kernels live via MTLDevice and
 * dispatches fused kernel schedules on unified memory (MTLResourceStorageModeShared).
 */

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <string.h>
#include <time.h>

#define MAX_DISPATCH_BUFFERS 16

typedef struct MetalDispatch {
    void* pipeline;
    int num_buffers;
    void* buffers[MAX_DISPATCH_BUFFERS];
    unsigned int grid_x;
    unsigned int grid_y;
    unsigned int tg_x;
    unsigned int tg_y;
} MetalDispatch;

static id<MTLDevice> g_device = nil;
static id<MTLCommandQueue> g_queue = nil;
static char g_device_name[256] = {0};

static void ensure_metal_init(void) {
    if (!g_device) {
        g_device = MTLCreateSystemDefaultDevice();
        if (g_device) {
            g_queue = [g_device newCommandQueue];
            snprintf(g_device_name, sizeof(g_device_name), "%s", g_device.name.UTF8String);
        }
    }
}

const char* metal_device_name(void) {
    @autoreleasepool {
        ensure_metal_init();
        return g_device ? g_device_name : NULL;
    }
}

void* metal_compile_library(const char* msl_source, char* err_buf, int err_len) {
    @autoreleasepool {
        ensure_metal_init();
        if (!g_device) {
            if (err_buf && err_len > 0) snprintf(err_buf, (size_t)err_len, "No Metal device available");
            return NULL;
        }
        NSString* src = [NSString stringWithUTF8String:msl_source];
        NSError* error = nil;
        MTLCompileOptions* opts = [[MTLCompileOptions alloc] init];
        id<MTLLibrary> lib = [g_device newLibraryWithSource:src options:opts error:&error];
        if (!lib) {
            if (err_buf && err_len > 0) {
                snprintf(err_buf, (size_t)err_len, "%s",
                         error ? error.localizedDescription.UTF8String : "Metal compile failed");
            }
            return NULL;
        }
        return (__bridge_retained void*)lib;
    }
}

void* metal_create_pipeline(void* lib_ptr, const char* fn_name, char* err_buf, int err_len) {
    @autoreleasepool {
        ensure_metal_init();
        id<MTLLibrary> lib = (__bridge id<MTLLibrary>)lib_ptr;
        NSString* name = [NSString stringWithUTF8String:fn_name];
        id<MTLFunction> fn = [lib newFunctionWithName:name];
        if (!fn) {
            if (err_buf && err_len > 0) snprintf(err_buf, (size_t)err_len, "Metal function '%s' not found", fn_name);
            return NULL;
        }
        NSError* error = nil;
        id<MTLComputePipelineState> pso = [g_device newComputePipelineStateWithFunction:fn error:&error];
        if (!pso) {
            if (err_buf && err_len > 0) {
                snprintf(err_buf, (size_t)err_len, "%s",
                         error ? error.localizedDescription.UTF8String : "Pipeline creation failed");
            }
            return NULL;
        }
        return (__bridge_retained void*)pso;
    }
}

void* metal_alloc_buffer(size_t nbytes, const void* init_data) {
    @autoreleasepool {
        ensure_metal_init();
        size_t alloc_size = nbytes < 16 ? 16 : nbytes;
        id<MTLBuffer> buf = [g_device newBufferWithLength:alloc_size options:MTLResourceStorageModeShared];
        if (!buf) return NULL;
        if (init_data && nbytes > 0) {
            memcpy([buf contents], init_data, nbytes);
        }
        return (__bridge_retained void*)buf;
    }
}

void metal_read_buffer(void* buf_ptr, void* dst, size_t nbytes) {
    @autoreleasepool {
        id<MTLBuffer> buf = (__bridge id<MTLBuffer>)buf_ptr;
        if (buf && dst && nbytes > 0) {
            memcpy(dst, [buf contents], nbytes);
        }
    }
}

void metal_release(void* obj_ptr) {
    if (!obj_ptr) return;
    @autoreleasepool {
        CFRelease(obj_ptr);
    }
}

double metal_run_dispatches(int num_dispatches, const MetalDispatch* dispatches, int iters) {
    @autoreleasepool {
        ensure_metal_init();
        if (!g_queue || iters <= 0) return 0.0;

        double total_gpu_ms = 0.0;
        struct timespec h0, h1;
        clock_gettime(CLOCK_MONOTONIC, &h0);

        for (int it = 0; it < iters; it++) {
            id<MTLCommandBuffer> cmdBuf = [g_queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cmdBuf computeCommandEncoder];

            for (int d = 0; d < num_dispatches; d++) {
                const MetalDispatch* spec = &dispatches[d];
                id<MTLComputePipelineState> pso = (__bridge id<MTLComputePipelineState>)spec->pipeline;
                [enc setComputePipelineState:pso];
                for (int b = 0; b < spec->num_buffers; b++) {
                    id<MTLBuffer> mbuf = (__bridge id<MTLBuffer>)spec->buffers[b];
                    [enc setBuffer:mbuf offset:0 atIndex:(NSUInteger)b];
                }
                MTLSize gridSize = MTLSizeMake(spec->grid_x, spec->grid_y, 1);
                MTLSize tgSize   = MTLSizeMake(spec->tg_x, spec->tg_y, 1);
                [enc dispatchThreads:gridSize threadsPerThreadgroup:tgSize];
            }

            [enc endEncoding];
            [cmdBuf commit];
            [cmdBuf waitUntilCompleted];

            if (cmdBuf.GPUEndTime > cmdBuf.GPUStartTime) {
                total_gpu_ms += (cmdBuf.GPUEndTime - cmdBuf.GPUStartTime) * 1000.0;
            }
        }

        clock_gettime(CLOCK_MONOTONIC, &h1);
        double host_ms = ((double)(h1.tv_sec - h0.tv_sec) * 1000.0) +
                         ((double)(h1.tv_nsec - h0.tv_nsec) * 1e-6);

        return (total_gpu_ms > 0.0 ? total_gpu_ms : host_ms) / (double)iters;
    }
}
