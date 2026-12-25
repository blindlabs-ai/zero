// Copyright 2026 BlindLabs
// zero_agx_dispatch.m -- Stock Metal.framework Apple Silicon G14X live GPU dispatcher
// (zero Xcode, zero xcrun metal). Invoked by `zero` on an Apple M2 Max macOS ARM64 host
// to serialize/reload MTLBinaryArchive with MTLPipelineOptionFailOnBinaryArchiveMiss
// and execute 1D/2D multi-buffer compute grids directly on MTLCommandQueue.
//
// Build on macOS (stock system frameworks only):
//   clang -O2 -fobjc-arc -framework Foundation -framework Metal \
//     tools/zero_agx_dispatch.m -o ~/.local/bin/zero-agx-dispatch
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <CommonCrypto/CommonDigest.h>
#include <ctype.h>
#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <sys/time.h>

static void sha256_hex_bytes(const uint8_t *data, size_t len, char out_hex[65]) {
    unsigned char digest[CC_SHA256_DIGEST_LENGTH];
    CC_SHA256(data, (CC_LONG)len, digest);
    static const char hex[] = "0123456789abcdef";
    for (int i = 0; i < CC_SHA256_DIGEST_LENGTH; ++i) {
        out_hex[i * 2] = hex[(digest[i] >> 4) & 0x0f];
        out_hex[i * 2 + 1] = hex[digest[i] & 0x0f];
    }
    out_hex[64] = '\0';
}

static int ct_eq_hex64(const char *a, const char *b) {
    if (!a || !b || strlen(a) != 64 || strlen(b) != 64) return 0;
    unsigned char diff = 0;
    for (int i = 0; i < 64; ++i) {
        diff |= (unsigned char)(tolower((unsigned char)a[i]) ^ tolower((unsigned char)b[i]));
    }
    return diff == 0;
}

static double now_ms(void) {
    struct timeval tv;
    gettimeofday(&tv, NULL);
    return (double)tv.tv_sec * 1000.0 + (double)tv.tv_usec / 1000.0;
}

static size_t parse_u32_csv(const char *csv, uint32_t *out, size_t cap) {
    if (!csv || !*csv) return 0;
    size_t n = 0;
    const char *p = csv;
    while (*p && n < cap) {
        char *end = NULL;
        unsigned long v = strtoul(p, &end, 0);
        if (end == p) break;
        out[n++] = (uint32_t)v;
        if (*end == ',') p = end + 1;
        else break;
    }
    return n;
}

static size_t parse_f32_csv(const char *csv, float *out, size_t cap) {
    if (!csv || !*csv) return 0;
    size_t n = 0;
    const char *p = csv;
    while (*p && n < cap) {
        char *end = NULL;
        float v = strtof(p, &end);
        if (end == p) break;
        out[n++] = v;
        if (*end == ',') p = end + 1;
        else break;
    }
    return n;
}

int main(int argc, char **argv) {
    @autoreleasepool {
        if (argc < 9) {
            fprintf(stderr,
                "Usage:\n"
                "  %s dispatch <src.metal> <fn_name> <out.binarch> <gx> <gy> <tx> <ty> "
                "[--u32 <slot>:<csv> | --f32 <slot>:<csv> | --out-u32 <slot>:<len> | --out-f32 <slot>:<len> | --uniform <slot>:<csv>]...\n"
                "  %s reload-exec <src.metal> <fn_name> <in.binarch> <gx> <gy> <tx> <ty> [buf flags...]\n",
                argv[0], argv[0]);
            return 2;
        }
        const char *mode      = argv[1];
        const char *src_path  = argv[2];
        const char *fn_name   = argv[3];
        const char *arch_path = argv[4];
        NSUInteger gx = (NSUInteger)strtoul(argv[5], NULL, 0);
        NSUInteger gy = (NSUInteger)strtoul(argv[6], NULL, 0);
        NSUInteger tx = (NSUInteger)strtoul(argv[7], NULL, 0);
        NSUInteger ty = (NSUInteger)strtoul(argv[8], NULL, 0);
        if (gx == 0) gx = 1;
        if (gy == 0) gy = 1;
        if (tx == 0) tx = 1;
        if (ty == 0) ty = 1;

        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) { fprintf(stderr, "NO_MTL_DEVICE\n"); return 1; }
        NSError *err = nil;
        NSString *src = [NSString stringWithContentsOfFile:[NSString stringWithUTF8String:src_path]
                                                  encoding:NSUTF8StringEncoding error:&err];
        if (!src) { fprintf(stderr, "READ_ERR=%s\n", err.localizedDescription.UTF8String); return 1; }
        id<MTLLibrary> lib = [dev newLibraryWithSource:src options:[MTLCompileOptions new] error:&err];
        if (!lib) { fprintf(stderr, "COMPILE_ERR=%s\n", err.localizedDescription.UTF8String); return 1; }
        id<MTLFunction> fn = [lib newFunctionWithName:[NSString stringWithUTF8String:fn_name]];
        if (!fn) { fprintf(stderr, "NO_FN=%s\n", fn_name); return 1; }

        MTLComputePipelineDescriptor *cdesc = [MTLComputePipelineDescriptor new];
        cdesc.computeFunction = fn;
        NSURL *url = [NSURL fileURLWithPath:[NSString stringWithUTF8String:arch_path]];

        if (strcmp(mode, "dispatch") == 0) {
            id<MTLBinaryArchive> arch_w = [dev newBinaryArchiveWithDescriptor:[MTLBinaryArchiveDescriptor new] error:&err];
            if (!arch_w) { fprintf(stderr, "ARCH_NEW_ERR=%s\n", err.localizedDescription.UTF8String); return 1; }
            if (![arch_w addComputePipelineFunctionsWithDescriptor:cdesc error:&err]) {
                fprintf(stderr, "ARCH_ADD_ERR=%s\n", err.localizedDescription.UTF8String); return 1;
            }
            if (![arch_w serializeToURL:url error:&err]) {
                fprintf(stderr, "ARCH_SER_ERR=%s\n", err.localizedDescription.UTF8String); return 1;
            }
        } else if (strcmp(mode, "reload-exec") != 0) {
            fprintf(stderr, "UNKNOWN_MODE=%s\n", mode);
            return 2;
        }

        // Scan optional --expect-sha256 <64-hex> and --iters <N> before loading the binary archive.
        const char *expect_sha256 = NULL;
        int bench_iters = 1;
        for (int i = 9; i + 1 < argc; i += 2) {
            if (strcmp(argv[i], "--expect-sha256") == 0) {
                expect_sha256 = argv[i + 1];
            } else if (strcmp(argv[i], "--iters") == 0) {
                bench_iters = atoi(argv[i + 1]);
                if (bench_iters < 1) bench_iters = 1;
                if (bench_iters > 200) bench_iters = 200;
            }
        }

        // Fail-closed pre-load archive integrity guard:
        // 1. Strict leading 0xcbfebabe MTLBinaryArchive magic (rejects 0xcafebabe downgrade).
        // 2. Optional constant-time SHA-256 pin before Metal touches the archive bytes.
        NSData *pre_data = [NSData dataWithContentsOfURL:url options:0 error:&err];
        if (!pre_data || pre_data.length < 8) {
            fprintf(stderr, "ARCHIVE_READ_ERR=%s\n", err ? err.localizedDescription.UTF8String : "truncated");
            return 1;
        }
        const uint8_t *pb = (const uint8_t *)pre_data.bytes;
        if (!(pb[0] == 0xcb && pb[1] == 0xfe && pb[2] == 0xba && pb[3] == 0xbe)) {
            fprintf(stderr, "ARCHIVE_MAGIC_REJECTED=%02x%02x%02x%02x\n", pb[0], pb[1], pb[2], pb[3]);
            return 1;
        }
        char pre_sha_hex[65];
        sha256_hex_bytes(pb, (size_t)pre_data.length, pre_sha_hex);
        if (expect_sha256 && !ct_eq_hex64(pre_sha_hex, expect_sha256)) {
            fprintf(stderr, "ARCHIVE_SHA256_MISMATCH got=%s expect=%s\n", pre_sha_hex, expect_sha256);
            return 1;
        }

        // Fail-closed binary archive reload: forbids online fallback if archive misses or is tampered.
        MTLBinaryArchiveDescriptor *bdesc = [MTLBinaryArchiveDescriptor new];
        bdesc.url = url;
        id<MTLBinaryArchive> arch_r = [dev newBinaryArchiveWithDescriptor:bdesc error:&err];
        if (!arch_r) { fprintf(stderr, "ARCH_LOAD_ERR=%s\n", err.localizedDescription.UTF8String); return 1; }
        cdesc.binaryArchives = @[ arch_r ];
        MTLComputePipelineReflection *refl = nil;
        id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithDescriptor:cdesc
                                                                             options:MTLPipelineOptionFailOnBinaryArchiveMiss
                                                                          reflection:&refl
                                                                               error:&err];
        if (!pso) { fprintf(stderr, "ARCHIVE_MISS_OR_REJECTED=%s\n", err.localizedDescription.UTF8String); return 1; }

        id<MTLBuffer> bufs[32];
        int out_kind[32]; // 0=none, 1=u32, 2=f32, 3=binfile
        size_t out_len[32];
        const char *out_path[32];
        memset(bufs, 0, sizeof(bufs));
        memset(out_kind, 0, sizeof(out_kind));
        memset(out_len, 0, sizeof(out_len));
        memset(out_path, 0, sizeof(out_path));

        const size_t MAX_WORDS = 65536;
        for (int i = 9; i + 1 < argc; i += 2) {
            const char *flag = argv[i];
            const char *spec = argv[i + 1];
            if (strcmp(flag, "--expect-sha256") == 0 || strcmp(flag, "--iters") == 0) continue;
            const char *colon = strchr(spec, ':');
            if (!colon) { fprintf(stderr, "BAD_BUF_SPEC=%s\n", spec); return 2; }
            int slot = atoi(spec);
            if (slot < 0 || slot >= 32) { fprintf(stderr, "BAD_SLOT=%d\n", slot); return 2; }
            const char *val = colon + 1;
            if (strcmp(flag, "--bin") == 0) {
                NSData *raw = [NSData dataWithContentsOfFile:[NSString stringWithUTF8String:val] options:0 error:&err];
                if (!raw || raw.length == 0) { fprintf(stderr, "BAD_BIN=%s\n", val); return 2; }
                bufs[slot] = [dev newBufferWithBytes:raw.bytes length:raw.length options:MTLResourceStorageModeShared];
            } else if (strcmp(flag, "--out-bin") == 0) {
                const char *colon2 = strchr(val, ':');
                if (!colon2) { fprintf(stderr, "BAD_OUT_BIN=%s\n", spec); return 2; }
                size_t nbytes = (size_t)strtoul(val, NULL, 0);
                if (nbytes == 0 || nbytes > (64u * 1024u * 1024u)) { fprintf(stderr, "BAD_OUT_BYTES=%zu\n", nbytes); return 2; }
                bufs[slot] = [dev newBufferWithLength:nbytes options:MTLResourceStorageModeShared];
                memset(bufs[slot].contents, 0, nbytes);
                out_kind[slot] = 3;
                out_len[slot] = nbytes;
                out_path[slot] = colon2 + 1;
            } else if (strcmp(flag, "--u32") == 0 || strcmp(flag, "--uniform") == 0) {
                uint32_t *tmp = (uint32_t *)malloc(MAX_WORDS * sizeof(uint32_t));
                if (!tmp) { fprintf(stderr, "OOM\n"); return 1; }
                size_t n = parse_u32_csv(val, tmp, MAX_WORDS);
                if (n == 0) { free(tmp); fprintf(stderr, "EMPTY_U32=%s\n", spec); return 2; }
                bufs[slot] = [dev newBufferWithBytes:tmp length:n * sizeof(uint32_t) options:MTLResourceStorageModeShared];
                free(tmp);
            } else if (strcmp(flag, "--f32") == 0) {
                float *tmp = (float *)malloc(MAX_WORDS * sizeof(float));
                if (!tmp) { fprintf(stderr, "OOM\n"); return 1; }
                size_t n = parse_f32_csv(val, tmp, MAX_WORDS);
                if (n == 0) { free(tmp); fprintf(stderr, "EMPTY_F32=%s\n", spec); return 2; }
                bufs[slot] = [dev newBufferWithBytes:tmp length:n * sizeof(float) options:MTLResourceStorageModeShared];
                free(tmp);
            } else if (strcmp(flag, "--out-u32") == 0) {
                size_t n = (size_t)strtoul(val, NULL, 0);
                if (n == 0 || n > 65536) { fprintf(stderr, "BAD_OUT_LEN=%zu\n", n); return 2; }
                bufs[slot] = [dev newBufferWithLength:n * sizeof(uint32_t) options:MTLResourceStorageModeShared];
                memset(bufs[slot].contents, 0, n * sizeof(uint32_t));
                out_kind[slot] = 1;
                out_len[slot] = n;
            } else if (strcmp(flag, "--out-f32") == 0) {
                size_t n = (size_t)strtoul(val, NULL, 0);
                if (n == 0 || n > 65536) { fprintf(stderr, "BAD_OUT_LEN=%zu\n", n); return 2; }
                bufs[slot] = [dev newBufferWithLength:n * sizeof(float) options:MTLResourceStorageModeShared];
                memset(bufs[slot].contents, 0, n * sizeof(float));
                out_kind[slot] = 2;
                out_len[slot] = n;
            } else {
                fprintf(stderr, "UNKNOWN_FLAG=%s\n", flag);
                return 2;
            }
        }

        id<MTLCommandQueue> q = [dev newCommandQueue];
        double cold_ms = 0.0;
        double steady_total_ms = 0.0;
        for (int iter = 0; iter < bench_iters; ++iter) {
            double t0 = now_ms();
            id<MTLCommandBuffer> cb = [q commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:pso];
            for (int s = 0; s < 32; ++s) {
                if (bufs[s]) [enc setBuffer:bufs[s] offset:0 atIndex:(NSUInteger)s];
            }
            [enc dispatchThreads:MTLSizeMake(gx, gy, 1) threadsPerThreadgroup:MTLSizeMake(tx, ty, 1)];
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            double dt_iter = now_ms() - t0;
            if (cb.status != MTLCommandBufferStatusCompleted) {
                fprintf(stderr, "GPU_EXEC_ERR=%s\n", cb.error.localizedDescription.UTF8String);
                return 1;
            }
            if (iter == 0) cold_ms = dt_iter;
            else steady_total_ms += dt_iter;
        }
        double dt_ms = (bench_iters > 1) ? (steady_total_ms / (double)(bench_iters - 1)) : cold_ms;
        printf("ZERO_AGX_GPU_OK gpu=\"%s\" mode=%s fn=%s grid=%lux%lu tg=%lux%lu binarch_bytes=%lu binarch_sha256=%s cold_ms=%.3f gpu_ms=%.3f",
               dev.name.UTF8String, mode, fn_name,
               (unsigned long)gx, (unsigned long)gy,
               (unsigned long)tx, (unsigned long)ty,
               (unsigned long)pre_data.length, pre_sha_hex, cold_ms, dt_ms);
        for (int s = 0; s < 32; ++s) {
            if (out_kind[s] == 1) {
                const uint32_t *p = (const uint32_t *)bufs[s].contents;
                printf(" out_u32_%d=[", s);
                for (size_t k = 0; k < out_len[s]; ++k) printf("%s%u", k ? "," : "", p[k]);
                printf("]");
            } else if (out_kind[s] == 2) {
                const float *p = (const float *)bufs[s].contents;
                printf(" out_f32_%d=[", s);
                for (size_t k = 0; k < out_len[s]; ++k) printf("%s%.6g", k ? "," : "", p[k]);
                printf("]");
            } else if (out_kind[s] == 3) {
                NSData *out_data = [NSData dataWithBytesNoCopy:bufs[s].contents length:out_len[s] freeWhenDone:NO];
                if (![out_data writeToFile:[NSString stringWithUTF8String:out_path[s]] atomically:YES]) {
                    fprintf(stderr, "WRITE_OUT_BIN_ERR=%s\n", out_path[s]);
                    return 1;
                }
                char out_sha[65];
                sha256_hex_bytes((const uint8_t *)bufs[s].contents, out_len[s], out_sha);
                printf(" out_bin_%d_bytes=%zu out_bin_%d_sha256=%s", s, out_len[s], s, out_sha);
            }
        }
        printf("\n");
    }
    return 0;
}
