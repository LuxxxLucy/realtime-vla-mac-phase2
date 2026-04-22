#import "Pi0Types.h"

#include <CommonCrypto/CommonDigest.h>
#include <sys/sysctl.h>
#include <stdlib.h>

NSString* const Pi0ErrorDomain = @"Pi0";

// ------------------------------------------------------------------
// Legacy atexit cleanup for scratch TMPDIR .mlmodelc bundles. Path B
// routes compileModelAtURL: output straight into the persistent cache
// via atomic moveItemAtURL:, so this list is rarely touched; it stays
// as a belt-and-suspenders sweep for call sites that still register
// directly.
// ------------------------------------------------------------------

static NSMutableArray<NSURL*>* g_compiledURLs = nil;
static dispatch_once_t g_compileCleanupOnce = 0;

static void pi0_cleanup_compiled(void) {
    @autoreleasepool {
        NSFileManager* fm = [NSFileManager defaultManager];
        for (NSURL* u in g_compiledURLs) {
            [fm removeItemAtURL:u error:NULL];
        }
    }
}

void Pi0RegisterCompiledURLForCleanup(NSURL* compiledURL) {
    if (!compiledURL) return;
    dispatch_once(&g_compileCleanupOnce, ^{
        g_compiledURLs = [NSMutableArray array];
        atexit(pi0_cleanup_compiled);
    });
    @synchronized (g_compiledURLs) {
        [g_compiledURLs addObject:compiledURL];
    }
}

// ------------------------------------------------------------------
// Path B — content-addressed persistent compile cache.
// Key: sha256(package-path,size tuples)[:16] + computeUnits +
// specialization-strategy + sha256(kern.osversion)[:6]. Each piece is
// load-bearing: mlpackage contents invalidate on re-export; compute-
// unit and specialization strategy because the .mlmodelc surfaces
// differ; OS build because the e5rt bundle format is keyed off it
// (cleanup_cache.sh dev note, Apple dev-forum 768367).
// ------------------------------------------------------------------

static NSString* pi0_os_build(void) {
    static NSString* cached = nil;
    static dispatch_once_t once = 0;
    dispatch_once(&once, ^{
        char buf[128] = {0};
        size_t len = sizeof(buf);
        if (sysctlbyname("kern.osversion", buf, &len, NULL, 0) == 0) {
            cached = [[NSString alloc] initWithUTF8String:buf];
        }
        if (!cached) cached = @"unknown";
    });
    return cached;
}

static NSURL* pi0_cache_dir(void) {
    static NSURL* cached = nil;
    static dispatch_once_t once = 0;
    dispatch_once(&once, ^{
        NSArray<NSURL*>* caches = [[NSFileManager defaultManager]
            URLsForDirectory:NSCachesDirectory inDomains:NSUserDomainMask];
        cached = [caches.firstObject URLByAppendingPathComponent:@"pi0_cli/coreml-cache"
                                                     isDirectory:YES];
        [[NSFileManager defaultManager] createDirectoryAtURL:cached
                                 withIntermediateDirectories:YES
                                                  attributes:nil error:NULL];
    });
    return cached;
}

static NSString* pi0_sha256_hex(NSData* data, NSUInteger chars) {
    unsigned char digest[CC_SHA256_DIGEST_LENGTH];
    CC_SHA256(data.bytes, (CC_LONG)data.length, digest);
    NSMutableString* hex = [NSMutableString stringWithCapacity:chars];
    NSUInteger nbytes = MIN((chars + 1) / 2, (NSUInteger)CC_SHA256_DIGEST_LENGTH);
    for (NSUInteger i = 0; i < nbytes; ++i) [hex appendFormat:@"%02x", digest[i]];
    if (hex.length > chars) [hex deleteCharactersInRange:NSMakeRange(chars, hex.length - chars)];
    return hex;
}

static NSString* pi0_package_key(NSString* packagePath) {
    NSFileManager* fm = [NSFileManager defaultManager];
    NSURL* base = [NSURL fileURLWithPath:[packagePath stringByStandardizingPath]];
    NSString* basePath = base.path;
    NSDirectoryEnumerator* e = [fm enumeratorAtURL:base
                        includingPropertiesForKeys:@[NSURLFileSizeKey, NSURLIsDirectoryKey]
                                           options:0
                                      errorHandler:nil];
    NSMutableArray<NSString*>* entries = [NSMutableArray array];
    for (NSURL* u in e) {
        NSNumber* isDir = nil;
        [u getResourceValue:&isDir forKey:NSURLIsDirectoryKey error:NULL];
        if ([isDir boolValue]) continue;
        NSNumber* size = nil;
        [u getResourceValue:&size forKey:NSURLFileSizeKey error:NULL];
        NSString* full = [u.path stringByStandardizingPath];
        NSString* rel = full;
        if (basePath.length > 0 && [full hasPrefix:basePath]) {
            rel = [full substringFromIndex:basePath.length];
        }
        [entries addObject:[NSString stringWithFormat:@"%@:%llu", rel,
                            (unsigned long long)size.unsignedLongLongValue]];
    }
    [entries sortUsingSelector:@selector(compare:)];
    NSMutableData* buf = [NSMutableData data];
    for (NSString* s in entries) {
        NSData* line = [s dataUsingEncoding:NSUTF8StringEncoding];
        if (line) [buf appendData:line];
        [buf appendBytes:"\n" length:1];
    }
    return pi0_sha256_hex(buf, 16);
}

static NSString* pi0_cache_key(NSString* packagePath, MLModelConfiguration* cfg) {
    NSString* pkg = pi0_package_key(packagePath);
    unsigned cu = (unsigned)cfg.computeUnits;
    unsigned ss = 0;
    if (@available(macOS 15.0, iOS 18.0, *)) {
        if (cfg.optimizationHints.specializationStrategy == MLSpecializationStrategyFastPrediction) {
            ss = 1;
        }
    }
    NSString* osHash = pi0_sha256_hex([pi0_os_build() dataUsingEncoding:NSUTF8StringEncoding], 6);
    return [NSString stringWithFormat:@"%@-%u-%u-%@", pkg, cu, ss, osHash];
}

NSURL* Pi0CompiledURLForPackage(NSString* packagePath,
                                MLModelConfiguration* cfg,
                                NSError** error)
{
    NSString* key = pi0_cache_key(packagePath, cfg);
    NSURL* dir = pi0_cache_dir();
    NSURL* cached = [dir URLByAppendingPathComponent:
                     [key stringByAppendingPathExtension:@"mlmodelc"] isDirectory:YES];
    NSFileManager* fm = [NSFileManager defaultManager];
    if ([fm fileExistsAtPath:cached.path]) return cached;

    NSURL* tmp = [MLModel compileModelAtURL:[NSURL fileURLWithPath:packagePath] error:error];
    if (!tmp) return nil;

    NSError* moveErr = nil;
    if (![fm moveItemAtURL:tmp toURL:cached error:&moveErr]) {
        // Race: another process (or a prior crashed run) landed the
        // target first. Drop our scratch and reuse theirs if present.
        [fm removeItemAtURL:tmp error:NULL];
        if ([fm fileExistsAtPath:cached.path]) return cached;
        if (error) *error = moveErr;
        return nil;
    }
    return cached;
}

MLModel* Pi0CompileAndLoad(NSString* packagePath,
                           MLModelConfiguration* cfg,
                           NSError** error)
{
    NSURL* compiled = Pi0CompiledURLForPackage(packagePath, cfg, error);
    if (!compiled) return nil;
    return [MLModel modelWithContentsOfURL:compiled configuration:cfg error:error];
}
