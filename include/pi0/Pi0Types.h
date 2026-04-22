// Pi0Types — shared enums and error domain for the ObjC core.
#pragma once

#import <Foundation/Foundation.h>
#import <CoreML/CoreML.h>

NS_ASSUME_NONNULL_BEGIN

typedef NS_ENUM(NSInteger, Pi0Engine) {
    Pi0EngineANE = 0,
    Pi0EngineGPU = 1,
    Pi0EngineCPU = 2,
};

FOUNDATION_EXPORT NSString* const Pi0ErrorDomain;

// Return the compiled .mlmodelc URL for an mlpackage, taking a cache hit
// when one is available. Cache key = (mlpackage file-tree fingerprint,
// computeUnits, specialization strategy, kern.osversion). Root lives at
// ~/Library/Caches/pi0_cli/coreml-cache/<key>.mlmodelc. On miss the
// output of compileModelAtURL: is atomically moved into the cache, so
// TMPDIR scratch directories no longer leak and the e5rt bundle-cache
// stops growing 12 GB/run (before: fresh UUID every compile invalidated
// the e5rt key; after: stable path, stable key).
NSURL* _Nullable Pi0CompiledURLForPackage(NSString* packagePath,
                                          MLModelConfiguration* cfg,
                                          NSError* _Nullable * _Nullable error)
    NS_REFINED_FOR_SWIFT;

// Compile an mlpackage into an mlmodelc bundle via the persistent cache
// above, then load it into an MLModel under the supplied configuration.
MLModel* _Nullable Pi0CompileAndLoad(NSString* packagePath,
                                     MLModelConfiguration* cfg,
                                     NSError* _Nullable * _Nullable error)
    NS_REFINED_FOR_SWIFT;

// Belt-and-suspenders: register an mlmodelc URL for atexit removal.
// Used only by paths that still call compileModelAtURL: directly
// outside the cache helpers above.
void Pi0RegisterCompiledURLForCleanup(NSURL* compiledURL);

// Utility: MLComputeUnits for an engine (keeps the mapping in one place).
static inline MLComputeUnits Pi0ComputeUnitsFor(Pi0Engine e) {
    switch (e) {
        case Pi0EngineANE: return MLComputeUnitsCPUAndNeuralEngine;
        case Pi0EngineGPU: return MLComputeUnitsCPUAndGPU;
        case Pi0EngineCPU: return MLComputeUnitsCPUOnly;
    }
}

// Build a configuration with computeUnits set and the FastPrediction
// specialization hint applied (L7). macOS 15.0+; older systems fall back
// to the default strategy silently.
static inline MLModelConfiguration* Pi0MakeConfig(Pi0Engine e) {
    MLModelConfiguration* cfg = [[MLModelConfiguration alloc] init];
    cfg.computeUnits = Pi0ComputeUnitsFor(e);
    if (@available(macOS 15.0, iOS 18.0, *)) {
        cfg.optimizationHints.specializationStrategy =
            MLSpecializationStrategyFastPrediction;
    }
    return cfg;
}

static inline NSString* Pi0EngineName(Pi0Engine e) {
    switch (e) {
        case Pi0EngineANE: return @"ane";
        case Pi0EngineGPU: return @"gpu";
        case Pi0EngineCPU: return @"cpu";
    }
}

static inline BOOL Pi0EngineFromName(NSString* s, Pi0Engine* out) {
    if ([s isEqualToString:@"ane"]) { *out = Pi0EngineANE; return YES; }
    if ([s isEqualToString:@"gpu"]) { *out = Pi0EngineGPU; return YES; }
    if ([s isEqualToString:@"cpu"]) { *out = Pi0EngineCPU; return YES; }
    return NO;
}

NS_ASSUME_NONNULL_END
