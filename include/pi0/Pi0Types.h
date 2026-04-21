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

// Compile an mlpackage into an mlmodelc bundle, track the compiled URL so
// it is removed on process exit, and load it into an MLModel. Replaces the
// [MLModel compileModelAtURL:] + [MLModel modelWithContentsOfURL:] pair so
// every site participates in the auto-cleanup — compileModelAtURL writes
// into /var/folders/…/T/ and never removes its output, so uncurated use
// accumulates ~800 MB per V load, ~70 MB per L block. 262 GB over a few
// weeks of phase1 iteration, observed 2026-04-21.
MLModel* _Nullable Pi0CompileAndLoad(NSString* packagePath,
                                     MLModelConfiguration* cfg,
                                     NSError* _Nullable * _Nullable error)
    NS_REFINED_FOR_SWIFT;

// Register an mlmodelc URL for removal on process exit. Pi0CompileAndLoad
// uses this internally; callers that invoke compileModelAtURL: directly
// (e.g. MLComputePlan load sites) should register too.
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
