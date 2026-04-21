// Pi0Types — shared enums and error domain for the ObjC core.
#pragma once

#import <Foundation/Foundation.h>
#import <CoreML/CoreML.h>

typedef NS_ENUM(NSInteger, Pi0Engine) {
    Pi0EngineANE = 0,
    Pi0EngineGPU = 1,
    Pi0EngineCPU = 2,
};

FOUNDATION_EXPORT NSString* const Pi0ErrorDomain;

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
