// Pi0AExpert — 10-step Euler action expert over cached L K/V.
// Loads ae_<engine>_blk{00..17}.mlpackage + ae_<engine>_{embed_suffix,out}.
// Falls back to ae_ane_* if the engine-specific variant is absent.
// 3-engine cache; engine selected at call time.

#pragma once

#import <Foundation/Foundation.h>
#import "Pi0Types.h"
#import "Pi0Tensor.h"

NS_ASSUME_NONNULL_BEGIN

@interface Pi0AExpert : NSObject

@property (nonatomic, readonly) NSUInteger layerCount;
@property (nonatomic, readonly) NSUInteger nSteps;    // always 10

- (nullable instancetype)initWithModelsDir:(NSString*)modelsDir
                                    nLayer:(NSUInteger)nLayer
                                     error:(NSError**)error;

- (nullable Pi0Tensor*)runWithPrefixK:(NSArray<Pi0Tensor*>*)prefixK
                              prefixV:(NSArray<Pi0Tensor*>*)prefixV
                                state:(Pi0Tensor*)state
                                noise:(Pi0Tensor*)noise
                               engine:(Pi0Engine)engine
                                error:(NSError**)error;

// Extended variant: when triggerSema != nil, signals the semaphore exactly
// once right after Euler step `triggerStep` completes (0-indexed over nSteps).
// Intended for event-driven inter-frame staggering — V_{t+1} waits on this
// signal to fire at a phase-fraction of AE_t rather than a fixed wall time.
// triggerStep < 0 or >= nSteps → no signal fired (behaves as the base variant).
- (nullable Pi0Tensor*)runWithPrefixK:(NSArray<Pi0Tensor*>*)prefixK
                              prefixV:(NSArray<Pi0Tensor*>*)prefixV
                                state:(Pi0Tensor*)state
                                noise:(Pi0Tensor*)noise
                               engine:(Pi0Engine)engine
                          triggerStep:(int)triggerStep
                          triggerSema:(nullable dispatch_semaphore_t)triggerSema
                                error:(NSError**)error;

- (BOOL)preloadEngine:(Pi0Engine)engine error:(NSError**)error;

@end

NS_ASSUME_NONNULL_END
