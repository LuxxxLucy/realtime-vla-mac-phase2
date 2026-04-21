// Pi0VEncoder — SigLIP-So400m + multi-modal projector on CoreML.
//
// Loads `v_<engine>.mlpackage` (fallback: `v_ane.mlpackage`) lazily per
// engine on first use, then caches. A single instance can drive all three
// backends, selected at call time.

#pragma once

#import <Foundation/Foundation.h>
#import "Pi0Types.h"
#import "Pi0Tensor.h"

NS_ASSUME_NONNULL_BEGIN

@interface Pi0VEncoder : NSObject

- (nullable instancetype)initWithModelsDir:(NSString*)modelsDir
                                     error:(NSError**)error;

// image: (1,3,224,224) fp16. Returns (1,256,2048) fp16.
- (nullable Pi0Tensor*)runWithImage:(Pi0Tensor*)image
                             engine:(Pi0Engine)engine
                              error:(NSError**)error;

// Explicit preload (useful to pay compile cost before timing).
- (BOOL)preloadEngine:(Pi0Engine)engine error:(NSError**)error;

@end

NS_ASSUME_NONNULL_END
