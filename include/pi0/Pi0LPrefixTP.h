// Pi0LPrefixTP — token-parallel 18-layer Gemma-1-2B prefix.
//
// Per layer:
//   pre[i]       on ANE → attn_out (304,2048), h (304,2048), k, v
//   mlp_ane[i]   on ANE  ‖  mlp_gpu[i] on GPU  (parallel via GCD)
//     mlp_ane writes xNext[:, 0..nAne-1, :]   via strided outputBackings
//     mlp_gpu writes xNext[:, nAne..303, :]   via strided outputBackings
// Returns Pi0LPrefixKVResult so callers treat TP as a drop-in for
// Pi0LPrefixKV.

#pragma once

#import <Foundation/Foundation.h>
#import "Pi0Types.h"
#import "Pi0Tensor.h"
#import "Pi0LPrefixKV.h"   // for Pi0LPrefixKVResult

NS_ASSUME_NONNULL_BEGIN

@interface Pi0LPrefixTP : NSObject

@property (nonatomic, readonly) NSUInteger layerCount;
@property (nonatomic, readonly) NSUInteger nAne;
@property (nonatomic, readonly) NSUInteger nGpu;

- (nullable instancetype)initWithModelsDir:(NSString*)modelsDir
                                    nLayer:(NSUInteger)nLayer
                                      nAne:(NSUInteger)nAne
                                     error:(NSError**)error;

// Load pre + mlp_ane on ANE, mlp_gpu on GPU; allocate ring buffers.
- (BOOL)preloadWithError:(NSError**)error;

- (nullable Pi0LPrefixKVResult*)runWithInput:(Pi0Tensor*)input
                                       error:(NSError**)error;

@end

NS_ASSUME_NONNULL_END
