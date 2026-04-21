// Pi0LPrefixKV — 18-layer Gemma-1-2B prefix with per-layer (K, V) outputs.
// Loads l_kv_blk{00..17}.mlpackage; 3-engine cache.

#pragma once

#import <Foundation/Foundation.h>
#import "Pi0Types.h"
#import "Pi0Tensor.h"

NS_ASSUME_NONNULL_BEGIN

@interface Pi0LPrefixKVResult : NSObject
@property (nonatomic, strong) Pi0Tensor* y;                   // (1,304,2048)
@property (nonatomic, strong) NSArray<Pi0Tensor*>* k;         // 18 × (1,304,1,256)
@property (nonatomic, strong) NSArray<Pi0Tensor*>* v;
@end

@interface Pi0LPrefixKV : NSObject

@property (nonatomic, readonly) NSUInteger layerCount;

- (nullable instancetype)initWithModelsDir:(NSString*)modelsDir
                                    nLayer:(NSUInteger)nLayer
                                     error:(NSError**)error;

- (nullable Pi0LPrefixKVResult*)runWithInput:(Pi0Tensor*)input
                                      engine:(Pi0Engine)engine
                                       error:(NSError**)error;

- (BOOL)preloadEngine:(Pi0Engine)engine error:(NSError**)error;

@end

NS_ASSUME_NONNULL_END
