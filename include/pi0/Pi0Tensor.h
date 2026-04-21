// Pi0Tensor — lightweight wrapper around MLMultiArray with .bin load/save.
//
// On-disk format matches the Swift RawTensor + Python exporter:
//   [rank × int32 LE shape]   [count × fp16 LE bytes]
// The rank is not written in the file; callers must know it.

#pragma once

#import <Foundation/Foundation.h>
#import <CoreML/CoreML.h>

NS_ASSUME_NONNULL_BEGIN

@interface Pi0Tensor : NSObject

@property (nonatomic, readonly) MLMultiArray* array;
@property (nonatomic, readonly) NSArray<NSNumber*>* shape;   // fp16 implied
@property (nonatomic, readonly) NSUInteger count;            // product(shape)
@property (nonatomic, readonly) NSUInteger byteCount;        // count * 2

- (instancetype)initWithMLMultiArray:(MLMultiArray*)array;

// Allocate a fresh fp16 tensor of the given shape (zero-initialised).
+ (nullable instancetype)zerosWithShape:(NSArray<NSNumber*>*)shape
                                  error:(NSError**)error;

// Load from .bin with the given known rank.
+ (nullable instancetype)tensorFromFile:(NSString*)path
                                   rank:(NSUInteger)rank
                                  error:(NSError**)error;

// Save back to .bin (rank written as headers + fp16 payload).
- (BOOL)writeToFile:(NSString*)path error:(NSError**)error;

// Deep copy of the backing buffer.
- (nullable Pi0Tensor*)cloneWithError:(NSError**)error;

@end

NS_ASSUME_NONNULL_END
