#import "Pi0Tensor.h"
#import "Pi0Types.h"
#import <stdlib.h>
#import <string.h>

@implementation Pi0Tensor {
    void* _ownedBuffer;  // owned backing buffer if we allocated it
}

- (instancetype)initWithMLMultiArray:(MLMultiArray*)array {
    if ((self = [super init])) {
        _array = array;
        _ownedBuffer = NULL;
    }
    return self;
}

+ (instancetype)zerosWithShape:(NSArray<NSNumber*>*)shape error:(NSError**)error {
    NSUInteger count = 1;
    for (NSNumber* n in shape) count *= n.unsignedIntegerValue;
    NSUInteger bytes = count * 2;
    void* buf = calloc(1, bytes);
    if (!buf) {
        if (error) *error = [NSError errorWithDomain:Pi0ErrorDomain code:-1
            userInfo:@{NSLocalizedDescriptionKey: @"calloc failed"}];
        return nil;
    }
    NSMutableArray<NSNumber*>* strides = [NSMutableArray arrayWithCapacity:shape.count];
    for (NSUInteger i = 0; i < shape.count; ++i) [strides addObject:@0];
    NSInteger s = 1;
    for (NSInteger i = (NSInteger)shape.count - 1; i >= 0; --i) {
        strides[i] = @(s);
        s *= [shape[i] integerValue];
    }
    NSError* err = nil;
    MLMultiArray* mla = [[MLMultiArray alloc]
        initWithDataPointer:buf
                      shape:shape
                   dataType:MLMultiArrayDataTypeFloat16
                    strides:strides
                deallocator:^(void* p) { free(p); }
                      error:&err];
    if (!mla) {
        free(buf);
        if (error) *error = err;
        return nil;
    }
    Pi0Tensor* t = [[Pi0Tensor alloc] initWithMLMultiArray:mla];
    return t;
}

- (NSArray<NSNumber*>*)shape {
    return _array.shape;
}

- (NSUInteger)count {
    NSUInteger n = 1;
    for (NSNumber* d in _array.shape) n *= d.unsignedIntegerValue;
    return n;
}

- (NSUInteger)byteCount { return self.count * 2; }

+ (instancetype)tensorFromFile:(NSString*)path rank:(NSUInteger)rank error:(NSError**)error {
    NSData* all = [NSData dataWithContentsOfFile:path options:0 error:error];
    if (!all) return nil;

    if (all.length < rank * 4) {
        if (error) *error = [NSError errorWithDomain:Pi0ErrorDomain code:-2
            userInfo:@{NSLocalizedDescriptionKey: @"file too short for shape header"}];
        return nil;
    }
    const int32_t* hdr = (const int32_t*)all.bytes;
    NSMutableArray<NSNumber*>* shape = [NSMutableArray arrayWithCapacity:rank];
    NSUInteger count = 1;
    for (NSUInteger i = 0; i < rank; ++i) {
        [shape addObject:@(hdr[i])];
        count *= (NSUInteger)hdr[i];
    }
    NSUInteger payloadBytes = count * 2;
    if (all.length < rank * 4 + payloadBytes) {
        if (error) *error = [NSError errorWithDomain:Pi0ErrorDomain code:-3
            userInfo:@{NSLocalizedDescriptionKey: @"short payload"}];
        return nil;
    }
    Pi0Tensor* t = [Pi0Tensor zerosWithShape:shape error:error];
    if (!t) return nil;
    memcpy(t.array.dataPointer, (const uint8_t*)all.bytes + rank * 4, payloadBytes);
    return t;
}

- (BOOL)writeToFile:(NSString*)path error:(NSError**)error {
    NSUInteger rank = self.array.shape.count;
    NSUInteger bytes = self.byteCount;
    NSMutableData* out = [NSMutableData dataWithCapacity:rank * 4 + bytes];
    for (NSNumber* d in self.array.shape) {
        int32_t v = (int32_t)d.integerValue;
        [out appendBytes:&v length:4];
    }
    [out appendBytes:self.array.dataPointer length:bytes];
    return [out writeToFile:path options:NSDataWritingAtomic error:error];
}

- (Pi0Tensor*)cloneWithError:(NSError**)error {
    Pi0Tensor* t = [Pi0Tensor zerosWithShape:self.array.shape error:error];
    if (!t) return nil;
    memcpy(t.array.dataPointer, self.array.dataPointer, self.byteCount);
    return t;
}

@end
