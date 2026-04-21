#import "Pi0LPrefixKV.h"

@implementation Pi0LPrefixKVResult
@end

@implementation Pi0LPrefixKV {
    NSString* _modelsDir;
    NSArray<MLModel*>* _perEngine[3];   // 18-element array per engine
}

- (instancetype)initWithModelsDir:(NSString*)modelsDir
                           nLayer:(NSUInteger)nLayer
                            error:(NSError**)error
{
    if ((self = [super init])) {
        _modelsDir = [modelsDir copy];
        _layerCount = nLayer;
        for (int i = 0; i < 3; ++i) _perEngine[i] = nil;
    }
    return self;
}

- (BOOL)preloadEngine:(Pi0Engine)engine error:(NSError**)error {
    if (_perEngine[engine]) return YES;
    NSFileManager* fm = [NSFileManager defaultManager];
    MLModelConfiguration* cfg = [[MLModelConfiguration alloc] init];
    cfg.computeUnits = Pi0ComputeUnitsFor(engine);

    NSMutableArray<MLModel*>* arr = [NSMutableArray arrayWithCapacity:_layerCount];
    for (NSUInteger i = 0; i < _layerCount; ++i) {
        NSString* fname = [NSString stringWithFormat:@"l_kv_blk%02lu.mlpackage", (unsigned long)i];
        NSString* path = [_modelsDir stringByAppendingPathComponent:fname];
        if (![fm fileExistsAtPath:path]) {
            if (error) *error = [NSError errorWithDomain:Pi0ErrorDomain code:20
                userInfo:@{NSLocalizedDescriptionKey:
                           [NSString stringWithFormat:@"missing: %@", path]}];
            return NO;
        }
        NSURL* compiled = [MLModel compileModelAtURL:[NSURL fileURLWithPath:path] error:error];
        if (!compiled) return NO;
        MLModel* m = [MLModel modelWithContentsOfURL:compiled configuration:cfg error:error];
        if (!m) return NO;
        [arr addObject:m];
    }
    _perEngine[engine] = arr;
    return YES;
}

- (Pi0LPrefixKVResult*)runWithInput:(Pi0Tensor*)input
                             engine:(Pi0Engine)engine
                              error:(NSError**)error
{
    if (![self preloadEngine:engine error:error]) return nil;
    NSArray<MLModel*>* models = _perEngine[engine];
    MLMultiArray* current = input.array;
    NSMutableArray<Pi0Tensor*>* ks = [NSMutableArray arrayWithCapacity:_layerCount];
    NSMutableArray<Pi0Tensor*>* vs = [NSMutableArray arrayWithCapacity:_layerCount];

    for (NSUInteger i = 0; i < _layerCount; ++i) {
        MLDictionaryFeatureProvider* prov =
            [[MLDictionaryFeatureProvider alloc]
                initWithDictionary:@{@"x": current} error:error];
        if (!prov) return nil;
        id<MLFeatureProvider> r = [models[i] predictionFromFeatures:prov error:error];
        if (!r) return nil;
        MLMultiArray* y = [r featureValueForName:@"y"].multiArrayValue;
        MLMultiArray* k = [r featureValueForName:@"k"].multiArrayValue;
        MLMultiArray* v = [r featureValueForName:@"v"].multiArrayValue;
        if (!y || !k || !v) {
            if (error) *error = [NSError errorWithDomain:Pi0ErrorDomain code:21
                userInfo:@{NSLocalizedDescriptionKey:
                           [NSString stringWithFormat:@"l_kv_blk%02lu missing outputs", (unsigned long)i]}];
            return nil;
        }
        [ks addObject:[[Pi0Tensor alloc] initWithMLMultiArray:k]];
        [vs addObject:[[Pi0Tensor alloc] initWithMLMultiArray:v]];
        current = y;
    }

    Pi0LPrefixKVResult* res = [[Pi0LPrefixKVResult alloc] init];
    res.y = [[Pi0Tensor alloc] initWithMLMultiArray:current];
    res.k = ks;
    res.v = vs;
    return res;
}

@end
