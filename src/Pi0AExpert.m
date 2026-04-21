#import "Pi0AExpert.h"

@implementation Pi0AExpert {
    NSString* _modelsDir;
    // per-engine slots
    NSArray<MLModel*>* _layersE[3];
    MLModel* _embedSuffixE[3];
    MLModel* _aeOutE[3];
}

static NSString* findPackage(NSString* modelsDir, NSString* engineName, NSString* suffix) {
    NSFileManager* fm = [NSFileManager defaultManager];
    NSString* try1 = [modelsDir stringByAppendingPathComponent:
        [NSString stringWithFormat:@"ae_%@_%@.mlpackage", engineName, suffix]];
    if ([fm fileExistsAtPath:try1]) return try1;
    NSString* fb = [modelsDir stringByAppendingPathComponent:
        [NSString stringWithFormat:@"ae_ane_%@.mlpackage", suffix]];
    if ([fm fileExistsAtPath:fb]) return fb;
    return nil;
}

static MLModel* compileAndLoad(NSString* path, MLModelConfiguration* cfg, NSError** error) {
    NSURL* compiled = [MLModel compileModelAtURL:[NSURL fileURLWithPath:path] error:error];
    if (!compiled) return nil;
    return [MLModel modelWithContentsOfURL:compiled configuration:cfg error:error];
}

- (instancetype)initWithModelsDir:(NSString*)modelsDir
                           nLayer:(NSUInteger)nLayer
                            error:(NSError**)error
{
    if ((self = [super init])) {
        _modelsDir = [modelsDir copy];
        _layerCount = nLayer;
        _nSteps = 10;
        for (int i = 0; i < 3; ++i) {
            _layersE[i] = nil; _embedSuffixE[i] = nil; _aeOutE[i] = nil;
        }
    }
    return self;
}

- (BOOL)preloadEngine:(Pi0Engine)engine error:(NSError**)error {
    if (_layersE[engine]) return YES;
    MLModelConfiguration* cfg = [[MLModelConfiguration alloc] init];
    cfg.computeUnits = Pi0ComputeUnitsFor(engine);
    NSString* eng = Pi0EngineName(engine);

    NSMutableArray<MLModel*>* layers = [NSMutableArray arrayWithCapacity:_layerCount];
    for (NSUInteger i = 0; i < _layerCount; ++i) {
        NSString* suffix = [NSString stringWithFormat:@"blk%02lu", (unsigned long)i];
        NSString* path = findPackage(_modelsDir, eng, suffix);
        if (!path) {
            if (error) *error = [NSError errorWithDomain:Pi0ErrorDomain code:30
                userInfo:@{NSLocalizedDescriptionKey:
                           [NSString stringWithFormat:@"missing AE package ae_%@_%@.mlpackage",
                                                       eng, suffix]}];
            return NO;
        }
        MLModel* m = compileAndLoad(path, cfg, error);
        if (!m) return NO;
        [layers addObject:m];
    }
    NSString* embPath = findPackage(_modelsDir, eng, @"embed_suffix");
    NSString* outPath = findPackage(_modelsDir, eng, @"out");
    if (!embPath || !outPath) {
        if (error) *error = [NSError errorWithDomain:Pi0ErrorDomain code:31
            userInfo:@{NSLocalizedDescriptionKey:@"missing AE embed_suffix or out"}];
        return NO;
    }
    MLModel* emb = compileAndLoad(embPath, cfg, error);
    if (!emb) return NO;
    MLModel* out = compileAndLoad(outPath, cfg, error);
    if (!out) return NO;

    _layersE[engine] = layers;
    _embedSuffixE[engine] = emb;
    _aeOutE[engine] = out;
    return YES;
}

- (Pi0Tensor*)runWithPrefixK:(NSArray<Pi0Tensor*>*)prefixK
                     prefixV:(NSArray<Pi0Tensor*>*)prefixV
                       state:(Pi0Tensor*)state
                       noise:(Pi0Tensor*)noise
                      engine:(Pi0Engine)engine
                       error:(NSError**)error
{
    if (![self preloadEngine:engine error:error]) return nil;
    NSArray<MLModel*>* layers = _layersE[engine];
    MLModel* embedSuffix = _embedSuffixE[engine];
    MLModel* aeOut = _aeOutE[engine];

    Pi0Tensor* xT = [noise cloneWithError:error];
    if (!xT) return nil;

    const int N = (int)_nSteps;
    const float dt = -1.0f / (float)N;
    float tScalar = 1.0f;

    for (int step = 0; step < N; ++step) {
        MLMultiArray* timeArr = [[MLMultiArray alloc]
            initWithShape:@[@1] dataType:MLMultiArrayDataTypeFloat16 error:error];
        if (!timeArr) return nil;
        ((__fp16*)timeArr.dataPointer)[0] = (__fp16)tScalar;

        MLDictionaryFeatureProvider* embProv =
            [[MLDictionaryFeatureProvider alloc]
                initWithDictionary:@{
                    @"state_workaround": state.array,
                    @"noisy_actions": xT.array,
                    @"time": timeArr,
                } error:error];
        if (!embProv) return nil;
        id<MLFeatureProvider> er = [embedSuffix predictionFromFeatures:embProv error:error];
        if (!er) return nil;
        MLMultiArray* suffix = [er featureValueForName:@"suffix_embs"].multiArrayValue;
        if (!suffix) {
            if (error) *error = [NSError errorWithDomain:Pi0ErrorDomain code:32
                userInfo:@{NSLocalizedDescriptionKey:@"embed_suffix missing output"}];
            return nil;
        }

        for (NSUInteger i = 0; i < _layerCount; ++i) {
            MLDictionaryFeatureProvider* prov =
                [[MLDictionaryFeatureProvider alloc]
                    initWithDictionary:@{
                        @"suffix_hidden": suffix,
                        @"prefix_k": prefixK[i].array,
                        @"prefix_v": prefixV[i].array,
                    } error:error];
            if (!prov) return nil;
            id<MLFeatureProvider> r = [layers[i] predictionFromFeatures:prov error:error];
            if (!r) return nil;
            suffix = [r featureValueForName:@"y"].multiArrayValue;
            if (!suffix) {
                if (error) *error = [NSError errorWithDomain:Pi0ErrorDomain code:33
                    userInfo:@{NSLocalizedDescriptionKey:
                               [NSString stringWithFormat:@"ae_blk%02lu missing y", (unsigned long)i]}];
                return nil;
            }
        }

        MLDictionaryFeatureProvider* outProv =
            [[MLDictionaryFeatureProvider alloc]
                initWithDictionary:@{@"suffix_out": suffix} error:error];
        if (!outProv) return nil;
        id<MLFeatureProvider> or_ = [aeOut predictionFromFeatures:outProv error:error];
        if (!or_) return nil;
        MLMultiArray* vT = [or_ featureValueForName:@"v_t"].multiArrayValue;
        if (!vT) {
            if (error) *error = [NSError errorWithDomain:Pi0ErrorDomain code:34
                userInfo:@{NSLocalizedDescriptionKey:@"ae_out missing v_t"}];
            return nil;
        }

        NSUInteger count = xT.count;
        __fp16* xb = (__fp16*)xT.array.dataPointer;
        const __fp16* vb = (const __fp16*)vT.dataPointer;
        __fp16 dth = (__fp16)dt;
        for (NSUInteger k = 0; k < count; ++k) xb[k] = xb[k] + dth * vb[k];

        tScalar += dt;
    }
    return xT;
}

@end
