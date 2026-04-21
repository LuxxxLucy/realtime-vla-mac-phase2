#import "Pi0VEncoder.h"

@implementation Pi0VEncoder {
    NSString* _modelsDir;
    MLModel* _models[3];             // indexed by Pi0Engine
    NSString* _inName[3];
    NSString* _outName[3];
}

- (instancetype)initWithModelsDir:(NSString*)modelsDir error:(NSError**)error {
    if ((self = [super init])) {
        _modelsDir = [modelsDir copy];
        for (int i = 0; i < 3; ++i) { _models[i] = nil; _inName[i] = nil; _outName[i] = nil; }
    }
    return self;
}

- (BOOL)preloadEngine:(Pi0Engine)engine error:(NSError**)error {
    if (_models[engine]) return YES;
    NSFileManager* fm = [NSFileManager defaultManager];
    NSString* fname = [NSString stringWithFormat:@"v_%@.mlpackage", Pi0EngineName(engine)];
    NSString* path = [_modelsDir stringByAppendingPathComponent:fname];
    if (![fm fileExistsAtPath:path]) {
        path = [_modelsDir stringByAppendingPathComponent:@"v_ane.mlpackage"];
    }
    if (![fm fileExistsAtPath:path]) {
        if (error) *error = [NSError errorWithDomain:Pi0ErrorDomain code:10
            userInfo:@{NSLocalizedDescriptionKey:
                       [NSString stringWithFormat:@"missing V mlpackage in %@", _modelsDir]}];
        return NO;
    }
    NSURL* compiled = [MLModel compileModelAtURL:[NSURL fileURLWithPath:path] error:error];
    if (!compiled) return NO;
    MLModelConfiguration* cfg = [[MLModelConfiguration alloc] init];
    cfg.computeUnits = Pi0ComputeUnitsFor(engine);
    MLModel* m = [MLModel modelWithContentsOfURL:compiled configuration:cfg error:error];
    if (!m) return NO;
    _models[engine] = m;
    _inName[engine]  = m.modelDescription.inputDescriptionsByName.allKeys.firstObject;
    _outName[engine] = m.modelDescription.outputDescriptionsByName.allKeys.firstObject;
    return YES;
}

- (Pi0Tensor*)runWithImage:(Pi0Tensor*)image engine:(Pi0Engine)engine error:(NSError**)error {
    if (![self preloadEngine:engine error:error]) return nil;
    MLDictionaryFeatureProvider* prov =
        [[MLDictionaryFeatureProvider alloc]
            initWithDictionary:@{_inName[engine]: image.array} error:error];
    if (!prov) return nil;
    id<MLFeatureProvider> r = [_models[engine] predictionFromFeatures:prov error:error];
    if (!r) return nil;
    MLMultiArray* out = [r featureValueForName:_outName[engine]].multiArrayValue;
    if (!out) {
        if (error) *error = [NSError errorWithDomain:Pi0ErrorDomain code:11
            userInfo:@{NSLocalizedDescriptionKey:@"V missing output"}];
        return nil;
    }
    return [[Pi0Tensor alloc] initWithMLMultiArray:out];
}

@end
