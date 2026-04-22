#import "Pi0LPrefixKV.h"

@implementation Pi0LPrefixKVResult
@end

@implementation Pi0LPrefixKV {
    NSString* _modelsDir;
    NSArray<MLModel*>* _perEngine[3];   // 18-element array per engine

    // Depth-2 output ring for K[18], V[18], and the per-layer hidden-state
    // ping-pong. Each engine owns its own ring so a standalone bench and
    // the concurrent pipeline both get zero-alloc hot paths. Slot s serves
    // the call if (callCount % 2 == s); when the pipeline reads prevKV on
    // AE while L is writing nextKV, AE holds references to the prior slot
    // and the writer targets the other.
    MLMultiArray* _kSlots[3][2][18];
    MLMultiArray* _vSlots[3][2][18];
    MLMultiArray* _ySlots[3][2];
    // Preconstructed MLPredictionOptions per (engine, slot, layer) —
    // outputBackings is a dict of three named outputs so we build it once.
    MLPredictionOptions* _blockOpts[3][2][18];
    // Stable Pi0Tensor wrappers so Pi0LPrefixKVResult holds the same
    // identities across calls (the result objects themselves are fresh
    // per call because ARC needs the ks/vs arrays to be immutable).
    Pi0Tensor* _kTensors[3][2][18];
    Pi0Tensor* _vTensors[3][2][18];
    Pi0Tensor* _yTensors[3][2];

    NSUInteger _callCount[3];
}

- (instancetype)initWithModelsDir:(NSString*)modelsDir
                           nLayer:(NSUInteger)nLayer
                            error:(NSError**)error
{
    if ((self = [super init])) {
        _modelsDir = [modelsDir copy];
        _layerCount = nLayer;
        for (int i = 0; i < 3; ++i) {
            _perEngine[i] = nil;
            _callCount[i] = 0;
            for (int s = 0; s < 2; ++s) {
                _ySlots[i][s] = nil; _yTensors[i][s] = nil;
                for (int l = 0; l < 18; ++l) {
                    _kSlots[i][s][l] = nil; _vSlots[i][s][l] = nil;
                    _blockOpts[i][s][l] = nil;
                    _kTensors[i][s][l] = nil; _vTensors[i][s][l] = nil;
                }
            }
        }
    }
    return self;
}

static MLMultiArray* allocArray(NSArray<NSNumber*>* shape, NSError** error) {
    Pi0Tensor* t = [Pi0Tensor zerosWithShape:shape error:error];
    return t.array;
}

- (BOOL)preloadEngine:(Pi0Engine)engine error:(NSError**)error {
    if (_perEngine[engine]) return YES;
    NSFileManager* fm = [NSFileManager defaultManager];
    MLModelConfiguration* cfg = Pi0MakeConfig(engine);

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
        MLModel* m = Pi0CompileAndLoad(path, cfg, error);
        if (!m) return NO;
        [arr addObject:m];
    }

    // Every block has the same output shapes (same Gemma-1 block), so we
    // take y/k/v shape descriptors off block 0 and allocate two ring slots.
    MLModel* blk0 = arr.firstObject;
    MLFeatureDescription* yDesc = blk0.modelDescription.outputDescriptionsByName[@"y"];
    MLFeatureDescription* kDesc = blk0.modelDescription.outputDescriptionsByName[@"k"];
    MLFeatureDescription* vDesc = blk0.modelDescription.outputDescriptionsByName[@"v"];
    if (!yDesc.multiArrayConstraint.shape.count ||
        !kDesc.multiArrayConstraint.shape.count ||
        !vDesc.multiArrayConstraint.shape.count) {
        if (error) *error = [NSError errorWithDomain:Pi0ErrorDomain code:22
            userInfo:@{NSLocalizedDescriptionKey:@"L block has flexible y/k/v shape"}];
        return NO;
    }
    NSArray<NSNumber*>* yShape = yDesc.multiArrayConstraint.shape;
    NSArray<NSNumber*>* kShape = kDesc.multiArrayConstraint.shape;
    NSArray<NSNumber*>* vShape = vDesc.multiArrayConstraint.shape;

    for (int s = 0; s < 2; ++s) {
        MLMultiArray* yA = allocArray(yShape, error);
        if (!yA) return NO;
        _ySlots[engine][s] = yA;
        _yTensors[engine][s] = [[Pi0Tensor alloc] initWithMLMultiArray:yA];
        for (NSUInteger i = 0; i < _layerCount; ++i) {
            MLMultiArray* kA = allocArray(kShape, error); if (!kA) return NO;
            MLMultiArray* vA = allocArray(vShape, error); if (!vA) return NO;
            _kSlots[engine][s][i] = kA;
            _vSlots[engine][s][i] = vA;
            _kTensors[engine][s][i] = [[Pi0Tensor alloc] initWithMLMultiArray:kA];
            _vTensors[engine][s][i] = [[Pi0Tensor alloc] initWithMLMultiArray:vA];
            MLPredictionOptions* opts = [[MLPredictionOptions alloc] init];
            // Note: y is the hidden-state carry-through — it doubles as
            // this layer's output and next layer's input. Layer i reads
            // from y[(i+1)%2] and writes to y[i%2]. But within one call
            // all 18 layers share the same call's slot (the write target
            // of layer i-1 is the read source of layer i), so we need a
            // per-layer ping-pong inside the slot too. Use the same two
            // y buffers cross-layer, distinct from the slot itself.
            // (Simpler: two y buffers total per engine, alternating per
            // layer regardless of slot. See below.)
            opts.outputBackings = @{@"y": yA, @"k": kA, @"v": vA};
            _blockOpts[engine][s][i] = opts;
        }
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

    // Slot for this call (this call's write target / caller read target).
    NSUInteger slot = _callCount[engine] % 2;
    NSUInteger other = 1 - slot;
    _callCount[engine] += 1;

    // Per-layer y ping-pong uses the two slots' y arrays in alternation:
    // layer 0 reads `input`, writes ySlots[slot]; layer 1 reads ySlots[slot],
    // writes ySlots[other]; layer 2 reads ySlots[other], writes ySlots[slot];
    // and so on. The _blockOpts we preallocated always route y into
    // ySlots[<outer-slot>][0]-position, so we need per-layer per-slot opts
    // that target the ping-pong y buffer rather than the fixed slot y.
    //
    // Practical simplification: build per-layer MLPredictionOptions on the
    // fly for layers > 0 where the y target differs from slot's y. The
    // allocation is an NSMutableDictionary + MLPredictionOptions, both very
    // cheap; the heavy MLMultiArray backing arrays stay preallocated.

    MLMultiArray* current = input.array;
    for (NSUInteger i = 0; i < _layerCount; ++i) {
        NSUInteger yTarget = (i % 2 == 0) ? slot : other;
        MLMultiArray* yArr = _ySlots[engine][yTarget];
        MLMultiArray* kArr = _kSlots[engine][slot][i];
        MLMultiArray* vArr = _vSlots[engine][slot][i];

        MLPredictionOptions* opts;
        if (yTarget == slot) {
            // Preallocated option for this exact (slot, layer) triple.
            opts = _blockOpts[engine][slot][i];
        } else {
            // y writes to the other slot's y, k/v to this slot's k/v.
            opts = [[MLPredictionOptions alloc] init];
            opts.outputBackings = @{@"y": yArr, @"k": kArr, @"v": vArr};
        }

        MLDictionaryFeatureProvider* prov =
            [[MLDictionaryFeatureProvider alloc]
                initWithDictionary:@{@"x": current} error:error];
        if (!prov) return nil;
        id<MLFeatureProvider> r = [models[i] predictionFromFeatures:prov
                                                            options:opts
                                                              error:error];
        if (!r) return nil;
        current = yArr;
    }

    // Final y is whatever the last layer wrote.
    NSUInteger finalY = (_layerCount % 2 == 0) ? other : slot;
    // Note: after 18 layers (even), the last write was to the `other` slot's y.
    // We return the Pi0Tensor wrapping that y so the caller reads the right data.

    NSMutableArray<Pi0Tensor*>* ks = [NSMutableArray arrayWithCapacity:_layerCount];
    NSMutableArray<Pi0Tensor*>* vs = [NSMutableArray arrayWithCapacity:_layerCount];
    for (NSUInteger i = 0; i < _layerCount; ++i) {
        [ks addObject:_kTensors[engine][slot][i]];
        [vs addObject:_vTensors[engine][slot][i]];
    }

    Pi0LPrefixKVResult* res = [[Pi0LPrefixKVResult alloc] init];
    res.y = _yTensors[engine][finalY];
    res.k = ks;
    res.v = vs;
    return res;
}

@end
