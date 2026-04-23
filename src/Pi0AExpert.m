#import "Pi0AExpert.h"

@implementation Pi0AExpert {
    NSString* _modelsDir;
    // per-engine model slots
    NSArray<MLModel*>* _layersE[3];
    MLModel* _embedSuffixE[3];
    MLModel* _aeOutE[3];

    // Per-engine preallocated output backings + MLPredictionOptions.
    // Every AE run reuses these — zero MLMultiArray allocation inside the
    // 10-step Euler loop once preloadEngine: has been called. Ping-pong
    // slots for per-layer y handle the i → i+1 read/write dependency.
    MLMultiArray* _suffixArrE[3];
    MLMultiArray* _slotA_E[3];
    MLMultiArray* _slotB_E[3];
    MLMultiArray* _vTArrE[3];
    MLPredictionOptions* _embOptsE[3];
    MLPredictionOptions* _layerOptsSlotA_E[3];
    MLPredictionOptions* _layerOptsSlotB_E[3];
    MLPredictionOptions* _outOptsE[3];

    // Shared scratch (engine-independent, CPU-resident).
    MLMultiArray* _timeArr;    // [1] fp16, scalar for embed_suffix's time input.
    Pi0Tensor*    _xT;         // noise-copied at start of each call, Euler target.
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
            _suffixArrE[i] = nil; _slotA_E[i] = nil; _slotB_E[i] = nil; _vTArrE[i] = nil;
            _embOptsE[i] = nil; _layerOptsSlotA_E[i] = nil; _layerOptsSlotB_E[i] = nil; _outOptsE[i] = nil;
        }
    }
    return self;
}

// Extract a fixed fp16 MLMultiArray for an output port from a model's
// description. Returns nil if the shape is not fixed.
static MLMultiArray* allocBacking(MLModel* m, NSString* outName, NSError** error) {
    MLFeatureDescription* d = m.modelDescription.outputDescriptionsByName[outName];
    if (!d || !d.multiArrayConstraint) return nil;
    NSArray<NSNumber*>* shape = d.multiArrayConstraint.shape;
    if (!shape.count) return nil;
    Pi0Tensor* t = [Pi0Tensor zerosWithShape:shape error:error];
    return t.array;
}

- (BOOL)preloadEngine:(Pi0Engine)engine error:(NSError**)error {
    if (_layersE[engine]) return YES;
    MLModelConfiguration* cfg = Pi0MakeConfig(engine);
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
        MLModel* m = Pi0CompileAndLoad(path, cfg, error);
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
    MLModel* emb = Pi0CompileAndLoad(embPath, cfg, error);
    if (!emb) return NO;
    MLModel* out = Pi0CompileAndLoad(outPath, cfg, error);
    if (!out) return NO;

    // Preallocate output backings using the models' declared output shapes.
    MLMultiArray* suffixBack = allocBacking(emb, @"suffix_embs", error);
    if (!suffixBack) {
        if (error && !*error) *error = [NSError errorWithDomain:Pi0ErrorDomain code:35
            userInfo:@{NSLocalizedDescriptionKey:@"embed_suffix has no fixed suffix_embs shape"}];
        return NO;
    }
    MLMultiArray* slotA = allocBacking(layers.firstObject, @"y", error);
    MLMultiArray* slotB = allocBacking(layers.firstObject, @"y", error);
    if (!slotA || !slotB) {
        if (error && !*error) *error = [NSError errorWithDomain:Pi0ErrorDomain code:36
            userInfo:@{NSLocalizedDescriptionKey:@"ae_blk00 has no fixed y shape"}];
        return NO;
    }
    MLMultiArray* vTBack = allocBacking(out, @"v_t", error);
    if (!vTBack) {
        if (error && !*error) *error = [NSError errorWithDomain:Pi0ErrorDomain code:37
            userInfo:@{NSLocalizedDescriptionKey:@"ae_out has no fixed v_t shape"}];
        return NO;
    }

    MLPredictionOptions* embOpts = [[MLPredictionOptions alloc] init];
    embOpts.outputBackings = @{@"suffix_embs": suffixBack};
    MLPredictionOptions* layerOptsA = [[MLPredictionOptions alloc] init];
    layerOptsA.outputBackings = @{@"y": slotA};
    MLPredictionOptions* layerOptsB = [[MLPredictionOptions alloc] init];
    layerOptsB.outputBackings = @{@"y": slotB};
    MLPredictionOptions* outOpts = [[MLPredictionOptions alloc] init];
    outOpts.outputBackings = @{@"v_t": vTBack};

    // Shared scratch (one-time).
    if (!_timeArr) {
        Pi0Tensor* t = [Pi0Tensor zerosWithShape:@[@1] error:error];
        if (!t) return NO;
        _timeArr = t.array;
    }

    _layersE[engine] = layers;
    _embedSuffixE[engine] = emb;
    _aeOutE[engine] = out;
    _suffixArrE[engine] = suffixBack;
    _slotA_E[engine] = slotA;
    _slotB_E[engine] = slotB;
    _vTArrE[engine] = vTBack;
    _embOptsE[engine] = embOpts;
    _layerOptsSlotA_E[engine] = layerOptsA;
    _layerOptsSlotB_E[engine] = layerOptsB;
    _outOptsE[engine] = outOpts;
    return YES;
}

- (Pi0Tensor*)runWithPrefixK:(NSArray<Pi0Tensor*>*)prefixK
                     prefixV:(NSArray<Pi0Tensor*>*)prefixV
                       state:(Pi0Tensor*)state
                       noise:(Pi0Tensor*)noise
                      engine:(Pi0Engine)engine
                       error:(NSError**)error
{
    return [self runWithPrefixK:prefixK prefixV:prefixV state:state noise:noise
                         engine:engine triggerStep:-1 triggerSema:nil error:error];
}

- (Pi0Tensor*)runWithPrefixK:(NSArray<Pi0Tensor*>*)prefixK
                     prefixV:(NSArray<Pi0Tensor*>*)prefixV
                       state:(Pi0Tensor*)state
                       noise:(Pi0Tensor*)noise
                      engine:(Pi0Engine)engine
                 triggerStep:(int)triggerStep
                 triggerSema:(dispatch_semaphore_t)triggerSema
                       error:(NSError**)error
{
    if (![self preloadEngine:engine error:error]) return nil;
    NSArray<MLModel*>* layers = _layersE[engine];
    MLModel* embedSuffix = _embedSuffixE[engine];
    MLModel* aeOut = _aeOutE[engine];
    MLMultiArray* suffixArr = _suffixArrE[engine];
    MLMultiArray* slotA = _slotA_E[engine];
    MLMultiArray* slotB = _slotB_E[engine];
    MLMultiArray* vTArr = _vTArrE[engine];
    MLPredictionOptions* embOpts = _embOptsE[engine];
    MLPredictionOptions* layerOptsA = _layerOptsSlotA_E[engine];
    MLPredictionOptions* layerOptsB = _layerOptsSlotB_E[engine];
    MLPredictionOptions* outOpts = _outOptsE[engine];

    if (!_xT || ![_xT.array.shape isEqualToArray:noise.array.shape]) {
        _xT = [Pi0Tensor zerosWithShape:noise.array.shape error:error];
        if (!_xT) return nil;
    }
    memcpy(_xT.array.dataPointer, noise.array.dataPointer, _xT.byteCount);

    const int N = (int)_nSteps;
    const float dt = -1.0f / (float)N;
    float tScalar = 1.0f;

    // triggerStep = -1 sentinel: fire signal immediately (before any Euler
    // step runs) so V_{t+1} can race AE_t from the start. Equivalent to
    // waiting on aeStarted[idx-1] with offset=0 — matches the shipped
    // closed-loop controller at slack≥40 (which clamps offset to 0 here).
    // Useful for comparing event-driven vs time-based stagger head-to-head
    // under thermal drift without wall-clock estimation.
    if (triggerSema && triggerStep == -1) {
        dispatch_semaphore_signal(triggerSema);
    }

    for (int step = 0; step < N; ++step) {
        ((__fp16*)_timeArr.dataPointer)[0] = (__fp16)tScalar;

        MLDictionaryFeatureProvider* embProv =
            [[MLDictionaryFeatureProvider alloc]
                initWithDictionary:@{
                    @"state_workaround": state.array,
                    @"noisy_actions":    _xT.array,
                    @"time":             _timeArr,
                } error:error];
        if (!embProv) return nil;
        id<MLFeatureProvider> er = [embedSuffix predictionFromFeatures:embProv
                                                                options:embOpts
                                                                  error:error];
        if (!er) return nil;
        // Output backing routes embed_suffix's "suffix_embs" into suffixArr,
        // so reading from suffixArr is safe regardless of what
        // [er featureValueForName:@"suffix_embs"] returns.
        MLMultiArray* cur = suffixArr;

        for (NSUInteger i = 0; i < _layerCount; ++i) {
            MLDictionaryFeatureProvider* prov =
                [[MLDictionaryFeatureProvider alloc]
                    initWithDictionary:@{
                        @"suffix_hidden": cur,
                        @"prefix_k":      prefixK[i].array,
                        @"prefix_v":      prefixV[i].array,
                    } error:error];
            if (!prov) return nil;
            // Alternate ping-pong slots so the write target ≠ current read buffer.
            MLPredictionOptions* opts = (i % 2 == 0) ? layerOptsA : layerOptsB;
            MLMultiArray* nextOut    = (i % 2 == 0) ? slotA       : slotB;
            id<MLFeatureProvider> r = [layers[i] predictionFromFeatures:prov
                                                                 options:opts
                                                                   error:error];
            if (!r) return nil;
            cur = nextOut;
        }

        MLDictionaryFeatureProvider* outProv =
            [[MLDictionaryFeatureProvider alloc]
                initWithDictionary:@{@"suffix_out": cur} error:error];
        if (!outProv) return nil;
        id<MLFeatureProvider> or_ = [aeOut predictionFromFeatures:outProv
                                                          options:outOpts
                                                            error:error];
        if (!or_) return nil;

        // Euler step in fp32 to avoid the fp16 accumulator drift that put
        // shipped AE at cos 0.9906 / max-diff 0.10 vs PyTorch fp32. State stays
        // fp16 on disk; only the step accumulator widens.
        NSUInteger count = _xT.count;
        __fp16* xb = (__fp16*)_xT.array.dataPointer;
        const __fp16* vb = (const __fp16*)vTArr.dataPointer;
        const float dt_f = dt;
        for (NSUInteger k = 0; k < count; ++k) {
            float acc = (float)xb[k] + dt_f * (float)vb[k];
            xb[k] = (__fp16)acc;
        }

        tScalar += dt;

        // Event-driven stagger hook: fire exactly once after the configured
        // Euler step completes. V_{t+1} blocks on this in main.m's async path
        // so the inter-frame offset self-calibrates to AE's actual duration
        // (step K lands at fraction (K+1)/N of AE's wall time regardless of
        // thermal drift) instead of depending on a time-based estimate.
        if (triggerSema && step == triggerStep) {
            dispatch_semaphore_signal(triggerSema);
        }
    }
    // If the trigger step was >= N (invalid) but a semaphore was still
    // provided, signal at AE end so callers never deadlock. (triggerStep ==
    // -1 was already handled at loop entry; negatives other than -1 fall
    // through to here as a safe no-op + signal.)
    if (triggerSema && triggerStep != -1 && (triggerStep < 0 || triggerStep >= N)) {
        dispatch_semaphore_signal(triggerSema);
    }
    return _xT;
}

@end
