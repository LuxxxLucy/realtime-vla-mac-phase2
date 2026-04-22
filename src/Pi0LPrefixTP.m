#import "Pi0LPrefixTP.h"
#import <dispatch/dispatch.h>
#include <stdlib.h>
#include <string.h>

#define PI0_TP_MAX_LAYERS 18
#define PI0_TP_SEQ_LEN 304
#define PI0_TP_HIDDEN 2048
#define PI0_TP_KV_LAST_DIM 256

@implementation Pi0LPrefixTP {
    NSString* _modelsDir;
    NSUInteger _nLayer;
    NSUInteger _nAne;
    NSUInteger _nGpu;

    NSArray<MLModel*>* _preModels;
    NSArray<MLModel*>* _mlpAneModels;
    NSArray<MLModel*>* _mlpGpuModels;

    // Hidden-state ping-pong: layer i writes xSlots[i%2], layer i+1 reads it.
    // Raw malloc'd fp16 buffers so strided views into them have stable
    // dataPointers that CoreML honours as outputBackings.
    __fp16* _xMem[2];
    MLMultiArray* _xSlots[2];
    Pi0Tensor* _xTensors[2];

    // Strided views into each xSlots — ANE shard writes to xSlots[s][:, 0..nAne, :],
    // GPU shard writes to xSlots[s][:, nAne..304, :]. Contiguous within their
    // token range; disjoint regions of the same buffer.
    MLMultiArray* _xAneViews[2];
    MLMultiArray* _xGpuViews[2];

    // Transient attn_out + h, one copy each. Overwritten per layer after the
    // prior layer's mlp shards finish consuming them (dispatch_group_wait).
    __fp16* _attnOutMem;
    __fp16* _hMem;
    MLMultiArray* _attnOutBuf;
    MLMultiArray* _hBuf;

    // K/V output ring — (2 slots) × (18 layers) so frame n's AE can read
    // slot A while frame n+1's L writes slot B.
    MLMultiArray* _kSlots[2][PI0_TP_MAX_LAYERS];
    MLMultiArray* _vSlots[2][PI0_TP_MAX_LAYERS];
    Pi0Tensor* _kTensors[2][PI0_TP_MAX_LAYERS];
    Pi0Tensor* _vTensors[2][PI0_TP_MAX_LAYERS];

    // Preallocated MLPredictionOptions. preOpts is indexed by (kvSlot,layer)
    // because K/V targets are call-scoped. mlp*Opts is indexed by
    // (xWriteSlot,layer) because x ping-pong is layer-scoped.
    MLPredictionOptions* _preOpts[2][PI0_TP_MAX_LAYERS];
    MLPredictionOptions* _mlpAneOpts[2][PI0_TP_MAX_LAYERS];
    MLPredictionOptions* _mlpGpuOpts[2][PI0_TP_MAX_LAYERS];

    dispatch_queue_t _aneQueue;
    dispatch_queue_t _gpuQueue;

    NSUInteger _callCount;
}

- (instancetype)initWithModelsDir:(NSString*)modelsDir
                           nLayer:(NSUInteger)nLayer
                             nAne:(NSUInteger)nAne
                            error:(NSError**)error
{
    if (nLayer > PI0_TP_MAX_LAYERS) {
        if (error) *error = [NSError errorWithDomain:Pi0ErrorDomain code:31
            userInfo:@{NSLocalizedDescriptionKey:
                       [NSString stringWithFormat:@"nLayer=%lu exceeds max %d",
                        (unsigned long)nLayer, PI0_TP_MAX_LAYERS]}];
        return nil;
    }
    if (nAne == 0 || nAne >= PI0_TP_SEQ_LEN) {
        if (error) *error = [NSError errorWithDomain:Pi0ErrorDomain code:32
            userInfo:@{NSLocalizedDescriptionKey:
                       [NSString stringWithFormat:@"bad nAne=%lu (must be 1..%d)",
                        (unsigned long)nAne, PI0_TP_SEQ_LEN - 1]}];
        return nil;
    }
    if ((self = [super init])) {
        _modelsDir = [modelsDir copy];
        _nLayer = nLayer;
        _nAne = nAne;
        _nGpu = PI0_TP_SEQ_LEN - nAne;
        _layerCount = nLayer;
        _callCount = 0;
        _aneQueue = dispatch_queue_create("pi0.tp.ane", DISPATCH_QUEUE_SERIAL);
        _gpuQueue = dispatch_queue_create("pi0.tp.gpu", DISPATCH_QUEUE_SERIAL);
        for (int s = 0; s < 2; ++s) {
            _xMem[s] = NULL;
            _xSlots[s] = nil; _xTensors[s] = nil;
            _xAneViews[s] = nil; _xGpuViews[s] = nil;
            for (int l = 0; l < PI0_TP_MAX_LAYERS; ++l) {
                _kSlots[s][l] = nil; _vSlots[s][l] = nil;
                _kTensors[s][l] = nil; _vTensors[s][l] = nil;
                _preOpts[s][l] = nil;
                _mlpAneOpts[s][l] = nil;
                _mlpGpuOpts[s][l] = nil;
            }
        }
        _attnOutMem = NULL;
        _hMem = NULL;
        _attnOutBuf = nil;
        _hBuf = nil;
    }
    return self;
}

- (void)dealloc {
    for (int s = 0; s < 2; ++s) {
        if (_xMem[s]) { free(_xMem[s]); _xMem[s] = NULL; }
    }
    if (_attnOutMem) { free(_attnOutMem); _attnOutMem = NULL; }
    if (_hMem)       { free(_hMem);       _hMem = NULL; }
}

static MLMultiArray* allocMallocedFp16(size_t nElements,
                                       NSArray<NSNumber*>* shape,
                                       NSArray<NSNumber*>* strides,
                                       __fp16** outMem,
                                       NSError** error)
{
    __fp16* mem = (__fp16*)calloc(nElements, sizeof(__fp16));
    if (!mem) {
        if (error) *error = [NSError errorWithDomain:Pi0ErrorDomain code:33
            userInfo:@{NSLocalizedDescriptionKey:@"calloc failed"}];
        return nil;
    }
    MLMultiArray* arr = [[MLMultiArray alloc] initWithDataPointer:mem
                                                            shape:shape
                                                         dataType:MLMultiArrayDataTypeFloat16
                                                          strides:strides
                                                      deallocator:nil
                                                            error:error];
    if (!arr) { free(mem); return nil; }
    *outMem = mem;
    return arr;
}

static MLMultiArray* allocKV(NSArray<NSNumber*>* shape, NSError** error) {
    Pi0Tensor* t = [Pi0Tensor zerosWithShape:shape error:error];
    return t ? t.array : nil;
}

- (BOOL)preloadWithError:(NSError**)error {
    if (_preModels) return YES;

    MLModelConfiguration* cfgAne = Pi0MakeConfig(Pi0EngineANE);
    MLModelConfiguration* cfgGpu = Pi0MakeConfig(Pi0EngineGPU);
    NSFileManager* fm = [NSFileManager defaultManager];

    NSMutableArray<MLModel*>* preArr = [NSMutableArray arrayWithCapacity:_nLayer];
    NSMutableArray<MLModel*>* aneArr = [NSMutableArray arrayWithCapacity:_nLayer];
    NSMutableArray<MLModel*>* gpuArr = [NSMutableArray arrayWithCapacity:_nLayer];

    for (NSUInteger i = 0; i < _nLayer; ++i) {
        NSString* preName = [NSString stringWithFormat:@"l_tp_pre_blk%02lu.mlpackage",
                                       (unsigned long)i];
        NSString* aneName = [NSString stringWithFormat:@"l_tp_mlp_ane_n%lu_blk%02lu.mlpackage",
                                       (unsigned long)_nAne, (unsigned long)i];
        NSString* gpuName = [NSString stringWithFormat:@"l_tp_mlp_gpu_n%lu_blk%02lu.mlpackage",
                                       (unsigned long)_nGpu, (unsigned long)i];
        NSString* prePath = [_modelsDir stringByAppendingPathComponent:preName];
        NSString* anePath = [_modelsDir stringByAppendingPathComponent:aneName];
        NSString* gpuPath = [_modelsDir stringByAppendingPathComponent:gpuName];
        for (NSString* p in @[prePath, anePath, gpuPath]) {
            if (![fm fileExistsAtPath:p]) {
                if (error) *error = [NSError errorWithDomain:Pi0ErrorDomain code:30
                    userInfo:@{NSLocalizedDescriptionKey:
                               [NSString stringWithFormat:@"missing: %@", p]}];
                return NO;
            }
        }
        MLModel* pre = Pi0CompileAndLoad(prePath, cfgAne, error); if (!pre) return NO;
        MLModel* ane = Pi0CompileAndLoad(anePath, cfgAne, error); if (!ane) return NO;
        MLModel* gpu = Pi0CompileAndLoad(gpuPath, cfgGpu, error); if (!gpu) return NO;
        [preArr addObject:pre];
        [aneArr addObject:ane];
        [gpuArr addObject:gpu];
    }
    _preModels = preArr;
    _mlpAneModels = aneArr;
    _mlpGpuModels = gpuArr;

    // Shapes + element-strides. x is fp16, layout contiguous (S,H) with one
    // batch dim: strides = [S*H, H, 1].
    NSArray<NSNumber*>* xShape = @[@1, @(PI0_TP_SEQ_LEN), @(PI0_TP_HIDDEN)];
    NSArray<NSNumber*>* xStrides = @[@(PI0_TP_SEQ_LEN * PI0_TP_HIDDEN),
                                     @(PI0_TP_HIDDEN), @1];
    NSArray<NSNumber*>* kShape = @[@1, @(PI0_TP_SEQ_LEN), @1, @(PI0_TP_KV_LAST_DIM)];

    size_t xNElem = (size_t)PI0_TP_SEQ_LEN * PI0_TP_HIDDEN;

    for (int s = 0; s < 2; ++s) {
        _xSlots[s] = allocMallocedFp16(xNElem, xShape, xStrides, &_xMem[s], error);
        if (!_xSlots[s]) return NO;
        _xTensors[s] = [[Pi0Tensor alloc] initWithMLMultiArray:_xSlots[s]];

        // Strided views into the same buffer. Outer stride stays at
        // (SEQ_LEN*HIDDEN) so the view describes the layout of a
        // contiguous sub-range of the full tensor. Dim-0 is size 1, so
        // the outer stride value is never traversed; CoreML only uses
        // dim-1 (HIDDEN) and dim-2 (1) strides for writes.
        NSArray<NSNumber*>* aneViewShape = @[@1, @(_nAne), @(PI0_TP_HIDDEN)];
        NSArray<NSNumber*>* gpuViewShape = @[@1, @(_nGpu), @(PI0_TP_HIDDEN)];
        NSArray<NSNumber*>* viewStrides  = @[@(PI0_TP_SEQ_LEN * PI0_TP_HIDDEN),
                                             @(PI0_TP_HIDDEN), @1];
        void* base = _xMem[s];
        NSError* verr = nil;
        _xAneViews[s] = [[MLMultiArray alloc] initWithDataPointer:base
                                                            shape:aneViewShape
                                                         dataType:MLMultiArrayDataTypeFloat16
                                                          strides:viewStrides
                                                      deallocator:nil
                                                            error:&verr];
        if (!_xAneViews[s]) { if (error) *error = verr; return NO; }
        void* gpuBase = (char*)base + _nAne * PI0_TP_HIDDEN * sizeof(__fp16);
        _xGpuViews[s] = [[MLMultiArray alloc] initWithDataPointer:gpuBase
                                                            shape:gpuViewShape
                                                         dataType:MLMultiArrayDataTypeFloat16
                                                          strides:viewStrides
                                                      deallocator:nil
                                                            error:&verr];
        if (!_xGpuViews[s]) { if (error) *error = verr; return NO; }

        for (NSUInteger l = 0; l < _nLayer; ++l) {
            MLMultiArray* kA = allocKV(kShape, error); if (!kA) return NO;
            MLMultiArray* vA = allocKV(kShape, error); if (!vA) return NO;
            _kSlots[s][l] = kA;
            _vSlots[s][l] = vA;
            _kTensors[s][l] = [[Pi0Tensor alloc] initWithMLMultiArray:kA];
            _vTensors[s][l] = [[Pi0Tensor alloc] initWithMLMultiArray:vA];
        }
    }

    // Transient attn_out + h (shared across layers; pre writes, mlp shards
    // read, then pre of next layer overwrites — dispatch_group_wait guards it).
    _attnOutBuf = allocMallocedFp16(xNElem, xShape, xStrides, &_attnOutMem, error);
    if (!_attnOutBuf) return NO;
    _hBuf = allocMallocedFp16(xNElem, xShape, xStrides, &_hMem, error);
    if (!_hBuf) return NO;

    // Preallocate options.
    for (int s = 0; s < 2; ++s) {
        for (NSUInteger l = 0; l < _nLayer; ++l) {
            MLPredictionOptions* pO = [[MLPredictionOptions alloc] init];
            pO.outputBackings = @{
                @"attn_out": _attnOutBuf,
                @"h":        _hBuf,
                @"k":        _kSlots[s][l],
                @"v":        _vSlots[s][l],
            };
            _preOpts[s][l] = pO;

            MLPredictionOptions* aO = [[MLPredictionOptions alloc] init];
            aO.outputBackings = @{ @"y_ane": _xAneViews[s] };
            _mlpAneOpts[s][l] = aO;

            MLPredictionOptions* gO = [[MLPredictionOptions alloc] init];
            gO.outputBackings = @{ @"y_gpu": _xGpuViews[s] };
            _mlpGpuOpts[s][l] = gO;
        }
    }
    return YES;
}

- (Pi0LPrefixKVResult*)runWithInput:(Pi0Tensor*)input error:(NSError**)error {
    if (![self preloadWithError:error]) return nil;

    NSUInteger kvSlot = _callCount % 2;
    _callCount += 1;

    MLMultiArray* currentInput = input.array;

    for (NSUInteger i = 0; i < _nLayer; ++i) {
        NSUInteger xWriteSlot = i % 2;

        // --- Stage 1: pre[i] on ANE (sync on caller thread; models[i] is
        //     thread-affine to MLModel internals). pre writes into the
        //     transient attn_out/h buffers and into the call-scoped K/V
        //     ring slot.
        MLDictionaryFeatureProvider* preProv =
            [[MLDictionaryFeatureProvider alloc]
                initWithDictionary:@{@"x": currentInput} error:error];
        if (!preProv) return nil;
        id<MLFeatureProvider> preRes = [_preModels[i]
            predictionFromFeatures:preProv
                           options:_preOpts[kvSlot][i]
                             error:error];
        if (!preRes) return nil;

        // --- Stage 2: parallel mlp_ane (ANE) ‖ mlp_gpu (GPU). Outputs
        //     route into strided views of xSlots[xWriteSlot], assembling
        //     x_{i+1} in place.
        MLDictionaryFeatureProvider* mlpProv =
            [[MLDictionaryFeatureProvider alloc]
                initWithDictionary:@{@"attn_out": _attnOutBuf, @"h": _hBuf}
                             error:error];
        if (!mlpProv) return nil;

        // mlp_gpu runs async on _gpuQueue. mlp_ane runs sync on the caller
        // thread (already ANE-affine). Single semaphore wait at end keeps
        // the per-layer overhead to one async + one wait instead of two
        // async + one group_wait, cutting ~2 context-switches per layer.
        __block BOOL gpuOk = NO;
        __block NSError* gpuErr = nil;
        MLModel* gpuModel = _mlpGpuModels[i];
        MLPredictionOptions* gpuOpts = _mlpGpuOpts[xWriteSlot][i];
        dispatch_semaphore_t gpuDone = dispatch_semaphore_create(0);
        dispatch_async(_gpuQueue, ^{
            NSError* e = nil;
            id<MLFeatureProvider> r = [gpuModel predictionFromFeatures:mlpProv
                                                               options:gpuOpts
                                                                 error:&e];
            gpuOk = (r != nil);
            gpuErr = e;
            dispatch_semaphore_signal(gpuDone);
        });

        NSError* aneErr = nil;
        id<MLFeatureProvider> aneR = [_mlpAneModels[i]
            predictionFromFeatures:mlpProv
                           options:_mlpAneOpts[xWriteSlot][i]
                             error:&aneErr];
        if (!aneR) {
            dispatch_semaphore_wait(gpuDone, DISPATCH_TIME_FOREVER);
            if (error) *error = aneErr;
            return nil;
        }

        dispatch_semaphore_wait(gpuDone, DISPATCH_TIME_FOREVER);
        if (!gpuOk) { if (error) *error = gpuErr; return nil; }

        currentInput = _xSlots[xWriteSlot];
    }

    NSUInteger finalSlot = (_nLayer == 0) ? 0 : ((_nLayer - 1) % 2);

    NSMutableArray<Pi0Tensor*>* ks = [NSMutableArray arrayWithCapacity:_nLayer];
    NSMutableArray<Pi0Tensor*>* vs = [NSMutableArray arrayWithCapacity:_nLayer];
    for (NSUInteger i = 0; i < _nLayer; ++i) {
        [ks addObject:_kTensors[kvSlot][i]];
        [vs addObject:_vTensors[kvSlot][i]];
    }

    Pi0LPrefixKVResult* res = [[Pi0LPrefixKVResult alloc] init];
    res.y = _xTensors[finalSlot];
    res.k = ks;
    res.v = vs;
    return res;
}

@end
