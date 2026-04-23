// main.m — ObjC CLI. Compute goes through the Pi0* components (one per
// stage, three backends each). Stats go through the C bench lib.
// No C++.

#import <Foundation/Foundation.h>

#import "Pi0Types.h"
#import "Pi0Tensor.h"
#import "Pi0VEncoder.h"
#import "Pi0LPrefixKV.h"
#import "Pi0LPrefixTP.h"
#import "Pi0AExpert.h"
#import "Pi0VerifyPlan.h"

#include "bench.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static const char* VERSION = "0.0.2-objc-c";

static void usage(void) {
    fputs(
        "usage:\n"
        "  pi0_cli hello\n"
        "  pi0_cli v   <models> <image.bin>  <out-prefix>   [--engine ane|gpu|cpu] [--warmup N] [--iters N] [--bench-json P]\n"
        "  pi0_cli l   <models> <prefix.bin> <out-prefix>   [--engine ane|gpu|cpu] [--warmup N] [--iters N] [--bench-json P]\n"
        "  pi0_cli l-tp <models> <prefix.bin> <out-prefix>  [--n-ane N=191] [--warmup N] [--iters N] [--bench-json P]\n"
        "                                                    # token-parallel L: pre+mlp_ane on ANE, mlp_gpu on GPU\n"
        "  pi0_cli ae  <models> <prefix.bin> <state.bin> <noise.bin> <out-prefix>\n"
        "                                                    [--engine ane|gpu|cpu] [--warmup N] [--iters N] [--bench-json P]\n"
        "  pi0_cli pipeline <models> <image.bin> <prefix.bin> <state.bin> <noise.bin> <out-dir>\n"
        "                                                    [--v-engine E] [--l-engine E] [--ae-engine E] [--iters N]\n"
        "                                                    # concurrent-engine schedule: V ‖ L ‖ AE across frames\n"
        "  pi0_cli verify-plan <models> <stage> [--engine ane|gpu|cpu]\n"
        "                                                    # MLComputePlan op-device tally for a stage's mlpackages (L11)\n"
        "  pi0_cli run <models>\n"
        "                                                    # residency mode: load V/L/AE weights once, read line-JSON\n"
        "                                                    # requests on stdin, emit one line-JSON response per request.\n"
        "                                                    # See scripts/run_driver.py for the client side.\n",
        stderr);
}

// Parse --flag value out of (argc, argv) starting at i. Returns new i.
static int parse_common_flag(int argc, char** argv, int i,
                             const char** engine, const char** vEng,
                             const char** lEng, const char** aeEng,
                             int* warmup, int* iters, const char** benchJson)
{
    const char* f = argv[i];
    if (i + 1 >= argc) { fprintf(stderr, "flag %s needs value\n", f); exit(64); }
    const char* v = argv[i + 1];
    if      (engine   && strcmp(f, "--engine")   == 0) *engine   = v;
    else if (vEng     && strcmp(f, "--v-engine") == 0) *vEng     = v;
    else if (lEng     && strcmp(f, "--l-engine") == 0) *lEng     = v;
    else if (aeEng    && strcmp(f, "--ae-engine")== 0) *aeEng    = v;
    else if (warmup   && strcmp(f, "--warmup")   == 0) *warmup   = atoi(v);
    else if (iters    && strcmp(f, "--iters")    == 0) *iters    = atoi(v);
    else if (benchJson&& strcmp(f, "--bench-json") == 0) *benchJson = v;
    else { fprintf(stderr, "unknown flag: %s\n", f); exit(64); }
    return i + 2;
}

static Pi0Engine engine_from_c(const char* s) {
    Pi0Engine e;
    if (!Pi0EngineFromName([NSString stringWithUTF8String:s], &e)) {
        fprintf(stderr, "unknown engine: %s (expected ane|gpu|cpu)\n", s);
        exit(64);
    }
    return e;
}

static void die(NSError* err, const char* where) {
    fprintf(stderr, "ERROR @ %s: %s\n", where, err.localizedDescription.UTF8String);
    exit(1);
}

// ---- subcommands ----

static int cmd_hello(void) {
    printf("pi0_cli %s — ObjC core + C bench lib\n", VERSION);
    return 0;
}

// Bench one V run with the given engine; save to "<out-prefix>_<engine>.bin".
static void bench_v(Pi0VEncoder* v, Pi0Tensor* img, Pi0Engine e,
                    int warmup, int iters, const char* outPrefix,
                    const char* benchJson)
{
    NSError* err = nil;
    for (int i = 0; i < warmup; ++i)
        if (![v runWithImage:img engine:e error:&err]) die(err, "V warmup");

    double* ts = (double*)calloc((size_t)iters, sizeof(double));
    Pi0Tensor* last = nil;
    for (int i = 0; i < iters; ++i) {
        double s = bench_ms_now();
        last = [v runWithImage:img engine:e error:&err];
        if (!last) die(err, "V run");
        ts[i] = bench_ms_now() - s;
    }
    bench_stats_t st = bench_compute(ts, (size_t)iters);
    char label[32];
    snprintf(label, sizeof(label), "v.%s", Pi0EngineName(e).UTF8String);
    bench_print(label, &st);

    char outPath[1024];
    snprintf(outPath, sizeof(outPath), "%s_%s.bin", outPrefix, Pi0EngineName(e).UTF8String);
    if (last && ![last writeToFile:@(outPath) error:&err]) die(err, "V save");
    bench_write_json(benchJson, "v", Pi0EngineName(e).UTF8String, &st);
    free(ts);
}

static void bench_l(Pi0LPrefixKV* l, Pi0Tensor* input, Pi0Engine e,
                    int warmup, int iters, const char* outPrefix,
                    const char* benchJson)
{
    NSError* err = nil;
    for (int i = 0; i < warmup; ++i)
        if (![l runWithInput:input engine:e error:&err]) die(err, "L warmup");

    double* ts = (double*)calloc((size_t)iters, sizeof(double));
    Pi0Tensor* last = nil;
    for (int i = 0; i < iters; ++i) {
        double s = bench_ms_now();
        Pi0LPrefixKVResult* r = [l runWithInput:input engine:e error:&err];
        if (!r) die(err, "L run");
        last = r.y;
        ts[i] = bench_ms_now() - s;
    }
    bench_stats_t st = bench_compute(ts, (size_t)iters);
    char label[32];
    snprintf(label, sizeof(label), "l.%s", Pi0EngineName(e).UTF8String);
    bench_print(label, &st);

    char outPath[1024];
    snprintf(outPath, sizeof(outPath), "%s_%s.bin", outPrefix, Pi0EngineName(e).UTF8String);
    if (last && ![last writeToFile:@(outPath) error:&err]) die(err, "L save");
    bench_write_json(benchJson, "l", Pi0EngineName(e).UTF8String, &st);
    free(ts);
}

static void bench_ae(Pi0AExpert* ae, NSArray<Pi0Tensor*>* k, NSArray<Pi0Tensor*>* v,
                     Pi0Tensor* state, Pi0Tensor* noise, Pi0Engine e,
                     int warmup, int iters, const char* outPrefix,
                     const char* benchJson)
{
    NSError* err = nil;
    for (int i = 0; i < warmup; ++i)
        if (![ae runWithPrefixK:k prefixV:v state:state noise:noise engine:e error:&err])
            die(err, "AE warmup");

    double* ts = (double*)calloc((size_t)iters, sizeof(double));
    Pi0Tensor* last = nil;
    for (int i = 0; i < iters; ++i) {
        double s = bench_ms_now();
        last = [ae runWithPrefixK:k prefixV:v state:state noise:noise engine:e error:&err];
        if (!last) die(err, "AE run");
        ts[i] = bench_ms_now() - s;
    }
    bench_stats_t st = bench_compute(ts, (size_t)iters);
    char label[32];
    snprintf(label, sizeof(label), "ae.%s", Pi0EngineName(e).UTF8String);
    bench_print(label, &st);

    char outPath[1024];
    snprintf(outPath, sizeof(outPath), "%s_%s.bin", outPrefix, Pi0EngineName(e).UTF8String);
    if (last && ![last writeToFile:@(outPath) error:&err]) die(err, "AE save");
    bench_write_json(benchJson, "ae", Pi0EngineName(e).UTF8String, &st);
    free(ts);
}

static int cmd_v(int argc, char** argv) {
    if (argc < 5) { usage(); return 64; }
    NSString* models = @(argv[2]);
    NSString* imgPath = @(argv[3]);
    const char* outPrefix = argv[4];

    const char* engine = "ane";
    int warmup = 3, iters = 10;
    const char* benchJson = NULL;
    for (int i = 5; i < argc; )
        i = parse_common_flag(argc, argv, i, &engine, NULL, NULL, NULL,
                              &warmup, &iters, &benchJson);

    Pi0Engine e = engine_from_c(engine);
    NSError* err = nil;
    double t0 = bench_ms_now();
    Pi0VEncoder* v = [[Pi0VEncoder alloc] initWithModelsDir:models error:&err];
    if (!v || ![v preloadEngine:e error:&err]) die(err, "V load");
    printf("[v] preload %s in %.0f ms\n", Pi0EngineName(e).UTF8String, bench_ms_now() - t0);

    Pi0Tensor* img = [Pi0Tensor tensorFromFile:imgPath rank:4 error:&err];
    if (!img) die(err, "V load image");
    bench_v(v, img, e, warmup, iters, outPrefix, benchJson);
    return 0;
}

static int cmd_l(int argc, char** argv) {
    if (argc < 5) { usage(); return 64; }
    NSString* models = @(argv[2]);
    NSString* inPath = @(argv[3]);
    const char* outPrefix = argv[4];

    const char* engine = "ane";
    int warmup = 3, iters = 10;
    const char* benchJson = NULL;
    for (int i = 5; i < argc; )
        i = parse_common_flag(argc, argv, i, &engine, NULL, NULL, NULL,
                              &warmup, &iters, &benchJson);

    Pi0Engine e = engine_from_c(engine);
    NSError* err = nil;
    double t0 = bench_ms_now();
    Pi0LPrefixKV* l = [[Pi0LPrefixKV alloc] initWithModelsDir:models nLayer:18 error:&err];
    if (!l || ![l preloadEngine:e error:&err]) die(err, "L load");
    printf("[l] preload %s in %.0f ms\n", Pi0EngineName(e).UTF8String, bench_ms_now() - t0);

    Pi0Tensor* tin = [Pi0Tensor tensorFromFile:inPath rank:3 error:&err];
    if (!tin) die(err, "L load input");
    bench_l(l, tin, e, warmup, iters, outPrefix, benchJson);
    return 0;
}

static void bench_l_tp(Pi0LPrefixTP* l, Pi0Tensor* input,
                       int warmup, int iters, const char* outPrefix,
                       const char* benchJson)
{
    NSError* err = nil;
    for (int i = 0; i < warmup; ++i)
        if (![l runWithInput:input error:&err]) die(err, "L-TP warmup");

    double* ts = (double*)calloc((size_t)iters, sizeof(double));
    Pi0Tensor* last = nil;
    for (int i = 0; i < iters; ++i) {
        double s = bench_ms_now();
        Pi0LPrefixKVResult* r = [l runWithInput:input error:&err];
        if (!r) die(err, "L-TP run");
        last = r.y;
        ts[i] = bench_ms_now() - s;
    }
    bench_stats_t st = bench_compute(ts, (size_t)iters);
    bench_print("l.tp", &st);

    char outPath[1024];
    snprintf(outPath, sizeof(outPath), "%s_tp.bin", outPrefix);
    if (last && ![last writeToFile:@(outPath) error:&err]) die(err, "L-TP save");
    bench_write_json(benchJson, "l", "tp", &st);
    free(ts);
}

static int cmd_l_tp(int argc, char** argv) {
    if (argc < 5) { usage(); return 64; }
    NSString* models = @(argv[2]);
    NSString* inPath = @(argv[3]);
    const char* outPrefix = argv[4];

    int nAne = 191;
    int warmup = 3, iters = 10;
    const char* benchJson = NULL;
    for (int i = 5; i < argc; ) {
        const char* f = argv[i];
        if (i + 1 >= argc) { fprintf(stderr, "flag %s needs value\n", f); return 64; }
        const char* v = argv[i + 1];
        if      (strcmp(f, "--n-ane")     == 0) nAne      = atoi(v);
        else if (strcmp(f, "--warmup")    == 0) warmup    = atoi(v);
        else if (strcmp(f, "--iters")     == 0) iters     = atoi(v);
        else if (strcmp(f, "--bench-json")== 0) benchJson = v;
        else { fprintf(stderr, "unknown flag: %s\n", f); return 64; }
        i += 2;
    }

    NSError* err = nil;
    double t0 = bench_ms_now();
    Pi0LPrefixTP* l = [[Pi0LPrefixTP alloc] initWithModelsDir:models
                                                      nLayer:18
                                                        nAne:(NSUInteger)nAne
                                                       error:&err];
    if (!l || ![l preloadWithError:&err]) die(err, "L-TP load");
    printf("[l-tp] nAne=%d nGpu=%lu; preload in %.0f ms\n",
           nAne, (unsigned long)l.nGpu, bench_ms_now() - t0);

    Pi0Tensor* tin = [Pi0Tensor tensorFromFile:inPath rank:3 error:&err];
    if (!tin) die(err, "L-TP load input");
    bench_l_tp(l, tin, warmup, iters, outPrefix, benchJson);
    return 0;
}

static int cmd_ae(int argc, char** argv) {
    if (argc < 7) { usage(); return 64; }
    NSString* models = @(argv[2]);
    NSString* prefixPath = @(argv[3]);
    NSString* statePath = @(argv[4]);
    NSString* noisePath = @(argv[5]);
    const char* outPrefix = argv[6];

    const char* engine = "ane";
    int warmup = 3, iters = 10;
    const char* benchJson = NULL;
    for (int i = 7; i < argc; )
        i = parse_common_flag(argc, argv, i, &engine, NULL, NULL, NULL,
                              &warmup, &iters, &benchJson);

    Pi0Engine e = engine_from_c(engine);
    NSError* err = nil;
    double t0 = bench_ms_now();
    Pi0LPrefixKV* lkv = [[Pi0LPrefixKV alloc] initWithModelsDir:models nLayer:18 error:&err];
    if (!lkv || ![lkv preloadEngine:Pi0EngineANE error:&err]) die(err, "L load");
    Pi0AExpert* ae = [[Pi0AExpert alloc] initWithModelsDir:models nLayer:18 error:&err];
    if (!ae || ![ae preloadEngine:e error:&err]) die(err, "AE load");
    printf("[ae] preload L(ane) + AE(%s) in %.0f ms\n",
           Pi0EngineName(e).UTF8String, bench_ms_now() - t0);

    Pi0Tensor* pIn   = [Pi0Tensor tensorFromFile:prefixPath rank:3 error:&err]; if (!pIn)   die(err, "load prefix");
    Pi0Tensor* state = [Pi0Tensor tensorFromFile:statePath  rank:2 error:&err]; if (!state) die(err, "load state");
    Pi0Tensor* noise = [Pi0Tensor tensorFromFile:noisePath  rank:3 error:&err]; if (!noise) die(err, "load noise");

    Pi0LPrefixKVResult* lout = [lkv runWithInput:pIn engine:Pi0EngineANE error:&err];
    if (!lout) die(err, "L for AE");
    printf("[ae] K/V cached (18 layers)\n");

    bench_ae(ae, lout.k, lout.v, state, noise, e, warmup, iters, outPrefix, benchJson);
    return 0;
}

// pipeline: concurrent-engine streaming — each stage on its chosen engine,
// stages 1 frame apart in pipeline: V_{n+1} starts once V_n is consumed by L_n.
// We measure wall time of a full V→L→AE cycle with V_{n+1} overlapped.
static int cmd_pipeline(int argc, char** argv) {
    if (argc < 8) { usage(); return 64; }
    NSString* models = @(argv[2]);
    NSString* imgPath = @(argv[3]);
    NSString* prefixPath = @(argv[4]);
    NSString* statePath = @(argv[5]);
    NSString* noisePath = @(argv[6]);
    const char* outDir = argv[7];

    const char* vEng = "gpu";
    const char* lEng = "ane";
    const char* aeEng = "cpu";
    int iters = 10, warmup = 3;
    int lTpNAne = 191;
    const char* schedule = "parallel";  // or "chained"
    BOOL skipAE = NO;
    const char* iterLogPath = NULL;  // optional per-iter timeline JSONL
    BOOL asyncVStagger = NO;         // async mode: V_t starts at L_{t-1}_start + L_dur - V_dur
                                     // so V_t finishes exactly as L_{t-1} ends → L stays back-to-back
    BOOL asyncAEAnchor = NO;         // async AE-priority: V_t at AE_{t-1}_start + AE - V - L
                                     // so V_t + L_t complete just as AE_{t-1} ends → AE stays back-to-back
    double lDurOverrideMs = -1.0;    // if >=0, use this for stagger L_dur (instead of standalone warmup p50)
    double vDurOverrideMs = -1.0;    // if >=0, use this for stagger V_dur
    double aeDurOverrideMs = -1.0;   // AE anchor only: AE_dur estimate (required if --async-ae-anchor set
                                     // and prior AE standalone p50 is not representative)
    double targetSlackMs = 0.0;      // AE anchor closed-loop: target slack = AE_{t-1}.end − L_t.end.
                                     // 0 = minimize cycle (AE back-to-back); >0 = leave clean AE tail
                                     // (trades cycle += slack for potentially lower AE_conc via reduced
                                     // bandwidth contention during AE's last N ms)
                                     // and V time-slices into L's tail on the shared engine.
    int asyncAEStepTrigger = -99;    // event-driven stagger. Sentinels:
                                     //   -99 = disabled (use existing time-based controller)
                                     //   -1  = fire signal at AE_t.start (equivalent to closed-loop
                                     //         at offset=0; V_{t+1} races AE_t from the start)
                                     //   0..9 = fire after Euler step K completes
                                     // Intended for evaluating event-driven vs time-based stagger.
    for (int i = 8; i < argc; ) {
        const char* f = argv[i];
        if (strcmp(f, "--l-tp-n-ane") == 0) {
            if (i + 1 >= argc) { fprintf(stderr, "flag %s needs value\n", f); return 64; }
            lTpNAne = atoi(argv[i + 1]);
            i += 2;
        } else if (strcmp(f, "--schedule") == 0) {
            if (i + 1 >= argc) { fprintf(stderr, "flag %s needs value\n", f); return 64; }
            schedule = argv[i + 1];
            i += 2;
        } else if (strcmp(f, "--skip-ae") == 0) {
            skipAE = YES;
            i += 1;
        } else if (strcmp(f, "--iter-log") == 0) {
            if (i + 1 >= argc) { fprintf(stderr, "flag %s needs value\n", f); return 64; }
            iterLogPath = argv[i + 1];
            i += 2;
        } else if (strcmp(f, "--async-v-stagger") == 0) {
            asyncVStagger = YES;
            i += 1;
        } else if (strcmp(f, "--async-stagger-l-ms") == 0) {
            if (i + 1 >= argc) { fprintf(stderr, "flag %s needs value\n", f); return 64; }
            lDurOverrideMs = atof(argv[i + 1]);
            i += 2;
        } else if (strcmp(f, "--async-stagger-v-ms") == 0) {
            if (i + 1 >= argc) { fprintf(stderr, "flag %s needs value\n", f); return 64; }
            vDurOverrideMs = atof(argv[i + 1]);
            i += 2;
        } else if (strcmp(f, "--async-ae-anchor") == 0) {
            asyncAEAnchor = YES;
            i += 1;
        } else if (strcmp(f, "--async-stagger-ae-ms") == 0) {
            if (i + 1 >= argc) { fprintf(stderr, "flag %s needs value\n", f); return 64; }
            aeDurOverrideMs = atof(argv[i + 1]);
            i += 2;
        } else if (strcmp(f, "--async-target-slack-ms") == 0) {
            if (i + 1 >= argc) { fprintf(stderr, "flag %s needs value\n", f); return 64; }
            targetSlackMs = atof(argv[i + 1]);
            i += 2;
        } else if (strcmp(f, "--async-ae-step-trigger") == 0) {
            if (i + 1 >= argc) { fprintf(stderr, "flag %s needs value\n", f); return 64; }
            asyncAEStepTrigger = atoi(argv[i + 1]);
            i += 2;
        } else {
            i = parse_common_flag(argc, argv, i, NULL, &vEng, &lEng, &aeEng,
                                  &warmup, &iters, NULL);
        }
    }
    // schedule modes:
    //   parallel    : 3 queues, V ‖ L ‖ AE per iter, dispatch_group_wait barrier per iter.
    //   chained     : 2 queues, (V→L) on qVL ‖ AE on qAE, barrier per iter.
    //   vae_chained : 2 queues, (V→AE) on qVAE ‖ L on qL, barrier per iter.
    //   async       : 3 queues, NO per-iter barrier — V_{n+1}/L_{n+1}/AE_{n+1} can start
    //                 as soon as their queue completes the prior iter's same-stage work.
    //                 AE_n waits on lDone[n-1] (KV from L_{n-1}). Per-engine duty cycle
    //                 governs throughput: amortized cycle = max(ANE_busy, GPU_busy, CPU_busy).
    BOOL chained    = (strcmp(schedule, "chained")     == 0);
    BOOL vaeChained = (strcmp(schedule, "vae_chained") == 0);
    BOOL asyncMode  = (strcmp(schedule, "async")       == 0);

    Pi0Engine Ev = engine_from_c(vEng);
    BOOL lIsTP = (strcmp(lEng, "tp") == 0);
    Pi0Engine El = lIsTP ? Pi0EngineANE : engine_from_c(lEng);
    Pi0Engine Ea = engine_from_c(aeEng);
    printf("[pipeline] V=%s  L=%s  AE=%s\n", vEng, lEng, aeEng);

    NSError* err = nil;
    double t0 = bench_ms_now();
    Pi0VEncoder*  v   = [[Pi0VEncoder  alloc] initWithModelsDir:models error:&err]; if (!v)  die(err, "V init");
    Pi0LPrefixKV* lkv = nil;
    Pi0LPrefixTP* ltp = nil;
    if (lIsTP) {
        ltp = [[Pi0LPrefixTP alloc] initWithModelsDir:models nLayer:18
                                                 nAne:(NSUInteger)lTpNAne
                                                error:&err];
        if (!ltp) die(err, "L-TP init");
        printf("[pipeline] TP split: nAne=%d nGpu=%d\n", lTpNAne, 304 - lTpNAne);
    } else {
        lkv = [[Pi0LPrefixKV alloc] initWithModelsDir:models nLayer:18 error:&err];
        if (!lkv) die(err, "L init");
    }
    Pi0AExpert*   ae  = [[Pi0AExpert   alloc] initWithModelsDir:models nLayer:18 error:&err]; if (!ae) die(err, "AE init");

    if (![v   preloadEngine:Ev error:&err]) die(err, "V preload");
    if (lIsTP) {
        if (![ltp preloadWithError:&err]) die(err, "L-TP preload");
    } else {
        if (![lkv preloadEngine:El error:&err]) die(err, "L preload");
    }
    if (![ae  preloadEngine:Ea error:&err]) die(err, "AE preload");
    printf("[pipeline] preloaded in %.0f ms\n", bench_ms_now() - t0);

    Pi0LPrefixKVResult* (^runL)(Pi0Tensor*, NSError**) = ^(Pi0Tensor* in, NSError** e) {
        return lIsTP ? [ltp runWithInput:in error:e]
                     : [lkv runWithInput:in engine:El error:e];
    };

    Pi0Tensor* img   = [Pi0Tensor tensorFromFile:imgPath    rank:4 error:&err]; if (!img)   die(err, "load image");
    Pi0Tensor* pIn   = [Pi0Tensor tensorFromFile:prefixPath rank:3 error:&err]; if (!pIn)   die(err, "load prefix");
    Pi0Tensor* state = [Pi0Tensor tensorFromFile:statePath  rank:2 error:&err]; if (!state) die(err, "load state");
    Pi0Tensor* noise = [Pi0Tensor tensorFromFile:noisePath  rank:3 error:&err]; if (!noise) die(err, "load noise");

    // Cache K/V once on the L-engine.
    Pi0LPrefixKVResult* lout = runL(pIn, &err);
    if (!lout) die(err, "L initial");

    // Sequential timing first (serial baseline).
    double* tsV  = calloc((size_t)iters, sizeof(double));
    double* tsL  = calloc((size_t)iters, sizeof(double));
    double* tsAE = calloc((size_t)iters, sizeof(double));
    double* tsSeq = calloc((size_t)iters, sizeof(double));

    for (int i = 0; i < warmup; ++i) {
        if (![v   runWithImage:img engine:Ev error:&err]) die(err, "warm V");
        if (!runL(pIn, &err)) die(err, "warm L");
        if (![ae  runWithPrefixK:lout.k prefixV:lout.v state:state noise:noise
                          engine:Ea error:&err]) die(err, "warm AE");
    }

    for (int i = 0; i < iters; ++i) {
        double s0 = bench_ms_now();
        if (![v runWithImage:img engine:Ev error:&err]) die(err, "V");
        double s1 = bench_ms_now();
        Pi0LPrefixKVResult* lo = runL(pIn, &err);
        if (!lo) die(err, "L");
        double s2 = bench_ms_now();
        if (![ae runWithPrefixK:lo.k prefixV:lo.v state:state noise:noise engine:Ea error:&err])
            die(err, "AE");
        double s3 = bench_ms_now();
        tsV[i]   = s1 - s0;
        tsL[i]   = s2 - s1;
        tsAE[i]  = s3 - s2;
        tsSeq[i] = s3 - s0;
    }
    bench_stats_t sV  = bench_compute(tsV,  (size_t)iters);
    bench_stats_t sL  = bench_compute(tsL,  (size_t)iters);
    bench_stats_t sAE = bench_compute(tsAE, (size_t)iters);
    bench_stats_t sSeq = bench_compute(tsSeq, (size_t)iters);
    bench_print("pipeline.v",  &sV);
    bench_print("pipeline.l",  &sL);
    bench_print("pipeline.ae", &sAE);
    bench_print("pipeline.seq_total", &sSeq);

    // Concurrent-engine schedule. Frame n produces actions from (img_n, pIn, state, noise).
    // Two modes:
    //   parallel: V ‖ L ‖ AE each on its own queue (classic 3-way concurrent).
    //   chained:  V;L on one queue (sequential, avoids engine contention from
    //             parallel ANE calls) ‖ AE on its own queue.
    //             Cycle = max(V+L, AE).
    double* tsCycle = calloc((size_t)iters, sizeof(double));
    // USER_INTERACTIVE QoS biases the dispatch queue's worker thread onto
    // P-cores with minimal scheduler interference — relevant for AE-CPU which
    // is CPU-compute-bound and sensitive to GCD thread-pool pressure from
    // concurrent CoreML runtime threads serving V/L on ANE or GPU.
    dispatch_queue_attr_t qosIA =
        dispatch_queue_attr_make_with_qos_class(DISPATCH_QUEUE_SERIAL,
                                                QOS_CLASS_USER_INTERACTIVE, 0);
    dispatch_queue_t qV   = dispatch_queue_create("pi0.pipeline.v",   qosIA);
    dispatch_queue_t qL   = dispatch_queue_create("pi0.pipeline.l",   qosIA);
    dispatch_queue_t qVL  = dispatch_queue_create("pi0.pipeline.vl",  qosIA);
    dispatch_queue_t qAE  = dispatch_queue_create("pi0.pipeline.ae",  qosIA);
    dispatch_queue_t qVAE = dispatch_queue_create("pi0.pipeline.vae", qosIA);

    printf("[pipeline] schedule=%s\n",
           chained ? "chained" : (vaeChained ? "vae_chained" : (asyncMode ? "async" : "parallel")));

    // Also track the actual wall-time of each stage inside the concurrent
    // loop so the gap between `cycle` and `max(V,L,AE)` is legible.
    double* tsVIn = calloc((size_t)iters, sizeof(double));
    double* tsLIn = calloc((size_t)iters, sizeof(double));
    double* tsAeIn = calloc((size_t)iters, sizeof(double));
    // Per-iter absolute wall-clock starts/ends so we can correlate with an
    // external asmonitor JSONL stream and produce a Gantt chart.
    double* tsIterStartWall = calloc((size_t)iters, sizeof(double));
    double* tsVStartRel  = calloc((size_t)iters, sizeof(double));
    double* tsVEndRel    = calloc((size_t)iters, sizeof(double));
    double* tsLStartRel  = calloc((size_t)iters, sizeof(double));
    double* tsLEndRel    = calloc((size_t)iters, sizeof(double));
    double* tsAeStartRel = calloc((size_t)iters, sizeof(double));
    double* tsAeEndRel   = calloc((size_t)iters, sizeof(double));

    // Prime with a 'previous frame' K/V so AE has work the first iter.
    Pi0LPrefixKVResult* prevKV = lout;

    if (asyncMode) {
        // Async pipeline — submit all iters up front, no per-iter barrier.
        // Each engine queue (qV/qL/qAE) is serial: V_{n+1} starts as soon as
        // V_n finishes; same for L and AE. AE_n waits on lDone[n-1] for KV
        // (AE_0 uses initial `lout`).
        //
        // Per-stage standalone times govern duty cycle:
        //   ANE busy/iter = V_ANE + (L's ANE-shard if TP, else L_ANE)
        //   GPU busy/iter = (L's GPU-shard if TP, else L_GPU if applicable)
        //   CPU busy/iter = AE
        // Steady-state amortized cycle = max over engines of duty per iter,
        // bounded by per-engine memory bandwidth contention.

        // ARC-managed C array of KV slots: kvSlots[t] = L_t's output. AE_t reads it.
        __strong Pi0LPrefixKVResult** kvSlots =
            (__strong Pi0LPrefixKVResult**)calloc(iters, sizeof(Pi0LPrefixKVResult*));

        // Strict within-frame dependency chain:  V_t → L_t → AE_t.
        // - L_t waits on vDone[t] (V_t done) before starting.
        // - AE_t waits on lDone[t] (L_t done) before starting.
        // qV / qL / qAE are serial → blocks of the same engine run in iter order.
        // The intra-frame deps + cross-iter queue pipelining give:
        //   ANE busy/iter = V + L_ANE_shard;  GPU busy/iter = L_GPU_shard;
        //   CPU busy/iter = AE;  ceiling = max of these.
        NSMutableArray* vDone = [NSMutableArray arrayWithCapacity:iters];
        NSMutableArray* lDone = [NSMutableArray arrayWithCapacity:iters];
        NSMutableArray* lStarted = [NSMutableArray arrayWithCapacity:iters];
        NSMutableArray* aeStarted = [NSMutableArray arrayWithCapacity:iters];
        // aeStepDone[t]: fired from inside AE_t's Euler loop after step
        // asyncAEStepTrigger completes. V_{t+1} waits on it when the flag is set.
        NSMutableArray* aeStepDone = [NSMutableArray arrayWithCapacity:iters];
        for (int i = 0; i < iters; ++i) {
            [vDone addObject:dispatch_semaphore_create(0)];
            [lDone addObject:dispatch_semaphore_create(0)];
            [lStarted addObject:dispatch_semaphore_create(0)];
            [aeStarted addObject:dispatch_semaphore_create(0)];
            [aeStepDone addObject:dispatch_semaphore_create(0)];
        }
        double* lStartArr = (double*)calloc(iters, sizeof(double));
        double* aeStartArr = (double*)calloc(iters, sizeof(double));
        // Estimates from the sequential warmup phase (single-engine standalone).
        // Override with measured concurrent p50 via --async-stagger-{l,v,ae}-ms when you
        // have a prior async run's [concurrent.{l,v,ae}] to feed back.
        double lDurEst = lDurOverrideMs >= 0 ? lDurOverrideMs : sL.p50;
        double vDurEst = vDurOverrideMs >= 0 ? vDurOverrideMs : sV.p50;
        double aeDurEst = aeDurOverrideMs >= 0 ? aeDurOverrideMs : sAE.p50;
        if (asyncVStagger && asyncAEAnchor) {
            fprintf(stderr, "error: --async-v-stagger and --async-ae-anchor are mutually exclusive\n");
            return 64;
        }
        BOOL asyncAEStep = (asyncAEStepTrigger != -99);
        if (asyncAEStep && (asyncVStagger || asyncAEAnchor)) {
            fprintf(stderr, "error: --async-ae-step-trigger is mutually exclusive with --async-v-stagger and --async-ae-anchor\n");
            return 64;
        }
        if (asyncAEStep) {
            if (asyncAEStepTrigger == -1) {
                printf("[async-stagger] AE-step event (K=-1): V_{t+1} fires at AE_t.start (pre-loop signal)\n");
            } else {
                printf("[async-stagger] AE-step event: V_{t+1} waits on aeStepDone[t] after AE_t Euler step %d of 10\n",
                       asyncAEStepTrigger);
            }
        }
        if (asyncVStagger) {
            printf("[async-stagger] L-anchor: V_dur~%.1f%s, L_dur~%.1f%s → V_t fires at L_{t-1}_start + %.1f ms\n",
                   vDurEst, vDurOverrideMs >= 0 ? " (override)" : "",
                   lDurEst, lDurOverrideMs >= 0 ? " (override)" : "",
                   lDurEst - vDurEst);
        }
        // Closed-loop AE-anchor state: offset starts from standalone estimate, then
        // adapts each iter based on observed slack = AE_{t-2}.end - L_{t-1}.end.
        // slack > 0: L ended early (AE bottleneck) → can delay V more → offset += α·slack
        // slack < 0: L ended late (V+L bottleneck) → fire V earlier → offset += α·slack
        // Converges to offset* where L_t.end ≈ AE_{t-1}.end.
        // Seed offset targets slack = target_slack: L_t.end arrives target_slack ms
        // before AE_{t-1}.end. Cycle = AE_dur + max(0, -observed_slack) ≈ AE_dur when
        // controller converges and target_slack provides safety margin.
        __block double currentAeOffset = aeDurEst - vDurEst - lDurEst - targetSlackMs;
        if (currentAeOffset < 0) currentAeOffset = 0;
        const double offsetAlpha = 0.5;
        if (asyncAEAnchor) {
            printf("[async-stagger] AE-anchor closed-loop: seed offset %.1f ms (AE~%.1f%s - V~%.1f - L~%.1f - slack_target~%.1f), α=%.2f\n",
                   currentAeOffset,
                   aeDurEst, aeDurOverrideMs >= 0 ? " override" : "",
                   vDurEst, lDurEst, targetSlackMs,
                   offsetAlpha);
            if (aeDurEst - vDurEst - lDurEst - targetSlackMs < 0) {
                printf("[async-stagger] note: seed AE_dur < V+L+slack_target → offset clamped to 0, controller will adapt as AE_conc measures come in\n");
            }
        }

        double t_start = bench_ms_now();

        for (int i = 0; i < iters; ++i) {
            const int idx = i;
            dispatch_async(qV, ^{
                if (asyncVStagger && idx > 0) {
                    dispatch_semaphore_wait((dispatch_semaphore_t)lStarted[idx - 1], DISPATCH_TIME_FOREVER);
                    double prevLStart = lStartArr[idx - 1];
                    double vTarget = prevLStart + lDurEst - vDurEst;
                    double now = bench_ms_now() - t_start;
                    double sleepMs = vTarget - now;
                    if (sleepMs > 0) usleep((useconds_t)(sleepMs * 1000.0));
                } else if (asyncAEAnchor && idx > 0) {
                    // AE-priority stagger: V_t fires at AE_{t-1}_start + currentAeOffset
                    // so V+L completes just as AE_{t-1} ends → AE stays back-to-back.
                    // currentAeOffset is updated by the closed-loop controller on each iter ≥ 2
                    // from observed slack = aeEnd[idx-2] - lEnd[idx-1].
                    dispatch_semaphore_wait((dispatch_semaphore_t)aeStarted[idx - 1], DISPATCH_TIME_FOREVER);
                    if (idx >= 2) {
                        // Both AE_{idx-2} and L_{idx-1} completed before AE_{idx-1} could start
                        // (AE queue serial + within-frame L_t→AE_t dep), so their end times
                        // are populated. Update offset using last observed slack error.
                        double slack = tsAeEndRel[idx - 2] - tsLEndRel[idx - 1];
                        double error = slack - targetSlackMs;
                        currentAeOffset += offsetAlpha * error;
                        if (currentAeOffset < 0) currentAeOffset = 0;
                    }
                    double prevAeStart = aeStartArr[idx - 1];
                    double vTarget = prevAeStart + currentAeOffset;
                    double now = bench_ms_now() - t_start;
                    double sleepMs = vTarget - now;
                    if (sleepMs > 0) usleep((useconds_t)(sleepMs * 1000.0));
                } else if (asyncAEStep && idx > 0) {
                    // Event-driven stagger: V_t blocks on the semaphore that AE_{t-1}
                    // signals after its configured Euler step. No wall-clock estimate
                    // needed; the phase-fraction offset self-calibrates to AE's actual
                    // wall time under thermal drift.
                    dispatch_semaphore_wait((dispatch_semaphore_t)aeStepDone[idx - 1],
                                             DISPATCH_TIME_FOREVER);
                }
                NSError* e = nil;
                tsVStartRel[idx] = bench_ms_now() - t_start;
                Pi0Tensor* r = [v runWithImage:img engine:Ev error:&e];
                tsVEndRel[idx] = bench_ms_now() - t_start;
                (void)r;
                dispatch_semaphore_signal((dispatch_semaphore_t)vDone[idx]);
                if (e) fprintf(stderr, "async V[%d] err: %s\n", idx, e.localizedDescription.UTF8String);
            });
            dispatch_async(qL, ^{
                // Strict within-frame dep: L_t needs V_t.
                dispatch_semaphore_wait((dispatch_semaphore_t)vDone[idx], DISPATCH_TIME_FOREVER);
                NSError* e = nil;
                tsLStartRel[idx] = bench_ms_now() - t_start;
                lStartArr[idx] = tsLStartRel[idx];
                dispatch_semaphore_signal((dispatch_semaphore_t)lStarted[idx]);
                Pi0LPrefixKVResult* kv = runL(pIn, &e);
                kvSlots[idx] = kv;
                tsLEndRel[idx] = bench_ms_now() - t_start;
                dispatch_semaphore_signal((dispatch_semaphore_t)lDone[idx]);
                if (e) fprintf(stderr, "async L[%d] err: %s\n", idx, e.localizedDescription.UTF8String);
            });
            if (!skipAE) {
                dispatch_async(qAE, ^{
                    // Strict within-frame dep: AE_t needs L_t (current frame's KV).
                    dispatch_semaphore_wait((dispatch_semaphore_t)lDone[idx], DISPATCH_TIME_FOREVER);
                    Pi0LPrefixKVResult* useKV = kvSlots[idx];
                    if (!useKV) useKV = lout;  // defensive
                    NSError* e = nil;
                    tsAeStartRel[idx] = bench_ms_now() - t_start;
                    aeStartArr[idx] = tsAeStartRel[idx];
                    dispatch_semaphore_signal((dispatch_semaphore_t)aeStarted[idx]);
                    // aeStepDone[idx] is signaled from inside AE's Euler loop
                    // after step asyncAEStepTrigger completes; it's picked up
                    // by V_{idx+1}'s dispatch. When the flag is off, the
                    // semaphore is left unsignaled (no waiter blocks on it).
                    Pi0Tensor* a = [ae runWithPrefixK:useKV.k prefixV:useKV.v
                                                state:state noise:noise engine:Ea
                                          triggerStep:asyncAEStepTrigger
                                          triggerSema:asyncAEStep ? (dispatch_semaphore_t)aeStepDone[idx] : nil
                                                error:&e];
                    tsAeEndRel[idx] = bench_ms_now() - t_start;
                    (void)a;
                    if (e) fprintf(stderr, "async AE[%d] err: %s\n", idx, e.localizedDescription.UTF8String);
                });
            } else {
                // skipAE: still need to signal aeStarted + aeStepDone so V doesn't
                // deadlock when --async-ae-anchor / --async-ae-step-trigger is set
                // on a skipAE run. Signal both immediately after lDone.
                dispatch_async(qAE, ^{
                    dispatch_semaphore_wait((dispatch_semaphore_t)lDone[idx], DISPATCH_TIME_FOREVER);
                    aeStartArr[idx] = bench_ms_now() - t_start;
                    dispatch_semaphore_signal((dispatch_semaphore_t)aeStarted[idx]);
                    dispatch_semaphore_signal((dispatch_semaphore_t)aeStepDone[idx]);
                });
            }
        }

        // Drain queues.
        dispatch_sync(qV,  ^{});
        dispatch_sync(qL,  ^{});
        if (!skipAE) dispatch_sync(qAE, ^{});

        double total_ms = bench_ms_now() - t_start;
        // Zero out __strong slots so ARC releases each held KV result, then free.
        for (int i = 0; i < iters; ++i) kvSlots[i] = nil;
        free(kvSlots);
        free(lStartArr);
        free(aeStartArr);
        // vDone, lDone, lStarted, aeStarted (NSMutableArray) are ARC-managed.

        // Populate iter-log compatible fields. Per-iter "cycle" = AE end delta.
        // tsIterStartWall: store a single anchored wall time, then record
        // each iter's V_start absolute relative to first V.
        struct timespec wall_anchor;
        clock_gettime(CLOCK_REALTIME, &wall_anchor);
        double wall_anchor_s = (double)wall_anchor.tv_sec + (double)wall_anchor.tv_nsec / 1e9
                              - total_ms / 1000.0;
        for (int i = 0; i < iters; ++i) {
            tsIterStartWall[i] = wall_anchor_s + tsVStartRel[i] / 1000.0;
            tsVIn[i]  = tsVEndRel[i]  - tsVStartRel[i];
            tsLIn[i]  = tsLEndRel[i]  - tsLStartRel[i];
            tsAeIn[i] = tsAeEndRel[i] - tsAeStartRel[i];
            tsCycle[i] = (i == 0) ? tsAeEndRel[0]
                                  : (tsAeEndRel[i] - tsAeEndRel[i - 1]);
        }

        printf("[async] %d iters in %.1f ms — amortized cycle = %.2f ms / %.2f Hz\n",
               iters, total_ms, total_ms / iters, 1000.0 * iters / total_ms);
        printf("[async] per-iter throughput cycle (AE end deltas): p50 will reflect steady state\n");
    } else for (int i = 0; i < iters; ++i) {
        double s0 = bench_ms_now();
        struct timespec wall_now;
        clock_gettime(CLOCK_REALTIME, &wall_now);
        tsIterStartWall[i] = (double)wall_now.tv_sec + (double)wall_now.tv_nsec / 1e9;
        dispatch_group_t g = dispatch_group_create();

        __block Pi0Tensor* nextV = nil;
        __block Pi0LPrefixKVResult* nextKV = nil;
        __block Pi0Tensor* actions = nil;
        __block NSError* vErr = nil; __block NSError* lErr = nil; __block NSError* aErr = nil;
        __block double vIn = 0, lIn = 0, aeIn = 0;
        __block double vStartRel = 0, vEndRel = 0;
        __block double lStartRel = 0, lEndRel = 0;
        __block double aStartRel = 0, aEndRel = 0;

        if (chained) {
            dispatch_group_async(g, qVL, ^{
                double va = bench_ms_now();
                nextV = [v runWithImage:img engine:Ev error:&vErr];
                double vb = bench_ms_now();
                nextKV = runL(pIn, &lErr);
                double lb = bench_ms_now();
                vIn = vb - va;
                lIn = lb - vb;
                vStartRel = va - s0;  vEndRel = vb - s0;
                lStartRel = vb - s0;  lEndRel = lb - s0;
            });
            if (!skipAE) {
                dispatch_group_async(g, qAE, ^{
                    double aa = bench_ms_now();
                    actions = [ae runWithPrefixK:prevKV.k prefixV:prevKV.v
                                           state:state noise:noise engine:Ea error:&aErr];
                    double ab = bench_ms_now();
                    aeIn = ab - aa;
                    aStartRel = aa - s0; aEndRel = ab - s0;
                });
            }
        } else if (vaeChained) {
            // 2-thread: V→AE serial on qVAE; L on qL.
            // Best when V+AE < L, e.g. V-ANE (36) + AE-CPU (255) = 291 < L-TP (~280).
            dispatch_group_async(g, qVAE, ^{
                double va = bench_ms_now();
                nextV = [v runWithImage:img engine:Ev error:&vErr];
                double vb = bench_ms_now();
                vIn = vb - va;
                vStartRel = va - s0; vEndRel = vb - s0;
                if (skipAE) return;
                double aa = bench_ms_now();
                actions = [ae runWithPrefixK:prevKV.k prefixV:prevKV.v
                                       state:state noise:noise engine:Ea error:&aErr];
                double ab = bench_ms_now();
                aeIn = ab - aa;
                aStartRel = aa - s0; aEndRel = ab - s0;
            });
            dispatch_group_async(g, qL, ^{
                double la = bench_ms_now();
                nextKV = runL(pIn, &lErr);
                double lb = bench_ms_now();
                lIn = lb - la;
                lStartRel = la - s0; lEndRel = lb - s0;
            });
        } else {
            dispatch_group_async(g, qV, ^{
                double va = bench_ms_now();
                nextV = [v runWithImage:img engine:Ev error:&vErr];
                double vb = bench_ms_now();
                vIn = vb - va;
                vStartRel = va - s0; vEndRel = vb - s0;
            });
            dispatch_group_async(g, qL, ^{
                double la = bench_ms_now();
                nextKV = runL(pIn, &lErr);
                double lb = bench_ms_now();
                lIn = lb - la;
                lStartRel = la - s0; lEndRel = lb - s0;
            });
            if (!skipAE) {
                dispatch_group_async(g, qAE, ^{
                    double aa = bench_ms_now();
                    actions = [ae runWithPrefixK:prevKV.k prefixV:prevKV.v
                                           state:state noise:noise engine:Ea error:&aErr];
                    double ab = bench_ms_now();
                    aeIn = ab - aa;
                    aStartRel = aa - s0; aEndRel = ab - s0;
                });
            }
        }
        dispatch_group_wait(g, DISPATCH_TIME_FOREVER);

        if (vErr) die(vErr, "pipeline V");
        if (lErr) die(lErr, "pipeline L");
        if (aErr) die(aErr, "pipeline AE");

        (void)nextV;  // keep ARC reference
        prevKV = nextKV;
        tsCycle[i] = bench_ms_now() - s0;
        tsVIn[i] = vIn; tsLIn[i] = lIn; tsAeIn[i] = aeIn;
        tsVStartRel[i]  = vStartRel;  tsVEndRel[i]  = vEndRel;
        tsLStartRel[i]  = lStartRel;  tsLEndRel[i]  = lEndRel;
        tsAeStartRel[i] = aStartRel;  tsAeEndRel[i] = aEndRel;
    }

    if (iterLogPath) {
        FILE* lf = fopen(iterLogPath, "w");
        if (lf) {
            for (int i = 0; i < iters; ++i) {
                fprintf(lf,
                    "{\"iter\":%d,\"wall_start\":%.6f,\"cycle_ms\":%.4f,"
                    "\"v_start_ms\":%.4f,\"v_end_ms\":%.4f,"
                    "\"l_start_ms\":%.4f,\"l_end_ms\":%.4f,"
                    "\"ae_start_ms\":%.4f,\"ae_end_ms\":%.4f}\n",
                    i, tsIterStartWall[i], tsCycle[i],
                    tsVStartRel[i],  tsVEndRel[i],
                    tsLStartRel[i],  tsLEndRel[i],
                    tsAeStartRel[i], tsAeEndRel[i]);
            }
            fclose(lf);
            printf("[pipeline] iter log written: %s\n", iterLogPath);
        } else {
            fprintf(stderr, "warning: could not open %s for write\n", iterLogPath);
        }
    }
    free(tsIterStartWall);
    free(tsVStartRel);  free(tsVEndRel);
    free(tsLStartRel);  free(tsLEndRel);
    free(tsAeStartRel); free(tsAeEndRel);
    bench_stats_t sVIn  = bench_compute(tsVIn,  (size_t)iters);
    bench_stats_t sLIn  = bench_compute(tsLIn,  (size_t)iters);
    bench_stats_t sAeIn = bench_compute(tsAeIn, (size_t)iters);
    bench_print("concurrent.v",  &sVIn);
    bench_print("concurrent.l",  &sLIn);
    bench_print("concurrent.ae", &sAeIn);
    free(tsVIn); free(tsLIn); free(tsAeIn);
    bench_stats_t sCy = bench_compute(tsCycle, (size_t)iters);
    bench_print("pipeline.concurrent_cycle", &sCy);
    // Steady-state cycle: drop pipeline-fill iters. Async mode's first ~3 iters
    // are fill (AE_0's "cycle" is absolute end time, not a delta); parallel's
    // first iter has cold caches. Skip 5 iters when we have >= 15 samples.
    int skipIters = (iters >= 15) ? 5 : 0;
    bench_stats_t sCySS = bench_compute(tsCycle + skipIters, (size_t)(iters - skipIters));
    bench_print("pipeline.steady_state_cycle", &sCySS);
    printf("[pipeline] theoretical steady-state ceiling = max(V,L,AE) = %.1f ms  (Hz=%.2f)\n",
           fmax(fmax(sV.p50, sL.p50), sAE.p50),
           1000.0 / fmax(fmax(sV.p50, sL.p50), sAE.p50));
    printf("[pipeline] measured concurrent p50           = %.1f ms  (Hz=%.2f)\n",
           sCy.p50, 1000.0 / sCy.p50);
    printf("[pipeline] steady-state p50 (skip %d warmup) = %.1f ms  (Hz=%.2f)\n",
           skipIters, sCySS.p50, 1000.0 / sCySS.p50);

    // Write JSON summary.
    char path[1024];
    snprintf(path, sizeof(path), "%s/pipeline_%s-%s-%s.json", outDir, vEng, lEng, aeEng);
    FILE* f = fopen(path, "w");
    if (f) {
        fprintf(f,
                "{\n"
                "  \"v_engine\": \"%s\", \"l_engine\": \"%s\", \"ae_engine\": \"%s\",\n"
                "  \"v_p50\": %.4f, \"l_p50\": %.4f, \"ae_p50\": %.4f,\n"
                "  \"seq_total_p50\": %.4f,\n"
                "  \"concurrent_cycle_p50\": %.4f,\n"
                "  \"steady_state_cycle_p50\": %.4f,\n"
                "  \"ceiling_p50\": %.4f,\n"
                "  \"n\": %zu, \"skip_iters\": %d\n"
                "}\n",
                vEng, lEng, aeEng,
                sV.p50, sL.p50, sAE.p50,
                sSeq.p50, sCy.p50, sCySS.p50,
                fmax(fmax(sV.p50, sL.p50), sAE.p50),
                sCy.n, skipIters);
        fclose(f);
    }

    free(tsV); free(tsL); free(tsAE); free(tsSeq); free(tsCycle);
    return 0;
}

// verify-plan: MLComputePlan op-device tally for one stage's mlpackages.
// Probes macOS 26.3 Finding 6 — silent rerouting away from the requested
// compute unit. Gate: 100 % of L ops on ANE under --engine ane.
static int cmd_verify_plan(int argc, char** argv) {
    if (argc < 4) { usage(); return 64; }
    NSString* models = @(argv[2]);
    NSString* stage  = @(argv[3]);

    const char* engine = "ane";
    for (int i = 4; i < argc; )
        i = parse_common_flag(argc, argv, i, &engine, NULL, NULL, NULL,
                              NULL, NULL, NULL);

    Pi0Engine e = engine_from_c(engine);
    NSError* err = nil;
    BOOL ok = Pi0VerifyPlanForStage(models, stage, e, &err);
    if (err) die(err, "verify-plan");
    return ok ? 0 : 2;
}

// ---- residency mode (cmd_run) --------------------------------------------
//
// Reads one JSON object per line from stdin, emits one JSON response per line
// on stdout. Loads V/L/AE component objects once; engine-specific MLModel
// instances are preloaded lazily (first request per engine pays the compile-
// cache + e5rt specialization cost; subsequent requests reuse the resident
// MLModel). Keeps the 30 s-per-invocation preload tax at one invocation per
// session instead of one per subcommand call.
//
// Request shape:
//   {"op":"v",   "engine":"gpu", "image":"...", "warmup":3, "iters":10, "out":"/tmp/v"}
//   {"op":"l",   "engine":"ane", "input":"...",  "warmup":3, "iters":10, "out":"/tmp/l"}
//   {"op":"ae",  "engine":"cpu", "prefix":"...", "state":"...", "noise":"...",
//                "warmup":3, "iters":10, "out":"/tmp/ae"}
//   {"op":"pipeline", "v_engine":"gpu", "l_engine":"ane", "ae_engine":"cpu",
//                     "image":"...", "prefix":"...", "state":"...", "noise":"...",
//                     "warmup":3, "iters":10, "out":"/tmp/pipe"}
//   {"op":"ping"} -> {"op":"pong"}
//   {"op":"bye"}  -> exit 0
//
// Response shape: stats (p50/min/max/mean/n) plus input echo, optional "out_file".
// Error shape:    {"error":"<desc>", "op":"<op>"}.

static void emit_json(NSDictionary* d) {
    NSError* err = nil;
    NSData* js = [NSJSONSerialization dataWithJSONObject:d options:0 error:&err];
    if (!js) {
        fputs("{\"error\":\"json encode failed\"}\n", stdout);
    } else {
        fwrite(js.bytes, 1, js.length, stdout);
        fputc('\n', stdout);
    }
    fflush(stdout);
}

static void fill_stats(NSMutableDictionary* d, const bench_stats_t* s) {
    d[@"p50"]  = @(s->p50);
    d[@"min"]  = @(s->mn);
    d[@"max"]  = @(s->mx);
    d[@"mean"] = @(s->mean);
    d[@"n"]    = @((unsigned long long)s->n);
}

// Resolve a request int with a default.
static int req_int(NSDictionary* req, NSString* key, int fallback) {
    id v = req[key];
    return [v respondsToSelector:@selector(intValue)] ? [v intValue] : fallback;
}

static NSString* req_str(NSDictionary* req, NSString* key) {
    id v = req[key];
    return [v isKindOfClass:NSString.class] ? (NSString*)v : nil;
}

static BOOL resolve_engine(NSDictionary* req, NSString* key, Pi0Engine* out,
                           NSMutableDictionary* errResp)
{
    NSString* s = req_str(req, key);
    if (!s) { errResp[@"error"] = [NSString stringWithFormat:@"missing %@", key]; return NO; }
    if (!Pi0EngineFromName(s, out)) {
        errResp[@"error"] = [NSString stringWithFormat:@"bad %@: %@", key, s];
        return NO;
    }
    return YES;
}

static void handle_run_v(Pi0VEncoder* v, NSDictionary* req) {
    NSMutableDictionary* resp = [NSMutableDictionary dictionary];
    resp[@"op"] = @"v";
    Pi0Engine e;
    if (!resolve_engine(req, @"engine", &e, resp)) { emit_json(resp); return; }
    resp[@"engine"] = Pi0EngineName(e);

    NSString* imgPath = req_str(req, @"image");
    if (!imgPath) { resp[@"error"] = @"missing image"; emit_json(resp); return; }
    int warmup = req_int(req, @"warmup", 3);
    int iters  = req_int(req, @"iters",  10);
    NSString* outPrefix = req_str(req, @"out");

    NSError* err = nil;
    if (![v preloadEngine:e error:&err]) {
        resp[@"error"] = err.localizedDescription ?: @"preload failed"; emit_json(resp); return;
    }
    Pi0Tensor* img = [Pi0Tensor tensorFromFile:imgPath rank:4 error:&err];
    if (!img) { resp[@"error"] = err.localizedDescription ?: @"image load failed"; emit_json(resp); return; }

    for (int i = 0; i < warmup; ++i) {
        if (![v runWithImage:img engine:e error:&err]) {
            resp[@"error"] = err.localizedDescription ?: @"V warmup failed"; emit_json(resp); return;
        }
    }
    double* ts = (double*)calloc((size_t)iters, sizeof(double));
    Pi0Tensor* last = nil;
    for (int i = 0; i < iters; ++i) {
        double s = bench_ms_now();
        last = [v runWithImage:img engine:e error:&err];
        if (!last) { resp[@"error"] = err.localizedDescription ?: @"V run failed";
                     free(ts); emit_json(resp); return; }
        ts[i] = bench_ms_now() - s;
    }
    bench_stats_t st = bench_compute(ts, (size_t)iters);
    free(ts);
    fill_stats(resp, &st);
    if (last && outPrefix) {
        NSString* full = [NSString stringWithFormat:@"%@_%@.bin", outPrefix, Pi0EngineName(e)];
        NSError* wErr = nil;
        if ([last writeToFile:full error:&wErr]) resp[@"out_file"] = full;
    }
    emit_json(resp);
}

static void handle_run_l(Pi0LPrefixKV* lkv, NSDictionary* req) {
    NSMutableDictionary* resp = [NSMutableDictionary dictionary];
    resp[@"op"] = @"l";
    Pi0Engine e;
    if (!resolve_engine(req, @"engine", &e, resp)) { emit_json(resp); return; }
    resp[@"engine"] = Pi0EngineName(e);

    NSString* inPath = req_str(req, @"input");
    if (!inPath) { resp[@"error"] = @"missing input"; emit_json(resp); return; }
    int warmup = req_int(req, @"warmup", 3);
    int iters  = req_int(req, @"iters",  10);
    NSString* outPrefix = req_str(req, @"out");

    NSError* err = nil;
    if (![lkv preloadEngine:e error:&err]) {
        resp[@"error"] = err.localizedDescription ?: @"preload failed"; emit_json(resp); return;
    }
    Pi0Tensor* tin = [Pi0Tensor tensorFromFile:inPath rank:3 error:&err];
    if (!tin) { resp[@"error"] = err.localizedDescription ?: @"input load failed"; emit_json(resp); return; }

    for (int i = 0; i < warmup; ++i) {
        if (![lkv runWithInput:tin engine:e error:&err]) {
            resp[@"error"] = err.localizedDescription ?: @"L warmup failed"; emit_json(resp); return;
        }
    }
    double* ts = (double*)calloc((size_t)iters, sizeof(double));
    Pi0LPrefixKVResult* last = nil;
    for (int i = 0; i < iters; ++i) {
        double s = bench_ms_now();
        last = [lkv runWithInput:tin engine:e error:&err];
        if (!last) { resp[@"error"] = err.localizedDescription ?: @"L run failed";
                     free(ts); emit_json(resp); return; }
        ts[i] = bench_ms_now() - s;
    }
    bench_stats_t st = bench_compute(ts, (size_t)iters);
    free(ts);
    fill_stats(resp, &st);
    if (last && outPrefix) {
        NSString* full = [NSString stringWithFormat:@"%@_%@.bin", outPrefix, Pi0EngineName(e)];
        NSError* wErr = nil;
        if ([last.y writeToFile:full error:&wErr]) resp[@"out_file"] = full;
    }
    emit_json(resp);
}

static void handle_run_ae(Pi0LPrefixKV* lkv, Pi0AExpert* ae, NSDictionary* req) {
    NSMutableDictionary* resp = [NSMutableDictionary dictionary];
    resp[@"op"] = @"ae";
    Pi0Engine e;
    if (!resolve_engine(req, @"engine", &e, resp)) { emit_json(resp); return; }
    resp[@"engine"] = Pi0EngineName(e);

    NSString* prefixPath = req_str(req, @"prefix");
    NSString* statePath  = req_str(req, @"state");
    NSString* noisePath  = req_str(req, @"noise");
    if (!prefixPath || !statePath || !noisePath) {
        resp[@"error"] = @"missing prefix/state/noise"; emit_json(resp); return;
    }
    int warmup = req_int(req, @"warmup", 3);
    int iters  = req_int(req, @"iters",  10);
    NSString* outPrefix = req_str(req, @"out");

    NSError* err = nil;
    if (![lkv preloadEngine:Pi0EngineANE error:&err]) {
        resp[@"error"] = err.localizedDescription ?: @"L preload failed"; emit_json(resp); return;
    }
    if (![ae preloadEngine:e error:&err]) {
        resp[@"error"] = err.localizedDescription ?: @"AE preload failed"; emit_json(resp); return;
    }

    Pi0Tensor* pIn   = [Pi0Tensor tensorFromFile:prefixPath rank:3 error:&err];
    if (!pIn)   { resp[@"error"] = err.localizedDescription ?: @"prefix load failed"; emit_json(resp); return; }
    Pi0Tensor* state = [Pi0Tensor tensorFromFile:statePath rank:2 error:&err];
    if (!state) { resp[@"error"] = err.localizedDescription ?: @"state load failed"; emit_json(resp); return; }
    Pi0Tensor* noise = [Pi0Tensor tensorFromFile:noisePath rank:3 error:&err];
    if (!noise) { resp[@"error"] = err.localizedDescription ?: @"noise load failed"; emit_json(resp); return; }

    Pi0LPrefixKVResult* lout = [lkv runWithInput:pIn engine:Pi0EngineANE error:&err];
    if (!lout) { resp[@"error"] = err.localizedDescription ?: @"L for AE failed"; emit_json(resp); return; }

    for (int i = 0; i < warmup; ++i) {
        if (![ae runWithPrefixK:lout.k prefixV:lout.v state:state noise:noise
                         engine:e error:&err]) {
            resp[@"error"] = err.localizedDescription ?: @"AE warmup failed"; emit_json(resp); return;
        }
    }
    double* ts = (double*)calloc((size_t)iters, sizeof(double));
    Pi0Tensor* last = nil;
    for (int i = 0; i < iters; ++i) {
        double s = bench_ms_now();
        last = [ae runWithPrefixK:lout.k prefixV:lout.v state:state noise:noise
                           engine:e error:&err];
        if (!last) { resp[@"error"] = err.localizedDescription ?: @"AE run failed";
                     free(ts); emit_json(resp); return; }
        ts[i] = bench_ms_now() - s;
    }
    bench_stats_t st = bench_compute(ts, (size_t)iters);
    free(ts);
    fill_stats(resp, &st);
    if (last && outPrefix) {
        NSString* full = [NSString stringWithFormat:@"%@_%@.bin", outPrefix, Pi0EngineName(e)];
        NSError* wErr = nil;
        if ([last writeToFile:full error:&wErr]) resp[@"out_file"] = full;
    }
    emit_json(resp);
}

static void handle_run_pipeline(Pi0VEncoder* v, Pi0LPrefixKV* lkv, Pi0AExpert* ae,
                                NSDictionary* req)
{
    NSMutableDictionary* resp = [NSMutableDictionary dictionary];
    resp[@"op"] = @"pipeline";
    Pi0Engine Ev, El, Ea;
    if (!resolve_engine(req, @"v_engine",  &Ev, resp)) { emit_json(resp); return; }
    if (!resolve_engine(req, @"l_engine",  &El, resp)) { emit_json(resp); return; }
    if (!resolve_engine(req, @"ae_engine", &Ea, resp)) { emit_json(resp); return; }
    resp[@"v_engine"]  = Pi0EngineName(Ev);
    resp[@"l_engine"]  = Pi0EngineName(El);
    resp[@"ae_engine"] = Pi0EngineName(Ea);

    NSString* imgPath    = req_str(req, @"image");
    NSString* prefixPath = req_str(req, @"prefix");
    NSString* statePath  = req_str(req, @"state");
    NSString* noisePath  = req_str(req, @"noise");
    if (!imgPath || !prefixPath || !statePath || !noisePath) {
        resp[@"error"] = @"missing image/prefix/state/noise"; emit_json(resp); return;
    }
    int warmup = req_int(req, @"warmup", 3);
    int iters  = req_int(req, @"iters",  10);

    NSError* err = nil;
    if (![v   preloadEngine:Ev error:&err]) { resp[@"error"] = err.localizedDescription ?: @"V preload failed"; emit_json(resp); return; }
    if (![lkv preloadEngine:El error:&err]) { resp[@"error"] = err.localizedDescription ?: @"L preload failed"; emit_json(resp); return; }
    if (![ae  preloadEngine:Ea error:&err]) { resp[@"error"] = err.localizedDescription ?: @"AE preload failed"; emit_json(resp); return; }

    Pi0Tensor* img   = [Pi0Tensor tensorFromFile:imgPath    rank:4 error:&err]; if (!img) { resp[@"error"] = err.localizedDescription; emit_json(resp); return; }
    Pi0Tensor* pIn   = [Pi0Tensor tensorFromFile:prefixPath rank:3 error:&err]; if (!pIn) { resp[@"error"] = err.localizedDescription; emit_json(resp); return; }
    Pi0Tensor* state = [Pi0Tensor tensorFromFile:statePath  rank:2 error:&err]; if (!state) { resp[@"error"] = err.localizedDescription; emit_json(resp); return; }
    Pi0Tensor* noise = [Pi0Tensor tensorFromFile:noisePath  rank:3 error:&err]; if (!noise) { resp[@"error"] = err.localizedDescription; emit_json(resp); return; }

    Pi0LPrefixKVResult* lout = [lkv runWithInput:pIn engine:El error:&err];
    if (!lout) { resp[@"error"] = err.localizedDescription ?: @"L initial failed"; emit_json(resp); return; }

    double* tsV  = calloc((size_t)iters, sizeof(double));
    double* tsL  = calloc((size_t)iters, sizeof(double));
    double* tsAE = calloc((size_t)iters, sizeof(double));
    double* tsSeq = calloc((size_t)iters, sizeof(double));
    double* tsCycle = calloc((size_t)iters, sizeof(double));

    __block BOOL failed = NO;
    __block NSString* failMsg = nil;
    void (^failWith)(NSString*) = ^(NSString* msg){ failed = YES; failMsg = msg ?: @"error"; };

    // Serial timing for breakdown.
    for (int i = 0; i < warmup && !failed; ++i) {
        if (![v   runWithImage:img engine:Ev error:&err]) { failWith(err.localizedDescription); break; }
        if (![lkv runWithInput:pIn engine:El error:&err]) { failWith(err.localizedDescription); break; }
        if (![ae  runWithPrefixK:lout.k prefixV:lout.v state:state noise:noise
                         engine:Ea error:&err]) { failWith(err.localizedDescription); break; }
    }
    for (int i = 0; i < iters && !failed; ++i) {
        double s0 = bench_ms_now();
        if (![v runWithImage:img engine:Ev error:&err]) { failWith(err.localizedDescription); break; }
        double s1 = bench_ms_now();
        Pi0LPrefixKVResult* lo = [lkv runWithInput:pIn engine:El error:&err];
        if (!lo) { failWith(err.localizedDescription); break; }
        double s2 = bench_ms_now();
        if (![ae runWithPrefixK:lo.k prefixV:lo.v state:state noise:noise engine:Ea error:&err]) {
            failWith(err.localizedDescription); break;
        }
        double s3 = bench_ms_now();
        tsV[i]   = s1 - s0;
        tsL[i]   = s2 - s1;
        tsAE[i]  = s3 - s2;
        tsSeq[i] = s3 - s0;
    }

    if (!failed) {
        bench_stats_t sV  = bench_compute(tsV,  (size_t)iters);
        bench_stats_t sL  = bench_compute(tsL,  (size_t)iters);
        bench_stats_t sAE = bench_compute(tsAE, (size_t)iters);
        bench_stats_t sSeq = bench_compute(tsSeq, (size_t)iters);

        dispatch_queue_t qV  = dispatch_queue_create("pi0.run.v",  DISPATCH_QUEUE_SERIAL);
        dispatch_queue_t qL  = dispatch_queue_create("pi0.run.l",  DISPATCH_QUEUE_SERIAL);
        dispatch_queue_t qAE = dispatch_queue_create("pi0.run.ae", DISPATCH_QUEUE_SERIAL);
        Pi0LPrefixKVResult* prevKV = lout;
        for (int i = 0; i < iters && !failed; ++i) {
            double s0 = bench_ms_now();
            dispatch_group_t g = dispatch_group_create();
            __block Pi0Tensor* nextV = nil;
            __block Pi0LPrefixKVResult* nextKV = nil;
            __block Pi0Tensor* actions = nil;
            __block NSError* vErr = nil; __block NSError* lErr = nil; __block NSError* aErr = nil;
            dispatch_group_async(g, qV, ^{ nextV = [v runWithImage:img engine:Ev error:&vErr]; });
            dispatch_group_async(g, qL, ^{ nextKV = [lkv runWithInput:pIn engine:El error:&lErr]; });
            dispatch_group_async(g, qAE, ^{
                actions = [ae runWithPrefixK:prevKV.k prefixV:prevKV.v
                                       state:state noise:noise engine:Ea error:&aErr];
            });
            dispatch_group_wait(g, DISPATCH_TIME_FOREVER);
            if (vErr) { failWith(vErr.localizedDescription); break; }
            if (lErr) { failWith(lErr.localizedDescription); break; }
            if (aErr) { failWith(aErr.localizedDescription); break; }
            (void)nextV; (void)actions;
            prevKV = nextKV;
            tsCycle[i] = bench_ms_now() - s0;
        }

        if (!failed) {
            bench_stats_t sCy = bench_compute(tsCycle, (size_t)iters);
            double ceiling = fmax(fmax(sV.p50, sL.p50), sAE.p50);
            resp[@"v_p50"]  = @(sV.p50);
            resp[@"l_p50"]  = @(sL.p50);
            resp[@"ae_p50"] = @(sAE.p50);
            resp[@"seq_total_p50"] = @(sSeq.p50);
            resp[@"concurrent_cycle_p50"] = @(sCy.p50);
            resp[@"ceiling_p50"] = @(ceiling);
            resp[@"hz"] = @(1000.0 / sCy.p50);
            resp[@"n"]  = @((unsigned long long)sCy.n);
        }
    }

    if (failed) resp[@"error"] = failMsg;
    emit_json(resp);
    free(tsV); free(tsL); free(tsAE); free(tsSeq); free(tsCycle);
}

static int cmd_run(int argc, char** argv) {
    if (argc < 3) { usage(); return 64; }
    NSString* models = @(argv[2]);

    NSError* err = nil;
    Pi0VEncoder*  v   = [[Pi0VEncoder  alloc] initWithModelsDir:models error:&err]; if (!v) die(err, "V init");
    Pi0LPrefixKV* lkv = [[Pi0LPrefixKV alloc] initWithModelsDir:models nLayer:18 error:&err]; if (!lkv) die(err, "L init");
    Pi0AExpert*   ae  = [[Pi0AExpert   alloc] initWithModelsDir:models nLayer:18 error:&err]; if (!ae) die(err, "AE init");

    // Write a banner line so the client knows we're ready without blocking on
    // the first request's preload. Goes to stderr to keep stdout reserved for
    // the line-JSON response channel.
    fputs("pi0_cli/run ready\n", stderr);
    fflush(stderr);

    char* line = NULL;
    size_t cap = 0;
    ssize_t n;
    while ((n = getline(&line, &cap, stdin)) > 0) {
        @autoreleasepool {
            // Strip trailing newline; skip blank lines.
            while (n > 0 && (line[n-1] == '\n' || line[n-1] == '\r')) line[--n] = '\0';
            if (n == 0) continue;

            NSError* pErr = nil;
            NSData* data = [NSData dataWithBytes:line length:(NSUInteger)n];
            id parsed = [NSJSONSerialization JSONObjectWithData:data options:0 error:&pErr];
            if (![parsed isKindOfClass:NSDictionary.class]) {
                emit_json(@{ @"error": pErr.localizedDescription ?: @"parse error" });
                continue;
            }
            NSDictionary* req = (NSDictionary*)parsed;
            NSString* op = req_str(req, @"op");
            if ([op isEqualToString:@"bye"]) { free(line); return 0; }
            if ([op isEqualToString:@"ping"]) { emit_json(@{ @"op": @"pong" }); continue; }
            if ([op isEqualToString:@"v"])        { handle_run_v(v, req);        continue; }
            if ([op isEqualToString:@"l"])        { handle_run_l(lkv, req);      continue; }
            if ([op isEqualToString:@"ae"])       { handle_run_ae(lkv, ae, req); continue; }
            if ([op isEqualToString:@"pipeline"]) { handle_run_pipeline(v, lkv, ae, req); continue; }
            emit_json(@{ @"error": [NSString stringWithFormat:@"unknown op: %@", op ?: @"(nil)"] });
        }
    }
    free(line);
    return 0;
}

int main(int argc, char** argv) {
    @autoreleasepool {
        if (argc < 2) { usage(); return 64; }
        const char* cmd = argv[1];
        if (strcmp(cmd, "hello")       == 0) return cmd_hello();
        if (strcmp(cmd, "v")           == 0) return cmd_v(argc, argv);
        if (strcmp(cmd, "l")           == 0) return cmd_l(argc, argv);
        if (strcmp(cmd, "l-tp")        == 0) return cmd_l_tp(argc, argv);
        if (strcmp(cmd, "ae")          == 0) return cmd_ae(argc, argv);
        if (strcmp(cmd, "pipeline")    == 0) return cmd_pipeline(argc, argv);
        if (strcmp(cmd, "verify-plan") == 0) return cmd_verify_plan(argc, argv);
        if (strcmp(cmd, "run")         == 0) return cmd_run(argc, argv);
        fprintf(stderr, "unknown subcommand: %s\n", cmd);
        usage();
        return 64;
    }
}
