// main.m — ObjC CLI. Compute goes through the Pi0* components (one per
// stage, three backends each). Stats go through the C bench lib.
// No C++.

#import <Foundation/Foundation.h>

#import "Pi0Types.h"
#import "Pi0Tensor.h"
#import "Pi0VEncoder.h"
#import "Pi0LPrefixKV.h"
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
        "  pi0_cli ae  <models> <prefix.bin> <state.bin> <noise.bin> <out-prefix>\n"
        "                                                    [--engine ane|gpu|cpu] [--warmup N] [--iters N] [--bench-json P]\n"
        "  pi0_cli pipeline <models> <image.bin> <prefix.bin> <state.bin> <noise.bin> <out-dir>\n"
        "                                                    [--v-engine E] [--l-engine E] [--ae-engine E] [--iters N]\n"
        "                                                    # concurrent-engine schedule: V ‖ L ‖ AE across frames\n"
        "  pi0_cli verify-plan <models> <stage> [--engine ane|gpu|cpu]\n"
        "                                                    # MLComputePlan op-device tally for a stage's mlpackages (L11)\n",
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
    for (int i = 8; i < argc; )
        i = parse_common_flag(argc, argv, i, NULL, &vEng, &lEng, &aeEng,
                              &warmup, &iters, NULL);

    Pi0Engine Ev = engine_from_c(vEng);
    Pi0Engine El = engine_from_c(lEng);
    Pi0Engine Ea = engine_from_c(aeEng);
    printf("[pipeline] V=%s  L=%s  AE=%s\n", vEng, lEng, aeEng);

    NSError* err = nil;
    double t0 = bench_ms_now();
    Pi0VEncoder*  v   = [[Pi0VEncoder  alloc] initWithModelsDir:models error:&err]; if (!v)  die(err, "V init");
    Pi0LPrefixKV* lkv = [[Pi0LPrefixKV alloc] initWithModelsDir:models nLayer:18 error:&err]; if (!lkv) die(err, "L init");
    Pi0AExpert*   ae  = [[Pi0AExpert   alloc] initWithModelsDir:models nLayer:18 error:&err]; if (!ae) die(err, "AE init");

    if (![v   preloadEngine:Ev error:&err]) die(err, "V preload");
    if (![lkv preloadEngine:El error:&err]) die(err, "L preload");
    if (![ae  preloadEngine:Ea error:&err]) die(err, "AE preload");
    printf("[pipeline] preloaded in %.0f ms\n", bench_ms_now() - t0);

    Pi0Tensor* img   = [Pi0Tensor tensorFromFile:imgPath    rank:4 error:&err]; if (!img)   die(err, "load image");
    Pi0Tensor* pIn   = [Pi0Tensor tensorFromFile:prefixPath rank:3 error:&err]; if (!pIn)   die(err, "load prefix");
    Pi0Tensor* state = [Pi0Tensor tensorFromFile:statePath  rank:2 error:&err]; if (!state) die(err, "load state");
    Pi0Tensor* noise = [Pi0Tensor tensorFromFile:noisePath  rank:3 error:&err]; if (!noise) die(err, "load noise");

    // Cache K/V once on the L-engine.
    Pi0LPrefixKVResult* lout = [lkv runWithInput:pIn engine:El error:&err];
    if (!lout) die(err, "L initial");

    // Sequential timing first (serial baseline).
    double* tsV  = calloc((size_t)iters, sizeof(double));
    double* tsL  = calloc((size_t)iters, sizeof(double));
    double* tsAE = calloc((size_t)iters, sizeof(double));
    double* tsSeq = calloc((size_t)iters, sizeof(double));

    for (int i = 0; i < warmup; ++i) {
        if (![v   runWithImage:img engine:Ev error:&err]) die(err, "warm V");
        if (![lkv runWithInput:pIn engine:El error:&err]) die(err, "warm L");
        if (![ae  runWithPrefixK:lout.k prefixV:lout.v state:state noise:noise
                          engine:Ea error:&err]) die(err, "warm AE");
    }

    for (int i = 0; i < iters; ++i) {
        double s0 = bench_ms_now();
        if (![v runWithImage:img engine:Ev error:&err]) die(err, "V");
        double s1 = bench_ms_now();
        Pi0LPrefixKVResult* lo = [lkv runWithInput:pIn engine:El error:&err];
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
    // We issue frame n's AE on Ea concurrent with frame (n+1)'s V on Ev and L on El.
    // Wall cycle time = max over engines of per-frame work (steady state).
    double* tsCycle = calloc((size_t)iters, sizeof(double));
    dispatch_queue_t qV  = dispatch_queue_create("pi0.pipeline.v",  DISPATCH_QUEUE_SERIAL);
    dispatch_queue_t qL  = dispatch_queue_create("pi0.pipeline.l",  DISPATCH_QUEUE_SERIAL);
    dispatch_queue_t qAE = dispatch_queue_create("pi0.pipeline.ae", DISPATCH_QUEUE_SERIAL);

    // Prime with a 'previous frame' K/V so AE has work the first iter.
    Pi0LPrefixKVResult* prevKV = lout;

    for (int i = 0; i < iters; ++i) {
        double s0 = bench_ms_now();
        dispatch_group_t g = dispatch_group_create();

        __block Pi0Tensor* nextV = nil;
        __block Pi0LPrefixKVResult* nextKV = nil;
        __block Pi0Tensor* actions = nil;
        __block NSError* vErr = nil; __block NSError* lErr = nil; __block NSError* aErr = nil;

        // Next-frame V on Ev.
        dispatch_group_async(g, qV, ^{
            nextV = [v runWithImage:img engine:Ev error:&vErr];
        });
        // Next-frame L on El. In real streaming it would wait for V_{n+1}
        // and then concat with text embs; for this measurement we reuse
        // the cached pIn (shape-identical), which gives the steady-state
        // engine load without blocking on V.
        dispatch_group_async(g, qL, ^{
            nextKV = [lkv runWithInput:pIn engine:El error:&lErr];
        });
        // Current-frame AE on Ea, using previous KV.
        dispatch_group_async(g, qAE, ^{
            actions = [ae runWithPrefixK:prevKV.k prefixV:prevKV.v
                                   state:state noise:noise engine:Ea error:&aErr];
        });
        dispatch_group_wait(g, DISPATCH_TIME_FOREVER);

        if (vErr) die(vErr, "pipeline V");
        if (lErr) die(lErr, "pipeline L");
        if (aErr) die(aErr, "pipeline AE");

        (void)nextV;  // keep ARC reference
        prevKV = nextKV;
        tsCycle[i] = bench_ms_now() - s0;
    }
    bench_stats_t sCy = bench_compute(tsCycle, (size_t)iters);
    bench_print("pipeline.concurrent_cycle", &sCy);
    printf("[pipeline] theoretical steady-state ceiling = max(V,L,AE) = %.1f ms  (Hz=%.2f)\n",
           fmax(fmax(sV.p50, sL.p50), sAE.p50),
           1000.0 / fmax(fmax(sV.p50, sL.p50), sAE.p50));
    printf("[pipeline] measured concurrent p50       = %.1f ms  (Hz=%.2f)\n",
           sCy.p50, 1000.0 / sCy.p50);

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
                "  \"ceiling_p50\": %.4f,\n"
                "  \"n\": %zu\n"
                "}\n",
                vEng, lEng, aeEng,
                sV.p50, sL.p50, sAE.p50,
                sSeq.p50, sCy.p50,
                fmax(fmax(sV.p50, sL.p50), sAE.p50),
                sCy.n);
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

int main(int argc, char** argv) {
    @autoreleasepool {
        if (argc < 2) { usage(); return 64; }
        const char* cmd = argv[1];
        if (strcmp(cmd, "hello")       == 0) return cmd_hello();
        if (strcmp(cmd, "v")           == 0) return cmd_v(argc, argv);
        if (strcmp(cmd, "l")           == 0) return cmd_l(argc, argv);
        if (strcmp(cmd, "ae")          == 0) return cmd_ae(argc, argv);
        if (strcmp(cmd, "pipeline")    == 0) return cmd_pipeline(argc, argv);
        if (strcmp(cmd, "verify-plan") == 0) return cmd_verify_plan(argc, argv);
        fprintf(stderr, "unknown subcommand: %s\n", cmd);
        usage();
        return 64;
    }
}
