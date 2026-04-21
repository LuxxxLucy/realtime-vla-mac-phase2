#import "Pi0VerifyPlan.h"

#import <CoreML/CoreML.h>
#import <CoreML/MLComputePlan.h>
#import <CoreML/MLComputePlanDeviceUsage.h>
#import <CoreML/MLModelStructure.h>
#import <CoreML/MLModelStructureProgram.h>
#import <CoreML/MLModelStructureProgramFunction.h>
#import <CoreML/MLModelStructureProgramBlock.h>
#import <CoreML/MLModelStructureProgramOperation.h>
#import <CoreML/MLNeuralEngineComputeDevice.h>
#import <CoreML/MLGPUComputeDevice.h>
#import <CoreML/MLCPUComputeDevice.h>

static NSString* device_key(id<MLComputeDeviceProtocol> d) {
    if ([d isKindOfClass:[MLNeuralEngineComputeDevice class]]) return @"ane";
    if ([d isKindOfClass:[MLGPUComputeDevice class]])          return @"gpu";
    if ([d isKindOfClass:[MLCPUComputeDevice class]])          return @"cpu";
    return @"other";
}

static void tally_add(Pi0VerifyPlanTally* t, NSString* key) {
    if      ([key isEqualToString:@"ane"]) t->ane++;
    else if ([key isEqualToString:@"gpu"]) t->gpu++;
    else if ([key isEqualToString:@"cpu"]) t->cpu++;
    else if ([key isEqualToString:@"nil"]) t->nilUsage++;
    else                                   t->other++;
    t->total++;
}

// Recursive walk over nested blocks (if/while) — most of our ops live in
// the top-level main function's block, but guard against the graph shape
// having nested control flow.
static void walk_ops(MLComputePlan* plan,
                     NSArray<MLModelStructureProgramOperation*>* ops,
                     Pi0VerifyPlanTally* tally)
{
    for (MLModelStructureProgramOperation* op in ops) {
        MLComputePlanDeviceUsage* u = [plan computeDeviceUsageForMLProgramOperation:op];
        if (u) {
            tally_add(tally, device_key(u.preferredComputeDevice));
        } else {
            // Const / shape / metadata ops carry no compute-device usage;
            // bin them separately so they do not count against the routing
            // check for compute-bearing ops.
            tally_add(tally, @"nil");
        }
        for (MLModelStructureProgramBlock* child in op.blocks) {
            walk_ops(plan, child.operations, tally);
        }
    }
}

BOOL Pi0VerifyPlanForPackage(NSString* packagePath,
                             MLComputeUnits cu,
                             Pi0VerifyPlanTally* tally,
                             NSError** error)
{
    memset(tally, 0, sizeof(*tally));

    NSURL* compiled = [MLModel compileModelAtURL:[NSURL fileURLWithPath:packagePath] error:error];
    if (!compiled) return NO;
    Pi0RegisterCompiledURLForCleanup(compiled);

    MLModelConfiguration* cfg = [[MLModelConfiguration alloc] init];
    cfg.computeUnits = cu;

    __block MLComputePlan* plan = nil;
    __block NSError* planErr = nil;
    dispatch_semaphore_t sem = dispatch_semaphore_create(0);
    [MLComputePlan loadContentsOfURL:compiled
                       configuration:cfg
                   completionHandler:^(MLComputePlan* _Nullable p, NSError* _Nullable e) {
        plan = p;
        planErr = e;
        dispatch_semaphore_signal(sem);
    }];
    dispatch_semaphore_wait(sem, DISPATCH_TIME_FOREVER);
    if (!plan) {
        if (error) *error = planErr ?: [NSError errorWithDomain:Pi0ErrorDomain code:110
            userInfo:@{NSLocalizedDescriptionKey: @"MLComputePlan load returned nil"}];
        return NO;
    }

    MLModelStructureProgram* program = plan.modelStructure.program;
    if (!program) {
        if (error) *error = [NSError errorWithDomain:Pi0ErrorDomain code:111
            userInfo:@{NSLocalizedDescriptionKey: @"model is not an ML Program"}];
        return NO;
    }
    MLModelStructureProgramFunction* fn = program.functions[@"main"];
    if (!fn) {
        // Fall back to any function present.
        for (NSString* name in program.functions) { fn = program.functions[name]; break; }
    }
    if (!fn) {
        if (error) *error = [NSError errorWithDomain:Pi0ErrorDomain code:112
            userInfo:@{NSLocalizedDescriptionKey: @"program has no functions"}];
        return NO;
    }
    walk_ops(plan, fn.block.operations, tally);
    return YES;
}

// Map MLComputeUnits → expected preferred device key for a clean-routing
// check. Returns nil when the expectation is mixed (e.g. ".all" can legally
// route to any device and we can't assert on a single target).
static NSString* expected_device_for(MLComputeUnits cu) {
    switch (cu) {
        case MLComputeUnitsCPUAndNeuralEngine: return @"ane";
        case MLComputeUnitsCPUAndGPU:          return @"gpu";
        case MLComputeUnitsCPUOnly:            return @"cpu";
        case MLComputeUnitsAll:                return nil;
        default:                               return nil;
    }
}

BOOL Pi0VerifyPlanForStage(NSString* modelsDir,
                           NSString* stage,
                           Pi0Engine engine,
                           NSError** error)
{
    NSFileManager* fm = [NSFileManager defaultManager];
    NSArray<NSString*>* entries = [fm contentsOfDirectoryAtPath:modelsDir error:error];
    if (!entries) return NO;

    NSString* prefix = nil;
    if      ([stage isEqualToString:@"v"])  prefix = @"v_";
    else if ([stage isEqualToString:@"l"])  prefix = @"l_kv_blk";
    else if ([stage isEqualToString:@"ae"]) prefix = @"ae_";
    else {
        if (error) *error = [NSError errorWithDomain:Pi0ErrorDomain code:113
            userInfo:@{NSLocalizedDescriptionKey:
                       [NSString stringWithFormat:@"unknown stage: %@", stage]}];
        return NO;
    }

    NSMutableArray<NSString*>* matches = [NSMutableArray array];
    for (NSString* name in entries) {
        if (![name hasSuffix:@".mlpackage"]) continue;
        if (![name hasPrefix:prefix]) continue;
        [matches addObject:name];
    }
    [matches sortUsingSelector:@selector(compare:)];
    if (matches.count == 0) {
        if (error) *error = [NSError errorWithDomain:Pi0ErrorDomain code:114
            userInfo:@{NSLocalizedDescriptionKey:
                       [NSString stringWithFormat:@"no mlpackages with prefix %@ in %@",
                        prefix, modelsDir]}];
        return NO;
    }

    MLComputeUnits cu = Pi0ComputeUnitsFor(engine);
    NSString* want = expected_device_for(cu);
    printf("stage=%s  compute-units=%s  want=%s  packages=%zu\n",
           stage.UTF8String, Pi0EngineName(engine).UTF8String,
           want ? want.UTF8String : "-", (size_t)matches.count);
    printf("%-36s  %6s %6s %6s %6s %6s %6s\n",
           "package", "total", "ane", "gpu", "cpu", "nil", "other");

    Pi0VerifyPlanTally total = {0};
    BOOL allGood = YES;
    for (NSString* name in matches) {
        NSString* path = [modelsDir stringByAppendingPathComponent:name];
        Pi0VerifyPlanTally t = {0};
        NSError* err = nil;
        if (!Pi0VerifyPlanForPackage(path, cu, &t, &err)) {
            printf("%-36s  ERROR: %s\n", name.UTF8String,
                   err.localizedDescription.UTF8String);
            allGood = NO;
            continue;
        }
        printf("%-36s  %6zu %6zu %6zu %6zu %6zu %6zu\n", name.UTF8String,
               (size_t)t.total, (size_t)t.ane, (size_t)t.gpu, (size_t)t.cpu,
               (size_t)t.nilUsage, (size_t)t.other);
        total.ane += t.ane; total.gpu += t.gpu; total.cpu += t.cpu;
        total.nilUsage += t.nilUsage; total.other += t.other; total.total += t.total;
        if (want) {
            NSUInteger compute = t.ane + t.gpu + t.cpu + t.other;
            NSUInteger got = [want isEqualToString:@"ane"] ? t.ane
                           : [want isEqualToString:@"gpu"] ? t.gpu
                           : [want isEqualToString:@"cpu"] ? t.cpu : 0;
            // Check compute-bearing ops only; nil-usage ops are metadata.
            if (got != compute) allGood = NO;
        }
    }
    printf("%-36s  %6zu %6zu %6zu %6zu %6zu %6zu\n", "TOTAL",
           (size_t)total.total, (size_t)total.ane, (size_t)total.gpu, (size_t)total.cpu,
           (size_t)total.nilUsage, (size_t)total.other);

    if (want) {
        NSUInteger compute = total.ane + total.gpu + total.cpu + total.other;
        NSUInteger got = [want isEqualToString:@"ane"] ? total.ane :
                         [want isEqualToString:@"gpu"] ? total.gpu : total.cpu;
        double share = compute ? 100.0 * (double)got / (double)compute : 0.0;
        printf("[verify-plan] %.2f%% of compute-bearing ops prefer %s "
               "(%zu of %zu; %zu nil-usage ops excluded) — %s\n",
               share, want.UTF8String, (size_t)got, (size_t)compute,
               (size_t)total.nilUsage, allGood ? "OK" : "MISMATCH");
    } else {
        printf("[verify-plan] mixed-target compute-units; routing report is informational only\n");
    }
    return allGood;
}
