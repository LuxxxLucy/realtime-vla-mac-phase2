// Pi0VerifyPlan — MLComputePlan-based dump of which device CoreML actually
// picks for each op of an .mlpackage under a given MLComputeUnits.
// Required because macOS 26.3 silently reroutes MLComputeUnits.all to the
// GPU on at least M2 Ultra, and cpuAndNeuralEngine can deadlock — every
// ANE benchmark is suspect until this check clears (see
// research/apple-silicon-next-steps.md Finding 6 / lever L11).
#pragma once

#import "Pi0Types.h"

typedef struct {
    NSUInteger ane;
    NSUInteger gpu;
    NSUInteger cpu;
    NSUInteger nilUsage;   // CoreML returned no device-usage for the op
    NSUInteger other;      // some device class we don't recognise
    NSUInteger total;
} Pi0VerifyPlanTally;

// Dump op-device tally for one mlpackage under the given MLComputeUnits.
// Returns YES on success (tally filled); NO and sets *error on failure.
BOOL Pi0VerifyPlanForPackage(NSString* packagePath,
                             MLComputeUnits cu,
                             Pi0VerifyPlanTally* tally,
                             NSError** error);

// Convenience: stage = "v" | "l" | "ae"; enumerates the stage's packages
// under modelsDir, accumulates a stage-wide tally, and prints a per-package
// line. Prints a summary and returns YES iff every op in every package
// prefers the MLNeuralEngineComputeDevice (when cu requests ANE) or
// MLGPUComputeDevice (when cu requests GPU) or MLCPUComputeDevice (cpu).
BOOL Pi0VerifyPlanForStage(NSString* modelsDir,
                           NSString* stage,
                           Pi0Engine engine,
                           NSError** error);
