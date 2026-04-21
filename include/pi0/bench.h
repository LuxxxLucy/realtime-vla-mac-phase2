// bench.h — tiny C timing + stats lib for the test harness.
// Pure C; no C++.

#pragma once

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

double bench_ms_now(void);  // monotonic ms

typedef struct {
    double p50, mn, mx, mean;
    size_t n;
} bench_stats_t;

// Computes stats; `ts` is modified in-place (sorted).
bench_stats_t bench_compute(double* ts, size_t n);

void bench_print(const char* label, const bench_stats_t* s);

// Write one JSON record of the form:
//   { "stage": S, "engine": E, "n": N, "p50": ..., "min": ..., "max": ..., "mean": ... }
// Returns 0 on success, nonzero on failure.
int bench_write_json(const char* path, const char* stage, const char* engine,
                     const bench_stats_t* s);

#ifdef __cplusplus
}
#endif
