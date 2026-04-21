#include "bench.h"

#include <stdio.h>
#include <stdlib.h>
#include <time.h>

double bench_ms_now(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec / 1.0e6;
}

static int cmp_double(const void* a, const void* b) {
    double x = *(const double*)a;
    double y = *(const double*)b;
    return (x < y) ? -1 : (x > y) ? 1 : 0;
}

bench_stats_t bench_compute(double* ts, size_t n) {
    bench_stats_t s = {0, 0, 0, 0, 0};
    s.n = n;
    if (n == 0) return s;
    qsort(ts, n, sizeof(double), cmp_double);
    s.mn = ts[0];
    s.mx = ts[n - 1];
    s.p50 = ts[n / 2];
    double sum = 0.0;
    for (size_t i = 0; i < n; ++i) sum += ts[i];
    s.mean = sum / (double)n;
    return s;
}

void bench_print(const char* label, const bench_stats_t* s) {
    printf("[%s] n=%zu  p50=%.2f  min=%.2f  max=%.2f  mean=%.2f  ms\n",
           label, s->n, s->p50, s->mn, s->mx, s->mean);
}

int bench_write_json(const char* path, const char* stage, const char* engine,
                     const bench_stats_t* s)
{
    if (!path || !*path) return 0;
    FILE* f = fopen(path, "w");
    if (!f) return 1;
    fprintf(f,
            "{\n"
            "  \"stage\": \"%s\",\n"
            "  \"engine\": \"%s\",\n"
            "  \"n\": %zu,\n"
            "  \"p50\": %.6f,\n"
            "  \"min\": %.6f,\n"
            "  \"max\": %.6f,\n"
            "  \"mean\": %.6f\n"
            "}\n",
            stage, engine, s->n, s->p50, s->mn, s->mx, s->mean);
    fclose(f);
    return 0;
}
