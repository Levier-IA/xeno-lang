/* CPU side of tools/webgpu_bench.html: same kernels, same N, same iteration
 * counts, timed with the XL flags. Build and run:
 *   python xlc.py tools/webgpu_bench.xl -o bench/build/webgpu_bench.c
 *   gcc -O3 -mavx2 -mfma -ffast-math -fopenmp-simd -I runtime bench/build/webgpu_bench_cpu.c -lm -o bench/build/webgpu_bench_cpu
 */
#include <math.h>
#include <stdio.h>
#include <time.h>
#include "webgpu_bench.c"

#ifndef N
#define N 65536
#endif

static double now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e9 + (double)ts.tv_nsec;
}

static double best(void (*fn)(void), int iters, int rounds) {
    double m = 1e30;
    for (int r = 0; r < rounds; r++) {
        double t0 = now_ns();
        for (int k = 0; k < iters; k++) fn();
        double ns = (now_ns() - t0) / iters;
        if (ns < m) m = ns;
    }
    return m;
}

static float a[N], b[N], out[N], x[N];
static void run_vadd(void) { xl_vadd(out, a, b); }
static void run_vscale(void) { xl_vscale(out, x); }

int main(void) {
    for (int i = 0; i < N; i++) {
        a[i] = sinf((float)i * 0.01f);
        b[i] = cosf((float)i * 0.02f);
        x[i] = sinf((float)i * 0.01f) + 2.0f;
    }
    printf("CPU vadd:    %.0f ns/iter\n", best(run_vadd, 50, 5));
    printf("CPU vscale:  %.0f ns/iter\n", best(run_vscale, 20, 5));
    return 0;
}
