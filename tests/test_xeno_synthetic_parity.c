#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

#ifdef __AVX2__
#include <immintrin.h>
#endif
#ifdef __ARM_NEON
#include <arm_neon.h>
#endif

static uint32_t rng_next(uint32_t *state) {
    uint32_t x = *state;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    *state = x;
    return x;
}

static uint32_t mix_seed(uint32_t base_seed, size_t case_idx, uint32_t stream_salt) {
    uint32_t s = base_seed ^ (uint32_t)(case_idx * 0x9E3779B9u) ^ stream_salt;
    s ^= s >> 16;
    s *= 0x85EBCA6Bu;
    s ^= s >> 13;
    s *= 0xC2B2AE35u;
    s ^= s >> 16;
    return s ? s : 0xA5A5A5A5u;
}

static void fill_synthetic_f32(float *buf, size_t n, uint32_t seed, float scale) {
    uint32_t state = seed ? seed : 0x12345678u;
    for (size_t i = 0; i < n; ++i) {
        uint32_t r = rng_next(&state);
        float u = ((float)(r & 0x00FFFFFFu) / (float)0x01000000u) * 2.0f - 1.0f;
        buf[i] = u * scale;
    }
}

static void kernel_ref_scalar(const float *x, const float *w, float *out, size_t n) {
    float acc = 0.0f;
    for (size_t i = 0; i < n; ++i) {
        acc += x[i] * w[i];
    }
    out[0] = acc;
}

static void kernel_target(const float *x, const float *w, float *out, size_t n) {
    size_t i = 0u;
    float acc = 0.0f;
#if defined(__AVX2__) && defined(__FMA__)
    __m256 vsum = _mm256_setzero_ps();
    for (; i + 8u <= n; i += 8u) {
        __m256 vx = _mm256_loadu_ps(x + i);
        __m256 vw = _mm256_loadu_ps(w + i);
        vsum = _mm256_fmadd_ps(vx, vw, vsum);
    }
    float tmp[8];
    _mm256_storeu_ps(tmp, vsum);
    for (size_t k = 0; k < 8u; ++k) acc += tmp[k];
#elif defined(__ARM_NEON)
    float32x4_t vsum = vdupq_n_f32(0.0f);
    for (; i + 4u <= n; i += 4u) {
        float32x4_t vx = vld1q_f32(x + i);
        float32x4_t vw = vld1q_f32(w + i);
        vsum = vmlaq_f32(vsum, vx, vw);
    }
    acc += vaddvq_f32(vsum);
#endif
    for (; i < n; ++i) {
        acc += x[i] * w[i];
    }
    out[0] = acc;
}

static int check_parity(
    const float *ref,
    const float *got,
    size_t n,
    size_t dim,
    uint32_t seed,
    float tol,
    float *global_max_err
) {
    for (size_t i = 0; i < n; ++i) {
        if (isnan(got[i]) || isinf(got[i])) {
            fprintf(stderr, "FAIL: dim=%zu seed=%u idx=%zu NaN/Inf detected\n", dim, seed, i);
            return 1;
        }
        float err = fabsf(ref[i] - got[i]);
        if (err > *global_max_err) *global_max_err = err;
        if (err > tol) {
            fprintf(stderr, "FAIL: dim=%zu seed=%u idx=%zu ref=%g got=%g err=%g (tol=%g)\n",
                    dim, seed, i, (double)ref[i], (double)got[i], (double)err, (double)tol);
            return 1;
        }
    }
    return 0;
}

int main(void) {
    const size_t dims[] = {0u, 1u, 3u, 7u, 15u, 31u, 64u, 127u, 128u, 129u, 257u, 512u};
    const size_t num_dims = sizeof(dims) / sizeof(dims[0]);
    const uint32_t seeds[] = {1u, 42u, 1337u, 2026u, 0xDEADBEEFu};
    const size_t num_seeds = sizeof(seeds) / sizeof(seeds[0]);
    const float tol = 1e-4f;
    float global_max_err = 0.0f;
    size_t total_cases = 0u;

    for (size_t d = 0; d < num_dims; ++d) {
        size_t dim = dims[d];
        size_t alloc_elems = dim > 0u ? dim : 1u;
        float *x = (float *)malloc(alloc_elems * sizeof(float));
        float *w = (float *)malloc(alloc_elems * sizeof(float));
        float ref_out[1] = {0.0f};
        float got_out[1] = {0.0f};
        if (!x || !w) {
            fprintf(stderr, "Allocation failed for dim=%zu\n", dim);
            free(x);
            free(w);
            return 1;
        }
        for (size_t s = 0; s < num_seeds; ++s) {
            uint32_t base_seed = seeds[s];
            fill_synthetic_f32(x, dim, mix_seed(base_seed, d * num_seeds + s, 0x11111111u), 1.0f);
            fill_synthetic_f32(w, dim, mix_seed(base_seed, d * num_seeds + s, 0x22222222u), 0.5f);
            kernel_ref_scalar(x, w, ref_out, dim);
            kernel_target(x, w, got_out, dim);
            if (check_parity(ref_out, got_out, 1u, dim, base_seed, tol, &global_max_err) != 0) {
                free(x);
                free(w);
                return 1;
            }
            ++total_cases;
        }
        free(x);
        free(w);
    }
    printf("PASS: %zu cases (%zu dims x %zu seeds) max_abs_err=%g (tol=%g)\n",
           total_cases, num_dims, num_seeds, (double)global_max_err, (double)tol);
    return 0;
}
