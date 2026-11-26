// membench.c: ancho de banda de lectura (DRAM) y pico FP32 FMA de la CPU, dentro de la VM de Docker.
// Compilar: gcc -O3 -march=native -fopenmp membench.c -o membench
// Uso: ./membench [hilos]
#include <immintrin.h>
#include <omp.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static double now(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec + t.tv_nsec * 1e-9;
}

static int cmp(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}

int main(int argc, char **argv) {
    int th = argc > 1 ? atoi(argv[1]) : 6;
    omp_set_num_threads(th);
    const size_t n = (size_t)1 << 28;  // 2^28 float = 1 GiB
    float *a = aligned_alloc(64, n * sizeof(float));
    #pragma omp parallel for
    for (size_t i = 0; i < n; i++) a[i] = (float)(i & 1023) * 1e-3f;

    // --- Lectura secuencial con AVX2 (8 acumuladores por hilo) ---
    double tr[7];
    float sink = 0;
    for (int r = 0; r < 7; r++) {
        double t0 = now();
        float tot = 0;
        #pragma omp parallel reduction(+ : tot)
        {
            __m256 s0 = _mm256_setzero_ps(), s1 = s0, s2 = s0, s3 = s0;
            #pragma omp for schedule(static)
            for (size_t i = 0; i < n; i += 32) {
                s0 = _mm256_add_ps(s0, _mm256_load_ps(a + i));
                s1 = _mm256_add_ps(s1, _mm256_load_ps(a + i + 8));
                s2 = _mm256_add_ps(s2, _mm256_load_ps(a + i + 16));
                s3 = _mm256_add_ps(s3, _mm256_load_ps(a + i + 24));
            }
            __m256 s = _mm256_add_ps(_mm256_add_ps(s0, s1), _mm256_add_ps(s2, s3));
            float v[8];
            _mm256_storeu_ps(v, s);
            for (int k = 0; k < 8; k++) tot += v[k];
        }
        tr[r] = now() - t0;
        sink += tot;
    }
    qsort(tr, 7, sizeof(double), cmp);
    double bw = n * sizeof(float) / tr[3] / 1e9;

    // --- Pico FP32: 10 cadenas FMA independientes por hilo ---
    const long iters = 50000000;
    double tf[5];
    for (int r = 0; r < 5; r++) {
        double t0 = now();
        float acc = 0;
        #pragma omp parallel reduction(+ : acc)
        {
            __m256 x[10], m = _mm256_set1_ps(0.999999f), c = _mm256_set1_ps(1e-7f);
            for (int k = 0; k < 10; k++) x[k] = _mm256_set1_ps((float)k);
            for (long i = 0; i < iters; i++)
                for (int k = 0; k < 10; k++) x[k] = _mm256_fmadd_ps(x[k], m, c);
            float v[8];
            for (int k = 0; k < 10; k++) { _mm256_storeu_ps(v, x[k]); acc += v[0]; }
        }
        tf[r] = now() - t0;
        sink += acc;
    }
    qsort(tf, 5, sizeof(double), cmp);
    double flops = (double)th * iters * 10 * 8 * 2 / tf[2] / 1e9;

    printf("{\"hilos\": %d, \"bw_lectura_GBs\": %.2f, \"bw_ms_mediana\": %.2f, \"pico_fp32_GFLOPs\": %.1f, \"sink\": %g}\n",
           th, bw, tr[3] * 1e3, flops, (double)sink);
    free(a);
    return 0;
}
