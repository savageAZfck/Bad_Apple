#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

#define N 512
#define REPS 3

static double now_ms(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (double)t.tv_sec * 1000.0 + (double)t.tv_nsec / 1e6;
}

static int cmp_double(const void *a, const void *b) {
    double x = *(const double *)a;
    double y = *(const double *)b;
    return (x > y) - (x < y);
}

int main(void) {
    size_t count = (size_t)N * N;
    float *a = malloc(count * sizeof(float));
    float *b = malloc(count * sizeof(float));
    float *c = malloc(count * sizeof(float));
    if (!a || !b || !c) {
        return 1;
    }

    uint64_t s = 123456789ULL;
    for (size_t i = 0; i < count; i++) {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        a[i] = (float)(s % 1000ULL) / 1000.0f;
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        b[i] = (float)(s % 1000ULL) / 1000.0f;
    }

    double times[REPS];
    for (int r = 0; r <= REPS; r++) {
        double t0 = now_ms();
        for (int i = 0; i < N; i++) {
            for (int j = 0; j < N; j++) {
                float acc = 0.0f;
                for (int k = 0; k < N; k++) {
                    acc += a[(size_t)i * N + k] * b[(size_t)j * N + k];
                }
                c[(size_t)i * N + j] = acc;
            }
        }
        double dt = now_ms() - t0;
        if (r > 0) {
            times[r - 1] = dt;
        }
    }

    qsort(times, REPS, sizeof(double), cmp_double);
    double checksum = 0.0;
    for (size_t i = 0; i < count; i++) {
        checksum += (double)c[i];
    }
    printf("median_ms=%.3f min_ms=%.3f checksum=%.3f\n",
           times[REPS / 2], times[0], checksum);
    free(a);
    free(b);
    free(c);
    return 0;
}
