#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <vector>

int main() {
    constexpr int N = 512;
    constexpr int REPS = 3;
    const size_t count = (size_t)N * N;
    std::vector<float> a(count), b(count), c(count);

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

    std::vector<double> times;
    for (int r = 0; r <= REPS; r++) {
        auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < N; i++) {
            for (int j = 0; j < N; j++) {
                float acc = 0.0f;
                for (int k = 0; k < N; k++) {
                    acc += a[(size_t)i * N + k] * b[(size_t)j * N + k];
                }
                c[(size_t)i * N + j] = acc;
            }
        }
        auto dt = std::chrono::duration<double, std::milli>(
                      std::chrono::steady_clock::now() - t0)
                      .count();
        if (r > 0) {
            times.push_back(dt);
        }
    }

    std::sort(times.begin(), times.end());
    double checksum = 0.0;
    for (size_t i = 0; i < count; i++) {
        checksum += (double)c[i];
    }
    std::printf("median_ms=%.3f min_ms=%.3f checksum=%.3f\n",
                times[REPS / 2], times.front(), checksum);
    return 0;
}
