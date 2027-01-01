#include <cstdint>
#include <fstream>
#include <iostream>

int main() {
    std::ios::sync_with_stdio(false);
    std::ifstream in("input.txt");
    if (!in) {
        return 1;
    }
    int64_t sums[1024] = {};
    int k = 0;
    int v = 0;
    long lines = 0;
    while (in >> k >> v) {
        if (k >= 0 && k < 1024) {
            sums[k] += v;
            lines++;
        }
    }

    const int64_t m = 1000000007LL;
    int64_t total = 0;
    int64_t checksum = 0;
    for (int i = 0; i < 1024; i++) {
        int64_t s = sums[i];
        total += s;
        checksum = (checksum * 131 + (i * 1000003LL + s) % m) % m;
    }
    std::cout << "checksum=" << checksum << " total=" << total
              << " keys=1024 lines=" << lines << "\n";
    return 0;
}
