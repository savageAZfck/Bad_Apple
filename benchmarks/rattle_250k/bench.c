#include <stdint.h>
#include <stdio.h>

int main(void) {
    FILE *f = fopen("input.txt", "r");
    if (!f) {
        return 1;
    }
    static int64_t sums[1024];
    int k = 0;
    int v = 0;
    long lines = 0;
    while (fscanf(f, "%d %d", &k, &v) == 2) {
        if (k >= 0 && k < 1024) {
            sums[k] += v;
            lines++;
        }
    }
    fclose(f);

    const int64_t m = 1000000007LL;
    int64_t total = 0;
    int64_t checksum = 0;
    for (int i = 0; i < 1024; i++) {
        int64_t s = sums[i];
        total += s;
        checksum = (checksum * 131 + (i * 1000003LL + s) % m) % m;
    }
    printf("checksum=%lld total=%lld keys=1024 lines=%ld\n",
           (long long)checksum, (long long)total, lines);
    return 0;
}
