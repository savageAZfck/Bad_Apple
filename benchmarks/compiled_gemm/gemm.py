import operator
import statistics
import time

N = 512
REPS = 3
MASK = (1 << 64) - 1


def main() -> None:
    count = N * N
    a = [0.0] * count
    b = [0.0] * count
    c = [0.0] * count

    s = 123456789
    for i in range(count):
        s = (s ^ ((s << 13) & MASK)) & MASK
        s = (s ^ (s >> 7)) & MASK
        s = (s ^ ((s << 17) & MASK)) & MASK
        a[i] = float(s % 1000) / 1000.0
        s = (s ^ ((s << 13) & MASK)) & MASK
        s = (s ^ (s >> 7)) & MASK
        s = (s ^ ((s << 17) & MASK)) & MASK
        b[i] = float(s % 1000) / 1000.0

    times = []
    for r in range(REPS + 1):
        t0 = time.perf_counter()
        for i in range(N):
            row = a[i * N:(i + 1) * N]
            for j in range(N):
                bj = b[j * N:(j + 1) * N]
                c[i * N + j] = sum(map(operator.mul, row, bj))
        dt = (time.perf_counter() - t0) * 1000.0
        if r > 0:
            times.append(dt)

    times.sort()
    checksum = sum(c)
    print(f"median_ms={statistics.median(times):.3f} min_ms={times[0]:.3f} checksum={checksum:.3f}")


if __name__ == "__main__":
    main()
