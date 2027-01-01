#!/usr/bin/env python3
"""Python implementation of the 250,000-line key aggregation benchmark."""


def main() -> None:
    sums = [0] * 1024
    lines = 0
    with open("input.txt", "r", encoding="ascii") as f:
        for line in f:
            key_s, value_s = line.split()
            key = int(key_s)
            if 0 <= key < 1024:
                sums[key] += int(value_s)
                lines += 1

    m = 1_000_000_007
    total = 0
    checksum = 0
    for key in range(1024):
        s = sums[key]
        total += s
        checksum = (checksum * 131 + (key * 1_000_003 + s) % m) % m

    print(f"checksum={checksum} total={total} keys=1024 lines={lines}")


if __name__ == "__main__":
    main()
