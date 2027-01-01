#!/usr/bin/env python3
"""Generate the deterministic 250,000-line input for the aggregation benchmark."""

N = 250_000
KEYS = 1024


def main() -> None:
    state = 0x12345678
    with open("input.txt", "w", encoding="ascii") as f:
        for _ in range(N):
            state ^= (state << 13) & 0xFFFFFFFF
            state ^= state >> 17
            state ^= (state << 5) & 0xFFFFFFFF
            state &= 0xFFFFFFFF
            key = state % KEYS
            state ^= (state << 13) & 0xFFFFFFFF
            state ^= state >> 17
            state ^= (state << 5) & 0xFFFFFFFF
            state &= 0xFFFFFFFF
            value = state % 1000
            f.write(f"{key} {value}\n")


if __name__ == "__main__":
    main()
