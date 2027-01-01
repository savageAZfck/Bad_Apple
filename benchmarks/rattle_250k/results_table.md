| Language | Median wall (ms) | Relative | Peak RSS (MiB) | Peak footprint (MiB) | Build |
| --- | --- | --- | --- | --- | --- |
| Rattle | 174.823 | 16.50x | 4.14 | 3.19 | unproved baseline arm64 build (punnerud/rattle-macos 2026-12-20) |
| C | 15.702 | 1.48x | 1.66 | 1.09 | Apple clang 21.0.0 -O3 |
| C++ | 20.043 | 1.89x | 1.67 | 1.09 | Apple clang 21.0.0 -O3 |
| Rust | 10.598 | 1.00x | 1.86 | 1.12 | rustc 1.100.0 -O |
| Java | 78.576 | 7.41x | 71.02 | 51.42 | Temurin 21.0.13.1 |
| C# | 33.447 | 3.16x | 51.16 | 31.89 | .NET SDK 10.0.405, Release |
| Python | 78.621 | 7.42x | 8.77 | 4.88 | Python 3.9.6 |
| Coyote (coyote-apple) | 1740.530 | 164.23x | 27.25 | 21.53 | coyote-apple host VM (--cpu) |
