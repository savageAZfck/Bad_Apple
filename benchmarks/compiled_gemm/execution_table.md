| Language / runner | Prebuilt artifact | Median wall (ms) | Median device/ANE (ms) | Min (ms) | Speedup vs C++ | Speedup vs Rattle | Target silicon | Checksum |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Coyote ANE/HWX (mil_infer + Espresso FFI) | `build/coyote_ane/model_c66514573266.macho + build/ane_runner` | 0.565 | 0.565 | 0.408 | 97.24x | 9979.36x | ANE (HWX) | 33524765.500 |
| Coyote Metal GPU (pure-Rust FFI) | `build/coyote/net.msl + build/metal_runner` | 0.802 | 0.614 | 0.450 | 89.48x | 9182.96x | GPU (Metal) | 33524772.327 |
| Rust | `build/gemm_rs` | 54.590 | — | 53.013 | 1.01x | 103.29x | CPU | 33524772.340 |
| C++ | `build/gemm_cpp` | 54.938 | — | 52.970 | 1.00x | 102.63x | CPU | 33524772.340 |
| C | `build/gemm_c` | 56.768 | — | 53.827 | 0.97x | 99.32x | CPU | 33524772.340 |
| Java | `build/java/Bench.class` | 60.714 | — | 59.508 | 0.90x | 92.87x | CPU | 33524772.340 |
| C# | `build/csharp/Bench.dll` | 84.757 | — | 84.137 | 0.65x | 66.52x | CPU | 33524772.340 |
| Python | `build/gemm.pyc` | 2080.029 | — | 2022.268 | 0.03x | 2.71x | CPU | 33524772.498 |
| Rattle | `build/gemm_rattle` | 5638.336 | — | 5578.712 | 0.01x | 1.00x | CPU | 33524772.340 |
