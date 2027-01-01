| Stage | Prebuilt artifact | Compile/emit time (ms) | Note |
| --- | --- | --- | --- |
| Rattle | `build/gemm_rattle` | 882.729 | unproved baseline arm64 build (punnerud/rattle-macos 2026-12-20) |
| C | `build/gemm_c` | 64.736 | Apple clang -O3 |
| C++ | `build/gemm_cpp` | 300.985 | Apple clang -O3 |
| Rust | `build/gemm_rs` | 603.218 | rustc -O |
| Java | `build/java/Bench.class` | 494.873 | Temurin javac |
| C# | `build/csharp/Bench.dll` | 958.709 | dotnet build Release |
| Python | `build/gemm.pyc` | 26.574 | Python 3.9.6 py_compile -> .pyc |
| Coyote .cy -> .msl | `build/coyote/net.msl` | 21.356 | coyote-apple build: .cy -> lowered Metal shader net.msl |
| Pure-Rust Metal FFI runner | `build/metal_runner` | 261.832 | rustc -O; objc_msgSend + Metal.framework + Foundation, zero Swift/Xcode |
| Metal pipeline compile | `Metal pipeline (in memory)` | 2.374 | newLibraryWithSource + newComputePipelineStateWithFunction |
| Pure-Rust ANE FFI runner | `build/ane_runner` | 281.300 | rustc -O; objc_msgSend + dlopen AppleNeuralEngine/IOSurface, zero CoreML |
| ANE .cy -> MIL/weights emitter | `build/emit_ane_mil` | 224.509 | rustc -O; strict gemm_ane.cy validation + b.bin/gemm.mil emission |
| Coyote .cy -> .hwx | `build/coyote_ane/model_c66514573266.macho` | 102.584 | coyote-apple check (0.000 ms) + emit_ane_mil 89.784 ms + mil_infer --target ane --emit-hwx 12.801 ms; reusable W=64,Cin=512,Cout=512 tile (8x64=512 rows); 573440 bytes; sha256:c66514573266 |
