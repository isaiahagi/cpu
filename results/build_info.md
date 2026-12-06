# Build info for the self-built llama-bench binaries

Source: llama.cpp tag b13024 (archive SHA256 4c068e0ce8cd12ef34f94b6b4b24f2c9a230e66d57e5c4e58a1679c253c79bc4), commit 2ed8d0971
Patch: patches/ggml-cpu-opprof.patch (SHA256 d84e46b11cbde328166bebcda48e830951285aa869fbd1bb388b1e8d01e4c399)
Toolchain: MSVC 14.44.35207 (cl.exe), cmake 4.5.1, ninja 1.13.2; flags: /O2 /Ob1 /DNDEBUG /arch:AVX2 -openmp (MSVC OpenMP 2.0), -DGGML_AVX2/FMA/F16C/BMI2, GGML_LLAMAFILE=ON, GGML_CPU_REPACK=ON, RelWithDebInfo, static libs
Official baseline: llama-b13024-bin-win-cpu-x64.zip (Clang 22.1.8, LLVM OpenMP, dynamic CPU backend loaded: ggml-cpu-haswell.dll)

| binary | SHA256 |
|---|---|
| tools/build/uninstrumented/bin/llama-bench.exe | c7069f43cea1436cbd0dd754b2d6331195378b428e73155cb5a266bfc0fa097c |
| tools/build/opprof/bin/llama-bench.exe | e782070cbc16a256cf307b6eee234fe6756e7ac58599a260dc18d1afd9d3369c |
