// gemm_ane.cy — bare-metal ANE stratum for C = A * B^T (512x512x512).
//
// B is the frozen right-hand matrix in Coyote's [N, K] matmul storage
// convention, so `a @ b` is exactly C[m,n] = sum_k a[m,k] * b[n,k].
// The benchmark's `.cy -> .hwx` lowering materializes B as the same
// deterministic xorshift64 benchmark matrix used by every CPU baseline.

param b: frozen f16[512, 512]

io a: in f16[512, 512]
io o: out f16[512, 512]

fn main(a: f16[512, 512]) -> f16[512, 512] {
    a @ b
}
