#!/usr/bin/env python3
"""T4/Colab benchmark of model-shaped XL kernels on the GPU (CUDA target).

The kernels below are the hot ones of a decoder (Qwen2.5-0.5B-like shapes:
hidden 896, intermediate 4864, 128 rows): SwiGLU, RMSNorm, row softmax.
The same XL source is compiled twice - CUDA by `xlc_gpu.py` for the GPU, C99
by `xlc.py` for the CPU - both run on the same inputs, compared element by
element, and timed on both.

    python notebooks/t4_model_gpu.py              # full: needs nvcc + a GPU
    python notebooks/t4_model_gpu.py --emit-only  # generate + compile the CPU side only

--emit-only runs on a machine without CUDA: it checks that xlc and xlc_gpu
accept the kernels and that the CPU reference compiles with gcc. The GPU
timings are only produced by a real GPU run (Colab T4).
"""
import argparse
import os
import shutil
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import xlc          # noqa: E402
import xlc_gpu      # noqa: E402

SRC = """
const R: usize = 128    // rows (tokens)
const D: usize = 896   // hidden size
const I: usize = 4864  // intermediate size

@export
fn mlp_swiglu(out: f32[R][I], gate: f32[R][I], up: f32[R][I]) {
  // flat loop over pointers: the GPU backend parallelizes a single flat loop
  let o: &f32 = &out[0, 0]
  let g: &f32 = &gate[0, 0]
  let u: &f32 = &up[0, 0]
  for i in 0..R*I { o[i] = silu_fast(g[i]) * u[i] }
}

@export
fn rmsnorm_rows(out: f32[R][D], in: f32[R][D], gamma: f32[D]) {
  for r in 0..R {
    let s: f32 = 0.0
    for c in 0..D { s += in[r, c] * in[r, c] }
    let rs: f32 = sqrt(s / f32(D) + 1e-6)
    for c in 0..D { out[r, c] = in[r, c] / rs * gamma[c] }
  }
}

@export
fn softmax_rows(out: f32[R][D], in: f32[R][D]) {
  for r in 0..R {
    let m: f32 = -1e30
    for c in 0..D { if in[r, c] > m { m = in[r, c] } }
    let s: f32 = 0.0
    for c in 0..D { s += exp(in[r, c] - m) }
    let inv: f32 = 1.0 / s
    for c in 0..D { out[r, c] = exp(in[r, c] - m) * inv }
  }
}
"""

DRIVER = r"""
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <chrono>
#include <functional>
#include <cuda_runtime.h>
#include "out.cu"

extern "C" {
void xl_mlp_swiglu_cpu(float *out, float *gate, float *up);
void xl_rmsnorm_rows_cpu(float *out, float *in, float *gamma);
void xl_softmax_rows_cpu(float *out, float *in);
}

#define CHECK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { \
  printf("CUDA ERROR %s at line %d: %s\n", #x, __LINE__, cudaGetErrorString(e_)); exit(1); } } while (0)

static void fill(float *a, int n, unsigned seed) {
  for (int i = 0; i < n; ++i) {
    seed = seed * 1103515245u + 12345u;
    a[i] = ((float)((seed >> 16) & 0x7fff) / 32767.0f - 0.5f) * 4.0f;
  }
}

static float maxdiff(const float *a, const float *b, int n) {
  float m = 0.0f;
  for (int i = 0; i < n; ++i) m = fmaxf(m, fabsf(a[i] - b[i]));
  return m;
}

static double timeGpu(const std::function<void()> &f, int iters) {
  cudaEvent_t e0, e1;
  CHECK(cudaEventCreate(&e0)); CHECK(cudaEventCreate(&e1));
  for (int i = 0; i < 5; ++i) f();               // warmup
  CHECK(cudaEventRecord(e0));
  for (int i = 0; i < iters; ++i) f();
  CHECK(cudaEventRecord(e1));
  CHECK(cudaEventSynchronize(e1));
  float ms = 0.0f;
  CHECK(cudaEventElapsedTime(&ms, e0, e1));
  CHECK(cudaEventDestroy(e0)); CHECK(cudaEventDestroy(e1));
  return (double)ms * 1e6 / iters;              // ns per call
}

static double timeCpu(const std::function<void()> &f, int iters) {
  auto t0 = std::chrono::high_resolution_clock::now();
  for (int i = 0; i < iters; ++i) f();
  auto t1 = std::chrono::high_resolution_clock::now();
  return (double)std::chrono::duration_cast<std::chrono::nanoseconds>(t1 - t0).count() / iters;
}

static void report(const char *name, float md, float tol, double g, double c) {
  printf("[parity] %-13s %s max|gpu-cpu| = %.3e\n", name, md > tol ? "FAIL" : "PASS", md);
  printf("[time]   %-13s GPU %9.1f ns  CPU %11.1f ns  GPU/CPU = %.2fx\n", name, g, c, c / g);
}

int main(void) {
  printf("=== XL model kernels on GPU ===\n");
  cudaDeviceProp prop;
  CHECK(cudaGetDeviceProperties(&prop, 0));
  printf("[device] %s sm_%d%d, %d SMs, %.1f GB\n", prop.name, prop.major, prop.minor,
         prop.multiProcessorCount, prop.totalGlobalMem / 1073741824.0);

  const int R = 128, D = 896, I = 4864;
  {
    const int n = R * I;
    static float g[n], u[n], o[n], co[n];
    fill(g, n, 1); fill(u, n, 2);
    float *dg, *du, *do_;
    CHECK(cudaMalloc(&dg, sizeof g)); CHECK(cudaMalloc(&du, sizeof u)); CHECK(cudaMalloc(&do_, sizeof o));
    CHECK(cudaMemcpy(dg, g, sizeof g, cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(du, u, sizeof u, cudaMemcpyHostToDevice));
    xl_mlp_swiglu_cpu(co, g, u);
    xl_mlp_swiglu<<<16, 256>>>(do_, dg, du);
    CHECK(cudaGetLastError()); CHECK(cudaDeviceSynchronize());
    CHECK(cudaMemcpy(o, do_, sizeof o, cudaMemcpyDeviceToHost));
    report("mlp_swiglu", maxdiff(o, co, n), 1e-5f,
           timeGpu([&] { xl_mlp_swiglu<<<16, 256>>>(do_, dg, du); }, 50),
           timeCpu([&] { xl_mlp_swiglu_cpu(co, g, u); }, 5));
    cudaFree(dg); cudaFree(du); cudaFree(do_);
  }
  {
    const int n = R * D;
    static float x[n], gm[D], o[n], co[n];
    fill(x, n, 3); fill(gm, D, 4);
    for (int i = 0; i < D; ++i) gm[i] = fabsf(gm[i]);
    float *dx, *dgm, *do_;
    CHECK(cudaMalloc(&dx, sizeof x)); CHECK(cudaMalloc(&dgm, sizeof gm)); CHECK(cudaMalloc(&do_, sizeof o));
    CHECK(cudaMemcpy(dx, x, sizeof x, cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(dgm, gm, sizeof gm, cudaMemcpyHostToDevice));
    xl_rmsnorm_rows_cpu(co, x, gm);
    xl_rmsnorm_rows<<<4, 64>>>(do_, dx, dgm);
    CHECK(cudaGetLastError()); CHECK(cudaDeviceSynchronize());
    CHECK(cudaMemcpy(o, do_, sizeof o, cudaMemcpyDeviceToHost));
    report("rmsnorm_rows", maxdiff(o, co, n), 1e-4f,
           timeGpu([&] { xl_rmsnorm_rows<<<4, 64>>>(do_, dx, dgm); }, 50),
           timeCpu([&] { xl_rmsnorm_rows_cpu(co, x, gm); }, 5));
    cudaFree(dx); cudaFree(dgm); cudaFree(do_);
  }
  {
    const int n = R * D;
    static float x[n], o[n], co[n];
    fill(x, n, 5);
    float *dx, *do_;
    CHECK(cudaMalloc(&dx, sizeof x)); CHECK(cudaMalloc(&do_, sizeof o));
    CHECK(cudaMemcpy(dx, x, sizeof x, cudaMemcpyHostToDevice));
    xl_softmax_rows_cpu(co, x);
    xl_softmax_rows<<<4, 64>>>(do_, dx);
    CHECK(cudaGetLastError()); CHECK(cudaDeviceSynchronize());
    CHECK(cudaMemcpy(o, do_, sizeof o, cudaMemcpyDeviceToHost));
    report("softmax_rows", maxdiff(o, co, n), 1e-5f,
           timeGpu([&] { xl_softmax_rows<<<4, 64>>>(do_, dx); }, 50),
           timeCpu([&] { xl_softmax_rows_cpu(co, x); }, 5));
    cudaFree(dx); cudaFree(do_);
  }
  printf("[done]\n");
  return 0;
}
"""


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--emit-only", action="store_true",
                    help="generate the files and compile only the CPU reference")
    ap.add_argument("--out", default=None, help="output directory (default: a temp dir)")
    args = ap.parse_args()

    out = args.out or tempfile.mkdtemp(prefix="xl_model_gpu_")
    os.makedirs(out, exist_ok=True)

    c_code, _ = xlc.compile_source(SRC)
    cu_code, _ = xlc_gpu.compile_gpu_source(SRC, target="cuda")
    c_path = os.path.join(out, "out_c.c")
    cu_path = os.path.join(out, "out.cu")
    drv_path = os.path.join(out, "driver.cu")
    open(c_path, "w", encoding="utf-8", newline="\n").write(c_code)
    open(cu_path, "w", encoding="utf-8", newline="\n").write(cu_code)
    open(drv_path, "w", encoding="utf-8", newline="\n").write(DRIVER)
    print(f"[emit] {out}")

    gcc = shutil.which("gcc") or "gcc"
    obj = os.path.join(out, "out_cpu.o")
    cmd = [gcc, "-O3", "-mavx2", "-mfma", "-std=c11", "-I", os.path.join(ROOT, "runtime"),
           "-Dxl_mlp_swiglu=xl_mlp_swiglu_cpu",
           "-Dxl_rmsnorm_rows=xl_rmsnorm_rows_cpu",
           "-Dxl_softmax_rows=xl_softmax_rows_cpu",
           "-c", c_path, "-o", obj]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode:
        print("[gcc] FAILED\n" + r.stderr)
        return 1
    print(f"[gcc] CPU reference compiled: {os.path.basename(obj)}")

    nvcc = shutil.which("nvcc") or "/usr/local/cuda/bin/nvcc"
    if not os.path.exists(nvcc) and not shutil.which("nvcc"):
        print("[nvcc] not found: GPU part skipped (run this on the Colab T4 runtime)")
        return 0
    exe = os.path.join(out, "model_gpu")
    r = subprocess.run([nvcc, "-O3", "-arch=sm_75", "-std=c++17", drv_path, obj, "-o", exe],
                       capture_output=True, text=True)
    if r.returncode:
        print("[nvcc] FAILED\n" + r.stdout + r.stderr)
        return 1
    print(f"[nvcc] {os.path.basename(exe)} built")
    if args.emit_only:
        print("[run] skipped (--emit-only)")
        return 0
    r = subprocess.run([exe], capture_output=True, text=True)
    print(r.stdout + r.stderr)
    return r.returncode


if __name__ == "__main__":
    raise SystemExit(main())
