// Picks a binding for SpMM, A(i,k) = B(i,j) * C(j,k) with B in CSR, using
// enumerateBindings and a heuristic written as a lambda.
//
//   taco-autoschedule_spmm <B.mtx | uniform:N:density> [K=128]
//
// Prints every binding candidate ranked by two heuristics:
//
//  - structural: structuralBindingScore, which needs nothing about the input.
//  - cost model: a predicted time per call from cheap features of B (n, nnz,
//    K, and how many distinct rows of C each block of 64 rows of B touches).
//    Its constants were calibrated on mocha (Core Ultra 9 285K, 24 threads;
//    RTX PRO 4500 over PCIe 5 with pageable copies) against the sweeps in the
//    SpMM schedule log. On those 27 points it picks the fastest end-to-end
//    option at 26 and is 2.5% off at the other.
//
// With TIME_PICK=1 it also compiles the cost model's pick and times
// compute(), warm, median of REPS (default 10) calls. Source the environment
// of the picked library first (mosaic_env_var.sh mkl, or cuda).

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

#include "taco/tensor.h"
#include "taco/index_notation/index_notation.h"
#include "taco/index_notation/autoschedule.h"
#include "taco/accelerator_interface/cuda_interface.h"
#include "taco/accelerator_interface/mkl_interface.h"
#include "taco/storage/file_io_mtx.h"

using namespace taco;

// What the cost model knows about the input. All of it comes from one pass
// over B's nonzeros.
struct SpMMFeatures {
  long rows = 0, cols = 0, nnz = 0, K = 0;
  // Distinct columns of B (rows of C) touched by each block of 64 rows of B,
  // averaged over blocks. Times K*4 bytes, it is the C data one thread needs
  // while it computes a block of A.
  double cRowsPerBlock = 0;

  double flops() const { return 2.0 * nnz * K; }
  double cBlockBytes() const { return cRowsPerBlock * K * 4; }
  double cBytes() const { return cols * K * 4.0; }
  // What a GPU call moves: B (CSR) and C in, A out.
  double transferBytes() const {
    return nnz * 8.0 + (rows + 1) * 4.0 + cols * K * 4.0 + rows * K * 4.0;
  }
  // The least a CPU call touches: B, C once, A written and zero-filled.
  double cpuBytes() const { return nnz * 8.0 + cols * K * 4.0 + 2.0 * rows * K * 4.0; }
};

// Machine constants for mocha, fitted to the SpMM schedule log.
struct Machine {
  double l2Bytes = 3e6;            // per P-core L2
  double l3Bytes = 36e6;
  double cpuFlopsHot = 700e9;      // MKL, C block fits in L2
  double cpuFlopsCold = 170e9;     // MKL, C block spills to L3/DRAM
  double tacoSlowdown = 1.3;       // MKL leads TACO's best schedule 1.25-1.45x
  double dramBytesPerSec = 38e9;   // MKL's effective rate once C is larger than L3
  double pcieBytesPerSec = 15e9;   // pageable cudaMemcpy, 13-17 GB/s measured
  double gpuFixedMs = 0.15;        // alloc/free, descriptors, launch
  double gpuFlops = 3e12;          // cuSPARSE kernel, only matters for tiny transfers
};

static double predictMs(const BindingCandidate& c, const SpMMFeatures& f, const Machine& m) {
  double outputBytes = f.rows * f.K * 4.0;
  if (c.numGPUBindings() > 0) {
    double ms = m.gpuFixedMs + 1e3 * (f.transferBytes() / m.pcieBytesPerSec + f.flops() / m.gpuFlops);
    // A temporary on the host side adds a zero-fill and a copy of the output.
    return ms + c.numTemporaryBindings() * 1e3 * 2 * outputBytes / m.dramBytesPerSec;
  }
  double flopsPerSec = f.cBlockBytes() <= m.l2Bytes ? m.cpuFlopsHot : m.cpuFlopsCold;
  double ms = 1e3 * f.flops() / flopsPerSec;
  // Once C no longer fits in L3, every call streams A, B and C from DRAM.
  if (f.cBytes() > m.l3Bytes) ms = std::max(ms, 1e3 * f.cpuBytes() / m.dramBytesPerSec);
  if (!c.isBound()) ms *= m.tacoSlowdown;
  // Temporary: malloc, zero-fill, then a copy loop into A.
  return ms + c.numTemporaryBindings() * (0.05 + 1e3 * 3 * outputBytes / m.dramBytesPerSec);
}

static SpMMFeatures features(const Tensor<float>& B, long K) {
  SpMMFeatures f;
  f.rows = B.getDimension(0);
  f.cols = B.getDimension(1);
  f.K = K;
  std::vector<long> lastBlock(f.cols, -1);
  long distinct = 0;
  for (auto& value : iterate<float>(B)) {
    long i = value.first[0], j = value.first[1];
    f.nnz++;
    if (lastBlock[j] != i / 64) {
      lastBlock[j] = i / 64;
      distinct++;
    }
  }
  f.cRowsPerBlock = (double) distinct / ((f.rows + 63) / 64);
  return f;
}

static Tensor<float> loadB(const std::string& spec) {
  Tensor<float> B("B", {0, 0}, CSR);
  if (spec.rfind("uniform:", 0) == 0) {
    long n = std::stol(spec.substr(8));
    double density = std::stod(spec.substr(spec.rfind(':') + 1));
    B = Tensor<float>("B", {(int) n, (int) n}, CSR);
    // About density * n nonzeros per row at uniformly random columns
    // (repeated columns are summed by pack).
    srand(4357);
    long perRow = std::max(1L, std::lround(density * n));
    for (long i = 0; i < n; i++) {
      for (long r = 0; r < perRow; r++) B.insert({(int) i, (int) (rand() % n)}, 1.0f);
    }
  } else {
    TensorBase read = readMTX(spec, CSR);
    B = Tensor<float>("B", read.getDimensions(), CSR);
    for (auto& value : iterate<double>(read)) {
      B.insert({value.first[0], value.first[1]}, (float) value.second);
    }
  }
  B.pack();
  return B;
}

int main(int argc, char* argv[]) {
  if (argc < 2) {
    std::cerr << "usage: " << argv[0] << " <B.mtx | uniform:N:density> [K=128]" << std::endl;
    return 1;
  }
  long K = argc > 2 ? std::stol(argv[2]) : 128;
  Tensor<float> B = loadB(argv[1]);
  int n = B.getDimension(0), m = B.getDimension(1);
  Tensor<float> C("C", {m, (int) K}, {Dense, Dense});
  for (int j = 0; j < m; j++) {
    for (int k = 0; k < K; k++) C.insert({j, k}, (float) (j + k));
  }
  C.pack();
  Tensor<float> A("A", {n, (int) K}, {Dense, Dense}, 0);
  IndexVar i("i"), j("j"), k("k");
  A(i, k) = B(i, j) * C(j, k);

  SpMMFeatures f = features(B, K);
  Machine machine;
  std::cout << "B: " << f.rows << " x " << f.cols << ", nnz " << f.nnz << ", K " << f.K
            << ", C block " << std::fixed << std::setprecision(2) << f.cBlockBytes() / 1e6
            << " MB, transfers " << f.transferBytes() / 1e6 << " MB" << std::endl;

  std::vector<BindingCandidate> candidates = enumerateBindings(
      A.getAssignment(),
      {new SparseMklMM(), new SparseMklMMFull(), new CudaSpMM(), new CudaSpMMFull()});

  std::cout << "\nstructural:" << std::endl;
  for (auto& c : rankBindings(candidates, structuralBindingScore)) {
    std::cout << "  " << std::setw(6) << std::setprecision(0) << structuralBindingScore(c)
              << "  " << c << std::endl;
  }

  auto costModel = [&](const BindingCandidate& c) { return predictMs(c, f, machine); };
  std::vector<BindingCandidate> ranked = rankBindings(candidates, costModel);
  std::cout << "\ncost model (predicted ms per call):" << std::endl;
  for (auto& c : ranked) {
    std::cout << "  " << std::setw(9) << std::setprecision(3) << costModel(c) << "  " << c << std::endl;
  }

  if (getenv("TIME_PICK")) {
    const BindingCandidate& pick = ranked.front();
    int reps = getenv("REPS") ? atoi(getenv("REPS")) : 10;
    A.compile(pick.stmt);
    A.assemble();
    // Call the kernel directly: compute() is a no-op once A is up to date.
    auto arguments = A.compute_split();
    auto kernel = A.returnFuncPackedRaw(arguments);
    kernel.first(arguments.data());  // warm-up: page in A, one-time library setup
    std::vector<double> ms;
    for (int r = 0; r < reps; r++) {
      auto start = std::chrono::steady_clock::now();
      kernel.first(arguments.data());
      ms.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count());
    }
    std::sort(ms.begin(), ms.end());
    std::cout << "\ntimed pick: " << pick << ": median " << std::setprecision(3) << ms[ms.size() / 2]
              << " ms over " << reps << " warm calls" << std::endl;
  }
  return 0;
}
