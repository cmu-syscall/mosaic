// Tests for enumerateBindings / rankBindings / pickBinding
// (taco/index_notation/autoschedule.h).
//
// The autoschedule.* tests only enumerate and rank, so they need no external
// library. interface.autoscheduleSpMMMkl and interface.autoscheduleSpMMCuda
// compile and run every candidate, so they run with the mkl and cuda
// providers (test/run_provider_tests.sh).

#include <set>
#include <string>
#include <vector>

#include "test.h"
#include "taco/tensor.h"
#include "taco/index_notation/index_notation.h"
#include "taco/index_notation/autoschedule.h"
#include "taco/accelerator_interface/cblas_interface.h"
#include "taco/accelerator_interface/cuda_interface.h"
#include "taco/accelerator_interface/mkl_interface.h"

using namespace taco;

namespace {

const int NUM_I = 24, NUM_J = 16, NUM_K = 8;

// A(i,k) = B(i,j) * C(j,k) with B in CSR, the kernel in the SpMM schedule log.
struct SpMM {
  Tensor<float> A{"A", {NUM_I, NUM_K}, {Dense, Dense}, 0};
  Tensor<float> B{"B", {NUM_I, NUM_J}, CSR};
  Tensor<float> C{"C", {NUM_J, NUM_K}, {Dense, Dense}};
  IndexVar i{"i"}, j{"j"}, k{"k"};

  SpMM() {
    srand(4357);
    for (int i = 0; i < NUM_I; i++) {
      for (int j = 0; j < NUM_J; j++) {
        float r = (float) rand() / (float) RAND_MAX;
        if (r < .3) B.insert({i, j}, (float) ((int) (r * 10)));
      }
    }
    for (int j = 0; j < NUM_J; j++) {
      for (int k = 0; k < NUM_K; k++) {
        C.insert({j, k}, (float) ((j + 2 * k) % 5));
      }
    }
    B.pack();
    C.pack();
    A(i, k) = B(i, j) * C(j, k);
  }

  Tensor<float> expected() {
    Tensor<float> E("E", {NUM_I, NUM_K}, {Dense, Dense});
    E(i, k) = B(i, j) * C(j, k);
    E.compile();
    E.assemble();
    E.compute();
    return E;
  }
};

std::vector<FunctionInterface> spmmInterfaces() {
  return {new SparseMklMM(), new SparseMklMMFull(), new CudaSpMM(), new CudaSpMMFull()};
}

std::multiset<std::string> describeAll(const std::vector<BindingCandidate>& candidates) {
  std::multiset<std::string> descriptions;
  for (auto& c : candidates) descriptions.insert(c.describe());
  return descriptions;
}

bool hasCandidate(const std::vector<BindingCandidate>& candidates, const std::string& function,
                  bool inPlace) {
  for (auto& c : candidates) {
    if (c.bindings.size() == 1 && c.bindings[0].functionName() == function &&
        c.bindings[0].inPlace == inPlace) {
      return true;
    }
  }
  return false;
}

// Compiles and runs `candidate` into a fresh output and checks it against TACO.
void checkCandidate(SpMM& spmm, const BindingCandidate& candidate) {
  SCOPED_TRACE(candidate.describe());
  spmm.A.compile(candidate.stmt);
  spmm.A.assemble();
  spmm.A.compute();
  ASSERT_TENSOR_EQ(spmm.expected(), spmm.A);
}

}

TEST(autoschedule, spmmCandidates) {
  SpMM spmm;
  auto candidates = enumerateBindings(spmm.A.getAssignment(), spmmInterfaces());
  for (auto& c : candidates) std::cout << "  " << c << std::endl;

  ASSERT_FALSE(candidates.empty());
  EXPECT_FALSE(candidates[0].isBound());
  // Each interface in the mode it supports, and never the other one.
  EXPECT_TRUE(hasCandidate(candidates, "mkl_sparse_s_mm_internal", false));
  EXPECT_TRUE(hasCandidate(candidates, "cuda_spmm", false));
  EXPECT_TRUE(hasCandidate(candidates, "mkl_sparse_s_mm_full_internal", true));
  EXPECT_TRUE(hasCandidate(candidates, "cuda_spmm_full", true));
  EXPECT_FALSE(hasCandidate(candidates, "mkl_sparse_s_mm_internal", true));
  EXPECT_FALSE(hasCandidate(candidates, "mkl_sparse_s_mm_full_internal", false));
  EXPECT_FALSE(hasCandidate(candidates, "cuda_spmm_full", false));

  // No duplicates.
  auto descriptions = describeAll(candidates);
  EXPECT_EQ(descriptions.size(), std::set<std::string>(descriptions.begin(), descriptions.end()).size());
}

TEST(autoschedule, spmmNoMatchLeavesOnlyUnbound) {
  SpMM spmm;
  // MatrixMultiply wants a dense B, so nothing binds a CSR B.
  auto candidates = enumerateBindings(spmm.A.getAssignment(), {new MatrixMultiply()});
  ASSERT_EQ(1u, candidates.size());
  EXPECT_FALSE(candidates[0].isBound());
}

TEST(autoschedule, duplicateInterfacesCountOnce) {
  SpMM spmm;
  FunctionInterface mkl = new SparseMklMMFull();
  auto once = enumerateBindings(spmm.A.getAssignment(), {mkl});
  auto twice = enumerateBindings(spmm.A.getAssignment(), {mkl, mkl});
  EXPECT_EQ(once.size(), twice.size());
}

TEST(autoschedule, rankByLambda) {
  SpMM spmm;
  auto candidates = enumerateBindings(spmm.A.getAssignment(), spmmInterfaces());

  // Structural: in place on the host first, then TACO, temporaries after.
  BindingCandidate best = pickBinding(candidates, structuralBindingScore);
  EXPECT_TRUE(best.calls("mkl_sparse_s_mm_full_internal"));

  auto ranked = rankBindings(candidates, structuralBindingScore);
  ASSERT_EQ(candidates.size(), ranked.size());
  EXPECT_TRUE(ranked[0].calls("mkl_sparse_s_mm_full_internal"));
  EXPECT_FALSE(ranked[1].isBound());
  EXPECT_TRUE(ranked.back().numGPUBindings() > 0 && ranked.back().numTemporaryBindings() > 0);

  // Any lambda works, e.g. "data already on the GPU: prefer the device".
  best = pickBinding(candidates, [](const BindingCandidate& c) {
    return -10.0 * c.numGPUBindings() + c.numTemporaryBindings();
  });
  EXPECT_TRUE(best.calls("cuda_spmm_full"));

  // Ties keep enumeration order, so a constant score picks the unbound statement.
  best = pickBinding(candidates, [](const BindingCandidate&) { return 0.0; });
  EXPECT_FALSE(best.isBound());
}

// Two GEMMs: each can be bound on its own, or both together.
TEST(autoschedule, twoGemmsEveryCombinationComputes) {
  const int N = 16;
  Tensor<float> A("A", {N, N}, {Dense, Dense}, 0);
  Tensor<float> B("B", {N, N}, {Dense, Dense}), C("C", {N, N}, {Dense, Dense});
  Tensor<float> D("D", {N, N}, {Dense, Dense}), E("E", {N, N}, {Dense, Dense});
  for (int x = 0; x < N; x++) {
    for (int y = 0; y < N; y++) {
      B.insert({x, y}, (float) ((x + y) % 3));
      C.insert({x, y}, (float) ((x * y) % 5));
      D.insert({x, y}, (float) ((x + 2 * y) % 4));
      E.insert({x, y}, (float) ((2 * x + y) % 3));
    }
  }
  B.pack(); C.pack(); D.pack(); E.pack();
  IndexVar i("i"), j("j"), k("k"), l("l");
  A(i, k) = sum(j, B(i, j) * C(j, k)) + sum(l, D(i, l) * E(l, k));
  Tensor<float> expected("expected", {N, N}, {Dense, Dense});
  expected(i, k) = sum(j, B(i, j) * C(j, k)) + sum(l, D(i, l) * E(l, k));
  expected.compile();
  expected.assemble();
  expected.compute();

  auto candidates = enumerateBindings(A.getAssignment(), {new MatrixMultiply()});
  size_t maxBindings = 0;
  for (auto& c : candidates) {
    std::cout << "  " << c << std::endl;
    maxBindings = std::max(maxBindings, c.bindings.size());
  }
  // Unbound, either GEMM alone, both.
  EXPECT_EQ(4u, candidates.size());
  EXPECT_EQ(2u, maxBindings);

  for (auto& c : candidates) {
    SCOPED_TRACE(c.describe());
    A.compile(c.stmt);
    A.assemble();
    A.compute();
    ASSERT_TENSOR_EQ(expected, A);
  }
}

TEST(autoschedule, unboundCandidateComputes) {
  SpMM spmm;
  auto candidates = enumerateBindings(spmm.A.getAssignment(), spmmInterfaces());
  checkCandidate(spmm, candidates[0]);
}

TEST(interface, autoscheduleSpMMMkl) {
  SpMM spmm;
  auto candidates = enumerateBindings(spmm.A.getAssignment(),
                                      {new SparseMklMM(), new SparseMklMMFull()});
  ASSERT_GE(candidates.size(), 3u);
  for (auto& c : candidates) checkCandidate(spmm, c);
}

TEST(interface, autoscheduleSpMMCuda) {
  SpMM spmm;
  auto candidates = enumerateBindings(spmm.A.getAssignment(),
                                      {new CudaSpMM(), new CudaSpMMFull()});
  ASSERT_GE(candidates.size(), 3u);
  for (auto& c : candidates) checkCandidate(spmm, c);
}
