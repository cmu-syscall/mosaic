#include <benchmark/benchmark.h>
#include <cuda_runtime_api.h>
#include <cusparse.h>

#include <cmath>
#include <cstdlib>
#include <sstream>
#include <stdexcept>
#include <vector>

#include "taco/storage/file_io_mtx.h"
#include "taco/taco_tensor_t.h"
#include "taco/tensor.h"

namespace {

void check(cudaError_t status) {
  if (status != cudaSuccess) {
    throw std::runtime_error(cudaGetErrorString(status));
  }
}

void check(cusparseStatus_t status) {
  if (status != CUSPARSE_STATUS_SUCCESS) {
    throw std::runtime_error(cusparseGetErrorString(status));
  }
}

struct DeviceBuffer {
  void* data = nullptr;
  ~DeviceBuffer() {
    if (data) cudaFree(data);
  }

  void allocate(size_t bytes) {
    if (bytes != 0) {
      check(cudaMalloc(&data, bytes));
    }
  }

  void upload(const void* host, size_t bytes) {
    allocate(bytes);
    check(cudaMemcpy(data, host, bytes, cudaMemcpyHostToDevice));
  }
};

struct Sddmm {
  cusparseHandle_t handle = nullptr;
  cusparseDnMatDescr_t left = nullptr, right = nullptr;
  cusparseSpMatDescr_t result = nullptr;
  DeviceBuffer offsets, columns, leftValues, rightValues, resultValues, workspace;

  ~Sddmm() {
    if (result) cusparseDestroySpMat(result);
    if (right) cusparseDestroyDnMat(right);
    if (left) cusparseDestroyDnMat(left);
    if (handle) cusparseDestroy(handle);
  }
};

void bench_sddmm_varySparisty_cusparse(benchmark::State& state, const char* density) {
  constexpr int dim = 2000;
  try {
    const char* inputDir = std::getenv("MOSAIC_SDDMM_INPUT_DIR");
    if (!inputDir) {
      throw std::runtime_error("Run through the cuSPARSE vary-sparsity benchmark script");
    }
    auto mask = taco::readMTX(std::string(inputDir) + "/B_2000_" + density + ".mtx", taco::CSR);
    const auto* csr = mask.getTacoTensorT();
    if (csr->dimensions[0] != dim || csr->dimensions[1] != dim) {
      throw std::runtime_error("Expected a 2000 x 2000 CSR mask");
    }
    const auto* offsets = reinterpret_cast<const int32_t*>(csr->indices[1][0]);
    const auto* columns = reinterpret_cast<const int32_t*>(csr->indices[1][1]);
    const int nnz = offsets[dim];
    if (nnz == 0) {
      throw std::runtime_error("Expected a nonempty CSR mask");
    }

    // The existing workload uses i+j for both operands and a unit-valued mask.
    // Store the right operand column-major for contiguous dot product inputs.
    std::vector<float> dense(size_t(dim) * dim);
    for (int i = 0; i < dim; ++i) {
      for (int j = 0; j < dim; ++j) {
        dense[size_t(i) * dim + j] = float(i + j);
      }
    }

    Sddmm gpu;
    gpu.offsets.upload(offsets, (dim + 1) * sizeof(*offsets));
    gpu.columns.upload(columns, nnz * sizeof(*columns));
    gpu.leftValues.upload(dense.data(), dense.size() * sizeof(float));
    gpu.rightValues.upload(dense.data(), dense.size() * sizeof(float));
    gpu.resultValues.allocate(nnz * sizeof(float));
    check(cudaMemset(gpu.resultValues.data, 0, nnz * sizeof(float)));
    check(cusparseCreate(&gpu.handle));
    check(cusparseCreateDnMat(&gpu.left, dim, dim, dim, gpu.leftValues.data,
                              CUDA_R_32F, CUSPARSE_ORDER_ROW));
    check(cusparseCreateDnMat(&gpu.right, dim, dim, dim, gpu.rightValues.data,
                              CUDA_R_32F, CUSPARSE_ORDER_COL));
    check(cusparseCreateCsr(&gpu.result, dim, dim, nnz, gpu.offsets.data, gpu.columns.data,
                           gpu.resultValues.data, CUSPARSE_INDEX_32I, CUSPARSE_INDEX_32I,
                           CUSPARSE_INDEX_BASE_ZERO, CUDA_R_32F));

    constexpr auto op = CUSPARSE_OPERATION_NON_TRANSPOSE;
    constexpr auto alg = CUSPARSE_SDDMM_ALG_DEFAULT;
    const float alpha = 1.0f, beta = 0.0f;
    size_t bytes = 0;
    check(cusparseSDDMM_bufferSize(gpu.handle, op, op, &alpha, gpu.left, gpu.right,
                                  &beta, gpu.result, CUDA_R_32F, alg, &bytes));
    gpu.workspace.allocate(bytes);
    check(cusparseSDDMM_preprocess(gpu.handle, op, op, &alpha, gpu.left, gpu.right,
                                  &beta, gpu.result, CUDA_R_32F, alg, gpu.workspace.data));
    check(cudaDeviceSynchronize());

    for (auto _ : state) {
      check(cusparseSDDMM(gpu.handle, op, op, &alpha, gpu.left, gpu.right, &beta,
                         gpu.result, CUDA_R_32F, alg, gpu.workspace.data));
      check(cudaDeviceSynchronize());
    }

    // Check sampled results outside the timed region against an FP64 dot product.
    std::vector<float> result(nnz);
    check(cudaMemcpy(result.data(), gpu.resultValues.data, result.size() * sizeof(float),
                     cudaMemcpyDeviceToHost));
    int row = 0;
    for (int p : {0, nnz / 2, nnz - 1}) {
      while (p >= offsets[row + 1]) {
        ++row;
      }
      double expected = 0;
      for (int j = 0; j < dim; ++j) {
        expected += double(row + j) * (j + columns[p]);
      }
      if (!(std::abs(result[p] - expected) <= 1e-4 * expected)) {
        std::ostringstream message;
        message << "cuSPARSE SDDMM mismatch at (" << row << ", " << columns[p]
                << "): expected " << expected << ", got " << result[p];
        throw std::runtime_error(message.str());
      }
    }
  } catch (const std::exception& error) {
    state.SkipWithError(error.what());
  }
}

const char* const densities[] = {
    "0.00078125", "0.0015625", "0.003125", "0.00625", "0.0125", "0.025", "0.05", "0.1"};

const bool registered = [] {
  for (const char* density : densities) {
    const std::string name = std::string("bench_sddmm_varySparisty_cusparse/") + density;
    benchmark::RegisterBenchmark(name.c_str(), bench_sddmm_varySparisty_cusparse, density)
        ->Unit(benchmark::kMicrosecond)
        ->Iterations(1)
        ->Repetitions(10)
        ->ReportAggregatesOnly(true)
        ->UseRealTime();
  }
  return true;
}();

} // namespace
