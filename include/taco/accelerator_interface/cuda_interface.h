#ifndef CUDA_INTERFACE_H
#define CUDA_INTERFACE_H

#include "taco/index_notation/index_notation.h"
#include "taco/type.h"
#include "taco/accelerator_notation/accel_interface.h"
#include "taco/accelerator_notation/accelerator_notation.h"

using namespace taco; 

// works for sqaure!!!
class CudaSpmv : public AbstractFunctionInterface{
    public: 
        CudaSpmv() : x(TensorObject(Type(taco::Float32, {Dimension(), Dimension()}), Format{Dense, Sparse})), 
                  y(TensorObject(Type(taco::Float32, {Dimension()}), dense)),
                  s(TensorObject(Type(taco::Float32, {Dimension()}), dense)),
                  i(IndexVar()),
                  j(IndexVar()) {};
        AcceleratorStmt getStmt() const override {return y(i) = x(i, j)*s(j);}
        std::vector<Argument> getArguments() const override {return 
                                                {
                                                    new TensorName(x),
                                                    new TensorObjectArg(s),
                                                    new TensorObjectArg(y),
                                                    new DimArg(i),
                                                };}
        std::string getReturnType() const override {return "void";}
        std::string getFunctionName() const override {return "cuda_spmv";}
        bool runsOnGPU() const override {return true;}
    private: 
        TensorObject x;
        TensorObject y;
        TensorObject s;
        IndexVar i;
        IndexVar j;
};

// C = A*B on the GPU with cusparseSpMM, for CSR A and row-major dense B and
// C. Mirrors SparseMklMM (mkl_interface.h): with the default
// accelerate(..., fullStmt=false) the generated call passes C as the values
// of a dense temporary. Shapes come from the tensors, so A and B need not be
// square. Wrapper: cuda_spmm in mosaic-artifact
// tensor_algebra_systems_lib/cuda-wrappers.h.
class CudaSpMM : public AbstractFunctionInterface{
public:
    CudaSpMM() :
                    x(TensorObject(Type(taco::Float32, {Dimension(), Dimension()}),  Format{Dense, Sparse})),
                    y(TensorObject(Type(taco::Float32, {Dimension(), Dimension()}),  Format{Dense, Dense})),
                    z(TensorObject(Type(taco::Float32, {Dimension(), Dimension()}),  Format{Dense, Dense})),
                    i(IndexVar()),
                    j(IndexVar()),
                    k(IndexVar()) {};

        AcceleratorStmt getStmt() const override {return z(i, k) = x(i, j) * y(j, k);}
        std::vector<Argument> getArguments() const override {
                                                return
                                                {
                                                    new DimArg(i),
                                                    new TensorName(x),
                                                    new TensorName(y),
                                                    new TensorName(z),
                                                };}

        std::string getReturnType() const override {return "void";}
        std::string getFunctionName() const override {return "cuda_spmm";}
        bool runsOnGPU() const override {return true;}
    private:
        TensorObject x;
        TensorObject y;
        TensorObject z;
        IndexVar i;
        IndexVar j;
        IndexVar k;
};

// CudaSpMM for accelerate(..., fullStmt=true): the output is passed as a
// tensor, so cuSPARSE writes into it directly instead of into a temporary
// (like SparseMklMMFull).
class CudaSpMMFull : public CudaSpMM {
public:
    std::string getFunctionName() const override {return "cuda_spmm_full";}
    bool writesOutputTensor() const override {return true;}
};

#endif
