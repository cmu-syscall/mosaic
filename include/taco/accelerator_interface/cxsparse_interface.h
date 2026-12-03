#ifndef CXSPARSE_INTERFACE_H
#define CXSPARSE_INTERFACE_H

#include "taco/accelerator_notation/accel_interface.h"
#include "taco/accelerator_notation/accelerator_notation.h"
#include "taco/index_notation/index_notation.h"

namespace taco {

class CXSparseAdd : public AbstractFunctionInterface {
public:
    CXSparseAdd()
        : x(Type(Float32, {Dimension(), Dimension()}), CSR),
          y(Type(Float32, {Dimension(), Dimension()}), CSR),
          z(Type(Float32, {Dimension(), Dimension()}), Format{Dense, Dense}) {}

    AcceleratorStmt getStmt() const override { return z(i, j) = x(i, j) + y(i, j); }
    std::vector<Argument> getArguments() const override {
        return {new TensorName(x), new TensorName(y), new TensorObjectArg(z)};
    }
    std::string getReturnType() const override { return "void"; }
    std::string getFunctionName() const override { return "mosaic_cxsparse_spadd"; }

private:
    TensorObject x, y, z;
    IndexVar i, j;
};

}

#endif
