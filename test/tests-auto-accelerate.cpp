#include <algorithm>
#include "test.h"
#include "taco/tensor.h"
#include "taco/index_notation/index_notation.h"
#include "taco/index_notation/index_notation_nodes.h"
#include "taco/accelerator_interface/cblas_interface.h"
#include "taco/accelerator_interface/gsl_interface.h"
#include "taco/accelerator_interface/tblis_interface.h"

using namespace taco;

namespace {

// Element-wise multiply. Only used to check which schedules autoAccelerate returns.
class ElemMul : public AbstractFunctionInterface {
public:
  ElemMul() : x(TensorObject(Type(taco::Float32, {Dimension(), Dimension()}), Format{Dense, Dense})),
              y(TensorObject(Type(taco::Float32, {Dimension(), Dimension()}), Format{Dense, Dense})),
              z(TensorObject(Type(taco::Float32, {Dimension(), Dimension()}), Format{Dense, Dense})) {}
  AcceleratorStmt getStmt() const override { return z(i, j) = x(i, j) * y(i, j); }
  std::vector<Argument> getArguments() const override {
    return {new DimArg(i), new DimArg(j), new TensorObjectArg(x), new TensorObjectArg(y), new TensorObjectArg(z)};
  }
  std::string getReturnType() const override { return "void"; }
  std::string getFunctionName() const override { return "elem_mul"; }
private:
  TensorObject x, y, z;
  IndexVar i, j;
};

// The functions a schedule calls, sorted.
std::vector<std::string> boundFunctions(IndexStmt stmt) {
  std::vector<std::string> names;
  match(stmt, std::function<void(const InterfaceCallNode*)>([&](const InterfaceCallNode* n) {
    names.push_back(n->codeGen.getFunctionName());
  }));
  std::sort(names.begin(), names.end());
  return names;
}

// How many schedules call exactly these functions (given sorted).
long countBinding(const std::vector<IndexStmt>& schedules, std::vector<std::string> functions) {
  return std::count_if(schedules.begin(), schedules.end(),
                       [&](IndexStmt s) { return boundFunctions(s) == functions; });
}

Format dense2 = Format{Dense, Dense};

}

TEST(autoAccelerate, alternativeLibraries) {
  Tensor<float> A("A", {16, 16}, dense2), B("B", {16, 16}, dense2), C("C", {16, 16}, dense2);
  IndexVar i("i"), j("j"), k("k");
  A(i, k) = B(i, j) * C(j, k);
  IndexStmt stmt = makeReductionNotation(A.getAssignment());

  // One schedule per library and the unbound one. B*C, C*B and their identity
  // rewrites bind the same way, so each library appears once.
  auto schedules = stmt.autoAccelerate(stmt, {new MatrixMultiply(), new GSLMM(), new TblisMultiply()});
  ASSERT_EQ(4u, schedules.size());
  ASSERT_EQ(1, countBinding(schedules, {"cblas_sgemm"}));
  ASSERT_EQ(1, countBinding(schedules, {"gsl_blas_sgemm"}));
  ASSERT_EQ(1, countBinding(schedules, {"tblis_tensor_mult"}));
  ASSERT_EQ(1, countBinding(schedules, {}));
  // concretizeAccelerated uses [0]: the first library that matches.
  ASSERT_EQ(std::vector<std::string>{"cblas_sgemm"}, boundFunctions(schedules[0]));
}

TEST(autoAccelerate, disjointTermsBindTogether) {
  Tensor<float> A("A", {16, 16}, dense2), B("B", {16, 16}, dense2), C("C", {16, 16}, dense2),
                D("D", {16, 16}, dense2), E("E", {16, 16}, dense2);
  IndexVar i("i"), j("j"), k("k");
  A(i, j) = sum(k, C(i, k) * D(k, j)) + B(i, j) * E(i, j);
  IndexStmt stmt = A.getAssignment();

  auto schedules = stmt.autoAccelerate(stmt, {new MatrixMultiply(), new ElemMul()});
  // [0] binds both terms. Other schedules bind one term, or both with a 0 * B term
  // left over from a distributed rewrite (kept: see keepsSchedulesThatDifferInFloatingPoint).
  std::vector<std::string> both = {"cblas_sgemm", "elem_mul"};
  ASSERT_EQ(both, boundFunctions(schedules[0]));
  ASSERT_LE(1, countBinding(schedules, {"cblas_sgemm"}));
  ASSERT_LE(1, countBinding(schedules, {"elem_mul"}));
  ASSERT_EQ(1, countBinding(schedules, {}));
}

TEST(autoAccelerate, keepsSchedulesThatDifferInFloatingPoint) {
  Tensor<float> A("A", {16, 16}, dense2), B("B", {16, 16}, dense2), C("C", {16, 16}, dense2),
                D("D", {16, 16}, dense2);
  IndexVar i("i"), j("j"), k("k");
  A(i, j) = B(i, j) * sum(k, C(i, k) * D(k, j));
  IndexStmt stmt = A.getAssignment();

  // Commuted and +0 / *1 forms of B * T collapse. The distributed rewrites
  // B * T + 0 * T and B * T - 0 * T stay: 0 * T is NaN where T is Inf or NaN.
  auto schedules = stmt.autoAccelerate(stmt, {new MatrixMultiply()});
  ASSERT_EQ(4u, schedules.size());
  ASSERT_EQ(3, countBinding(schedules, {"cblas_sgemm"}));
  ASSERT_EQ(1, countBinding(schedules, {}));
}

TEST(autoAccelerate, isomorphicBindings) {
  Tensor<float> A("A", {16, 16}, dense2), B("B", {16, 16}, dense2), C("C", {16, 16}, dense2);
  IndexVar i("i"), j("j"), k("k");
  IndexExpr product = B(i, j) * C(j, k);
  A(i, k) = product;
  IndexStmt stmt = A.getAssignment().concretize();

  // Each binding gets fresh index variables and temporaries, which isomorphic matches up.
  ASSERT_TRUE(isomorphic(stmt.accelerate(new MatrixMultiply(), product),
                         stmt.accelerate(new MatrixMultiply(), product)));
  // A different library is a different schedule.
  ASSERT_FALSE(isomorphic(stmt.accelerate(new MatrixMultiply(), product),
                          stmt.accelerate(new GSLMM(), product)));
}
