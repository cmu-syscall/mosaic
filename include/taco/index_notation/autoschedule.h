#ifndef TACO_INDEX_NOTATION_AUTOSCHEDULE_H
#define TACO_INDEX_NOTATION_AUTOSCHEDULE_H

// A first step toward an autoscheduler: list every way to bind the
// subexpressions of a statement to external functions, then order that list
// with a heuristic and take the first entry.
//
//   std::vector<BindingCandidate> candidates =
//       enumerateBindings(A.getAssignment(), {new SparseMklMM(), new SparseMklMMFull(),
//                                             new CudaSpMM(), new CudaSpMMFull()});
//   BindingCandidate best = pickBinding(candidates, [&](const BindingCandidate& c) {
//     return c.numGPUBindings() * 100.0 + c.numTemporaryBindings() * 10.0 + !c.isBound();
//   });
//   A.compile(best.stmt);
//
// Only bindings are chosen here (the paper's bind/map, the code's accelerate).
// No other scheduling directive is applied: the candidate statements are
// concrete index notation that can still be scheduled before compiling.

#include <functional>
#include <ostream>
#include <string>
#include <vector>

#include "taco/index_notation/index_notation.h"
#include "taco/accelerator_notation/accel_interface.h"

namespace taco {

/// One subexpression bound to one external function.
struct Binding {
  FunctionInterface interface;
  /// The bound subexpression, as it appears in the statement it was matched in.
  IndexExpr expr;
  /// The call writes the statement's output directly (accelerate with
  /// fullStmt=true). Otherwise it writes a temporary that is copied into the
  /// output afterward.
  bool inPlace = false;

  std::string functionName() const;
  bool runsOnGPU() const;
};

/// One way of binding a statement. A candidate with no bindings is the
/// statement left entirely to TACO.
struct BindingCandidate {
  /// Concrete index notation with the bindings applied.
  IndexStmt stmt;
  std::vector<Binding> bindings;

  bool isBound() const { return !bindings.empty(); }
  int numGPUBindings() const;
  /// Bindings that write a temporary instead of the output (each adds an
  /// allocation, a zero-fill and a copy loop around the call).
  int numTemporaryBindings() const;
  /// True if some binding calls the function with this name (the C name from
  /// getFunctionName(), e.g. "mkl_sparse_s_mm_full_internal").
  bool calls(const std::string& functionName) const;
  /// Short description, e.g. "mkl_sparse_s_mm_full_internal[in place](B(i,j) * C(j,k))".
  std::string describe() const;
};

std::ostream& operator<<(std::ostream&, const BindingCandidate&);

/// Lists the ways to bind subexpressions of `stmt` to `interfaces`:
///
///  - the unbound statement (always first);
///  - for each equivalent rewrite of the statement (the same rewrites
///    autoAccelerate searches, up to `rewriteDepth`), every set of
///    non-overlapping subexpressions that each match an interface, bound
///    into temporaries, as autoAccelerate does;
///  - for each interface with writesOutputTensor(), the whole statement bound
///    in place, as accelerate(f, rhs, /*fullStmt=*/true) does.
///
/// `stmt` is an assignment in index or reduction notation, e.g.
/// A.getAssignment(). Matching follows autoAccelerate: operators and formats
/// must match exactly (hasPreciseMatch), and an interface with constraints is
/// kept only if the SMT check finds them satisfiable. Candidates that bind
/// the same subexpressions to the same functions are kept once, from the
/// least rewritten statement. At most `maxCandidates` candidates are
/// returned.
std::vector<BindingCandidate> enumerateBindings(IndexStmt stmt,
                                                const std::vector<FunctionInterface>& interfaces,
                                                int rewriteDepth = 2,
                                                size_t maxCandidates = 256);

/// A heuristic gives each candidate a score. Lower is better.
using BindingHeuristic = std::function<double(const BindingCandidate&)>;

/// Sorts candidates by heuristic score, lowest first. Ties keep the order of
/// `candidates` (so the unbound statement wins ties against bindings).
std::vector<BindingCandidate> rankBindings(std::vector<BindingCandidate> candidates,
                                           const BindingHeuristic& heuristic);

/// The candidate with the lowest score.
BindingCandidate pickBinding(const std::vector<BindingCandidate>& candidates,
                             const BindingHeuristic& heuristic);

/// A heuristic that needs no information about the inputs. In order of
/// priority: avoid GPU bindings (their wrappers move every operand across
/// PCIe on every call), avoid temporaries (allocation, zero-fill and copy of
/// the output), then prefer a binding to no binding. On the SpMM sweep in
/// the SpMM schedule log this picks the best option at 24 of 27 points.
double structuralBindingScore(const BindingCandidate& candidate);

}
#endif
