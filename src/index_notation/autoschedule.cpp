#include "taco/index_notation/autoschedule.h"

#include <algorithm>
#include <numeric>

#include "taco/error.h"
#include "taco/util/strings.h"

// enumerateBindings is in index_notation.cpp, next to the accelerate helpers
// it reuses.

namespace taco {

std::string Binding::functionName() const {
  return interface.getNode()->getFunctionName();
}

bool Binding::runsOnGPU() const {
  return interface.getNode()->runsOnGPU();
}

int BindingCandidate::numGPUBindings() const {
  return (int) std::count_if(bindings.begin(), bindings.end(),
                             [](const Binding& b) { return b.runsOnGPU(); });
}

int BindingCandidate::numTemporaryBindings() const {
  return (int) std::count_if(bindings.begin(), bindings.end(),
                             [](const Binding& b) { return !b.inPlace; });
}

bool BindingCandidate::calls(const std::string& functionName) const {
  return std::any_of(bindings.begin(), bindings.end(),
                     [&](const Binding& b) { return b.functionName() == functionName; });
}

std::string BindingCandidate::describe() const {
  if (bindings.empty()) return "unbound (TACO)";
  std::vector<std::string> parts;
  for (auto& b : bindings) {
    parts.push_back(b.functionName() + (b.inPlace ? "[in place]" : "[temporary]") +
                    "(" + util::toString(b.expr) + ")");
  }
  return util::join(parts, " + ");
}

std::ostream& operator<<(std::ostream& os, const BindingCandidate& candidate) {
  return os << candidate.describe();
}

std::vector<BindingCandidate> rankBindings(std::vector<BindingCandidate> candidates,
                                           const BindingHeuristic& heuristic) {
  std::vector<double> scores;
  for (auto& c : candidates) scores.push_back(heuristic(c));
  std::vector<size_t> order(candidates.size());
  std::iota(order.begin(), order.end(), 0);
  std::stable_sort(order.begin(), order.end(),
                   [&](size_t a, size_t b) { return scores[a] < scores[b]; });
  std::vector<BindingCandidate> ranked;
  for (size_t i : order) ranked.push_back(candidates[i]);
  return ranked;
}

BindingCandidate pickBinding(const std::vector<BindingCandidate>& candidates,
                             const BindingHeuristic& heuristic) {
  taco_uassert(!candidates.empty()) << "pickBinding: no candidates";
  return rankBindings(candidates, heuristic).front();
}

double structuralBindingScore(const BindingCandidate& candidate) {
  return 100.0 * candidate.numGPUBindings() +
         10.0 * candidate.numTemporaryBindings() +
         (candidate.isBound() ? 0.0 : 1.0);
}

}
