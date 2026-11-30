// SupRB C++ — the learning task: regression (default) or classification.
//
// Classification works on class codes 0..n_classes-1 (the Python layer encodes
// the labels). It changes three things and nothing else:
//   * local model: a rule predicts the class frequencies of its match set;
//   * rule error: the Brier score of those frequencies on the match set (it
//     drives the rule fitness, the mixing weights and rule acceptance, so it
//     plays the role of the MSE);
//   * solution error: 1 - balanced accuracy of the mixed prediction (argmax of
//     the mixed class probabilities), so the elitist and the Pareto front are
//     chosen by a metric that is insensitive to class imbalance.
// Matching, rule discovery and solution composition are the same as for regression.
#pragma once

#include <cstdint>
#include <stdexcept>
#include <string>

#include "suprb/matrix.hpp"

namespace suprb {

struct Task {
    enum class Type { Regression, Classification };
    Type type = Type::Regression;
    /// Classification: number of classes (>= 2). In SupRB::task, 0 means
    /// "largest code in y + 1"; SupRB::task_ holds the resolved value.
    uint32_t n_classes = 0;

    bool is_classification() const { return type == Type::Classification; }
    static Task regression() { return {}; }
    static Task classification(uint32_t n_classes = 0) { return {Type::Classification, n_classes}; }
};

inline std::string to_string(Task::Type t) { return t == Task::Type::Classification ? "classification" : "regression"; }
inline Task::Type task_type_from_string(const std::string& s) {
    if (s == "regression") return Task::Type::Regression;
    if (s == "classification") return Task::Type::Classification;
    throw std::invalid_argument("task must be 'regression' or 'classification', got '" + s + "'");
}

/// Checks that y holds class codes 0..n_classes-1 (throws std::invalid_argument).
void check_class_codes(const Vector& y, uint32_t n_classes, const std::string& where);

/// Row-wise argmax (ties: smallest code), as double codes.
Vector argmax_rows(const Matrix& P);

/// Mean recall over the classes that occur in y (sklearn's balanced_accuracy_score).
double balanced_accuracy(const Vector& y, const Vector& pred, uint32_t n_classes);

/// Mean over the rows of sum_k (P(i, k) - [y_i == k])^2 (multi-class Brier score, in [0, 2]).
double brier_score(const Vector& y, const Matrix& P);

}  // namespace suprb
