#include <cmath>
#include <string>
#include <vector>

#include "suprb/task.hpp"

namespace suprb {

void check_class_codes(const Vector& y, uint32_t n_classes, const std::string& where) {
    for (size_t i = 0; i < y.size(); ++i) {
        const double v = y[i];
        if (!(v >= 0.0) || v != std::floor(v) || v >= static_cast<double>(n_classes))
            throw std::invalid_argument(where + ": classification targets must be class codes 0.." +
                                        std::to_string(n_classes > 0 ? n_classes - 1 : 0) + " (row " +
                                        std::to_string(i) + ")");
    }
}

Vector argmax_rows(const Matrix& P) {
    Vector out(P.rows, 0.0);
    for (size_t i = 0; i < P.rows; ++i) {
        const double* p = P.row(i);
        size_t best = 0;
        for (size_t k = 1; k < P.cols; ++k)
            if (p[k] > p[best]) best = k;
        out[i] = static_cast<double>(best);
    }
    return out;
}

double balanced_accuracy(const Vector& y, const Vector& pred, uint32_t n_classes) {
    if (y.size() != pred.size() || y.empty()) throw std::invalid_argument("balanced_accuracy: size mismatch or empty input");
    std::vector<size_t> total(n_classes, 0), hit(n_classes, 0);
    for (size_t i = 0; i < y.size(); ++i) {
        const auto c = static_cast<size_t>(y[i]);
        ++total[c];
        if (pred[i] == y[i]) ++hit[c];
    }
    double sum = 0.0;
    size_t present = 0;
    for (size_t c = 0; c < n_classes; ++c) {
        if (!total[c]) continue;
        sum += static_cast<double>(hit[c]) / static_cast<double>(total[c]);
        ++present;
    }
    return sum / static_cast<double>(present);
}

double brier_score(const Vector& y, const Matrix& P) {
    if (y.size() != P.rows || y.empty()) throw std::invalid_argument("brier_score: size mismatch or empty input");
    double s = 0.0;
    for (size_t i = 0; i < P.rows; ++i) {
        const double* p = P.row(i);
        const auto c = static_cast<size_t>(y[i]);
        for (size_t k = 0; k < P.cols; ++k) {
            const double d = p[k] - (k == c ? 1.0 : 0.0);
            s += d * d;
        }
    }
    return s / static_cast<double>(P.rows);
}

}  // namespace suprb
