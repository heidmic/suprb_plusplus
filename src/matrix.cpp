#include <algorithm>
#include <stdexcept>

#include "suprb/matrix.hpp"

namespace suprb {

Bounds estimate_bounds(const Matrix& X) {
    if (X.rows == 0) throw std::invalid_argument("estimate_bounds: empty X");
    Bounds b(X.cols);
    for (size_t j = 0; j < X.cols; ++j) b.lower[j] = b.upper[j] = X(0, j);
    for (size_t i = 1; i < X.rows; ++i) {
        const double* r = X.row(i);
        for (size_t j = 0; j < X.cols; ++j) {
            b.lower[j] = std::min(b.lower[j], r[j]);
            b.upper[j] = std::max(b.upper[j], r[j]);
        }
    }
    return b;
}

double mean_squared_error(const Vector& y_true, const Vector& y_pred) {
    if (y_true.size() != y_pred.size() || y_true.empty())
        throw std::invalid_argument("mean_squared_error: size mismatch or empty input");
    double s = 0.0;
    for (size_t i = 0; i < y_true.size(); ++i) {
        const double d = y_true[i] - y_pred[i];
        s += d * d;
    }
    return s / static_cast<double>(y_true.size());
}

}  // namespace suprb
