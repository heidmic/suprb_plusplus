#pragma once
// Pre-processing helpers for the data scaling SupRB expects: inputs min-max
// scaled to [-1, 1] and a standardised target. SupRB itself never scales data
// (as in the Python reference); these mirror sklearn's
// MinMaxScaler(feature_range=(-1, 1)) and StandardScaler so that C++ users can
// fit the scaling on the training data and apply it to new data.
#include <cmath>
#include <istream>
#include <limits>
#include <ostream>
#include <stdexcept>
#include <string>

#include "suprb/matrix.hpp"

namespace suprb {
namespace scaling {

/// Column-wise affine map of X onto [-1, 1] (sklearn MinMaxScaler semantics:
/// constant columns map to -1, values outside the training range are not clipped).
struct MinMaxScaler {
    Vector data_min, data_max;

    MinMaxScaler& fit(const Matrix& X) {
        if (X.rows == 0) throw std::invalid_argument("MinMaxScaler::fit: empty data");
        data_min.assign(X.cols, std::numeric_limits<double>::infinity());
        data_max.assign(X.cols, -std::numeric_limits<double>::infinity());
        for (size_t i = 0; i < X.rows; ++i)
            for (size_t j = 0; j < X.cols; ++j) {
                const double v = X(i, j);
                if (!std::isfinite(v)) throw std::invalid_argument("MinMaxScaler::fit: non-finite value");
                if (v < data_min[j]) data_min[j] = v;
                if (v > data_max[j]) data_max[j] = v;
            }
        return *this;
    }

    Matrix transform(const Matrix& X) const {
        if (X.cols != data_min.size()) throw std::invalid_argument("MinMaxScaler::transform: wrong number of columns");
        Matrix out = X;
        for (size_t j = 0; j < X.cols; ++j) {
            const double range = data_max[j] - data_min[j];
            const double scale = 2.0 / (range > 0.0 ? range : 1.0);
            for (size_t i = 0; i < X.rows; ++i) out(i, j) = (X(i, j) - data_min[j]) * scale - 1.0;
        }
        return out;
    }

    Matrix fit_transform(const Matrix& X) { return fit(X).transform(X); }
};

/// Standardises a target vector to zero mean and unit (population) variance;
/// a constant target gets scale 1, as in sklearn.
struct StandardScaler {
    double mean = 0.0, scale = 1.0;

    StandardScaler& fit(const Vector& y) {
        if (y.empty()) throw std::invalid_argument("StandardScaler::fit: empty data");
        double m = 0.0;
        for (double v : y) m += v;
        m /= static_cast<double>(y.size());
        double var = 0.0;
        for (double v : y) var += (v - m) * (v - m);
        const double sd = std::sqrt(var / static_cast<double>(y.size()));
        mean = m;
        scale = sd > 0.0 ? sd : 1.0;
        return *this;
    }

    Vector transform(Vector y) const {
        for (double& v : y) v = (v - mean) / scale;
        return y;
    }
    Vector inverse_transform(Vector y) const {
        for (double& v : y) v = v * scale + mean;
        return y;
    }
    Vector fit_transform(const Vector& y) { return fit(y).transform(y); }
};

/// Plain-text persistence of a fitted pair of scalers (one value per token,
/// full precision) so a model trained on scaled data can be applied to raw data.
inline void write(std::ostream& os, const MinMaxScaler& x, const StandardScaler& y) {
    os.precision(17);
    os << "suprb-scaling 1\n" << x.data_min.size() << '\n';
    for (size_t j = 0; j < x.data_min.size(); ++j) os << x.data_min[j] << ' ' << x.data_max[j] << '\n';
    os << y.mean << ' ' << y.scale << '\n';
}

inline void read(std::istream& is, MinMaxScaler& x, StandardScaler& y) {
    std::string tag;
    int version = 0;
    size_t n = 0;
    if (!(is >> tag >> version >> n) || tag != "suprb-scaling" || version != 1)
        throw std::runtime_error("scaling::read: not a suprb scaling file");
    x.data_min.assign(n, 0.0);
    x.data_max.assign(n, 0.0);
    for (size_t j = 0; j < n; ++j)
        if (!(is >> x.data_min[j] >> x.data_max[j])) throw std::runtime_error("scaling::read: truncated file");
    if (!(is >> y.mean >> y.scale) || !(y.scale > 0.0)) throw std::runtime_error("scaling::read: invalid target scaling");
}

}  // namespace scaling
}  // namespace suprb
