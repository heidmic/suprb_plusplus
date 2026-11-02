// SupRB C++ — minimal dense data containers.
#pragma once

#include <cstddef>
#include <stdexcept>
#include <string>
#include <vector>

namespace suprb {

using Vector = std::vector<double>;

/// Row-major dense matrix (n_samples x n_features).
struct Matrix {
    size_t rows = 0;
    size_t cols = 0;
    std::vector<double> data;

    Matrix() = default;
    Matrix(size_t r, size_t c, double value = 0.0) : rows(r), cols(c), data(r * c, value) {}

    static Matrix from_rows(const std::vector<std::vector<double>>& rows_in) {
        Matrix m;
        m.rows = rows_in.size();
        m.cols = rows_in.empty() ? 0 : rows_in.front().size();
        m.data.reserve(m.rows * m.cols);
        for (const auto& r : rows_in) {
            if (r.size() != m.cols) throw std::invalid_argument("Matrix::from_rows: ragged rows");
            m.data.insert(m.data.end(), r.begin(), r.end());
        }
        return m;
    }

    double* row(size_t i) { return data.data() + i * cols; }
    const double* row(size_t i) const { return data.data() + i * cols; }
    double& operator()(size_t i, size_t j) { return data[i * cols + j]; }
    double operator()(size_t i, size_t j) const { return data[i * cols + j]; }
};

/// Axis-parallel box [lower_i, upper_i] per dimension. Used both for the
/// input space and as the genotype of an interval rule (OrderedBound).
struct Bounds {
    std::vector<double> lower;
    std::vector<double> upper;

    Bounds() = default;
    explicit Bounds(size_t dims) : lower(dims, 0.0), upper(dims, 0.0) {}

    size_t dims() const { return lower.size(); }

    double volume() const {
        double v = 1.0;
        for (size_t i = 0; i < lower.size(); ++i) v *= (upper[i] - lower[i]);
        return v;
    }
};

/// Equivalent of suprb.utils.estimate_bounds: per-feature [min, max] of X.
Bounds estimate_bounds(const Matrix& X);

/// Plain mean squared error.
double mean_squared_error(const Vector& y_true, const Vector& y_pred);

}  // namespace suprb
