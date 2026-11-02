// SupRB C++ — ridge regression of the rules' local models.
#include <cmath>
#include <stdexcept>

#include "suprb/ridge.hpp"

namespace suprb {

namespace {

// All matrices are n x n, row-major. The arithmetic order of every loop below
// is part of the reproducibility contract (results are compared bit-for-bit
// against earlier builds), so keep it when touching this code.

/// Cholesky factorisation A = L L^T. Returns false if A is not (numerically)
/// positive definite; L then is incomplete and must not be used.
bool cholesky(const std::vector<double>& A, size_t n, std::vector<double>& L) {
    L.assign(n * n, 0.0);
    for (size_t i = 0; i < n; ++i) {
        for (size_t j = 0; j <= i; ++j) {
            double s = A[i * n + j];
            for (size_t k = 0; k < j; ++k) s -= L[i * n + k] * L[j * n + k];
            if (i == j) {
                if (!(s > 0.0)) return false;  // also catches NaN
                L[i * n + i] = std::sqrt(s);
            } else {
                L[i * n + j] = s / L[j * n + j];
            }
        }
    }
    return true;
}

/// Solve L L^T x = b by forward substitution (L z = b) and back substitution (L^T x = z).
Vector cholesky_solve(const std::vector<double>& L, const Vector& b, size_t n) {
    Vector z(n), x(n);
    for (size_t i = 0; i < n; ++i) {
        double s = b[i];
        for (size_t k = 0; k < i; ++k) s -= L[i * n + k] * z[k];
        z[i] = s / L[i * n + i];
    }
    for (size_t i = n; i-- > 0;) {
        double s = z[i];
        for (size_t k = i + 1; k < n; ++k) s -= L[k * n + i] * x[k];
        x[i] = s / L[i * n + i];
    }
    return x;
}

/// Gaussian elimination with partial pivoting; a (numerically) zero pivot is
/// regularised by a tiny ridge so that a solution always exists.
Vector gauss_solve(std::vector<double> A, Vector b, size_t n) {
    for (size_t c = 0; c < n; ++c) {
        size_t p = c;
        for (size_t r = c + 1; r < n; ++r)
            if (std::abs(A[r * n + c]) > std::abs(A[p * n + c])) p = r;
        if (std::abs(A[p * n + c]) < 1e-300) {
            A[c * n + c] += 1e-10;
            p = c;
        }
        if (p != c) {
            for (size_t k = 0; k < n; ++k) std::swap(A[c * n + k], A[p * n + k]);
            std::swap(b[c], b[p]);
        }
        for (size_t r = c + 1; r < n; ++r) {
            const double f = A[r * n + c] / A[c * n + c];
            if (f == 0.0) continue;
            for (size_t k = c; k < n; ++k) A[r * n + k] -= f * A[c * n + k];
            b[r] -= f * b[c];
        }
    }
    Vector x(n);
    for (size_t i = n; i-- > 0;) {
        double s = b[i];
        for (size_t k = i + 1; k < n; ++k) s -= A[i * n + k] * x[k];
        x[i] = s / A[i * n + i];
    }
    return x;
}

/// Solve A x = b for symmetric positive (semi-)definite A. Cholesky first
/// (what sklearn's "auto" solver uses for dense data), Gaussian elimination as
/// the fallback for (near-)singular systems.
Vector solve_spd(std::vector<double> A, Vector b, size_t n) {
    std::vector<double> L;
    if (cholesky(A, n, L)) return cholesky_solve(L, b, n);
    return gauss_solve(std::move(A), std::move(b), n);
}

}  // namespace

void Ridge::fit(const Matrix& X, const Vector& y, const std::vector<uint32_t>& idx) {
    const size_t d = X.cols;
    const size_t m = idx.size();
    if (m == 0) throw std::invalid_argument("Ridge::fit: no samples");

    // Centring makes the intercept unpenalised (as in sklearn).
    Vector x_mean(d, 0.0);
    double y_mean = 0.0;
    if (fit_intercept) {
        for (uint32_t i : idx) {
            const double* r = X.row(i);
            for (size_t j = 0; j < d; ++j) x_mean[j] += r[j];
            y_mean += y[i];
        }
        for (auto& v : x_mean) v /= static_cast<double>(m);
        y_mean /= static_cast<double>(m);
    }

    // Normal equations (Xc^T Xc + alpha I) coef = Xc^T yc. Only the lower
    // triangle is accumulated, then mirrored.
    std::vector<double> A(d * d, 0.0);
    Vector b(d, 0.0);
    Vector xc(d);
    for (uint32_t i : idx) {
        const double* r = X.row(i);
        for (size_t j = 0; j < d; ++j) xc[j] = r[j] - x_mean[j];
        const double yc = y[i] - y_mean;
        for (size_t j = 0; j < d; ++j) {
            b[j] += xc[j] * yc;
            for (size_t k = 0; k <= j; ++k) A[j * d + k] += xc[j] * xc[k];
        }
    }
    for (size_t j = 0; j < d; ++j) {
        for (size_t k = 0; k < j; ++k) A[k * d + j] = A[j * d + k];
        A[j * d + j] += alpha;
    }

    coef = d ? solve_spd(std::move(A), std::move(b), d) : Vector{};
    intercept = 0.0;
    if (fit_intercept) {
        intercept = y_mean;
        for (size_t j = 0; j < d; ++j) intercept -= x_mean[j] * coef[j];
    }
}

}  // namespace suprb
