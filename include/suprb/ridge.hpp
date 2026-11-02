// SupRB C++ — local model of a rule: ridge regression with intercept.
// Equivalent to sklearn.linear_model.Ridge(alpha, fit_intercept=True): the data
// is centred, so the intercept is not penalised.
#pragma once

#include <cstdint>
#include <vector>

#include "suprb/matrix.hpp"

namespace suprb {

class Ridge {
public:
    explicit Ridge(double alpha = 0.01, bool fit_intercept = true) : alpha(alpha), fit_intercept(fit_intercept) {}

    /// Fit on the rows `idx` of X.
    void fit(const Matrix& X, const Vector& y, const std::vector<uint32_t>& idx);

    double predict_row(const double* x) const {
        double p = intercept;
        for (size_t j = 0; j < coef.size(); ++j) p += coef[j] * x[j];
        return p;
    }

    double alpha;
    bool fit_intercept;
    Vector coef;
    double intercept = 0.0;
};

}  // namespace suprb
