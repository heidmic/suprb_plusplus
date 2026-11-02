// SupRB C++ — platform-independent elementary functions.
//
// std::exp, std::log, std::log1p and std::lgamma come from the C runtime and
// are not required to be correctly rounded: glibc, MSVC's UCRT and Apple's libm
// can differ in the last bit. In an evolutionary algorithm such a one-ulp
// difference can flip a comparison and send the whole run down another path,
// so a fixed seed would no longer give the same model on every platform.
//
// The functions below use only IEEE-754 basic operations (+, -, *, /, sqrt)
// and exact helpers (frexp, ldexp, floor), which are bit-identical everywhere
// as long as the compiler does not contract a*b+c into an FMA (the build files
// pass -ffp-contract=off / /fp:precise). exp and log follow fdlibm (error
// < 1 ulp); log1p and lgamma are built on top of them.
#pragma once

#include <cmath>
#include <limits>

namespace suprb {
namespace pmath {

/// e^x (fdlibm e_exp.c).
inline double exp(double x) {
    if (std::isnan(x)) return x;
    if (x > 709.782712893383973096) return std::numeric_limits<double>::infinity();
    if (x < -745.13321910194110842) return 0.0;
    if (std::fabs(x) < 0x1.0p-28) return 1.0 + x;

    constexpr double ln2_hi = 6.93147180369123816490e-01;
    constexpr double ln2_lo = 1.90821492927058770002e-10;
    constexpr double inv_ln2 = 1.44269504088896338700e+00;
    constexpr double P1 = 1.66666666666666019037e-01;
    constexpr double P2 = -2.77777777770155933842e-03;
    constexpr double P3 = 6.61375632143793436117e-05;
    constexpr double P4 = -1.65339022054652515390e-06;
    constexpr double P5 = 4.13813679705723846039e-08;

    // x = k*ln2 + r, |r| <= ln2/2
    const double k = std::floor(x * inv_ln2 + 0.5);
    const double hi = x - k * ln2_hi;
    const double lo = k * ln2_lo;
    const double r = hi - lo;
    const double t = r * r;
    const double c = r - t * (P1 + t * (P2 + t * (P3 + t * (P4 + t * P5))));
    const double y = 1.0 - ((lo - (r * c) / (2.0 - c)) - hi);
    return std::ldexp(y, static_cast<int>(k));  // exact scaling by 2^k
}

/// Natural logarithm (fdlibm e_log.c).
inline double log(double x) {
    if (std::isnan(x) || x < 0.0) return std::numeric_limits<double>::quiet_NaN();
    if (x == 0.0) return -std::numeric_limits<double>::infinity();
    if (std::isinf(x)) return x;

    constexpr double ln2_hi = 6.93147180369123816490e-01;
    constexpr double ln2_lo = 1.90821492927058770002e-10;
    constexpr double Lg1 = 6.666666666666735130e-01;
    constexpr double Lg2 = 3.999999999940941908e-01;
    constexpr double Lg3 = 2.857142874366239149e-01;
    constexpr double Lg4 = 2.222219843214978396e-01;
    constexpr double Lg5 = 1.818357216161805012e-01;
    constexpr double Lg6 = 1.531383769920937332e-01;
    constexpr double Lg7 = 1.479819860511658591e-01;

    // x = m * 2^e with m in [sqrt(2)/2, sqrt(2)); frexp/ldexp are exact.
    int e = 0;
    double m = std::frexp(x, &e);  // m in [0.5, 1)
    if (m < 0.70710678118654752440) {
        m *= 2.0;
        --e;
    }
    const double f = m - 1.0;
    const double s = f / (2.0 + f);
    const double z = s * s;
    const double w = z * z;
    const double t1 = w * (Lg2 + w * (Lg4 + w * Lg6));
    const double t2 = z * (Lg1 + w * (Lg3 + w * (Lg5 + w * Lg7)));
    const double R = t2 + t1;
    const double hfsq = 0.5 * f * f;
    const double k = static_cast<double>(e);
    return k * ln2_hi - ((hfsq - (s * (hfsq + R) + k * ln2_lo)) - f);
}

/// log(1 + x), accurate for small |x| (Goldberg's correction).
inline double log1p(double x) {
    if (std::isnan(x)) return x;
    if (x == -1.0) return -std::numeric_limits<double>::infinity();
    if (x < -1.0) return std::numeric_limits<double>::quiet_NaN();
    const double u = 1.0 + x;
    if (u == 1.0) return x;
    if (std::isinf(u)) return u;
    return log(u) * (x / (u - 1.0));
}

/// log|Gamma(x)| for x > 0: recurrence up to x >= 16, then Stirling's series
/// (relative error ~1e-15). Non-positive arguments are not needed by SupRB and
/// return NaN (poles: +inf).
inline double lgamma(double x) {
    if (std::isnan(x)) return x;
    if (std::isinf(x)) return std::numeric_limits<double>::infinity();
    if (x <= 0.0) {
        if (x == std::floor(x)) return std::numeric_limits<double>::infinity();
        return std::numeric_limits<double>::quiet_NaN();
    }
    if (x == 1.0 || x == 2.0) return 0.0;
    double shift = 0.0;  // sum of log(x + i) removed by the recurrence
    double prod = 1.0;
    while (x < 16.0) {
        prod *= x;
        x += 1.0;
        if (prod > 1e250) {
            shift += log(prod);
            prod = 1.0;
        }
    }
    shift += log(prod);
    constexpr double half_log_2pi = 0.91893853320467274178;
    const double inv = 1.0 / x;
    const double inv2 = inv * inv;
    const double series =
        inv * (1.0 / 12.0 -
               inv2 * (1.0 / 360.0 - inv2 * (1.0 / 1260.0 - inv2 * (1.0 / 1680.0 - inv2 * (1.0 / 1188.0)))));
    return (x - 0.5) * log(x) - x + half_log_2pi + series - shift;
}

}  // namespace pmath
}  // namespace suprb
