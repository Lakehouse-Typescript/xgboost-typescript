// Math functions of V8 for the reference library, loaded with LD_PRELOAD.
//
// The last digit of functions such as `exp` depends on the C library. With the implementation Node.js
// uses on both sides, every remaining difference comes from the code under test.
//
// `erf` and `lgamma` are a C++ version of `src/math/special.ts`, based on FreeBSD's msun:
//
// ====================================================
// Copyright (C) 1993 by Sun Microsystems, Inc. All rights reserved.
//
// Developed at SunPro, a Sun Microsystems, Inc. business.
// Permission to use, copy, modify, and distribute this
// software is freely granted, provided that this notice
// is preserved.
// ====================================================
#include "ieee754.cc"
namespace v8math = v8::base::ieee754;

/** Evaluates `c[0] + c[1] x + c[2] x^2 + ...`. */
template <int N>
static double poly(double x, const double (&c)[N]) {
  double r = c[N - 1];
  for (int i = N - 2; i >= 0; --i) r = c[i] + x * r;
  return r;
}

/** `x` with the lower half of its bits cleared. */
static double highWord(double x) {
  uint64_t b;
  memcpy(&b, &x, 8);
  b &= 0xffffffff00000000ull;
  memcpy(&x, &b, 8);
  return x;
}

static const double ERX = 8.45062911510467529297e-1;
static const double EFX = 1.28379167095512586316e-1;
static const double EFX8 = 1.02703333676410069053;
static const double PP[] = {1.28379167095512558561e-1, -3.25042107247001499370e-1, -2.84817495755985104766e-2, -5.77027029648944159157e-3, -2.37630166566501626084e-5};
static const double QQ[] = {1, 3.97917223959155352819e-1, 6.50222499887672944485e-2, 5.08130628187576562776e-3, 1.32494738004321644526e-4, -3.96022827877536812320e-6};
static const double PA[] = {-2.36211856075265944077e-3, 4.14856118683748331666e-1, -3.72207876035701323847e-1, 3.18346619901161753674e-1, -1.10894694282396677476e-1, 3.54783043256182359371e-2, -2.16637559486879084300e-3};
static const double QA[] = {1, 1.06420880400844228286e-1, 5.40397917702171048937e-1, 7.18286544141962662868e-2, 1.26171219808761642112e-1, 1.36370839120290507362e-2, 1.19844998467991074170e-2};
static const double RA[] = {-9.86494403484714822705e-3, -6.93858572707181764372e-1, -1.05586262253232909814e1, -6.23753324503260060396e1, -1.62396669462573470355e2, -1.84605092906711035994e2, -8.12874355063065934246e1, -9.81432934416914548592};
static const double SA[] = {1, 1.96512716674392571292e1, 1.37657754143519042600e2, 4.34565877475229228821e2, 6.45387271733267880336e2, 4.29008140027567833386e2, 1.08635005541779435134e2, 6.57024977031928170135, -6.04244152148580987438e-2};
static const double RB[] = {-9.86494292470009928597e-3, -7.99283237680523006574e-1, -1.77579549177547519889e1, -1.60636384855821916062e2, -6.37566443368389627722e2, -1.02509513161107724954e3, -4.83519191608651397019e2};
static const double SB[] = {1, 3.03380607434824582924e1, 3.25792512996573918826e2, 1.53672958608443695994e3, 3.19985821950859553908e3, 2.55305040643316442583e3, 4.74528541206955367215e2, -2.24409524465858183362e1};

/** Error function. */
static double my_erf(double x) {
  if (x != x) return __builtin_nan("");
  const double ax = __builtin_fabs(x);
  const double sign = x < 0 ? -1 : 1;
  if (ax == INFINITY) return sign;
  if (ax < 0.84375) {
    if (ax < 3.7252902984619140625e-9) {
      return ax < 2.848094538889218e-306 ? 0.125 * (8 * x + EFX8 * x) : x + EFX * x;
    }
    const double z = x * x;
    return x + x * (poly(z, PP) / poly(z, QQ));
  }
  if (ax < 1.25) {
    const double s = ax - 1;
    return sign * (ERX + poly(s, PA) / poly(s, QA));
  }
  if (ax >= 6) return sign;
  const double s = 1 / (ax * ax);
  const double ratio = ax < 1 / 0.35 ? poly(s, RA) / poly(s, SA) : poly(s, RB) / poly(s, SB);
  const double z = highWord(ax);
  const double r = v8math::exp(-z * z - 0.5625) * v8math::exp((z - ax) * (z + ax) + ratio);
  return sign * (1 - r / ax);
}

static const double A0 = 7.72156649015328655494e-2;
static const double A1 = 3.22467033424113591611e-1;
static const double A2 = 6.73523010531292681824e-2;
static const double A3 = 2.05808084325167332806e-2;
static const double A4 = 7.38555086081402883957e-3;
static const double A5 = 2.89051383673415629091e-3;
static const double A6 = 1.19270763183362067845e-3;
static const double A7 = 5.10069792153511336608e-4;
static const double A8 = 2.20862790713908385557e-4;
static const double A9 = 1.08011567247583939954e-4;
static const double A10 = 2.52144565451257326939e-5;
static const double A11 = 4.48640949618915160150e-5;
static const double TC = 1.46163214496836224576;
static const double TF = -1.21486290535849611461e-1;
static const double TT = -3.63867699703950536541e-18;
static const double T0 = 4.83836122723810047042e-1;
static const double T1 = -1.47587722994593911752e-1;
static const double T2 = 6.46249402391333854778e-2;
static const double T3 = -3.27885410759859649565e-2;
static const double T4 = 1.79706750811820387126e-2;
static const double T5 = -1.03142241298341437450e-2;
static const double T6 = 6.10053870246291332635e-3;
static const double T7 = -3.68452016781138256760e-3;
static const double T8 = 2.25964780900612472250e-3;
static const double T9 = -1.40346469989232843813e-3;
static const double T10 = 8.81081882437654011382e-4;
static const double T11 = -5.38595305356740546715e-4;
static const double T12 = 3.15632070903625950361e-4;
static const double T13 = -3.12754168375120860518e-4;
static const double T14 = 3.35529192635519073543e-4;
static const double U[] = {-7.72156649015328655494e-2, 6.32827064025093366517e-1, 1.45492250137234768737, 9.77717527963372745603e-1, 2.28963728064692451092e-1, 1.33810918536787660377e-2};
static const double V[] = {1, 2.45597793713041134822, 2.12848976379893395361, 7.69285150456672783825e-1, 1.04222645593369134254e-1, 3.21709242282423911810e-3};
static const double S[] = {-7.72156649015328655494e-2, 2.14982415960608852501e-1, 3.25778796408930981787e-1, 1.46350472652464452805e-1, 2.66422703033638609560e-2, 1.84028451407337715652e-3, 3.19475326584100867617e-5};
static const double R[] = {1, 1.39200533467621045958, 7.21935547567138069525e-1, 1.71933865632803078993e-1, 1.86459191715652901344e-2, 7.77942496381893596434e-4, 7.32668430744625636189e-6};
static const double W1[] = {8.33333333333329678849e-2, -2.77777777728775536470e-3, 7.93650558643019558500e-4, -5.95187557450339963135e-4, 8.36339918996282139126e-4, -1.63092934096575273989e-3};
static const double W[] = {4.18938533204672725052e-1, 8.33333333333329678849e-2, -2.77777777728775536470e-3, 7.93650558643019558500e-4, -5.95187557450339963135e-4, 8.36339918996282139126e-4, -1.63092934096575273989e-3};

static const double SIN[] = {-1.66666666666666324348e-1, 8.33333333332248946124e-3, -1.98412698298579493134e-4, 2.75573137070700676789e-6, -2.50507602534068634195e-8, 1.58969099521155010221e-10};
static const double COS[] = {4.16666666666666019037e-2, -1.38888888888741095749e-3, 2.48015872894767294178e-5, -2.75573143513906633035e-7, 2.08757232129817482790e-9, -1.13596475577881948265e-11};

/** Absolute value of sin(pi x). */
static double sinPi(double x) {
  const double part = x - __builtin_floor(x);
  const double near = part < 1 - part ? part : 1 - part;
  if (near <= 0.25) {
    const double a = M_PI * near;
    return a + a * a * a * poly(a * a, SIN);
  }
  const double a = M_PI * (0.5 - near);
  const double z = a * a;
  return 1 - (0.5 * z - z * z * poly(z, COS));
}

/** Natural logarithm of the absolute value of the gamma function. */
static double positive(double x);
static double my_lgamma(double x) {
  if (x != x) return __builtin_nan("");
  if (x == INFINITY || x == -INFINITY) return INFINITY;
  const double ax = __builtin_fabs(x);
  if (ax < 8.470329472543003e-22) return ax == 0 ? INFINITY : -v8math::log(ax);
  double reflection = 0;
  if (x < 0) {
    if (x==__builtin_floor(x)) return INFINITY;
    reflection = v8math::log(M_PI / (sinPi(ax) * ax));
  }
  const double v = positive(ax);
  return x < 0 ? reflection - v : v;
}

static double positive(double x) {
  if (x == 1 || x == 2) return 0;
  if (x < 2) {
    double r = 0;
    double y;
    int kind;
    if (x <= 0.9) {
      r = -v8math::log(x);
      if (x >= 0.7316321449683623) (y = 1 - x), (kind = 0);
      else if (x >= 0.23163214496836226) (y = x - (TC - 1)), (kind = 1);
      else (y = x), (kind = 2);
    } else if (x >= 1.7316321449683623) (y = 2 - x), (kind = 0);
    else if (x >= 1.2316321449683623) (y = x - TC), (kind = 1);
    else (y = x - 1), (kind = 2);
    if (kind == 0) {
      const double z = y * y;
      const double p1 = A0 + z * (A2 + z * (A4 + z * (A6 + z * (A8 + z * A10))));
      const double p2 = z * (A1 + z * (A3 + z * (A5 + z * (A7 + z * (A9 + z * A11)))));
      return r + (y * p1 + p2 - 0.5 * y);
    }
    if (kind == 1) {
      const double z = y * y;
      const double w = z * y;
      const double p1 = T0 + w * (T3 + w * (T6 + w * (T9 + w * T12)));
      const double p2 = T1 + w * (T4 + w * (T7 + w * (T10 + w * T13)));
      const double p3 = T2 + w * (T5 + w * (T8 + w * (T11 + w * T14)));
      return r + (TF + (z * p1 - (TT - w * (p2 + y * p3))));
    }
    return r + (-0.5 * y + (y * poly(y, U)) / poly(y, V));
  }
  if (x < 8) {
    const int i = (int)x;
    const double y = x - i;
    double r = 0.5 * y + (y * poly(y, S)) / poly(y, R);
    double z = 1;
    for (int k = i - 1; k >= 2; --k) z *= y + k;
    if (i > 2) r += v8math::log(z);
    return r;
  }
  if (x < 288230376151711744) {
    const double t = v8math::log(x);
    const double z = 1 / x;
    const double y = z * z;
    const double w = W[0] + z * poly(y, W1);
    return (x - 0.5) * (t - 1) + w;
  }
  return x * (v8math::log(x) - 1);
}

#define EXPORT extern "C" __attribute__((visibility("default")))
EXPORT double exp(double x) noexcept { return v8math::exp(x); }
EXPORT double log(double x) noexcept { return v8math::log(x); }
EXPORT double log2(double x) noexcept { return v8math::log2(x); }
EXPORT double pow(double x, double y) noexcept { return v8math::pow(x, y); }
EXPORT double cos(double x) noexcept { return v8math::cos(x); }
EXPORT double expm1(double x) noexcept { return v8math::expm1(x); }
EXPORT double log1p(double x) noexcept { return v8math::log1p(x); }
EXPORT float log1pf(float x) noexcept { return static_cast<float>(v8math::log1p(x)); }
EXPORT float expm1f(float x) noexcept { return static_cast<float>(v8math::expm1(x)); }
EXPORT float tanhf(float x) noexcept { return static_cast<float>(v8math::tanh(x)); }
EXPORT double erf(double x) noexcept { return my_erf(x); }
EXPORT double lgamma(double x) noexcept { return my_lgamma(x); }
