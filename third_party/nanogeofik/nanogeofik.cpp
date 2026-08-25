// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2025 Pablo Lopez-Custodio, 2026 Nick Walker

/**
 * @file    nanogeofik.cpp
 * @brief   functions for the IK of the Franka arm.
 *
 * @details notation:
 *          - `r_PQ_O`: position vector of point P with respect to point Q
 * measured in frame O.
 *          - `ROF`: Rotation matrix representing the orientation of a frame F
 * with respect to frame O.
 *          - `ri`, `si`: r_iS_O, the origin of joint i relative to the
 * shoulder S, and s_i_O, the axis of joint i, both in frame O.
 *
 * @author  Pablo Lopez-Custodio, Nick Walker
 * @date    2026-08-25
 * @version 2.0
 */

#include "nanogeofik.h"

#include <algorithm>
#include <cmath>
#include <iostream>

// The swivel sweep has AVX2/AVX-512 batch kernels alongside the portable one,
// selected once per call by CPU feature detection.
#if defined(__x86_64__) && defined(__GNUC__) && !defined(__clang__)
#include <immintrin.h>
#define NANOGEOFIK_HAVE_AVX2_SWIVEL 1
#endif

// The implementation uses std names unqualified; the header does not, so
// includers are not handed a `using namespace std`.
using namespace std;

// Diagnostics for failed solves, on stderr with NANOGEOFIK_VERBOSE; otherwise
// compiled out.
#ifdef NANOGEOFIK_VERBOSE
#define NANOGEOFIK_LOG(message) (std::cerr << "nanoGeoFIK: " << (message) << '\n')
#else
#define NANOGEOFIK_LOG(message) ((void)0)
#endif

constexpr double d1 = 0.333;
constexpr double d3 = 0.316;
constexpr double a4 = 0.0825;
constexpr double a5 = 0.0825;
constexpr double d5 = 0.384;
constexpr double a7 = 0.088;
constexpr double inv_a7 = 1.0 / a7;
// dE =  0.107 + 0.1034
constexpr double dE = 0.2104;
// b1 = sqrt(d3*d3 + a4*a4)
constexpr double b1 = 0.3265918706887849;
constexpr double inv_b1 = 1.0 / b1;
// b2 = sqrt(d5*d5 + a5*a5)
constexpr double b2 = 0.39276233271534583;
// Top of the elbow-down window for the q7 solvers.  At a straight elbow
// l = b1 + b2 to within a few ulps, which way depends on the instruction set
// (FMA or not), and the two elbows are one arm there: within this margin
// (about 3e-7 rad of q4 from straight) only elbow-up is generated, so scalar
// and batch solves agree.
constexpr double Q7_ELBOW_WINDOW_TOP = b1 + b2 - 1e-14;
// beta1 = arctan(a4/d3)
constexpr double beta1 = 0.25537561488738186;
// Exact trigonometric values of beta1, so its rotations need no sincos.
constexpr double sin_beta1 = a4 / b1;
constexpr double cos_beta1 = d3 / b1;
// beta2 = arctan(a5/d5)
constexpr double beta2 = 0.21162680876562978;
// Exact trigonometric values implied by beta2 = atan(a5 / d5).
constexpr double sin_beta2 = a5 / b2;
constexpr double cos_beta2 = d5 / b2;

// Tolerance for entering singularity mode.
constexpr double SING_TOL = 1e-5;

// The shoulder fallback divides by the horizontal projection of the third joint
// axis, which stays well-conditioned far closer to zero than SING_TOL; a looser
// tolerance would replace valid near-singular solutions with q1 = q1_sing.
constexpr double SHOULDER_SING_TOL = 1e-8;

// The closed-form q6 construction divides by sin(q6): its cone step
// subtracts two O(a7/sin(q6)) quantities whose difference is O(sin(q6)), so
// below |sin(q6)| ~ SING_TOL it carries only ~5 significant digits while the
// parallel construction stays exact.
constexpr double WRIST_PARALLEL_TOL = 1e-5;

// Inverse-trig domain clamps are for floating-point overshoot only. A looser
// geometric tolerance admits roots that do not assemble into the requested arm.
constexpr double TRIG_DOMAIN_TOL = 1e-8;

static bool clamp_trig_roundoff(double& value) {
  // NaN (from a degenerate construction) is out of the domain too.
  if (!(fabs(value) <= 1.0 + TRIG_DOMAIN_TOL)) return false;
  if (value > 1.0) {
    if (value - 1.0 > TRIG_DOMAIN_TOL) return false;
    value = 1.0;
  } else if (value < -1.0) {
    if (-1.0 - value > TRIG_DOMAIN_TOL) return false;
    value = -1.0;
  }
  return true;
}

// Near a singularity, reconstruction can amplify round-off to several
// nanoradians at an inclusive stop. Always return the stop itself.
constexpr double JOINT_LIMIT_TOL = 5e-9;
constexpr double TWO_PI = 2.0 * PI;

// Band of the swivel solver's error, as an angle, within which a local
// minimum is examined as a possible tangent root (see swivel_rows()):
// sqrt(0.002), GeoFIK's band on the squared error.
constexpr double ERR_THRESH = 0.0447;
const double TAN_ERR_THRESH = tan(ERR_THRESH);
// max number of points in discretisation for swivel angle solver
constexpr unsigned int MAX_N_POINTS = 1000;
// max swivel refinement steps; each refinement scans 2 * n_fine_search
// sub-samples, so an unbounded value would stall the call.
constexpr unsigned int MAX_N_FINE_SEARCH = 100;
// Branch-free atan2, within 2 ulp of glibc and exact on every IEEE-754 special
// case (signed zeros, infinities, NaNs, subnormals).  Joint reconstruction
// calls it six times per arm; without branches, runs of calls vectorize.
//
// The argument is folded into the first octant, then [tan(pi/8), 1] onto
// [-tan(pi/8), 0] via atan(t) = pi/4 + atan((num - den) / (num + den)), so one
// division and FDLIBM's degree-11 minimax for atan(u)/u (under one ulp for
// |u| <= 7/16) cover the quadrant.
namespace nanogeofik_atan {

// FDLIBM aT[]: atan(u) = u - u * (odd(u^2) + even(u^2)), |u| <= 7/16.
constexpr double kA0 = 3.33333333333329318027e-01;
constexpr double kA1 = -1.99999999998764832476e-01;
constexpr double kA2 = 1.42857142725034663711e-01;
constexpr double kA3 = -1.11111104054623557880e-01;
constexpr double kA4 = 9.09088713343650656196e-02;
constexpr double kA5 = -7.69187620504482999495e-02;
constexpr double kA6 = 6.66107313738753120669e-02;
constexpr double kA7 = -5.83357013379057348645e-02;
constexpr double kA8 = 4.97687799461593236017e-02;
constexpr double kA9 = -3.65315727442169155270e-02;
constexpr double kA10 = 1.62858201153657823623e-02;

constexpr double kTanPiOver8 = 0.41421356237309503;
// Each constant is split so the offset it contributes is exact to ~1e-33.
constexpr double kPiOver4Hi = 0.78539816339744828;
constexpr double kPiOver4Lo = 3.06161699786838302e-17;
constexpr double kPiOver2Hi = 1.57079632679489656;
constexpr double kPiOver2Lo = 6.12323399573676604e-17;
constexpr double kPiHi = 3.14159265358979312;
constexpr double kPiLo = 1.22464679914735321e-16;

inline double atan_octant(const double u) {
  const double z = u * u;
  const double w = z * z;
  const double odd =
      z * (kA0 + w * (kA2 + w * (kA4 + w * (kA6 + w * (kA8 + w * kA10)))));
  const double even = w * (kA1 + w * (kA3 + w * (kA5 + w * (kA7 + w * kA9))));
  return u - u * (odd + even);
}

// Which quadrant/octant corrections the reduced value still needs.
constexpr unsigned char kFolded = 1u;  // add pi/4 (the [tan(pi/8), 1] fold)
constexpr unsigned char kSteep = 2u;   // reflect through pi/4: |y| > |x|
constexpr unsigned char kNegativeX =
    4u;  // reflect through pi/2: sign bit of x set
constexpr unsigned char kNotANumber = 8u;  // an operand was NaN

struct AtanReduction {
  double u;  // |u| <= tan(pi/8)
  unsigned char octant;
};

// Everything about atan2 except the polynomial: fold the argument into the
// first octant and record what has to be undone afterwards.  Split out so that
// a run of calls can evaluate its polynomials in one vectorized loop -- the
// polynomial is most of the work and, unlike this reduction, contains no
// selects at all.
inline AtanReduction atan2_reduce(const double y, const double x) {
  const double ax = fabs(x);
  const double ay = fabs(y);
  const bool steep = ax < ay;
  const double num = steep ? ax : ay;  // min(|x|, |y|)
  const double den = steep ? ay : ax;  // max(|x|, |y|)
  // Fold the upper half of num/den in [0, 1] onto [-tan(pi/8), 0] using
  // atan(t) = pi/4 + atan((num - den) / (num + den)), so a single division and
  // a single polynomial cover the whole quadrant.
  bool folded = num > kTanPiOver8 * den;
  // Halving keeps num + den finite for huge operands.  Folding implies
  // num > 0.41 * den, so with den > 1 both are normal and halving is exact;
  // below that num + den cannot overflow, so leave the operands alone and keep
  // subnormal ratios exact.
  const bool halve = folded & (den > 1.0);
  const double a = halve ? 0.5 * num : num;
  const double b = halve ? 0.5 * den : den;
  double u = (folded ? a - b : a) / (folded ? a + b : b);
  // A NaN ratio means num == den == 0 (true ratio 0) or num == den == inf
  // (true ratio 1, which is the folded representation with u == 0).
  const bool degenerate = !(u == u);
  u = degenerate ? 0.0 : u;
  folded = degenerate ? den != 0.0 : folded;
  AtanReduction reduction;
  reduction.u = u;
  reduction.octant = static_cast<unsigned char>(
      (folded ? kFolded : 0u) | (steep ? kSteep : 0u) |
      // The sign bit of x, not x < 0: atan2(+-0, -0.0) is +-pi.  Taken via
      // copysign because std::signbit's integer result is awkward for the
      // compiler to keep alongside the doubles.
      (copysign(1.0, x) < 0.0 ? kNegativeX : 0u) |
      // The degenerate-ratio fixup above must not rescue a NaN operand.
      (((x != x) | (y != y)) ? kNotANumber : 0u));
  return reduction;
}

// Undo the octant reduction.
inline double atan2_finish(double r, const unsigned char octant,
                           const double y) {
  if (octant & kFolded) r = (kPiOver4Hi + r) + kPiOver4Lo;
  if (octant & kSteep) r = (kPiOver2Hi - r) + kPiOver2Lo;
  if (octant & kNegativeX) r = (kPiHi - r) + kPiLo;
  r = copysign(r, y);
  return (octant & kNotANumber) ? NAN : r;
}

inline double atan2(const double y, const double x) {
  const AtanReduction reduction = atan2_reduce(y, x);
  return atan2_finish(atan_octant(reduction.u), reduction.octant, y);
}

}  // namespace nanogeofik_atan

// Branch-free sincos, within one machine epsilon of glibc on joint angles,
// so runs of calls vectorize.  A single Cody-Waite step against a two-part
// pi/2 reduces the argument (kPio2Hi carries 33 significant bits, so k*kPio2Hi
// is exact for small k), and FDLIBM's minimax kernels cover |r| <= pi/4.
namespace nanogeofik_sincos {

constexpr double kPio2Hi = 1.57079632673412561417e+00;
constexpr double kPio2Lo = 6.07710050650619224932e-11;
constexpr double kTwoOverPi = 6.36619772367581382433e-01;
// FDLIBM __kernel_sin: sin(r) = r + r^3 * poly(r^2), |r| <= pi/4.
constexpr double kS1 = -1.66666666666666324348e-01;
constexpr double kS2 = 8.33333333332248946124e-03;
constexpr double kS3 = -1.98412698298579493134e-04;
constexpr double kS4 = 2.75573137070700676789e-06;
constexpr double kS5 = -2.50507602534068634195e-08;
constexpr double kS6 = 1.58969099521155010221e-10;
// FDLIBM __kernel_cos: cos(r) = 1 - r^2/2 + r^4 * poly(r^2), |r| <= pi/4.
constexpr double kC1 = 4.16666666666666019037e-02;
constexpr double kC2 = -1.38888888888741095749e-03;
constexpr double kC3 = 2.48015872894767294178e-05;
constexpr double kC4 = -2.75573143513906633035e-07;
constexpr double kC5 = 2.08757232129817482790e-09;
constexpr double kC6 = -1.13596475577881948265e-11;

// Valid for any |x| where k = rint(x*2/pi) stays small enough that k*kPio2Hi
// is exact, which covers every angle the solvers feed it by a wide margin.
// Callers keep |x| below about 1e9 (see MAX_REDUNDANCY_PARAMETER): beyond
// 2^63 the quadrant cast is undefined.
static inline void sincos(const double x, double& sin_out, double& cos_out) {
  const double kf = std::rint(x * kTwoOverPi);
  const double r = (x - kf * kPio2Hi) - kf * kPio2Lo;
  const double z = r * r;
  const double sp =
      kS1 + z * (kS2 + z * (kS3 + z * (kS4 + z * (kS5 + z * kS6))));
  const double sr = r + r * z * sp;
  const double cp =
      kC1 + z * (kC2 + z * (kC3 + z * (kC4 + z * (kC5 + z * kC6))));
  const double cr = (1.0 - 0.5 * z) + z * z * cp;
  // Quadrant k mod 4 reads (sin, cos) off (+sr,+cr), (+cr,-sr), (-sr,-cr),
  // (-cr,+sr): odd quadrants swap the kernels, and each output changes sign
  // on its own pair of quadrants.
  const long long k = static_cast<long long>(kf);
  const bool swap = (k & 1) != 0;
  const bool neg_sin = (k & 2) != 0;
  const bool neg_cos = ((k + 1) & 2) != 0;
  const double s0 = swap ? cr : sr;
  const double c0 = swap ? sr : cr;
  sin_out = neg_sin ? -s0 : s0;
  cos_out = neg_cos ? -c0 : c0;
}

}  // namespace nanogeofik_sincos

#if defined(__GNUC__) || defined(__clang__)
#define NANOGEOFIK_NOINLINE __attribute__((noinline))
#define NANOGEOFIK_ALWAYS_INLINE inline __attribute__((always_inline))
// Rare paths (rejected input, singular hand-overs): kept out of line so they
// do not crowd the solvers' common path.
#define NANOGEOFIK_COLD __attribute__((noinline, cold))
#else
#define NANOGEOFIK_NOINLINE
#define NANOGEOFIK_ALWAYS_INLINE inline
#define NANOGEOFIK_COLD
#endif

// Runtime CPU dispatch for the public solvers (GCC 12+ on x86-64 ELF; older
// versions cannot dispatch on x86-64 levels).  Each entry
// point is cloned for x86-64-v4 and -v3, with its helpers inlined, so the
// vectorized kernels get AVX2/AVX-512 and FMA where the CPU has them; the
// IFUNC resolver picks a clone once per call.  Clones may differ by an ulp
// where a mul/add pair contracts into an fma.
#if defined(__GNUC__) && !defined(__clang__) && __GNUC__ >= 12 && \
    defined(__x86_64__) && defined(__ELF__)
#define NANOGEOFIK_TARGET_CLONES \
  __attribute__((target_clones("arch=x86-64-v4", "arch=x86-64-v3", "default")))
#else
#define NANOGEOFIK_TARGET_CLONES
#endif

// Only a small fraction of sweep samples need an actual angle from the scaled
// error gate below; keep that cold atan2 tail out of the hot sweep loop.
static NANOGEOFIK_NOINLINE double nanogeofik_swivel_atan2(const double y,
                                                          const double x) {
  return nanogeofik_atan::atan2(y, x);
}

static inline const JointLimits& resolve_limits(const SolverTuning& tuning) {
  // custom_limits applies only under LimitPreset::Custom, so a tuning object
  // reused with another preset cannot carry stale limits into the solve.
  switch (tuning.limit_preset) {
    case LimitPreset::Panda:
      return kPandaJointLimits;
    case LimitPreset::FR3:
      return kFr3JointLimits;
    case LimitPreset::Custom:
      return tuning.custom_limits != nullptr ? *tuning.custom_limits
                                             : kPandaJointLimits;
    case LimitPreset::None:
      return kPandaJointLimits;
  }
  return kPandaJointLimits;
}

static array<double, 3> Cross(const array<double, 3>& u,
                              const array<double, 3>& v) {
  return array<double, 3>{u[1] * v[2] - v[1] * u[2], v[0] * u[2] - u[0] * v[2],
                          u[0] * v[1] - v[0] * u[1]};
}

static array<double, 3> Cross(const array<double, 3>& u,
                              const Eigen::Vector3d& v) {
  return array<double, 3>{u[1] * v[2] - v[1] * u[2], v[0] * u[2] - u[0] * v[2],
                          u[0] * v[1] - v[0] * u[1]};
}

static void Cross_(const array<double, 3>& u, const Eigen::Vector3d& v,
                   array<double, 3>& w) {
  w[0] = u[1] * v[2] - v[1] * u[2];
  w[1] = v[0] * u[2] - u[0] * v[2];
  w[2] = u[0] * v[1] - v[0] * u[1];
}

static void Cross_(const array<double, 3>& u, const array<double, 3>& v,
                   array<double, 3>& w) {
  w[0] = u[1] * v[2] - v[1] * u[2];
  w[1] = v[0] * u[2] - u[0] * v[2];
  w[2] = u[0] * v[1] - v[0] * u[1];
}

static double Dot(const array<double, 3>& u, const array<double, 3>& v) {
  return u[0] * v[0] + u[1] * v[1] + u[2] * v[2];
}

static double Norm(const array<double, 3>& u) {
  return sqrt(u[0] * u[0] + u[1] * u[1] + u[2] * u[2]);
}

// The q5 and q6 solvers rely on identities that assume ROE is orthonormal, so
// a rotation off by more than this is re-orthonormalized by Gram-Schmidt from
// the approach axis k (which fixes the wrist centre).
constexpr double ROTATION_DEFECT_TOL = 1e-12;

static const array<double, 9>& orthonormalized_rotation(
    const array<double, 9>& ROE, array<double, 9>& repaired) {
  const array<double, 3> i = {ROE[0], ROE[3], ROE[6]};
  const array<double, 3> j = {ROE[1], ROE[4], ROE[7]};
  const array<double, 3> k = {ROE[2], ROE[5], ROE[8]};
  // Largest entry of ROE^T ROE - I.
  const double defect = std::max(
      {fabs(Dot(i, i) - 1.0), fabs(Dot(j, j) - 1.0), fabs(Dot(k, k) - 1.0),
       fabs(Dot(i, j)), fabs(Dot(i, k)), fabs(Dot(j, k))});
  // Written so that a NaN input is passed through untouched.
  if (!(defect > ROTATION_DEFECT_TOL)) return ROE;
  const double inverse_k = 1.0 / Norm(k);
  const array<double, 3> k_unit = {k[0] * inverse_k, k[1] * inverse_k,
                                   k[2] * inverse_k};
  const double i_along_k = Dot(i, k_unit);
  array<double, 3> i_unit = {i[0] - i_along_k * k_unit[0],
                             i[1] - i_along_k * k_unit[1],
                             i[2] - i_along_k * k_unit[2]};
  const double inverse_i = 1.0 / Norm(i_unit);
  i_unit = {i_unit[0] * inverse_i, i_unit[1] * inverse_i,
            i_unit[2] * inverse_i};
  const array<double, 3> j_unit = Cross(k_unit, i_unit);
  repaired = {i_unit[0], j_unit[0], k_unit[0], i_unit[1], j_unit[1],
              k_unit[1], i_unit[2], j_unit[2], k_unit[2]};
  return repaired;
}

// Inputs no solver can use: a non-finite value, a redundancy parameter or
// custom joint limit beyond 1e9 rad (where the fast sincos loses accuracy;
// the q5 and swivel solvers search joint 7 over its limits), or a reflection
// (determinant not positive), which the rotation repair would otherwise turn
// into a rotation.
constexpr double MAX_REDUNDANCY_PARAMETER = 1e9;

static bool valid_limits(const SolverTuning& tuning) {
  if (tuning.limit_preset != LimitPreset::Custom ||
      tuning.custom_limits == nullptr)
    return true;
  const JointLimits& limits = *tuning.custom_limits;
  for (int j = 0; j < 7; ++j)
    if (!(fabs(limits.lower[j]) <= MAX_REDUNDANCY_PARAMETER &&
          fabs(limits.upper[j]) <= MAX_REDUNDANCY_PARAMETER &&
          fabs(limits.middle[j]) <= MAX_REDUNDANCY_PARAMETER))
      return false;
  return true;
}

static bool valid_ik_input(const array<double, 3>& r, const array<double, 9>& R,
                           const double parameter, const SolverTuning& tuning) {
  for (double v : r)
    if (!std::isfinite(v)) return false;
  for (double v : R)
    if (!std::isfinite(v)) return false;
  if (!(fabs(parameter) <= MAX_REDUNDANCY_PARAMETER)) return false;
  if (!valid_limits(tuning)) return false;
  const double det = R[0] * (R[4] * R[8] - R[5] * R[7]) -
                     R[1] * (R[3] * R[8] - R[5] * R[6]) +
                     R[2] * (R[3] * R[7] - R[4] * R[6]);
  return det > 0.0;
}

template <size_t N>
static NANOGEOFIK_COLD unsigned int reject_input(
    array<array<double, 7>, N>& qsols) {
  NANOGEOFIK_LOG("ERROR: invalid input");
  for (auto& row : qsols) fill(row.begin(), row.end(), NAN);
  return 0;
}

template <size_t N>
static NANOGEOFIK_COLD unsigned int reject_input(
    array<array<array<double, 6>, 7>, N>& Jsols,
    array<array<double, 7>, N>& qsols) {
  for (auto& J : Jsols)
    for (auto& row : J) fill(row.begin(), row.end(), NAN);
  return reject_input(qsols);
}

// The franka_J_ik_* solvers assemble Jacobians for these frames only.
static bool supported_jacobian_frame(const Frame frame) {
  return frame == Frame::EndEffector || frame == Frame::Flange ||
         frame == Frame::Link6;
}

// Any other frame: NaN-fill both outputs and report no solutions.
template <size_t N>
static NANOGEOFIK_COLD unsigned int reject_jacobian_frame(
    array<array<array<double, 6>, 7>, N>& Jsols,
    array<array<double, 7>, N>& qsols) {
  NANOGEOFIK_LOG("ERROR: Jacobian frame must be EndEffector, Flange or Link6");
  for (unsigned int i = 0; i < N; ++i) {
    fill(qsols[i].begin(), qsols[i].end(), NAN);
    for (auto& row : Jsols[i]) fill(row.begin(), row.end(), NAN);
  }
  return 0;
}

static void save_J_sol(const array<double, 3>& s2, const array<double, 3>& s3,
                       const array<double, 3>& s4, const array<double, 3>& s5,
                       const array<double, 3>& s6, const array<double, 3>& s7,
                       const array<double, 3>& r4, const array<double, 3>& r5,
                       const array<double, 3>& r_EO_O,
                       array<array<array<double, 6>, 7>, 8>& Jsols,
                       const int index, const Frame Jacobian_ee) {
  // Writes the Jacobians (transposed) of an arm and of its shoulder flip to
  // Jsols[2*index] and Jsols[2*index+1], with moments about the origin of
  // Jacobian_ee.  r4 = r_4S_O, r5 = r_5S_O.
  array<double, 3> r_1ee_O, r_4ee_O, r_5ee_O;
  if (Jacobian_ee == Frame::Link6) {
    // r_P6_O = r_PS_O - r_6S_O, and r_6S_O = r_5S_O.
    r_1ee_O = {-r5[0], -r5[1], -r5[2]};
    r_4ee_O = {r4[0] - r5[0], r4[1] - r5[1], r4[2] - r5[2]};
    r_5ee_O = {0, 0, 0};
  } else if (Jacobian_ee == Frame::Flange) {
    // r_PF_O = r_PE_O + r_EF_O
    //        = r_PS_O - rEO_O + rSO_O + r_EF_O
    //        = r_PS_O - rEO_O + (0,0,d1) + 0.1034*s7_O
    r_1ee_O = {-r_EO_O[0] + 0.1034 * s7[0], -r_EO_O[1] + 0.1034 * s7[1],
               d1 - r_EO_O[2] + 0.1034 * s7[2]};
    r_4ee_O = {r4[0] - r_EO_O[0] + 0.1034 * s7[0],
               r4[1] - r_EO_O[1] + 0.1034 * s7[1],
               d1 + r4[2] - r_EO_O[2] + 0.1034 * s7[2]};
    r_5ee_O = {r5[0] - r_EO_O[0] + 0.1034 * s7[0],
               r5[1] - r_EO_O[1] + 0.1034 * s7[1],
               d1 + r5[2] - r_EO_O[2] + 0.1034 * s7[2]};
  } else {
    // r_PE_O = r_PS_O + r_SE_O
    //        = r_PS_O - r_ES_O
    //        = r_PS_O - (r_EO_O + r_OS_O) = r_PS_O - r_EO_O + r_SO_O
    r_1ee_O = {-r_EO_O[0], -r_EO_O[1], d1 - r_EO_O[2]};
    r_4ee_O = {r4[0] - r_EO_O[0], r4[1] - r_EO_O[1], d1 + r4[2] - r_EO_O[2]};
    r_5ee_O = {r5[0] - r_EO_O[0], r5[1] - r_EO_O[1], d1 + r5[2] - r_EO_O[2]};
  }

  array<double, 3> m;
  Jsols[2 * index][0] = {
      0,           0, 1, r_1ee_O[1],
      -r_1ee_O[0], 0};  // r_1ee_O x (0,0,1) = (r_1ee_O[1], -r_1ee_O[0], 0)
  Jsols[2 * index + 1][0] = {0, 0, 1, r_1ee_O[1], -r_1ee_O[0], 0};
  Cross_(r_1ee_O, s2, m);  // r_2ee_O = r_1ee_O
  Jsols[2 * index][1] = {s2[0], s2[1], s2[2], m[0], m[1], m[2]};
  Jsols[2 * index + 1][1] = {
      -s2[0], -s2[1], -s2[2],
      -m[0],  -m[1],  -m[2]};  // second solution of spherical shoulder
  Cross_(r_1ee_O, s3, m);      //  r3_ee = r1_ee
  Jsols[2 * index][2] = {s3[0], s3[1], s3[2], m[0], m[1], m[2]};
  Jsols[2 * index + 1][2] = {s3[0], s3[1], s3[2], m[0], m[1], m[2]};
  Cross_(r_4ee_O, s4, m);
  Jsols[2 * index][3] = {s4[0], s4[1], s4[2], m[0], m[1], m[2]};
  Jsols[2 * index + 1][3] = {s4[0], s4[1], s4[2], m[0], m[1], m[2]};
  Cross_(r_5ee_O, s5, m);
  Jsols[2 * index][4] = {s5[0], s5[1], s5[2], m[0], m[1], m[2]};
  Jsols[2 * index + 1][4] = {s5[0], s5[1], s5[2], m[0], m[1], m[2]};
  Cross_(r_5ee_O, s6, m);  // r6 = r5
  Jsols[2 * index][5] = {s6[0], s6[1], s6[2], m[0], m[1], m[2]};
  Jsols[2 * index + 1][5] = {s6[0], s6[1], s6[2], m[0], m[1], m[2]};
  if (Jacobian_ee == Frame::Link6) {
    Jsols[2 * index][6] = {0, 0, 0, 0, 0, 0};
    Jsols[2 * index + 1][6] = {0, 0, 0, 0, 0, 0};
  } else {
    Jsols[2 * index][6] = {s7[0], s7[1], s7[2], 0, 0, 0};
    Jsols[2 * index + 1][6] = {s7[0], s7[1], s7[2], 0, 0, 0};
  }
}

static inline array<double, 3> shoulder_axis_from_s3(
    const array<double, 3>& s3, const double horizontal_sq) {
  // Horizontal normal to the third joint axis.  One reciprocal square root
  // instead of evaluating sqrt and dividing twice.
  const double inverse = 1.0 / sqrt(horizontal_sq);
  return {-s3[1] * inverse, s3[0] * inverse, 0.0};
}

// The joint-2 axis for a given q1: the home axis y rotated about z by q1.
// The shoulder fallback uses it so q_from_axes recovers q1 = q1_sing on the
// primary branch.
static inline array<double, 3> shoulder_axis_from_q1(const double q1) {
  return {-sin(q1), cos(q1), 0.0};
}

static double signed_angle(const array<double, 3>& v1,
                           const array<double, 3>& v2,
                           const array<double, 3>& s) {
  return nanogeofik_atan::atan2(Dot(Cross(v1, v2), s), Dot(v1, v2));
}

static const array<double, 3> kAxisY = {0.0, 1.0, 0.0};
static const array<double, 3> kAxisZ = {0.0, 0.0, 1.0};

// Dot(Cross(v1, v2), s), written out in the same operation order.
static inline double triple_product(const array<double, 3>& v1,
                                    const array<double, 3>& v2,
                                    const array<double, 3>& s) {
  return (v1[1] * v2[2] - v2[1] * v1[2]) * s[0] +
         (v2[0] * v1[2] - v1[0] * v2[2]) * s[1] +
         (v1[0] * v2[1] - v2[0] * v1[1]) * s[2];
}

// kCount independent atan2(sines[i], cosines[i]), staged so that the
// polynomial, most of the cost, runs as one vectorizable loop.
template <int kCount>
static inline void signed_angles(const double* sines, const double* cosines,
                                 double* angles) {
  double reduced[kCount];
  double polynomial[kCount];
  unsigned char octant[kCount];
  for (int i = 0; i < kCount; ++i) {
    const nanogeofik_atan::AtanReduction reduction =
        nanogeofik_atan::atan2_reduce(sines[i], cosines[i]);
    reduced[i] = reduction.u;
    octant[i] = reduction.octant;
  }
  // The one stage with no control flow, and the one that dominates the cost.
  for (int i = 0; i < kCount; ++i)
    polynomial[i] = nanogeofik_atan::atan_octant(reduced[i]);
  for (int i = 0; i < kCount; ++i)
    angles[i] =
        nanogeofik_atan::atan2_finish(polynomial[i], octant[i], sines[i]);
}

template <int N, LimitPreset Preset>
static inline void check_limits_impl(array<double, 7>& q,
                                     const JointLimits* custom_limits,
                                     bool check_bounds) {
  if constexpr (Preset == LimitPreset::None) {
    return;
  }

  const JointLimits& limits = [&]() -> const JointLimits& {
    if constexpr (Preset == LimitPreset::Panda)
      return kPandaJointLimits;
    else if constexpr (Preset == LimitPreset::FR3)
      return kFr3JointLimits;
    else if (custom_limits)
      return *custom_limits;
    else
      return kPandaJointLimits;
  }();

#pragma unroll
  for (int i = 0; i < N; i++) {
    // Angles from q_from_axes are in [-pi, pi], so relative to a limit
    // midpoint they need at most one turn of wrapping.  Values further out
    // (a large redundancy parameter, or unusual custom limits) take the
    // general atan2 wrap.
    double centered;
    if constexpr (Preset == LimitPreset::Panda || Preset == LimitPreset::FR3) {
      // For Panda & FR3, joints 0, 1, 2, 4, 6 are symmetric (middle == 0.0)
      if (i != 3 && i != 5) {
        centered = q[i];
      } else {
        centered = q[i] - limits.middle[i];
      }
    } else {
      centered = q[i] - limits.middle[i];
    }

    if (centered > PI) {
      centered = centered <= 3.0 * PI
                     ? centered - TWO_PI
                     : nanogeofik_atan::atan2(sin(centered), cos(centered));
    } else if (centered < -PI) {
      centered = centered >= -3.0 * PI
                     ? centered + TWO_PI
                     : nanogeofik_atan::atan2(sin(centered), cos(centered));
    }

    if constexpr (Preset == LimitPreset::Panda || Preset == LimitPreset::FR3) {
      if (i != 3 && i != 5) {
        q[i] = centered;
      } else {
        q[i] = limits.middle[i] + centered;
      }
    } else {
      q[i] = limits.middle[i] + centered;
    }

    if (check_bounds) {
      if (q[i] < limits.lower[i])
        q[i] =
            q[i] >= limits.lower[i] - JOINT_LIMIT_TOL ? limits.lower[i] : NAN;
      else if (q[i] > limits.upper[i])
        q[i] =
            q[i] <= limits.upper[i] + JOINT_LIMIT_TOL ? limits.upper[i] : NAN;
    }
  }
}

template <int N>
static inline void check_limits(array<double, 7>& q,
                                const SolverTuning& tuning) {
  if (tuning.limit_preset == LimitPreset::None) {
    return;
  }

  const bool check_bounds = tuning.check_joint_limits;
  switch (tuning.limit_preset) {
    case LimitPreset::Panda:
      check_limits_impl<N, LimitPreset::Panda>(q, nullptr, check_bounds);
      break;
    case LimitPreset::FR3:
      check_limits_impl<N, LimitPreset::FR3>(q, nullptr, check_bounds);
      break;
    case LimitPreset::Custom:
      check_limits_impl<N, LimitPreset::Custom>(q, tuning.custom_limits,
                                                check_bounds);
      break;
    case LimitPreset::None:
      break;
  }
}

static inline void check_limits(array<double, 7>& q, int n,
                                const SolverTuning& tuning) {
  if (n == 7) {
    check_limits<7>(q, tuning);
  } else if (n == 3) {
    check_limits<3>(q, tuning);
  } else {
    check_limits<7>(q, tuning);
  }
}

static inline void check_limits(array<double, 7>& q, int n) {
  SolverTuning tuning;
  check_limits(q, n, tuning);
}

// Recover the joint angles directly from the solved screw-axis directions.
//
// Algorithm 1 in the paper rotates all remaining home axes after recovering
// each angle.  For the Franka's home-axis sequence
//
//   s1=z, s2=y, s3=z, s4=-y, s5=z, s6=-y, s7=-z,
//
// those propagated reference axes are already available from neighboring
// solved axes: y, z, -s2, s3, s4, and -s5 respectively, so no rotations are
// needed.
static array<double, 6> q_from_axes(const array<double, 3>& s2,
                                    const array<double, 3>& s3,
                                    const array<double, 3>& s4,
                                    const array<double, 3>& s5,
                                    const array<double, 3>& s6,
                                    const array<double, 3>& s7) {
  const array<double, 3> minus_s2 = {-s2[0], -s2[1], -s2[2]};
  const array<double, 3> minus_s5 = {-s5[0], -s5[1], -s5[2]};
  const double sines[6] = {
      triple_product(kAxisY, s2, kAxisZ), triple_product(kAxisZ, s3, s2),
      triple_product(minus_s2, s4, s3),   triple_product(s3, s5, s4),
      triple_product(s4, s6, s5),         triple_product(minus_s5, s7, s6)};
  const double cosines[6] = {Dot(kAxisY, s2),   Dot(kAxisZ, s3),
                             Dot(minus_s2, s4), Dot(s3, s5),
                             Dot(s4, s6),       Dot(minus_s5, s7)};
  array<double, 6> q;
  signed_angles<6>(sines, cosines, q.data());
  return q;
}

static array<double, 6> q_from_axes_with_q4(
    const array<double, 3>& s2, const array<double, 3>& s3,
    const array<double, 3>& s4, const array<double, 3>& s5,
    const array<double, 3>& s6, const array<double, 3>& s7, const double q4) {
  const array<double, 3> minus_s2 = {-s2[0], -s2[1], -s2[2]};
  const array<double, 3> minus_s5 = {-s5[0], -s5[1], -s5[2]};
  const double sines[5] = {
      triple_product(kAxisY, s2, kAxisZ), triple_product(kAxisZ, s3, s2),
      triple_product(minus_s2, s4, s3), triple_product(s4, s6, s5),
      triple_product(minus_s5, s7, s6)};
  const double cosines[5] = {Dot(kAxisY, s2), Dot(kAxisZ, s3),
                             Dot(minus_s2, s4), Dot(s4, s6), Dot(minus_s5, s7)};
  double angles[5];
  signed_angles<5>(sines, cosines, angles);
  return {angles[0], angles[1], angles[2], q4, angles[3], angles[4]};
}

static array<double, 6> q_from_axes_with_q6(const array<double, 3>& s2,
                                            const array<double, 3>& s3,
                                            const array<double, 3>& s4,
                                            const array<double, 3>& s5,
                                            const array<double, 3>& s6,
                                            const double q6) {
  const array<double, 3> minus_s2 = {-s2[0], -s2[1], -s2[2]};
  const double sines[5] = {
      triple_product(kAxisY, s2, kAxisZ), triple_product(kAxisZ, s3, s2),
      triple_product(minus_s2, s4, s3), triple_product(s3, s5, s4),
      triple_product(s4, s6, s5)};
  const double cosines[5] = {Dot(kAxisY, s2), Dot(kAxisZ, s3),
                             Dot(minus_s2, s4), Dot(s3, s5), Dot(s4, s6)};
  array<double, 6> q;
  signed_angles<5>(sines, cosines, q.data());
  q[5] = q6;
  return q;
}

static array<double, 6> q_from_axes_with_q5(
    const array<double, 3>& s2, const array<double, 3>& s3,
    const array<double, 3>& s4, const array<double, 3>& s5,
    const array<double, 3>& s6, const array<double, 3>& s7, const double q5) {
  const array<double, 3> minus_s2 = {-s2[0], -s2[1], -s2[2]};
  const array<double, 3> minus_s5 = {-s5[0], -s5[1], -s5[2]};
  const double sines[5] = {
      triple_product(kAxisY, s2, kAxisZ), triple_product(kAxisZ, s3, s2),
      triple_product(minus_s2, s4, s3), triple_product(s3, s5, s4),
      triple_product(minus_s5, s7, s6)};
  const double cosines[5] = {Dot(kAxisY, s2), Dot(kAxisZ, s3),
                             Dot(minus_s2, s4), Dot(s3, s5), Dot(minus_s5, s7)};
  array<double, 6> q;
  signed_angles<5>(sines, cosines, q.data());
  // Computed angles are q1..q4 and q6; the locked value takes index 4.
  return {q[0], q[1], q[2], q[3], q5, q[4]};
}

static double opposite_principal_angle(const double angle) {
  return angle > 0.0 ? angle - PI : angle + PI;
}

static array<double, 3> q_from_flipped_shoulder(const array<double, 6>& q) {
  // The second spherical-shoulder assembly negates s2.  In Algorithm 1 this
  // negates q2's rotation axis and reverses the reference directions for q1
  // and q3, so its first three angles follow from the recovered branch:
  // opposite(q1), -q2, opposite(q3).
  return {opposite_principal_angle(q[0]), -q[1],
          opposite_principal_angle(q[2])};
}

// J is the transposed Jacobian, R the rotation of frame ee, which must be
// Frame::EndEffector or Frame::Flange.
array<double, 7> J_to_q(const array<array<double, 6>, 7>& J,
                        const array<array<double, 3>, 3>& R, const Frame ee) {
  array<double, 7> q;
  array<double, 3> i7, ie, s2, s3, s4, s5, s6, s7;
  s2 = {J[1][0], J[1][1], J[1][2]};
  s3 = {J[2][0], J[2][1], J[2][2]};
  s4 = {J[3][0], J[3][1], J[3][2]};
  s5 = {J[4][0], J[4][1], J[4][2]};
  s6 = {J[5][0], J[5][1], J[5][2]};
  s7 = {J[6][0], J[6][1], J[6][2]};
  Cross_(s6, s7, i7);
  ie = {R[0][0], R[1][0], R[2][0]};
  q[6] = signed_angle(i7, ie, s7) + (ee == Frame::EndEffector ? PI / 4 : 0);
  const array<double, 6> lower = q_from_axes(s2, s3, s4, s5, s6, s7);
  std::copy(lower.begin(), lower.end(), q.begin());
  return q;
}

static void column_1s_times_vec(const array<double, 9>& R,
                                const array<double, 3>& v,
                                array<double, 3>& res) {
  res[0] = R[0] * v[0] + R[1] * v[1] + R[2] * v[2];
  res[1] = R[3] * v[0] + R[4] * v[1] + R[5] * v[2];
  res[2] = R[6] * v[0] + R[7] * v[1] + R[8] * v[2];
}

// Frame E is orthonormal, so rotating its i axis about k by
// delta = pi/4-q7 stays exactly in the i/j plane.  The associated sixth joint
// axis is k x i6.  Constructing both together avoids a general Rodrigues
// rotation followed by a cross product.
static void wrist_axes_from_q7(const array<double, 3>& i_E_O,
                               const array<double, 3>& j_E_O, const double q7,
                               array<double, 3>& i_6_O, array<double, 3>& s6) {
  const double delta = PI / 4.0 - q7;
  double s, c;
  nanogeofik_sincos::sincos(delta, s, c);
  for (int component = 0; component < 3; ++component) {
    i_6_O[component] = c * i_E_O[component] + s * j_E_O[component];
    s6[component] = c * j_E_O[component] - s * i_E_O[component];
  }
}

static inline void rotate_by_sin_cos(const array<double, 3>& s, const double st,
                                     const double ct, const array<double, 3>& v,
                                     array<double, 3>& res) {
  const double dot = Dot(s, v);
  const double one_minus_ct_dot = (1.0 - ct) * dot;
  res = {
      ct * v[0] + st * (s[1] * v[2] - s[2] * v[1]) + one_minus_ct_dot * s[0],
      ct * v[1] + st * (s[2] * v[0] - s[0] * v[2]) + one_minus_ct_dot * s[1],
      ct * v[2] + st * (s[0] * v[1] - s[1] * v[0]) + one_minus_ct_dot * s[2]};
}

// Rotate v about the (unit) axis s by beta1 and scale by 1/b1, which is what
// every caller of the beta1 rotation actually wants: the unit third joint axis.
static inline void rotate_by_beta1_scaled(const array<double, 3>& s,
                                          const array<double, 3>& v,
                                          array<double, 3>& res) {
  const double dot = Dot(s, v);
  const double one_minus_ct_dot = (1.0 - cos_beta1) * dot;
  res = {(cos_beta1 * v[0] + sin_beta1 * (s[1] * v[2] - s[2] * v[1]) +
          one_minus_ct_dot * s[0]) *
             inv_b1,
         (cos_beta1 * v[1] + sin_beta1 * (s[2] * v[0] - s[0] * v[2]) +
          one_minus_ct_dot * s[1]) *
             inv_b1,
         (cos_beta1 * v[2] + sin_beta1 * (s[0] * v[1] - s[1] * v[0]) +
          one_minus_ct_dot * s[2]) *
             inv_b1};
}

static void rotate_by_axis_angle(const array<double, 3>& s, const double theta,
                                 const array<double, 3>& v,
                                 array<double, 3>& res) {
  rotate_by_sin_cos(s, sin(theta), cos(theta), v, res);
}

static unsigned int ee_number(const Frame ee) {
  switch (ee) {
    case Frame::EndEffector:
      return 9;
    case Frame::Flange:
      return 8;
    case Frame::Link7:
      return 7;
    case Frame::Link6:
      return 6;
    case Frame::Link5:
      return 5;
    case Frame::Link4:
      return 4;
    case Frame::Link3:
      return 3;
    case Frame::Link2:
      return 2;
    case Frame::Link1:
      return 1;
  }
  return 9;
}

// Evaluate independent joints together so the short-angle kernels vectorize.
template <size_t N, bool fast>
struct JointTrig {
  array<double, N> s, c;

  explicit JointTrig(const array<double, 7>& q) {
    bool small = fast;
    if constexpr (fast)
      for (size_t j = 0; j < N; ++j) small &= fabs(q[j]) <= 6.0;
    if (small) {
      for (size_t j = 0; j < N; ++j)
        nanogeofik_sincos::sincos(q[j], s[j], c[j]);
    } else {
      for (size_t j = 0; j < N; ++j) {
        s[j] = sin(q[j]);
        c[j] = cos(q[j]);
      }
    }
  }
};

static void post_rotate_quarter_x_then_z(Eigen::Matrix3d& rotation, double c,
                                         double s, int sign);
template <bool fast>
static array<array<double, 6>, 7> chain_J_from_q(const array<double, 7>& q,
                                                 const Frame ee) {
  // J^T (7 x 6) at q, with moments about the origin of frame ee.  The chain
  // propagates the three rotation columns, as franka_flange_fk does, and
  // records each joint's screw axis and origin as it is reached; the shift
  // to the ee origin is v' = v + (-p_ee) x omega.
  const unsigned int een = ee_number(ee);
  const unsigned int cols = een >= 7 ? 7 : een;

  Eigen::Matrix3d R = Eigen::Matrix3d::Identity();
  Eigen::Vector3d pos(0.0, 0.0, d1);
  Eigen::Matrix<double, 3, 7> axes;
  Eigen::Matrix<double, 3, 7> origins;
  auto snapshot = [&](unsigned int j) {
    axes.col(j) = R.col(2);
    origins.col(j) = pos;
  };

  const JointTrig<6, fast> trig(q);
  R << trig.c[0], -trig.s[0], 0, trig.s[0], trig.c[0], 0, 0, 0,
      1;  // segment 0 -> frame 1
  snapshot(0);
  post_rotate_quarter_x_then_z(R, trig.c[1], trig.s[1],
                               -1);  // segment 1 -> frame 2
  snapshot(1);
  pos -= d3 * R.col(1);
  post_rotate_quarter_x_then_z(R, trig.c[2], trig.s[2],
                               1);  // segment 2 -> frame 3
  snapshot(2);
  pos += a4 * R.col(0);
  post_rotate_quarter_x_then_z(R, trig.c[3], trig.s[3],
                               1);  // segment 3 -> frame 4
  snapshot(3);
  pos += -a5 * R.col(0) + d5 * R.col(1);
  post_rotate_quarter_x_then_z(R, trig.c[4], trig.s[4],
                               -1);  // segment 4 -> frame 5
  snapshot(4);
  post_rotate_quarter_x_then_z(R, trig.c[5], trig.s[5],
                               1);  // segment 5 -> frame 6
  snapshot(5);
  pos += a7 * R.col(0);
  // Joint 7 rotates about its own axis and does not move the TCP origin.
  axes.col(6) = -R.col(1);
  origins.col(6) = pos;
  if (een >= 8) pos += 0.107 * axes.col(6);
  if (een >= 9) pos += 0.1034 * axes.col(6);

  // The moments are taken about the origin of frame ee.  Past link 7 that is
  // pos; for Link1 .. Link7 it is the origin snapshotted as that frame was
  // reached (origins.col(k) is frame k + 1's), not the link-7 origin pos
  // holds by then.
  const Eigen::Vector3d ee_origin = een <= 7 ? origins.col(een - 1) : pos;
  array<array<double, 6>, 7> Jarr;
  for (unsigned int i = 0; i < cols; i++) {
    const Eigen::Vector3d s = axes.col(i);
    Eigen::Vector3d m;
    if constexpr (fast)
      m = (origins.col(i) - ee_origin).cross(s);
    else
      m = origins.col(i).cross(s) + (-ee_origin).cross(s);
    Jarr[i] = {s[0], s[1], s[2], m[0], m[1], m[2]};
  }
  for (int i = cols; i < 7; i++) Jarr[i] = {0, 0, 0, 0, 0, 0};
  return Jarr;
}

array<array<double, 6>, 7> J_from_q(const array<double, 7>& q, const Frame ee) {
  return chain_J_from_q<true>(q, ee);
}

static void post_rotate_z(Eigen::Matrix3d& rotation, const double angle) {
  const double c = cos(angle);
  const double s = sin(angle);
  const Eigen::Vector3d x = rotation.col(0);
  const Eigen::Vector3d y = rotation.col(1);
  rotation.col(0) = c * x + s * y;
  rotation.col(1) = -s * x + c * y;
}

static void post_rotate_quarter_x_then_z(Eigen::Matrix3d& rotation,
                                         const double c, const double s,
                                         const int sign) {
  const Eigen::Vector3d x = rotation.col(0);
  const Eigen::Vector3d y = rotation.col(1);
  const Eigen::Vector3d z = rotation.col(2);
  if (sign > 0) {
    rotation.col(0) = c * x + s * z;
    rotation.col(1) = -s * x + c * z;
    rotation.col(2) = -y;
  } else {
    rotation.col(0) = c * x - s * z;
    rotation.col(1) = -s * x - c * z;
    rotation.col(2) = y;
  }
}

static void post_rotate_quarter_x_then_z(Eigen::Matrix3d& rotation,
                                         const double angle, const int sign) {
  post_rotate_quarter_x_then_z(rotation, cos(angle), sin(angle), sign);
}

template <bool fast>
static Eigen::Matrix4d franka_flange_fk(const array<double, 7>& q) {
  // The adjacent transforms are only z joint rotations and fixed +/-pi/2
  // x rotations, so the three rotation columns are propagated directly.
  Eigen::Matrix3d rotation = Eigen::Matrix3d::Identity();
  Eigen::Vector3d position(0.0, 0.0, d1);
  const JointTrig<7, fast> trig(q);
  rotation << trig.c[0], -trig.s[0], 0, trig.s[0], trig.c[0], 0, 0, 0, 1;
  post_rotate_quarter_x_then_z(rotation, trig.c[1], trig.s[1], -1);
  position -= d3 * rotation.col(1);
  post_rotate_quarter_x_then_z(rotation, trig.c[2], trig.s[2], 1);
  position += a4 * rotation.col(0);
  post_rotate_quarter_x_then_z(rotation, trig.c[3], trig.s[3], 1);
  position += -a5 * rotation.col(0) + d5 * rotation.col(1);
  post_rotate_quarter_x_then_z(rotation, trig.c[4], trig.s[4], -1);
  post_rotate_quarter_x_then_z(rotation, trig.c[5], trig.s[5], 1);
  position += a7 * rotation.col(0);
  post_rotate_quarter_x_then_z(rotation, trig.c[6], trig.s[6], 1);
  position += 0.107 * rotation.col(2);

  Eigen::Matrix4d transform = Eigen::Matrix4d::Identity();
  transform.block<3, 3>(0, 0) = rotation;
  transform.block<3, 1>(0, 3) = position;
  return transform;
}

template <bool fast>
static Eigen::Matrix4d tcp_fk(const array<double, 7>& q) {
  Eigen::Matrix4d transform = franka_flange_fk<fast>(q);
  Eigen::Matrix3d rotation = transform.block<3, 3>(0, 0);
  transform.block<3, 1>(0, 3) += 0.1034 * rotation.col(2);
  post_rotate_z(rotation, -PI / 4);
  transform.block<3, 3>(0, 0) = rotation;
  return transform;
}

Eigen::Matrix4d franka_fk(const array<double, 7>& q, const Frame ee) {
  if (ee == Frame::Flange) return franka_flange_fk<true>(q);
  if (ee == Frame::EndEffector) return tcp_fk<true>(q);

  const unsigned int een = ee_number(ee);
  if (een == 9) return franka_fk(q, Frame::EndEffector);
  // Intermediate links need only the prefix of the chain. Propagate rotation
  // columns, as in the flange path, without constructing homogeneous factors.
  if (een == 1) {
    Eigen::Matrix4d transform = Eigen::Matrix4d::Identity();
    Eigen::Matrix3d rotation = Eigen::Matrix3d::Identity();
    post_rotate_z(rotation, q[0]);
    transform.block<3, 3>(0, 0) = rotation;
    transform(2, 3) = d1;
    return transform;
  }
  // The joints' sines and cosines together, as in the flange path.
  const JointTrig<7, true> trig(q);
  Eigen::Matrix3d rotation;
  rotation << trig.c[0], -trig.s[0], 0, trig.s[0], trig.c[0], 0, 0, 0, 1;
  Eigen::Vector3d position(0.0, 0.0, d1);
  for (unsigned int joint = 1; joint < een; ++joint) {
    switch (joint) {
      case 2: position -= d3 * rotation.col(1); break;
      case 3: position += a4 * rotation.col(0); break;
      case 4: position += -a5 * rotation.col(0) + d5 * rotation.col(1); break;
      case 6: position += a7 * rotation.col(0); break;
    }
    post_rotate_quarter_x_then_z(rotation, trig.c[joint], trig.s[joint],
                                 joint == 1 || joint == 4 ? -1 : 1);
  }
  Eigen::Matrix4d transform = Eigen::Matrix4d::Identity();
  transform.block<3, 3>(0, 0) = rotation;
  transform.block<3, 1>(0, 3) = position;
  return transform;
}

NANOGEOFIK_TARGET_CLONES
unsigned int franka_ik_q7(const array<double, 3>& r,
                          const array<double, 9>& ROE, const double q7,
                          array<array<double, 7>, 8>& qsols,
                          const SolverTuning& tuning) {
  if (!valid_ik_input(r, ROE, q7, tuning)) return reject_input(qsols);
  const double q1_sing = tuning.q1_sing;
  const array<double, 3> i_E_O = {ROE[0], ROE[3], ROE[6]};
  const array<double, 3> j_E_O = {ROE[1], ROE[4], ROE[7]};
  const array<double, 3> k_E_O = {ROE[2], ROE[5], ROE[8]};
  array<double, 3> i_6_O;
  array<double, 3> s6;
  wrist_axes_from_q7(i_E_O, j_E_O, q7, i_6_O, s6);
  array<double, 3> r6 = {r[0] - dE * k_E_O[0] - a7 * i_6_O[0],
                         r[1] - dE * k_E_O[1] - a7 * i_6_O[1],
                         r[2] - d1 - dE * k_E_O[2] - a7 * i_6_O[2]};
  double l = Norm(r6);
  double tmp = (b1 * b1 - l * l - b2 * b2) / (-2 * l * b2);
  if (!clamp_trig_roundoff(tmp)) {
    NANOGEOFIK_LOG("ERROR: unable to assemble kinematic chain");
    for (auto& solution : qsols) fill(solution.begin(), solution.end(), NAN);
    return 0;
  }
  const double cos_actmp = tmp;
  const double sin_actmp = sqrt(std::max(0.0, 1.0 - cos_actmp * cos_actmp));
  array<double, 3> k_C_O = {-r6[0] / l, -r6[1] / l, -r6[2] / l};
  array<double, 3> i_C_O;
  Cross_(k_C_O, s6, i_C_O);
  tmp = Norm(i_C_O);
  i_C_O = {i_C_O[0] / tmp, i_C_O[1] / tmp, i_C_O[2] / tmp};
  array<double, 3> j_C_O;
  Cross_(k_C_O, i_C_O, j_C_O);
  double ry = s6[0] * j_C_O[0] + s6[1] * j_C_O[1] + s6[2] * j_C_O[2];
  double rz = s6[0] * k_C_O[0] + s6[1] * k_C_O[1] + s6[2] * k_C_O[2];
  array<array<double, 3>, 4> s5s;
  array<double, 4> inverse_s4_norms;
  double sa2, ca2;
  // The elbow-down assembly (branch 1) is generated only inside the window
  // d3+d5 < l < b1+b2, which is exactly where sin(alpha2) > 0 on this branch
  // (with a4 == a5).  Outside it the assembly has q4 >= 0, past joint 4's
  // limit, and a |sa2|-normalized s4 would not close the chain.
  int n_alphs = 1;
  unsigned int n_sols = 0;
  if (d3 + d5 < l && l < Q7_ELBOW_WINDOW_TOP) n_alphs = 2;
  double v[3];
  for (int i = 0; i < n_alphs; i++) {
    // The elbow assembly is selected from the index, not advanced at the end
    // of the body, where the `continue` below would skip it and leave the
    // second iteration re-solving the first branch instead of the elbow flip.
    const double branch_sin_actmp = i == 0 ? sin_actmp : -sin_actmp;
    sa2 = sin_beta2 * cos_actmp + cos_beta2 * branch_sin_actmp;
    ca2 = cos_beta2 * cos_actmp - sin_beta2 * branch_sin_actmp;
    tmp = -rz * ca2 / (ry * sa2);
    if (!clamp_trig_roundoff(tmp)) continue;
    const double sin_gamma = tmp;
    const double cos_gamma = sqrt(std::max(0.0, 1.0 - sin_gamma * sin_gamma));
    v[0] = -sa2 * cos_gamma;
    v[1] = -sa2 * sin_gamma;
    v[2] = -ca2;
    s5s[n_sols] = {i_C_O[0] * v[0] + j_C_O[0] * v[1] + k_C_O[0] * v[2],
                   i_C_O[1] * v[0] + j_C_O[1] * v[1] + k_C_O[1] * v[2],
                   i_C_O[2] * v[0] + j_C_O[2] * v[1] + k_C_O[2] * v[2]};
    tmp = 2 * sa2 * cos_gamma;
    // The other cone solution: s5 with its i_C component negated.
    s5s[n_sols + 1] = {s5s[n_sols][0] + tmp * i_C_O[0],
                       s5s[n_sols][1] + tmp * i_C_O[1],
                       s5s[n_sols][2] + tmp * i_C_O[2]};
    inverse_s4_norms[n_sols] = inverse_s4_norms[n_sols + 1] =
        1.0 / (l * fabs(sa2));
    n_sols += 2;
  }
  array<double, 6> sol1;
  array<double, 3> sol2;
  array<double, 3> s4, r4, s3, s2, s5;
  for (unsigned int i = 0; i < n_sols; i++) {
    s5 = s5s[i];
    Cross_(s5, r6, s4);
    s4 = {s4[0] * inverse_s4_norms[i], s4[1] * inverse_s4_norms[i],
          s4[2] * inverse_s4_norms[i]};
    Cross_(s5, s4, r4);
    r4 = {r6[0] - d5 * s5[0] + a5 * r4[0], r6[1] - d5 * s5[1] + a5 * r4[1],
          r6[2] - d5 * s5[2] + a5 * r4[2]};
    rotate_by_beta1_scaled(s4, r4, s3);
    tmp = s3[1] * s3[1] + s3[0] * s3[0];
    if (tmp > SHOULDER_SING_TOL * SHOULDER_SING_TOL) {
      s2 = shoulder_axis_from_s3(s3, tmp);
    } else {
      s2 = shoulder_axis_from_q1(q1_sing);
    }
    sol1 = q_from_axes(s2, s3, s4, s5, s6, k_E_O);
    sol2 = q_from_flipped_shoulder(sol1);
    qsols[2 * i] = {sol1[0], sol1[1], sol1[2], sol1[3], sol1[4], sol1[5], q7};
    check_limits(qsols[2 * i], 7, tuning);
    qsols[2 * i + 1] = {sol2[0],         sol2[1],         sol2[2],
                        qsols[2 * i][3], qsols[2 * i][4], qsols[2 * i][5],
                        qsols[2 * i][6]};
    check_limits(qsols[2 * i + 1], 3, tuning);
  }
  for (int i = 2 * n_sols; i < 8; i++)
    fill(qsols[i].begin(), qsols[i].end(), NAN);
  return 2 * n_sols;
}

// Defined with franka_ik_q6(); the q4 solver also hands over to them.
static NANOGEOFIK_COLD unsigned int type2_locked(
    const array<double, 3>& r, const array<double, 9>& ROE, int locked,
    double value, array<array<double, 7>, 8>& qsols,
    const SolverTuning& tuning);

NANOGEOFIK_TARGET_CLONES
unsigned int franka_ik_q4(const array<double, 3>& r,
                          const array<double, 9>& ROE, const double q4,
                          array<array<double, 7>, 8>& qsols,
                          const SolverTuning& tuning) {
  if (!valid_ik_input(r, ROE, q4, tuning)) return reject_input(qsols);
  const double q1_sing = tuning.q1_sing;
  array<double, 3> r_ES_O = {r[0], r[1], r[2] - d1};
  array<double, 3> tmp_v = {r_ES_O[1] * ROE[8] - r_ES_O[2] * ROE[5],
                            r_ES_O[2] * ROE[2] - r_ES_O[0] * ROE[8],
                            r_ES_O[0] * ROE[5] - r_ES_O[1] * ROE[2]};
  if (tmp_v[0] * tmp_v[0] + tmp_v[1] * tmp_v[1] + tmp_v[2] * tmp_v[2] <
      SING_TOL * SING_TOL)
    return type2_locked(r, ROE, 3, q4, qsols, tuning);
  array<double, 3> r_O7S_O = {r_ES_O[0] - dE * ROE[2], r_ES_O[1] - dE * ROE[5],
                              r_ES_O[2] - dE * ROE[8]};
  array<double, 3> r_O7S_E = {
      ROE[0] * r_O7S_O[0] + ROE[3] * r_O7S_O[1] + ROE[6] * r_O7S_O[2],
      ROE[1] * r_O7S_O[0] + ROE[4] * r_O7S_O[1] + ROE[7] * r_O7S_O[2],
      ROE[2] * r_O7S_O[0] + ROE[5] * r_O7S_O[1] + ROE[8] * r_O7S_O[2]};
  const double alpha = q4 + beta1 + beta2 - PI;
  const double sin_alpha = sin(alpha);
  const double cos_alpha = cos(alpha);
  double lo2 = b1 * b1 + b2 * b2 - 2 * b1 * b2 * cos_alpha;
  double lp2 = lo2 - r_O7S_E[2] * r_O7S_E[2];
  // fixed triangle condition
  if (lp2 < 0) {
    if (-lp2 <= TRIG_DOMAIN_TOL * lo2)
      lp2 = 0;
    else {
      NANOGEOFIK_LOG("ERROR: unable to assemble kinematic chain");
      for (int i = 0; i < 8; ++i) fill(qsols[i].begin(), qsols[i].end(), NAN);
      return 0;
    }
  }
  double sin_gamma_offset = b1 * sin_alpha / sqrt(lo2);
  if (!clamp_trig_roundoff(sin_gamma_offset)) {
    for (auto& solution : qsols) fill(solution.begin(), solution.end(), NAN);
    return 0;
  }
  const double cos_gamma_offset =
      sqrt(std::max(0.0, 1.0 - sin_gamma_offset * sin_gamma_offset));
  const double cg2 =
      cos_beta2 * cos_gamma_offset - sin_beta2 * sin_gamma_offset;
  const double sg2 =
      sin_beta2 * cos_gamma_offset + cos_beta2 * sin_gamma_offset;
  const double Lp2 = r_O7S_E[0] * r_O7S_E[0] + r_O7S_E[1] * r_O7S_E[1];
  const double sqrt_Lp2 = sqrt(Lp2);
  const double phi = nanogeofik_atan::atan2(-r_O7S_E[1], -r_O7S_E[0]);
  double tmp = (Lp2 + a7 * a7 - lp2) / (2 * sqrt_Lp2 * a7);
  // fixed condition
  if (!clamp_trig_roundoff(tmp)) {
    {
      NANOGEOFIK_LOG("ERROR: unable to assemble kinematic chain");
      for (int i = 0; i < 8; ++i) {
        fill(qsols[i].begin(), qsols[i].end(), NAN);
      }
      return 0;
    }
  }
  const double psi = acos(tmp);
  const double sin_psi = sqrt(std::max(0.0, 1.0 - tmp * tmp));
  const double cos_phi = -r_O7S_E[0] / sqrt_Lp2;
  const double sin_phi = -r_O7S_E[1] / sqrt_Lp2;
  const double wrist_cosines[2] = {sin_phi * tmp + cos_phi * sin_psi,
                                   sin_phi * tmp - cos_phi * sin_psi};
  const double wrist_sines[2] = {-(cos_phi * tmp - sin_phi * sin_psi),
                                 -(cos_phi * tmp + sin_phi * sin_psi)};
  double ry, rz;
  double q7s[2] = {-phi - psi - 3 * PI / 4, -phi + psi - 3 * PI / 4};
  unsigned int ind = 0;
  array<double, 3> s2, s3, s4, s5, s6, r4, r6, i_C_O, j_C_O, k_C_O;
  array<double, 6> sol1;
  array<double, 3> sol2;
  for (unsigned int q7_index = 0; q7_index < 2; ++q7_index) {
    const double q7 = q7s[q7_index];
    const double wrist_cos = wrist_cosines[q7_index];
    const double wrist_sin = wrist_sines[q7_index];
    tmp_v = {wrist_cos, wrist_sin, 0};
    s6 = {ROE[0] * tmp_v[0] + ROE[1] * tmp_v[1],
          ROE[3] * tmp_v[0] + ROE[4] * tmp_v[1],
          ROE[6] * tmp_v[0] + ROE[7] * tmp_v[1]};
    tmp_v = {-a7 * wrist_sin, a7 * wrist_cos, 0};
    r6 = {ROE[0] * tmp_v[0] + ROE[1] * tmp_v[1],
          ROE[3] * tmp_v[0] + ROE[4] * tmp_v[1],
          ROE[6] * tmp_v[0] + ROE[7] * tmp_v[1]};
    r6 = {r6[0] + r_O7S_O[0], r6[1] + r_O7S_O[1], r6[2] + r_O7S_O[2]};
    const double r6_norm = Norm(r6);
    k_C_O = {-r6[0] / r6_norm, -r6[1] / r6_norm, -r6[2] / r6_norm};
    Cross_(k_C_O, s6, i_C_O);
    tmp = Norm(i_C_O);
    i_C_O = {i_C_O[0] / tmp, i_C_O[1] / tmp, i_C_O[2] / tmp};
    Cross_(k_C_O, i_C_O, j_C_O);
    ry = s6[0] * j_C_O[0] + s6[1] * j_C_O[1] + s6[2] * j_C_O[2];
    rz = s6[0] * k_C_O[0] + s6[1] * k_C_O[1] + s6[2] * k_C_O[2];
    tmp = -rz * cg2 / (ry * sg2);
    if (!clamp_trig_roundoff(tmp)) continue;
    const double sin_gamma = tmp;
    const double cos_gamma = sqrt(std::max(0.0, 1.0 - sin_gamma * sin_gamma));
    for (int gamma_branch = 0; gamma_branch < 2; ++gamma_branch) {
      tmp_v = {(gamma_branch == 0 ? -sg2 : sg2) * cos_gamma, -sg2 * sin_gamma,
               -cg2};
      s5 = {i_C_O[0] * tmp_v[0] + j_C_O[0] * tmp_v[1] + k_C_O[0] * tmp_v[2],
            i_C_O[1] * tmp_v[0] + j_C_O[1] * tmp_v[1] + k_C_O[1] * tmp_v[2],
            i_C_O[2] * tmp_v[0] + j_C_O[2] * tmp_v[1] + k_C_O[2] * tmp_v[2]};
      Cross_(s5, r6, s4);
      const double inverse_s4_norm = 1.0 / (r6_norm * sg2);
      s4 = {s4[0] * inverse_s4_norm, s4[1] * inverse_s4_norm,
            s4[2] * inverse_s4_norm};
      Cross_(s5, s4, r4);
      r4 = {r6[0] - d5 * s5[0] + a5 * r4[0], r6[1] - d5 * s5[1] + a5 * r4[1],
            r6[2] - d5 * s5[2] + a5 * r4[2]};
      rotate_by_beta1_scaled(s4, r4, s3);
      tmp = s3[1] * s3[1] + s3[0] * s3[0];
      if (tmp > SHOULDER_SING_TOL * SHOULDER_SING_TOL)
        s2 = shoulder_axis_from_s3(s3, tmp);
      else
        s2 = shoulder_axis_from_q1(q1_sing);
      sol1 = q_from_axes_with_q4(s2, s3, s4, s5, s6,
                                 array<double, 3>{ROE[2], ROE[5], ROE[8]}, q4);
      sol2 = q_from_flipped_shoulder(sol1);
      qsols[2 * ind] = {sol1[0], sol1[1], sol1[2], sol1[3],
                        sol1[4], sol1[5], q7};
      check_limits(qsols[2 * ind], 7, tuning);
      qsols[2 * ind + 1] = {sol2[0],           sol2[1],
                            sol2[2],           qsols[2 * ind][3],
                            qsols[2 * ind][4], qsols[2 * ind][5],
                            qsols[2 * ind][6]};
      check_limits(qsols[2 * ind + 1], 3, tuning);
      ind++;
    }
  }
  for (int i = 2 * ind; i < 8; ++i) {
    fill(qsols[i].begin(), qsols[i].end(), NAN);
  }
  return 2 * ind;
}

static unsigned int franka_ik_q6_parallel(const array<double, 3>& r_ES_O,
                                          const array<double, 9>& ROE,
                                          const int sgn,
                                          array<array<double, 7>, 8>& qsols,
                                          const SolverTuning& tuning) {
  const double q1_sing = tuning.q1_sing;
  // The wrist-parallel case of franka_ik_q6() (sin(q6) ~ 0), with
  // sgn = sign(cos(q6)).  Q is a frame parallel to E with its origin at Q.
  array<double, 3> s7 = {ROE[2], ROE[5], ROE[8]};
  array<double, 3> r_QS_O = {r_ES_O[0] + (-dE + sgn * d5) * s7[0],
                             r_ES_O[1] + (-dE + sgn * d5) * s7[1],
                             r_ES_O[2] + (-dE + sgn * d5) * s7[2]};
  array<double, 3> r_SQ_Q = {
      -ROE[0] * r_QS_O[0] - ROE[3] * r_QS_O[1] - ROE[6] * r_QS_O[2],
      -ROE[1] * r_QS_O[0] - ROE[4] * r_QS_O[1] - ROE[7] * r_QS_O[2],
      -ROE[2] * r_QS_O[0] - ROE[5] * r_QS_O[1] - ROE[8] * r_QS_O[2]};
  double tmp = b1 * b1 - r_SQ_Q[2] * r_SQ_Q[2];
  // Clamp round-off only: anything larger is a real offset.
  if (tmp < 0 && -tmp <= TRIG_DOMAIN_TOL * b1 * b1) tmp = 0;
  if (tmp < 0) {
    NANOGEOFIK_LOG("ERROR: unable to assemble kinematic chain");
    for (int i = 0; i < 8; ++i) {
      fill(qsols[i].begin(), qsols[i].end(), NAN);
    }
    return 0;
  }
  double lp = sqrt(tmp);
  array<double, 3> r_SpQ_Q = {r_SQ_Q[0], r_SQ_Q[1], 0};
  double l_SpQ = sqrt(r_SQ_Q[0] * r_SQ_Q[0] + r_SQ_Q[1] * r_SQ_Q[1]);
  double alphas[2], Ls[2];
  double q7;
  Ls[0] = a5 + lp;
  Ls[1] = a5 - lp;
  array<double, 3> tmp_v, r_O6pQ_Q, i_4_Q, r_O4Q_Q, s6_Q, r_O6_Q, s4_Q, s3_Q,
      s2, s3, s4, s5, s6;
  Eigen::Matrix<double, 3, 4> partial_J_Q, partial_J_O;
  Eigen::Matrix3d ROQ;
  ROQ << ROE[0], ROE[1], ROE[2], ROE[3], ROE[4], ROE[5], ROE[6], ROE[7], ROE[8];
  const array<double, 3> k{{0, 0, 1}};
  array<double, 3> s5_Q{{0, 0, -1.0 * sgn}};
  int tmp_sgn;
  unsigned int ind = 0;
  array<double, 6> sol1;
  array<double, 3> sol2;
  for (auto L : Ls) {
    tmp = (-L * L + a7 * a7 + l_SpQ * l_SpQ) / (2 * a7 * l_SpQ);
    if (!clamp_trig_roundoff(tmp)) continue;
    alphas[0] = acos(tmp);
    alphas[1] = -acos(tmp);
    for (auto alpha : alphas) {
      rotate_by_axis_angle(k, alpha, r_SpQ_Q, r_O6pQ_Q);
      r_O6pQ_Q = {a7 * r_O6pQ_Q[0] / l_SpQ, a7 * r_O6pQ_Q[1] / l_SpQ,
                  a7 * r_O6pQ_Q[2] / l_SpQ};
      i_4_Q = {r_SpQ_Q[0] - r_O6pQ_Q[0], r_SpQ_Q[1] - r_O6pQ_Q[1],
               r_SpQ_Q[2] - r_O6pQ_Q[2]};
      tmp = Norm(i_4_Q);
      tmp_sgn = L < 0 ? -1 : 1;
      i_4_Q = {tmp_sgn * i_4_Q[0] / tmp, tmp_sgn * i_4_Q[1] / tmp,
               tmp_sgn * i_4_Q[2] / tmp};
      r_O4Q_Q = {r_O6pQ_Q[0] + a5 * i_4_Q[0], r_O6pQ_Q[1] + a5 * i_4_Q[1],
                 r_O6pQ_Q[2] + a5 * i_4_Q[2]};
      Cross_(r_O6pQ_Q, k, s6_Q);
      s6_Q = {s6_Q[0] / a7, s6_Q[1] / a7, s6_Q[2] / a7};
      r_O6_Q = {r_O6pQ_Q[0], r_O6pQ_Q[1], r_O6pQ_Q[2] - sgn * d5};
      Cross_(i_4_Q, s5_Q, s4_Q);
      tmp_v = {r_O4Q_Q[0] - r_SQ_Q[0], r_O4Q_Q[1] - r_SQ_Q[1],
               r_O4Q_Q[2] - r_SQ_Q[2]};
      rotate_by_sin_cos(s4_Q, sin_beta1, cos_beta1, tmp_v, s3_Q);
      tmp = Norm(s3_Q);
      partial_J_Q << s3_Q[0] / tmp, s4_Q[0], s5_Q[0], s6_Q[0], s3_Q[1] / tmp,
          s4_Q[1], s5_Q[1], s6_Q[1], s3_Q[2] / tmp, s4_Q[2], s5_Q[2], s6_Q[2];
      partial_J_O = ROQ * partial_J_Q;
      s3 = {partial_J_O(0, 0), partial_J_O(1, 0), partial_J_O(2, 0)};
      s4 = {partial_J_O(0, 1), partial_J_O(1, 1), partial_J_O(2, 1)};
      s5 = {partial_J_O(0, 2), partial_J_O(1, 2), partial_J_O(2, 2)};
      s6 = {partial_J_O(0, 3), partial_J_O(1, 3), partial_J_O(2, 3)};
      q7 = nanogeofik_atan::atan2(r_O6pQ_Q[1], -r_O6pQ_Q[0]) + PI / 4;
      tmp = s3[1] * s3[1] + s3[0] * s3[0];
      if (tmp > SHOULDER_SING_TOL * SHOULDER_SING_TOL)
        s2 = shoulder_axis_from_s3(s3, tmp);
      else
        s2 = shoulder_axis_from_q1(q1_sing);
      sol1 = q_from_axes(s2, s3, s4, s5, s6, s7);
      sol2 = q_from_flipped_shoulder(sol1);
      qsols[2 * ind] = {sol1[0], sol1[1], sol1[2], sol1[3],
                        sol1[4], sol1[5], q7};
      check_limits(qsols[2 * ind], 7, tuning);
      qsols[2 * ind + 1] = {sol2[0],           sol2[1],
                            sol2[2],           qsols[2 * ind][3],
                            qsols[2 * ind][4], qsols[2 * ind][5],
                            qsols[2 * ind][6]};
      check_limits(qsols[2 * ind + 1], 3, tuning);
      ind++;
    }
  }
  for (int i = 2 * ind; i < 8; ++i) {
    fill(qsols[i].begin(), qsols[i].end(), NAN);
  }
  return 2 * ind;
}

// The parallel construction and the closed form, for a pose past the type-2
// hand-over and a rotation already repaired. Shared by franka_ik_q6() and the
// near-parallel path (q6_near_parallel()), which runs it with limits off.
#if defined(__GNUC__) || defined(__clang__)
__attribute__((always_inline))
#endif
static inline unsigned int franka_ik_q6_assemble(
    const array<double, 3>& r_ES_O, const array<double, 9>& ROE,
    const double q6, const double sg1, const double cos_q6,
    array<array<double, 7>, 8>& qsols, const SolverTuning& tuning,
    const bool allow_parallel = true) {
  const double q1_sing = tuning.q1_sing;
  array<double, 3> tmp_v;
  // Wrist nearly parallel to k_E: the closed form below divides by sin(q6),
  // and its cone step subtracts two O(a7/sin(q6)) quantities whose
  // difference is O(sin(q6)), so at |sin(q6)| < SING_TOL it carries only
  // ~5 significant digits. The parallel construction works with O(1)
  // quantities and stays exact across this whole sliver, so it goes first.
  // It can fail to assemble for individual poses, though; those fall
  // through to the closed form.
  if (allow_parallel && sg1 * sg1 < WRIST_PARALLEL_TOL * WRIST_PARALLEL_TOL) {
    const unsigned int n_parallel =
        franka_ik_q6_parallel(r_ES_O, ROE, cos_q6 >= 0 ? 1 : -1, qsols, tuning);
    if (n_parallel > 0) return n_parallel;
  }

  // Not wrist-parallel: the closed form.
  array<double, 3> s7 = {ROE[2], ROE[5], ROE[8]};
  const double cg1 = -cos_q6;  // cos(pi-q6)
  array<double, 3> r_O7S_O = {r_ES_O[0] - dE * ROE[2], r_ES_O[1] - dE * ROE[5],
                              r_ES_O[2] - dE * ROE[8]};
  array<double, 3> r_PS_O = {r_O7S_O[0] + (a7 * cg1 / sg1) * s7[0],
                             r_O7S_O[1] + (a7 * cg1 / sg1) * s7[1],
                             r_O7S_O[2] + (a7 * cg1 / sg1) * s7[2]};
  double lP = Norm(r_PS_O);
  double lC = a7 / sg1;
  double Cx = -(ROE[0] * r_PS_O[0] + ROE[3] * r_PS_O[1] + ROE[6] * r_PS_O[2]);
  double Cy = -(ROE[1] * r_PS_O[0] + ROE[4] * r_PS_O[1] + ROE[7] * r_PS_O[2]);
  double Cz = -(ROE[2] * r_PS_O[0] + ROE[5] * r_PS_O[1] + ROE[8] * r_PS_O[2]);
  double c = sqrt(a5 * a5 + (lC + d5) * (lC + d5));
  double tmp = (-b1 * b1 + lP * lP + c * c) / (2 * lP * c);
  // Round-off only: a looser clamp assembled poses micrometres out of reach
  // into rows that miss them by as much.
  if (!clamp_trig_roundoff(tmp)) {
    {
      NANOGEOFIK_LOG("ERROR: unable to assemble kinematic chain");
      for (int i = 0; i < 8; ++i) {
        fill(qsols[i].begin(), qsols[i].end(), NAN);
      }
      return 0;
    }
  }
  // sin^2(tau) = (b1-(lP-c))*(b1+(lP-c))*(lP+c-b1)*(lP+c+b1) / (2*lP*c)^2
  // is Heron's formula for this triangle.  Every factor is a difference of
  // like-sized lengths, so unlike 1 - tmp*tmp it keeps full relative
  // precision as the triangle flattens (tmp -> +-1) -- exactly the
  // wrist-near-parallel regime where the construction divides by sin(q6).
  const double lP_minus_c = lP - c;
  const double lP_plus_c = lP + c;
  const double sin_tau =
      sqrt(std::max(0.0, (b1 - lP_minus_c) * (b1 + lP_minus_c) *
                             (lP_plus_c - b1) * (lP_plus_c + b1))) /
      (2 * lP * c);
  unsigned int n_gamma_sols = 1;
  if ((d3 + d5 + lC < lP) && (lP < b1 + c)) n_gamma_sols = 2;
  // gamma2 is base+tau for the normal elbow assembly and base-tau for
  // the rare second assembly.  cos(gamma2) and |sin(gamma2)| are composed
  // directly from the triangle ratios instead of evaluating acos, atan,
  // and then cos/sin again; composing both avoids the complement-of-a-
  // complement loss in 1 - cos(gamma2)^2, which is what keeps the fourth
  // joint axis unit-length here.
  const double base_numerator = d5 + lC;
  double cos_gamma2s[2] = {(base_numerator * tmp - a5 * sin_tau) / c,
                           (base_numerator * tmp + a5 * sin_tau) / c};
  double sin_gamma2s[2] = {(sin_tau * base_numerator + tmp * a5) / c,
                           (sin_tau * base_numerator - tmp * a5) / c};
  const double cone_denominator = fabs(sg1) * sqrt(Cx * Cx + Cy * Cy);
  const double u2_x = Cx * sg1;
  const double u2_y = Cy * sg1;
  const double u2 = nanogeofik_atan::atan2(u2_x, u2_y);
  const double sin_u2 = u2_x / cone_denominator;
  const double cos_u2 = u2_y / cone_denominator;

  array<array<double, 3>, 4> s5s;
  array<double, 4> inverse_s4_norms;
  double q7s[4];
  double d, u1;
  unsigned int n_sols = 0;
  for (unsigned int i = 0; i < n_gamma_sols; i++) {
    d = lP * cos_gamma2s[i];
    tmp = (d + Cz * cg1) / cone_denominator;
    if (tmp > 1) {
      if ((tmp - 1) * (tmp - 1) < TRIG_DOMAIN_TOL * TRIG_DOMAIN_TOL)
        tmp = 1;
      else
        continue;
    } else if (tmp < -1) {
      if ((tmp + 1) * (tmp + 1) < TRIG_DOMAIN_TOL * TRIG_DOMAIN_TOL)
        tmp = -1;
      else
        continue;
    }
    u1 = asin(tmp);
    const double sin_u1 = tmp;
    const double cos_u1 = sqrt(std::max(0.0, 1.0 - sin_u1 * sin_u1));
    q7s[n_sols] = 5 * PI / 4 - u1 + u2;
    tmp_v = {-sg1 * (cos_u1 * cos_u2 + sin_u1 * sin_u2),
             -sg1 * (sin_u1 * cos_u2 - cos_u1 * sin_u2), cg1};
    column_1s_times_vec(ROE, tmp_v, s5s[n_sols]);
    const double inverse_s4_norm = 1.0 / (lP * fabs(sin_gamma2s[i]));
    inverse_s4_norms[n_sols] = inverse_s4_norm;
    n_sols++;
    q7s[n_sols] = PI / 4 + u1 + u2;
    tmp_v = {sg1 * (cos_u1 * cos_u2 - sin_u1 * sin_u2),
             -sg1 * (sin_u1 * cos_u2 + cos_u1 * sin_u2), cg1};
    column_1s_times_vec(ROE, tmp_v, s5s[n_sols]);
    inverse_s4_norms[n_sols] = inverse_s4_norm;
    n_sols++;
  }

  array<double, 3> s2, s3, s4, s6, r4, r6;
  array<double, 6> sol1;
  array<double, 3> sol2;
  unsigned int assembled_sols = 0;
  for (unsigned int i = 0; i < n_sols; i++) {
    r6 = {r_PS_O[0] - lC * s5s[i][0], r_PS_O[1] - lC * s5s[i][1],
          r_PS_O[2] - lC * s5s[i][2]};
    tmp_v = {r_O7S_O[0] - r6[0], r_O7S_O[1] - r6[1], r_O7S_O[2] - r6[2]};
    Cross_(s7, tmp_v, s6);
    s6 = {s6[0] * inv_a7, s6[1] * inv_a7, s6[2] * inv_a7};
    Cross_(s5s[i], r6, s4);
    s4 = {s4[0] * inverse_s4_norms[i], s4[1] * inverse_s4_norms[i],
          s4[2] * inverse_s4_norms[i]};
    Cross_(s5s[i], s4, tmp_v);
    r4 = {r6[0] - d5 * s5s[i][0] + a5 * tmp_v[0],
          r6[1] - d5 * s5s[i][1] + a5 * tmp_v[1],
          r6[2] - d5 * s5s[i][2] + a5 * tmp_v[2]};
    tmp = Norm(r4);
    // r4 is the shoulder-to-joint-4 vector and must have the fixed upper-arm
    // length. Cone roots that violate this invariant are algebraic artifacts.
    if (fabs(tmp - b1) > SING_TOL) continue;
    rotate_by_sin_cos(s4, sin_beta1, cos_beta1, r4, s3);
    s3 = {s3[0] / tmp, s3[1] / tmp, s3[2] / tmp};
    tmp = s3[1] * s3[1] + s3[0] * s3[0];
    if (tmp > SHOULDER_SING_TOL * SHOULDER_SING_TOL)
      s2 = shoulder_axis_from_s3(s3, tmp);
    else
      s2 = shoulder_axis_from_q1(q1_sing);
    sol1 = q_from_axes_with_q6(s2, s3, s4, s5s[i], s6, q6);
    sol2 = q_from_flipped_shoulder(sol1);
    qsols[2 * assembled_sols] = {sol1[0], sol1[1], sol1[2], sol1[3],
                                 sol1[4], sol1[5], q7s[i]};
    check_limits(qsols[2 * assembled_sols], 7, tuning);
    qsols[2 * assembled_sols + 1] = {sol2[0],
                                     sol2[1],
                                     sol2[2],
                                     qsols[2 * assembled_sols][3],
                                     qsols[2 * assembled_sols][4],
                                     qsols[2 * assembled_sols][5],
                                     qsols[2 * assembled_sols][6]};
    check_limits(qsols[2 * assembled_sols + 1], 3, tuning);
    assembled_sols++;
  }
  for (int i = 2 * assembled_sols; i < 8; ++i) {
    fill(qsols[i].begin(), qsols[i].end(), NAN);
  }
  return 2 * assembled_sols;
}

// Near the wrist-parallel configurations (q6 near 0 or pi) neither
// construction is exact. The closed form cancels O(a7/sin(q6)) terms, so its
// rows drift off the pose by up to ~1e-3 m for |sin(q6)| ~ 1e-7 and round-off
// can move a joint past a stop even at |sin(q6)| near 0.008. The parallel
// construction pins q6 to exactly 0 or pi. In the inner band every
// assembled arm is polished by Gauss-Newton on the six free
// joints with q6 held at the request, and arms that do not converge onto the
// pose are dropped.
constexpr double Q6_POLISH_BAND = 3e-3;
constexpr double Q6_STOP_BAND = 1e-2;
// A polished arm reproduces the pose to this (max abs entry of the pose
// matrix difference, metres or unitless).
constexpr double POLISH_ACCEPT_TOL = 1e-12;
// Stop polishing once the error is down at the floor of franka_fk itself.
constexpr double POLISH_FLOOR = 4e-15;
constexpr int POLISH_MAX_ITERATIONS = 6;

// Gauss-Newton on the joints other than q[locked], towards the pose (r, ROE).
// True if the arm reproduces the pose to POLISH_ACCEPT_TOL.
static bool polish_locked_arm(array<double, 7>& q, const int locked,
                              const array<double, 3>& r,
                              const array<double, 9>& ROE) {
  for (int iteration = 0;; ++iteration) {
    for (double v : q)
      if (!std::isfinite(v)) return false;
    // Keep the scalar chain arithmetic during polishing. Near a singularity
    // one ulp of pose residual can move a free joint by many more ulps.
    const Eigen::Matrix4d T = tcp_fk<false>(q);
    double error = 0.0;
    Eigen::Matrix<double, 6, 1> e;
    Eigen::Vector3d omega = Eigen::Vector3d::Zero();
    for (int i = 0; i < 3; ++i) {
      e[i] = r[i] - T(i, 3);
      error = std::max(error, fabs(e[i]));
      const Eigen::Vector3d target(ROE[i], ROE[3 + i], ROE[6 + i]);
      omega += T.block<3, 1>(0, i).cross(target);
      for (int j = 0; j < 3; ++j)
        error = std::max(error, fabs(T(i, j) - ROE[3 * i + j]));
    }
    if (error <= POLISH_FLOOR) return true;
    if (iteration == POLISH_MAX_ITERATIONS) return error <= POLISH_ACCEPT_TOL;
    e.tail<3>() = 0.5 * omega;
    const array<array<double, 6>, 7> Jt =
        chain_J_from_q<false>(q, Frame::EndEffector);
    Eigen::Matrix<double, 6, 6> A;
    for (int joint = 0, column = 0; joint < 7; ++joint) {
      if (joint == locked) continue;
      for (int k = 0; k < 3; ++k) {
        A(k, column) = Jt[joint][3 + k];  // linear
        A(3 + k, column) = Jt[joint][k];  // angular
      }
      ++column;
    }
    // At q6 = 0 or pi axes 5 and 7 coincide and A loses rank. Damped normal
    // equations take (nearly) the minimum-norm step there, which moves q5 and
    // q7 together, at a fraction of the cost of a rank-revealing solve.
    Eigen::Matrix<double, 6, 6> AtA = A.transpose() * A;
    AtA.diagonal().array() += 1e-14 * AtA.diagonal().maxCoeff();
    const Eigen::Matrix<double, 6, 1> step =
        AtA.ldlt().solve(A.transpose() * e);
    for (int joint = 0, column = 0; joint < 7; ++joint) {
      if (joint == locked) continue;
      q[joint] += step[column++];
    }
  }
}

// The arms of franka_ik_q6() in the polishing band, raw: no joint limits
// applied. Returns the row count; rows past it are NaN.
static NANOGEOFIK_NOINLINE unsigned int q6_near_parallel(
    const array<double, 3>& r_ES_O, const array<double, 9>& ROE,
    const double q6, const double sg1, const double cos_q6,
    array<array<double, 7>, 8>& rows, const SolverTuning& tuning) {
  SolverTuning unchecked = tuning;
  unchecked.limit_preset = LimitPreset::None;
  unchecked.custom_limits = nullptr;
  // Seeds: whatever franka_ik_q6_assemble() picks (the parallel
  // construction inside the sliver) and, inside the sliver, the closed form
  // too, since each can lose arms the other finds there.
  array<array<double, 7>, 16> seeds;
  array<array<double, 7>, 8> assembled;
  unsigned int n_seeds =
      franka_ik_q6_assemble(r_ES_O, ROE, q6, sg1, cos_q6, assembled, unchecked);
  // Outside the inner band the pose is accurate, but cancellation can
  // still push a reconstructed joint across a stop. Only pay for Newton
  // when a wrapped joint is within a microradian of a boundary.
  if (fabs(sg1) >= Q6_POLISH_BAND) {
    bool near_stop = false;
    if (tuning.check_joint_limits && tuning.limit_preset != LimitPreset::None) {
      const JointLimits& limits = resolve_limits(tuning);
      SolverTuning wrap = tuning;
      wrap.check_joint_limits = false;
      for (unsigned int k = 0; k < n_seeds && !near_stop; ++k) {
        auto q = assembled[k];
        check_limits(q, 7, wrap);
        for (int j = 0; j < 7; ++j)
          if (j != 5 && (fabs(q[j] - limits.lower[j]) < 1e-6 ||
                         fabs(q[j] - limits.upper[j]) < 1e-6))
            near_stop = true;
      }
    }
    if (!near_stop) {
      rows = assembled;
      return n_seeds;
    }
  }
  for (unsigned int k = 0; k < n_seeds; ++k) seeds[k] = assembled[k];
  if (sg1 != 0.0 && sg1 * sg1 < WRIST_PARALLEL_TOL * WRIST_PARALLEL_TOL) {
    const unsigned int n_closed = franka_ik_q6_assemble(
        r_ES_O, ROE, q6, sg1, cos_q6, assembled, unchecked, false);
    for (unsigned int k = 0; k < n_closed; ++k)
      seeds[n_seeds + k] = assembled[k];
    n_seeds += n_closed;
  }
  const array<double, 3> r = {r_ES_O[0], r_ES_O[1], r_ES_O[2] + d1};
  unsigned int n = 0;
  // Odd rows are the shoulder flips of the even ones: polish each arm once.
  for (unsigned int k = 0; k < n_seeds && n < 8; k += 2) {
    array<double, 7> q = seeds[k];
    q[5] = q6;
    if (!polish_locked_arm(q, 5, r, ROE)) continue;
    // At a shoulder singularity only q1 + q3 is determined, and the polish
    // step moves both: restore the q1_sing convention.
    if (fabs(sin(q[1])) <= SHOULDER_SING_TOL) {
      q[2] += q[0] - tuning.q1_sing;
      q[0] = tuning.q1_sing;
    }
    for (const int j : {0, 2}) q[j] = remainder(q[j], TWO_PI);
    bool duplicate = false;
    for (unsigned int m = 0; m < n && !duplicate; m += 2) {
      double difference = 0.0;
      for (int j = 0; j < 7; ++j)
        difference =
            std::max(difference, fabs(remainder(q[j] - rows[m][j], TWO_PI)));
      duplicate = difference < 1e-9;
    }
    if (duplicate) continue;
    rows[n] = q;
    const array<double, 3> flipped = q_from_flipped_shoulder(
        array<double, 6>{q[0], q[1], q[2], q[3], q[4], q[5]});
    rows[n + 1] = {flipped[0], flipped[1], flipped[2], q[3], q[4], q[5], q[6]};
    n += 2;
  }
  for (unsigned int k = n; k < 8; ++k) fill(rows[k].begin(), rows[k].end(), NAN);
  return n;
}

// Type-2 singularity: axis 7 passes through the shoulder (to within
// SING_TOL), and the q4, q5 and q6 solvers lose their construction. Along the
// self-motion q4, q5 and q6 then barely change -- by about 25x the distance
// from the singularity, 2.5e-4 rad at the edge of the band -- so most locked
// values are unreachable, and a reachable one is reached far along the
// self-motion. The self-motion is parameterised by q7: sample it with the q7
// solver, find on each arm where joint `locked` takes the requested value
// (the crossing nearest tuning.q7_sing), refine it on q7 and polish the arm
// onto the pose with the lock held exactly. Arms that never reach the value
// return nothing. Raw rows: no joint limits applied. Returns the row count;
// rows past it are NaN.
constexpr int TYPE2_SAMPLES = 64;
constexpr int TYPE2_REFINE_ITERATIONS = 60;
// A crossing is refined until the locked joint is this close to the request.
// It has to be near round-off: so close to the singularity the polish cannot
// move along the self-motion, so whatever error is left in the lock stays
// as a pose error it cannot remove.
constexpr double TYPE2_MATCH_TOL = 1e-14;
// A locked value this far from every arm at q7_sing is out of reach: 200x
// the largest change along the self-motion seen in the band.
constexpr double TYPE2_REACH = 0.05;

static NANOGEOFIK_NOINLINE unsigned int type2_locked_rows(
    const array<double, 3>& r, const array<double, 9>& ROE_in, const int locked,
    const double value, array<array<double, 7>, 8>& rows,
    const SolverTuning& tuning) {
  array<double, 9> ROE_repaired;
  const array<double, 9>& ROE = orthonormalized_rotation(ROE_in, ROE_repaired);
  SolverTuning unchecked = tuning;
  unchecked.limit_preset = LimitPreset::None;
  unchecked.custom_limits = nullptr;
  // The arm a = 2 * elbow + cone of the q7 solver at one q7: row 2a. Its
  // locked-joint error is NaN if the arm does not assemble there.
  auto error_at = [&](const double q7, const int arm,
                      array<double, 7>* q) -> double {
    array<array<double, 7>, 8> sample;
    const unsigned int n = franka_ik_q7(r, ROE, q7, sample, unchecked);
    if (2 * arm >= static_cast<int>(n)) return NAN;
    if (q) *q = sample[2 * arm];
    return remainder(sample[2 * arm][locked] - value, TWO_PI);
  };
  // Every arm assembled at q7_sing and far from the request: no arm gets
  // there (the common case), so skip the sampling.
  {
    array<array<double, 7>, 8> sample;
    if (franka_ik_q7(r, ROE, tuning.q7_sing, sample, unchecked) == 8) {
      bool far = true;
      for (int arm = 0; arm < 4; ++arm)
        far = far && fabs(remainder(sample[2 * arm][locked] - value, TWO_PI)) >
                         TYPE2_REACH;
      if (far) {
        for (auto& row : rows) fill(row.begin(), row.end(), NAN);
        return 0;
      }
    }
  }
  double errors[TYPE2_SAMPLES + 1][4];
  const double step = TWO_PI / TYPE2_SAMPLES;
  const double start = tuning.q7_sing - PI;
  for (int s = 0; s <= TYPE2_SAMPLES; ++s) {
    array<array<double, 7>, 8> sample;
    const unsigned int n =
        franka_ik_q7(r, ROE, start + s * step, sample, unchecked);
    for (int arm = 0; arm < 4; ++arm)
      errors[s][arm] = 2 * arm < static_cast<int>(n)
                           ? remainder(sample[2 * arm][locked] - value, TWO_PI)
                           : NAN;
  }
  unsigned int n = 0;
  for (int arm = 0; arm < 4 && n < 8; ++arm) {
    // The crossing nearest q7_sing.
    double best_q7 = NAN;
    double best_distance = INFINITY;
    auto consider = [&](const double q7_root) {
      const double distance = fabs(remainder(q7_root - tuning.q7_sing, TWO_PI));
      if (distance < best_distance) {
        best_distance = distance;
        best_q7 = q7_root;
      }
    };
    // Illinois regula falsi on a bracket whose errors differ in sign.
    auto refine = [&](double q7_lo, double lo, double q7_hi, double hi) {
      int side = 0;
      double q7_root = q7_lo;
      for (int it = 0; it < TYPE2_REFINE_ITERATIONS; ++it) {
        q7_root = (q7_lo * hi - q7_hi * lo) / (hi - lo);
        const double e = error_at(q7_root, arm, nullptr);
        if (!std::isfinite(e) || fabs(e) <= TYPE2_MATCH_TOL ||
            !(fmin(q7_lo, q7_hi) < q7_root && q7_root < fmax(q7_lo, q7_hi)))
          break;
        if ((e < 0.0) == (lo < 0.0)) {
          q7_lo = q7_root;
          lo = e;
          if (side == -1) hi *= 0.5;
          side = -1;
        } else {
          q7_hi = q7_root;
          hi = e;
          if (side == 1) lo *= 0.5;
          side = 1;
        }
      }
      consider(q7_root);
    };
    auto usable = [&](const int s) {
      // A jump of the error by about 2 pi is the wrap, not a crossing.
      return std::isfinite(errors[s][arm]) &&
             std::isfinite(errors[s + 1][arm]) &&
             fabs(errors[s + 1][arm] - errors[s][arm]) < PI;
    };
    for (int s = 0; s < TYPE2_SAMPLES; ++s) {
      if (!usable(s)) continue;
      const double lo = errors[s][arm], hi = errors[s + 1][arm];
      const double q7_lo = start + s * step;
      if (fabs(lo) <= TYPE2_MATCH_TOL)
        consider(q7_lo);
      else if ((lo < 0.0) != (hi < 0.0) && fabs(hi) > TYPE2_MATCH_TOL)
        refine(q7_lo, lo, q7_lo + step, hi);
    }
    // A request near an extremum of the locked joint has both its crossings
    // inside one sample interval, which then shows no change of sign. At each
    // sample nearer the request than both neighbours, find the extremum by
    // successive parabolic interpolation and look for a crossing on the way.
    // The samples go round a full turn: the last one is the first again, and
    // the triple around it takes its right neighbour from the start.
    for (int s = 1; s <= TYPE2_SAMPLES; ++s) {
      const int next = s % TYPE2_SAMPLES;  // the pair (s, s + 1), wrapped
      if (!usable(s - 1) || !usable(next)) continue;
      double x[3] = {start + (s - 1) * step, start + s * step,
                     start + (s + 1) * step};
      double e[3] = {errors[s - 1][arm], errors[s][arm], errors[next + 1][arm]};
      if (!(fabs(e[1]) < fabs(e[0]) && fabs(e[1]) < fabs(e[2]))) continue;
      if ((e[0] < 0.0) != (e[1] < 0.0) || (e[2] < 0.0) != (e[1] < 0.0))
        continue;  // Crossings already bracketed above.
      for (int it = 0; it < TYPE2_REFINE_ITERATIONS; ++it) {
        const double d01 = (e[1] - e[0]) / (x[1] - x[0]);
        const double d12 = (e[2] - e[1]) / (x[2] - x[1]);
        const double curvature = (d12 - d01) / (x[2] - x[0]);
        if (!(curvature != 0.0)) break;
        const double vertex = 0.5 * (x[1] + x[2]) - d12 / (2.0 * curvature);
        if (!(x[0] < vertex && vertex < x[2]) || vertex == x[1]) break;
        const double ev = error_at(vertex, arm, nullptr);
        if (!std::isfinite(ev)) break;
        if (fabs(ev) <= TYPE2_MATCH_TOL) {
          consider(vertex);
          break;
        }
        if ((ev < 0.0) != (e[1] < 0.0)) {
          // Past the request: a crossing on each side of the vertex.
          refine(x[0], e[0], vertex, ev);
          refine(vertex, ev, x[2], e[2]);
          break;
        }
        if (!(fabs(ev) < fabs(e[1]))) break;  // At the extremum, short of it.
        // Keep the three points around the new best.
        if (vertex < x[1]) {
          x[2] = x[1];
          e[2] = e[1];
        } else {
          x[0] = x[1];
          e[0] = e[1];
        }
        x[1] = vertex;
        e[1] = ev;
      }
    }
    if (std::isnan(best_q7)) continue;
    array<double, 7> q;
    if (!std::isfinite(error_at(best_q7, arm, &q))) continue;
    q[locked] = value;
    if (!polish_locked_arm(q, locked, r, ROE)) continue;
    // At a shoulder singularity only q1 + q3 is determined, and the polish
    // step moves both: restore the q1_sing convention.
    if (fabs(sin(q[1])) <= SHOULDER_SING_TOL) {
      q[2] += q[0] - tuning.q1_sing;
      q[0] = tuning.q1_sing;
    }
    for (const int j : {0, 2, 6}) q[j] = remainder(q[j], TWO_PI);
    bool duplicate = false;
    for (unsigned int m = 0; m < n && !duplicate; m += 2) {
      double difference = 0.0;
      for (int j = 0; j < 7; ++j)
        difference =
            std::max(difference, fabs(remainder(q[j] - rows[m][j], TWO_PI)));
      duplicate = difference < 1e-9;
    }
    if (duplicate) continue;
    rows[n] = q;
    const array<double, 3> flipped = q_from_flipped_shoulder(
        array<double, 6>{q[0], q[1], q[2], q[3], q[4], q[5]});
    rows[n + 1] = {flipped[0], flipped[1], flipped[2], q[3], q[4], q[5], q[6]};
    n += 2;
  }
  for (unsigned int k = n; k < 8; ++k)
    fill(rows[k].begin(), rows[k].end(), NAN);
  return n;
}

// franka_ik_q4/q5/q6 at a type-2 singularity: type2_locked_rows() with the
// caller's limits applied.
static NANOGEOFIK_COLD unsigned int type2_locked(
    const array<double, 3>& r, const array<double, 9>& ROE, const int locked,
    const double value, array<array<double, 7>, 8>& qsols,
    const SolverTuning& tuning) {
  const unsigned int n =
      type2_locked_rows(r, ROE, locked, value, qsols, tuning);
  for (unsigned int k = 0; k < n; ++k) check_limits(qsols[k], 7, tuning);
  return n;
}

// The Jacobian solvers at a type-2 singularity; see save_J_sol() for the
// shoulder-flipped Jacobian.
static NANOGEOFIK_COLD unsigned int type2_locked_J(
    const array<double, 3>& r, const array<double, 9>& ROE, const int locked,
    const double value, array<array<array<double, 6>, 7>, 8>& Jsols,
    array<array<double, 7>, 8>& qsols, const bool joint_angles,
    const Frame Jacobian_ee, const SolverTuning& tuning) {
  array<array<double, 7>, 8> rows;
  const unsigned int n = type2_locked_rows(r, ROE, locked, value, rows, tuning);
  for (unsigned int k = 0; k < 8; ++k) {
    if (k < n && k % 2 == 0) {
      Jsols[k] = J_from_q(rows[k], Jacobian_ee);
    } else if (k < n) {
      Jsols[k] = Jsols[k - 1];
      for (double& v : Jsols[k][1]) v = -v;
    } else {
      for (auto& row : Jsols[k]) fill(row.begin(), row.end(), NAN);
    }
    qsols[k] = rows[k];
    if (k < n && joint_angles)
      check_limits(qsols[k], 7, tuning);
    else if (!joint_angles)
      fill(qsols[k].begin(), qsols[k].end(), NAN);
  }
  return n;
}

NANOGEOFIK_TARGET_CLONES
unsigned int franka_ik_q6(const array<double, 3>& r,
                          const array<double, 9>& ROE_in, const double q6,
                          array<array<double, 7>, 8>& qsols,
                          const SolverTuning& tuning) {
  if (!valid_ik_input(r, ROE_in, q6, tuning)) return reject_input(qsols);
  array<double, 3> r_ES_O = {r[0], r[1], r[2] - d1};
  array<double, 3> tmp_v = {r_ES_O[1] * ROE_in[8] - r_ES_O[2] * ROE_in[5],
                            r_ES_O[2] * ROE_in[2] - r_ES_O[0] * ROE_in[8],
                            r_ES_O[0] * ROE_in[5] - r_ES_O[1] * ROE_in[2]};
  if (tmp_v[0] * tmp_v[0] + tmp_v[1] * tmp_v[1] + tmp_v[2] * tmp_v[2] <
      SING_TOL * SING_TOL)
    return type2_locked(r, ROE_in, 5, q6, qsols, tuning);
  // See orthonormalized_rotation(). (The type-2 path repairs its own.)
  array<double, 9> ROE_repaired;
  const array<double, 9>& ROE = orthonormalized_rotation(ROE_in, ROE_repaired);
  const double sg1 = sin(q6);  // sin(pi-q6)
  const double cos_q6 = cos(q6);
  if (fabs(sg1) < Q6_STOP_BAND) {
    const unsigned int n = q6_near_parallel(r_ES_O, ROE, q6, sg1, cos_q6,
                                            qsols, tuning);
    for (unsigned int k = 0; k < n; ++k) check_limits(qsols[k], 7, tuning);
    return n;
  }
  return franka_ik_q6_assemble(r_ES_O, ROE, q6, sg1, cos_q6, qsols, tuning);
}

// ============================================================================
// Derivation of the q5 quartic
// ============================================================================
//
// The paper (Sec. 2) leaves the q5 solver to future work.  Eliminating the
// wrist-cone angle leaves one scalar equation in the wrist-circle angle
// delta = pi/4 - q7, which in the right variable reduces to a quartic, so the
// solver here is closed-form.
//
// Frame C is built as in Sec. 3: k_C = -r6/l, i_C = (k_C x s6)/|k_C x s6|,
// j_C = k_C x i_C, with the solved wrist axes written as
//
//   s6 = (0, sy, sz)_C,     s5 = (-sa2 cos(g), -sa2 sin(g), -ca2)_C,
//
// where sa2/ca2 come from the elbow triangle S-O4-O6 and g is the cone
// angle.  The wrist closure s5.s6 = 0 gives sin(g) = -sz*ca2/(sy*sa2), and
// the locked-joint definition q5 = atan2((s4 x s6).s5, s4.s6), together
// with s4 = s5 x r6/(l*|sa2|), gives the exact identities
//
//   sin(q5) = sz / sa2      and      cos(q5) = -sy*cos(g).
//
// With S5 := sin(q5) fixed by the caller, the first identity is a scalar
// equation in delta alone,
//
//   F(delta) = sz(delta) - sa2(delta)*S5 = 0,
//   sz(delta) = -(s6.r_O7S)/l(delta).
//
// The reduction to a polynomial turns on writing that equation in
//
//   u = delta - psi,   w = cos(u),
//   psi = atan2(r_O7S.j_E, r_O7S.i_E),   h = |(r_O7S.i_E, r_O7S.j_E)|,
//
// because both quantities F is built from are then rational in w up to two
// square roots.  With l^2 = A - B*w (A = |r_O7S|^2 + a7^2, B = 2*a7*h),
//
//   sz  = h*sin(u)/l,
//   sa2 = [sin(beta2)*(l^2 - K) + s*cos(beta2)*sqrt(D)] / (2*b2*l),
//   K   = b1^2 - b2^2,   D = 4*b2^2*l^2 - (l^2 - K)^2,
//
// where s = +-1 selects the elbow assembly.  The single power of l in sa2's
// denominator is exactly the one sz carries, so multiplying F = 0 through by
// 2*b2*l clears it completely:
//
//   2*b2*h*sin(u) = S5*[sin(beta2)*(l^2 - K) + s*cos(beta2)*sqrt(D)].
//
// What is left is linear in w (l^2 - K), quadratic in w (D), and carries the
// two radicals sin(u) = e*sqrt(1 - w^2) and sqrt(D).  Squaring twice removes
// both and leaves, with T(w) := Q^2*(1 - w^2) + p(w)^2 - M^2*D(w) quadratic
// in w,
//
//   T(w)^2 - 4*Q^2*p(w)^2*(1 - w^2) = 0,
//   Q = 2*b2*h,   p(w) = S5*sin(beta2)*(l^2 - K),   M = S5*cos(beta2),
//
// a quartic in w whose root set contains every root of F for both elbow
// assemblies and both signs of sin(u) at once.  One quartic therefore
// replaces the sweep. We isolate its real roots in [-1, 1], then check
// both candidate angles u = +-acos(w) for each root. Evaluating F picks
// out which of the four sign combinations each candidate actually solves.
//
// An assembled arm must reproduce the requested joint value this closely.
constexpr double Q5_LOCK_VERIFY_TOL = 1e-7;
// Roots closer than this on the same branch are the same solution.
constexpr double Q5_ROOT_DUP_TOL = 1e-9;
// Solutions closer than this (per joint, wrapped) are duplicates.
constexpr double Q5_SOLUTION_DUP_TOL = 1e-8;
// Defensive cap on roots; each yields at most two solutions (shoulder flip).
constexpr unsigned int Q5_MAX_ROOTS = 8;
// A candidate whose residual is still this large is a wrong sign combination
// from the double squaring rather than a root: those sit at O(1), so the gate
// only has to separate zero from that.  Everything past it is refined and then
// judged by the assemble-and-verify gate.
constexpr double Q5_ROOT_CANDIDATE_TOL = 1e-2;
// A polished candidate at or below this has reached the residual's own noise
// floor and is a simple root.  Above it, the candidate sits near a critical
// point of F, where Newton stalls and the pair has to be resolved directly.
constexpr double Q5_ROOT_CONVERGED_TOL = 1e-12;
// A stalled candidate this close to zero is a genuine repeated root: F touches
// the level rather than crossing it, and the two solutions have merged.
constexpr double Q5_TANGENCY_ACCEPT_TOL = 1e-9;
// Relative slack for reading a double root off a critical point of the
// quartic.  Deliberately loose: emitting a candidate that turns out not to be
// a root costs one residual evaluation, missing a merged pair of solutions
// costs correctness.
constexpr double Q5_DOUBLE_ROOT_TOL = 1e-7;

// remainder(x, 2*pi) without the libm call.  Every comparison the solver
// makes against the result is against a tolerance many orders of magnitude
// above the rounding this introduces.
static inline double q5_wrap_two_pi(const double x) {
  return x - TWO_PI * std::rint(x * (1.0 / TWO_PI));
}

struct Q5Root {
  double delta;
  double cos_delta;
  double sin_delta;
  unsigned int branch;  // elbow assembly: 0 -> beta2+actmp, 1 -> beta2-actmp.
};

// Shared scalars of a root solve: projections of r_O7S on the wrist-circle
// basis and the requested sin(q5).
struct Q5ScanCtx {
  double ro_iE;
  double ro_jE;
  double ro_R2;
  double sin_q5;
};

// F(delta) for one elbow assembly; false where the chain cannot assemble.
static inline bool q5_residual(const double cos_d, const double sin_d,
                               const double ro_iE, const double ro_jE,
                               const double ro_R2, const double sin_q5,
                               const unsigned int branch, double& f_out) {
  const double ro_i6 = ro_iE * cos_d + ro_jE * sin_d;
  const double l2 = ro_R2 + a7 * a7 - 2.0 * a7 * ro_i6;
  if (!(l2 > 1e-12)) return false;
  const double l = sqrt(l2);
  // The elbow-down assembly only exists inside the flat window, exactly as
  // in franka_ik_q7().  The window coincides with sin(alpha2) > 0; beyond
  // it every assembly has q4 >= 0 and violates the Panda joint limits (see
  // the note in franka_ik_q7()), so enumerating it would only produce rows
  // that check_limits() rejects.
  if (branch == 1 && !(d3 + d5 < l && l < b1 + b2)) return false;
  const double inv_l = 1.0 / l;
  // cos(angle at O6) = (l^2 - (b1^2 - b2^2)) / (2 l b2)
  double tmp = (l2 - (b1 * b1 - b2 * b2)) / (2.0 * b2 * l);
  if (!clamp_trig_roundoff(tmp)) return false;
  const double sin_actmp = sqrt(std::max(0.0, 1.0 - tmp * tmp));
  const double sa2 = branch == 0 ? sin_beta2 * tmp + cos_beta2 * sin_actmp
                                 : sin_beta2 * tmp - cos_beta2 * sin_actmp;
  // sz = s6 . k_C = -(s6 . r6)/l, using s6 . i_6 = 0 and
  // s6 = cos(d)*j_E - sin(d)*i_E.
  const double sz = (ro_iE * sin_d - ro_jE * cos_d) * inv_l;
  f_out = sz - sa2 * sin_q5;
  return true;
}

// Both elbow assemblies at one abscissa.  Everything up to the cone term is
// common to the two, so the pair costs one extra add over a single residual.
static inline void q5_residual_pair(const Q5ScanCtx& ctx, const double cos_d,
                                    const double sin_d, double* f_out,
                                    bool* valid_out, double& l_out) {
  valid_out[0] = false;
  valid_out[1] = false;
  l_out = 0.0;
  const double ro_i6 = ctx.ro_iE * cos_d + ctx.ro_jE * sin_d;
  const double l2 = ctx.ro_R2 + a7 * a7 - 2.0 * a7 * ro_i6;
  if (!(l2 > 1e-12)) return;
  const double l = sqrt(l2);
  l_out = l;
  const double inv_l = 1.0 / l;
  double tmp = (l2 - (b1 * b1 - b2 * b2)) / (2.0 * b2 * l);
  if (!clamp_trig_roundoff(tmp)) return;
  const double sin_actmp = sqrt(std::max(0.0, 1.0 - tmp * tmp));
  const double sz = (ctx.ro_iE * sin_d - ctx.ro_jE * cos_d) * inv_l;
  const double base = sin_beta2 * tmp;
  const double cone = cos_beta2 * sin_actmp;
  f_out[0] = sz - (base + cone) * ctx.sin_q5;
  valid_out[0] = true;
  if (d3 + d5 < l && l < b1 + b2) {
    f_out[1] = sz - (base - cone) * ctx.sin_q5;
    valid_out[1] = true;
  }
}

// F and dF/ddelta together, for the Newton polish.  Differentiating the
// residual through l gives, with hs = h*sin(u) and ro_i6 = h*cos(u),
//
//   dl2 = 2*a7*hs,   dl = a7*hs/l,
//   d(sz) = ro_i6/l - hs*dl/l^2,
//   d(tmp) = (l^2 + K)/(2*b2*l^2) * dl,
//   d(sa2) = [sin(b2) -+ cos(b2)*tmp/sin(actmp)] * d(tmp).
//
// The slope diverges where the elbow triangle goes flat (sin(actmp) -> 0);
// the caller's step guard is what keeps that harmless.
static inline bool q5_residual_slope(const Q5ScanCtx& ctx, const double x,
                                     const unsigned int branch, double& f_out,
                                     double& df_out) {
  double cos_d, sin_d;
  nanogeofik_sincos::sincos(x, sin_d, cos_d);
  const double ro_i6 = ctx.ro_iE * cos_d + ctx.ro_jE * sin_d;
  const double hs = ctx.ro_iE * sin_d - ctx.ro_jE * cos_d;
  const double l2 = ctx.ro_R2 + a7 * a7 - 2.0 * a7 * ro_i6;
  if (!(l2 > 1e-12)) return false;
  const double l = sqrt(l2);
  if (branch == 1 && !(d3 + d5 < l && l < b1 + b2)) return false;
  const double inv_l = 1.0 / l;
  constexpr double kTriK = b1 * b1 - b2 * b2;
  double tmp = (l2 - kTriK) / (2.0 * b2 * l);
  if (!clamp_trig_roundoff(tmp)) return false;
  const double sin_actmp = sqrt(std::max(0.0, 1.0 - tmp * tmp));
  const double signed_cos_beta2 = branch == 0 ? cos_beta2 : -cos_beta2;
  const double sa2 = sin_beta2 * tmp + signed_cos_beta2 * sin_actmp;
  const double sz = hs * inv_l;
  f_out = sz - sa2 * ctx.sin_q5;
  const double dl = a7 * hs * inv_l;
  const double dsz = ro_i6 * inv_l - hs * dl * inv_l * inv_l;
  const double dtmp = (l2 + kTriK) * inv_l * inv_l * dl / (2.0 * b2);
  // sin(actmp) in the denominator is the flat-triangle blow-up; report the
  // slope as unusable there rather than manufacturing an infinity.
  if (!(sin_actmp > 1e-12)) return false;
  const double dsa2 = (sin_beta2 - signed_cos_beta2 * tmp / sin_actmp) * dtmp;
  df_out = dsz - dsa2 * ctx.sin_q5;
  return true;
}

static void q5_push_root(Q5Root* roots, unsigned int& n_roots,
                         const Q5Root& candidate) {
  for (unsigned int k = 0; k < n_roots; ++k)
    if (roots[k].branch == candidate.branch &&
        fabs(q5_wrap_two_pi(candidate.delta - roots[k].delta)) <
            Q5_ROOT_DUP_TOL)
      return;
  if (n_roots < Q5_MAX_ROOTS) roots[n_roots++] = candidate;
}

// Records the abscissa of a root together with its trigonometrics.
static inline void q5_set_root(Q5Root& out, const double delta,
                               const unsigned int branch) {
  out.delta = delta;
  nanogeofik_sincos::sincos(delta, out.sin_delta, out.cos_delta);
  out.branch = branch;
}

// Newton on the exact residual.  The quartic lands within ~1e-8 of a simple
// root, so two or three steps reach the floor of F itself; a step that leaves
// the local basin, stops improving, or hits the flat-triangle slope ends the
// polish and keeps the best point seen.
static bool q5_polish_root(const Q5ScanCtx& ctx, const unsigned int branch,
                           double& delta, double& f_out) {
  double x = delta;
  double f, df;
  if (!q5_residual_slope(ctx, x, branch, f, df)) {
    // No usable slope here (flat triangle, or just outside the assembly
    // window).  Fall back to the plain residual so the caller can still
    // judge the candidate.
    double c, s;
    nanogeofik_sincos::sincos(x, s, c);
    if (!q5_residual(c, s, ctx.ro_iE, ctx.ro_jE, ctx.ro_R2, ctx.sin_q5, branch,
                     f))
      return false;
    f_out = f;
    return true;
  }
  for (int it = 0; it < 8; ++it) {
    if (!(fabs(df) > 0.0)) break;
    double step = f / df;
    // The candidate is already close; a large step means the slope is not
    // describing this root.
    if (!(fabs(step) < 1e-2)) break;
    // A root can sit hard against an assembly window edge -- the elbow-down
    // window is only 19 mm wide in l -- so a full Newton step may land where
    // the chain no longer assembles.  Shortening it walks up to the edge
    // instead of abandoning the root there.
    double xn = x - step;
    double fn, dfn;
    bool ok = q5_residual_slope(ctx, xn, branch, fn, dfn);
    for (int back = 0; !ok && back < 8; ++back) {
      step *= 0.5;
      xn = x - step;
      if (xn == x) break;
      ok = q5_residual_slope(ctx, xn, branch, fn, dfn);
    }
    if (!ok) break;
    if (!(fabs(fn) < fabs(f))) {
      // Converged to the residual's floor.
      if (fabs(fn) <= fabs(f)) {
        x = xn;
        f = fn;
      }
      break;
    }
    x = xn;
    f = fn;
    df = dfn;
  }
  delta = x;
  f_out = f;
  return true;
}

// F at one abscissa.
static inline bool q5_residual_at(const Q5ScanCtx& ctx, const double x,
                                  const unsigned int branch, double& f_out) {
  double c, s;
  nanogeofik_sincos::sincos(x, s, c);
  return q5_residual(c, s, ctx.ro_iE, ctx.ro_jE, ctx.ro_R2, ctx.sin_q5, branch,
                     f_out);
}

// Bisects a bracketed sign change of F down to floating-point resolution.
static bool q5_bisect_root(double da, double fa, double db,
                           const Q5ScanCtx& ctx, const unsigned int branch,
                           Q5Root& out) {
  for (int it = 0; it < 100; ++it) {
    const double mid = 0.5 * (da + db);
    if (mid == da || mid == db) break;
    double fm;
    // Valid endpoints with opposite signs guarantee an assembling interior,
    // so a failing evaluation means the bracket straddled an assembly
    // boundary and the sign change was spurious.
    if (!q5_residual_at(ctx, mid, branch, fm)) return false;
    if ((fm <= 0.0) == (fa <= 0.0)) {
      da = mid;
      fa = fm;
    } else {
      db = mid;
    }
  }
  q5_set_root(out, 0.5 * (da + db), branch);
  return true;
}

// Resolves a candidate that Newton could not drive to the residual floor.
//
// Such a candidate sits next to a critical point of F, which means one of
// three things: F dips through the level twice in a span too narrow for the
// quartic to separate (the quartic's own roots are ill conditioned around a
// double root, moving like the square root of a coefficient perturbation),
// F touches the level exactly and the two solutions have merged, or F misses
// the level and there is no root at all.  The residual itself separates the
// three cheaply: probe outwards on a widening ladder, and a sign change found
// on either side brackets a genuine root that bisection then pins to full
// precision.  Returns true if any root was pushed.
static bool q5_resolve_stalled(const Q5ScanCtx& ctx, const unsigned int branch,
                               const double x0, const double f0, Q5Root* roots,
                               unsigned int& n_roots) {
  static constexpr double kLadder[] = {1e-10, 1e-9, 1e-8, 1e-7, 1e-6,
                                       1e-5,  1e-4, 1e-3, 1e-2};
  bool found = false;
  for (int side = 0; side < 2; ++side) {
    const double dir = side == 0 ? 1.0 : -1.0;
    double xa = x0, fa = f0;
    for (const double step : kLadder) {
      const double xb = x0 + dir * step;
      double fb;
      if (!q5_residual_at(ctx, xb, branch, fb)) break;
      if ((fb < 0.0) != (fa < 0.0)) {
        Q5Root bracketed;
        if (q5_bisect_root(xa, fa, xb, ctx, branch, bracketed)) {
          q5_push_root(roots, n_roots, bracketed);
          found = true;
        }
        break;
      }
      xa = xb;
      fa = fb;
    }
  }
  return found;
}

// The radii at which an assembly window opens or closes.  The elbow triangle
// goes flat at |b1 - b2| and at b1 + b2, and the elbow-down assembly is
// additionally confined to l > d3 + d5.
constexpr double Q5_WINDOW_EDGE_MARGIN = 1e-4;

static inline bool q5_near_window_edge(const double l) {
  return fabs(l - (b1 + b2)) < Q5_WINDOW_EDGE_MARGIN ||
         fabs(l - (d3 + d5)) < Q5_WINDOW_EDGE_MARGIN ||
         fabs(l - fabs(b1 - b2)) < Q5_WINDOW_EDGE_MARGIN;
}

// Steps a candidate that fell just outside an assembly window back inside it.
//
// The quartic's roots are ill conditioned exactly where the two elbow
// assemblies merge, because that is where the radical sqrt(D) vanishes and the
// squared equation picks up a double root: w is then recoverable only to about
// the square root of machine precision, a few times 1e-8 in delta.  That is
// normally far below anything that matters, but the elbow-down assembly exists
// only for l in (d3 + d5, b1 + b2) -- a 19 mm window -- and a root pressed
// against its flat-triangle edge can have assembling ground just 1e-8 wide on
// one side of it.  Landing on the wrong side of that edge must not discard the
// root, so walk outwards until the chain assembles and let the polish finish.
static bool q5_step_into_window(const Q5ScanCtx& ctx, const unsigned int branch,
                                double& delta, double& f_out) {
  static constexpr double kLadder[] = {1e-10, 1e-9, 1e-8, 1e-7,
                                       1e-6,  1e-5, 1e-4};
  for (const double step : kLadder) {
    for (int side = 0; side < 2; ++side) {
      const double x = delta + (side == 0 ? step : -step);
      double f;
      if (q5_residual_at(ctx, x, branch, f)) {
        delta = x;
        f_out = f;
        return true;
      }
    }
  }
  return false;
}

// Real roots of a monic cubic t^3 + a2*t^2 + a1*t + a0, ascending.
static int q5_cubic_real_roots(const double a2, const double a1,
                               const double a0, double* out) {
  // Depress with t = y - a2/3.
  const double shift = a2 / 3.0;
  const double p = a1 - a2 * shift;
  const double q = a0 - shift * (a1 - 2.0 * a2 * a2 / 9.0);
  const double half_q = 0.5 * q;
  const double third_p = p / 3.0;
  const double disc = half_q * half_q + third_p * third_p * third_p;
  int n = 0;
  if (disc > 0.0) {
    const double root_disc = sqrt(disc);
    out[n++] =
        std::cbrt(-half_q + root_disc) + std::cbrt(-half_q - root_disc) - shift;
  } else {
    // Three real roots (or a repeated one).  The trigonometric form stays
    // conditioned where Cardano's two cube roots would cancel.
    const double radius = sqrt(std::max(0.0, -third_p));
    if (!(radius > 0.0)) {
      out[n++] = -shift;
    } else {
      double arg = -half_q / (radius * radius * radius);
      if (arg > 1.0) arg = 1.0;
      if (arg < -1.0) arg = -1.0;
      const double phi = acos(arg) / 3.0;
      const double scale = 2.0 * radius;
      // The three roots sit 120 degrees apart, so one sincos and the rotation
      // identities cover all of them:
      //   cos(phi -+ 2pi/3) = -cos(phi)/2 +- sin(phi)*sqrt(3)/2.
      double sin_phi, cos_phi;
      nanogeofik_sincos::sincos(phi, sin_phi, cos_phi);
      constexpr double kHalfRoot3 = 8.66025403784438646764e-01;
      const double half_cos = -0.5 * cos_phi;
      const double wing = kHalfRoot3 * sin_phi;
      out[n++] = scale * cos_phi - shift;
      out[n++] = scale * (half_cos + wing) - shift;
      out[n++] = scale * (half_cos - wing) - shift;
    }
  }
  std::sort(out, out + n);
  return n;
}

// Real roots of c4*w^4 + c3*w^3 + c2*w^2 + c1*w + c0 inside [-1, 1].
//
// Isolation rather than a radical formula, because completeness is what
// matters here and Ferrari's nested radicals lose it: the roots of the
// derivative cut [-1, 1] into intervals on which the quartic is monotone, so
// a sign change across one brackets exactly one root, and a critical point
// where the quartic is already near zero is a double root.  Every real root
// in range is therefore accounted for.  Each is only refined far enough for
// Newton on the true residual to finish the job.
static int q5_quartic_roots(const double c4, const double c3, const double c2,
                            const double c1, const double c0, double* out) {
  const double dc3 = 4.0 * c4, dc2 = 3.0 * c3, dc1 = 2.0 * c2;
  double crit[3];
  int n_crit = 0;
  if (fabs(dc3) > 0.0)
    n_crit = q5_cubic_real_roots(dc2 / dc3, dc1 / dc3, c1 / dc3, crit);
  double bp[5];
  int n_bp = 0;
  bp[n_bp++] = -1.0;
  for (int i = 0; i < n_crit; ++i)
    if (crit[i] > -1.0 && crit[i] < 1.0) bp[n_bp++] = crit[i];
  bp[n_bp++] = 1.0;
  for (int i = 1; i < n_bp; ++i) {
    const double key = bp[i];
    int j = i - 1;
    while (j >= 0 && bp[j] > key) {
      bp[j + 1] = bp[j];
      --j;
    }
    bp[j + 1] = key;
  }
  double scale = fabs(c0);
  scale = std::max(scale, fabs(c1));
  scale = std::max(scale, fabs(c2));
  scale = std::max(scale, fabs(c3));
  scale = std::max(scale, fabs(c4));
  if (!(scale > 0.0)) scale = 1.0;
  int n = 0;
  auto poly = [&](const double w) {
    return (((c4 * w + c3) * w + c2) * w + c1) * w + c0;
  };
  auto push = [&](double w) {
    if (w < -1.0) w = -1.0;
    if (w > 1.0) w = 1.0;
    for (int k = 0; k < n; ++k)
      if (fabs(out[k] - w) < 1e-12) return;
    if (n < 8) out[n++] = w;
  };
  // One evaluation per breakpoint rather than two per interval.
  double f_bp[5];
  for (int k = 0; k < n_bp; ++k) f_bp[k] = poly(bp[k]);
  for (int k = 0; k + 1 < n_bp; ++k) {
    double lo = bp[k], hi = bp[k + 1];
    double f_lo = f_bp[k], f_hi = f_bp[k + 1];
    if (f_lo == 0.0) push(lo);
    if (f_hi == 0.0) push(hi);
    if ((f_lo < 0.0) == (f_hi < 0.0)) continue;
    // Monotone here, so exactly one root.  Newton converges quadratically on
    // a monotone span; keeping the bracket and falling back to its midpoint
    // whenever a step would leave it makes that safe without paying for a
    // full bisection.
    double w = 0.5 * (lo + hi);
    for (int it = 0; it < 24; ++it) {
      const double f_w = poly(w);
      if (f_w == 0.0) break;
      const double slope = ((4.0 * c4 * w + 3.0 * c3) * w + 2.0 * c2) * w + c1;
      // Halley: cubic convergence for one extra second-derivative evaluation,
      // which pays for itself on the first steps away from the midpoint.
      const double curv = (12.0 * c4 * w + 6.0 * c3) * w + 2.0 * c2;
      const double denom = 2.0 * slope * slope - f_w * curv;
      const double next_newton =
          fabs(denom) > 0.0
              ? w - 2.0 * f_w * slope / denom
              : (fabs(slope) > 0.0 ? w - f_w / slope : 0.5 * (lo + hi));
      // Convergence has to be judged before the bracket takes w as an
      // endpoint: once the Newton step rounds away to nothing the root is
      // resolved, but the tightened bracket would then reject that step as
      // "outside" and throw the iterate away for a bisection restart.
      if (next_newton == w) break;
      if ((f_w < 0.0) == (f_lo < 0.0)) {
        lo = w;
        f_lo = f_w;
      } else {
        hi = w;
      }
      // Newton wherever it stays inside the bracket, bisection otherwise.
      double next = next_newton;
      if (!(next > lo && next < hi)) next = 0.5 * (lo + hi);
      if (next == w) break;
      // The root only has to be located well enough that the residual gate
      // downstream either accepts it outright or brackets it; resolving the
      // quartic to the last bit buys nothing.
      const bool tight = fabs(next - w) <= 1e-12 * (1.0 + fabs(w));
      w = next;
      if (tight) break;
    }
    push(w);
  }
  // Double roots never show up as a sign change; they sit at a critical
  // point where the quartic is already near zero.
  for (int i = 0; i < n_crit; ++i) {
    if (!(crit[i] >= -1.0 && crit[i] <= 1.0)) continue;
    if (fabs(poly(crit[i])) <= Q5_DOUBLE_ROOT_TOL * scale) push(crit[i]);
  }
  return n;
}

// Collects the roots of F(delta) = sz - sa2*sin(q5): the locking equation of
// the q5 solver.  See the derivation above -- one quartic in w = cos(delta -
// psi) carries every root of both elbow assemblies, so this enumerates its
// real roots in [-1, 1], turns each into the two candidate angles it stands
// for, and keeps the ones the residual confirms.  Returns the number of roots
// found (at most Q5_MAX_ROOTS).
static unsigned int find_q5_roots(const array<double, 3>& i_E_O,
                                  const array<double, 3>& j_E_O,
                                  const array<double, 3>& r_O7S_O,
                                  const double sin_q5, Q5Root* roots,
                                  const SolverTuning& tuning) {
  const Q5ScanCtx ctx = {Dot(r_O7S_O, i_E_O), Dot(r_O7S_O, j_E_O),
                         Dot(r_O7S_O, r_O7S_O), sin_q5};
  // h is |r_O7S x k_E|, which the type-2 gate in the callers has already put
  // above SING_TOL, so the wrist circle is never degenerate here.
  const double h = sqrt(ctx.ro_iE * ctx.ro_iE + ctx.ro_jE * ctx.ro_jE);
  if (!(h > 0.0)) return 0;
  // The wrist-circle basis rotated by psi, as a direction rather than an
  // angle: cos(psi) = (r_O7S.i_E)/h, sin(psi) = (r_O7S.j_E)/h.  Carrying it
  // this way lets a root in w become (cos, sin) of delta by one rotation,
  // with no inverse cosine and no sincos per candidate.
  const double inv_h = 1.0 / h;
  const double cos_psi = ctx.ro_iE * inv_h;
  const double sin_psi = ctx.ro_jE * inv_h;

  constexpr double kTriK = b1 * b1 - b2 * b2;
  const double A = ctx.ro_R2 + a7 * a7;
  const double B = 2.0 * a7 * h;
  const double G = A - kTriK;
  const double Q = 2.0 * b2 * h;
  const double M = sin_q5 * cos_beta2;
  const double P0 = sin_q5 * sin_beta2 * G;
  const double P1 = -sin_q5 * sin_beta2 * B;
  // D(w) = 4*b2^2*l^2 - (l^2 - K)^2 with l^2 = A - B*w.
  const double D0 = 4.0 * b2 * b2 * A - G * G;
  const double D1 = 2.0 * B * (G - 2.0 * b2 * b2);
  const double D2 = -B * B;
  const double Q2 = Q * Q;
  const double M2 = M * M;
  // T(w) = Q^2*(1 - w^2) + p(w)^2 - M^2*D(w).
  const double T0 = Q2 + P0 * P0 - M2 * D0;
  const double T1 = 2.0 * P0 * P1 - M2 * D1;
  const double T2 = -Q2 + P1 * P1 - M2 * D2;
  // T(w)^2 - 4*Q^2*p(w)^2*(1 - w^2).
  const double c4 = T2 * T2 + 4.0 * Q2 * P1 * P1;
  const double c3 = 2.0 * T1 * T2 + 8.0 * Q2 * P0 * P1;
  const double c2 = T1 * T1 + 2.0 * T0 * T2 - 4.0 * Q2 * (P1 * P1 - P0 * P0);
  const double c1 = 2.0 * T0 * T1 - 8.0 * Q2 * P0 * P1;
  const double c0 = T0 * T0 - 4.0 * Q2 * P0 * P0;

  double ws[8];
  const int n_w = q5_quartic_roots(c4, c3, c2, c1, c0, ws);

  const JointLimits& limits = resolve_limits(tuning);
  // delta = pi/4 - q7 descends from pi/4 - lower to pi/4 - upper; work on
  // the ascending interval between those bounds.
  const double d_lo = PI / 4.0 - limits.upper[6];
  const double d_hi = PI / 4.0 - limits.lower[6];
  unsigned int n_roots = 0;
  for (int i = 0; i < n_w; ++i) {
    double w = ws[i];
    if (w > 1.0) w = 1.0;
    if (w < -1.0) w = -1.0;
    const double abs_sin_u = sqrt(std::max(0.0, 1.0 - w * w));
    for (int sign = 0; sign < 2; ++sign) {
      // The quartic lost which sign of sin(u) the root belongs to; both
      // candidates are offered and the residual decides.
      const double sin_u = sign == 0 ? abs_sin_u : -abs_sin_u;
      const double cos_d = cos_psi * w - sin_psi * sin_u;
      const double sin_d = sin_psi * w + cos_psi * sin_u;
      double f_pair[2];
      bool valid_pair[2];
      double l_at_delta;
      q5_residual_pair(ctx, cos_d, sin_d, f_pair, valid_pair, l_at_delta);
      const bool at_edge = q5_near_window_edge(l_at_delta);
      // Reject extraneous signs before computing the angle. Invalid
      // assemblies near the triangle edge still get a recovery attempt.
      if (!at_edge &&
          !(valid_pair[0] && fabs(f_pair[0]) < Q5_ROOT_CANDIDATE_TOL) &&
          !(valid_pair[1] && fabs(f_pair[1]) < Q5_ROOT_CANDIDATE_TOL))
        continue;
      // Near |w| = 1 the quartic seed loses angular precision. Allow it
      // to start outside the window and check the refined root below.
      constexpr double seed_margin = 1e-4;
      double delta = nanogeofik_atan::atan2(sin_d, cos_d);
      delta -= TWO_PI * std::floor((delta - (d_lo - seed_margin)) / TWO_PI);
      if (!(delta <= d_hi + seed_margin)) continue;
      for (unsigned int branch = 0; branch < 2; ++branch) {
        double start = delta;
        double start_cos = cos_d, start_sin = sin_d;
        double f_start = valid_pair[branch] ? f_pair[branch] : 0.0;
        if (!valid_pair[branch]) {
          // Only worth rescuing where an assembly window edge is what made
          // the candidate unusable; anywhere else it is simply not a root.
          if (!at_edge) continue;
          if (!q5_step_into_window(ctx, branch, start, f_start)) continue;
          nanogeofik_sincos::sincos(start, start_sin, start_cos);
        }
        // A wrong sign combination leaves |F| at O(1); only a candidate that
        // is already near a root is worth refining.
        if (!(fabs(f_start) < Q5_ROOT_CANDIDATE_TOL)) continue;
        if (fabs(f_start) <= Q5_ROOT_CONVERGED_TOL) {
          // The common case by a wide margin: the quartic lands within a few
          // ulps of the root, so the residual is already at its floor and
          // there is nothing for Newton to improve.  The rotation that built
          // this abscissa also produced its trigonometrics, so the root
          // carries the very pair the residual was evaluated from.
          Q5Root candidate = {start, start_cos, start_sin, branch};
          q5_push_root(roots, n_roots, candidate);
          continue;
        }
        double refined = start;
        double f_refined;
        if (!q5_polish_root(ctx, branch, refined, f_refined)) continue;
        if (fabs(f_refined) <= Q5_ROOT_CONVERGED_TOL) {
          // Simple root, pinned to the residual's floor.
          Q5Root candidate;
          q5_set_root(candidate, refined, branch);
          q5_push_root(roots, n_roots, candidate);
          continue;
        }
        // Newton could not finish: either a critical point of F is in the
        // way, or an assembly window edge blocked the step.  Either way the
        // residual itself can still bracket the root.
        if (q5_resolve_stalled(ctx, branch, refined, f_refined, roots, n_roots))
          continue;
        // No crossing either side.  Only an exact touch of the level is a
        // solution; anything else is a minimum of |F| that never reaches it.
        if (fabs(f_refined) <= Q5_TANGENCY_ACCEPT_TOL) {
          Q5Root candidate;
          q5_set_root(candidate, refined, branch);
          q5_push_root(roots, n_roots, candidate);
        }
      }
    }
  }
  unsigned int kept = 0;
  for (unsigned int i = 0; i < n_roots; ++i) {
    // With a full-turn custom window the widened seed can wrap past d_lo.
    if (roots[i].delta < d_lo - JOINT_LIMIT_TOL) roots[i].delta += TWO_PI;
    if (roots[i].delta > d_hi + JOINT_LIMIT_TOL) roots[i].delta -= TWO_PI;
    if (roots[i].delta >= d_lo - JOINT_LIMIT_TOL &&
        roots[i].delta <= d_hi + JOINT_LIMIT_TOL)
      roots[kept++] = roots[i];
  }
  return kept;
}

// Assembles the arm geometry at a root: wrist axes from delta, frame C, the
// cone angles from the locked identities, then the standard shoulder-side
// chain.  Outputs the screw axes needed by both entry points.
static bool assemble_q5_arm(const Q5Root& root, const array<double, 3>& i_E_O,
                            const array<double, 3>& j_E_O,
                            const array<double, 3>& r_O7S_O,
                            const double cos_q5, const double q1_sing,
                            array<double, 3>& s2, array<double, 3>& s3,
                            array<double, 3>& s4, array<double, 3>& s5,
                            array<double, 3>& s6, array<double, 3>& r4,
                            array<double, 3>& r6) {
  const double cd = root.cos_delta;
  const double sd = root.sin_delta;
  const array<double, 3> i_6_O = {cd * i_E_O[0] + sd * j_E_O[0],
                                  cd * i_E_O[1] + sd * j_E_O[1],
                                  cd * i_E_O[2] + sd * j_E_O[2]};
  s6 = {cd * j_E_O[0] - sd * i_E_O[0], cd * j_E_O[1] - sd * i_E_O[1],
        cd * j_E_O[2] - sd * i_E_O[2]};
  r6 = {r_O7S_O[0] - a7 * i_6_O[0], r_O7S_O[1] - a7 * i_6_O[1],
        r_O7S_O[2] - a7 * i_6_O[2]};
  const double l = Norm(r6);
  if (!(l > 1e-9)) return false;
  if (root.branch == 1 && !(d3 + d5 < l && l < b1 + b2)) return false;
  double tmp = (b1 * b1 - l * l - b2 * b2) / (-2.0 * l * b2);
  if (!clamp_trig_roundoff(tmp)) return false;
  const double cos_actmp = tmp;
  const double sin_actmp = sqrt(std::max(0.0, 1.0 - cos_actmp * cos_actmp));
  double sa2, ca2;
  if (root.branch == 0) {
    sa2 = sin_beta2 * cos_actmp + cos_beta2 * sin_actmp;
    ca2 = cos_beta2 * cos_actmp - sin_beta2 * sin_actmp;
  } else {
    sa2 = sin_beta2 * cos_actmp - cos_beta2 * sin_actmp;
    ca2 = cos_beta2 * cos_actmp + sin_beta2 * sin_actmp;
  }
  const array<double, 3> k_C_O = {-r6[0] / l, -r6[1] / l, -r6[2] / l};
  array<double, 3> i_C_O = Cross(k_C_O, s6);
  tmp = Norm(i_C_O);
  // Axis 6 nearly parallel to the S-O6 line degenerates the cone frame.
  if (!(tmp > 1e-12)) return false;
  i_C_O = {i_C_O[0] / tmp, i_C_O[1] / tmp, i_C_O[2] / tmp};
  const array<double, 3> j_C_O = Cross(k_C_O, i_C_O);
  const double sy = Dot(s6, j_C_O);
  const double sz = Dot(s6, k_C_O);
  tmp = -cos_q5 / sy;
  if (!clamp_trig_roundoff(tmp)) return false;
  const double cos_gamma = tmp;
  tmp = -sz * ca2 / (sy * sa2);
  if (!clamp_trig_roundoff(tmp)) return false;
  const double sin_gamma = tmp;
  const double v[3] = {-sa2 * cos_gamma, -sa2 * sin_gamma, -ca2};
  s5 = {i_C_O[0] * v[0] + j_C_O[0] * v[1] + k_C_O[0] * v[2],
        i_C_O[1] * v[0] + j_C_O[1] * v[1] + k_C_O[1] * v[2],
        i_C_O[2] * v[0] + j_C_O[2] * v[1] + k_C_O[2] * v[2]};
  Cross_(s5, r6, s4);
  // The normalization must carry the sign of sa2: the common perpendicular
  // from axis 5 to axis 4 flips with the elbow-down assembly, and only the
  // signed scaling closes the chain (|r4| = b1).  For the elbow-up
  // assembly sa2 is always positive, so this matches franka_ik_q7() there.
  const double inverse_s4_norm = 1.0 / (l * sa2);
  s4 = {s4[0] * inverse_s4_norm, s4[1] * inverse_s4_norm,
        s4[2] * inverse_s4_norm};
  array<double, 3> tmp_v;
  Cross_(s5, s4, tmp_v);
  r4 = {r6[0] - d5 * s5[0] + a5 * tmp_v[0], r6[1] - d5 * s5[1] + a5 * tmp_v[1],
        r6[2] - d5 * s5[2] + a5 * tmp_v[2]};
  rotate_by_beta1_scaled(s4, r4, s3);
  tmp = s3[1] * s3[1] + s3[0] * s3[0];
  if (tmp > SHOULDER_SING_TOL * SHOULDER_SING_TOL)
    s2 = shoulder_axis_from_s3(s3, tmp);
  else
    s2 = shoulder_axis_from_q1(q1_sing);
  return true;
}

// Duplicate arms can only arise where the two elbow assemblies meet at an
// (almost) flat triangle. True when the pair at accepted[n_accepted] repeats
// an earlier pair. Both q5 entry points use it, so they report the same arms.
static bool q5_is_duplicate_arm(const array<array<double, 7>, 8>& accepted,
                                const unsigned int n_accepted) {
  for (unsigned int k = 0; k < n_accepted; k += 2) {
    bool match = true;
    for (int j = 0; j < 7 && match; ++j) {
      if (fabs(q5_wrap_two_pi(accepted[n_accepted][j] - accepted[k][j])) >
          Q5_SOLUTION_DUP_TOL)
        match = false;
      if (fabs(q5_wrap_two_pi(accepted[n_accepted + 1][j] -
                              accepted[k + 1][j])) > Q5_SOLUTION_DUP_TOL)
        match = false;
    }
    if (match) return true;
  }
  return false;
}

NANOGEOFIK_TARGET_CLONES
unsigned int franka_ik_q5(const array<double, 3>& r,
                          const array<double, 9>& ROE_in, const double q5,
                          array<array<double, 7>, 8>& qsols,
                          const SolverTuning& tuning) {
  if (!valid_ik_input(r, ROE_in, q5, tuning)) return reject_input(qsols);
  const double q1_sing = tuning.q1_sing;
  // Closed form via the quartic of the q5 locking section above.
  const array<double, 3> k_in = {ROE_in[2], ROE_in[5], ROE_in[8]};
  const array<double, 3> r_ES_O = {r[0], r[1], r[2] - d1};
  // Type-2 singularity: when axis 7 passes through S, the self-motion barely
  // changes q4, q5 or q6; see type2_locked_rows().
  array<double, 3> tmp_v = {r_ES_O[1] * k_in[2] - r_ES_O[2] * k_in[1],
                            r_ES_O[2] * k_in[0] - r_ES_O[0] * k_in[2],
                            r_ES_O[0] * k_in[1] - r_ES_O[1] * k_in[0]};
  if (tmp_v[0] * tmp_v[0] + tmp_v[1] * tmp_v[1] + tmp_v[2] * tmp_v[2] <
      SING_TOL * SING_TOL)
    return type2_locked(r, ROE_in, 4, q5, qsols, tuning);
  // See orthonormalized_rotation(). (The type-2 path repairs its own.)
  array<double, 9> ROE_repaired;
  const array<double, 9>& ROE = orthonormalized_rotation(ROE_in, ROE_repaired);
  const array<double, 3> k_E_O = {ROE[2], ROE[5], ROE[8]};
  const array<double, 3> i_E_O = {ROE[0], ROE[3], ROE[6]};
  const array<double, 3> j_E_O = {ROE[1], ROE[4], ROE[7]};
  const array<double, 3> r_O7S_O = {r_ES_O[0] - dE * k_E_O[0],
                                    r_ES_O[1] - dE * k_E_O[1],
                                    r_ES_O[2] - dE * k_E_O[2]};
  Q5Root roots[Q5_MAX_ROOTS];
  double sin_q5, cos_q5;
  nanogeofik_sincos::sincos(q5, sin_q5, cos_q5);
  const unsigned int n_roots =
      find_q5_roots(i_E_O, j_E_O, r_O7S_O, sin_q5, roots, tuning);
  array<double, 3> s2, s3, s4, s5, s6, r4, r6;
  array<array<double, 7>, 8> accepted;
  unsigned int n_accepted = 0;
  // Each root fills two rows of an eight-row buffer, so stop at four.  The
  // quartic can hand back up to four roots per elbow assembly, which is more
  // than the eight-solution output can carry.
  for (unsigned int i = 0; i < n_roots && n_accepted + 2 <= 8; ++i) {
    if (!assemble_q5_arm(roots[i], i_E_O, j_E_O, r_O7S_O, cos_q5, q1_sing, s2,
                         s3, s4, s5, s6, r4, r6))
      continue;
    // Guard against spurious roots: the assembled arm must actually
    // carry the requested joint value.
    if (fabs(q5_wrap_two_pi(signed_angle(s4, s6, s5) - q5)) >
        Q5_LOCK_VERIFY_TOL)
      continue;
    const array<double, 6> sol1 =
        q_from_axes_with_q5(s2, s3, s4, s5, s6, k_E_O, q5);
    const array<double, 3> sol2 = q_from_flipped_shoulder(sol1);
    const double q7 = PI / 4.0 - roots[i].delta;
    accepted[n_accepted] = {sol1[0], sol1[1], sol1[2], sol1[3],
                            sol1[4], sol1[5], q7};
    accepted[n_accepted + 1] = {sol2[0],
                                sol2[1],
                                sol2[2],
                                accepted[n_accepted][3],
                                accepted[n_accepted][4],
                                accepted[n_accepted][5],
                                accepted[n_accepted][6]};
    if (q5_is_duplicate_arm(accepted, n_accepted)) continue;
    n_accepted += 2;
  }
  for (unsigned int k = 0; k < n_accepted; ++k) {
    qsols[k] = accepted[k];
    check_limits(qsols[k], 7, tuning);
  }
  for (unsigned int k = n_accepted; k < 8; ++k)
    fill(qsols[k].begin(), qsols[k].end(), NAN);
  return n_accepted;
}

// ============================================================================
// Swivel angle
// ============================================================================

// The q7 sweep needs only scalars from each sample, each an affine function
// of (cos(delta), sin(delta)) with delta = pi/4 - q7, so it never builds the
// arm's vectors.  The reduction uses:
//
//   i_6 = c*i_E + s*j_E,  s_6 = c*j_E - s*i_E,  r_6 = r_O7S - a7*i_6
//   l^2 = |r_O7S|^2 + a7^2 - 2*a7*(r_O7S . i_6)        (i_6 . i_6 = 1)
//   r_6 . s_6 = r_O7S . s_6                            (i_6 . s_6 = 0)
//   s_6 x r_6 = c*(j_E x r_O7S) - s*(i_E x r_O7S) + a7*k_E
//   |s_5 x r_6| = l*|sin(alpha2)|,  s_5 . r_6 = l*cos(alpha2)
//   r_4 = P*r_6 + Q*s_5   with P, Q independent of the cone branch
//
// and, for the swivel error itself, that the two scaled trig terms the error
// gate needs are linear in r_4:
//
//   n_1 . (r_O7S x r_4)             = (n_1 x r_O7S) . r_4
//   (r_O7S x r_4) . (u_O7S x n_1)   = ((u_O7S x n_1) x r_O7S) . r_4
//
// so the two constant vectors c1 and c2 below replace forming the plane normal
// n_2 at all.  The branch orientation test likewise collapses via
// Binet-Cauchy: (r_O7S x r_4) . (s_5 x r_6) =
// (r_O7S . s_5)(r_4 . r_6) - (r_O7S . r_6)(r_4 . s_5), whose last three
// factors do not depend on the branch.
struct SwivelGeometry {
  array<double, 3> r_O7S_O;
  array<double, 3> c1;  // n1_O x r_O7S_O
  array<double, 3> c2;  // (u_O7S_O x n1_O) x r_O7S_O
  array<double, 3> A;   // j_E_O x r_O7S_O
  array<double, 3> B;   // i_E_O x r_O7S_O
  array<double, 3> a7_k_E;
  double R2;            // |r_O7S_O|^2
  double R2_plus_a7sq;  // |r_O7S_O|^2 + a7^2
  double a7_rO_kE;      // r_O7S_O . (s6 x r6), which is a7 * (r_O7S_O . k_E)
  double rO_iE, rO_jE;
  double c1_iE, c1_jE, c1_rO;
  double c2_iE, c2_jE, c2_rO;
};

// Stereographic reference normal (Elias & Wen, 2024).
// Places the single algorithmic singularity ray at -z, pointing down into the
// robot's base, outside the reachable workspace. With e_t = [0, 0, 1] and
// e_r = [0, 1, 0]:
//   n1(u) = e_r - (u . e_r)/(1 + u_z) * (u + e_t)
//
// 1 + u_z cancels as u approaches -z, so below the equator it is taken from
// the identity 1 + u_z = (u_x^2 + u_y^2) / (1 - u_z) instead, which keeps n1
// accurate (and bounded: u_y^2 / (1 + u_z) <= 2) arbitrarily close to the
// pole.  Only exactly at the pole is n1 undefined.
static inline array<double, 3> stereographic_n1(const array<double, 3>& u) {
  const double denom =
      u[2] >= 0.0 ? 1.0 + u[2] : (u[0] * u[0] + u[1] * u[1]) / (1.0 - u[2]);
  if (!(denom > 0.0)) return {1.0, 0.0, 0.0};
  const double factor = u[1] / denom;
  // The last component, -factor * (1 + u_z), is -u_y.
  return {-factor * u[0], 1.0 - factor * u[1], -u[1]};
}

static SwivelGeometry build_swivel_geometry(const array<double, 3>& i_E_O,
                                            const array<double, 3>& j_E_O,
                                            const array<double, 3>& n1_O,
                                            const array<double, 3>& u_O7S_O,
                                            const array<double, 3>& r_O7S_O) {
  SwivelGeometry g;
  g.r_O7S_O = r_O7S_O;
  g.c1 = Cross(n1_O, r_O7S_O);
  g.c2 = Cross(Cross(u_O7S_O, n1_O), r_O7S_O);
  g.A = Cross(j_E_O, r_O7S_O);
  g.B = Cross(i_E_O, r_O7S_O);
  const array<double, 3> k_E_O = Cross(i_E_O, j_E_O);
  g.a7_k_E = {a7 * k_E_O[0], a7 * k_E_O[1], a7 * k_E_O[2]};
  g.R2 = Dot(r_O7S_O, r_O7S_O);
  g.R2_plus_a7sq = g.R2 + a7 * a7;
  g.a7_rO_kE = a7 * Dot(r_O7S_O, k_E_O);
  g.rO_iE = Dot(r_O7S_O, i_E_O);
  g.rO_jE = Dot(r_O7S_O, j_E_O);
  g.c1_iE = Dot(g.c1, i_E_O);
  g.c1_jE = Dot(g.c1, j_E_O);
  g.c1_rO = Dot(g.c1, r_O7S_O);
  g.c2_iE = Dot(g.c2, i_E_O);
  g.c2_jE = Dot(g.c2, j_E_O);
  g.c2_rO = Dot(g.c2, r_O7S_O);
  return g;
}

enum class SwivelGate {
  kSolved,        // both branch errors written
  kNoTriangle,    // wrist-to-shoulder distance outside the elbow triangle
  kNoCone,        // joint-5 cone condition outside [-1, 1]
  kNearSingular,  // inside a band where the construction is ill-conditioned
};

// Number of q7 samples evaluated together, so their serial chains of square
// roots and divisions overlap: one AVX-512 vector or two AVX2 vectors.  The
// fine search's default scan (6 sub-samples) fits in one batch.
constexpr int kSwivelLanes = 8;

// How many batches the (cos, sin) recurrence runs before being re-anchored with
// a fresh sincos.  Each rotation costs about an ulp of drift.
constexpr unsigned int kSwivelReanchorBlocks = 16;

// Per-lane outcome of the two acceptance tests.  The sweep and the fine search
// disagree about which of them force a refinement, so the batch records what
// happened and the caller maps it to a gate.
enum : unsigned char {
  kSwivelTriangleOk = 1u,       // elbow triangle closes
  kSwivelNearTriangle = 2u,     // ... but only just: see below
  kSwivelConeOk = 4u,           // joint-5 cone condition within [-1, 1]
  kSwivelConeRecoverable = 8u,  // ... outside it, but near enough to refine
  kSwivelNearCone = 16u,        // ... inside it but ill-conditioned
};

// The refinement bands.  A coarse sample is refined when the elbow triangle
// nearly opens (cos(alpha2) above the first), or the joint-5 cone nearly
// does (sin^2(gamma) above the second, or outside the cone by less than the
// third).  Near either edge the swivel moves as the square root of the
// distance to it; swivel_locate_edges() samples the last stretch to the
// edge itself, so the bands only need to catch the curvature the coarse
// samples would step over.
constexpr double kSwivelNearTriangleCos = 0.998;
constexpr double kSwivelNearConeSin2 = 0.95;
constexpr double kSwivelRecoverableSin2 = 1.05;

// The arm branches the sweep follows: 2 * elbow + cone.  Elbow 0 is the
// elbow-up assembly, elbow 1 the elbow-down one, which exists only for
// d3 + d5 < l < b1 + b2 (see franka_ik_q7()); each has two joint-5 cone
// solutions.
constexpr int kSwivelBranches = 4;
// Cone edges kept per sweep; a few at most in practice.
constexpr unsigned int kSwivelMaxConeEdges = 16;

struct SwivelBatch {
  // Scaled cosine and sine of the measured swivel, indexed [branch][lane] so
  // that each row is contiguous and the lane loop can vectorize.
  double phi_cos[kSwivelBranches][kSwivelLanes];
  double phi_sin[kSwivelBranches][kSwivelLanes];
  // Per elbow: the triangle flags (elbow 1's cleared outside its window) and
  // that elbow's cone flags.
  unsigned char flags[2][kSwivelLanes];
};

constexpr double kTrigDomainLimit = 1.0 + TRIG_DOMAIN_TOL;

// Branch-free counterpart of clamp_trig_roundoff.  Written as two independent
// selects rather than a nested conditional so it if-converts cleanly; NaN
// passes through the clamp, and trig_domain_ok() rejects it, as
// clamp_trig_roundoff does.
static inline double trig_domain_clamp(const double value) {
  const double high = value > 1.0 ? 1.0 : value;
  return high < -1.0 ? -1.0 : high;
}
static inline bool trig_domain_ok(const double value) {
  return fabs(value) <= kTrigDomainLimit;
}

// Evaluates kSwivelLanes samples of the q7 sweep, given (cos, sin) of
// delta = pi/4 - q7 for each.  The arithmetic is branch-free so lanes cannot
// diverge: a rejected lane still runs it (possibly producing infinities or
// NaNs, which is harmless because nothing reads its results) and is identified
// afterwards from the acceptance tests.
//
// Split into single-purpose loops so each vectorizes: without -fno-math-errno
// the compiler keeps a libm branch in sqrt unless an fabs or a sum of squares
// sits lexically inside its argument, which rules out clamping into a
// temporary first.  The fabs guards only absorb round-off; every argument is
// non-negative by construction.
struct SwivelPrefix {
  double p[kSwivelLanes];
  double l2[kSwivelLanes];
  double l[kSwivelLanes];
  double inv_l[kSwivelLanes];
  double cos_actmp[kSwivelLanes];
  double rO_i6[kSwivelLanes];
};

// First stage: how far the wrist centre sits from the shoulder, and whether
// the elbow triangle closes.  Sets the triangle flags and reports whether any
// lane still needs the rest of the construction.
static bool swivel_sample_triangle(const SwivelGeometry& g,
                                   const double* __restrict cos_delta,
                                   const double* __restrict sin_delta,
                                   const bool gated,
                                   SwivelPrefix& __restrict prefix,
                                   SwivelBatch& __restrict out) {
  double cos_raw[kSwivelLanes];
  // i6 is a unit vector and i6 . s6 = 0, so l^2 and r6 . s6 both follow from
  // r_O7S alone.
  for (int lane = 0; lane < kSwivelLanes; ++lane) {
    const double c = cos_delta[lane];
    const double s = sin_delta[lane];
    prefix.rO_i6[lane] = c * g.rO_iE + s * g.rO_jE;
    prefix.p[lane] = c * g.rO_jE - s * g.rO_iE;  // r_O7S . s6 == r6 . s6
    prefix.l2[lane] = g.R2_plus_a7sq - 2.0 * a7 * prefix.rO_i6[lane];
    prefix.l[lane] = sqrt(fabs(prefix.l2[lane]));
  }
  // Elbow triangle: cos(alpha2) = (l^2 + b2^2 - b1^2) / (2*l*b2).
  for (int lane = 0; lane < kSwivelLanes; ++lane) {
    prefix.inv_l[lane] = 1.0 / prefix.l[lane];
    cos_raw[lane] = (prefix.l2[lane] - (b1 * b1 - b2 * b2)) * (0.5 / b2) *
                    prefix.inv_l[lane];
    prefix.cos_actmp[lane] = trig_domain_clamp(cos_raw[lane]);
  }
  bool any_live = false;
  for (int lane = 0; lane < kSwivelLanes; ++lane) {
    unsigned char flags = 0;
    if (trig_domain_ok(cos_raw[lane])) flags |= kSwivelTriangleOk;
    if (prefix.cos_actmp[lane] > kSwivelNearTriangleCos) flags |= kSwivelNearTriangle;
    out.flags[0][lane] = flags;
    any_live |= (flags & kSwivelTriangleOk) &&
                !(gated && (flags & kSwivelNearTriangle));
  }
  return any_live;
}

// Second stage: the joint-5 cone, the arm assembly and the swivel projections.
// The elbow is a template parameter: a run-time elbow index stops the lane
// loops vectorizing.
template <int elbow>
static void swivel_sample_assemble(const SwivelGeometry& g,
                                   const double* __restrict cos_delta,
                                   const double* __restrict sin_delta,
                                   const SwivelPrefix& __restrict prefix,
                                   SwivelBatch& __restrict out) {
  const double* const p = prefix.p;
  const double* const l2 = prefix.l2;
  const double* const l = prefix.l;
  const double* const inv_l = prefix.inv_l;
  const double* const cos_actmp = prefix.cos_actmp;
  const double* const rO_i6 = prefix.rO_i6;
  double sin_actmp[kSwivelLanes];
  double sa2[kSwivelLanes], ca2[kSwivelLanes], inv_sa2[kSwivelLanes];
  double n0[kSwivelLanes], n1c[kSwivelLanes], n2c[kSwivelLanes],
      inv_nn[kSwivelLanes];
  double sin_raw[kSwivelLanes], sin_gamma[kSwivelLanes],
      cos_gamma[kSwivelLanes];
  // The elbow-down assembly (elbow 1) takes the other sign of sin(alpha).
  const double elbow_sign = elbow == 0 ? 1.0 : -1.0;
  for (int lane = 0; lane < kSwivelLanes; ++lane) {
    sin_actmp[lane] =
        elbow_sign * sqrt(fabs(1.0 - cos_actmp[lane] * cos_actmp[lane]));
  }
  for (int lane = 0; lane < kSwivelLanes; ++lane) {
    sa2[lane] = sin_beta2 * cos_actmp[lane] + cos_beta2 * sin_actmp[lane];
    ca2[lane] = cos_beta2 * cos_actmp[lane] - sin_beta2 * sin_actmp[lane];
  }
  // n = s6 x r6 = c*(j_E x r_O7S) - s*(i_E x r_O7S) + a7*k_E.  Forming it
  // explicitly keeps |n| free of the cancellation that l^2 - (r6.s6)^2 would
  // suffer when s6 nearly aligns with r6.
  for (int lane = 0; lane < kSwivelLanes; ++lane) {
    const double c = cos_delta[lane];
    const double s = sin_delta[lane];
    n0[lane] = c * g.A[0] - s * g.B[0] + g.a7_k_E[0];
    n1c[lane] = c * g.A[1] - s * g.B[1] + g.a7_k_E[1];
    n2c[lane] = c * g.A[2] - s * g.B[2] + g.a7_k_E[2];
  }
  for (int lane = 0; lane < kSwivelLanes; ++lane) {
    inv_nn[lane] = 1.0 / sqrt(n0[lane] * n0[lane] + n1c[lane] * n1c[lane] +
                              n2c[lane] * n2c[lane]);
  }
  // Joint-5 cone: sin(gamma) = -rz*ca2/(ry*sa2) with rz = -(r6.s6)/l and
  // ry = -|n|/l.
  for (int lane = 0; lane < kSwivelLanes; ++lane) {
    inv_sa2[lane] = 1.0 / sa2[lane];
    sin_raw[lane] = -p[lane] * ca2[lane] * inv_nn[lane] * inv_sa2[lane];
    sin_gamma[lane] = trig_domain_clamp(sin_raw[lane]);
  }
  for (int lane = 0; lane < kSwivelLanes; ++lane) {
    cos_gamma[lane] = sqrt(fabs(1.0 - sin_gamma[lane] * sin_gamma[lane]));
  }
  // Assemble r4 = r6_scale*r6 + s5_scale*s5 and project it onto the two
  // constant vectors that carry the swivel error.
  for (int lane = 0; lane < kSwivelLanes; ++lane) {
    const double c = cos_delta[lane];
    const double s = sin_delta[lane];
    const double li = inv_l[lane];
    const double ni = inv_nn[lane];
    const double inverse_s4_norm = li * fabs(inv_sa2[lane]);
    const double l_ca2 = l[lane] * ca2[lane];  // s5 . r6
    const double r6_scale = 1.0 - a5 * inverse_s4_norm;
    const double s5_scale = -d5 + a5 * l_ca2 * inverse_s4_norm;

    // Dot products that do not depend on the cone branch.
    const double rO_r6 = g.R2 - a7 * rO_i6[lane];
    const double r4_r6 = r6_scale * l2[lane] + s5_scale * l_ca2;
    const double r4_s5 = r6_scale * l_ca2 + s5_scale;
    const double orientation_offset = rO_r6 * r4_s5;

    const double c1_i6 = c * g.c1_iE + s * g.c1_jE;
    const double c2_i6 = c * g.c2_iE + s * g.c2_jE;
    const double c1_s6 = c * g.c1_jE - s * g.c1_iE;
    const double c2_s6 = c * g.c2_jE - s * g.c2_iE;
    const double c1_r6 = g.c1_rO - a7 * c1_i6;
    const double c2_r6 = g.c2_rO - a7 * c2_i6;

    // Frame-C components.  k_C = -r6/l, i_C = n/|n|, j_C = k_C x i_C, so
    // w . j_C = -(l*(w . s6) - ((r6.s6)/l)*(w . r6)) / |n|.  For w = r_O7S the
    // i_C term collapses: r_O7S . n = a7 * (r_O7S . k_E), a sweep constant.
    const double p_over_l = p[lane] * li;
    const double c1_iC =
        (g.c1[0] * n0[lane] + g.c1[1] * n1c[lane] + g.c1[2] * n2c[lane]) * ni;
    const double c2_iC =
        (g.c2[0] * n0[lane] + g.c2[1] * n1c[lane] + g.c2[2] * n2c[lane]) * ni;
    const double rO_iC = g.a7_rO_kE * ni;
    const double c1_jC = -ni * (l[lane] * c1_s6 - p_over_l * c1_r6);
    const double c2_jC = -ni * (l[lane] * c2_s6 - p_over_l * c2_r6);
    const double rO_jC = -ni * (l[lane] * p[lane] - p_over_l * rO_r6);
    const double c1_kC = -li * c1_r6;
    const double c2_kC = -li * c2_r6;
    const double rO_kC = -li * rO_r6;

    const double v0 = -sa2[lane] * cos_gamma[lane];
    const double v1 = -sa2[lane] * sin_gamma[lane];
    const double v2 = -ca2[lane];
    const double second = 2.0 * sa2[lane] * cos_gamma[lane];
    const double c1_s5 = v0 * c1_iC + v1 * c1_jC + v2 * c1_kC;
    const double c2_s5 = v0 * c2_iC + v1 * c2_jC + v2 * c2_kC;
    const double rO_s5 = v0 * rO_iC + v1 * rO_jC + v2 * rO_kC;

    // Branch 0 is the cone solution as constructed, branch 1 its reflection
    // across i_C.  Orient the arm-plane normal with the elbow axis: the sign
    // of (r_O7S x r4) . (s5 x r6), which Binet-Cauchy reduces to the form
    // below.
    const double flip0 = rO_s5 * r4_r6 - orientation_offset < 0.0 ? -1.0 : 1.0;
    out.phi_cos[2 * elbow][lane] = flip0 * (r6_scale * c1_r6 + s5_scale * c1_s5);
    out.phi_sin[2 * elbow][lane] = flip0 * (r6_scale * c2_r6 + s5_scale * c2_s5);
    const double c1_s5b = c1_s5 + second * c1_iC;
    const double c2_s5b = c2_s5 + second * c2_iC;
    const double rO_s5b = rO_s5 + second * rO_iC;
    const double flip1 = rO_s5b * r4_r6 - orientation_offset < 0.0 ? -1.0 : 1.0;
    out.phi_cos[2 * elbow + 1][lane] = flip1 * (r6_scale * c1_r6 + s5_scale * c1_s5b);
    out.phi_sin[2 * elbow + 1][lane] = flip1 * (r6_scale * c2_r6 + s5_scale * c2_s5b);
  }
  for (int lane = 0; lane < kSwivelLanes; ++lane) {
    unsigned char flags = out.flags[elbow][lane];
    if (trig_domain_ok(sin_raw[lane])) flags |= kSwivelConeOk;
    if (sin_raw[lane] * sin_raw[lane] < kSwivelRecoverableSin2) flags |= kSwivelConeRecoverable;
    if (sin_gamma[lane] * sin_gamma[lane] > kSwivelNearConeSin2) flags |= kSwivelNearCone;
    out.flags[elbow][lane] = flags;
  }
}

// Advances (cos, sin) of delta through a rotation by the given angle's cosine
// and sine.  delta = pi/4 - q7, so a positive q7 step rotates delta backwards.
static inline void rotate_delta(const double rot_cos, const double rot_sin,
                                double& c, double& s) {
  const double c_next = rot_cos * c - rot_sin * s;
  s = rot_cos * s + rot_sin * c;
  c = c_next;
}

// Per-call table of the rotations a batch needs: lane k sits k steps past the
// batch base, and the base then advances by kSwivelLanes steps.
struct SwivelStepTable {
  double lane_cos[kSwivelLanes];
  double lane_sin[kSwivelLanes];
  double batch_cos;
  double batch_sin;
};

static SwivelStepTable make_step_table(const double q7_step) {
  SwivelStepTable table;
  for (int lane = 0; lane < kSwivelLanes; ++lane) {
    // Stepping q7 forward by lane*q7_step steps delta back by the same amount.
    table.lane_cos[lane] = cos(lane * q7_step);
    table.lane_sin[lane] = -sin(lane * q7_step);
  }
  table.batch_cos = cos(kSwivelLanes * q7_step);
  table.batch_sin = -sin(kSwivelLanes * q7_step);
  return table;
}

// The sweep's step tables and the angles it re-anchors to, which depend only
// on joint 7's range and the sweep's resolution: kept for the last ones a
// thread used.
constexpr unsigned int kSwivelMaxAnchors =
    (MAX_N_POINTS + kSwivelLanes * kSwivelReanchorBlocks - 1) /
    (kSwivelLanes * kSwivelReanchorBlocks);
struct SwivelSweepTables {
  double q7_low = NAN, q7_step = NAN, fine_step = NAN;
  SwivelStepTable sweep, fine;
  double half_step_cos, half_step_sin;
  // cos and sin of pi/4 - q7 at the first sample of every
  // kSwivelReanchorBlocks-th block.
  double anchor_cos[kSwivelMaxAnchors], anchor_sin[kSwivelMaxAnchors];
};

static const SwivelSweepTables& swivel_sweep_tables(const double q7_low,
                                                    const double q7_step,
                                                    const double fine_step) {
  static thread_local SwivelSweepTables t;
  if (t.q7_low == q7_low && t.q7_step == q7_step && t.fine_step == fine_step)
    return t;
  t.sweep = make_step_table(q7_step);
  t.fine = make_step_table(fine_step);
  t.half_step_cos = cos(0.5 * q7_step);
  t.half_step_sin = sin(0.5 * q7_step);
  for (unsigned int k = 0; k < kSwivelMaxAnchors; ++k) {
    const unsigned int base = k * kSwivelLanes * kSwivelReanchorBlocks;
    const double delta = PI / 4.0 - (q7_low + base * q7_step);
    t.anchor_cos[k] = cos(delta);
    t.anchor_sin[k] = sin(delta);
  }
  t.q7_low = q7_low;
  t.q7_step = q7_step;
  t.fine_step = fine_step;
  return t;
}

static inline void fill_lane_angles(const SwivelStepTable& table,
                                    const double c, const double s,
                                    double* cos_delta, double* sin_delta) {
  for (int lane = 0; lane < kSwivelLanes; ++lane) {
    cos_delta[lane] = table.lane_cos[lane] * c - table.lane_sin[lane] * s;
    sin_delta[lane] = table.lane_cos[lane] * s + table.lane_sin[lane] * c;
  }
}

#ifdef NANOGEOFIK_HAVE_AVX2_SWIVEL
// AVX2 versions of the two batch stages.  Each lane executes exactly the same
// operation sequence as the scalar path -- explicit _mm256_* intrinsics, no FMA
// contraction, IEEE divpd/sqrtpd -- so per-lane results are bit-identical to
// the default build; only the four-wide grouping changes.  The trailing pair of
// samples is computed by duplicating lanes 4/5 into the upper half of a second
// vector and storing back only the low 128 bits.
__attribute__((target("avx2"))) static inline __m256d swivel_vclamp(
    const __m256d v) {
  const __m256d one = _mm256_set1_pd(1.0), mone = _mm256_set1_pd(-1.0);
  // Select form (not min/max) so NaN passes through unclamped, like the scalar
  // trig_domain_clamp.
  const __m256d high =
      _mm256_blendv_pd(v, one, _mm256_cmp_pd(v, one, _CMP_GT_OQ));
  return _mm256_blendv_pd(high, mone, _mm256_cmp_pd(high, mone, _CMP_LT_OQ));
}

__attribute__((target("avx2,fma")))
__attribute__((optimize("fp-contract=off"))) static bool
swivel_sample_triangle_avx2(const SwivelGeometry& g, const double* cos_delta,
                            const double* sin_delta, const bool gated,
                            SwivelPrefix& prefix, SwivelBatch& out) {
  const __m256d vR2a7 = _mm256_set1_pd(g.R2_plus_a7sq);
  const __m256d v2a7 = _mm256_set1_pd(2.0 * a7);
  const __m256d vrOiE = _mm256_set1_pd(g.rO_iE),
                vrOjE = _mm256_set1_pd(g.rO_jE);
  const __m256d vC1 = _mm256_set1_pd(b1 * b1 - b2 * b2);
  const __m256d vC2 = _mm256_set1_pd(0.5 / b2);
  const __m256d vpoint9 = _mm256_set1_pd(kSwivelNearTriangleCos);
  const __m256d vlimit = _mm256_set1_pd(kTrigDomainLimit);
  const __m256d vsign = _mm256_set1_pd(-0.0);
  bool any_live = false;
  for (int group = 0; group < 2; ++group) {
    const int off = group == 0 ? 0 : 4;
    const __m256d c = _mm256_loadu_pd(cos_delta + off);
    const __m256d s = _mm256_loadu_pd(sin_delta + off);
    const __m256d rO_i6 =
        _mm256_add_pd(_mm256_mul_pd(c, vrOiE), _mm256_mul_pd(s, vrOjE));
    const __m256d p =
        _mm256_sub_pd(_mm256_mul_pd(c, vrOjE), _mm256_mul_pd(s, vrOiE));
    const __m256d l2 = _mm256_sub_pd(vR2a7, _mm256_mul_pd(v2a7, rO_i6));
    const __m256d l = _mm256_sqrt_pd(_mm256_andnot_pd(vsign, l2));
    const __m256d inv_l = _mm256_div_pd(_mm256_set1_pd(1.0), l);
    const __m256d cos_raw =
        _mm256_mul_pd(_mm256_mul_pd(_mm256_sub_pd(l2, vC1), vC2), inv_l);
    const __m256d cos_actmp = swivel_vclamp(cos_raw);
    if (group == 0) {
      _mm256_storeu_pd(prefix.p, p);
      _mm256_storeu_pd(prefix.l2, l2);
      _mm256_storeu_pd(prefix.l, l);
      _mm256_storeu_pd(prefix.inv_l, inv_l);
      _mm256_storeu_pd(prefix.cos_actmp, cos_actmp);
      _mm256_storeu_pd(prefix.rO_i6, rO_i6);
    } else {
      _mm256_storeu_pd(prefix.p + off, p);
      _mm256_storeu_pd(prefix.l2 + off, l2);
      _mm256_storeu_pd(prefix.l + off, l);
      _mm256_storeu_pd(prefix.inv_l + off, inv_l);
      _mm256_storeu_pd(prefix.cos_actmp + off, cos_actmp);
      _mm256_storeu_pd(prefix.rO_i6 + off, rO_i6);
    }
    const __m256d abs_raw = _mm256_andnot_pd(vsign, cos_raw);
    // NaN is out of the domain, as in trig_domain_ok().
    const int triangle_ok =
        _mm256_movemask_pd(_mm256_cmp_pd(abs_raw, vlimit, _CMP_LE_OQ));
    const int near_tri =
        _mm256_movemask_pd(_mm256_cmp_pd(cos_actmp, vpoint9, _CMP_GT_OQ));
    for (int k = 0; k < 4; ++k) {
      const int lane = off + k;
      unsigned char flags = 0;
      if (triangle_ok & (1 << k)) flags |= kSwivelTriangleOk;
      if (near_tri & (1 << k)) flags |= kSwivelNearTriangle;
      out.flags[0][lane] = flags;
      any_live |= (flags & kSwivelTriangleOk) &&
                  !(gated && (flags & kSwivelNearTriangle));
    }
  }
  return any_live;
}

__attribute__((target("avx2,fma")))
__attribute__((optimize("fp-contract=off"))) static void
swivel_sample_assemble_avx2(const SwivelGeometry& g, const double* cos_delta,
                            const double* sin_delta, const SwivelPrefix& prefix,
                            const int elbow, SwivelBatch& out) {
  const __m256d vsb2 = _mm256_set1_pd(sin_beta2),
                vcb2 = _mm256_set1_pd(cos_beta2);
  const __m256d vone = _mm256_set1_pd(1.0);
  const __m256d va5 = _mm256_set1_pd(a5), vd5 = _mm256_set1_pd(-d5),
                va7 = _mm256_set1_pd(a7);
  const __m256d vR2 = _mm256_set1_pd(g.R2);
  const __m256d vc1iE = _mm256_set1_pd(g.c1_iE),
                vc1jE = _mm256_set1_pd(g.c1_jE);
  const __m256d vc2iE = _mm256_set1_pd(g.c2_iE),
                vc2jE = _mm256_set1_pd(g.c2_jE);
  const __m256d vc1rO = _mm256_set1_pd(g.c1_rO),
                vc2rO = _mm256_set1_pd(g.c2_rO);
  const __m256d va7rOkE = _mm256_set1_pd(g.a7_rO_kE);
  const __m256d vn0c = _mm256_set1_pd(g.c1[0]), vn1c = _mm256_set1_pd(g.c1[1]),
                vn2c = _mm256_set1_pd(g.c1[2]);
  const __m256d vw0c = _mm256_set1_pd(g.c2[0]), vw1c = _mm256_set1_pd(g.c2[1]),
                vw2c = _mm256_set1_pd(g.c2[2]);
  const __m256d vsign = _mm256_set1_pd(-0.0);
  const __m256d vlimit = _mm256_set1_pd(kTrigDomainLimit);
  const __m256d vmone = _mm256_set1_pd(-1.0), vtwo = _mm256_set1_pd(2.0);
  for (int group = 0; group < 2; ++group) {
    const int off = group == 0 ? 0 : 4;
#define GEOFIK_VLOAD1(arr) (_mm256_loadu_pd((arr) + off))
    const __m256d c = GEOFIK_VLOAD1(cos_delta);
    const __m256d s = GEOFIK_VLOAD1(sin_delta);
    const __m256d cos_actmp = GEOFIK_VLOAD1(prefix.cos_actmp);
    const __m256d p = GEOFIK_VLOAD1(prefix.p);
    const __m256d l2 = GEOFIK_VLOAD1(prefix.l2);
    const __m256d l = GEOFIK_VLOAD1(prefix.l);
    const __m256d li = GEOFIK_VLOAD1(prefix.inv_l);
    const __m256d rO_i6 = GEOFIK_VLOAD1(prefix.rO_i6);
#undef GEOFIK_VLOAD1
    const __m256d sin_actmp = _mm256_xor_pd(
        _mm256_sqrt_pd(_mm256_andnot_pd(
            vsign, _mm256_sub_pd(vone, _mm256_mul_pd(cos_actmp, cos_actmp)))),
        elbow == 0 ? _mm256_setzero_pd() : vsign);
    const __m256d sa2 = _mm256_add_pd(_mm256_mul_pd(vsb2, cos_actmp),
                                      _mm256_mul_pd(vcb2, sin_actmp));
    const __m256d ca2 = _mm256_sub_pd(_mm256_mul_pd(vcb2, cos_actmp),
                                      _mm256_mul_pd(vsb2, sin_actmp));
    // n = c*A - s*B + a7*k_E componentwise.
    const __m256d n0 =
        _mm256_add_pd(_mm256_sub_pd(_mm256_mul_pd(c, _mm256_set1_pd(g.A[0])),
                                    _mm256_mul_pd(s, _mm256_set1_pd(g.B[0]))),
                      _mm256_set1_pd(g.a7_k_E[0]));
    const __m256d n1 =
        _mm256_add_pd(_mm256_sub_pd(_mm256_mul_pd(c, _mm256_set1_pd(g.A[1])),
                                    _mm256_mul_pd(s, _mm256_set1_pd(g.B[1]))),
                      _mm256_set1_pd(g.a7_k_E[1]));
    const __m256d n2 =
        _mm256_add_pd(_mm256_sub_pd(_mm256_mul_pd(c, _mm256_set1_pd(g.A[2])),
                                    _mm256_mul_pd(s, _mm256_set1_pd(g.B[2]))),
                      _mm256_set1_pd(g.a7_k_E[2]));
    const __m256d nn = _mm256_add_pd(
        _mm256_add_pd(_mm256_mul_pd(n0, n0), _mm256_mul_pd(n1, n1)),
        _mm256_mul_pd(n2, n2));
    const __m256d ni = _mm256_div_pd(vone, _mm256_sqrt_pd(nn));
    const __m256d inv_sa2 = _mm256_div_pd(vone, sa2);
    const __m256d sin_raw = _mm256_mul_pd(
        _mm256_mul_pd(_mm256_mul_pd(_mm256_xor_pd(vsign, p), ca2), ni),
        inv_sa2);
    const __m256d sin_gamma = swivel_vclamp(sin_raw);
    const __m256d cos_gamma = _mm256_sqrt_pd(_mm256_andnot_pd(
        vsign, _mm256_sub_pd(vone, _mm256_mul_pd(sin_gamma, sin_gamma))));

    const __m256d inverse_s4_norm =
        _mm256_mul_pd(li, _mm256_andnot_pd(vsign, inv_sa2));
    const __m256d l_ca2 = _mm256_mul_pd(l, ca2);
    const __m256d r6_scale =
        _mm256_sub_pd(vone, _mm256_mul_pd(va5, inverse_s4_norm));
    const __m256d s5_scale = _mm256_add_pd(
        vd5, _mm256_mul_pd(_mm256_mul_pd(va5, l_ca2), inverse_s4_norm));
    const __m256d rO_r6 = _mm256_sub_pd(vR2, _mm256_mul_pd(va7, rO_i6));
    const __m256d r4_r6 = _mm256_add_pd(_mm256_mul_pd(r6_scale, l2),
                                        _mm256_mul_pd(s5_scale, l_ca2));
    const __m256d r4_s5 =
        _mm256_add_pd(_mm256_mul_pd(r6_scale, l_ca2), s5_scale);
    const __m256d orientation_offset = _mm256_mul_pd(rO_r6, r4_s5);
    const __m256d c1_i6 =
        _mm256_add_pd(_mm256_mul_pd(c, vc1iE), _mm256_mul_pd(s, vc1jE));
    const __m256d c2_i6 =
        _mm256_add_pd(_mm256_mul_pd(c, vc2iE), _mm256_mul_pd(s, vc2jE));
    const __m256d c1_s6 =
        _mm256_sub_pd(_mm256_mul_pd(c, vc1jE), _mm256_mul_pd(s, vc1iE));
    const __m256d c2_s6 =
        _mm256_sub_pd(_mm256_mul_pd(c, vc2jE), _mm256_mul_pd(s, vc2iE));
    const __m256d c1_r6 = _mm256_sub_pd(vc1rO, _mm256_mul_pd(va7, c1_i6));
    const __m256d c2_r6 = _mm256_sub_pd(vc2rO, _mm256_mul_pd(va7, c2_i6));
    const __m256d p_over_l = _mm256_mul_pd(p, li);
    const __m256d c1_iC = _mm256_mul_pd(
        _mm256_add_pd(
            _mm256_add_pd(_mm256_mul_pd(vn0c, n0), _mm256_mul_pd(vn1c, n1)),
            _mm256_mul_pd(vn2c, n2)),
        ni);
    const __m256d c2_iC = _mm256_mul_pd(
        _mm256_add_pd(
            _mm256_add_pd(_mm256_mul_pd(vw0c, n0), _mm256_mul_pd(vw1c, n1)),
            _mm256_mul_pd(vw2c, n2)),
        ni);
    const __m256d rO_iC = _mm256_mul_pd(va7rOkE, ni);
    const __m256d c2_jC = _mm256_mul_pd(
        _mm256_xor_pd(
            vsign,
            _mm256_mul_pd(ni, _mm256_sub_pd(_mm256_mul_pd(l, c2_s6),
                                            _mm256_mul_pd(p_over_l, c2_r6)))),
        vone);
    const __m256d c1_jC = _mm256_mul_pd(
        _mm256_xor_pd(
            vsign,
            _mm256_mul_pd(ni, _mm256_sub_pd(_mm256_mul_pd(l, c1_s6),
                                            _mm256_mul_pd(p_over_l, c1_r6)))),
        vone);
    const __m256d rO_jC = _mm256_mul_pd(
        _mm256_xor_pd(
            vsign,
            _mm256_mul_pd(ni, _mm256_sub_pd(_mm256_mul_pd(l, p),
                                            _mm256_mul_pd(p_over_l, rO_r6)))),
        vone);
    const __m256d c1_kC =
        _mm256_mul_pd(_mm256_xor_pd(vsign, _mm256_mul_pd(li, c1_r6)), vone);
    const __m256d c2_kC =
        _mm256_mul_pd(_mm256_xor_pd(vsign, _mm256_mul_pd(li, c2_r6)), vone);
    const __m256d rO_kC =
        _mm256_mul_pd(_mm256_xor_pd(vsign, _mm256_mul_pd(li, rO_r6)), vone);
    const __m256d v0 =
        _mm256_mul_pd(_mm256_set1_pd(-1.0), _mm256_mul_pd(sa2, cos_gamma));
    const __m256d v1 =
        _mm256_mul_pd(_mm256_set1_pd(-1.0), _mm256_mul_pd(sa2, sin_gamma));
    const __m256d v2 = _mm256_mul_pd(_mm256_set1_pd(-1.0), ca2);
    const __m256d second = _mm256_mul_pd(vtwo, _mm256_mul_pd(sa2, cos_gamma));
    const __m256d c1_s5 = _mm256_add_pd(
        _mm256_add_pd(_mm256_mul_pd(v0, c1_iC), _mm256_mul_pd(v1, c1_jC)),
        _mm256_mul_pd(v2, c1_kC));
    const __m256d c2_s5 = _mm256_add_pd(
        _mm256_add_pd(_mm256_mul_pd(v0, c2_iC), _mm256_mul_pd(v1, c2_jC)),
        _mm256_mul_pd(v2, c2_kC));
    const __m256d rO_s5 = _mm256_add_pd(
        _mm256_add_pd(_mm256_mul_pd(v0, rO_iC), _mm256_mul_pd(v1, rO_jC)),
        _mm256_mul_pd(v2, rO_kC));
    const __m256d t0 =
        _mm256_sub_pd(_mm256_mul_pd(rO_s5, r4_r6), orientation_offset);
    const __m256d flip0 = _mm256_blendv_pd(
        vone, vmone, _mm256_cmp_pd(t0, _mm256_setzero_pd(), _CMP_LT_OQ));
    const __m256d phi_cos0 =
        _mm256_mul_pd(flip0, _mm256_add_pd(_mm256_mul_pd(r6_scale, c1_r6),
                                           _mm256_mul_pd(s5_scale, c1_s5)));
    const __m256d phi_sin0 =
        _mm256_mul_pd(flip0, _mm256_add_pd(_mm256_mul_pd(r6_scale, c2_r6),
                                           _mm256_mul_pd(s5_scale, c2_s5)));
    const __m256d c1_s5b = _mm256_add_pd(c1_s5, _mm256_mul_pd(second, c1_iC));
    const __m256d c2_s5b = _mm256_add_pd(c2_s5, _mm256_mul_pd(second, c2_iC));
    const __m256d rO_s5b = _mm256_add_pd(rO_s5, _mm256_mul_pd(second, rO_iC));
    const __m256d t1 =
        _mm256_sub_pd(_mm256_mul_pd(rO_s5b, r4_r6), orientation_offset);
    const __m256d flip1 = _mm256_blendv_pd(
        vone, vmone, _mm256_cmp_pd(t1, _mm256_setzero_pd(), _CMP_LT_OQ));
    const __m256d phi_cos1 =
        _mm256_mul_pd(flip1, _mm256_add_pd(_mm256_mul_pd(r6_scale, c1_r6),
                                           _mm256_mul_pd(s5_scale, c1_s5b)));
    const __m256d phi_sin1 =
        _mm256_mul_pd(flip1, _mm256_add_pd(_mm256_mul_pd(r6_scale, c2_r6),
                                           _mm256_mul_pd(s5_scale, c2_s5b)));
    _mm256_storeu_pd(out.phi_cos[2 * elbow] + off, phi_cos0);
    _mm256_storeu_pd(out.phi_sin[2 * elbow] + off, phi_sin0);
    _mm256_storeu_pd(out.phi_cos[2 * elbow + 1] + off, phi_cos1);
    _mm256_storeu_pd(out.phi_sin[2 * elbow + 1] + off, phi_sin1);
    const __m256d abs_sin_raw = _mm256_andnot_pd(vsign, sin_raw);
    // NaN is out of the domain, as in trig_domain_ok().
    const int cone_ok =
        _mm256_movemask_pd(_mm256_cmp_pd(abs_sin_raw, vlimit, _CMP_LE_OQ));
    const __m256d sr2 = _mm256_mul_pd(sin_raw, sin_raw);
    const int recoverable =
        _mm256_movemask_pd(_mm256_cmp_pd(sr2, _mm256_set1_pd(kSwivelRecoverableSin2), _CMP_LT_OQ));
    const __m256d sg2 = _mm256_mul_pd(sin_gamma, sin_gamma);
    const int near_cone =
        _mm256_movemask_pd(_mm256_cmp_pd(sg2, _mm256_set1_pd(kSwivelNearConeSin2), _CMP_GT_OQ));
    for (int k = 0; k < 4; ++k) {
      unsigned char flags = out.flags[elbow][off + k];
      if (cone_ok & (1 << k)) flags |= kSwivelConeOk;
      if (recoverable & (1 << k)) flags |= kSwivelConeRecoverable;
      if (near_cone & (1 << k)) flags |= kSwivelNearCone;
      out.flags[elbow][off + k] = flags;
    }
  }
}

#ifdef __AVX512F__
__attribute__((target("avx512f"))) static inline __m512d swivel_vclamp_512(
    const __m512d v) {
  const __m512d one = _mm512_set1_pd(1.0), mone = _mm512_set1_pd(-1.0);
  const __mmask8 high_mask = _mm512_cmp_pd_mask(v, one, _CMP_GT_OQ);
  const __m512d high = _mm512_mask_blend_pd(high_mask, v, one);
  const __mmask8 low_mask = _mm512_cmp_pd_mask(high, mone, _CMP_LT_OQ);
  return _mm512_mask_blend_pd(low_mask, high, mone);
}

// AVX-512 versions of the two batch stages: same per-lane operation sequence
// as the scalar and AVX2 paths -- explicit intrinsics, no FMA contraction,
// IEEE divpd/sqrtpd -- so results are bit-identical; only the grouping
// (one full 8-lane vector) changes.

__attribute__((target("avx512f"))) static bool swivel_sample_triangle_avx512(
    const SwivelGeometry& g, const double* cos_delta, const double* sin_delta,
    const bool gated, SwivelPrefix& prefix, SwivelBatch& out) {
  const __m512d vR2a7 = _mm512_set1_pd(g.R2_plus_a7sq);
  const __m512d v2a7 = _mm512_set1_pd(2.0 * a7);
  const __m512d vrOiE = _mm512_set1_pd(g.rO_iE),
                vrOjE = _mm512_set1_pd(g.rO_jE);
  const __m512d vC1 = _mm512_set1_pd(b1 * b1 - b2 * b2);
  const __m512d vC2 = _mm512_set1_pd(0.5 / b2);
  const __m512d vpoint9 = _mm512_set1_pd(kSwivelNearTriangleCos);
  const __m512d vlimit = _mm512_set1_pd(kTrigDomainLimit);
  const __m512d vsign = _mm512_set1_pd(-0.0);
  const __m512d c = _mm512_loadu_pd(cos_delta);
  const __m512d s = _mm512_loadu_pd(sin_delta);
  const __m512d rO_i6 =
      _mm512_add_pd(_mm512_mul_pd(c, vrOiE), _mm512_mul_pd(s, vrOjE));
  const __m512d p =
      _mm512_sub_pd(_mm512_mul_pd(c, vrOjE), _mm512_mul_pd(s, vrOiE));
  const __m512d l2 = _mm512_sub_pd(vR2a7, _mm512_mul_pd(v2a7, rO_i6));
  const __m512d l = _mm512_sqrt_pd(_mm512_andnot_pd(vsign, l2));
  const __m512d inv_l = _mm512_div_pd(_mm512_set1_pd(1.0), l);

  const __m512d cos_raw =
      _mm512_mul_pd(_mm512_mul_pd(_mm512_sub_pd(l2, vC1), vC2), inv_l);
  const __m512d cos_actmp = swivel_vclamp_512(cos_raw);
  _mm512_storeu_pd(prefix.p, p);
  _mm512_storeu_pd(prefix.l2, l2);
  _mm512_storeu_pd(prefix.l, l);
  _mm512_storeu_pd(prefix.inv_l, inv_l);
  _mm512_storeu_pd(prefix.cos_actmp, cos_actmp);
  _mm512_storeu_pd(prefix.rO_i6, rO_i6);
  const __m512d abs_raw = _mm512_andnot_pd(vsign, cos_raw);
  // NaN is out of the domain, as in trig_domain_ok().
  const __mmask8 triangle_ok = _mm512_cmp_pd_mask(abs_raw, vlimit, _CMP_LE_OQ);
  const __mmask8 near_tri = _mm512_cmp_pd_mask(cos_actmp, vpoint9, _CMP_GT_OQ);
  bool any_live = false;
  for (int k = 0; k < kSwivelLanes; ++k) {
    unsigned char flags = 0;
    if (triangle_ok & (1 << k)) flags |= kSwivelTriangleOk;
    if (near_tri & (1 << k)) flags |= kSwivelNearTriangle;
    out.flags[0][k] = flags;
    any_live |= (flags & kSwivelTriangleOk) &&
                !(gated && (flags & kSwivelNearTriangle));
  }
  return any_live;
}

__attribute__((target("avx512f")))
__attribute__((optimize("fp-contract=off"))) static void
swivel_sample_assemble_avx512(const SwivelGeometry& g, const double* cos_delta,
                              const double* sin_delta,
                              const SwivelPrefix& prefix, const int elbow,
                              SwivelBatch& out) {
  const __m512d vsb2 = _mm512_set1_pd(sin_beta2),
                vcb2 = _mm512_set1_pd(cos_beta2);
  const __m512d vone = _mm512_set1_pd(1.0);
  const __m512d va5 = _mm512_set1_pd(a5), vd5 = _mm512_set1_pd(-d5),
                va7 = _mm512_set1_pd(a7);
  const __m512d vR2 = _mm512_set1_pd(g.R2);
  const __m512d vc1iE = _mm512_set1_pd(g.c1_iE),
                vc1jE = _mm512_set1_pd(g.c1_jE);
  const __m512d vc2iE = _mm512_set1_pd(g.c2_iE),
                vc2jE = _mm512_set1_pd(g.c2_jE);
  const __m512d vc1rO = _mm512_set1_pd(g.c1_rO),
                vc2rO = _mm512_set1_pd(g.c2_rO);
  const __m512d va7rOkE = _mm512_set1_pd(g.a7_rO_kE);
  const __m512d vn0c = _mm512_set1_pd(g.c1[0]), vn1c = _mm512_set1_pd(g.c1[1]),
                vn2c = _mm512_set1_pd(g.c1[2]);
  const __m512d vw0c = _mm512_set1_pd(g.c2[0]), vw1c = _mm512_set1_pd(g.c2[1]),
                vw2c = _mm512_set1_pd(g.c2[2]);
  const __m512d vsign = _mm512_set1_pd(-0.0);
  const __m512d vlimit = _mm512_set1_pd(kTrigDomainLimit);
  const __m512d vmone = _mm512_set1_pd(-1.0), vtwo = _mm512_set1_pd(2.0);
  const __m512d c = _mm512_loadu_pd(cos_delta);
  const __m512d s = _mm512_loadu_pd(sin_delta);
  const __m512d cos_actmp = _mm512_loadu_pd(prefix.cos_actmp);
  const __m512d p = _mm512_loadu_pd(prefix.p);
  const __m512d l2 = _mm512_loadu_pd(prefix.l2);
  const __m512d l = _mm512_loadu_pd(prefix.l);
  const __m512d li = _mm512_loadu_pd(prefix.inv_l);
  const __m512d rO_i6 = _mm512_loadu_pd(prefix.rO_i6);
  const __m512d sin_actmp = _mm512_xor_pd(
      _mm512_sqrt_pd(_mm512_andnot_pd(
          vsign, _mm512_sub_pd(vone, _mm512_mul_pd(cos_actmp, cos_actmp)))),
      elbow == 0 ? _mm512_setzero_pd() : vsign);
  const __m512d sa2 = _mm512_add_pd(_mm512_mul_pd(vsb2, cos_actmp),
                                    _mm512_mul_pd(vcb2, sin_actmp));
  const __m512d ca2 = _mm512_sub_pd(_mm512_mul_pd(vcb2, cos_actmp),
                                    _mm512_mul_pd(vsb2, sin_actmp));
  // n = c*A - s*B + a7*k_E componentwise.
  const __m512d n0 =
      _mm512_add_pd(_mm512_sub_pd(_mm512_mul_pd(c, _mm512_set1_pd(g.A[0])),
                                  _mm512_mul_pd(s, _mm512_set1_pd(g.B[0]))),
                    _mm512_set1_pd(g.a7_k_E[0]));
  const __m512d n1 =
      _mm512_add_pd(_mm512_sub_pd(_mm512_mul_pd(c, _mm512_set1_pd(g.A[1])),
                                  _mm512_mul_pd(s, _mm512_set1_pd(g.B[1]))),
                    _mm512_set1_pd(g.a7_k_E[1]));
  const __m512d n2 =
      _mm512_add_pd(_mm512_sub_pd(_mm512_mul_pd(c, _mm512_set1_pd(g.A[2])),
                                  _mm512_mul_pd(s, _mm512_set1_pd(g.B[2]))),
                    _mm512_set1_pd(g.a7_k_E[2]));
  const __m512d nn =
      _mm512_add_pd(_mm512_add_pd(_mm512_mul_pd(n0, n0), _mm512_mul_pd(n1, n1)),
                    _mm512_mul_pd(n2, n2));
  const __m512d ni = _mm512_div_pd(vone, _mm512_sqrt_pd(nn));
  const __m512d inv_sa2 = _mm512_div_pd(vone, sa2);
  const __m512d sin_raw = _mm512_mul_pd(
      _mm512_mul_pd(_mm512_mul_pd(_mm512_xor_pd(vsign, p), ca2), ni), inv_sa2);
  const __m512d sin_gamma = swivel_vclamp_512(sin_raw);
  const __m512d cos_gamma = _mm512_sqrt_pd(_mm512_andnot_pd(
      vsign, _mm512_sub_pd(vone, _mm512_mul_pd(sin_gamma, sin_gamma))));

  const __m512d inverse_s4_norm =
      _mm512_mul_pd(li, _mm512_andnot_pd(vsign, inv_sa2));
  const __m512d l_ca2 = _mm512_mul_pd(l, ca2);
  const __m512d r6_scale =
      _mm512_sub_pd(vone, _mm512_mul_pd(va5, inverse_s4_norm));
  const __m512d s5_scale = _mm512_add_pd(
      vd5, _mm512_mul_pd(_mm512_mul_pd(va5, l_ca2), inverse_s4_norm));
  const __m512d rO_r6 = _mm512_sub_pd(vR2, _mm512_mul_pd(va7, rO_i6));
  const __m512d r4_r6 = _mm512_add_pd(_mm512_mul_pd(r6_scale, l2),
                                      _mm512_mul_pd(s5_scale, l_ca2));
  const __m512d r4_s5 = _mm512_add_pd(_mm512_mul_pd(r6_scale, l_ca2), s5_scale);
  const __m512d orientation_offset = _mm512_mul_pd(rO_r6, r4_s5);
  const __m512d c1_i6 =
      _mm512_add_pd(_mm512_mul_pd(c, vc1iE), _mm512_mul_pd(s, vc1jE));
  const __m512d c2_i6 =
      _mm512_add_pd(_mm512_mul_pd(c, vc2iE), _mm512_mul_pd(s, vc2jE));
  const __m512d c1_s6 =
      _mm512_sub_pd(_mm512_mul_pd(c, vc1jE), _mm512_mul_pd(s, vc1iE));
  const __m512d c2_s6 =
      _mm512_sub_pd(_mm512_mul_pd(c, vc2jE), _mm512_mul_pd(s, vc2iE));
  const __m512d c1_r6 = _mm512_sub_pd(vc1rO, _mm512_mul_pd(va7, c1_i6));
  const __m512d c2_r6 = _mm512_sub_pd(vc2rO, _mm512_mul_pd(va7, c2_i6));
  const __m512d p_over_l = _mm512_mul_pd(p, li);
  const __m512d c1_iC = _mm512_mul_pd(
      _mm512_add_pd(
          _mm512_add_pd(_mm512_mul_pd(vn0c, n0), _mm512_mul_pd(vn1c, n1)),
          _mm512_mul_pd(vn2c, n2)),
      ni);
  const __m512d c2_iC = _mm512_mul_pd(
      _mm512_add_pd(
          _mm512_add_pd(_mm512_mul_pd(vw0c, n0), _mm512_mul_pd(vw1c, n1)),
          _mm512_mul_pd(vw2c, n2)),
      ni);
  const __m512d rO_iC = _mm512_mul_pd(va7rOkE, ni);
  const __m512d c2_jC = _mm512_xor_pd(
      vsign, _mm512_mul_pd(ni, _mm512_sub_pd(_mm512_mul_pd(l, c2_s6),
                                             _mm512_mul_pd(p_over_l, c2_r6))));
  const __m512d c1_jC = _mm512_xor_pd(
      vsign, _mm512_mul_pd(ni, _mm512_sub_pd(_mm512_mul_pd(l, c1_s6),
                                             _mm512_mul_pd(p_over_l, c1_r6))));
  const __m512d rO_jC = _mm512_xor_pd(
      vsign, _mm512_mul_pd(ni, _mm512_sub_pd(_mm512_mul_pd(l, p),
                                             _mm512_mul_pd(p_over_l, rO_r6))));
  const __m512d c1_kC = _mm512_xor_pd(vsign, _mm512_mul_pd(li, c1_r6));
  const __m512d c2_kC = _mm512_xor_pd(vsign, _mm512_mul_pd(li, c2_r6));
  const __m512d rO_kC = _mm512_xor_pd(vsign, _mm512_mul_pd(li, rO_r6));
  const __m512d v0 =
      _mm512_mul_pd(_mm512_set1_pd(-1.0), _mm512_mul_pd(sa2, cos_gamma));
  const __m512d v1 =
      _mm512_mul_pd(_mm512_set1_pd(-1.0), _mm512_mul_pd(sa2, sin_gamma));
  const __m512d v2 = _mm512_mul_pd(_mm512_set1_pd(-1.0), ca2);
  const __m512d second = _mm512_mul_pd(vtwo, _mm512_mul_pd(sa2, cos_gamma));
  const __m512d c1_s5 = _mm512_add_pd(
      _mm512_add_pd(_mm512_mul_pd(v0, c1_iC), _mm512_mul_pd(v1, c1_jC)),
      _mm512_mul_pd(v2, c1_kC));
  const __m512d c2_s5 = _mm512_add_pd(
      _mm512_add_pd(_mm512_mul_pd(v0, c2_iC), _mm512_mul_pd(v1, c2_jC)),
      _mm512_mul_pd(v2, c2_kC));
  const __m512d rO_s5 = _mm512_add_pd(
      _mm512_add_pd(_mm512_mul_pd(v0, rO_iC), _mm512_mul_pd(v1, rO_jC)),
      _mm512_mul_pd(v2, rO_kC));
  const __m512d t0 =
      _mm512_sub_pd(_mm512_mul_pd(rO_s5, r4_r6), orientation_offset);
  const __m512d flip0 = _mm512_mask_blend_pd(
      _mm512_cmp_pd_mask(t0, _mm512_setzero_pd(), _CMP_LT_OQ), vone, vmone);
  const __m512d phi_cos0 =
      _mm512_mul_pd(flip0, _mm512_add_pd(_mm512_mul_pd(r6_scale, c1_r6),
                                         _mm512_mul_pd(s5_scale, c1_s5)));
  const __m512d phi_sin0 =
      _mm512_mul_pd(flip0, _mm512_add_pd(_mm512_mul_pd(r6_scale, c2_r6),
                                         _mm512_mul_pd(s5_scale, c2_s5)));
  const __m512d c1_s5b = _mm512_add_pd(c1_s5, _mm512_mul_pd(second, c1_iC));
  const __m512d c2_s5b = _mm512_add_pd(c2_s5, _mm512_mul_pd(second, c2_iC));
  const __m512d rO_s5b = _mm512_add_pd(rO_s5, _mm512_mul_pd(second, rO_iC));
  const __m512d t1 =
      _mm512_sub_pd(_mm512_mul_pd(rO_s5b, r4_r6), orientation_offset);
  const __m512d flip1 = _mm512_mask_blend_pd(
      _mm512_cmp_pd_mask(t1, _mm512_setzero_pd(), _CMP_LT_OQ), vone, vmone);
  const __m512d phi_cos1 =
      _mm512_mul_pd(flip1, _mm512_add_pd(_mm512_mul_pd(r6_scale, c1_r6),
                                         _mm512_mul_pd(s5_scale, c1_s5b)));
  const __m512d phi_sin1 =
      _mm512_mul_pd(flip1, _mm512_add_pd(_mm512_mul_pd(r6_scale, c2_r6),
                                         _mm512_mul_pd(s5_scale, c2_s5b)));
  _mm512_storeu_pd(out.phi_cos[2 * elbow], phi_cos0);
  _mm512_storeu_pd(out.phi_sin[2 * elbow], phi_sin0);
  _mm512_storeu_pd(out.phi_cos[2 * elbow + 1], phi_cos1);
  _mm512_storeu_pd(out.phi_sin[2 * elbow + 1], phi_sin1);
  const __m512d abs_sin_raw = _mm512_andnot_pd(vsign, sin_raw);
  // NaN is out of the domain, as in trig_domain_ok().
  const __mmask8 cone_ok = _mm512_cmp_pd_mask(abs_sin_raw, vlimit, _CMP_LE_OQ);
  const __m512d sr2 = _mm512_mul_pd(sin_raw, sin_raw);
  const __mmask8 recoverable =
      _mm512_cmp_pd_mask(sr2, _mm512_set1_pd(kSwivelRecoverableSin2), _CMP_LT_OQ);
  const __m512d sg2 = _mm512_mul_pd(sin_gamma, sin_gamma);
  const __mmask8 near_cone =
      _mm512_cmp_pd_mask(sg2, _mm512_set1_pd(kSwivelNearConeSin2), _CMP_GT_OQ);
  for (int k = 0; k < kSwivelLanes; ++k) {
    unsigned char flags = out.flags[elbow][k];
    if (cone_ok & (1 << k)) flags |= kSwivelConeOk;
    if (recoverable & (1 << k)) flags |= kSwivelConeRecoverable;
    if (near_cone & (1 << k)) flags |= kSwivelNearCone;
    out.flags[elbow][k] = flags;
  }
}
#endif  // __AVX512F__
#endif

// Evaluates one batch of samples through the two stages, with the AVX-512 or
// AVX2 kernels above when the CPU has them.
// Elbow 1 shares elbow 0's triangle, but only inside its window.  Copies the
// triangle flags across and reports whether any lane needs its assembly.
static inline bool swivel_elbow1_flags(const SwivelPrefix& prefix,
                                       const bool gated, SwivelBatch& out) {
  bool any_live = false;
  for (int lane = 0; lane < kSwivelLanes; ++lane) {
    const bool window = d3 + d5 < prefix.l[lane] && prefix.l[lane] < b1 + b2;
    const unsigned char flags = window ? out.flags[0][lane] : 0;
    out.flags[1][lane] = flags;
    any_live |= (flags & kSwivelTriangleOk) &&
                !(gated && (flags & kSwivelNearTriangle));
  }
  return any_live;
}

static inline void swivel_sample_batch(const SwivelGeometry& g,
                                       const double* __restrict cos_delta,
                                       const double* __restrict sin_delta,
                                       const bool gated,
                                       SwivelBatch& __restrict out) {
  SwivelPrefix prefix;
#ifdef NANOGEOFIK_HAVE_AVX2_SWIVEL
#if defined(__x86_64__) && defined(__AVX512F__)
  static const bool has_avx512 = __builtin_cpu_supports("avx512f");
  if (has_avx512) {
    const bool live = swivel_sample_triangle_avx512(g, cos_delta, sin_delta,
                                                    gated, prefix, out);
    const bool live1 = swivel_elbow1_flags(prefix, gated, out);
    if (live)
      swivel_sample_assemble_avx512(g, cos_delta, sin_delta, prefix, 0, out);
    if (live1)
      swivel_sample_assemble_avx512(g, cos_delta, sin_delta, prefix, 1, out);
    return;
  }
#endif
  static const bool has_avx2 =
      __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
  if (has_avx2) {
    const bool live = swivel_sample_triangle_avx2(g, cos_delta, sin_delta,
                                                  gated, prefix, out);
    const bool live1 = swivel_elbow1_flags(prefix, gated, out);
    if (live)
      swivel_sample_assemble_avx2(g, cos_delta, sin_delta, prefix, 0, out);
    if (live1)
      swivel_sample_assemble_avx2(g, cos_delta, sin_delta, prefix, 1, out);
    return;
  }
#endif
  const bool live =
      swivel_sample_triangle(g, cos_delta, sin_delta, gated, prefix, out);
  const bool live1 = swivel_elbow1_flags(prefix, gated, out);
  if (live) swivel_sample_assemble<0>(g, cos_delta, sin_delta, prefix, out);
  if (live1) swivel_sample_assemble<1>(g, cos_delta, sin_delta, prefix, out);
}

// Maps a lane's flags to the sweep's decision.  `gated` is false for the fine
// search itself (and when the caller disabled refinement), where an
// ill-conditioned sample is simply evaluated as-is.
static inline SwivelGate swivel_gate(const unsigned char flags,
                                     const bool gated) {
  if (!(flags & kSwivelTriangleOk)) return SwivelGate::kNoTriangle;
  if (gated && (flags & kSwivelNearTriangle)) return SwivelGate::kNearSingular;
  if (!(flags & kSwivelConeOk))
    return gated && (flags & kSwivelConeRecoverable) ? SwivelGate::kNearSingular
                                                     : SwivelGate::kNoCone;
  if (gated && (flags & kSwivelNearCone)) return SwivelGate::kNearSingular;
  return SwivelGate::kSolved;
}

// ---------------------------------------------------------------------------
// Sweep events
// ---------------------------------------------------------------------------
// The sweep's findings do not depend on the requested swivel: per q7 sample
// and elbow, either the scaled (cos, sin) of the measured swivel on both cone
// branches, or why there is none.  It reports them to a sink, which sorts
// them into SwivelSamples; a solve then scans those against its theta.  A
// SwivelPlan keeps the samples and scans them for each theta it is asked,
// so a planned solve and a direct one run the same code on the same values.
enum class SwivelEvent : unsigned char {
  kSolved,       // a coarse sample assembled
  kNoTriangle,   // the elbow triangle does not close
  kNoCone,       // the joint-5 cone does not close
  kRefine,       // near-singular: fine sub-samples follow
  kFineSolved,   // a fine sub-sample of the last kRefine assembled
  kFineFailed,   // ... or its triangle did not close
  kFineNoCone,   // ... or its cone did not
};

struct SwivelRecord {
  double q7;
  double phi_cos[2], phi_sin[2];
  unsigned int sample;
  unsigned char elbow;
  SwivelEvent event;
};

// One branch's samples that assembled, in increasing q7, with the scaled
// (cos, sin) of their swivel.  `link` is 1 where a sample neighbours the one
// before it: nothing failed between them and they are at most one coarse
// sample apart (elbow 1 is not reported outside its window).
//
// The arrays share one allocation that only grows, so appending a sample is
// one capacity check and four stores.
class SwivelBranchSamples {
 public:
  double* x = nullptr;
  double* phi_cos = nullptr;
  double* phi_sin = nullptr;
  unsigned char* link = nullptr;

  SwivelBranchSamples() = default;
  SwivelBranchSamples(const SwivelBranchSamples& other) { *this = other; }
  SwivelBranchSamples& operator=(const SwivelBranchSamples& other) {
    if (this == &other) return *this;
    n_ = 0;
    resize(other.n_);
    std::copy(other.x, other.x + n_, x);
    std::copy(other.phi_cos, other.phi_cos + n_, phi_cos);
    std::copy(other.phi_sin, other.phi_sin + n_, phi_sin);
    std::copy(other.link, other.link + n_, link);
    return *this;
  }

  size_t size() const { return n_; }
  void clear() { n_ = 0; }
  NANOGEOFIK_ALWAYS_INLINE void push(const double q7, const double c,
                                     const double s, const unsigned char l) {
    if (n_ == capacity_) grow(n_ + 1);
    x[n_] = q7;
    phi_cos[n_] = c;
    phi_sin[n_] = s;
    link[n_] = l;
    ++n_;
  }
  // Entries past the old size are left for the caller to fill.
  void resize(const size_t n) {
    if (n > capacity_) grow(n);
    n_ = n;
  }

 private:
  void grow(const size_t needed) {
    const size_t capacity = std::max<size_t>({needed, 2 * capacity_, 256});
    // Three double arrays, then the links.
    std::unique_ptr<double[]> memory(
        new double[3 * capacity + capacity / 8 + 1]);
    double* new_x = memory.get();
    double* new_cos = new_x + capacity;
    double* new_sin = new_cos + capacity;
    unsigned char* new_link =
        reinterpret_cast<unsigned char*>(new_sin + capacity);
    std::copy(x, x + n_, new_x);
    std::copy(phi_cos, phi_cos + n_, new_cos);
    std::copy(phi_sin, phi_sin + n_, new_sin);
    std::copy(link, link + n_, new_link);
    memory_ = std::move(memory);
    x = new_x;
    phi_cos = new_cos;
    phi_sin = new_sin;
    link = new_link;
    capacity_ = capacity;
  }

  std::unique_ptr<double[]> memory_;
  size_t n_ = 0, capacity_ = 0;
};

// A point added to a branch's samples at an edge of the triangle or of the
// joint-5 cone, where the swivel moves as the square root of the distance to
// the edge, or a little inside one: the sweep's samples stop short of the
// edge, and its tests can declare a stretch beside it unassembled that the
// exact arm assembles.  `below` and `above` say on which sides the branch
// goes on assembling.
struct SwivelEdgePoint {
  double x, phi_cos, phi_sin;
  bool below, above;
};

// Neighbouring samples of an elbow, one assembled and one whose joint-5 cone
// did not close: the cone's edge lies between them.
struct SwivelConeEdge {
  double x_valid, x_invalid;
  int elbow;
};

// A branch's swivel at one q7, as swivel_arm_cs() gives it.
struct SwivelSpot {
  double x, phi_cos, phi_sin;
  int branch;
};
struct SwivelRunEnd {
  unsigned int i[3];
  int branch;
};

struct SwivelSamples {
  SwivelBranchSamples branches[kSwivelBranches];
  vector<SwivelConeEdge> cone_edges;
  // Arms at which a root need not show as a change of sign between samples:
  // at joint 7's limits (an arm parked at the stop), and at the cone's edges
  // (q5 = +-pi/2), where the swivel turns back.
  vector<SwivelSpot> spots;
  // The ends of runs of at least three linked samples, each as the end
  // sample and its two neighbours in the run (see swivel_run_ends()).
  vector<SwivelRunEnd> run_ends;
  void clear() {
    for (SwivelBranchSamples& b : branches) b.clear();
    cone_edges.clear();
    spots.clear();
    run_ends.clear();
  }
};

// Sorts the sweep's events into SwivelSamples.
class SwivelCollector {
 public:
  explicit SwivelCollector(SwivelSamples& samples) : samples_(samples) {}

  // Coarse samples `first` on, `count` of them, that solved `elbow` and
  // follow one that did: as reporting each, without the per-sample tests.
  // batch's lanes from `lane` on hold them.
  NANOGEOFIK_ALWAYS_INLINE void solved_run(
      const int elbow, const unsigned int first, const unsigned int count,
      const double q7_low, const double q7_step, const SwivelBatch& batch,
      const int lane) {
    for (int cone = 0; cone < 2; ++cone) {
      SwivelBranchSamples& b = samples_.branches[2 * elbow + cone];
      const size_t n = b.size();
      b.resize(n + count);
      const double* phi_cos = batch.phi_cos[2 * elbow + cone] + lane;
      const double* phi_sin = batch.phi_sin[2 * elbow + cone] + lane;
      for (unsigned int k = 0; k < count; ++k) {
        b.x[n + k] = q7_low + (first + k) * q7_step;
        b.phi_cos[n + k] = phi_cos[k];
        b.phi_sin[n + k] = phi_sin[k];
        b.link[n + k] = 1;
      }
    }
    const unsigned int last = first + count - 1;
    elbows_[elbow] = {q7_low + last * q7_step, last, true, false};
  }

  NANOGEOFIK_ALWAYS_INLINE void operator()(const SwivelRecord& r) {
    switch (r.event) {
      case SwivelEvent::kSolved:
      case SwivelEvent::kFineSolved:
        solved(r);
        break;
      case SwivelEvent::kNoTriangle:
      case SwivelEvent::kFineFailed:
        failed(r.elbow, r.sample, r.q7, false);
        break;
      case SwivelEvent::kNoCone:
      case SwivelEvent::kFineNoCone:
        failed(r.elbow, r.sample, r.q7, true);
        break;
      case SwivelEvent::kRefine:
        break;
    }
  }

 private:
  NANOGEOFIK_ALWAYS_INLINE void solved(const SwivelRecord& r) {
    Elbow& e = elbows_[r.elbow];
    const bool neighbour = r.sample <= e.sample + 1;
    if (e.no_cone && neighbour)
      if (samples_.cone_edges.size() < kSwivelMaxConeEdges)
        samples_.cone_edges.push_back({r.q7, e.x, r.elbow});
    const unsigned char link = e.valid && neighbour;
    // A fine sub-sample can repeat its coarse sample to within rounding;
    // keep one, or the pair would spoil the tangent search's parabola.
    const SwivelBranchSamples& first = samples_.branches[2 * r.elbow];
    if (link && first.size() > 0 &&
        r.q7 - first.x[first.size() - 1] <= 1e-12 * (1.0 + fabs(r.q7))) {
      e = {r.q7, r.sample, true, false};
      return;
    }
    for (int cone = 0; cone < 2; ++cone)
      samples_.branches[2 * r.elbow + cone].push(r.q7, r.phi_cos[cone],
                                                 r.phi_sin[cone], link);
    e = {r.q7, r.sample, true, false};
  }

  NANOGEOFIK_ALWAYS_INLINE void failed(const int elbow,
                                       const unsigned int sample,
                                       const double q7, const bool no_cone) {
    Elbow& e = elbows_[elbow];
    if (no_cone && e.valid && sample <= e.sample + 1)
      if (samples_.cone_edges.size() < kSwivelMaxConeEdges)
        samples_.cone_edges.push_back({e.x, q7, elbow});
    e = {q7, sample, false, no_cone};
  }

  // The elbow's last sample: where it assembled, or where and why not.
  struct Elbow {
    double x = 0.0;
    unsigned int sample = 0;
    bool valid = false;
    bool no_cone = false;
  };
  SwivelSamples& samples_;
  Elbow elbows_[2];
};

static NANOGEOFIK_ALWAYS_INLINE SwivelRecord swivel_record(const unsigned int sample,
                                         const int elbow, const double q7,
                                         const SwivelEvent event,
                                         const SwivelBatch* batch = nullptr,
                                         const int lane = 0) {
  SwivelRecord r;
  r.q7 = q7;
  r.sample = sample;
  r.elbow = static_cast<unsigned char>(elbow);
  r.event = event;
  for (int cone = 0; cone < 2; ++cone) {
    r.phi_cos[cone] = batch ? batch->phi_cos[2 * elbow + cone][lane] : 0.0;
    r.phi_sin[cone] = batch ? batch->phi_sin[2 * elbow + cone][lane] : 0.0;
  }
  return r;
}

// Scans the cell around a near-singular sample for the elbows in
// `elbow_mask`, reporting each sub-sample that assembles.
template <class Sink>
static void swivel_fine_scan(const SwivelGeometry& g, const unsigned int sample,
                             const unsigned int elbow_mask, const double q7m,
                             const double c_mid, const double s_mid,
                             const double q7step, const double fine_step,
                             const SwivelStepTable& fine_table,
                             const double half_step_cos,
                             const double half_step_sin,
                             const unsigned int n_fine_search, Sink& sink) {
  const double q7_end = q7m + q7step / 2;
  // delta = pi/4 - q7, so stepping q7 back by q7step/2 steps delta forward.
  double c = c_mid * half_step_cos - s_mid * half_step_sin;
  double s = s_mid * half_step_cos + c_mid * half_step_sin;
  double q7j = q7m - q7step / 2;
  double cos_delta[kSwivelLanes], sin_delta[kSwivelLanes];
  double q7_lane[kSwivelLanes];
  SwivelBatch batch;
  // The cell holds 2 * n_fine_search steps, so the float test below stops
  // after that many samples, or one more from rounding. Also count them: with
  // a q7 range narrow enough, q7j + fine_step rounds back to q7j and the test
  // alone never fails.
  unsigned int samples_left = 2 * n_fine_search + 1;
  while (samples_left > 0 && q7j < q7_end) {
    fill_lane_angles(fine_table, c, s, cos_delta, sin_delta);
    int count = 0;
    while (count < kSwivelLanes && samples_left > 0 && q7j < q7_end) {
      q7_lane[count++] = q7j;
      q7j += fine_step;
      --samples_left;
    }
    swivel_sample_batch(g, cos_delta, sin_delta, false, batch);
    for (int lane = 0; lane < count; ++lane)
      for (int elbow = 0; elbow < 2; ++elbow)
        if ((elbow_mask >> elbow) & 1)
          sink(swivel_gate(batch.flags[elbow][lane], false) ==
                       SwivelGate::kSolved
                   ? swivel_record(sample, elbow, q7_lane[lane],
                                   SwivelEvent::kFineSolved, &batch, lane)
                   : swivel_record(sample, elbow, q7_lane[lane],
                                   batch.flags[elbow][lane] & kSwivelTriangleOk
                                       ? SwivelEvent::kFineNoCone
                                       : SwivelEvent::kFineFailed));
    rotate_delta(fine_table.batch_cos, fine_table.batch_sin, c, s);
  }
}

// One q7 sweep over joint 7's range, refining any sample that lands in a
// near-singular band.
template <class Sink>
static void run_swivel_sweep(const SwivelGeometry& g,
                             const unsigned int n_points,
                             const unsigned int n_fine_search,
                             const SolverTuning& tuning, Sink& sink) {
  const JointLimits& limits = resolve_limits(tuning);
  const double q7_low = limits.lower[6];
  const double q7_step = (limits.upper[6] - q7_low) / (n_points - 1);
  // n_fine_search == 0 disables refinement, so the fine table is never used.
  const double fine_step =
      n_fine_search == 0 ? 0.0 : q7_step / (2 * n_fine_search);
  const SwivelSweepTables& tables =
      swivel_sweep_tables(q7_low, q7_step, fine_step);
  const SwivelStepTable& sweep_table = tables.sweep;
  const SwivelStepTable& fine_table = tables.fine;
  const double half_step_cos = tables.half_step_cos;
  const double half_step_sin = tables.half_step_sin;
  const bool gated = n_fine_search > 0;
  double c = tables.anchor_cos[0];
  double s = tables.anchor_sin[0];
  double cos_delta[kSwivelLanes], sin_delta[kSwivelLanes];
  SwivelBatch batch;
  unsigned int block = 0;
  for (unsigned int base = 0; base < n_points; base += kSwivelLanes, ++block) {
    // Re-anchor periodically so the (cos, sin) recurrence cannot accumulate
    // meaningful round-off over the maximum 1000-point sweep.  Counting blocks
    // rather than samples keeps the bound independent of the lane count.
    if (block != 0 && block % kSwivelReanchorBlocks == 0) {
      c = tables.anchor_cos[block / kSwivelReanchorBlocks];
      s = tables.anchor_sin[block / kSwivelReanchorBlocks];
    }
    fill_lane_angles(sweep_table, c, s, cos_delta, sin_delta);
    swivel_sample_batch(g, cos_delta, sin_delta, gated, batch);
    const unsigned int count = n_points - base < kSwivelLanes
                                   ? n_points - base
                                   : unsigned(kSwivelLanes);
    // Most blocks solve an elbow, or miss its triangle, throughout: report
    // those in bulk.  Ones that change, refine or miss the cone go lane by
    // lane.
    unsigned int per_lane = 0;
    for (int elbow = 0; elbow < 2; ++elbow) {
      const unsigned char* flags = batch.flags[elbow];
      bool solved = true, missed = true;
      for (unsigned int lane = 0; lane < count; ++lane) {
        solved &= swivel_gate(flags[lane], gated) == SwivelGate::kSolved;
        missed &= !(flags[lane] & kSwivelTriangleOk);
      }
      if (solved) {
        sink(swivel_record(base, elbow, q7_low + base * q7_step,
                           SwivelEvent::kSolved, &batch, 0));
        if (count > 1)
          sink.solved_run(elbow, base + 1, count - 1, q7_low, q7_step, batch,
                          1);
      } else if (missed) {
        // Only the last report counts; elbow 1 reports nothing outside its
        // window.
        for (int lane = static_cast<int>(count) - 1; lane >= 0; --lane)
          if (elbow == 0 || flags[lane] != 0) {
            sink(swivel_record(base + lane, elbow,
                               q7_low + (base + lane) * q7_step,
                               SwivelEvent::kNoTriangle));
            break;
          }
      } else {
        per_lane |= 1u << elbow;
      }
    }
    for (unsigned int lane = 0; per_lane && lane < count; ++lane) {
      const unsigned int i = base + lane;
      const double q7 = q7_low + i * q7_step;
      unsigned int refine = 0;
      for (int elbow = 0; elbow < 2; ++elbow) {
        if (!(per_lane >> elbow & 1)) continue;
        // Outside its window elbow 1 stays at the sink's initial state.
        if (elbow == 1 && batch.flags[1][lane] == 0) continue;
        switch (swivel_gate(batch.flags[elbow][lane], gated)) {
          case SwivelGate::kSolved:
            sink(swivel_record(i, elbow, q7, SwivelEvent::kSolved, &batch,
                               lane));
            break;
          case SwivelGate::kNearSingular:
            sink(swivel_record(i, elbow, q7, SwivelEvent::kRefine));
            refine |= 1u << elbow;
            break;
          case SwivelGate::kNoTriangle:
            sink(swivel_record(i, elbow, q7, SwivelEvent::kNoTriangle));
            break;
          default:
            sink(swivel_record(i, elbow, q7, SwivelEvent::kNoCone));
            break;
        }
      }
      if (refine)
        swivel_fine_scan(g, i, refine, q7, cos_delta[lane], sin_delta[lane],
                         q7_step, fine_step, fine_table, half_step_cos,
                         half_step_sin, n_fine_search, sink);
    }
    rotate_delta(sweep_table.batch_cos, sweep_table.batch_sin, c, s);
  }
}

// ---------------------------------------------------------------------------
// From the sweep to arms
// ---------------------------------------------------------------------------
// Everything about the pose the swivel solvers need, independent of theta.
struct SwivelContext {
  array<double, 3> i_E_O, j_E_O, k_E_O, r_O7S_O, u_O7S_O, n1_O;
  SwivelGeometry geometry;
  SolverTuning tuning;
};

// False (after logging) if the pose cannot be reached at any swivel.
static bool make_swivel_context(const array<double, 3>& r,
                                const array<double, 9>& ROE,
                                const SolverTuning& tuning,
                                SwivelContext& c) {
  c.tuning = tuning;
  c.i_E_O = {ROE[0], ROE[3], ROE[6]};
  c.j_E_O = {ROE[1], ROE[4], ROE[7]};
  c.k_E_O = {ROE[2], ROE[5], ROE[8]};
  c.r_O7S_O = {r[0] - dE * c.k_E_O[0], r[1] - dE * c.k_E_O[1],
               r[2] - d1 - dE * c.k_E_O[2]};
  const double length = Norm(c.r_O7S_O);
  if (length > b1 + b2 + a7) return false;
  if (length < SING_TOL) {
    NANOGEOFIK_LOG("ERROR: r_O7S_O is near zero");
    return false;
  }
  c.u_O7S_O = {c.r_O7S_O[0] / length, c.r_O7S_O[1] / length,
               c.r_O7S_O[2] / length};
  c.n1_O = stereographic_n1(c.u_O7S_O);
  c.geometry =
      build_swivel_geometry(c.i_E_O, c.j_E_O, c.n1_O, c.u_O7S_O, c.r_O7S_O);
  return true;
}

static bool swivel_tuning_ok(const SolverTuning& tuning) {
  return tuning.n_points >= 2 && tuning.n_points <= MAX_N_POINTS &&
         tuning.n_fine_search <= MAX_N_FINE_SEARCH;
}

// The arm's geometry up to the elbow triangle at q7, shared by all four
// branches.
struct SwivelWrist {
  array<double, 3> s6, r6, i_C_O, j_C_O, k_C_O;
  double l, ry, rz;
};

static void swivel_wrist(const SwivelContext& c, const double q7,
                         SwivelWrist& w) {
  array<double, 3> i_6_O;
  wrist_axes_from_q7(c.i_E_O, c.j_E_O, q7, i_6_O, w.s6);
  w.r6 = {c.r_O7S_O[0] - a7 * i_6_O[0], c.r_O7S_O[1] - a7 * i_6_O[1],
          c.r_O7S_O[2] - a7 * i_6_O[2]};
  w.l = Norm(w.r6);
  w.k_C_O = {-w.r6[0] / w.l, -w.r6[1] / w.l, -w.r6[2] / w.l};
  w.i_C_O = Cross(w.k_C_O, w.s6);
  const double norm = Norm(w.i_C_O);
  w.i_C_O = {w.i_C_O[0] / norm, w.i_C_O[1] / norm, w.i_C_O[2] / norm};
  w.j_C_O = Cross(w.k_C_O, w.i_C_O);
  w.ry = Dot(w.s6, w.j_C_O);
  w.rz = Dot(w.s6, w.k_C_O);
}

// The elbow triangle and joint-5 cone of one elbow, shared by its two cone
// branches.  False if either does not close.
struct SwivelElbow {
  double sa2, cos_gamma;
  double sin_triangle;  // |sin| of the elbow triangle's angle at the wrist
  array<double, 3> s5;  // cone 0
};

static bool swivel_elbow(const SwivelWrist& w, const int elbow,
                         SwivelElbow& e) {
  const double l = w.l;
  if (elbow == 1 && !(d3 + d5 < l && l < b1 + b2)) return false;
  double tmp = (b1 * b1 - l * l - b2 * b2) / (-2 * l * b2);
  if (!clamp_trig_roundoff(tmp)) return false;
  const double cos_actmp = tmp;
  const double sin_actmp = (elbow == 0 ? 1.0 : -1.0) *
                           sqrt(std::max(0.0, 1.0 - cos_actmp * cos_actmp));
  const double sa2 = sin_beta2 * cos_actmp + cos_beta2 * sin_actmp;
  const double ca2 = cos_beta2 * cos_actmp - sin_beta2 * sin_actmp;
  tmp = -w.rz * ca2 / (w.ry * sa2);
  if (!clamp_trig_roundoff(tmp)) return false;
  const double sin_gamma = tmp;
  const double cos_gamma = sqrt(std::max(0.0, 1.0 - sin_gamma * sin_gamma));
  const double v[3] = {-sa2 * cos_gamma, -sa2 * sin_gamma, -ca2};
  e.sa2 = sa2;
  e.cos_gamma = cos_gamma;
  e.sin_triangle = fabs(sin_actmp);
  e.s5 = {w.i_C_O[0] * v[0] + w.j_C_O[0] * v[1] + w.k_C_O[0] * v[2],
          w.i_C_O[1] * v[0] + w.j_C_O[1] * v[1] + w.k_C_O[1] * v[2],
          w.i_C_O[2] * v[0] + w.j_C_O[2] * v[1] + w.k_C_O[2] * v[2]};
  return true;
}

// The swivel of one cone branch of an elbow, as its cosine and sine scaled
// alike by a positive factor, with the axes the joints follow from.
static bool swivel_cone(const SwivelContext& c, const SwivelWrist& w,
                        const SwivelElbow& e, const int cone, double& phi_cos,
                        double& phi_sin, array<double, 3>& s5,
                        array<double, 3>& s4, array<double, 3>& r4) {
  s5 = e.s5;
  if (cone) {
    const double tmp = 2 * e.sa2 * e.cos_gamma;
    s5 = {s5[0] + tmp * w.i_C_O[0], s5[1] + tmp * w.i_C_O[1],
          s5[2] + tmp * w.i_C_O[2]};
  }
  s4 = Cross(s5, w.r6);
  const double inverse_s4_norm = 1.0 / (w.l * fabs(e.sa2));
  s4 = {s4[0] * inverse_s4_norm, s4[1] * inverse_s4_norm,
        s4[2] * inverse_s4_norm};
  r4 = Cross(s5, s4);
  r4 = {w.r6[0] - d5 * s5[0] + a5 * r4[0], w.r6[1] - d5 * s5[1] + a5 * r4[1],
        w.r6[2] - d5 * s5[2] + a5 * r4[2]};
  // franka_swivel(): the arm plane's normal, oriented along the elbow axis.
  array<double, 3> n2 = Cross(c.r_O7S_O, r4);
  if (Dot(n2, s4) < 0) n2 = {-n2[0], -n2[1], -n2[2]};
  phi_sin = Dot(Cross(c.n1_O, n2), c.u_O7S_O);
  phi_cos = Dot(c.n1_O, n2);
  return std::isfinite(phi_sin) && std::isfinite(phi_cos);
}

// The swivel of the arm on `branch` at q7, measured exactly as
// franka_swivel() does, as its cosine and sine scaled alike by a positive
// factor, and, if q is given, the arm's joints, raw (no joint limits).  False
// if it does not assemble.  `conditioning`, if given: the smaller of
// cos(gamma) of the joint-5 cone and sin of the elbow triangle's angle, which
// vanish at the cone's and the triangle's edges, where the swivel moves as
// the square root of the distance to the edge and is computed only to about
// machine epsilon over this.
static bool swivel_arm_cs(const SwivelContext& c, const double q7,
                          const int branch, double& phi_cos, double& phi_sin,
                          array<double, 7>* q = nullptr,
                          double* conditioning = nullptr) {
  SwivelWrist w;
  swivel_wrist(c, q7, w);
  SwivelElbow e;
  if (!swivel_elbow(w, branch >> 1, e)) return false;
  if (conditioning) *conditioning = std::min(e.cos_gamma, e.sin_triangle);
  array<double, 3> s5, s4, r4;
  if (!swivel_cone(c, w, e, branch & 1, phi_cos, phi_sin, s5, s4, r4))
    return false;
  if (!q) return true;
  array<double, 3> s3, s2;
  rotate_by_beta1_scaled(s4, r4, s3);
  const double tmp = s3[1] * s3[1] + s3[0] * s3[0];
  if (tmp > SHOULDER_SING_TOL * SHOULDER_SING_TOL)
    s2 = shoulder_axis_from_s3(s3, tmp);
  else
    s2 = shoulder_axis_from_q1(c.tuning.q1_sing);
  const array<double, 6> lower = q_from_axes(s2, s3, s4, s5, w.s6, c.k_E_O);
  *q = {lower[0], lower[1], lower[2], lower[3], lower[4], lower[5], q7};
  for (double value : *q)
    if (!std::isfinite(value)) return false;
  return true;
}

// The swivel of every branch at q7, as swivel_arm_cs() gives it; ok[branch]
// false where one does not assemble.
// Only the elbows in elbow_mask (bit 0 elbow-up, bit 1 elbow-down) are
// assembled; the others are left not ok.
static void swivel_arms_cs(const SwivelContext& c, const double q7,
                           double phi_cos[kSwivelBranches],
                           double phi_sin[kSwivelBranches],
                           bool ok[kSwivelBranches],
                           const unsigned int elbow_mask = 3) {
  SwivelWrist w;
  swivel_wrist(c, q7, w);
  for (int elbow = 0; elbow < 2; ++elbow) {
    SwivelElbow e;
    const bool closes =
        (elbow_mask >> elbow & 1) != 0 && swivel_elbow(w, elbow, e);
    for (int cone = 0; cone < 2; ++cone) {
      const int branch = 2 * elbow + cone;
      array<double, 3> s5, s4, r4;
      ok[branch] = closes && swivel_cone(c, w, e, cone, phi_cos[branch],
                                         phi_sin[branch], s5, s4, r4);
    }
  }
}

// Regula falsi keeping one end of its bracket twice running scales that
// end's value by this (Anderson and Bjorck), from the value e that replaces
// e_old at the other end: faster than Illinois's halving where the function
// is near linear, and the same where it is not.
static inline double anderson_bjorck(const double e, const double e_old) {
  const double m = 1.0 - e / e_old;
  return m > 0.0 ? m : 0.5;
}

// 1 - |sin(gamma)| of the joint-5 cone for `elbow` at q7, as swivel_elbow()
// computes it before clamping: negative where the cone does not close.  NaN
// if the triangle does not close.
static double swivel_cone_margin(const SwivelContext& c, const double q7,
                                 const int elbow) {
  array<double, 3> i_6_O, s6;
  wrist_axes_from_q7(c.i_E_O, c.j_E_O, q7, i_6_O, s6);
  const array<double, 3> r6 = {c.r_O7S_O[0] - a7 * i_6_O[0],
                               c.r_O7S_O[1] - a7 * i_6_O[1],
                               c.r_O7S_O[2] - a7 * i_6_O[2]};
  const double l = Norm(r6);
  double cos_actmp = (b1 * b1 - l * l - b2 * b2) / (-2 * l * b2);
  if (!clamp_trig_roundoff(cos_actmp)) return NAN;
  const double sin_actmp = (elbow == 0 ? 1.0 : -1.0) *
                           sqrt(std::max(0.0, 1.0 - cos_actmp * cos_actmp));
  const array<double, 3> k_C_O = {-r6[0] / l, -r6[1] / l, -r6[2] / l};
  array<double, 3> i_C_O = Cross(k_C_O, s6);
  const double norm = Norm(i_C_O);
  i_C_O = {i_C_O[0] / norm, i_C_O[1] / norm, i_C_O[2] / norm};
  const array<double, 3> j_C_O = Cross(k_C_O, i_C_O);
  const double sa2 = sin_beta2 * cos_actmp + cos_beta2 * sin_actmp;
  const double ca2 = cos_beta2 * cos_actmp - sin_beta2 * sin_actmp;
  return 1.0 - fabs(-Dot(s6, k_C_O) * ca2 / (Dot(s6, j_C_O) * sa2));
}

// A located root is refined until the swivel is within this of the request,
// and kept only if it gets within SWIVEL_ACCEPT_TOL.  Refining against the
// exact swivel of the assembled arm, rather than interpolating the sweep,
// makes the result independent of the sweep kernel and its resolution; an
// arm whose swivel jumps across the root (a singular configuration on the
// way) never gets close and is dropped instead of returned at the wrong
// swivel.
constexpr double SWIVEL_ROOT_TOL = 1e-13;
constexpr double SWIVEL_ACCEPT_TOL = 1e-10;
// Within about 1e-3 of an edge of the cone or the triangle (q5 near +-pi/2,
// or the elbow near flat) the swivel is computed only to about 1e-13 over
// `conditioning` (see swivel_arm_cs()), and an arm can miss theta by more
// than SWIVEL_ACCEPT_TOL while reproducing the pose exactly: accept it to
// that, up to SWIVEL_EDGE_ACCEPT_TOL.
constexpr double SWIVEL_EDGE_ACCEPT_TOL = 1e-8;
static double swivel_accept_tol(const double conditioning) {
  return std::min(SWIVEL_EDGE_ACCEPT_TOL,
                  std::max(SWIVEL_ACCEPT_TOL, 1e-13 / conditioning));
}
constexpr int SWIVEL_REFINE_ITERATIONS = 60;
// A bracket whose ends both stay this far from theta after this many
// steps holds a jump rather than a root.
constexpr int kSwivelJumpIterations = 4;
constexpr double kSwivelJumpError = 0.25;
// Bisections a bracket far from theta at both ends gets before it is taken
// for a jump: they narrow it 64-fold.
constexpr int kSwivelJumpBisections = 6;
// Probes towards an edge for a point nearer theta than the end of a run.
constexpr int kSwivelEdgeProbes = 6;
// Located roots kept for selection; more than any pose has shown.
constexpr int SWIVEL_MAX_CANDIDATES = 16;

struct SwivelCandidate {
  double q7;
  int branch;
  array<double, 7> q;
};

class SwivelRootFinder {
 public:
  SwivelRootFinder(const SwivelContext& c, const double theta)
      : c_(c), theta_cos_(cos(theta)), theta_sin_(sin(theta)) {}

  // The swivel error at q7 on `branch`; NaN if the arm does not assemble.
  // The angle of the swivel turned back by theta, rather than a difference
  // of angles: as accurate near theta as the swivel itself.
  double error(const double q7, const int branch, array<double, 7>* q = nullptr,
               const double period = TWO_PI,
               double* conditioning = nullptr) const {
    double phi_cos, phi_sin;
    if (!swivel_arm_cs(c_, q7, branch, phi_cos, phi_sin, q, conditioning))
      return NAN;
    const double e =
        nanogeofik_atan::atan2(phi_sin * theta_cos_ - phi_cos * theta_sin_,
                               phi_cos * theta_cos_ + phi_sin * theta_sin_);
    return period == TWO_PI ? e : remainder(e, period);
  }

  // Regula falsi on a bracket whose errors differ in sign; adds the
  // root if it converges.  With `period` pi, errors are taken modulo pi, so
  // the bracket may hold the half turn of franka_swivel()'s orientation
  // flip; only a root at theta itself is kept.
  void bracketed(double x_lo, double e_lo, double x_hi, double e_hi,
                 const int branch, const double period = TWO_PI) {
    if (fabs(e_lo) <= SWIVEL_ROOT_TOL) return add(x_lo, branch);
    if (fabs(e_hi) <= SWIVEL_ROOT_TOL) return add(x_hi, branch);
    int side = 0;
    // The point nearest theta so far: near a straight elbow the swivel's
    // round-off can leave the last step farther than an earlier one.
    double best_x = fabs(e_lo) <= fabs(e_hi) ? x_lo : x_hi;
    double best_e = std::min(fabs(e_lo), fabs(e_hi));
    // The ends' errors as measured; e_lo and e_hi may have been scaled.
    double f_lo = e_lo, f_hi = e_hi;
    int bisections = 0;
    for (int it = 0; it < SWIVEL_REFINE_ITERATIONS; ++it) {
      // Still far from theta at both ends: either a jump of the swivel (see
      // swivel_rows()) or a crossing too steep for regula falsi.  Bisect:
      // across a crossing an end soon comes near theta, across a jump
      // neither does.
      const bool far = it >= kSwivelJumpIterations &&
                       fabs(f_lo) > kSwivelJumpError &&
                       fabs(f_hi) > kSwivelJumpError;
      if (far && bisections++ == kSwivelJumpBisections) return;
      const double x = far ? 0.5 * (x_lo + x_hi)
                           : (x_lo * e_hi - x_hi * e_lo) / (e_hi - e_lo);
      if (!(x_lo < x && x < x_hi)) break;
      const double e = error(x, branch, nullptr, period);
      if (!std::isfinite(e)) return;
      if (fabs(e) <= best_e) {
        best_x = x;
        best_e = fabs(e);
      }
      if (fabs(e) <= SWIVEL_ROOT_TOL) break;
      if ((e < 0.0) == (e_lo < 0.0)) {
        if (side == -1 && !far) e_hi *= anderson_bjorck(e, e_lo);
        x_lo = x;
        e_lo = f_lo = e;
        side = -1;
      } else {
        if (side == 1 && !far) e_lo *= anderson_bjorck(e, e_hi);
        x_hi = x;
        e_hi = f_hi = e;
        side = 1;
      }
      // A bisection restarts regula falsi from the measured errors.
      if (far) {
        e_lo = f_lo;
        e_hi = f_hi;
        side = 0;
      }
    }
    add(best_x, branch);
  }

  // Around a local minimum of |error| at x[1] without a change of sign on
  // either side: both roots may sit between two samples, or one where the
  // swivel just touches theta.  Walk to the extremum by successive parabolic
  // interpolation and bracket the roots if it crosses zero.
  void extremum(double x[3], double e[3], const int branch) {
    extremum_in(x, e, branch, [](const double t) { return t; });
  }

  // At an end of a run of samples whose error falls towards it: beside an
  // edge of the triangle or cone the swivel moves as the square root of the
  // distance to the edge, and can cross theta twice between the end and the
  // next sample.  Walk to the extremum in the square root of the distance
  // from the end, x_end, where the swivel is smooth.  x and e: the end and
  // the next two samples.
  void edge_extremum(const double x[3], const double e[3], const int branch) {
    const double x_end = x[0];
    const double direction = x[1] > x_end ? 1.0 : -1.0;
    auto to_q7 = [&](const double t) { return x_end + direction * t * t; };
    double t[3] = {0.0, sqrt(fabs(x[1] - x_end)), sqrt(fabs(x[2] - x_end))};
    double et[3] = {e[0], e[1], e[2]};
    // A point between the end and the next sample nearer theta than the end
    // makes a triple for the walk: the vertex of the parabola in t, else a
    // golden-section step; nearer the end each time it is not nearer.
    for (int it = 0; it < kSwivelEdgeProbes; ++it) {
      const double d01 = (et[1] - et[0]) / (t[1] - t[0]);
      const double d12 = (et[2] - et[1]) / (t[2] - t[1]);
      const double curvature = (d12 - d01) / (t[2] - t[0]);
      double probe = 0.5 * (t[0] + t[1]) - d01 / (2.0 * curvature);
      if (!(curvature != 0.0) || !(0.0 < probe && probe < t[1]))
        probe = 0.381966 * t[1];
      if (!(0.0 < probe && probe < t[1])) return;
      const double ep = error(to_q7(probe), branch);
      if (!std::isfinite(ep)) return;
      if (fabs(ep) <= SWIVEL_ROOT_TOL) return add(to_q7(probe), branch);
      if ((ep < 0.0) != (et[0] < 0.0)) {
        bracket_mapped(0.0, et[0], probe, ep, branch, to_q7);
        bracket_mapped(probe, ep, t[1], et[1], branch, to_q7);
        return;
      }
      if (fabs(ep) < fabs(et[0])) {
        double tt[3] = {t[0], probe, t[1]};
        double ee[3] = {et[0], ep, et[1]};
        return extremum_in(tt, ee, branch, to_q7);
      }
      t[2] = t[1];
      et[2] = et[1];
      t[1] = probe;
      et[1] = ep;
    }
  }

  // bracketed() on [t_a, t_b] in a coordinate t; to_q7 may reverse it.
  template <class ToQ7>
  void bracket_mapped(const double t_a, const double e_a, const double t_b,
                      const double e_b, const int branch, const ToQ7& to_q7) {
    const double x_a = to_q7(t_a), x_b = to_q7(t_b);
    if (x_a <= x_b)
      bracketed(x_a, e_a, x_b, e_b, branch);
    else
      bracketed(x_b, e_b, x_a, e_a, branch);
  }

  // extremum() in a coordinate t, with q7 = to_q7(t) increasing or
  // decreasing in t.
  template <class ToQ7>
  void extremum_in(double x[3], double e[3], const int branch,
                   const ToQ7& to_q7) {
    for (int it = 0; it < SWIVEL_REFINE_ITERATIONS; ++it) {
      const double d01 = (e[1] - e[0]) / (x[1] - x[0]);
      const double d12 = (e[2] - e[1]) / (x[2] - x[1]);
      const double curvature = (d12 - d01) / (x[2] - x[0]);
      double vertex = 0.5 * (x[1] + x[2]) - d12 / (2.0 * curvature);
      // Where the parabola is no guide (beside an edge the swivel is far
      // from one), a golden-section step into the wider side instead.
      if (!(curvature != 0.0) || !(x[0] < vertex && vertex < x[2]) ||
          vertex == x[1])
        vertex = x[2] - x[1] > x[1] - x[0] ? x[1] + 0.381966 * (x[2] - x[1])
                                           : x[1] - 0.381966 * (x[1] - x[0]);
      if (!(x[0] < vertex && vertex < x[2]) || vertex == x[1]) break;
      const double ev = error(to_q7(vertex), branch);
      if (!std::isfinite(ev)) break;
      if (fabs(ev) <= SWIVEL_ROOT_TOL) return add(to_q7(vertex), branch);
      if ((ev < 0.0) != (e[1] < 0.0)) {
        bracket_mapped(x[0], e[0], vertex, ev, branch, to_q7);
        bracket_mapped(vertex, ev, x[2], e[2], branch, to_q7);
        return;
      }
      if (!(fabs(ev) < fabs(e[1]))) {
        // Not nearer: the extremum lies on x[1]'s side of the vertex.
        if (vertex < x[1]) {
          x[0] = vertex;
          e[0] = ev;
        } else {
          x[2] = vertex;
          e[2] = ev;
        }
        continue;
      }
      if (vertex < x[1]) {
        x[2] = x[1];
        e[2] = e[1];
      } else {
        x[0] = x[1];
        e[0] = e[1];
      }
      x[1] = vertex;
      e[1] = ev;
    }
    // A touching root: theta is the extremum itself.
    if (fabs(e[1]) <= SWIVEL_EDGE_ACCEPT_TOL) add(to_q7(x[1]), branch);
  }

  unsigned int count() const { return count_; }
  const SwivelCandidate& operator[](const unsigned int i) const {
    return candidates_[i];
  }

 private:
  void add(const double q7, const int branch) {
    if (count_ == SWIVEL_MAX_CANDIDATES) return;
    SwivelCandidate candidate;
    double conditioning = 1.0;
    const double e = error(q7, branch, &candidate.q, TWO_PI, &conditioning);
    if (!(fabs(e) <= swivel_accept_tol(conditioning))) return;
    for (unsigned int i = 0; i < count_; ++i)
      if (candidates_[i].branch == branch &&
          fabs(candidates_[i].q7 - q7) < 1e-9)
        return;
    candidate.q7 = q7;
    candidate.branch = branch;
    candidates_[count_++] = candidate;
  }

  const SwivelContext& c_;
  const double theta_cos_, theta_sin_;
  array<SwivelCandidate, SWIVEL_MAX_CANDIDATES> candidates_;
  unsigned int count_ = 0;
};

// Locates the roots in a reduced sweep and returns up to four arms as raw
// rows (no joint limits), each followed by its shoulder flip.  Every run of
// samples within the acceptance band is one candidate root: refined from a
// change of sign inside the run (or next to it), else from the run's
// smallest error.  More than four roots is possible with both elbow
// assemblies; arms within the caller's limits are preferred, then the order
// branch by branch along q7.
// The q7 in [lo, hi] at which the wrist distance l reaches `length`: there
// the elbow triangle opens or closes and the two elbows meet.  With
// delta = pi/4 - q7, r6 = r_O7S - a7 * (cos(delta) i_E + sin(delta) j_E), so
// l^2 is a sinusoid in q7.
static unsigned int triangle_edges(const SwivelContext& c, const double length,
                                   const double lo, const double hi,
                                   double edges[2]) {
  const double ri = Dot(c.r_O7S_O, c.i_E_O);
  const double rj = Dot(c.r_O7S_O, c.j_E_O);
  const double amplitude = hypot(ri, rj);
  if (!(amplitude > 0.0)) return 0;
  const double target =
      (Dot(c.r_O7S_O, c.r_O7S_O) + a7 * a7 - length * length) /
      (2.0 * a7 * amplitude);
  if (!(fabs(target) <= 1.0)) return 0;
  const double psi = atan2(rj, ri);
  const double spread = acos(target);
  unsigned int n = 0;
  for (const double delta : {psi + spread, psi - spread}) {
    double q7 = PI / 4.0 - delta;
    q7 -= TWO_PI * floor((q7 - lo) / TWO_PI);
    if (q7 <= hi) edges[n++] = q7;
  }
  return n;
}

// Merges edge points into a branch's samples, keeping them in increasing q7.
// A point links to a neighbour on a side where the branch goes on assembling
// and within a coarse sample of it; beside a point the sweep's own link gives
// way, as its tests may have failed where the exact arm assembles.  A point
// that repeats a neighbour to within rounding (an edge found twice, or on a
// sample) is dropped: a near pair would spoil the tangent search's parabola.
// Samples move in blocks, and only the links beside points change.
template <unsigned int kMaxPoints>
static void merge_edge_points(SwivelBranchSamples& b, SwivelEdgePoint* points,
                              unsigned int n_points, const double q7_step) {
  if (n_points == 0) return;
  std::sort(points, points + n_points,
            [](const SwivelEdgePoint& u, const SwivelEdgePoint& v) {
              return u.x < v.x;
            });
  auto repeats = [](const double lo, const double hi) {
    return hi - lo <= 1e-12 * (1.0 + fabs(hi));
  };
  const size_t n = b.size();
  // Where each kept point goes among the samples.
  size_t at[kMaxPoints];
  unsigned int kept = 0;
  for (unsigned int j = 0; j < n_points; ++j) {
    const double x = points[j].x;
    const size_t i = std::upper_bound(b.x, b.x + n, x) - b.x;
    if ((i > 0 && repeats(b.x[i - 1], x)) || (i < n && repeats(x, b.x[i])) ||
        (kept > 0 && repeats(points[kept - 1].x, x)))
      continue;
    points[kept] = points[j];
    at[kept++] = i;
  }
  b.resize(n + kept);
  size_t end = n;
  for (unsigned int j = kept; j-- > 0;) {
    const size_t start = at[j];
    std::copy_backward(b.x + start, b.x + end, b.x + end + j + 1);
    std::copy_backward(b.phi_cos + start, b.phi_cos + end,
                       b.phi_cos + end + j + 1);
    std::copy_backward(b.phi_sin + start, b.phi_sin + end,
                       b.phi_sin + end + j + 1);
    std::copy_backward(b.link + start, b.link + end, b.link + end + j + 1);
    const size_t k = start + j;
    b.x[k] = points[j].x;
    b.phi_cos[k] = points[j].phi_cos;
    b.phi_sin[k] = points[j].phi_sin;
    end = start;
  }
  // Point j now sits at at[j] + j.
  auto relink = [&](const size_t m, const int below_point, const int point) {
    // below_point, point: index of the point at m - 1 and at m, or -1.
    if (m == 0) {
      b.link[0] = 0;
      return;
    }
    const bool from_below = below_point < 0 || points[below_point].above;
    const bool to_above = point < 0 || points[point].below;
    b.link[m] = from_below && to_above && b.x[m] - b.x[m - 1] <= q7_step;
  };
  for (unsigned int j = 0; j < kept; ++j) {
    const size_t k = at[j] + j;
    const bool point_below = j > 0 && at[j - 1] + j - 1 == k - 1;
    const bool point_above = j + 1 < kept && at[j + 1] + j + 1 == k + 1;
    relink(k, point_below ? int(j) - 1 : -1, int(j));
    if (k + 1 < n + kept && !point_above) relink(k + 1, int(j), -1);
  }
}

// Finds, once per sweep, the edges of the triangle and of the joint-5 cone,
// and adds them and points just inside them to the branches' samples.  None
// of it depends on theta.
static void swivel_locate_edges(const SwivelContext& c,
                                SwivelSamples& samples) {
  const JointLimits& limits = resolve_limits(c.tuning);
  const double q7_step =
      (limits.upper[6] - limits.lower[6]) / (c.tuning.n_points - 1);
  // Between an edge and the point inside it, kSwivelEdgeSteps - 1 more,
  // evenly spaced in the square root of the distance to the edge, in which
  // the swivel is smooth.
  constexpr int kSwivelEdgeSteps = 4;
  constexpr unsigned int kMaxPoints =
      kSwivelEdgeSteps * (2 * 4 + kSwivelMaxConeEdges);
  SwivelEdgePoint points[kSwivelBranches][kMaxPoints];
  unsigned int n_points[kSwivelBranches] = {};
  // The wrist's distance l from the shoulder at q7 (see triangle_edges()).
  auto wrist_length = [&](const double q7) {
    array<double, 3> i_6_O, s6;
    wrist_axes_from_q7(c.i_E_O, c.j_E_O, q7, i_6_O, s6);
    return Norm(array<double, 3>{c.r_O7S_O[0] - a7 * i_6_O[0],
                                 c.r_O7S_O[1] - a7 * i_6_O[1],
                                 c.r_O7S_O[2] - a7 * i_6_O[2]});
  };
  // A point's swivel, as swivel_arm_cs() gives it.
  struct Swivel {
    double c, s;
  };
  auto arm = [&](const double x, const int branch, Swivel& phi) {
    return swivel_arm_cs(c, x, branch, phi.c, phi.s);
  };
  auto add_point = [&](const double x, const Swivel& phi, const int branch,
                       const bool below, const bool above) {
    if (n_points[branch] < kMaxPoints)
      points[branch][n_points[branch]++] = {x, phi.c, phi.s, below, above};
  };
  auto add = [&](const double x, const int branch, const bool below,
                 const bool above) {
    Swivel phi;
    if (!arm(x, branch, phi)) return false;
    add_point(x, phi, branch, below, above);
    return true;
  };
  // The last q7 from x_ok, where the branch assembles with swivel phi_ok,
  // towards x_bad at which it still does.
  auto assembly_end = [&](double& x_ok, Swivel& phi_ok, double x_bad,
                          const int branch) {
    Swivel phi;
    for (int it = 0; it < SWIVEL_REFINE_ITERATIONS &&
                     fabs(x_bad - x_ok) > 1e-13 * (1.0 + fabs(x_ok));
         ++it) {
      const double x = 0.5 * (x_ok + x_bad);
      if (arm(x, branch, phi)) {
        x_ok = x;
        phi_ok = phi;
      } else {
        x_bad = x;
      }
    }
  };
  auto add_between = [&](const double x_edge, const double x_in,
                         const int branch) {
    for (int k = 1; k < kSwivelEdgeSteps; ++k) {
      const double u = static_cast<double>(k) / kSwivelEdgeSteps;
      add(x_edge + (x_in - x_edge) * u * u, branch, true, true);
    }
  };
  // The same for the branches in `branches`, evaluated together.
  auto add_between_all = [&](const double x_edge, const double x_in,
                             const unsigned int branches) {
    const unsigned int elbows =
        (branches & 3 ? 1u : 0u) | (branches & 12 ? 2u : 0u);
    for (int k = 1; k < kSwivelEdgeSteps; ++k) {
      const double u = static_cast<double>(k) / kSwivelEdgeSteps;
      const double x = x_edge + (x_in - x_edge) * u * u;
      double at_cos[kSwivelBranches], at_sin[kSwivelBranches];
      bool at_ok[kSwivelBranches];
      swivel_arms_cs(c, x, at_cos, at_sin, at_ok, elbows);
      for (int branch = 0; branch < kSwivelBranches; ++branch)
        if ((branches >> branch & 1) && at_ok[branch])
          add_point(x, {at_cos[branch], at_sin[branch]}, branch, true, true);
    }
  };

  // The triangle's edges, in closed form; there the two elbows meet.  Add
  // each with a point two fine spacings inside it, on either side.  If the
  // cone closes first, its edge instead, by bisection.  A root can sit a
  // micro-radian from the edge, and two between it and the point inside.
  const double spacing = c.tuning.n_fine_search > 0
                             ? q7_step / (2 * c.tuning.n_fine_search)
                             : q7_step;
  double edges[4];
  unsigned int n_edges =
      triangle_edges(c, b1 + b2, limits.lower[6], limits.upper[6], edges);
  n_edges += triangle_edges(c, fabs(b1 - b2), limits.lower[6],
                            limits.upper[6], edges + n_edges);
  for (unsigned int k = 0; k < n_edges; ++k) {
    for (const double side : {-1.0, 1.0}) {
      // Near a limit of joint 7 the point inside is the limit itself: an
      // arm parked at the stop beside the edge is no less a solution.
      const double x_in =
          std::min(std::max(edges[k] + side * 2.0 * spacing, limits.lower[6]),
                   limits.upper[6]);
      if (fabs(x_in - edges[k]) <= 1e-12 * (1.0 + fabs(edges[k]))) continue;
      // Outside the triangle no branch assembles.
      if (!(wrist_length(x_in) < b1 + b2 && wrist_length(x_in) > fabs(b1 - b2)))
        continue;
      const double x_out = edges[k] + side * 1e-12 * (1.0 + fabs(edges[k]));
      // All four branches at once where they share the points: they share
      // most of the arm.
      double edge_cos[kSwivelBranches], edge_sin[kSwivelBranches];
      double in_cos[kSwivelBranches], in_sin[kSwivelBranches];
      bool edge_oks[kSwivelBranches], in_oks[kSwivelBranches];
      swivel_arms_cs(c, x_out, edge_cos, edge_sin, edge_oks);
      swivel_arms_cs(c, x_in, in_cos, in_sin, in_oks);
      // A sliver between the edge and the cone closing can hold no sweep
      // sample, and the sweep then sees no edge of the cone: look a coarse
      // step past the point inside.
      for (int elbow = 0; elbow < 2; ++elbow) {
        if (!in_oks[2 * elbow] && !in_oks[2 * elbow + 1]) continue;
        const double x_far = std::min(
            std::max(x_in + side * q7_step, limits.lower[6]), limits.upper[6]);
        if (x_far == x_in) continue;
        const double lo = std::min(x_in, x_far), hi = std::max(x_in, x_far);
        bool known = false;
        for (const SwivelConeEdge& edge : samples.cone_edges)
          known = known || (edge.elbow == elbow &&
                            std::max(edge.x_valid, edge.x_invalid) >= lo &&
                            std::min(edge.x_valid, edge.x_invalid) <= hi);
        if (!known && samples.cone_edges.size() < kSwivelMaxConeEdges &&
            swivel_cone_margin(c, x_far, elbow) < 0.0)
          samples.cone_edges.push_back({x_in, x_far, elbow});
      }
      unsigned int regular = 0;
      for (int branch = 0; branch < kSwivelBranches; ++branch) {
        double x_edge = x_out, x_inner = x_in;
        Swivel phi_edge = {edge_cos[branch], edge_sin[branch]};
        Swivel phi_inner = {in_cos[branch], in_sin[branch]};
        const bool edge_ok = edge_oks[branch], in_ok = in_oks[branch];
        if (!edge_ok && !in_ok) continue;
        if (edge_ok && in_ok) {
          regular |= 1u << branch;
          add_point(x_edge, phi_edge, branch, side < 0, side > 0);
          add_point(x_inner, phi_inner, branch, true, true);
          continue;
        }
        // The cone may close first; or, in a sliver narrower than the
        // spacing, close again before x_in.
        if (!edge_ok) {
          x_edge = x_in;
          phi_edge = phi_inner;
          assembly_end(x_edge, phi_edge, x_out, branch);
        }
        if (!in_ok) {
          x_inner = x_edge;
          phi_inner = phi_edge;
          assembly_end(x_inner, phi_inner, x_in, branch);
        }
        if (fabs(x_inner - x_edge) <= 1e-12 * (1.0 + fabs(x_edge))) continue;
        add_point(x_edge, phi_edge, branch, side < 0, side > 0);
        add_point(x_inner, phi_inner, branch, in_ok || side > 0,
                  in_ok || side < 0);
        add_between(x_edge, x_inner, branch);
      }
      if (regular) add_between_all(x_out, x_in, regular);
    }
  }

  // The cone's edges, where its two branches meet: regula falsi on the
  // cone's margin between the samples either side.
  for (const SwivelConeEdge& edge : samples.cone_edges) {
    double x_in = edge.x_valid, x_out = edge.x_invalid;
    double m_in = swivel_cone_margin(c, x_in, edge.elbow);
    double m_out = swivel_cone_margin(c, x_out, edge.elbow);
    if (!(m_in >= 0.0) || !(m_out < 0.0)) continue;
    int side = 0;
    for (int it = 0; it < SWIVEL_REFINE_ITERATIONS &&
                     fabs(x_out - x_in) > 1e-13 * (1.0 + fabs(x_in));
         ++it) {
      const double x = (x_in * m_out - x_out * m_in) / (m_out - m_in);
      const double m = swivel_cone_margin(c, x, edge.elbow);
      if (!std::isfinite(m)) break;
      if (m >= 0.0) {
        if (side == 1) m_out *= anderson_bjorck(m, m_in);
        x_in = x;
        m_in = m;
        side = 1;
      } else {
        if (side == -1) m_in *= anderson_bjorck(m, m_out);
        x_out = x;
        m_out = m;
        side = -1;
      }
      if (m == 0.0) break;
    }
    // Just past the edge the clamped cone gives the arm at the edge itself,
    // where its two branches meet (cos(gamma) = 0).
    {
      double at_cos[kSwivelBranches], at_sin[kSwivelBranches];
      bool at_ok[kSwivelBranches];
      swivel_arms_cs(c, x_out, at_cos, at_sin, at_ok, 1u << edge.elbow);
      for (int cone = 0; cone < 2; ++cone) {
        const int branch = 2 * edge.elbow + cone;
        if (at_ok[branch])
          samples.spots.push_back(
              {x_out, at_cos[branch], at_sin[branch], branch});
      }
    }
    if (fabs(x_in - edge.x_valid) <= 1e-12 * (1.0 + fabs(x_in))) continue;
    const bool below = x_in > edge.x_valid;
    double at_cos[kSwivelBranches], at_sin[kSwivelBranches];
    bool at_ok[kSwivelBranches];
    swivel_arms_cs(c, x_in, at_cos, at_sin, at_ok, 1u << edge.elbow);
    unsigned int added = 0;
    for (int cone = 0; cone < 2; ++cone) {
      const int branch = 2 * edge.elbow + cone;
      if (!at_ok[branch]) continue;
      add_point(x_in, {at_cos[branch], at_sin[branch]}, branch, below, !below);
      added |= 1u << branch;
    }
    if (added) add_between_all(x_in, edge.x_valid, added);
  }

  for (const double x : {limits.lower[6], limits.upper[6]}) {
    double at_cos[kSwivelBranches], at_sin[kSwivelBranches];
    bool at_ok[kSwivelBranches];
    swivel_arms_cs(c, x, at_cos, at_sin, at_ok);
    for (int branch = 0; branch < kSwivelBranches; ++branch)
      if (at_ok[branch])
        samples.spots.push_back({x, at_cos[branch], at_sin[branch], branch});
  }

  for (int branch = 0; branch < kSwivelBranches; ++branch)
    merge_edge_points<kMaxPoints>(samples.branches[branch], points[branch],
                                  n_points[branch], q7_step);
}

// Three neighbouring samples of a branch, the middle one nearest theta and
// within the acceptance band, none on the other side of it: a near-tangent
// approach that may touch or cross theta between them.
struct SwivelTangent {
  double x[3], e[3];
  int branch;
};
constexpr unsigned int kSwivelMaxTangents = 32;
// Errors modulo pi either side of a half-turn jump bracketed as a root.
constexpr double kSwivelFlipTan = 2.0;

// Locates the arms at swivel theta from a sweep's samples, and writes up to
// N / 2 of them, each followed by its shoulder flip, to rows.
template <size_t N>
static unsigned int swivel_rows(const SwivelContext& c,
                                const SwivelSamples& samples,
                                const double theta,
                                array<array<double, 7>, N>& rows) {
  SwivelRootFinder finder(c, theta);
  const double theta_sin = sin(theta), theta_cos = cos(theta);

  // Every change of sign between neighbouring samples, whatever its size
  // short of a wrap: near an edge the swivel can turn by tens of degrees
  // per sample.  Errors as the finder measures them, phi - theta; (es, ec)
  // are sin and cos of theta - phi scaled alike by a positive factor, so
  // while ec > 0, t = es / ec orders them by size, and the sign of
  // es * ec1 - ec * es1 is that of the turn from one sample to the next.
  //
  // franka_swivel() orients the arm plane's normal by the elbow axis, so
  // where the two become perpendicular (near a straight elbow) the swivel
  // jumps by half a turn.  A root beside the jump shows as a change of sign
  // of the error modulo pi: bracket that too.
  SwivelTangent tangents[kSwivelMaxTangents];
  unsigned int n_tangents = 0;
  auto angle = [](const double es, const double ec) {
    return -nanogeofik_swivel_atan2(es, ec);
  };
  // Most samples bring none of these; a vectorized pass over a chunk of
  // samples flags those that may (a change of sign of es or ec from the
  // last sample, or the last sample within the band), and only those take
  // the tests below.
  constexpr size_t kChunk = 64;
  for (int branch = 0; branch < kSwivelBranches; ++branch) {
    const SwivelBranchSamples& b = samples.branches[branch];
    const size_t n = b.size();
    // es and ec from two samples before the chunk on; zero before the first.
    double es[kChunk + 2] = {}, ec[kChunk + 2] = {};
    for (size_t start = 0; start < n; start += kChunk) {
      const size_t len = n - start < kChunk ? n - start : kChunk;
      const double* phi_cos = b.phi_cos + start;
      const double* phi_sin = b.phi_sin + start;
      for (size_t k = 0; k < len; ++k) {
        es[k + 2] = theta_sin * phi_cos[k] - theta_cos * phi_sin[k];
        ec[k + 2] = theta_cos * phi_cos[k] + theta_sin * phi_sin[k];
      }
      unsigned char flagged[kChunk];
      const unsigned char* link = b.link + start;
      for (size_t k = 0; k < len; ++k) {
        const double e1 = es[k + 1], c1 = ec[k + 1];
        const double e = es[k + 2], cc = ec[k + 2];
        flagged[k] =
            link[k] & (((e < 0.0) != (e1 < 0.0)) | ((cc < 0.0) != (c1 < 0.0)) |
                       ((c1 > 0.0) & (fabs(e1) < TAN_ERR_THRESH * c1)));
      }
      for (size_t k = 0; k < len; ++k) {
        if (!flagged[k]) continue;
        const size_t i = start + k;
        const double es0 = es[k], ec0 = ec[k], es1 = es[k + 1], ec1 = ec[k + 1];
        const double e = es[k + 2], cc = ec[k + 2];
        // Neighbours of the current sample among the last two.
        const int run = i >= 1 && b.link[i - 1] ? 2 : 1;
        const bool crossed = (e < 0.0) != (es1 < 0.0);
        if (crossed && (e * ec1 - cc * es1 > 0.0) == (e >= 0.0)) {
          finder.bracketed(b.x[i - 1], angle(es1, ec1), b.x[i], angle(e, cc),
                           branch);
        } else if ((cc < 0.0) != (ec1 < 0.0)) {
          if ((e * cc < 0.0) != (es1 * ec1 < 0.0) &&
              fabs(e) < kSwivelFlipTan * fabs(cc) &&
              fabs(es1) < kSwivelFlipTan * fabs(ec1))
            finder.bracketed(b.x[i - 1], -atan(es1 / ec1), b.x[i],
                             -atan(e / cc), branch, PI);
        } else if (run == 2 && ec1 > 0.0 && fabs(es1) < TAN_ERR_THRESH * ec1 &&
                   cc > 0.0 && ec0 > 0.0 && (es0 < 0.0) == (es1 < 0.0) &&
                   n_tangents < kSwivelMaxTangents) {
          // Within the band and no farther from theta than either
          // neighbour: |t1| <= |t0| and |t1| <= |t| for t = es / ec, with
          // every ec positive.
          const double t0 = es0 / ec0, t1 = es1 / ec1, t = e / cc;
          if (fabs(t1) <= fabs(t0) && fabs(t1) <= fabs(t))
            tangents[n_tangents++] = {
                {b.x[i - 2], b.x[i - 1], b.x[i]},
                {angle(es0, ec0), angle(es1, ec1), angle(e, cc)},
                branch};
        }
      }
      // Carry the chunk's last two samples into the next.
      es[0] = es[len], ec[0] = ec[len];
      es[1] = es[len + 1], ec[1] = ec[len + 1];
    }
  }

  // The ends of runs of linked samples whose error falls towards them
  // within the band; see SwivelRootFinder::edge_extremum().
  for (const SwivelRunEnd& end : samples.run_ends) {
    const SwivelBranchSamples& b = samples.branches[end.branch];
    double es[3], ec[3];
    for (int k = 0; k < 3; ++k) {
      es[k] = theta_sin * b.phi_cos[end.i[k]] - theta_cos * b.phi_sin[end.i[k]];
      ec[k] = theta_cos * b.phi_cos[end.i[k]] + theta_sin * b.phi_sin[end.i[k]];
    }
    // Most ends are far from theta; rule those out before the angles.
    if (!(ec[0] > 0.0 && fabs(es[0]) < TAN_ERR_THRESH * ec[0]) ||
        (es[0] < 0.0) != (es[1] < 0.0))
      continue;
    double x[3], e[3];
    for (int k = 0; k < 3; ++k) {
      x[k] = b.x[end.i[k]];
      e[k] = angle(es[k], ec[k]);
    }
    if (!(fabs(e[0]) < ERR_THRESH) || (e[0] < 0.0) != (e[1] < 0.0) ||
        !(fabs(e[0]) < fabs(e[1])))
      continue;
    const double lo = std::min(x[0], x[1]), hi = std::max(x[0], x[1]);
    bool found = false;
    for (unsigned int k = 0; k < finder.count() && !found; ++k)
      found = finder[k].branch == end.branch && finder[k].q7 >= lo &&
              finder[k].q7 <= hi;
    if (!found) finder.edge_extremum(x, e, end.branch);
  }

  // Arms at the limits of joint 7 and at the cone's edges within the
  // acceptance band (add() makes the final call).
  for (const SwivelSpot& spot : samples.spots) {
    const double es = theta_sin * spot.phi_cos - theta_cos * spot.phi_sin;
    const double ec = theta_cos * spot.phi_cos + theta_sin * spot.phi_sin;
    if (ec > 0.0 && fabs(es) <= SWIVEL_EDGE_ACCEPT_TOL * ec)
      finder.bracketed(spot.x, 0.0, spot.x, 0.0, spot.branch);
  }

  // Near-tangent approaches: walk to the extremum, and bracket the roots if
  // it crosses theta.  Skip those beside a root already found.
  for (unsigned int k = 0; k < n_tangents; ++k) {
    const SwivelTangent& tangent = tangents[k];
    bool near_root = false;
    for (unsigned int i = 0; i < finder.count() && !near_root; ++i)
      near_root = finder[i].branch == tangent.branch &&
                  finder[i].q7 >= tangent.x[0] && finder[i].q7 <= tangent.x[2];
    if (near_root) continue;
    double x[3] = {tangent.x[0], tangent.x[1], tangent.x[2]};
    double e[3] = {tangent.e[0], tangent.e[1], tangent.e[2]};
    if (fabs(e[1]) <= SWIVEL_ROOT_TOL)
      finder.bracketed(x[1], e[1], x[1], e[1], tangent.branch);
    else
      finder.extremum(x, e, tangent.branch);
  }

  // Select up to N / 2 arms: those with a row within the limits first, then
  // elbow-up before elbow-down, then by q7.
  const unsigned int count = finder.count();
  unsigned int order[SWIVEL_MAX_CANDIDATES];
  bool feasible[SWIVEL_MAX_CANDIDATES];
  for (unsigned int i = 0; i < count; ++i) {
    order[i] = i;
    array<double, 7> limited = finder[i].q;
    check_limits(limited, 7, c.tuning);
    const array<double, 3> flipped = q_from_flipped_shoulder(
        array<double, 6>{finder[i].q[0], finder[i].q[1], finder[i].q[2],
                         finder[i].q[3], finder[i].q[4], finder[i].q[5]});
    array<double, 7> limited_flip = {flipped[0], flipped[1], flipped[2],
                                     limited[3], limited[4], limited[5],
                                     limited[6]};
    check_limits(limited_flip, 3, c.tuning);
    feasible[i] = false;
    for (const auto* row : {&limited, &limited_flip}) {
      bool all = true;
      for (double v : *row) all = all && !std::isnan(v);
      feasible[i] = feasible[i] || all;
    }
  }
  std::sort(order, order + count, [&](const unsigned a, const unsigned b) {
    if (feasible[a] != feasible[b]) return feasible[a];
    if (finder[a].branch >> 1 != finder[b].branch >> 1)
      return finder[a].branch >> 1 < finder[b].branch >> 1;
    if (finder[a].q7 != finder[b].q7) return finder[a].q7 < finder[b].q7;
    return finder[a].branch < finder[b].branch;
  });
  constexpr unsigned int kArms = N / 2;
  const unsigned int n_order = count < kArms ? count : kArms;
  // Return the kept arms elbow by elbow, in q7 order.
  std::sort(order, order + n_order, [&](const unsigned a, const unsigned b) {
    if (finder[a].branch >> 1 != finder[b].branch >> 1)
      return finder[a].branch >> 1 < finder[b].branch >> 1;
    if (finder[a].q7 != finder[b].q7) return finder[a].q7 < finder[b].q7;
    return finder[a].branch < finder[b].branch;
  });
  for (unsigned int k = 0; k < n_order; ++k) {
    const array<double, 7>& q = finder[order[k]].q;
    rows[2 * k] = q;
    const array<double, 3> flipped = q_from_flipped_shoulder(
        array<double, 6>{q[0], q[1], q[2], q[3], q[4], q[5]});
    rows[2 * k + 1] = {flipped[0], flipped[1], flipped[2], q[3],
                       q[4],       q[5],       q[6]};
  }
  for (unsigned int k = 2 * n_order; k < N; ++k)
    fill(rows[k].begin(), rows[k].end(), NAN);
  return 2 * n_order;
}

// Raw swivel rows for (r, ROE, theta): sweep, reduce and locate.
// Finds the ends of the runs of linked samples, which depend on the pose
// alone, once per sweep.  A run's first sample is the one after an unlinked
// one; its last, one followed by an unlinked one or by none.
static void swivel_run_ends(SwivelSamples& samples) {
  samples.run_ends.reserve(4 * kSwivelBranches);
  for (int branch = 0; branch < kSwivelBranches; ++branch) {
    const SwivelBranchSamples& b = samples.branches[branch];
    const unsigned int n = static_cast<unsigned int>(b.size());
    // link[i] is 0 at the first sample of each run, so a run starts at i and
    // ends at the sample before the next start, or at the last sample.
    unsigned int start = 0;
    for (unsigned int i = 1; i <= n; ++i) {
      if (i < n && b.link[i]) continue;
      // [start, i) is a run.
      if (i - start >= 3) {
        samples.run_ends.push_back({{start, start + 1, start + 2}, branch});
        samples.run_ends.push_back({{i - 1, i - 2, i - 3}, branch});
      }
      start = i;
    }
  }
}

// Sweeps the pose into samples.  False if it cannot be reached at any swivel.
static bool swivel_sample(const array<double, 3>& r,
                          const array<double, 9>& ROE,
                          const SolverTuning& tuning, SwivelContext& c,
                          SwivelSamples& samples) {
  samples.clear();
  if (!make_swivel_context(r, ROE, tuning, c)) return false;
  SwivelCollector collector(samples);
  run_swivel_sweep(c.geometry, tuning.n_points, tuning.n_fine_search, tuning,
                   collector);
  swivel_locate_edges(c, samples);
  swivel_run_ends(samples);
  return true;
}

// Samples reused across sweeps on a thread, so a direct solve allocates
// nothing once warm.
static SwivelSamples& swivel_scratch() {
  static thread_local SwivelSamples samples;
  return samples;
}

template <size_t N>
static unsigned int swivel_solve(const array<double, 3>& r,
                                 const array<double, 9>& ROE,
                                 const double theta,
                                 array<array<double, 7>, N>& rows,
                                 const SolverTuning& tuning) {
  SwivelSamples& samples = swivel_scratch();
  SwivelContext c;
  if (!swivel_sample(r, ROE, tuning, c, samples)) {
    for (auto& row : rows) fill(row.begin(), row.end(), NAN);
    return 0;
  }
  return swivel_rows(c, samples, theta, rows);
}

// Joint limits on raw rows, and the Jacobian variants' outputs from them.
template <size_t N>
static unsigned int swivel_finish(const unsigned int n,
                                  array<array<double, 7>, N>& rows,
                                  const SolverTuning& tuning) {
  for (unsigned int k = 0; k < n; ++k) check_limits(rows[k], 7, tuning);
  return n;
}

template <size_t N>
static unsigned int swivel_finish_J(const unsigned int n,
                                    const array<array<double, 7>, N>& rows,
                                    array<array<array<double, 6>, 7>, N>& Jsols,
                                    array<array<double, 7>, N>& qsols,
                                    const bool joint_angles,
                                    const Frame Jacobian_ee,
                                    const SolverTuning& tuning) {
  for (unsigned int k = 0; k < N; ++k) {
    if (k < n && k % 2 == 0) {
      Jsols[k] = J_from_q(rows[k], Jacobian_ee);
    } else if (k < n) {
      // The shoulder flip negates the joint-2 screw; see save_J_sol().
      Jsols[k] = Jsols[k - 1];
      for (double& v : Jsols[k][1]) v = -v;
    } else {
      for (auto& row : Jsols[k]) fill(row.begin(), row.end(), NAN);
    }
    qsols[k] = rows[k];
    if (k < n && joint_angles)
      check_limits(qsols[k], 7, tuning);
    else if (!joint_angles)
      fill(qsols[k].begin(), qsols[k].end(), NAN);
  }
  return n;
}

template <size_t N>
static unsigned int swivel_ik(const array<double, 3>& r,
                              const array<double, 9>& ROE, const double theta,
                              array<array<double, 7>, N>& qsols,
                              const SolverTuning& tuning) {
  if (!valid_ik_input(r, ROE, theta, tuning)) return reject_input(qsols);
  if (!swivel_tuning_ok(tuning)) {
    for (auto& solution : qsols) fill(solution.begin(), solution.end(), NAN);
    return 0;
  }
  return swivel_finish(swivel_solve(r, ROE, theta, qsols, tuning), qsols,
                       tuning);
}

NANOGEOFIK_TARGET_CLONES
unsigned int franka_ik_swivel(const array<double, 3>& r,
                              const array<double, 9>& ROE, const double theta,
                              array<array<double, 7>, 8>& qsols,
                              const SolverTuning& tuning) {
  return swivel_ik(r, ROE, theta, qsols, tuning);
}

NANOGEOFIK_TARGET_CLONES
unsigned int franka_ik_swivel(const array<double, 3>& r,
                              const array<double, 9>& ROE, const double theta,
                              array<array<double, 7>, 16>& qsols,
                              const SolverTuning& tuning) {
  return swivel_ik(r, ROE, theta, qsols, tuning);
}

double franka_swivel(const array<double, 7>& q) {
  // swivel angle for a configuration q using stereographic SEW parameterization
  // Only the elbow origin, wrist origin, and elbow axis enter SEW. Joint 7
  // rotates about the wrist origin and cannot change the angle.
  const JointTrig<6, true> trig(q);
  Eigen::Matrix3d rotation;
  rotation << trig.c[0], -trig.s[0], 0, trig.s[0], trig.c[0], 0, 0, 0, 1;
  Eigen::Vector3d position = Eigen::Vector3d::Zero();
  post_rotate_quarter_x_then_z(rotation, trig.c[1], trig.s[1], -1);
  position -= d3 * rotation.col(1);
  post_rotate_quarter_x_then_z(rotation, trig.c[2], trig.s[2], 1);
  position += a4 * rotation.col(0);
  const array<double, 3> r4 = {position[0], position[1], position[2]};
  const array<double, 3> s4 = {-rotation(0, 1), -rotation(1, 1),
                              -rotation(2, 1)};
  post_rotate_quarter_x_then_z(rotation, trig.c[3], trig.s[3], 1);
  position += -a5 * rotation.col(0) + d5 * rotation.col(1);
  post_rotate_quarter_x_then_z(rotation, trig.c[4], trig.s[4], -1);
  position += a7 * (trig.c[5] * rotation.col(0) + trig.s[5] * rotation.col(2));
  array<double, 3> r7 = {position[0], position[1], position[2]};
  double tmp = Norm(r7);
  if (tmp < SING_TOL) {
    NANOGEOFIK_LOG("ERROR: r7 is near zero");
    return NAN;
  }
  array<double, 3> u_O7S_O = {r7[0] / tmp, r7[1] / tmp, r7[2] / tmp};
  array<double, 3> n1_O = stereographic_n1(u_O7S_O);
  array<double, 3> n2_O;
  Cross_(r7, r4, n2_O);
  tmp = Dot(n2_O, s4);
  if (tmp < 0) n2_O = {-n2_O[0], -n2_O[1], -n2_O[2]};
  return signed_angle(n1_O, n2_O, u_O7S_O);
}

// ============================================================================
// Jacobian solvers
// ============================================================================

NANOGEOFIK_TARGET_CLONES
unsigned int franka_J_ik_q7(const array<double, 3>& r,
                            const array<double, 9>& ROE, const double q7,
                            array<array<array<double, 6>, 7>, 8>& Jsols,
                            array<array<double, 7>, 8>& qsols,
                            const Output output, const Frame Jacobian_ee,
                            const SolverTuning& tuning) {
  if (!valid_ik_input(r, ROE, q7, tuning)) return reject_input(Jsols, qsols);
  const bool joint_angles = (output == Output::JointsAndJacobian);
  if (!supported_jacobian_frame(Jacobian_ee))
    return reject_jacobian_frame(Jsols, qsols);
  const double q1_sing = tuning.q1_sing;
  const array<double, 3> i_E_O = {ROE[0], ROE[3], ROE[6]};
  const array<double, 3> j_E_O = {ROE[1], ROE[4], ROE[7]};
  const array<double, 3> k_E_O = {ROE[2], ROE[5], ROE[8]};
  array<double, 3> i_6_O;
  array<double, 3> s6;
  wrist_axes_from_q7(i_E_O, j_E_O, q7, i_6_O, s6);
  array<double, 3> r6 = {r[0] - dE * k_E_O[0] - a7 * i_6_O[0],
                         r[1] - dE * k_E_O[1] - a7 * i_6_O[1],
                         r[2] - d1 - dE * k_E_O[2] - a7 * i_6_O[2]};
  double l = Norm(r6);
  double tmp = (b1 * b1 - l * l - b2 * b2) / (-2 * l * b2);
  if (!clamp_trig_roundoff(tmp)) {
    NANOGEOFIK_LOG("ERROR: unable to assemble kinematic chain");
    for (int i = 0; i < 8; ++i) {
      fill(qsols[i].begin(), qsols[i].end(), NAN);
      for (auto& row : Jsols[i]) fill(row.begin(), row.end(), NAN);
    }
    return 0;
  }
  const double cos_actmp = tmp;
  const double sin_actmp = sqrt(std::max(0.0, 1.0 - cos_actmp * cos_actmp));
  array<double, 3> k_C_O = {-r6[0] / l, -r6[1] / l, -r6[2] / l};
  array<double, 3> i_C_O = Cross(k_C_O, s6);

  tmp = Norm(i_C_O);
  i_C_O = {i_C_O[0] / tmp, i_C_O[1] / tmp, i_C_O[2] / tmp};
  array<double, 3> j_C_O = Cross(k_C_O, i_C_O);
  double ry = s6[0] * j_C_O[0] + s6[1] * j_C_O[1] + s6[2] * j_C_O[2];
  double rz = s6[0] * k_C_O[0] + s6[1] * k_C_O[1] + s6[2] * k_C_O[2];
  array<array<double, 3>, 4> s5s;
  array<double, 4> inverse_s4_norms;
  double sa2, ca2;
  int n_alphs = 1;
  unsigned int n_sols = 0;
  if (d3 + d5 < l && l < Q7_ELBOW_WINDOW_TOP) n_alphs = 2;
  double v[3];
  for (int i = 0; i < n_alphs; i++) {
    // The elbow assembly is selected from the index; see franka_ik_q7().
    const double branch_sin_actmp = i == 0 ? sin_actmp : -sin_actmp;
    sa2 = sin_beta2 * cos_actmp + cos_beta2 * branch_sin_actmp;
    ca2 = cos_beta2 * cos_actmp - sin_beta2 * branch_sin_actmp;
    tmp = -rz * ca2 / (ry * sa2);
    if (!clamp_trig_roundoff(tmp)) continue;
    const double sin_gamma = tmp;
    const double cos_gamma = sqrt(std::max(0.0, 1.0 - sin_gamma * sin_gamma));
    v[0] = -sa2 * cos_gamma;
    v[1] = -sa2 * sin_gamma;
    v[2] = -ca2;
    s5s[n_sols] = {i_C_O[0] * v[0] + j_C_O[0] * v[1] + k_C_O[0] * v[2],
                   i_C_O[1] * v[0] + j_C_O[1] * v[1] + k_C_O[1] * v[2],
                   i_C_O[2] * v[0] + j_C_O[2] * v[1] + k_C_O[2] * v[2]};
    tmp = 2 * sa2 * cos_gamma;
    // The other cone solution: s5 with its i_C component negated.
    s5s[n_sols + 1] = {s5s[n_sols][0] + tmp * i_C_O[0],
                       s5s[n_sols][1] + tmp * i_C_O[1],
                       s5s[n_sols][2] + tmp * i_C_O[2]};
    inverse_s4_norms[n_sols] = inverse_s4_norms[n_sols + 1] =
        1.0 / (l * fabs(sa2));
    n_sols += 2;
  }
  array<double, 6> sol1;
  array<double, 3> sol2;
  array<double, 3> s4, r4, s3, s2, s5;
  for (unsigned int i = 0; i < n_sols; i++) {
    s5 = s5s[i];
    Cross_(s5, r6, s4);
    s4 = {s4[0] * inverse_s4_norms[i], s4[1] * inverse_s4_norms[i],
          s4[2] * inverse_s4_norms[i]};
    // r4 = r6 - d5 * s5 + a5 * Cross(s5, s4);
    Cross_(s5, s4, r4);
    r4 = {r6[0] - d5 * s5[0] + a5 * r4[0], r6[1] - d5 * s5[1] + a5 * r4[1],
          r6[2] - d5 * s5[2] + a5 * r4[2]};
    rotate_by_beta1_scaled(s4, r4, s3);
    tmp = s3[1] * s3[1] + s3[0] * s3[0];
    if (tmp > SHOULDER_SING_TOL * SHOULDER_SING_TOL) {
      s2 = shoulder_axis_from_s3(s3, tmp);
    } else {
      s2 = shoulder_axis_from_q1(q1_sing);
    }
    save_J_sol(s2, s3, s4, s5, s6, k_E_O, r4, r6, r, Jsols, i, Jacobian_ee);
    if (joint_angles) {
      sol1 = q_from_axes(s2, s3, s4, s5, s6, k_E_O);
      sol2 = q_from_flipped_shoulder(sol1);
      qsols[2 * i] = {sol1[0], sol1[1], sol1[2], sol1[3], sol1[4], sol1[5], q7};
      check_limits(qsols[2 * i], 7, tuning);
      qsols[2 * i + 1] = {sol2[0],         sol2[1],         sol2[2],
                          qsols[2 * i][3], qsols[2 * i][4], qsols[2 * i][5],
                          qsols[2 * i][6]};
      check_limits(qsols[2 * i + 1], 3, tuning);
    }
  }
  for (int i = 2 * n_sols; i < 8; ++i) {
    for (auto& row : Jsols[i]) fill(row.begin(), row.end(), NAN);
  }
  for (int i = joint_angles ? 2 * n_sols : 0; i < 8; i++)
    fill(qsols[i].begin(), qsols[i].end(), NAN);
  return 2 * n_sols;
}

NANOGEOFIK_TARGET_CLONES
unsigned int franka_J_ik_q4(const array<double, 3>& r,
                            const array<double, 9>& ROE, const double q4,
                            array<array<array<double, 6>, 7>, 8>& Jsols,
                            array<array<double, 7>, 8>& qsols,
                            const Output output, const Frame Jacobian_ee,
                            const SolverTuning& tuning) {
  if (!valid_ik_input(r, ROE, q4, tuning)) return reject_input(Jsols, qsols);
  const bool joint_angles = (output == Output::JointsAndJacobian);
  if (!supported_jacobian_frame(Jacobian_ee))
    return reject_jacobian_frame(Jsols, qsols);
  const double q1_sing = tuning.q1_sing;
  array<double, 3> r_ES_O = {r[0], r[1], r[2] - d1};
  array<double, 3> tmp_v = {r_ES_O[1] * ROE[8] - r_ES_O[2] * ROE[5],
                            r_ES_O[2] * ROE[2] - r_ES_O[0] * ROE[8],
                            r_ES_O[0] * ROE[5] - r_ES_O[1] * ROE[2]};
  if (tmp_v[0] * tmp_v[0] + tmp_v[1] * tmp_v[1] + tmp_v[2] * tmp_v[2] <
      SING_TOL * SING_TOL)
    return type2_locked_J(r, ROE, 3, q4, Jsols, qsols, joint_angles,
                          Jacobian_ee, tuning);
  array<double, 3> r_O7S_O = {r_ES_O[0] - dE * ROE[2], r_ES_O[1] - dE * ROE[5],
                              r_ES_O[2] - dE * ROE[8]};
  array<double, 3> r_O7S_E = {
      ROE[0] * r_O7S_O[0] + ROE[3] * r_O7S_O[1] + ROE[6] * r_O7S_O[2],
      ROE[1] * r_O7S_O[0] + ROE[4] * r_O7S_O[1] + ROE[7] * r_O7S_O[2],
      ROE[2] * r_O7S_O[0] + ROE[5] * r_O7S_O[1] + ROE[8] * r_O7S_O[2]};
  const double alpha = q4 + beta1 + beta2 - PI;
  const double sin_alpha = sin(alpha);
  const double cos_alpha = cos(alpha);
  double lo2 = b1 * b1 + b2 * b2 - 2 * b1 * b2 * cos_alpha;
  double lp2 = lo2 - r_O7S_E[2] * r_O7S_E[2];
  if (lp2 < 0) {
    if (-lp2 <= TRIG_DOMAIN_TOL * lo2)
      lp2 = 0;
    else {
      NANOGEOFIK_LOG("ERROR: unable to assemble kinematic chain");
      for (int i = 0; i < 8; ++i) {
        fill(qsols[i].begin(), qsols[i].end(), NAN);
        for (auto& row : Jsols[i]) fill(row.begin(), row.end(), NAN);
      }
      return 0;
    }
  }
  double sin_gamma_offset = b1 * sin_alpha / sqrt(lo2);
  if (!clamp_trig_roundoff(sin_gamma_offset)) {
    for (unsigned int i = 0; i < qsols.size(); ++i) {
      fill(qsols[i].begin(), qsols[i].end(), NAN);
      for (auto& row : Jsols[i]) fill(row.begin(), row.end(), NAN);
    }
    return 0;
  }
  const double cos_gamma_offset =
      sqrt(std::max(0.0, 1.0 - sin_gamma_offset * sin_gamma_offset));
  const double cg2 =
      cos_beta2 * cos_gamma_offset - sin_beta2 * sin_gamma_offset;
  const double sg2 =
      sin_beta2 * cos_gamma_offset + cos_beta2 * sin_gamma_offset;
  const double Lp2 = r_O7S_E[0] * r_O7S_E[0] + r_O7S_E[1] * r_O7S_E[1];
  const double sqrt_Lp2 = sqrt(Lp2);
  const double phi = nanogeofik_atan::atan2(-r_O7S_E[1], -r_O7S_E[0]);
  double tmp = (Lp2 + a7 * a7 - lp2) / (2 * sqrt_Lp2 * a7);
  if (!clamp_trig_roundoff(tmp)) {
    {
      NANOGEOFIK_LOG("ERROR: unable to assemble kinematic chain");
      for (int i = 0; i < 8; ++i) {
        fill(qsols[i].begin(), qsols[i].end(), NAN);
        for (auto& row : Jsols[i]) fill(row.begin(), row.end(), NAN);
      }
      return 0;
    }
  }
  const double psi = acos(tmp);
  const double sin_psi = sqrt(std::max(0.0, 1.0 - tmp * tmp));
  const double cos_phi = -r_O7S_E[0] / sqrt_Lp2;
  const double sin_phi = -r_O7S_E[1] / sqrt_Lp2;
  const double wrist_cosines[2] = {sin_phi * tmp + cos_phi * sin_psi,
                                   sin_phi * tmp - cos_phi * sin_psi};
  const double wrist_sines[2] = {-(cos_phi * tmp - sin_phi * sin_psi),
                                 -(cos_phi * tmp + sin_phi * sin_psi)};
  double ry, rz;
  double q7s[2] = {-phi - psi - 3 * PI / 4, -phi + psi - 3 * PI / 4};
  size_t ind = 0;
  array<double, 3> s2, s3, s4, s5, s6, r4, r6, i_C_O, j_C_O, k_C_O;
  array<double, 3> s7 = {ROE[2], ROE[5], ROE[8]};
  array<double, 6> sol1;
  array<double, 3> sol2;
  for (unsigned int q7_index = 0; q7_index < 2; ++q7_index) {
    const double q7 = q7s[q7_index];
    const double wrist_cos = wrist_cosines[q7_index];
    const double wrist_sin = wrist_sines[q7_index];
    tmp_v = {wrist_cos, wrist_sin, 0};
    s6 = {ROE[0] * tmp_v[0] + ROE[1] * tmp_v[1],
          ROE[3] * tmp_v[0] + ROE[4] * tmp_v[1],
          ROE[6] * tmp_v[0] + ROE[7] * tmp_v[1]};
    tmp_v = {-a7 * wrist_sin, a7 * wrist_cos, 0};
    r6 = {ROE[0] * tmp_v[0] + ROE[1] * tmp_v[1],
          ROE[3] * tmp_v[0] + ROE[4] * tmp_v[1],
          ROE[6] * tmp_v[0] + ROE[7] * tmp_v[1]};
    r6 = {r6[0] + r_O7S_O[0], r6[1] + r_O7S_O[1], r6[2] + r_O7S_O[2]};
    const double r6_norm = Norm(r6);
    k_C_O = {-r6[0] / r6_norm, -r6[1] / r6_norm, -r6[2] / r6_norm};
    Cross_(k_C_O, s6, i_C_O);
    tmp = Norm(i_C_O);
    i_C_O = {i_C_O[0] / tmp, i_C_O[1] / tmp, i_C_O[2] / tmp};
    Cross_(k_C_O, i_C_O, j_C_O);
    ry = s6[0] * j_C_O[0] + s6[1] * j_C_O[1] + s6[2] * j_C_O[2];
    rz = s6[0] * k_C_O[0] + s6[1] * k_C_O[1] + s6[2] * k_C_O[2];
    tmp = -rz * cg2 / (ry * sg2);
    if (!clamp_trig_roundoff(tmp)) continue;
    const double sin_gamma = tmp;
    const double cos_gamma = sqrt(std::max(0.0, 1.0 - sin_gamma * sin_gamma));
    for (int gamma_branch = 0; gamma_branch < 2; ++gamma_branch) {
      tmp_v = {(gamma_branch == 0 ? -sg2 : sg2) * cos_gamma, -sg2 * sin_gamma,
               -cg2};
      s5 = {i_C_O[0] * tmp_v[0] + j_C_O[0] * tmp_v[1] + k_C_O[0] * tmp_v[2],
            i_C_O[1] * tmp_v[0] + j_C_O[1] * tmp_v[1] + k_C_O[1] * tmp_v[2],
            i_C_O[2] * tmp_v[0] + j_C_O[2] * tmp_v[1] + k_C_O[2] * tmp_v[2]};
      Cross_(s5, r6, s4);
      const double inverse_s4_norm = 1.0 / (r6_norm * sg2);
      s4 = {s4[0] * inverse_s4_norm, s4[1] * inverse_s4_norm,
            s4[2] * inverse_s4_norm};
      Cross_(s5, s4, r4);
      r4 = {r6[0] - d5 * s5[0] + a5 * r4[0], r6[1] - d5 * s5[1] + a5 * r4[1],
            r6[2] - d5 * s5[2] + a5 * r4[2]};
      rotate_by_beta1_scaled(s4, r4, s3);
      tmp = s3[1] * s3[1] + s3[0] * s3[0];
      if (tmp > SHOULDER_SING_TOL * SHOULDER_SING_TOL)
        s2 = shoulder_axis_from_s3(s3, tmp);
      else
        s2 = shoulder_axis_from_q1(q1_sing);
      save_J_sol(s2, s3, s4, s5, s6, s7, r4, r6, r, Jsols, ind, Jacobian_ee);
      if (joint_angles) {
        sol1 = q_from_axes_with_q4(s2, s3, s4, s5, s6, s7, q4);
        sol2 = q_from_flipped_shoulder(sol1);
        qsols[2 * ind] = {sol1[0], sol1[1], sol1[2], sol1[3],
                          sol1[4], sol1[5], q7};
        check_limits(qsols[2 * ind], 7, tuning);
        qsols[2 * ind + 1] = {sol2[0],           sol2[1],
                              sol2[2],           qsols[2 * ind][3],
                              qsols[2 * ind][4], qsols[2 * ind][5],
                              qsols[2 * ind][6]};
        check_limits(qsols[2 * ind + 1], 3, tuning);
      }
      ind++;
    }
  }
  for (int i = 2 * ind; i < 8; ++i) {
    for (auto& row : Jsols[i]) fill(row.begin(), row.end(), NAN);
  }
  for (int i = joint_angles ? 2 * ind : 0; i < 8; i++)
    fill(qsols[i].begin(), qsols[i].end(), NAN);
  return 2 * ind;
}

NANOGEOFIK_TARGET_CLONES
unsigned int franka_J_ik_q6(const array<double, 3>& r,
                            const array<double, 9>& ROE_in, const double q6,
                            array<array<array<double, 6>, 7>, 8>& Jsols,
                            array<array<double, 7>, 8>& qsols,
                            const Output output, const Frame Jacobian_ee,
                            const SolverTuning& tuning) {
  if (!valid_ik_input(r, ROE_in, q6, tuning)) return reject_input(Jsols, qsols);
  const bool joint_angles = (output == Output::JointsAndJacobian);
  if (!supported_jacobian_frame(Jacobian_ee))
    return reject_jacobian_frame(Jsols, qsols);
  const double q1_sing = tuning.q1_sing;
  array<double, 3> r_ES_O = {r[0], r[1], r[2] - d1};
  array<double, 3> tmp_v = {r_ES_O[1] * ROE_in[8] - r_ES_O[2] * ROE_in[5],
                            r_ES_O[2] * ROE_in[2] - r_ES_O[0] * ROE_in[8],
                            r_ES_O[0] * ROE_in[5] - r_ES_O[1] * ROE_in[2]};
  if (tmp_v[0] * tmp_v[0] + tmp_v[1] * tmp_v[1] + tmp_v[2] * tmp_v[2] <
      SING_TOL * SING_TOL)
    return type2_locked_J(r, ROE_in, 5, q6, Jsols, qsols, joint_angles,
                          Jacobian_ee, tuning);
  // See orthonormalized_rotation(). (The type-2 path repairs its own.)
  array<double, 9> ROE_repaired;
  const array<double, 9>& ROE = orthonormalized_rotation(ROE_in, ROE_repaired);
  const double sg1 = sin(q6);  // sin(pi-q6)
  const double cos_q6 = cos(q6);
  // Near parallel, polish the arms (see q6_near_parallel()) and take the
  // Jacobians of the polished arms.
  if (fabs(sg1) < Q6_STOP_BAND) {
    array<array<double, 7>, 8> rows;
    const unsigned int n =
        q6_near_parallel(r_ES_O, ROE, q6, sg1, cos_q6, rows, tuning);
    for (unsigned int k = 0; k < 8; ++k) {
      if (k < n && k % 2 == 0) {
        Jsols[k] = J_from_q(rows[k], Jacobian_ee);
      } else if (k < n) {
        // The shoulder flip negates the joint-2 screw; see save_J_sol().
        Jsols[k] = Jsols[k - 1];
        for (double& v : Jsols[k][1]) v = -v;
      } else {
        for (auto& row : Jsols[k]) fill(row.begin(), row.end(), NAN);
      }
      qsols[k] = rows[k];
      if (k < n && joint_angles)
        check_limits(qsols[k], 7, tuning);
      else if (!joint_angles)
        fill(qsols[k].begin(), qsols[k].end(), NAN);
    }
    return n;
  }
  // Not wrist-parallel: the closed form.
  array<double, 3> s7 = {ROE[2], ROE[5], ROE[8]};
  const double cg1 = -cos_q6;  // cos(pi-q6)
  array<double, 3> r_O7S_O = {r_ES_O[0] - dE * ROE[2], r_ES_O[1] - dE * ROE[5],
                              r_ES_O[2] - dE * ROE[8]};
  array<double, 3> r_PS_O = {r_O7S_O[0] + (a7 * cg1 / sg1) * s7[0],
                             r_O7S_O[1] + (a7 * cg1 / sg1) * s7[1],
                             r_O7S_O[2] + (a7 * cg1 / sg1) * s7[2]};
  double lP = Norm(r_PS_O);
  double lC = a7 / sg1;
  double Cx = -(ROE[0] * r_PS_O[0] + ROE[3] * r_PS_O[1] + ROE[6] * r_PS_O[2]);
  double Cy = -(ROE[1] * r_PS_O[0] + ROE[4] * r_PS_O[1] + ROE[7] * r_PS_O[2]);
  double Cz = -(ROE[2] * r_PS_O[0] + ROE[5] * r_PS_O[1] + ROE[8] * r_PS_O[2]);
  double c = sqrt(a5 * a5 + (lC + d5) * (lC + d5));
  double tmp = (-b1 * b1 + lP * lP + c * c) / (2 * lP * c);
  // Round-off only: a looser clamp assembled poses micrometres out of reach
  // into rows that miss them by as much.
  if (!clamp_trig_roundoff(tmp)) {
    {
      NANOGEOFIK_LOG("ERROR: unable to assemble kinematic chain");
      for (int i = 0; i < 8; ++i) {
        fill(qsols[i].begin(), qsols[i].end(), NAN);
        for (auto& row : Jsols[i]) fill(row.begin(), row.end(), NAN);
      }
      return 0;
    }
  }
  // Same Heron-stable triangle and gamma2 composition as franka_ik_q6:
  // every factor is a difference of like-sized lengths, so precision
  // survives the near-degenerate triangles of the wrist-near-parallel band.
  const double lP_minus_c = lP - c;
  const double lP_plus_c = lP + c;
  const double sin_tau =
      sqrt(std::max(0.0, (b1 - lP_minus_c) * (b1 + lP_minus_c) *
                             (lP_plus_c - b1) * (lP_plus_c + b1))) /
      (2 * lP * c);
  unsigned int n_gamma_sols = 1;
  if ((d3 + d5 + lC < lP) && (lP < b1 + c)) n_gamma_sols = 2;
  const double base_numerator = d5 + lC;
  double cos_gamma2s[2] = {(base_numerator * tmp - a5 * sin_tau) / c,
                           (base_numerator * tmp + a5 * sin_tau) / c};
  double sin_gamma2s[2] = {(sin_tau * base_numerator + tmp * a5) / c,
                           (sin_tau * base_numerator - tmp * a5) / c};
  const double cone_denominator = fabs(sg1) * sqrt(Cx * Cx + Cy * Cy);
  const double u2_x = Cx * sg1;
  const double u2_y = Cy * sg1;
  const double u2 = nanogeofik_atan::atan2(u2_x, u2_y);
  const double sin_u2 = u2_x / cone_denominator;
  const double cos_u2 = u2_y / cone_denominator;
  array<array<double, 3>, 4> s5s;
  array<double, 4> inverse_s4_norms;
  double q7s[4];
  double d, u1;
  unsigned int n_sols = 0;
  for (unsigned int i = 0; i < n_gamma_sols; i++) {
    d = lP * cos_gamma2s[i];
    tmp = (d + Cz * cg1) / cone_denominator;
    if (tmp > 1) {
      if ((tmp - 1) * (tmp - 1) < TRIG_DOMAIN_TOL * TRIG_DOMAIN_TOL)
        tmp = 1;
      else
        continue;
    } else if (tmp < -1) {
      if ((tmp + 1) * (tmp + 1) < TRIG_DOMAIN_TOL * TRIG_DOMAIN_TOL)
        tmp = -1;
      else
        continue;
    }
    u1 = asin(tmp);
    const double sin_u1 = tmp;
    const double cos_u1 = sqrt(std::max(0.0, 1.0 - sin_u1 * sin_u1));
    q7s[n_sols] = 5 * PI / 4 - u1 + u2;
    tmp_v = {-sg1 * (cos_u1 * cos_u2 + sin_u1 * sin_u2),
             -sg1 * (sin_u1 * cos_u2 - cos_u1 * sin_u2), cg1};
    column_1s_times_vec(ROE, tmp_v, s5s[n_sols]);
    const double inverse_s4_norm = 1.0 / (lP * fabs(sin_gamma2s[i]));
    inverse_s4_norms[n_sols] = inverse_s4_norm;
    n_sols++;
    q7s[n_sols] = PI / 4 + u1 + u2;
    tmp_v = {sg1 * (cos_u1 * cos_u2 - sin_u1 * sin_u2),
             -sg1 * (sin_u1 * cos_u2 + cos_u1 * sin_u2), cg1};
    column_1s_times_vec(ROE, tmp_v, s5s[n_sols]);
    inverse_s4_norms[n_sols] = inverse_s4_norm;
    n_sols++;
  }
  array<double, 3> s2, s3, s4, s6, r4, r6;
  array<double, 6> sol1;
  array<double, 3> sol2;
  unsigned int assembled_sols = 0;
  for (unsigned int i = 0; i < n_sols; i++) {
    r6 = {r_PS_O[0] - lC * s5s[i][0], r_PS_O[1] - lC * s5s[i][1],
          r_PS_O[2] - lC * s5s[i][2]};
    tmp_v = {r_O7S_O[0] - r6[0], r_O7S_O[1] - r6[1], r_O7S_O[2] - r6[2]};
    Cross_(s7, tmp_v, s6);
    s6 = {s6[0] * inv_a7, s6[1] * inv_a7, s6[2] * inv_a7};
    Cross_(s5s[i], r6, s4);
    s4 = {s4[0] * inverse_s4_norms[i], s4[1] * inverse_s4_norms[i],
          s4[2] * inverse_s4_norms[i]};
    Cross_(s5s[i], s4, tmp_v);
    r4 = {r6[0] - d5 * s5s[i][0] + a5 * tmp_v[0],
          r6[1] - d5 * s5s[i][1] + a5 * tmp_v[1],
          r6[2] - d5 * s5s[i][2] + a5 * tmp_v[2]};
    tmp = Norm(r4);
    // See the joint-angle solver above: reject algebraic roots that cannot
    // assemble the fixed-length upper-arm link.
    if (fabs(tmp - b1) > SING_TOL) continue;
    rotate_by_sin_cos(s4, sin_beta1, cos_beta1, r4, s3);
    s3 = {s3[0] / tmp, s3[1] / tmp, s3[2] / tmp};
    tmp = s3[1] * s3[1] + s3[0] * s3[0];
    if (tmp > SHOULDER_SING_TOL * SHOULDER_SING_TOL)
      s2 = shoulder_axis_from_s3(s3, tmp);
    else
      s2 = shoulder_axis_from_q1(q1_sing);
    save_J_sol(s2, s3, s4, s5s[i], s6, s7, r4, r6, r, Jsols, assembled_sols,
               Jacobian_ee);
    if (joint_angles) {
      sol1 = q_from_axes_with_q6(s2, s3, s4, s5s[i], s6, q6);
      sol2 = q_from_flipped_shoulder(sol1);
      qsols[2 * assembled_sols] = {sol1[0], sol1[1], sol1[2], sol1[3],
                                   sol1[4], sol1[5], q7s[i]};
      check_limits(qsols[2 * assembled_sols], 7, tuning);
      qsols[2 * assembled_sols + 1] = {sol2[0],
                                       sol2[1],
                                       sol2[2],
                                       qsols[2 * assembled_sols][3],
                                       qsols[2 * assembled_sols][4],
                                       qsols[2 * assembled_sols][5],
                                       qsols[2 * assembled_sols][6]};
      check_limits(qsols[2 * assembled_sols + 1], 3, tuning);
    }
    assembled_sols++;
  }
  for (int i = 2 * assembled_sols; i < 8; ++i) {
    for (auto& row : Jsols[i]) fill(row.begin(), row.end(), NAN);
  }
  for (int i = joint_angles ? 2 * assembled_sols : 0; i < 8; i++)
    fill(qsols[i].begin(), qsols[i].end(), NAN);
  return 2 * assembled_sols;
}

NANOGEOFIK_TARGET_CLONES
unsigned int franka_J_ik_q5(const array<double, 3>& r,
                            const array<double, 9>& ROE_in, const double q5,
                            array<array<array<double, 6>, 7>, 8>& Jsols,
                            array<array<double, 7>, 8>& qsols,
                            const Output output, const Frame Jacobian_ee,
                            const SolverTuning& tuning) {
  if (!valid_ik_input(r, ROE_in, q5, tuning)) return reject_input(Jsols, qsols);
  const bool joint_angles = (output == Output::JointsAndJacobian);
  if (!supported_jacobian_frame(Jacobian_ee))
    return reject_jacobian_frame(Jsols, qsols);
  const double q1_sing = tuning.q1_sing;
  // Closed-form analytical IK with q5 as free variable via quartic reduction.
  // Same geometry and conventions as franka_ik_q5(); Jacobians are saved as
  // a byproduct of the screw axes, like in the other J solvers.
  for (auto& J : Jsols)
    for (auto& row : J) fill(row.begin(), row.end(), NAN);
  for (auto& solution : qsols) fill(solution.begin(), solution.end(), NAN);
  const array<double, 3> k_in = {ROE_in[2], ROE_in[5], ROE_in[8]};
  const array<double, 3> r_ES_O = {r[0], r[1], r[2] - d1};
  // Type-2 singularity: delegate to the q7 solver (see franka_ik_q5()).
  array<double, 3> tmp_v = {r_ES_O[1] * k_in[2] - r_ES_O[2] * k_in[1],
                            r_ES_O[2] * k_in[0] - r_ES_O[0] * k_in[2],
                            r_ES_O[0] * k_in[1] - r_ES_O[1] * k_in[0]};
  if (tmp_v[0] * tmp_v[0] + tmp_v[1] * tmp_v[1] + tmp_v[2] * tmp_v[2] <
      SING_TOL * SING_TOL)
    return type2_locked_J(r, ROE_in, 4, q5, Jsols, qsols, joint_angles,
                          Jacobian_ee, tuning);
  // See orthonormalized_rotation(). (The type-2 path repairs its own.)
  array<double, 9> ROE_repaired;
  const array<double, 9>& ROE = orthonormalized_rotation(ROE_in, ROE_repaired);
  const array<double, 3> k_E_O = {ROE[2], ROE[5], ROE[8]};
  const array<double, 3> i_E_O = {ROE[0], ROE[3], ROE[6]};
  const array<double, 3> j_E_O = {ROE[1], ROE[4], ROE[7]};
  const array<double, 3> r_O7S_O = {r_ES_O[0] - dE * k_E_O[0],
                                    r_ES_O[1] - dE * k_E_O[1],
                                    r_ES_O[2] - dE * k_E_O[2]};
  Q5Root roots[Q5_MAX_ROOTS];
  double sin_q5, cos_q5;
  nanogeofik_sincos::sincos(q5, sin_q5, cos_q5);
  const unsigned int n_roots =
      find_q5_roots(i_E_O, j_E_O, r_O7S_O, sin_q5, roots, tuning);
  array<double, 3> s2, s3, s4, s5, s6, r4, r6;
  array<array<double, 7>, 8> accepted;
  // The root behind each accepted pair, and whether its joint angles are in
  // accepted yet (JacobianOnly fills them only when needed).
  unsigned int accepted_root[4];
  bool has_joints[4] = {false, false, false, false};
  unsigned int n_accepted = 0;
  const auto recover_joints = [&](const unsigned int root_index,
                                  const unsigned int row) {
    const array<double, 6> sol1 =
        q_from_axes_with_q5(s2, s3, s4, s5, s6, k_E_O, q5);
    const array<double, 3> sol2 = q_from_flipped_shoulder(sol1);
    const double q7 = PI / 4.0 - roots[root_index].delta;
    accepted[row] = {sol1[0], sol1[1], sol1[2], sol1[3], sol1[4], sol1[5], q7};
    accepted[row + 1] = {sol2[0],          sol2[1],          sol2[2],
                         accepted[row][3], accepted[row][4], accepted[row][5],
                         accepted[row][6]};
  };
  // Each root fills two of the eight solution rows; see franka_ik_q5().
  for (unsigned int i = 0; i < n_roots && n_accepted + 2 <= 8; ++i) {
    // Duplicates (see q5_is_duplicate_arm()) share q7, so JacobianOnly
    // recovers joint angles only when an accepted arm's q7 is that close;
    // the margin keeps this a superset of the check on the angles.
    bool maybe_duplicate = false;
    for (unsigned int k = 0; k < n_accepted / 2 && !maybe_duplicate; ++k)
      maybe_duplicate =
          fabs(q5_wrap_two_pi(roots[i].delta - roots[accepted_root[k]].delta)) <=
          2.0 * Q5_SOLUTION_DUP_TOL;
    if (maybe_duplicate && !joint_angles) {
      // Bring every accepted arm's joint angles up to date first; assembly
      // is deterministic, so these are the values franka_ik_q5() compares.
      for (unsigned int k = 0; k < n_accepted / 2; ++k) {
        if (has_joints[k]) continue;
        assemble_q5_arm(roots[accepted_root[k]], i_E_O, j_E_O, r_O7S_O, cos_q5,
                        q1_sing, s2, s3, s4, s5, s6, r4, r6);
        recover_joints(accepted_root[k], 2 * k);
        has_joints[k] = true;
      }
    }
    if (!assemble_q5_arm(roots[i], i_E_O, j_E_O, r_O7S_O, cos_q5, q1_sing, s2,
                         s3, s4, s5, s6, r4, r6))
      continue;
    if (fabs(q5_wrap_two_pi(signed_angle(s4, s6, s5) - q5)) >
        Q5_LOCK_VERIFY_TOL)
      continue;
    const bool need_joints = joint_angles || maybe_duplicate;
    if (need_joints) {
      recover_joints(i, n_accepted);
      if (maybe_duplicate && q5_is_duplicate_arm(accepted, n_accepted))
        continue;
    }
    save_J_sol(s2, s3, s4, s5, s6, k_E_O, r4, r6, r, Jsols, n_accepted / 2,
               Jacobian_ee);
    accepted_root[n_accepted / 2] = i;
    has_joints[n_accepted / 2] = need_joints;
    n_accepted += 2;
  }
  if (joint_angles) {
    for (unsigned int k = 0; k < n_accepted; ++k) {
      qsols[k] = accepted[k];
      check_limits(qsols[k], 7, tuning);
    }
  }
  return n_accepted;
}

// ============================================================================
// Swivel angle (Jacobian)
// ============================================================================

template <size_t N>
static unsigned int swivel_J_ik(const array<double, 3>& r,
                                const array<double, 9>& ROE, const double theta,
                                array<array<array<double, 6>, 7>, N>& Jsols,
                                array<array<double, 7>, N>& qsols,
                                const Output output, const Frame Jacobian_ee,
                                const SolverTuning& tuning) {
  if (!valid_ik_input(r, ROE, theta, tuning)) return reject_input(Jsols, qsols);
  if (!supported_jacobian_frame(Jacobian_ee))
    return reject_jacobian_frame(Jsols, qsols);
  array<array<double, 7>, N> rows;
  unsigned int n = 0;
  if (swivel_tuning_ok(tuning)) {
    n = swivel_solve(r, ROE, theta, rows, tuning);
  } else {
    for (auto& row : rows) fill(row.begin(), row.end(), NAN);
  }
  return swivel_finish_J(n, rows, Jsols, qsols,
                         output == Output::JointsAndJacobian, Jacobian_ee,
                         tuning);
}

NANOGEOFIK_TARGET_CLONES
unsigned int franka_J_ik_swivel(const array<double, 3>& r,
                                const array<double, 9>& ROE, const double theta,
                                array<array<array<double, 6>, 7>, 8>& Jsols,
                                array<array<double, 7>, 8>& qsols,
                                const Output output, const Frame Jacobian_ee,
                                const SolverTuning& tuning) {
  return swivel_J_ik(r, ROE, theta, Jsols, qsols, output, Jacobian_ee, tuning);
}

NANOGEOFIK_TARGET_CLONES
unsigned int franka_J_ik_swivel(const array<double, 3>& r,
                                const array<double, 9>& ROE, const double theta,
                                array<array<array<double, 6>, 7>, 16>& Jsols,
                                array<array<double, 7>, 16>& qsols,
                                const Output output, const Frame Jacobian_ee,
                                const SolverTuning& tuning) {
  return swivel_J_ik(r, ROE, theta, Jsols, qsols, output, Jacobian_ee, tuning);
}

// ---------------------------------------------------------------------------
// Swivel plans
// ---------------------------------------------------------------------------
// A plan keeps a sweep's samples; each solve scans them against its theta.
struct SwivelPlan::Impl {
  bool reachable = false;
  SwivelContext context;
  SwivelSamples samples;
  // The caller's custom limits, copied: context.tuning points here, so the
  // plan does not depend on the caller's object outliving it.
  JointLimits custom_limits;
};

SwivelPlan franka_plan_swivel(const array<double, 3>& r,
                              const array<double, 9>& ROE,
                              const SolverTuning& tuning) {
  auto impl = std::make_shared<SwivelPlan::Impl>();
  SolverTuning kept = tuning;
  if (kept.limit_preset == LimitPreset::Custom && kept.custom_limits) {
    impl->custom_limits = *kept.custom_limits;
    kept.custom_limits = &impl->custom_limits;
  } else {
    kept.custom_limits = nullptr;
  }
  if (!valid_ik_input(r, ROE, 0.0, tuning)) {
    NANOGEOFIK_LOG("ERROR: invalid input");
  } else if (swivel_tuning_ok(kept)) {
    // Sampled into the thread's buffer, then copied at its final size: one
    // allocation per array rather than one per doubling.
    SwivelSamples& samples = swivel_scratch();
    impl->reachable = swivel_sample(r, ROE, kept, impl->context, samples);
    if (impl->reachable) impl->samples = samples;
  }
  return SwivelPlan(std::move(impl));
}

template <size_t N>
static unsigned int swivel_solve_planned(const SwivelPlan& plan,
                                         const double theta,
                                         array<array<double, 7>, N>& rows) {
  const SwivelPlan::Impl* p = plan.impl();
  if (!p || !p->reachable) {
    for (auto& row : rows) fill(row.begin(), row.end(), NAN);
    return 0;
  }
  return swivel_rows(p->context, p->samples, theta, rows);
}

static bool valid_swivel_parameter(const double theta) {
  return fabs(theta) <= MAX_REDUNDANCY_PARAMETER;
}

template <size_t N>
static unsigned int swivel_ik_planned(const SwivelPlan& plan,
                                      const double theta,
                                      array<array<double, 7>, N>& qsols) {
  if (!valid_swivel_parameter(theta)) return reject_input(qsols);
  const unsigned int n = swivel_solve_planned(plan, theta, qsols);
  return plan.impl() ? swivel_finish(n, qsols, plan.impl()->context.tuning)
                     : n;
}

unsigned int franka_ik_swivel(const SwivelPlan& plan, const double theta,
                              array<array<double, 7>, 8>& qsols) {
  return swivel_ik_planned(plan, theta, qsols);
}

unsigned int franka_ik_swivel(const SwivelPlan& plan, const double theta,
                              array<array<double, 7>, 16>& qsols) {
  return swivel_ik_planned(plan, theta, qsols);
}

template <size_t N>
static unsigned int swivel_J_ik_planned(
    const SwivelPlan& plan, const double theta,
    array<array<array<double, 6>, 7>, N>& Jsols,
    array<array<double, 7>, N>& qsols, const Output output,
    const Frame Jacobian_ee) {
  if (!valid_swivel_parameter(theta)) return reject_input(Jsols, qsols);
  if (!supported_jacobian_frame(Jacobian_ee))
    return reject_jacobian_frame(Jsols, qsols);
  array<array<double, 7>, N> rows;
  const unsigned int n = swivel_solve_planned(plan, theta, rows);
  const SolverTuning tuning =
      plan.impl() ? plan.impl()->context.tuning : SolverTuning{};
  return swivel_finish_J(n, rows, Jsols, qsols,
                         output == Output::JointsAndJacobian, Jacobian_ee,
                         tuning);
}

unsigned int franka_J_ik_swivel(const SwivelPlan& plan, const double theta,
                                array<array<array<double, 6>, 7>, 8>& Jsols,
                                array<array<double, 7>, 8>& qsols,
                                const Output output, const Frame Jacobian_ee) {
  return swivel_J_ik_planned(plan, theta, Jsols, qsols, output, Jacobian_ee);
}

unsigned int franka_J_ik_swivel(const SwivelPlan& plan, const double theta,
                                array<array<array<double, 6>, 7>, 16>& Jsols,
                                array<array<double, 7>, 16>& qsols,
                                const Output output, const Frame Jacobian_ee) {
  return swivel_J_ik_planned(plan, theta, Jsols, qsols, output, Jacobian_ee);
}

// ---------------------------------------------------------------------------
// Swivel arms nearest a seed
// ---------------------------------------------------------------------------
// Keeps the four arms of `all` (n rows, limits applied) with a row nearest
// q_seed, nearest first, each followed by its shoulder flip.  Distances are
// Euclidean in joint space; where the joints are not held to limits, each
// difference is wrapped to [-pi, pi].
static unsigned int swivel_keep_nearest(const array<array<double, 7>, 16>& all,
                                        const unsigned int n,
                                        const array<double, 7>& q_seed,
                                        const SolverTuning& tuning,
                                        array<array<double, 7>, 8>& qsols) {
  const bool wrap =
      tuning.limit_preset == LimitPreset::None || !tuning.check_joint_limits;
  const unsigned int arms = n / 2;
  double distance[8];
  unsigned int order[8];
  for (unsigned int a = 0; a < arms; ++a) {
    order[a] = a;
    distance[a] = INFINITY;
    for (unsigned int k = 2 * a; k < 2 * a + 2; ++k) {
      double d = 0.0;
      for (int j = 0; j < 7; ++j) {
        const double dq = wrap ? remainder(all[k][j] - q_seed[j], TWO_PI)
                               : all[k][j] - q_seed[j];
        d += dq * dq;
      }
      if (d < distance[a]) distance[a] = d;  // false for a NaN row
    }
  }
  // At most eight arms. Preserve their order on ties without allocating.
  for (unsigned i = 1; i < arms; ++i) {
    const unsigned arm = order[i];
    unsigned j = i;
    while (j > 0 && distance[arm] < distance[order[j - 1]]) {
      order[j] = order[j - 1];
      --j;
    }
    order[j] = arm;
  }
  const unsigned int kept = arms < 4 ? arms : 4;
  for (unsigned int a = 0; a < kept; ++a) {
    qsols[2 * a] = all[2 * order[a]];
    qsols[2 * a + 1] = all[2 * order[a] + 1];
  }
  for (unsigned int k = 2 * kept; k < 8; ++k)
    fill(qsols[k].begin(), qsols[k].end(), NAN);
  return 2 * kept;
}

static bool finite_seed(const array<double, 7>& q_seed) {
  for (double v : q_seed)
    if (!std::isfinite(v)) return false;
  return true;
}

NANOGEOFIK_TARGET_CLONES
unsigned int franka_ik_swivel_nearest(const array<double, 3>& r,
                                      const array<double, 9>& ROE,
                                      const double theta,
                                      const array<double, 7>& q_seed,
                                      array<array<double, 7>, 8>& qsols,
                                      const SolverTuning& tuning) {
  if (!finite_seed(q_seed)) return reject_input(qsols);
  array<array<double, 7>, 16> all;
  const unsigned int n = swivel_ik(r, ROE, theta, all, tuning);
  return swivel_keep_nearest(all, n, q_seed, tuning, qsols);
}

unsigned int franka_ik_swivel_nearest(const SwivelPlan& plan,
                                      const double theta,
                                      const array<double, 7>& q_seed,
                                      array<array<double, 7>, 8>& qsols) {
  if (!finite_seed(q_seed)) return reject_input(qsols);
  array<array<double, 7>, 16> all;
  const unsigned int n = swivel_ik_planned(plan, theta, all);
  const SolverTuning tuning =
      plan.impl() ? plan.impl()->context.tuning : SolverTuning{};
  return swivel_keep_nearest(all, n, q_seed, tuning, qsols);
}

// ============================================================================
// Batched q7 solves
// ============================================================================
// franka_ik_q7() evaluated N samples at a time.  Every intermediate is a
// GCC/Clang vector of one value per sample, so each stage of the construction
// is whole-vector arithmetic by construction rather than by the loop
// vectorizer's leave.  The kernel contains no ISA intrinsics; it is
// instantiated eight lanes wide inside an AVX-512 function and four wide
// inside an AVX2 one, and the public entry points pick one by CPU feature
// detection, falling back to franka_ik_q7() per sample elsewhere.  (Not
// target_clones: GCC 15 leaves the clones of this kernel mostly scalar.)
//
// Lanes never diverge: a lane whose chain does not assemble still runs the
// arithmetic, and its rows are dropped at write-out.  Samples the fixed-width
// arithmetic does not reproduce exactly -- invalid inputs, a q7 more than a
// turn or so from zero, and joint angles past the one-turn wrap of
// check_limits() -- are re-solved by franka_ik_q7() itself, so every sample
// gets franka_ik_q7()'s result.  The fast sincos and the vector atan2 match
// libm and nanogeofik_atan::atan2 to about an ulp, so the joints agree with
// franka_ik_q7() to round-off.
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
#define NANOGEOFIK_HAVE_Q7_LANES 1
#endif

#ifdef NANOGEOFIK_HAVE_Q7_LANES
// Every vector helper is always inlined into a function compiled for its
// width, so no vector crosses a call boundary and the compilers' notes that
// their calling convention depends on the ISA do not apply.
#if defined(__clang__)
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wpsabi"
#else
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wpsabi"
#endif
#if defined(__has_builtin)
#if __has_builtin(__builtin_elementwise_sqrt)
#define NANOGEOFIK_LANES_HAVE_ELEMENTWISE_SQRT 1
#endif
#endif
#define NANOGEOFIK_LANES_INLINE static inline __attribute__((always_inline))

// Spelled out per width: GCC before 15 drops a vector_size that depends on a
// template parameter, leaving plain scalars.
template <int N>
struct Q7LaneTypes;
template <>
struct Q7LaneTypes<4> {
  typedef double V __attribute__((vector_size(32)));
  typedef long long M __attribute__((vector_size(32)));
};
template <>
struct Q7LaneTypes<8> {
  typedef double V __attribute__((vector_size(64)));
  typedef long long M __attribute__((vector_size(64)));
};

template <int N>
struct Q7Lanes {
  static constexpr int kLanes = N;
  typedef typename Q7LaneTypes<N>::V V;
  typedef typename Q7LaneTypes<N>::M M;

  NANOGEOFIK_LANES_INLINE V splat(const double x) {
    V v;
    for (int k = 0; k < kLanes; ++k) v[k] = x;
    return v;
  }
  NANOGEOFIK_LANES_INLINE M splat_bits(const long long x) {
    M v;
    for (int k = 0; k < kLanes; ++k) v[k] = x;
    return v;
  }
  // m ? a : b, lane by lane; m lanes are all-ones or all-zeros.  GCC gets its
  // native vector conditional: GCC 15 turns the bitwise blend into an
  // AVX-512-only masked XOR and fails to compile the AVX2 kernel when the
  // baseline ISA is AVX-512.
  NANOGEOFIK_LANES_INLINE V select(const M& m, const V& a, const V& b) {
#if defined(__GNUC__) && !defined(__clang__)
    return m ? a : b;
#else
    return (V)((m & (M)a) | (~m & (M)b));
#endif
  }
  NANOGEOFIK_LANES_INLINE M select(const M& m, const M& a, const M& b) {
#if defined(__GNUC__) && !defined(__clang__)
    return m ? a : b;
#else
    return (m & a) | (~m & b);
#endif
  }
  NANOGEOFIK_LANES_INLINE V vabs(const V& x) {
    return (V)((M)x & splat_bits(0x7fffffffffffffffLL));
  }
  NANOGEOFIK_LANES_INLINE V vcopysign(const V& magnitude, const V& sign) {
    const M sign_bit =
        splat_bits(static_cast<long long>(0x8000000000000000ULL));
    return (V)(((M)magnitude & ~sign_bit) | ((M)sign & sign_bit));
  }
  // sqrt(|x|).  Every caller's argument is non-negative by construction up to
  // round-off, as with the scalar code's max(0, x).  With the fabs lexically
  // inside, GCC knows the call cannot set errno and emits the instruction.
  NANOGEOFIK_LANES_INLINE V vsqrt_abs(const V& x) {
#ifdef NANOGEOFIK_LANES_HAVE_ELEMENTWISE_SQRT
    return __builtin_elementwise_sqrt(vabs(x));
#else
    V r;
    for (int k = 0; k < kLanes; ++k) r[k] = sqrt(fabs(x[k]));
    return r;
#endif
  }
  NANOGEOFIK_LANES_INLINE unsigned lane_bits(const M& m) {
    unsigned bits = 0;
    for (int k = 0; k < kLanes; ++k)
      bits |= static_cast<unsigned>(m[k] & 1) << k;
    return bits;
  }

  struct Vec3 {
    V x, y, z;
  };
  NANOGEOFIK_LANES_INLINE Vec3 cross(const Vec3& u, const Vec3& v) {
    return {u.y * v.z - u.z * v.y, u.z * v.x - u.x * v.z,
            u.x * v.y - u.y * v.x};
  }
  NANOGEOFIK_LANES_INLINE V dot(const Vec3& u, const Vec3& v) {
    return u.x * v.x + u.y * v.y + u.z * v.z;
  }
  // triple_product(), in the same operation order.
  NANOGEOFIK_LANES_INLINE V triple(const Vec3& v1, const Vec3& v2,
                                   const Vec3& s) {
    return (v1.y * v2.z - v2.y * v1.z) * s.x +
           (v2.x * v1.z - v1.x * v2.z) * s.y +
           (v1.x * v2.y - v2.x * v1.y) * s.z;
  }

  // nanogeofik_atan::atan2, lane by lane.
  NANOGEOFIK_LANES_INLINE V vatan2(const V& y, const V& x) {
    using namespace nanogeofik_atan;
    const V ax = vabs(x);
    const V ay = vabs(y);
    const M steep = ax < ay;
    const V num = select(steep, ax, ay);
    const V den = select(steep, ay, ax);
    M folded = num > splat(kTanPiOver8) * den;
    const M halve = folded & (den > splat(1.0));
    const V a = select(halve, splat(0.5) * num, num);
    const V b = select(halve, splat(0.5) * den, den);
    V u = select(folded, a - b, a) / select(folded, a + b, b);
    const M degenerate = u != u;
    u = select(degenerate, splat(0.0), u);
    folded = select(degenerate, M(den != splat(0.0)), folded);
    const V z = u * u;
    const V w = z * z;
    const V odd =
        z * (splat(kA0) +
             w * (splat(kA2) +
                  w * (splat(kA4) +
                       w * (splat(kA6) + w * (splat(kA8) + w * splat(kA10))))));
    const V even =
        w * (splat(kA1) +
             w * (splat(kA3) +
                  w * (splat(kA5) + w * (splat(kA7) + w * splat(kA9)))));
    V r = u - u * (odd + even);
    r = select(folded, (splat(kPiOver4Hi) + r) + splat(kPiOver4Lo), r);
    r = select(steep, (splat(kPiOver2Hi) - r) + splat(kPiOver2Lo), r);
    r = select((M)x < splat_bits(0), (splat(kPiHi) - r) + splat(kPiLo), r);
    r = vcopysign(r, y);
    return select((x != x) | (y != y), splat(NAN), r);
  }

  // nanogeofik_sincos::sincos, lane by lane.  Rounding to the nearest quadrant
  // by adding 1.5 * 2^52 leaves k in the low bits of the sum, which avoids a
  // float-to-integer conversion (undefined for the NaN lanes).  Exact for
  // |x| < 6, which the caller guarantees for every lane it keeps.
  NANOGEOFIK_LANES_INLINE void vsincos(const V& x, V& sin_out, V& cos_out) {
    using namespace nanogeofik_sincos;
    constexpr double kRoundShift = 6755399441055744.0;  // 1.5 * 2^52
    const V shifted = x * splat(kTwoOverPi) + splat(kRoundShift);
    const M k = (M)shifted;
    const V kf = shifted - splat(kRoundShift);
    const V r = (x - kf * splat(kPio2Hi)) - kf * splat(kPio2Lo);
    const V z = r * r;
    const V sp =
        splat(kS1) +
        z * (splat(kS2) +
             z * (splat(kS3) +
                  z * (splat(kS4) + z * (splat(kS5) + z * splat(kS6)))));
    const V sr = r + r * z * sp;
    const V cp =
        splat(kC1) +
        z * (splat(kC2) +
             z * (splat(kC3) +
                  z * (splat(kC4) + z * (splat(kC5) + z * splat(kC6)))));
    const V cr = (splat(1.0) - splat(0.5) * z) + z * z * cp;
    const M zero = splat_bits(0);
    const M swap = (k & splat_bits(1)) != zero;
    const M neg_sin = (k & splat_bits(2)) != zero;
    const M neg_cos = ((k + splat_bits(1)) & splat_bits(2)) != zero;
    const V s0 = select(swap, cr, sr);
    const V c0 = select(swap, sr, cr);
    sin_out = select(neg_sin, -s0, s0);
    cos_out = select(neg_cos, -c0, c0);
  }

  // check_limits_impl() for one joint.  Values more than a turn from the
  // midpoint need its cold atan2 path; they are flagged in `scalar` instead.
  NANOGEOFIK_LANES_INLINE V limit(const V& q_in, const JointLimits& limits,
                                  const int j, const bool check_bounds,
                                  M& scalar) {
    const double middle = limits.middle[j];
    V centered = middle == 0.0 ? q_in : q_in - splat(middle);
    scalar |= vabs(centered) > splat(3.0 * PI);
    centered = select(centered > splat(PI), centered - splat(TWO_PI), centered);
    centered =
        select(centered < splat(-PI), centered + splat(TWO_PI), centered);
    V q = middle == 0.0 ? centered : splat(middle) + centered;
    if (check_bounds) {
      const double lower = limits.lower[j];
      const double upper = limits.upper[j];
      const V low =
          select(q >= splat(lower - JOINT_LIMIT_TOL), splat(lower), splat(NAN));
      const V high =
          select(q <= splat(upper + JOINT_LIMIT_TOL), splat(upper), splat(NAN));
      q = select(q < splat(lower), low, select(q > splat(upper), high, q));
    }
    return q;
  }

  struct Poses {
    Vec3 r, i_E, j_E, k_E;
  };

  NANOGEOFIK_LANES_INLINE void load_pose(Poses& p, const int k,
                                         const array<double, 3>& r,
                                         const array<double, 9>& ROE) {
    p.r.x[k] = r[0];
    p.r.y[k] = r[1];
    p.r.z[k] = r[2];
    p.i_E.x[k] = ROE[0];
    p.i_E.y[k] = ROE[3];
    p.i_E.z[k] = ROE[6];
    p.j_E.x[k] = ROE[1];
    p.j_E.y[k] = ROE[4];
    p.j_E.z[k] = ROE[7];
    p.k_E.x[k] = ROE[2];
    p.k_E.y[k] = ROE[5];
    p.k_E.z[k] = ROE[8];
  }

  // Solves `count` samples: lane k is pose (r[k * stride], ROE[k * stride]) at
  // q7[k].  Bit k of `scalar_lanes` hands lane k to franka_ik_q7() outright.
  NANOGEOFIK_LANES_INLINE void solve_chunk(
      const Poses& p, const double* q7_in, const int count,
      const unsigned scalar_lanes, const array<double, 3>* r_in,
      const array<double, 9>* ROE_in, const size_t stride,
      array<array<double, 7>, 8>* qsols, unsigned int* counts,
      const SolverTuning& tuning) {
    V q7;
    M scalar;
    for (int k = 0; k < kLanes; ++k) {
      q7[k] = q7_in[k < count ? k : 0];
      scalar[k] = (scalar_lanes >> k) & 1 ? -1 : 0;
    }
    const V delta = splat(PI / 4.0) - q7;
    // The fast sincos reduces exactly only on the range joint 7 can reach.
    scalar |= ~(vabs(delta) < splat(6.0));
    V c, s;
    vsincos(delta, s, c);
    const Vec3 i6 = {c * p.i_E.x + s * p.j_E.x, c * p.i_E.y + s * p.j_E.y,
                     c * p.i_E.z + s * p.j_E.z};
    const Vec3 s6 = {c * p.j_E.x - s * p.i_E.x, c * p.j_E.y - s * p.i_E.y,
                     c * p.j_E.z - s * p.i_E.z};
    const Vec3 r6 = {
        p.r.x - splat(dE) * p.k_E.x - splat(a7) * i6.x,
        p.r.y - splat(dE) * p.k_E.y - splat(a7) * i6.y,
        p.r.z - splat(d1) - splat(dE) * p.k_E.z - splat(a7) * i6.z};
    const V l = vsqrt_abs(dot(r6, r6));
    const V cos_raw = (splat(b1 * b1) - l * l - splat(b2 * b2)) /
                      (splat(-2.0) * l * splat(b2));
    const M triangle_ok = vabs(cos_raw) <= splat(kTrigDomainLimit);
    const V cos_actmp =
        select(cos_raw > splat(1.0), splat(1.0),
               select(cos_raw < splat(-1.0), splat(-1.0), cos_raw));
    const V sin_actmp = vsqrt_abs(splat(1.0) - cos_actmp * cos_actmp);
    const Vec3 k_C = {-r6.x / l, -r6.y / l, -r6.z / l};
    Vec3 i_C = cross(k_C, s6);
    const V i_C_norm = vsqrt_abs(dot(i_C, i_C));
    i_C = {i_C.x / i_C_norm, i_C.y / i_C_norm, i_C.z / i_C_norm};
    const Vec3 j_C = cross(k_C, i_C);
    const V ry = dot(s6, j_C);
    const V rz = dot(s6, k_C);

    const bool use_limits = tuning.limit_preset != LimitPreset::None;
    const JointLimits& limits = resolve_limits(tuning);
    const bool check_bounds = tuning.check_joint_limits;
    const V q7_out =
        use_limits ? limit(q7, limits, 6, check_bounds, scalar) : q7;
    const double q1_sing = tuning.q1_sing;
    const array<double, 3> s2_sing = shoulder_axis_from_q1(q1_sing);

    // Arm 2 * elbow + cone: q[arm] holds joints 1..6 of its first shoulder
    // assembly, flipped[arm] joints 1..3 of the other, limits applied.
    V q[4][6];
    V flipped[4][3];
    // The elbow-down assembly only inside d3+d5 < l < b1+b2; see
    // franka_ik_q7() and Q7_ELBOW_WINDOW_TOP.
    const M window = (splat(d3 + d5) < l) & (l < splat(Q7_ELBOW_WINDOW_TOP));
    const unsigned live = lane_bits(triangle_ok & ~scalar);
    M elbow_ok[2] = {~splat_bits(0), window};
    const int n_elbows = (lane_bits(window) & live) ? 2 : 1;
    for (int elbow = 0; elbow < n_elbows; ++elbow) {
      const V branch_sin = elbow == 0 ? sin_actmp : -sin_actmp;
      const V sa2 =
          splat(sin_beta2) * cos_actmp + splat(cos_beta2) * branch_sin;
      const V ca2 =
          splat(cos_beta2) * cos_actmp - splat(sin_beta2) * branch_sin;
      const V sin_raw = -rz * ca2 / (ry * sa2);
      elbow_ok[elbow] &= vabs(sin_raw) <= splat(kTrigDomainLimit);
      const V sin_gamma =
          select(sin_raw > splat(1.0), splat(1.0),
                 select(sin_raw < splat(-1.0), splat(-1.0), sin_raw));
      const V cos_gamma = vsqrt_abs(splat(1.0) - sin_gamma * sin_gamma);
      const V v0 = -sa2 * cos_gamma;
      const V v1 = -sa2 * sin_gamma;
      const V v2 = -ca2;
      Vec3 s5 = {i_C.x * v0 + j_C.x * v1 + k_C.x * v2,
                 i_C.y * v0 + j_C.y * v1 + k_C.y * v2,
                 i_C.z * v0 + j_C.z * v1 + k_C.z * v2};
      const V inverse_s4_norm = splat(1.0) / (l * vabs(sa2));
      for (int cone = 0; cone < 2; ++cone) {
        if (cone == 1) {
          // The other cone solution: s5 with its i_C component negated.
          const V t = splat(2.0) * sa2 * cos_gamma;
          s5 = {s5.x + t * i_C.x, s5.y + t * i_C.y, s5.z + t * i_C.z};
        }
        Vec3 s4 = cross(s5, r6);
        s4 = {s4.x * inverse_s4_norm, s4.y * inverse_s4_norm,
              s4.z * inverse_s4_norm};
        Vec3 r4 = cross(s5, s4);
        r4 = {r6.x - splat(d5) * s5.x + splat(a5) * r4.x,
              r6.y - splat(d5) * s5.y + splat(a5) * r4.y,
              r6.z - splat(d5) * s5.z + splat(a5) * r4.z};
        // rotate_by_beta1_scaled().
        const V one_minus_ct_dot = splat(1.0 - cos_beta1) * dot(s4, r4);
        const Vec3 s3 = {(splat(cos_beta1) * r4.x +
                          splat(sin_beta1) * (s4.y * r4.z - s4.z * r4.y) +
                          one_minus_ct_dot * s4.x) *
                             splat(inv_b1),
                         (splat(cos_beta1) * r4.y +
                          splat(sin_beta1) * (s4.z * r4.x - s4.x * r4.z) +
                          one_minus_ct_dot * s4.y) *
                             splat(inv_b1),
                         (splat(cos_beta1) * r4.z +
                          splat(sin_beta1) * (s4.x * r4.y - s4.y * r4.x) +
                          one_minus_ct_dot * s4.z) *
                             splat(inv_b1)};
        // shoulder_axis_from_s3(), or the q1_sing fallback.
        const V horizontal = s3.y * s3.y + s3.x * s3.x;
        const M regular =
            horizontal > splat(SHOULDER_SING_TOL * SHOULDER_SING_TOL);
        const V inverse = splat(1.0) / vsqrt_abs(horizontal);
        const Vec3 s2 = {select(regular, -s3.y * inverse, splat(s2_sing[0])),
                         select(regular, s3.x * inverse, splat(s2_sing[1])),
                         splat(0.0)};
        // q_from_axes().
        const Vec3 minus_s2 = {-s2.x, -s2.y, -s2.z};
        const Vec3 minus_s5 = {-s5.x, -s5.y, -s5.z};
        const Vec3 axis_y = {splat(0.0), splat(1.0), splat(0.0)};
        const Vec3 axis_z = {splat(0.0), splat(0.0), splat(1.0)};
        const int arm = 2 * elbow + cone;
        V* qa = q[arm];
        qa[0] = vatan2(triple(axis_y, s2, axis_z), dot(axis_y, s2));
        qa[1] = vatan2(triple(axis_z, s3, s2), dot(axis_z, s3));
        qa[2] = vatan2(triple(minus_s2, s4, s3), dot(minus_s2, s4));
        qa[3] = vatan2(triple(s3, s5, s4), dot(s3, s5));
        qa[4] = vatan2(triple(s4, s6, s5), dot(s4, s6));
        qa[5] = vatan2(triple(minus_s5, p.k_E, s6), dot(minus_s5, p.k_E));
        // q_from_flipped_shoulder().
        V* qb = flipped[arm];
        qb[0] =
            select(qa[0] > splat(0.0), qa[0] - splat(PI), qa[0] + splat(PI));
        qb[1] = -qa[1];
        qb[2] =
            select(qa[2] > splat(0.0), qa[2] - splat(PI), qa[2] + splat(PI));
        if (use_limits) {
          for (int j = 0; j < 6; ++j)
            qa[j] = limit(qa[j], limits, j, check_bounds, scalar);
          for (int j = 0; j < 3; ++j)
            qb[j] = limit(qb[j], limits, j, check_bounds, scalar);
        }
      }
    }

    // Write-out in franka_ik_q7()'s row order.
    const unsigned to_scalar = lane_bits(scalar);
    const unsigned triangle = lane_bits(triangle_ok);
    const unsigned elbow_bits[2] = {
        lane_bits(elbow_ok[0]), n_elbows == 2 ? lane_bits(elbow_ok[1]) : 0u};
    for (int k = 0; k < count; ++k) {
      array<array<double, 7>, 8>& out = qsols[k];
      if ((to_scalar >> k) & 1) {
        counts[k] = franka_ik_q7(r_in[k * stride], ROE_in[k * stride], q7_in[k],
                                 out, tuning);
        continue;
      }
      unsigned int n_rows = 0;
      if ((triangle >> k) & 1) {
        for (int elbow = 0; elbow < 2; ++elbow) {
          if (!((elbow_bits[elbow] >> k) & 1)) continue;
          for (int cone = 0; cone < 2; ++cone) {
            const V* qa = q[2 * elbow + cone];
            const V* qb = flipped[2 * elbow + cone];
            out[n_rows++] = {qa[0][k], qa[1][k], qa[2][k], qa[3][k],
                             qa[4][k], qa[5][k], q7_out[k]};
            out[n_rows++] = {qb[0][k], qb[1][k], qb[2][k], qa[3][k],
                             qa[4][k], qa[5][k], q7_out[k]};
          }
        }
      }
      for (unsigned int i = n_rows; i < 8; i++)
        fill(out[i].begin(), out[i].end(), NAN);
      counts[k] = n_rows;
    }
  }
};

template <int N>
NANOGEOFIK_LANES_INLINE void q7_batch_lanes(
    const size_t n, const array<double, 3>* r, const array<double, 9>* ROE,
    const double* q7, array<array<double, 7>, 8>* qsols, unsigned int* counts,
    const SolverTuning& tuning) {
  typedef Q7Lanes<N> L;
  for (size_t base = 0; base < n; base += N) {
    const int count = n - base < size_t(N) ? static_cast<int>(n - base) : N;
    typename L::Poses poses;
    unsigned scalar_lanes = 0;
    for (int k = 0; k < N; ++k) {
      const size_t i = base + (k < count ? k : 0);
      L::load_pose(poses, k, r[i], ROE[i]);
      // q7 itself is checked in the kernel's range test.
      if (!valid_ik_input(r[i], ROE[i], 0.0, tuning)) scalar_lanes |= 1u << k;
    }
    L::solve_chunk(poses, q7 + base, count, scalar_lanes, r + base, ROE + base,
                   1, qsols + base, counts + base, tuning);
  }
}

template <int N>
NANOGEOFIK_LANES_INLINE void q7_sweep_lanes(const array<double, 3>& r,
                                            const array<double, 9>& ROE,
                                            const size_t n, const double* q7,
                                            array<array<double, 7>, 8>* qsols,
                                            unsigned int* counts,
                                            const SolverTuning& tuning) {
  typedef Q7Lanes<N> L;
  typename L::Poses poses;
  for (int k = 0; k < N; ++k) L::load_pose(poses, k, r, ROE);
  for (size_t base = 0; base < n; base += N) {
    const int count = n - base < size_t(N) ? static_cast<int>(n - base) : N;
    L::solve_chunk(poses, q7 + base, count, 0u, &r, &ROE, 0, qsols + base,
                   counts + base, tuning);
  }
}

// The eight-lane kernel needs 512-bit registers.  GCC provides them inside a
// target("avx512f") function only when the baseline ISA has them as well;
// otherwise it scalarizes the kernel's comparisons, which makes it slower
// than the four-lane kernel.  So GCC builds use the AVX2 kernel on AVX-512
// machines unless compiled for AVX-512 outright.
#if defined(__clang__) || defined(__AVX512F__)
#define NANOGEOFIK_Q7_HAVE_AVX512 1
#endif

#ifdef NANOGEOFIK_Q7_HAVE_AVX512
#define NANOGEOFIK_Q7_AVX512 \
  __attribute__((target("avx512f,avx512dq,avx512vl,avx2,fma"), noinline))
NANOGEOFIK_Q7_AVX512 static void q7_batch_avx512(
    const size_t n, const array<double, 3>* r, const array<double, 9>* ROE,
    const double* q7, array<array<double, 7>, 8>* qsols, unsigned int* counts,
    const SolverTuning& tuning) {
  q7_batch_lanes<8>(n, r, ROE, q7, qsols, counts, tuning);
}
NANOGEOFIK_Q7_AVX512 static void q7_sweep_avx512(
    const array<double, 3>& r, const array<double, 9>& ROE, const size_t n,
    const double* q7, array<array<double, 7>, 8>* qsols, unsigned int* counts,
    const SolverTuning& tuning) {
  q7_sweep_lanes<8>(r, ROE, n, q7, qsols, counts, tuning);
}
#endif

#define NANOGEOFIK_Q7_AVX2 __attribute__((target("avx2,fma"), noinline))
NANOGEOFIK_Q7_AVX2 static void q7_batch_avx2(
    const size_t n, const array<double, 3>* r, const array<double, 9>* ROE,
    const double* q7, array<array<double, 7>, 8>* qsols, unsigned int* counts,
    const SolverTuning& tuning) {
  q7_batch_lanes<4>(n, r, ROE, q7, qsols, counts, tuning);
}
NANOGEOFIK_Q7_AVX2 static void q7_sweep_avx2(const array<double, 3>& r,
                                             const array<double, 9>& ROE,
                                             const size_t n, const double* q7,
                                             array<array<double, 7>, 8>* qsols,
                                             unsigned int* counts,
                                             const SolverTuning& tuning) {
  q7_sweep_lanes<4>(r, ROE, n, q7, qsols, counts, tuning);
}

// 2 for the eight-lane kernel, 1 for the four-lane one, 0 for neither.
static int q7_lanes_isa() {
  static const int isa = [] {
    __builtin_cpu_init();
#ifdef NANOGEOFIK_Q7_HAVE_AVX512
    if (__builtin_cpu_supports("avx512f") &&
        __builtin_cpu_supports("avx512dq") &&
        __builtin_cpu_supports("avx512vl"))
      return 2;
#endif
    if (__builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma"))
      return 1;
    return 0;
  }();
  return isa;
}

#if defined(__clang__)
#pragma clang diagnostic pop
#endif
// GCC issues its -Wpsabi notes while generating code, after the whole file
// has been read, so its suppression stays in force to the end of the file.
#endif  // NANOGEOFIK_HAVE_Q7_LANES

void franka_ik_q7_batch(const size_t n, const array<double, 3>* r,
                        const array<double, 9>* ROE, const double* q7,
                        array<array<double, 7>, 8>* qsols, unsigned int* counts,
                        const SolverTuning& tuning) {
#ifdef NANOGEOFIK_HAVE_Q7_LANES
  switch (q7_lanes_isa()) {
#ifdef NANOGEOFIK_Q7_HAVE_AVX512
    case 2:
      return q7_batch_avx512(n, r, ROE, q7, qsols, counts, tuning);
#endif
    case 1:
      return q7_batch_avx2(n, r, ROE, q7, qsols, counts, tuning);
  }
#endif
  for (size_t i = 0; i < n; ++i)
    counts[i] = franka_ik_q7(r[i], ROE[i], q7[i], qsols[i], tuning);
}

void franka_ik_q7_sweep(const array<double, 3>& r, const array<double, 9>& ROE,
                        const size_t n, const double* q7,
                        array<array<double, 7>, 8>* qsols, unsigned int* counts,
                        const SolverTuning& tuning) {
  if (!valid_ik_input(r, ROE, 0.0, tuning)) {
    for (size_t i = 0; i < n; ++i) counts[i] = reject_input(qsols[i]);
    return;
  }
#ifdef NANOGEOFIK_HAVE_Q7_LANES
  switch (q7_lanes_isa()) {
#ifdef NANOGEOFIK_Q7_HAVE_AVX512
    case 2:
      return q7_sweep_avx512(r, ROE, n, q7, qsols, counts, tuning);
#endif
    case 1:
      return q7_sweep_avx2(r, ROE, n, q7, qsols, counts, tuning);
  }
#endif
  for (size_t i = 0; i < n; ++i)
    counts[i] = franka_ik_q7(r, ROE, q7[i], qsols[i], tuning);
}
