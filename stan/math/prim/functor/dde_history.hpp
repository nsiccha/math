#ifndef STAN_MATH_PRIM_FUNCTOR_DDE_HISTORY_HPP
#define STAN_MATH_PRIM_FUNCTOR_DDE_HISTORY_HPP

#include <stan/math/prim/fun/Eigen.hpp>
#include <boost/math/tools/roots.hpp>
#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <utility>
#include <vector>

namespace stan {
namespace math {
namespace internal {

template <typename System>
class dde_retard_integrator;

/** A dense step, in powers of (t - origin) / width, including sensitivities. */
struct dde_history_piece {
  double begin;
  double end;
  double origin;
  double width;
  Eigen::Matrix<long double, Eigen::Dynamic, 5> coefficients;
};

/** One state in the ordered sequence of actions at a discontinuity. */
struct dde_history_limit {
  double time;
  Eigen::VectorXd state;
  // Slope of a one-sided trajectory or a moving action. Empty for a
  // primitive system and for a fixed intermediate state with no time span.
  Eigen::VectorXd derivative;
};

enum class dde_history_side { left, right };

/**
 * Correspondence current(t + shift) <-> previous(t). The two vectors are
 * derivatives of the evaluation times at fixed phase, in the system's
 * sensitivity-parameter order. Empty means zero. Their difference is the
 * derivative of shift. For a parameter-dependent period the caller must
 * supply these: comparing raw fixed-time sensitivities is not sufficient.
 */
struct dde_history_translation {
  double shift = 0;
  Eigen::VectorXd current_time_sensitivities;
  Eigen::VectorXd previous_time_sensitivities;
};

/**
 * Componentwise supremum discrepancy and magnitude of represented histories.
 * The comparison is numerical, not a certificate for the exact DDE solution.
 * No convergence tolerance or steady-state policy is imposed here.
 */
struct dde_history_comparison {
  Eigen::VectorXd max_abs_difference;
  Eigen::VectorXd max_abs_value;
  double current_integrated_duration;
  double previous_integrated_duration;
  // False if ordered, same-time action sequences have different lengths.
  bool matching_actions = true;
};

class dde_history_snapshot;
inline dde_history_comparison compare_history(
    const dde_history_snapshot& current, const dde_history_snapshot& previous,
    const dde_history_translation& translation);

/**
 * Owned, immutable maximum-delay window of an integrator's augmented state.
 * Copies own their coefficients and jump limits, borrowing neither the system
 * nor the autodiff arena. Advancement, reset and destruction leave them valid.
 * Storage is linear in retained steps, actions and augmented-state dimension.
 */
class dde_history_snapshot {
 public:
  double begin() const { return begin_; }
  double end() const { return end_; }
  double integrated_begin() const { return integrated_begin_; }
  double integrated_duration() const { return end_ - integrated_begin_; }
  size_t num_states() const { return num_states_; }
  size_t size() const { return size_; }
  size_t num_pieces() const { return pieces_.size(); }
  const std::vector<dde_history_limit>& limits() const { return limits_; }

  /**
   * Augmented state at t, optionally converted to phase sensitivities
   * S_p + y' dt/dtheta_p. At an action time, left means before the first
   * action and right means after the last. Intermediate states are in limits().
   * Missing coverage throws; queries are never clamped into the window.
   */
  Eigen::VectorXd value(double t,
                        dde_history_side side = dde_history_side::right,
                        const Eigen::VectorXd& time_sensitivities
                        = Eigen::VectorXd()) const {
    check_time_sensitivities(time_sensitivities);
    if (!std::isfinite(t) || t < begin_ || t > end_) {
      throw std::domain_error("dde_history_snapshot: time outside window");
    }
    auto first = std::lower_bound(
        limits_.begin(), limits_.end(), t,
        [](const dde_history_limit& a, double b) { return a.time < b; });
    if (first != limits_.end() && first->time == t) {
      auto last = std::upper_bound(
          first, limits_.end(), t,
          [](double a, const dde_history_limit& b) { return a < b.time; });
      return phase_value(side == dde_history_side::left ? *first : *(last - 1),
                         time_sensitivities);
    }
    auto it = std::upper_bound(
        pieces_.begin(), pieces_.end(), t,
        [](double a, const dde_history_piece& b) { return a < b.begin; });
    if (it == pieces_.begin()) {
      throw std::logic_error("dde_history_snapshot: missing dense piece");
    }
    --it;
    const long double u
        = (static_cast<long double>(t) - it->origin) / it->width;
    Eigen::VectorXd z(size_);
    Eigen::VectorXd f(num_states_);
    for (size_t j = 0; j < size_; ++j) {
      long double v = it->coefficients(j, 4);
      for (int k = 3; k >= 0; --k) {
        v = v * u + it->coefficients(j, k);
      }
      z(j) = v;
      if (j < num_states_) {
        long double d = 4 * it->coefficients(j, 4);
        for (int k = 3; k > 0; --k) {
          d = d * u + k * it->coefficients(j, k);
        }
        f(j) = d / it->width;
      }
    }
    return phase_value({t, std::move(z), std::move(f)}, time_sensitivities);
  }

 private:
  template <typename System>
  friend class dde_retard_integrator;
  friend dde_history_comparison compare_history(const dde_history_snapshot&,
                                                const dde_history_snapshot&,
                                                const dde_history_translation&);

  dde_history_snapshot(double begin, double end, double integrated_begin,
                       size_t num_states, size_t size)
      : begin_(begin),
        end_(end),
        integrated_begin_(integrated_begin),
        num_states_(num_states),
        size_(size) {}

  void check_time_sensitivities(const Eigen::VectorXd& dt) const {
    if ((dt.size() != 0
         && static_cast<size_t>(dt.size()) != size_ / num_states_ - 1)
        || !dt.allFinite()) {
      throw std::invalid_argument(
          "dde_history_snapshot: invalid time sensitivities");
    }
  }

  Eigen::VectorXd phase_value(const dde_history_limit& limit,
                              const Eigen::VectorXd& dt) const {
    Eigen::VectorXd out = limit.state;
    // Between simultaneous fixed actions there is no trajectory to shift.
    // Its stored sensitivity is already the derivative at that fixed time.
    if (limit.derivative.size() == 0) {
      return out;
    }
    for (Eigen::Index p = 0; p < dt.size(); ++p) {
      out.segment((p + 1) * num_states_, num_states_)
          += dt(p) * limit.derivative;
    }
    return out;
  }

  double begin_;
  double end_;
  double integrated_begin_;
  size_t num_states_;
  size_t size_;
  std::vector<dde_history_piece> pieces_;
  std::vector<dde_history_limit> limits_;
};

using dde_history_polynomial = std::array<long double, 5>;

inline long double dde_history_evaluate(const dde_history_polynomial& c,
                                        long double x) {
  long double v = c[4];
  for (int k = 3; k >= 0; --k) {
    v = std::fma(v, x, c[k]);
  }
  return v;
}

inline double dde_history_round_up(long double x) {
  if (x == 0) {
    return 0;
  }
  return std::nextafter(static_cast<double>(x),
                        std::numeric_limits<double>::infinity());
}

/**
 * Maximum absolute quartic on [0,1]. Partition its cubic derivative at its
 * quadratic stationary points, then use Boost's bracketed root solver on
 * each monotone interval. This also covers lower degrees and repeated roots;
 * there is no sampling grid. Root-bracket width contributes an error bound.
 * Long-double arithmetic and a coefficient-scaled rounding allowance protect
 * the evaluation, including almost-degenerate leading coefficients.
 */
inline long double dde_history_max_abs(const dde_history_polynomial& c) {
  long double norm = 0;
  for (auto v : c) {
    if (!std::isfinite(v)) {
      throw std::domain_error("compare_history: non-finite polynomial");
    }
    norm += std::fabs(v);
  }
  if (norm == 0) {
    return 0;
  }
  const auto roots = boost::math::tools::quadratic_roots(
      12 * c[4] / norm, 6 * c[3] / norm, 2 * c[2] / norm);
  std::array<long double, 4> cuts{{0, 1, 1, 1}};
  size_t count = 2;
  for (auto r : {roots.first, roots.second}) {
    if (r > 0 && r < 1) {
      cuts[count++] = r;
    }
  }
  std::sort(cuts.begin(), cuts.begin() + count);
  auto derivative = [&](long double x) {
    return ((4 * (c[4] / norm) * x + 3 * (c[3] / norm)) * x + 2 * (c[2] / norm))
               * x
           + c[1] / norm;
  };
  long double maximum = 0;
  for (size_t k = 0; k < count; ++k) {
    maximum = std::max(maximum, std::fabs(dde_history_evaluate(c, cuts[k])));
    if (k == 0 || cuts[k] == cuts[k - 1]) {
      continue;
    }
    const long double a = cuts[k - 1];
    const long double b = cuts[k];
    const long double fa = derivative(a);
    const long double fb = derivative(b);
    if (fa == 0 || fb == 0 || std::signbit(fa) == std::signbit(fb)) {
      continue;
    }
    boost::math::uintmax_t iterations = 80;
    const auto bracket = boost::math::tools::toms748_solve(
        derivative, a, b, fa, fb,
        [](long double lo, long double hi) {
          return hi - lo <= 8 * std::numeric_limits<long double>::epsilon();
        },
        iterations);
    const long double mid = (bracket.first + bracket.second) / 2;
    maximum
        = std::max(maximum, std::fabs(dde_history_evaluate(c, mid))
                                + 4 * norm * (bracket.second - bracket.first));
  }
  return maximum + 128 * std::numeric_limits<long double>::epsilon() * norm;
}

/** Express one component on the common interval t = a + width * u. */
inline dde_history_polynomial dde_history_rebase(
    const dde_history_piece& piece, size_t component, long double a,
    long double width, size_t num_states, const Eigen::VectorXd& dt) {
  dde_history_polynomial source{};
  for (size_t k = 0; k < 5; ++k) {
    source[k] = piece.coefficients(component, k);
  }
  if (component >= num_states && dt.size() != 0) {
    const size_t p = component / num_states - 1;
    const size_t j = component % num_states;
    for (size_t k = 0; k < 4; ++k) {
      source[k] += static_cast<long double>(dt(p)) * (k + 1)
                   * piece.coefficients(j, k + 1) / piece.width;
    }
  }
  const long double alpha = (a - piece.origin) / piece.width;
  const long double beta = width / piece.width;
  dde_history_polynomial out{};
  out[0] = source[4];
  for (int k = 3; k >= 0; --k) {
    for (int j = 4 - k; j > 0; --j) {
      out[j] = out[j] * alpha + out[j - 1] * beta;
    }
    out[0] = out[0] * alpha + source[k];
  }
  return out;
}

/**
 * Compare whole equal-length windows, translating previous times by shift.
 * Endpoints must match exactly in floating-point arithmetic; missing coverage
 * throws rather than accepting an overlap. Action times are not coalesced by
 * a tolerance: even a narrow interval between displaced jumps is inspected.
 * Phase shifts apply to the two trajectory limits and moving actions.
 * Intervening fixed-time states are compared at their action time.
 * Work is linear in the combined piece/action counts times state dimension.
 * Snapshots must use the same augmented-state and parameter ordering.
 */
inline dde_history_comparison compare_history(
    const dde_history_snapshot& current, const dde_history_snapshot& previous,
    const dde_history_translation& translation = {}) {
  current.check_time_sensitivities(translation.current_time_sensitivities);
  previous.check_time_sensitivities(translation.previous_time_sensitivities);
  if (current.size_ != previous.size_
      || current.num_states_ != previous.num_states_) {
    throw std::invalid_argument("compare_history: different state layouts");
  }
  if (!std::isfinite(translation.shift)
      || previous.begin_ + translation.shift != current.begin_
      || previous.end_ + translation.shift != current.end_) {
    throw std::domain_error("compare_history: translated windows do not match");
  }
  dde_history_comparison result{Eigen::VectorXd::Zero(current.size_),
                                Eigen::VectorXd::Zero(current.size_),
                                current.integrated_duration(),
                                previous.integrated_duration(), true};
  const auto& cdt = translation.current_time_sensitivities;
  const auto& pdt = translation.previous_time_sensitivities;
  auto include = [&](const Eigen::VectorXd& a, const Eigen::VectorXd& b) {
    if (!a.allFinite() || !b.allFinite()) {
      throw std::domain_error("compare_history: non-finite state");
    }
    result.max_abs_difference
        = result.max_abs_difference.cwiseMax((a - b).cwiseAbs());
    result.max_abs_value
        = result.max_abs_value.cwiseMax(a.cwiseAbs()).cwiseMax(b.cwiseAbs());
  };

  size_t ci = 0, pi = 0;
  double t = current.begin_;
  while (t < current.end_) {
    while (ci < current.pieces_.size() && current.pieces_[ci].end <= t) {
      ++ci;
    }
    while (pi < previous.pieces_.size()
           && previous.pieces_[pi].end + translation.shift <= t) {
      ++pi;
    }
    if (ci == current.pieces_.size() || pi == previous.pieces_.size()) {
      throw std::logic_error("compare_history: missing dense piece");
    }
    const auto& c = current.pieces_[ci];
    const auto& p = previous.pieces_[pi];
    const double next
        = std::min({c.end, p.end + translation.shift, current.end_});
    for (size_t j = 0; j < current.size_; ++j) {
      const auto a
          = dde_history_rebase(c, j, t, next - t, current.num_states_, cdt);
      const auto b = dde_history_rebase(
          p, j, static_cast<long double>(t) - translation.shift, next - t,
          previous.num_states_, pdt);
      dde_history_polynomial difference{};
      long double roundoff_scale = 0;
      for (size_t k = 0; k < 5; ++k) {
        difference[k] = a[k] - b[k];
        roundoff_scale += std::fabs(a[k]) + std::fabs(b[k]);
      }
      result.max_abs_difference(j)
          = std::max(result.max_abs_difference(j),
                     dde_history_round_up(
                         dde_history_max_abs(difference)
                         + 128 * std::numeric_limits<long double>::epsilon()
                               * roundoff_scale));
      result.max_abs_value(j)
          = std::max(result.max_abs_value(j),
                     dde_history_round_up(std::max(dde_history_max_abs(a),
                                                   dde_history_max_abs(b))));
    }
    t = next;
  }

  // Include all action states, not just the first/last limits of each piece.
  // The counters also serve as forward-only cursors for smooth opposite sides.
  ci = 0;
  pi = 0;
  size_t cp = 0, pp = 0;
  auto smooth_value = [](const dde_history_snapshot& window, size_t& cursor,
                         double time, const Eigen::VectorXd& dt) {
    while (cursor + 1 < window.pieces_.size()
           && window.pieces_[cursor + 1].begin <= time) {
      ++cursor;
    }
    Eigen::VectorXd z(window.size_);
    for (size_t j = 0; j < window.size_; ++j) {
      z(j) = dde_history_rebase(window.pieces_.at(cursor), j, time, 0,
                                window.num_states_, dt)[0];
    }
    return z;
  };
  while (ci < current.limits_.size() || pi < previous.limits_.size()) {
    const double ct = ci < current.limits_.size()
                          ? current.limits_[ci].time
                          : std::numeric_limits<double>::infinity();
    const double pt = pi < previous.limits_.size()
                          ? previous.limits_[pi].time + translation.shift
                          : std::numeric_limits<double>::infinity();
    const double time = std::min(ct, pt);
    size_t ce = ci, pe = pi;
    while (ce < current.limits_.size() && current.limits_[ce].time == time) {
      ++ce;
    }
    while (pe < previous.limits_.size()
           && previous.limits_[pe].time + translation.shift == time) {
      ++pe;
    }
    const size_t nc = ce - ci, np = pe - pi;
    result.matching_actions &= nc == np;
    Eigen::VectorXd a, b;
    if (nc == 0) {
      a = smooth_value(current, cp, time, cdt);
    }
    if (np == 0) {
      b = smooth_value(previous, pp, time - translation.shift, pdt);
    }
    for (size_t k = 0; k < std::max(nc, np); ++k) {
      if (nc != 0) {
        a = current.phase_value(current.limits_[ci + std::min(k, nc - 1)], cdt);
      }
      if (np != 0) {
        b = previous.phase_value(previous.limits_[pi + std::min(k, np - 1)],
                                 pdt);
      }
      include(a, b);
    }
    ci = ce;
    pi = pe;
  }
  return result;
}

}  // namespace internal
}  // namespace math
}  // namespace stan

#endif
