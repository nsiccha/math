#include <stan/math/prim.hpp>
#include <test/unit/math/prim/functor/dde_test_functors.hpp>
#include <test/unit/util.hpp>
#include <gtest/gtest.h>
#include <algorithm>
#include <functional>
#include <stdexcept>
#include <limits>
#include <vector>

namespace {

using stan::math::coupled_dde_system;
using stan::math::internal::compare_history;
using stan::math::internal::dde_breakpoints;
using stan::math::internal::dde_history_side;
using stan::math::internal::dde_retard_integrator;
using stan::test::dde::dosing_rhs;
using stan::test::dde::dosing_schedule;
using stan::test::dde::run_dosing_schedule;
using stan::test::dde::scalar_lag_rhs;
using stan::test::dde::unit_jump_lag_exact;

using scalar_system
    = coupled_dde_system<scalar_lag_rhs, double, Eigen::VectorXd, double>;
using dosing_system = coupled_dde_system<dosing_rhs, double, Eigen::VectorXd,
                                         std::vector<double>>;

Eigen::VectorXd vec(std::initializer_list<double> values) {
  Eigen::VectorXd v(values.size());
  int i = 0;
  for (double x : values) {
    v(i++) = x;
  }
  return v;
}

std::vector<Eigen::VectorXd> collect(dde_retard_integrator<scalar_system>& it,
                                     double t1, const std::vector<double>& ts) {
  std::vector<Eigen::VectorXd> out;
  it.advance_to(t1, ts,
                [&](size_t, const Eigen::VectorXd& z) { out.push_back(z); });
  return out;
}

// A system that counts the evaluations of its right hand side.
template <typename System>
struct counting_system {
  const System& system;
  size_t count = 0;

  size_t size() const { return system.size(); }
  size_t num_states() const { return system.num_states(); }
  size_t num_lag_derivatives() const { return system.num_lag_derivatives(); }
  Eigen::MatrixXd delay_sensitivities() const {
    return system.delay_sensitivities();
  }
  void operator()(double t, const Eigen::VectorXd& z,
                  const Eigen::MatrixXd& z_lag,
                  const Eigen::MatrixXd& z_lag_deriv, Eigen::VectorXd& dz_dt) {
    ++count;
    system(t, z, z_lag, z_lag_deriv, dz_dt);
  }
};

// Analytic y(t) = a*t + b*t^2; the delay is unused but defines the window.
struct history_polynomial_system {
  double a = 0;
  double b = 0;
  size_t size() const { return 1; }
  size_t num_states() const { return 1; }
  size_t num_lag_derivatives() const { return 0; }
  Eigen::MatrixXd delay_sensitivities() const { return Eigen::MatrixXd(0, 1); }
  void operator()(double t, const Eigen::VectorXd&, const Eigen::MatrixXd&,
                  const Eigen::MatrixXd&, Eigen::VectorXd& dz) const {
    dz(0) = a + 2 * b * t;
  }
};

struct history_delayed_pulse_system {
  size_t size() const { return 2; }
  size_t num_states() const { return 2; }
  size_t num_lag_derivatives() const { return 0; }
  Eigen::MatrixXd delay_sensitivities() const { return Eigen::MatrixXd(0, 1); }
  void operator()(double, const Eigen::VectorXd& z, const Eigen::MatrixXd& lag,
                  const Eigen::MatrixXd&, Eigen::VectorXd& dz) const {
    dz(0) = -100 * z(0);
    dz(1) = -z(1) + lag(0, 0);
  }
};

}  // namespace

TEST(dde_retard_integrator_prim, history_polynomial_extrema) {
  using stan::math::internal::dde_history_max_abs;
  EXPECT_DOUBLE_EQ(dde_history_max_abs({{0, 0, 0, 0, 0}}), 0);
  EXPECT_NEAR(dde_history_max_abs({{-2, 0, 0, 0, 0}}), 2, 1e-14);
  EXPECT_NEAR(dde_history_max_abs({{0, 1, 0, 0, 0}}), 1, 1e-14);
  EXPECT_NEAR(dde_history_max_abs({{0, 1, -1, 0, 0}}), 0.25, 1e-14);
  EXPECT_NEAR(dde_history_max_abs({{0, 0, 1, -2, 1}}), 0.0625, 1e-14);
  EXPECT_NEAR(dde_history_max_abs({{0, 1, -1, 0, 1e-30}}), 0.25, 1e-14);
  // Two equal interior maxima, with a stationary minimum between them.
  // 1 - (4*x - 1)^2 * (4*x - 3)^2 has |minimum| = 8 at either endpoint.
  EXPECT_NEAR(dde_history_max_abs({{-8, 96, -352, 512, -256}}), 8, 1e-12);
  EXPECT_THROW(
      dde_history_max_abs(
          {{0, 0, 0, 0, std::numeric_limits<long double>::infinity()}}),
      std::domain_error);
}

TEST(dde_retard_integrator_prim,
     history_detects_interior_difference_on_unequal_meshes) {
  history_polynomial_system hump{1, -1}, zero;
  dde_retard_integrator<history_polynomial_system> a("history", hump, {1},
                                                     1e-11, 1e-11, 100000);
  dde_retard_integrator<history_polynomial_system> b("history", zero, {1},
                                                     1e-11, 1e-11, 100000);
  a.start(0, vec({0}), vec({0}));
  b.start(0, vec({0}), vec({0}));
  a.advance_to(0.125);
  a.advance_to(0.625);
  a.advance_to(1);
  b.advance_to(1);
  const auto ah = a.snapshot_history();
  const auto bh = b.snapshot_history();
  EXPECT_NE(ah.num_pieces(), bh.num_pieces());
  EXPECT_NEAR(a.state()(0), b.state()(0), 1e-12);
  const auto difference = compare_history(ah, bh);
  EXPECT_NEAR(difference.max_abs_difference(0), 0.25, 1e-11);
  EXPECT_NEAR(difference.max_abs_value(0), 0.25, 1e-11);
  EXPECT_EQ(difference.current_integrated_duration, 1);
  EXPECT_LT(compare_history(ah, ah).max_abs_difference.maxCoeff(), 1e-14);
  dde_retard_integrator<history_polynomial_system> c("history", hump, {1},
                                                     1e-11, 1e-11, 100000);
  c.start(0, vec({0}), vec({0}));
  c.advance_to(0.375);
  c.advance_to(1);
  EXPECT_LT(compare_history(ah, c.snapshot_history()).max_abs_difference(0),
            1e-11);
}

TEST(dde_retard_integrator_prim, history_resolves_displaced_jumps) {
  history_polynomial_system system;
  dde_retard_integrator<history_polynomial_system> a("history", system, {1},
                                                     1e-10, 1e-10, 100000);
  dde_retard_integrator<history_polynomial_system> b("history", system, {1},
                                                     1e-10, 1e-10, 100000);
  a.start(0, vec({0}), vec({0}));
  b.start(0, vec({0}), vec({0}));
  a.advance_to(0.5);
  b.advance_to(0.500001);
  a.jump(vec({1}), Eigen::VectorXd());
  b.jump(vec({1}), Eigen::VectorXd());
  a.advance_to(1);
  b.advance_to(1);
  EXPECT_EQ(a.state()(0), b.state()(0));
  EXPECT_NEAR(compare_history(a.snapshot_history(), b.snapshot_history())
                  .max_abs_difference(0),
              1, 1e-12);
}

TEST(dde_retard_integrator_prim, history_owns_initial_and_integrated_values) {
  auto saved = [] {
    history_polynomial_system system{1, 0};
    dde_retard_integrator<history_polynomial_system> it("history", system, {1},
                                                        1e-10, 1e-10, 100000);
    it.start(0, vec({2}), vec({-1}));
    it.advance_to(0.5);
    auto history = it.snapshot_history();
    it.jump(vec({10}), Eigen::VectorXd());
    it.advance_to(2);
    it.start(8, vec({100}), vec({99}));
    return history;
  }();
  EXPECT_EQ(saved.begin(), -0.5);
  EXPECT_EQ(saved.end(), 0.5);
  EXPECT_EQ(saved.integrated_begin(), 0);
  EXPECT_EQ(saved.integrated_duration(), 0.5);
  EXPECT_EQ(saved.value(-0.25)(0), -1);
  EXPECT_EQ(saved.value(0, dde_history_side::left)(0), -1);
  EXPECT_EQ(saved.value(0, dde_history_side::right)(0), 2);
  EXPECT_NEAR(saved.value(0.25)(0), 2.25, 1e-12);
  EXPECT_NEAR(saved.value(0.5)(0), 2.5, 1e-12);
  EXPECT_THROW(saved.value(-0.6), std::domain_error);
  EXPECT_THROW(saved.value(0.6), std::domain_error);
}

TEST(dde_retard_integrator_prim,
     history_keeps_ordered_actions_and_boundary_limits) {
  history_polynomial_system system;
  dde_retard_integrator<history_polynomial_system> a("history", system, {1},
                                                     1e-10, 1e-10, 100000);
  dde_retard_integrator<history_polynomial_system> b("history", system, {1},
                                                     1e-10, 1e-10, 100000);
  a.start(0, vec({1}), vec({1}));
  b.start(0, vec({1}), vec({1}));
  a.jump(vec({2}), Eigen::VectorXd());
  a.jump(vec({-2}), Eigen::VectorXd());
  auto at_end = a.snapshot_history();
  ASSERT_EQ(at_end.limits().size(), 3);
  EXPECT_EQ(at_end.limits()[0].state(0), 1);
  EXPECT_EQ(at_end.limits()[1].state(0), 3);
  EXPECT_EQ(at_end.limits()[2].state(0), 1);
  EXPECT_EQ(compare_history(at_end, b.snapshot_history()).max_abs_difference(0),
            2);
  a.advance_to(1);
  b.advance_to(1);
  const auto at_begin = a.snapshot_history();
  EXPECT_EQ(at_begin.begin(), 0);
  EXPECT_EQ(at_begin.limits()[1].state(0), 3);
  const auto difference = compare_history(at_begin, b.snapshot_history());
  EXPECT_EQ(difference.max_abs_difference(0), 2);
  EXPECT_FALSE(difference.matching_actions);
  // Advancing evicts the actions, without changing either saved value.
  for (int k = 1; k <= 150; ++k) {
    a.advance_to(1 + k * 0.125);
    a.jump(vec({1}), Eigen::VectorXd());
  }
  const auto bounded = a.snapshot_history();
  EXPECT_LE(bounded.limits().size(), 18);
  EXPECT_LT(bounded.num_pieces(), 200);
  EXPECT_EQ(at_begin.limits()[1].state(0), 3);
  EXPECT_EQ(at_end.limits()[1].state(0), 3);
}

TEST(dde_retard_integrator_prim,
     history_delayed_response_is_not_endpoint_convergence) {
  history_delayed_pulse_system system;
  dde_retard_integrator<history_delayed_pulse_system> it(
      "history", system, {10}, 1e-10, 1e-10, 100000);
  it.start(0, vec({0, 0}), vec({0, 0}));
  it.jump(vec({1, 0}), Eigen::VectorXd());
  it.advance_to(1);
  auto previous = it.snapshot_history();
  const Eigen::VectorXd first = it.state();
  it.jump(vec({1, 0}), Eigen::VectorXd());
  it.advance_to(2);
  EXPECT_LT((it.state() - first).cwiseAbs().maxCoeff(), 1e-8);
  stan::math::internal::dde_history_translation shift;
  shift.shift = 1;
  auto early = compare_history(it.snapshot_history(), previous, shift);
  EXPECT_GT(early.max_abs_difference(0), 0.9);
  EXPECT_EQ(early.previous_integrated_duration, 1);
  EXPECT_EQ(early.current_integrated_duration, 2);
  for (int period = 2; period < 80; ++period) {
    previous = it.snapshot_history();
    it.jump(vec({1, 0}), Eigen::VectorXd());
    it.advance_to(period + 1);
  }
  const auto settled = compare_history(it.snapshot_history(), previous, shift);
  EXPECT_EQ(settled.current_integrated_duration, 10);
  EXPECT_EQ(settled.previous_integrated_duration, 10);
  EXPECT_LT(settled.max_abs_difference.maxCoeff(), 1e-7);
  EXPECT_NEAR(it.state()(1), (1 / std::expm1(1.0) - 1 / std::expm1(100.0)) / 99,
              1e-8);
}

TEST(dde_retard_integrator_prim,
     history_rejects_missing_coverage_and_invalid_queries) {
  history_polynomial_system system;
  dde_retard_integrator<history_polynomial_system> it("history", system, {1},
                                                      1e-10, 1e-10, 100000);
  EXPECT_THROW(it.snapshot_history(), std::domain_error);
  it.start(0, vec({0}), vec({0}));
  const auto before = it.snapshot_history();
  it.advance_to(1);
  const auto after = it.snapshot_history();
  EXPECT_THROW(compare_history(after, before), std::domain_error);
  EXPECT_THROW(before.value(0, dde_history_side::right, vec({1})),
               std::invalid_argument);
  EXPECT_THROW(before.value(std::numeric_limits<double>::quiet_NaN()),
               std::domain_error);
}

// The breakpoints of a source u are u + sum_j k_j tau_j, 1 <= sum_j k_j <= 5,
// up to the end time; there are none of higher order (the last one is
// 0.5 + 5 * 2.5).
TEST(dde_retard_integrator_prim, breakpoints_of_a_source) {
  const std::vector<double> tau{1.0, 2.5};
  dde_breakpoints breakpoints(tau);
  breakpoints.add_source(0.5);
  const double tol = 1e-12;
  std::vector<double> got;
  double x = 0;
  while (x < 20) {
    x = breakpoints.next(x, 20, tol);
    got.push_back(x);
  }
  const std::vector<double> expected{1.5, 2.5,  3.0,  3.5,  4.0,  4.5, 5.0,
                                     5.5, 6.0,  6.5,  7.0,  7.5,  8.0, 8.5,
                                     9.0, 10.0, 10.5, 11.5, 13.0, 20.0};
  ASSERT_EQ(got.size(), expected.size());
  for (size_t i = 0; i < expected.size(); ++i) {
    EXPECT_NEAR(got[i], expected[i], 1e-14) << i;
  }
}

// Small exhaustive oracle for the documented breakpoint set, independent of
// the lazy iterator. This deliberately runs only with a few delays.
TEST(dde_retard_integrator_prim, lazy_breakpoints_match_exhaustive_set) {
  const double t0 = -0.25;
  const double end = 7.0;
  const double tol = 1e-12;
  for (const std::vector<double>& tau :
       std::vector<std::vector<double>>{{0.6}, {0.6, 1.1}, {1.1, 0.6},
                                        {0.5, 1.25, 2.0}, {0.4, 0.4, 0.7}}) {
    std::vector<double> expected;
    for (double delay : tau) {
      for (int k = 1; t0 + k * delay <= end; ++k) {
        expected.push_back(t0 + k * delay);
      }
    }
    std::function<void(double, size_t, int, double, int)> enumerate
        = [&](double source, size_t j, int order, double sum, int nonzero) {
            if (j == tau.size()) {
              if (order > 0 && (source != t0 || nonzero > 1)) {
                expected.push_back(source + sum);
              }
              return;
            }
            for (int k = 0; order + k <= 5; ++k) {
              enumerate(source, j + 1, order + k, sum + k * tau[j],
                        nonzero + (k > 0));
            }
          };
    dde_breakpoints breakpoints(tau);
    breakpoints.restart(t0);
    enumerate(t0, 0, 0, 0.0, 0);
    for (double source : {0.35, 1.35}) {
      breakpoints.add_source(source);
      enumerate(source, 0, 0, 0.0, 0);
    }
    std::sort(expected.begin(), expected.end());
    double x = t0;
    // Extending the horizon must preserve the pending combinations.
    for (double horizon : {0.1, 0.9, 2.1, end}) {
      while (x < horizon) {
        const auto first = std::upper_bound(expected.begin(), expected.end(),
                                            x + tol);
        double want = first == expected.end() ? horizon
                                              : std::min(horizon, *first);
        if (horizon - want <= tol) {
          want = horizon;
        }
        const double got = breakpoints.next(x, horizon, tol);
        ASSERT_GT(got, x);
        EXPECT_NEAR(got, want, tol);
        x = got;
      }
    }
  }
}

TEST(dde_retard_integrator_prim, lazy_breakpoints_reset_and_new_source) {
  const std::vector<double> tau{1.0, 2.5};
  dde_breakpoints breakpoints(tau);
  breakpoints.restart(0.0);
  EXPECT_EQ(breakpoints.next(0.0, 0.25, 1e-12), 0.25);
  breakpoints.add_source(0.25);
  EXPECT_EQ(breakpoints.next(0.25, 2.0, 1e-12), 1.0);
  EXPECT_EQ(breakpoints.next(1.0, 2.0, 1e-12), 1.25);
  breakpoints.restart(4.0);
  EXPECT_EQ(breakpoints.next(4.0, 10.0, 1e-12), 5.0);
  EXPECT_EQ(breakpoints.next(5.0, 10.0, 1e-12), 6.0);
  EXPECT_EQ(breakpoints.next(6.0, 10.0, 1e-12), 6.5);
}

TEST(dde_retard_integrator_prim, lazy_breakpoints_merge_at_horizon) {
  const std::vector<double> tau{1.0, 1.0 + 1e-13, 1.5};
  dde_breakpoints breakpoints(tau);
  breakpoints.add_source(0.0);
  EXPECT_EQ(breakpoints.next(0.0, 1.0 + 5e-13, 1e-12), 1.0 + 5e-13);
  EXPECT_EQ(breakpoints.next(1.0 + 5e-13, 2.0, 1e-12), 1.5);
}

TEST(dde_retard_integrator_prim, many_delays_beyond_horizon) {
  std::vector<double> tau;
  for (int i = 0; i < 32; ++i) {
    tau.push_back(2.0 + i);
  }
  dde_breakpoints breakpoints(tau);
  breakpoints.restart(0.0);
  breakpoints.add_source(0.25);
  EXPECT_EQ(breakpoints.next(0.0, 0.5, 1e-12), 0.5);
  // The unexpanded sources must still be there when the horizon grows.
  EXPECT_EQ(breakpoints.next(0.5, 3.0, 1e-12), 2.0);
  EXPECT_EQ(breakpoints.next(2.0, 3.0, 1e-12), 2.25);
}

TEST(dde_retard_integrator_prim, repeated_delays_share_breakpoints) {
  const std::vector<double> tau(32, 0.5);
  dde_breakpoints initial(tau);
  initial.restart(0.0);
  dde_breakpoints source(tau);
  source.add_source(0.0);
  for (int k = 1; k <= 5; ++k) {
    EXPECT_EQ(initial.next((k - 1) * 0.5, 4.0, 1e-12), k * 0.5);
    EXPECT_EQ(source.next((k - 1) * 0.5, 4.0, 1e-12), k * 0.5);
  }
  EXPECT_EQ(initial.next(2.5, 4.0, 1e-12), 3.0);
  EXPECT_EQ(source.next(2.5, 4.0, 1e-12), 4.0);
}

// No lag leaves the initial history on this interval, so y' is constant.
// This also checks that normalizing the breakpoint delays does not change
// the original lag columns supplied to the system.
TEST(dde_retard_integrator_prim, many_delay_short_horizon_solution) {
  stan::test::dde::shape_check_rhs f;
  const Eigen::VectorXd y0 = vec({1.0});
  const Eigen::VectorXd tau_vec = Eigen::VectorXd::Constant(32, 2.0);
  using system_type = coupled_dde_system<stan::test::dde::shape_check_rhs,
                                         double, Eigen::VectorXd, int>;
  const int num_delays = 32;
  system_type system(f, y0, tau_vec, nullptr, num_delays);
  dde_retard_integrator<system_type> it("many_delays", system,
                                      std::vector<double>(32, 2.0), 1e-10,
                                      1e-10, 100000);
  it.start(0.0, y0, y0);
  it.advance_to(0.5);
  EXPECT_NEAR(it.state()(0), 0.5, 1e-10);
}

// y' = -a y(t - tau) with history 0 and a unit jump at t = 0, against the
// method of steps.
TEST(dde_retard_integrator_prim, unit_jump_matches_exact_solution) {
  const double a = 0.7;
  const double tau = 0.8;
  scalar_lag_rhs f;
  const Eigen::VectorXd y0 = vec({0.0});
  const Eigen::VectorXd tau_vec = vec({tau});
  scalar_system system(f, y0, tau_vec, nullptr, a);
  dde_retard_integrator<scalar_system> it("unit_jump", system, {tau}, 1e-10,
                                          1e-10, 100000);
  it.start(0.0, y0, y0);
  it.jump(vec({1.0}), Eigen::VectorXd());
  const std::vector<double> ts{0.3, 0.8, 1.0, 1.2, 1.6, 2.0, 2.4, 3.0, 4.5};
  const auto out = collect(it, ts.back(), ts);
  ASSERT_EQ(out.size(), ts.size());
  for (size_t i = 0; i < ts.size(); ++i) {
    double y, dy_da, dy_dtau;
    unit_jump_lag_exact(ts[i], a, tau, y, dy_da, dy_dtau);
    EXPECT_NEAR(out[i](0), y, 1e-9) << ts[i];
  }
  EXPECT_EQ(it.time(), ts.back());
  EXPECT_EQ(it.state()(0), out.back()(0));
}

// A history different from the initial state is the same as a jump at t0.
TEST(dde_retard_integrator_prim, initial_history_is_a_jump_at_t0) {
  scalar_lag_rhs f;
  const Eigen::VectorXd zero = vec({0.0});
  const Eigen::VectorXd tau_vec = vec({0.8});
  scalar_system system(f, zero, tau_vec, nullptr, 0.7);
  const std::vector<double> ts{0.5, 1.0, 2.0, 3.5};

  dde_retard_integrator<scalar_system> by_history("by_history", system, {0.8},
                                                  1e-8, 1e-8, 100000);
  by_history.start(0.0, vec({1.0}), zero);
  const auto a = collect(by_history, ts.back(), ts);

  dde_retard_integrator<scalar_system> by_jump("by_jump", system, {0.8}, 1e-8,
                                               1e-8, 100000);
  by_jump.start(0.0, zero, zero);
  by_jump.jump(vec({1.0}), Eigen::VectorXd());
  const auto b = collect(by_jump, ts.back(), ts);

  ASSERT_EQ(a.size(), b.size());
  for (size_t i = 0; i < a.size(); ++i) {
    EXPECT_EQ(a[i](0), b[i](0));
  }
}

// The dosing schedule (a bolus, an infusion and a second bolus, two delays)
// against DelayDiffEq.jl, MethodOfSteps(Vern9()) with reltol = abstol =
// 1e-13, the doses as callbacks and the infusion rate switched by callbacks,
// and tstops at the events and their propagation u + k1 tau1 + k2 tau2
// (1 <= k1 + k2 <= 5); it agrees with the solve at 1e-11 to 6e-11.
TEST(dde_retard_integrator_prim, dosing_schedule_matches_delaydiffeq) {
  const std::vector<double> ts{0.2, 0.9, 1.6, 2.0, 2.6, 3.4,
                               4.0, 4.6, 5.5, 7.0, 9.0};
  const std::vector<std::vector<double>> reference{
      {0.0, 0.0},
      {1.557601566142812, 0.0},
      {1.2927055741851985, 0.0},
      {1.783454795948826, 0.17062075492817208},
      {1.8007748315744438, 0.4305931039337163},
      {2.025826221078808, 0.8121965134435846},
      {1.500768976509955, 0.968805212135372},
      {1.111797002832432, 1.1396590838264529},
      {0.7089130678946689, 1.2552655295407777},
      {0.33486682207446233, 1.0300244203378106},
      {0.12319061937161065, 0.5526211765881972}};
  double rate = 0;
  dosing_rhs f{&rate};
  const Eigen::VectorXd y0 = vec({0.0, 0.0});
  const std::vector<double> tau{1.3, 2.1};
  const Eigen::VectorXd tau_vec = vec({1.3, 2.1});
  const std::vector<double> theta{0.5, 0.9};
  dosing_system system(f, y0, tau_vec, nullptr, theta);
  const auto out
      = run_dosing_schedule(system, rate, tau, dosing_schedule(), ts, 1e-10);
  ASSERT_EQ(out.size(), ts.size());
  for (size_t i = 0; i < ts.size(); ++i) {
    for (int n = 0; n < 2; ++n) {
      EXPECT_NEAR(out[i](n), reference[i][n], 1e-8) << ts[i] << " " << n;
    }
  }
}

// Stopping at intermediate times only changes the result within the
// tolerance.
TEST(dde_retard_integrator_prim, advance_in_parts_matches_one_call) {
  scalar_lag_rhs f;
  const Eigen::VectorXd y0 = vec({1.0});
  const Eigen::VectorXd tau_vec = vec({0.6});
  scalar_system system(f, y0, tau_vec, nullptr, 1.1);
  const std::vector<double> ts{0.5, 1.7, 2.9, 4.1, 6.0};

  dde_retard_integrator<scalar_system> whole("whole", system, {0.6}, 1e-12,
                                             1e-12, 100000);
  whole.start(0.0, y0, y0);
  const auto a = collect(whole, ts.back(), ts);

  dde_retard_integrator<scalar_system> parts("parts", system, {0.6}, 1e-12,
                                             1e-12, 100000);
  parts.start(0.0, y0, y0);
  std::vector<Eigen::VectorXd> b = collect(parts, 1.0, {0.5});
  parts.advance_to(1.33);
  for (const auto& z : collect(parts, 3.5, {1.7, 2.9})) {
    b.push_back(z);
  }
  for (const auto& z : collect(parts, 6.0, {4.1, 6.0})) {
    b.push_back(z);
  }
  ASSERT_EQ(a.size(), b.size());
  for (size_t i = 0; i < a.size(); ++i) {
    EXPECT_NEAR(a[i](0), b[i](0), 1e-10) << ts[i];
  }
}

// start() again forgets the history: the result is that of a new integrator.
TEST(dde_retard_integrator_prim, restart_forgets_the_history) {
  scalar_lag_rhs f;
  const Eigen::VectorXd y0 = vec({1.0});
  const Eigen::VectorXd tau_vec = vec({0.6});
  scalar_system system(f, y0, tau_vec, nullptr, 1.1);
  const std::vector<double> ts{2.5, 3.0, 4.2};

  dde_retard_integrator<scalar_system> restarted("restarted", system, {0.6},
                                                 1e-8, 1e-8, 100000);
  restarted.start(0.0, y0, y0);
  restarted.advance_to(2.0);
  const Eigen::VectorXd z = restarted.state();
  restarted.start(2.0, z, vec({0.25}));
  const auto a = collect(restarted, ts.back(), ts);

  dde_retard_integrator<scalar_system> fresh("fresh", system, {0.6}, 1e-8, 1e-8,
                                             100000);
  fresh.start(2.0, z, vec({0.25}));
  const auto b = collect(fresh, ts.back(), ts);

  ASSERT_EQ(a.size(), b.size());
  for (size_t i = 0; i < a.size(); ++i) {
    EXPECT_EQ(a[i](0), b[i](0));
  }
}

// derivative() is y' = -a y(t - tau) at the current time, for the unit jump
// at t = 0 against the method of steps. At t = tau it is the right limit -a
// (the left limit is 0).
TEST(dde_retard_integrator_prim, derivative_matches_exact_solution) {
  const double a = 0.7;
  const double tau = 0.8;
  scalar_lag_rhs f;
  const Eigen::VectorXd y0 = vec({0.0});
  const Eigen::VectorXd tau_vec = vec({tau});
  scalar_system system(f, y0, tau_vec, nullptr, a);
  dde_retard_integrator<scalar_system> it("derivative", system, {tau}, 1e-10,
                                          1e-10, 100000);
  it.start(0.0, y0, y0);
  EXPECT_EQ(it.derivative()(0), 0.0);
  it.jump(vec({1.0}), Eigen::VectorXd());
  EXPECT_EQ(it.derivative()(0), 0.0);
  it.advance_to(tau);
  EXPECT_NEAR(it.derivative()(0), -a, 1e-12);
  for (double t : {1.0, 1.2, 1.6, 2.0, 2.4, 3.0, 4.5}) {
    it.advance_to(t);
    double y, dy_da, dy_dtau;
    unit_jump_lag_exact(t - tau, a, tau, y, dy_da, dy_dtau);
    EXPECT_NEAR(it.derivative()(0), -a * y, 1e-9) << t;
  }
}

// After a jump and after a change of the right hand side, derivative() is the
// right limit: x1' = -k x1 + rate with the new x1 and the new rate, while
// x2', which depends on neither, is unchanged.
TEST(dde_retard_integrator_prim, derivative_is_the_right_limit) {
  double rate = 0;
  dosing_rhs f{&rate};
  const Eigen::VectorXd y0 = vec({0.0, 0.0});
  const std::vector<double> tau{1.3, 2.1};
  const Eigen::VectorXd tau_vec = vec({1.3, 2.1});
  const double k = 0.5;
  const std::vector<double> theta{k, 0.9};
  dosing_system system(f, y0, tau_vec, nullptr, theta);
  dde_retard_integrator<dosing_system> it("right_limit", system, tau, 1e-10,
                                          1e-10, 100000);
  it.start(0.0, y0, y0);
  it.jump(vec({2.0, 0.0}), Eigen::VectorXd());
  it.advance_to(1.5);
  const Eigen::VectorXd before_jump = it.derivative();
  EXPECT_DOUBLE_EQ(before_jump(0), -k * it.state()(0));
  it.jump(vec({1.0, 0.0}), Eigen::VectorXd());
  const Eigen::VectorXd after_jump = it.derivative();
  EXPECT_DOUBLE_EQ(after_jump(0), -k * it.state()(0));
  EXPECT_DOUBLE_EQ(after_jump(0) - before_jump(0), -k * 1.0);
  EXPECT_EQ(after_jump(1), before_jump(1));
  it.change_rhs(Eigen::VectorXd(), [&] { rate = 2.0; });
  const Eigen::VectorXd after_change = it.derivative();
  EXPECT_DOUBLE_EQ(after_change(0), -k * it.state()(0) + 2.0);
  EXPECT_EQ(after_change(1), after_jump(1));
}

// derivative() is the first stage of the next step: calling it (repeatedly)
// after start(), after events and after advance_to() changes neither the
// solution nor the number of evaluations of the right hand side.
TEST(dde_retard_integrator_prim, derivative_costs_no_evaluation) {
  double rate = 0;
  dosing_rhs f{&rate};
  const Eigen::VectorXd y0 = vec({0.0, 0.0});
  const std::vector<double> tau{1.3, 2.1};
  const Eigen::VectorXd tau_vec = vec({1.3, 2.1});
  const std::vector<double> theta{0.5, 0.9};
  dosing_system system(f, y0, tau_vec, nullptr, theta);
  const std::vector<double> ts{2.6, 3.4, 4.0, 6.0};

  auto run = [&](bool read, size_t& count) {
    counting_system<dosing_system> counted{system};
    dde_retard_integrator<counting_system<dosing_system>> it(
        "costs", counted, tau, 1e-10, 1e-10, 100000);
    auto touch = [&] {
      if (read) {
        it.derivative();
        const size_t evaluations = counted.count;
        it.derivative();
        EXPECT_EQ(counted.count, evaluations);
      }
    };
    rate = 0;
    it.start(0.0, y0, y0);
    touch();
    it.advance_to(0.4);
    touch();
    it.advance_to(1.3);
    it.jump(vec({2.0, 0.0}), Eigen::VectorXd());
    touch();
    it.advance_to(1.5);
    it.change_rhs(Eigen::VectorXd(), [&] { rate = 2.0; });
    touch();
    std::vector<Eigen::VectorXd> out;
    it.advance_to(ts.back(), ts,
                  [&](size_t, const Eigen::VectorXd& z) { out.push_back(z); });
    touch();
    count = counted.count;
    return out;
  };
  size_t count_plain = 0;
  size_t count_read = 0;
  const auto plain = run(false, count_plain);
  const auto read = run(true, count_read);
  // after the end, derivative() is the last stage of the last step
  EXPECT_EQ(count_read, count_plain);
  ASSERT_EQ(plain.size(), read.size());
  for (size_t i = 0; i < plain.size(); ++i) {
    EXPECT_EQ(plain[i](0), read[i](0)) << ts[i];
    EXPECT_EQ(plain[i](1), read[i](1)) << ts[i];
  }
}

TEST(dde_retard_integrator_prim, errors) {
  scalar_lag_rhs f;
  const Eigen::VectorXd y0 = vec({1.0});
  const Eigen::VectorXd tau_vec = vec({0.6});
  scalar_system system(f, y0, tau_vec, nullptr, 1.1);
  dde_retard_integrator<scalar_system> it("errors", system, {0.6}, 1e-8, 1e-8,
                                          100000);
  EXPECT_THROW_MSG(it.advance_to(1.0), std::domain_error,
                   "advance_to called before start");
  EXPECT_THROW_MSG(it.derivative(), std::domain_error,
                   "derivative called before start");
  EXPECT_THROW_MSG(it.start(0.0, vec({1.0, 2.0}), y0), std::invalid_argument,
                   "state");
  EXPECT_THROW_MSG(it.start(0.0, y0, vec({1.0, 2.0})), std::invalid_argument,
                   "history");
  it.start(0.0, y0, y0);
  it.advance_to(1.0);
  it.advance_to(1.0);
  EXPECT_EQ(it.time(), 1.0);
  EXPECT_THROW_MSG(it.advance_to(0.5), std::domain_error, "end time");
  EXPECT_THROW_MSG(it.jump(vec({1.0, 2.0}), Eigen::VectorXd()),
                   std::invalid_argument, "state jump");
  EXPECT_THROW_MSG(it.jump(vec({1.0}), vec({1.0})), std::invalid_argument,
                   "time sensitivities");
}
