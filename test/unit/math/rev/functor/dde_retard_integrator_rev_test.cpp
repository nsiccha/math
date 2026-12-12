#include <stan/math/rev.hpp>
#include <test/unit/math/prim/functor/dde_test_functors.hpp>
#include <test/unit/math/rev/util.hpp>
#include <test/unit/util.hpp>
#include <gtest/gtest.h>
#include <cmath>
#include <vector>

namespace {

using stan::math::coupled_dde_system;
using stan::math::var;
using stan::math::internal::compare_history;
using stan::math::internal::dde_history_side;
using stan::math::internal::dde_retard_integrator;
using stan::test::dde::dosing_rhs;
using stan::test::dde::dosing_schedule;
using stan::test::dde::run_dosing_schedule;
using stan::test::dde::scalar_lag_rhs;
using stan::test::dde::unit_jump_lag_exact;

using vector_v = Eigen::Matrix<var, Eigen::Dynamic, 1>;

Eigen::VectorXd vec(std::initializer_list<double> values) {
  Eigen::VectorXd v(values.size());
  int i = 0;
  for (double x : values) {
    v(i++) = x;
  }
  return v;
}

struct history_quadratic_rhs {
  bool moving_origin = true;
  double fixed_origin = 0;
  template <typename T_t, typename T_y, typename T_lag, typename T_p>
  Eigen::Matrix<stan::return_type_t<T_t, T_y, T_lag, T_p>, Eigen::Dynamic, 1>
  operator()(const T_t& t, const T_y&, const T_lag&, std::ostream*,
             const T_p& p) const {
    Eigen::Matrix<stan::return_type_t<T_t, T_y, T_lag, T_p>, Eigen::Dynamic, 1>
        out(1);
    out(0) = 2 * (t - (moving_origin ? p : T_p(fixed_origin)));
    return out;
  }
};

// y(t,p) = (t-p)^2. The returned history owns doubles only, after both the
// system and the nested autodiff arena have been destroyed.
stan::math::internal::dde_history_snapshot quadratic_history(double p_value,
                                                             bool moving_origin
                                                             = true) {
  stan::math::nested_rev_autodiff nested;
  history_quadratic_rhs rhs{moving_origin, p_value};
  var p = p_value;
  const Eigen::VectorXd y0 = vec({p_value * p_value});
  const Eigen::VectorXd tau = vec({1});
  using system_t
      = coupled_dde_system<history_quadratic_rhs, double, Eigen::VectorXd, var>;
  system_t system(rhs, y0, tau, nullptr, p);
  dde_retard_integrator<system_t> it("history", system, {1}, 1e-12, 1e-12,
                                     100000);
  const auto initial
      = vec({p_value * p_value, moving_origin ? 2 * p_value : 0});
  it.start(0, initial, initial);
  it.advance_to(p_value + 1);
  return it.snapshot_history();
}

// A dose must precede the first evaluation. For the crossing test, zero
// is outside the domain of the lagged argument as well.
struct positive_state_rhs {
  int& calls;
  bool positive_lag = false;

  template <typename T_t, typename T_y, typename T_lag, typename T_p>
  auto operator()(const T_t&, const T_y& y, const T_lag& lag, std::ostream*,
                  const T_p& p) const {
    ++calls;
    stan::math::check_positive("positive_state_rhs", "y", y(0));
    if (positive_lag) {
      stan::math::check_positive("positive_state_rhs", "lag", lag(0, 0));
    }
    Eigen::Matrix<stan::return_type_t<T_t, T_y, T_lag, T_p>, Eigen::Dynamic, 1>
        out(1);
    out(0) = p * (1 + lag(0, 0)) / y(0);
    return out;
  }
};

struct history_rate_system {
  double rate = 0;
  size_t size() const { return 2; }
  size_t num_states() const { return 1; }
  size_t num_lag_derivatives() const { return 0; }
  Eigen::MatrixXd delay_sensitivities() const {
    return Eigen::MatrixXd::Zero(1, 1);
  }
  void operator()(double, const Eigen::VectorXd&, const Eigen::MatrixXd&,
                  const Eigen::MatrixXd&, Eigen::VectorXd& dz) const {
    dz(0) = rate;
    dz(1) = 0;
  }
};

// Parameters of the dosing tests: theta = (k, k2, dose_time, dose,
// infusion_duration), then the delays tau_1, tau_2.
struct dosing_parameters {
  std::vector<double> values{0.5, 0.9, 0.4, 2.0, 0.8, 1.3, 2.1};

  std::vector<double> theta() const {
    return {values.begin(), values.begin() + 5};
  }
  std::vector<double> tau() const { return {values[5], values[6]}; }
  dosing_schedule schedule() const {
    dosing_schedule s;
    s.dose_time = values[2];
    s.dose = values[3];
    s.infusion_duration = values[4];
    return s;
  }
};

// The dosing schedule without sensitivities.
std::vector<Eigen::VectorXd> dosing_values(const dosing_parameters& p,
                                           const std::vector<double>& ts) {
  double rate = 0;
  dosing_rhs f{&rate};
  const Eigen::VectorXd y0 = vec({0.0, 0.0});
  const std::vector<double> theta = p.theta();
  const std::vector<double> tau = p.tau();
  const Eigen::VectorXd tau_vec = vec({tau[0], tau[1]});
  coupled_dde_system<dosing_rhs, double, Eigen::VectorXd, std::vector<double>>
      system(f, y0, tau_vec, nullptr, theta);
  return run_dosing_schedule(system, rate, tau, p.schedule(), ts, 1e-12);
}

// Parameters of the reset tests: theta = (k, k2, reset_time, dose,
// observation_time), then the delays tau_1, tau_2.
struct reset_parameters {
  std::vector<double> values{0.5, 0.9, 1.0, 2.0, 2.7, 1.3, 2.1};

  std::vector<double> theta() const {
    return {values.begin(), values.begin() + 5};
  }
  std::vector<double> tau() const { return {values[5], values[6]}; }
};

/**
 * dosing_rhs without input, a bolus of size dose into x1 at t = 0.2, x1 set
 * to zero at reset_time (NONMEM's EVID 2 with a negative compartment), and an
 * observation at observation_time. Returns the state at the output times ts
 * (none of them an event time u or its first propagation u + tau_j, where
 * the sensitivities jump), followed by the state at the observation.
 *
 * With sensitivities, the reset is the jump y^+ = g(y^-) with g_y - I = -1 in
 * x1 at a time that depends on theta, so its jump of S_p in x1 is
 * -(S_p^- + f^- du / dtheta_p); and the sensitivities of the observation are
 * the total derivatives S_p + f du / dtheta_p. Both read f from derivative().
 */
template <typename System>
std::vector<Eigen::VectorXd> run_reset(System& system, double& rate,
                                       const reset_parameters& p,
                                       const std::vector<double>& ts,
                                       double tolerance) {
  const Eigen::Index N = 2;
  const Eigen::Index n = system.size();
  const Eigen::Index P = n / N - 1;
  dde_retard_integrator<System> it("run_reset", system, p.tau(), tolerance,
                                   tolerance, 1000000);
  const Eigen::VectorXd zero = Eigen::VectorXd::Zero(n);
  rate = 0;
  it.start(0.0, zero, zero);
  std::vector<Eigen::VectorXd> out;
  size_t next = 0;
  auto advance = [&](double t1) {
    std::vector<double> ts_part;
    while (next < ts.size() && ts[next] <= t1) {
      ts_part.push_back(ts[next++]);
    }
    it.advance_to(t1, ts_part,
                  [&](size_t, const Eigen::VectorXd& z) { out.push_back(z); });
  };
  // d(time) / dtheta for a time equal to theta[q]
  auto time_sensitivity = [&](Eigen::Index q) {
    if (P == 0) {
      return Eigen::VectorXd();
    }
    Eigen::VectorXd dt_dtheta = Eigen::VectorXd::Zero(P);
    dt_dtheta(q) = 1;
    return dt_dtheta;
  };

  advance(0.2);
  Eigen::VectorXd dz = zero;
  dz(0) = p.values[3];
  if (P > 0) {
    dz(N * (1 + 3)) = 1;
  }
  it.jump(dz, Eigen::VectorXd());

  advance(p.values[2]);
  const Eigen::VectorXd du_dtheta = time_sensitivity(2);
  dz = zero;
  dz(0) = -it.state()(0);
  if (P > 0) {
    const double f_minus = it.derivative()(0);
    for (Eigen::Index q = 0; q < P; ++q) {
      dz(N * (1 + q)) = -(it.state()(N * (1 + q)) + f_minus * du_dtheta(q));
    }
  }
  it.jump(dz, du_dtheta);

  advance(p.values[4]);
  Eigen::VectorXd observation = it.state();
  if (P > 0) {
    const Eigen::VectorXd dt_dtheta = time_sensitivity(4);
    const Eigen::VectorXd f = it.derivative().head(N);
    for (Eigen::Index q = 0; q < P; ++q) {
      observation.segment(N * (1 + q), N) += dt_dtheta(q) * f;
    }
  }

  advance(ts.back());
  out.push_back(observation);
  return out;
}

// The reset schedule without sensitivities.
std::vector<Eigen::VectorXd> reset_values(const reset_parameters& p,
                                          const std::vector<double>& ts) {
  double rate = 0;
  dosing_rhs f{&rate};
  const Eigen::VectorXd y0 = vec({0.0, 0.0});
  const std::vector<double> theta = p.theta();
  const std::vector<double> tau = p.tau();
  const Eigen::VectorXd tau_vec = vec({tau[0], tau[1]});
  coupled_dde_system<dosing_rhs, double, Eigen::VectorXd, std::vector<double>>
      system(f, y0, tau_vec, nullptr, theta);
  return run_reset(system, rate, p, ts, 1e-12);
}

}  // namespace

// y' = -a y(t - tau) with history 0 and a unit jump at t = 0: on [tau, 2 tau]
// y = 1 - a (t - tau), so dy / dtau = a there. The sensitivity equation
// alone gives 0; the jump condition at t = tau supplies it.
TEST_F(AgradRev, dde_retard_integrator_unit_jump_sensitivities) {
  const double a_val = 0.7;
  const double tau_val = 0.8;
  scalar_lag_rhs f;
  const Eigen::VectorXd y0 = vec({0.0});
  vector_v tau(1);
  tau << tau_val;
  var a = a_val;
  using system_t = coupled_dde_system<scalar_lag_rhs, double, vector_v, var>;
  system_t system(f, y0, tau, nullptr, a);
  ASSERT_EQ(system.size(), 3);
  dde_retard_integrator<system_t> it("unit_jump", system, {tau_val}, 1e-10,
                                     1e-10, 100000);
  const Eigen::VectorXd zero = Eigen::VectorXd::Zero(3);
  it.start(0.0, zero, zero);
  it.jump(vec({1.0, 0.0, 0.0}), Eigen::VectorXd());
  const std::vector<double> ts{0.3, 0.8, 1.0, 1.2, 1.6, 2.0, 2.4, 3.0, 4.5};
  std::vector<Eigen::VectorXd> out;
  it.advance_to(ts.back(), ts,
                [&](size_t, const Eigen::VectorXd& z) { out.push_back(z); });
  ASSERT_EQ(out.size(), ts.size());
  for (size_t i = 0; i < ts.size(); ++i) {
    double y, dy_da, dy_dtau;
    unit_jump_lag_exact(ts[i], a_val, tau_val, y, dy_da, dy_dtau);
    EXPECT_NEAR(out[i](0), y, 1e-9) << ts[i];
    EXPECT_NEAR(out[i](1), dy_da, 1e-9) << ts[i];
    EXPECT_NEAR(out[i](2), dy_dtau, 1e-9) << ts[i];
  }
  // at t = tau the state is the right limit
  EXPECT_NEAR(out[1](2), a_val, 1e-9);
}

TEST_F(AgradRev, dde_fixed_first_jump_and_restart_from_zero_history) {
  int calls = 0;
  positive_state_rhs rhs{calls};
  var p = 1;
  const auto y0 = vec({0});
  const auto tau = vec({1});
  using system_t
      = coupled_dde_system<positive_state_rhs, double, Eigen::VectorXd, var>;
  system_t system(rhs, y0, tau, nullptr, p);
  dde_retard_integrator<system_t> it("fixed", system, {1}, 1e-11, 1e-11,
                                     100000);
  const auto zero = vec({0, 0});
  for (double t : {0.0, 2.0}) {
    calls = 0;
    it.start(t, zero, zero);
    it.jump(vec({1, 0}), Eigen::VectorXd());
    it.advance_to(t);
    EXPECT_EQ(calls, 0);
    it.advance_to(t + 0.5);
    // Through the first half delay y(t+s) = sqrt(1 + 2 p s).
    EXPECT_NEAR(it.state()(0), std::sqrt(2.0), 1e-9);
    EXPECT_NEAR(it.state()(1), 0.5 / std::sqrt(2.0), 1e-9);
    const auto history = it.snapshot_history();
    EXPECT_EQ(history.value(t, dde_history_side::left, vec({1}))(1), 0);
    EXPECT_EQ(history.value(t, dde_history_side::right, vec({1}))(1), 1);
  }
  // Real evaluations at zero still report the model's domain error.
  it.start(3, zero, zero);
  EXPECT_THROW_MSG(it.derivative(), std::domain_error, "positive_state_rhs");
  EXPECT_THROW_MSG(it.jump(vec({1, 0}), vec({1})), std::domain_error,
                   "positive_state_rhs");
  it.start(4, zero, zero);
  it.jump(vec({-1, 0}), vec({0}));
  EXPECT_THROW_MSG(it.advance_to(4.5), std::domain_error, "positive_state_rhs");
}

TEST_F(AgradRev, dde_simultaneous_fixed_actions_and_their_delayed_crossing) {
  int calls = 0;
  positive_state_rhs rhs{calls, true};
  var p = 1;
  const auto y0 = vec({1});
  const auto tau = vec({1});
  using system_t
      = coupled_dde_system<positive_state_rhs, double, Eigen::VectorXd, var>;
  system_t system(rhs, y0, tau, nullptr, p);
  dde_retard_integrator<system_t> it("fixed", system, {1}, 1e-11, 1e-11,
                                     100000);
  it.start(0, vec({1, 0}), vec({1, 0}));
  it.advance_to(0.25);
  const int before = calls;
  const Eigen::VectorXd reset = -it.state();
  it.jump(reset, vec({0}));
  it.change_rhs(Eigen::VectorXd(), [] {});
  it.jump(vec({1, 0}), Eigen::VectorXd());
  EXPECT_EQ(calls, before);
  const auto end = it.snapshot_history();
  EXPECT_NEAR(end.value(0.25, dde_history_side::left)(0), std::sqrt(2.0), 1e-9);
  EXPECT_EQ(end.value(0.25, dde_history_side::right, vec({1}))(1), 2);
  it.advance_to(0.5);
  EXPECT_NEAR(it.state()(0), std::sqrt(2.0), 1e-9);
  EXPECT_NEAR(it.state()(1), 0.5 / std::sqrt(2.0), 1e-9);
  // The zero is retained in order, but it never becomes a lag on a step.
  it.advance_to(1.25);
  const auto history = it.snapshot_history();
  ASSERT_GE(history.limits().size(), 3);
  EXPECT_NEAR(history.limits()[0].state(0), std::sqrt(2.0), 1e-9);
  EXPECT_EQ(history.limits()[1].state(0), 0);
  EXPECT_EQ(history.limits()[2].state(0), 1);
  const auto left = dde_history_side::left;
  const auto right = dde_history_side::right;
  const auto dt = vec({1});
  EXPECT_NEAR(history.value(0.25, left, dt)(1), 2.5 / std::sqrt(2.0), 1e-9);
  EXPECT_EQ(history.value(0.25, right, dt)(1), 2);
  EXPECT_NEAR(history.value(1.25, left, dt)(1)
                  - history.value(1.25, right, dt)(1),
              (std::sqrt(2.0) - 1) / it.state()(0), 1e-9);
  stan::math::internal::dde_history_translation phase{0, dt, dt};
  const auto same = compare_history(history, history, phase);
  EXPECT_LT(same.max_abs_difference.maxCoeff(), 1e-12);
  it.advance_to(1.5);
  EXPECT_TRUE(it.state().allFinite());
}

TEST_F(AgradRev, dde_fixed_jump_followed_by_change_of_forcing) {
  history_rate_system system;
  dde_retard_integrator<history_rate_system> it("fixed", system, {1}, 1e-11,
                                                1e-11, 100000);
  it.start(0, vec({0, 0}), vec({0, 0}));
  it.jump(vec({1, 3}), vec({0}));
  const auto saved = it.snapshot_history();
  it.change_rhs(vec({0}), [&] { system.rate = 2; });
  const auto after = it.snapshot_history();
  it.advance_to(0.5);
  const auto integrated = it.snapshot_history();
  const auto right = dde_history_side::right;
  EXPECT_EQ(saved.value(0, right, vec({1}))(1), 3);
  EXPECT_EQ(after.value(0, right, vec({1}))(1), 5);
  EXPECT_EQ(integrated.value(0, right, vec({1}))(1), 5);
}

TEST_F(AgradRev, dde_history_phase_sensitivities_and_finite_differences) {
  const auto previous = quadratic_history(0, false);
  const auto current = quadratic_history(1);
  stan::math::internal::dde_history_translation translation;
  translation.shift = 1;
  const auto raw = compare_history(current, previous, translation);
  EXPECT_LT(raw.max_abs_difference(0), 1e-10);
  EXPECT_NEAR(raw.max_abs_difference(1), 2, 1e-10);
  // Both solve the same phase curve, but their raw fixed-time sensitivities
  // differ from the zero derivative of that curve at fixed phase.
  EXPECT_NEAR(current.value(1.37)(1), -0.74, 1e-10);
  translation.current_time_sensitivities = vec({1});
  translation.previous_time_sensitivities = vec({0});
  const auto phase = compare_history(current, previous, translation);
  EXPECT_LT(phase.max_abs_difference.maxCoeff(), 1e-10);
  EXPECT_NEAR(current.value(1.37, dde_history_side::right, vec({1}))(1), 0,
              1e-10);

  const double eps = 1e-5;
  const auto plus = quadratic_history(1 + eps);
  const auto minus = quadratic_history(1 - eps);
  for (double phase_time : {0.17, 0.37, 0.83}) {
    const double t = 1 + phase_time;
    const double fixed_fd = (plus.value(t)(0) - minus.value(t)(0)) / (2 * eps);
    const double phase_fd
        = (plus.value(t + eps)(0) - minus.value(t - eps)(0)) / (2 * eps);
    EXPECT_NEAR(current.value(t)(1), fixed_fd, 1e-8);
    EXPECT_NEAR(current.value(t, dde_history_side::right, vec({1}))(1),
                phase_fd, 1e-8);
  }
  translation.current_time_sensitivities = vec({0});
  EXPECT_GT(
      compare_history(current, previous, translation).max_abs_difference(1),
      1.9);
}

TEST_F(AgradRev, dde_history_sensitivity_jumps_and_rhs_sides) {
  history_rate_system system;
  dde_retard_integrator<history_rate_system> it("history", system, {1}, 1e-12,
                                                1e-12, 100000);
  it.start(0, vec({0, 0}), vec({0, 0}));
  it.advance_to(0.25);
  const auto before = it.snapshot_history();
  it.jump(vec({0, 3}), Eigen::VectorXd());
  it.jump(vec({0, -3}), Eigen::VectorXd());
  const auto transient = it.snapshot_history();
  EXPECT_EQ(compare_history(transient, before).max_abs_difference(1), 3);
  EXPECT_EQ(compare_history(transient, before).max_abs_difference(0), 0);
  it.change_rhs(vec({1}), [&] { system.rate = 2; });
  const auto history = it.snapshot_history();
  EXPECT_EQ(history.value(0.25, dde_history_side::left)(1), 0);
  EXPECT_EQ(history.value(0.25, dde_history_side::right)(1), -2);
  EXPECT_EQ(history.value(0.25, dde_history_side::right, vec({1}))(1), 0);
  it.advance_to(1.25);
  const auto boundary = it.snapshot_history();
  EXPECT_EQ(boundary.value(0.25, dde_history_side::left)(1), 0);
  EXPECT_EQ(boundary.value(0.25, dde_history_side::right)(1), -2);
  EXPECT_EQ(history.value(0.25, dde_history_side::right)(1), -2);
}

TEST_F(AgradRev, dde_history_keeps_delay_crossing_limits) {
  scalar_lag_rhs rhs;
  const Eigen::VectorXd y0 = vec({0});
  vector_v tau(1);
  tau << 0.8;
  var a = 0.7;
  using system_t = coupled_dde_system<scalar_lag_rhs, double, vector_v, var>;
  system_t system(rhs, y0, tau, nullptr, a);
  dde_retard_integrator<system_t> it("history", system, {0.8}, 1e-12, 1e-12,
                                     100000);
  it.start(0, vec({0, 0, 0}), vec({0, 0, 0}));
  it.jump(vec({1, 0, 0}), Eigen::VectorXd());
  it.advance_to(0.8);
  const auto history = it.snapshot_history();
  EXPECT_NEAR(history.value(0.8, dde_history_side::left)(2), 0, 1e-10);
  EXPECT_NEAR(history.value(0.8, dde_history_side::right)(2), 0.7, 1e-10);
  // Evaluating on the moving crossing t=tau cancels that sensitivity jump.
  EXPECT_NEAR(history.value(0.8, dde_history_side::left, vec({0, 1}))(2), 0,
              1e-10);
  EXPECT_NEAR(history.value(0.8, dde_history_side::right, vec({0, 1}))(2), 0,
              1e-10);
}

// Sensitivities of the dosing schedule with respect to k, k2, the time and
// size of the first bolus, the duration of the infusion (whose end time
// depends on it) and the two delays, against central finite differences.
TEST_F(AgradRev, dde_retard_integrator_dosing_sensitivities) {
  const std::vector<double> ts{0.2, 0.9, 1.6, 2.0, 2.6, 3.4,
                               4.0, 4.6, 5.5, 7.0, 9.0};
  const dosing_parameters p;
  const size_t P = p.values.size();

  double rate = 0;
  dosing_rhs f{&rate};
  const Eigen::VectorXd y0 = vec({0.0, 0.0});
  const std::vector<double> theta_d = p.theta();
  const std::vector<var> theta(theta_d.begin(), theta_d.end());
  const std::vector<double> tau_d = p.tau();
  vector_v tau(2);
  tau << tau_d[0], tau_d[1];
  using system_t
      = coupled_dde_system<dosing_rhs, double, vector_v, std::vector<var>>;
  system_t system(f, y0, tau, nullptr, theta);
  ASSERT_EQ(system.size(), 2 * (1 + P));
  const auto out
      = run_dosing_schedule(system, rate, tau_d, p.schedule(), ts, 1e-12);
  const auto values = dosing_values(p, ts);
  ASSERT_EQ(out.size(), ts.size());
  ASSERT_EQ(values.size(), ts.size());

  for (size_t q = 0; q < P; ++q) {
    const double eps = 1e-6;
    dosing_parameters plus = p;
    dosing_parameters minus = p;
    plus.values[q] += eps;
    minus.values[q] -= eps;
    const auto y_plus = dosing_values(plus, ts);
    const auto y_minus = dosing_values(minus, ts);
    for (size_t i = 0; i < ts.size(); ++i) {
      for (int n = 0; n < 2; ++n) {
        const double fd = (y_plus[i](n) - y_minus[i](n)) / (2 * eps);
        EXPECT_NEAR(out[i](2 + 2 * q + n), fd, 1e-5)
            << "parameter " << q << ", t = " << ts[i] << ", state " << n;
      }
    }
  }
  for (size_t i = 0; i < ts.size(); ++i) {
    EXPECT_NEAR(out[i](0), values[i](0), 1e-12);
    EXPECT_NEAR(out[i](1), values[i](1), 1e-12);
  }
}

// Two jumps at the same time with the same time sensitivities are applied
// one after the other; together they equal one jump of their sum.
TEST_F(AgradRev, dde_retard_integrator_simultaneous_jumps) {
  const dosing_parameters p;
  double rate = 0;
  dosing_rhs f{&rate};
  const Eigen::VectorXd y0 = vec({0.0, 0.0});
  const std::vector<double> theta_d = p.theta();
  const std::vector<var> theta(theta_d.begin(), theta_d.end());
  const std::vector<double> tau_d = p.tau();
  vector_v tau(2);
  tau << tau_d[0], tau_d[1];
  using system_t
      = coupled_dde_system<dosing_rhs, double, vector_v, std::vector<var>>;
  system_t system(f, y0, tau, nullptr, theta);
  const Eigen::Index n = system.size();
  const std::vector<double> ts{1.0, 2.0, 3.0, 4.0, 6.0};
  Eigen::VectorXd du_dtheta = Eigen::VectorXd::Zero(7);
  du_dtheta(2) = 1;

  auto run = [&](const std::vector<double>& parts) {
    dde_retard_integrator<system_t> it("simultaneous", system, tau_d, 1e-10,
                                       1e-10, 100000);
    it.start(0.0, Eigen::VectorXd::Zero(n), Eigen::VectorXd::Zero(n));
    it.advance_to(0.4);
    for (double part : parts) {
      Eigen::VectorXd dz = Eigen::VectorXd::Zero(n);
      dz(0) = part;
      it.jump(dz, du_dtheta);
    }
    std::vector<Eigen::VectorXd> out;
    it.advance_to(ts.back(), ts,
                  [&](size_t, const Eigen::VectorXd& z) { out.push_back(z); });
    return out;
  };
  const auto one = run({2.0});
  const auto two = run({1.2, 0.8});
  ASSERT_EQ(one.size(), two.size());
  for (size_t i = 0; i < one.size(); ++i) {
    for (Eigen::Index k = 0; k < n; ++k) {
      EXPECT_NEAR(one[i](k), two[i](k), 1e-9 * (1 + std::fabs(one[i](k))))
          << ts[i] << " " << k;
    }
  }
}

// The two conditions that need derivative(): a reset of x1 to zero at a time
// that depends on theta, and an observation at a time that depends on theta.
// The sensitivities with respect to all parameters, the reset and observation
// times among them, against central finite differences.
TEST_F(AgradRev, dde_retard_integrator_reset_and_observation_time) {
  const std::vector<double> ts{0.5, 1.6, 2.0, 2.5, 3.5, 5.0, 7.0};
  const reset_parameters p;
  const size_t P = p.values.size();

  double rate = 0;
  dosing_rhs f{&rate};
  const Eigen::VectorXd y0 = vec({0.0, 0.0});
  const std::vector<double> theta_d = p.theta();
  const std::vector<var> theta(theta_d.begin(), theta_d.end());
  const std::vector<double> tau_d = p.tau();
  vector_v tau(2);
  tau << tau_d[0], tau_d[1];
  using system_t
      = coupled_dde_system<dosing_rhs, double, vector_v, std::vector<var>>;
  system_t system(f, y0, tau, nullptr, theta);
  ASSERT_EQ(system.size(), 2 * (1 + P));
  const auto out = run_reset(system, rate, p, ts, 1e-12);
  const auto values = reset_values(p, ts);
  ASSERT_EQ(out.size(), ts.size() + 1);
  ASSERT_EQ(values.size(), ts.size() + 1);
  // x1 stays zero after the reset, and so does its sensitivity
  EXPECT_EQ(values[2](0), 0.0);
  EXPECT_NEAR(out[2](2 + 2 * 2), 0.0, 1e-12);

  for (size_t q = 0; q < P; ++q) {
    const double eps = 1e-6;
    reset_parameters plus = p;
    reset_parameters minus = p;
    plus.values[q] += eps;
    minus.values[q] -= eps;
    const auto y_plus = reset_values(plus, ts);
    const auto y_minus = reset_values(minus, ts);
    for (size_t i = 0; i < out.size(); ++i) {
      for (int n = 0; n < 2; ++n) {
        const double fd = (y_plus[i](n) - y_minus[i](n)) / (2 * eps);
        EXPECT_NEAR(out[i](2 + 2 * q + n), fd, 1e-5)
            << "parameter " << q << ", output " << i << ", state " << n;
      }
    }
  }
  for (size_t i = 0; i < out.size(); ++i) {
    EXPECT_NEAR(out[i](0), values[i](0), 1e-12);
    EXPECT_NEAR(out[i](1), values[i](1), 1e-12);
  }
}
