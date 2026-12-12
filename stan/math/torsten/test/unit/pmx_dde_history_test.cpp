#include <stan/math/rev.hpp>
#include <stan/math/torsten/pmx_solve_dde_rk45.hpp>
#include <gtest/gtest.h>
#include <cmath>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using stan::math::var;
struct delayed_pulse_rhs {
  template <typename T0, typename T1, typename T2, typename T3>
  Eigen::Matrix<stan::return_type_t<T0, T1, T2, T3>, -1, 1>
  operator()(const T0&, const Eigen::Matrix<T1, -1, 1>& y,
             const Eigen::Matrix<T2, -1, -1>& lag,
             const std::vector<T3>& theta, const std::vector<double>&,
             const std::vector<int>&, std::ostream*) const {
    Eigen::Matrix<stan::return_type_t<T0, T1, T2, T3>, -1, 1> out(2);
    out(0) = -theta[0] * y(0);
    out(1) = -theta[1] * y(1) + lag(0, 0);
    return out;
  }
};

// Closed-form periodic response to repeated boluses. The phase index is
// data; all sample points stay away from a dose or its delayed arrival.
var periodic_component(int c, double t, const std::vector<var>& theta,
                       const var& tau, const var& amount,
                       const var& interval, const var& dose_time) {
  const var& a = theta[0];
  const var& b = theta[1];
  if (c == 0) {
    const double cycle = std::floor((t - dose_time.val()) / interval.val());
    const var u = t - dose_time - cycle * interval;
    return amount * stan::math::exp(-a * u)
           / (-stan::math::expm1(-a * interval));
  }
  const double cycle
      = std::floor((t - dose_time.val() - tau.val()) / interval.val());
  const var v = t - dose_time - tau - cycle * interval;
  return amount
         * (stan::math::exp(-b * v) / (-stan::math::expm1(-b * interval))
            - stan::math::exp(-a * v) / (-stan::math::expm1(-a * interval)))
         / (a - b);
}

void compare(var actual, var expected,
             const std::vector<var>& params) {
  EXPECT_NEAR(expected.val(), actual.val(), 2e-7);
  stan::math::set_zero_all_adjoints_nested();
  expected.grad();
  std::vector<double> gradients;
  for (const auto& p : params) gradients.push_back(p.adj());
  stan::math::set_zero_all_adjoints_nested();
  actual.grad();
  for (size_t p = 0; p < params.size(); ++p) {
    EXPECT_NEAR(gradients[p], params[p].adj(), 2e-6)
        << "parameter " << p;
  }
}
void pulse_regression(bool steady) {
  stan::math::nested_rev_autodiff nested;
  std::vector<var> theta{100.0, 1.0};
  Eigen::Matrix<var, -1, 1> tau(1);
  tau(0) = 10.0;
  var dose = 1.0;
  const Eigen::VectorXd history = Eigen::VectorXd::Zero(2);
  std::vector<double> observations;
  // Covers one full maximum-delay window plus another period; early and
  // late phases catch the response hidden by the near-zero dose endpoints.
  for (int period = 0; period <= 10; ++period) {
    for (double phase : {0.01, 0.1, 0.4, 0.8}) observations.push_back(period + phase);
  }
  auto solve = [&] {
    std::vector<double> time{steady ? 0.0 : -80.0};
    time.insert(time.end(), observations.begin(), observations.end());
    const size_t n = time.size();
    std::vector<var> amt(n, 0.0);
    amt[0] = dose;
    std::vector<double> rate(n, 0.0), ii(n, 0.0);
    ii[0] = 1.0;
    std::vector<int> evid(n, 0), cmt(n, 1), addl(n, 0), ss(n, 0);
    evid[0] = 1;
    addl[0] = steady ? 11 : 91;
    ss[0] = steady ? 1 : 0;
    return torsten::pmx_solve_dde_rk45(
        delayed_pulse_rhs(), 2, time, amt, rate, ii, evid, cmt, addl, ss,
        theta, tau, history, 1e-10, 1e-10, 100000, 1e-8, 1e-8, 1000, nullptr);
  };
  const auto result = solve();
  const var interval = 1.0, dose_time = 0.0;
  const std::vector<var> params{theta[0], theta[1], tau(0), dose};
  for (size_t j = 0; j < observations.size(); ++j) {
    SCOPED_TRACE(observations[j]);
    for (int c = 0; c < 2; ++c) {
      SCOPED_TRACE(c);
      const var expected = periodic_component(c, observations[j], theta, tau(0),
                                              dose, interval, dose_time);
      compare(result(c, j + 1), expected, params);
    }
  }
}

struct stationary_value_rhs {
  template <typename T0, typename T1, typename T2, typename T3>
  Eigen::Matrix<stan::return_type_t<T0, T1, T2, T3>, -1, 1>
  operator()(const T0&, const Eigen::Matrix<T1, -1, 1>& y,
             const Eigen::Matrix<T2, -1, -1>&,
             const std::vector<T3>& theta, const std::vector<double>&,
             const std::vector<int>&, std::ostream*) const {
    Eigen::Matrix<stan::return_type_t<T0, T1, T2, T3>, -1, 1> out(1);
    out(0) = -y(0) + theta[0];
    return out;
  }
};

struct period_two_rhs {
  template <typename T0, typename T1, typename T2, typename T3>
  Eigen::Matrix<stan::return_type_t<T0, T1, T2, T3>, -1, 1>
  operator()(const T0&, const Eigen::Matrix<T1, -1, 1>& y,
             const Eigen::Matrix<T2, -1, -1>&,
             const std::vector<T3>& theta, const std::vector<double>&,
             const std::vector<int>&, std::ostream*) const {
    Eigen::Matrix<stan::return_type_t<T0, T1, T2, T3>, -1, 1> out(2);
    out(0) = -theta[0] * y(1);
    out(1) = theta[0] * y(0);
    return out;
  }
};

// With a data frequency of pi this forcing alternates between unit doses.
// When theta also carries II, the forcing period moves with the schedule.
struct forced_rhs {
  double omega;

  template <typename T, typename T_theta>
  Eigen::Matrix<T, -1, 1> operator()(
      double t, const Eigen::Matrix<T, -1, 1>& y,
      const Eigen::Matrix<T, -1, -1>& lag, const std::vector<T_theta>& theta,
      const std::vector<double>&, const std::vector<int>&, std::ostream*) const {
    using std::cos;
    Eigen::Matrix<T, -1, 1> out(2);
    const T_theta phase = theta.size() == 1 ? T_theta(omega * t)
                                           : omega * t / theta[1];
    out(0) = -5 * y(0) + 2 + theta[0] * cos(phase);
    out(1) = -2 * y(1) + lag(0, 0);
    return out;
  }
};

template <typename Solve>
void expect_discrepancy(const Solve& solve, const std::string& reason) {
  try {
    solve();
    FAIL() << "accepted " << reason;
  } catch (const std::domain_error& e) {
    const std::string message = e.what();
    SCOPED_TRACE(message);
    EXPECT_NE(std::string::npos, message.find(reason));
    const std::string label = "discrepancy/tolerance ratio = ";
    const auto pos = message.find(label);
    ASSERT_NE(std::string::npos, pos);
    const double ratio = std::stod(message.substr(pos + label.size()));
    EXPECT_TRUE(std::isfinite(ratio));
    EXPECT_GT(ratio, 1);
    EXPECT_NE(std::string::npos, message.find("augmented component "));
    EXPECT_EQ(std::string::npos, message.find("component -1"));
    EXPECT_NE(std::string::npos, message.find("matching action sequences = true"));
  }
}

void check_alternating_forcing(double amplitude) {
  stan::math::nested_rev_autodiff nested;
  const std::vector<var> theta{amplitude};
  const double pi = std::acos(-1.0);
  auto solve = [&](int ss, const auto&... jac) {
    return torsten::pmx_solve_dde_rk45(
        forced_rhs{pi}, jac..., 2,
        std::vector<double>{ss ? 40.0 : 0.0, 40.125, 41.125},
        std::vector<double>{1, 0, 0}, std::vector<double>(3, 0),
        std::vector<double>{1, 0, 0}, std::vector<int>{1, 0, 0},
        std::vector<int>(3, 1), std::vector<int>{ss ? 1 : 41, 0, 0},
        std::vector<int>{ss, 0, 0}, theta, Eigen::VectorXd::Constant(1, 0.25),
        Eigen::VectorXd::Zero(2), 1e-10, 1e-10, 100000, 1e-8, 1e-8, 100, nullptr);
  };
  // At zero amplitude the states agree but their amplitude derivatives
  // still alternate. Verify the signal independently of the SS check.
  const auto transient = solve(0);
  const double gain = (5 * std::cos(pi / 8) + pi * std::sin(pi / 8))
                      / (25 + pi * pi);
  compare(transient(0, 1) - transient(0, 2), 2 * gain * theta[0], theta);
  expect_discrepancy([&] { solve(1); }, "one-dose recurrence");
  // At zero amplitude the analytic Jacobian is the only source of
  // time dependence. It must see the same shifted clock as the RHS.
  auto jac = [pi](double t, const auto&...) {
    Eigen::MatrixXd j(2, 5);
    j << -5, 0, 0, 0, std::cos(pi * t),
          0, -2, 1, 0, 0;
    return j;
  };
  expect_discrepancy([&] { solve(1, jac); }, "one-dose recurrence");
}

template <typename T>
void check_period_one(T interval, double lag) {
  const double omega = 2 * std::acos(-1.0);
  const var amplitude = 1.0, time = 40.0, tlag = lag;
  std::vector<var> theta{amplitude}, params{amplitude, time};
  if (lag > 0) params.push_back(tlag);
  if constexpr (stan::is_var<T>::value) {
    theta.push_back(interval);
    params.push_back(interval);
  }
  const std::vector<double> observations{40.125, 40.625, 41.125};
  auto solve = [&](int past) {
    std::vector<var> times{time - past * interval};
    times.insert(times.end(), observations.begin(), observations.end());
    return torsten::pmx_solve_dde_rk45(
        forced_rhs{omega}, 2, times, std::vector<double>{1, 0, 0, 0},
        std::vector<double>(4, 0), std::vector<T>{interval, 0, 0, 0},
        std::vector<int>{1, 0, 0, 0}, std::vector<int>(4, 1),
        std::vector<int>{past + 1, 0, 0, 0}, std::vector<int>{past == 0, 0, 0, 0},
        theta, Eigen::VectorXd::Constant(1, 0.25), Eigen::VectorXd::Zero(2),
        std::vector<double>{1, 1}, std::vector<var>{tlag, 0},
        1e-11, 1e-11, 100000, 1e-8, 1e-8, 100, nullptr);
  };
  const auto transient = solve(40);
  const auto steady = solve(0);
  // The harmonic response of each first-order filter. The delayed
  // cascade has transfer function (1/(s+2) - 1/(s+5)) / 3.
  const var w = omega / interval;
  auto harmonic = [&](double a, double t) {
    return amplitude * (a * stan::math::cos(w * t) + w * stan::math::sin(w * t))
           / (a * a + w * w);
  };
  for (size_t j = 0; j < observations.size(); ++j) {
    const double t = observations[j];
    SCOPED_TRACE(t);
    for (int c = 0; c < 2; ++c) {
      const var forced = c == 0 ? 0.4 + harmonic(5, t)
          : 0.2 + (harmonic(2, t - 0.25) - harmonic(5, t - 0.25)) / 3;
      const var expected = forced + periodic_component(
          c, t, {5.0, 2.0}, 0.25, 1.0, interval, time + tlag);
      compare(steady(c, j + 1), transient(c, j + 1), params);
      compare(steady(c, j + 1), expected, params);
    }
  }
  if constexpr (stan::is_var<T>::value) {
    // Holding the forcing period fixed leaves the same nominal orbit,
    // but changing II now moves doses relative to that forcing.
    theta.pop_back();
    expect_discrepancy([&] { solve(0); }, "one-dose recurrence");
  }
}
}  // namespace

TEST(pmx_dde_history, rejects_alternating_forced_states) {
  check_alternating_forcing(1.0);
}

TEST(pmx_dde_history, rejects_alternating_forced_sensitivities) {
  check_alternating_forcing(0.0);
}

TEST(pmx_dde_history, period_one_forcing) {
  stan::math::nested_rev_autodiff nested;
  check_period_one(1.0, 0.0);
  check_period_one(1.0, 0.05);
  check_period_one(var(1.0), 0.05);
}

TEST(pmx_dde_history, reset_dose_replaces_history_for_both_ss_flags) {
  stan::math::nested_rev_autodiff nested;
  const var prior = 7.0, dose = 1.0;
  const std::vector<var> params{prior, dose};
  // The earlier bolus is still in the delay window at the reset. Its
  // delayed arrival at 0.125 would affect the second compartment at 0.2.
  auto solve = [&](int evid, int ss, var first) {
    return torsten::pmx_solve_dde_rk45(
        delayed_pulse_rhs(), 2, std::vector<double>{-0.125, 0, 0.2, 0.5},
        std::vector<var>{first, dose, 0, 0}, std::vector<double>(4, 0),
        std::vector<double>{0, 1, 0, 0}, std::vector<int>{1, evid, 0, 0},
        std::vector<int>(4, 1), std::vector<int>(4, 0),
        std::vector<int>{0, ss, 0, 0}, std::vector<double>{5, 2},
        Eigen::VectorXd::Constant(1, 0.25), Eigen::VectorXd::Zero(2),
        1e-10, 1e-10, 100000, 1e-8, 1e-8, 100, nullptr);
  };
  // Only ordinary SS = 2 would require superposition.
  EXPECT_THROW(solve(1, 2, prior), std::domain_error);
  const auto ordinary = solve(1, 1, 0);
  const auto reset = solve(4, 1, prior);
  const auto reset_two = solve(4, 2, prior);
  compare(reset(0, 0), prior, params);
  for (int j : {1, 2, 3}) {
    for (int c = 0; c < 2; ++c) {
      compare(reset(c, j), ordinary(c, j), params);
      compare(reset_two(c, j), reset(c, j), params);
    }
  }
}

TEST(pmx_dde_history, long_run_positive_control) {
  pulse_regression(false);
}

TEST(pmx_dde_history, steady_state_values_and_gradients_across_delay_window) {
  pulse_regression(true);
}

TEST(pmx_dde_history, stationary_values_do_not_imply_stationary_sensitivities) {
  stan::math::nested_rev_autodiff nested;
  // The primal trajectory is identically zero from the first period, but
  // d(y)/d(theta) = 1 - exp(-t) has not converged then. Its SS limit is 1.
  const std::vector<var> theta{0.0};
  const std::vector<double> time{0.0}, amt{0.0}, rate{0.0}, ii{1.0};
  const std::vector<int> evid{1}, cmt{1}, addl{0}, ss{1};
  auto result = torsten::pmx_solve_dde_rk45(
      stationary_value_rhs(), 1, time, amt, rate, ii, evid, cmt, addl, ss,
      theta, Eigen::VectorXd::Constant(1, 0.25), Eigen::VectorXd::Zero(1),
      1e-11, 1e-11, 100000, 1e-8, 1e-8, 100, nullptr);
  EXPECT_DOUBLE_EQ(0.0, result(0, 0).val());
  result(0, 0).grad();
  EXPECT_NEAR(1.0, theta[0].adj(), 2e-7);
}

TEST(pmx_dde_history, refuses_burn_in_shorter_than_delay) {
  // Both burn-ins must start strictly before the retained window.
  const std::vector<double> time{0.0}, amt{1.0}, rate{0.0}, ii{1.0};
  const std::vector<int> evid{1}, cmt{1}, addl{0}, ss{1};
  const std::vector<double> theta{100.0, 1.0};
  auto check = [&](int delay, int cap) {
    try {
      torsten::pmx_solve_dde_rk45(
          delayed_pulse_rhs(), 2, time, amt, rate, ii, evid, cmt, addl, ss,
          theta, Eigen::VectorXd::Constant(1, delay), Eigen::VectorXd::Zero(2),
          1e-10, 1e-10, 100000, 1e-8, 1e-8, cap, nullptr);
      FAIL() << "accepted an incomplete history";
    } catch (const std::domain_error& e) {
      const std::string message = e.what();
      SCOPED_TRACE(message);
      EXPECT_NE(std::string::npos, message.find("insufficient"));
      EXPECT_NE(std::string::npos, message.find("integrated delay history"));
      EXPECT_NE(std::string::npos,
                message.find("as_max_num_steps = " + std::to_string(cap)));
      EXPECT_NE(std::string::npos,
                message.find("maximum delay = " + std::to_string(delay)));
      EXPECT_NE(std::string::npos, message.find("II = 1"));
      EXPECT_NE(std::string::npos,
                message.find("at least " + std::to_string(delay + 2)));
      EXPECT_EQ(std::string::npos, message.find("ratio"));
      EXPECT_EQ(std::string::npos, message.find("component"));
      EXPECT_EQ(std::string::npos, message.find("matching action sequences"));
    }
  };
  check(3, 2);
  check(10, 10);
  check(3, 4);
}

TEST(pmx_dde_history, decimal_interval_and_moving_dose_gradients) {
  stan::math::nested_rev_autodiff nested;
  std::vector<var> theta{100.0, 10.0};
  Eigen::Matrix<var, -1, 1> tau(1);
  tau(0) = 0.3;
  const var dose = 1.0, interval = 0.1, dose_time = 0.0;
  const std::vector<double> observations{0.017, 0.073, 0.217, 0.373};
  std::vector<var> time{dose_time};
  time.insert(time.end(), observations.begin(), observations.end());
  const size_t n = time.size();
  std::vector<var> amt(n, 0.0), ii(n, 0.0);
  amt[0] = dose;
  ii[0] = interval;
  const std::vector<double> rate(n, 0.0);
  std::vector<int> evid(n, 0), cmt(n, 1), addl(n, 0), ss(n, 0);
  evid[0] = 1;
  addl[0] = 4;
  ss[0] = 1;
  const auto result = torsten::pmx_solve_dde_rk45(
      delayed_pulse_rhs(), 2, time, amt, rate, ii, evid, cmt, addl, ss,
      theta, tau, Eigen::VectorXd::Zero(2),
      1e-11, 1e-11, 100000, 1e-8, 1e-8, 1000, nullptr);
  const std::vector<var> params{theta[0], theta[1], tau(0), dose,
                                interval, dose_time};
  for (size_t j = 0; j < observations.size(); ++j) {
    SCOPED_TRACE(observations[j]);
    for (int c = 0; c < 2; ++c) {
      SCOPED_TRACE(c);
      const var expected = periodic_component(c, observations[j], theta, tau(0),
                                              dose, interval, dose_time);
      compare(result(c, j + 1), expected, params);
    }
  }
}

TEST(pmx_dde_history, refuses_period_doubled_orbit) {
  // This orbit repeats every two dosing intervals, not every interval.
  // Histories from 2 and 4 periods agree, so doubling alone aliases it.
  const std::vector<double> time{0.0}, amt{0.0}, rate{0.0}, ii{1.0};
  const std::vector<int> evid{1}, cmt{1}, addl{0}, ss{1};
  Eigen::VectorXd history(2);
  history << 1.0, 0.0;
  expect_discrepancy([&] {
    torsten::pmx_solve_dde_rk45(
        period_two_rhs(), 2, time, amt, rate, ii, evid, cmt, addl, ss,
        std::vector<double>{std::acos(-1.0)},
        Eigen::VectorXd::Constant(1, 0.25), history,
        1e-10, 1e-10, 100000, 1e-7, 1e-7, 16, nullptr);
  }, "burn-in convergence");
}
