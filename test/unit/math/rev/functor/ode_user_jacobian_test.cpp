#define STAN_MATH_CHECK_USER_JACOBIAN
#include <stan/math/rev.hpp>
#include <gtest/gtest.h>
#include <cmath>
#include <limits>
#include <tuple>

namespace {

const double inf = std::numeric_limits<double>::infinity();
const double not_a_number = std::numeric_limits<double>::quiet_NaN();

// Linear systems with a real data argument whose Jacobian column is ignored.
struct ode_rhs {
  template <typename T>
  auto operator()(double, const Eigen::Matrix<T, -1, 1>& y, std::ostream*,
                  double data) const {
    Eigen::Matrix<T, -1, 1> out(2);
    out << 2 * y(0) + data, -3 * y(1);
    return out;
  }
};

struct dae_rhs {
  template <typename T>
  auto operator()(double t, const Eigen::Matrix<T, -1, 1>& y,
                  const Eigen::Matrix<T, -1, 1>& yp, std::ostream* msgs,
                  double data) const {
    return (ode_rhs()(t, y, msgs, data) - yp).eval();
  }
};

struct dde_rhs {
  template <typename T>
  auto operator()(double t, const Eigen::Matrix<T, -1, 1>& y,
                  const Eigen::Matrix<T, -1, -1>& lag, std::ostream* msgs,
                  double data) const {
    return (ode_rhs()(t, y, msgs, data) - lag.col(0)).eval();
  }
};

struct constant_jacobian {
  Eigen::MatrixXd value;

  template <typename... Args>
  Eigen::MatrixXd operator()(const Args&...) const {
    return value;
  }
};

struct singular_rhs {
  template <typename T>
  auto operator()(double, const Eigen::Matrix<T, -1, 1>& y,
                  std::ostream*) const {
    Eigen::Matrix<T, -1, 1> out(1);
    out(0) = stan::math::sqrt(y(0));
    return out;
  }
};

}  // namespace

TEST(ode_user_jacobian, finite_and_empty_differences) {
  using stan::math::internal::user_jacobian_difference;
  const Eigen::MatrixXd empty(0, 0);
  EXPECT_EQ(0, user_jacobian_difference(empty, empty));
  Eigen::MatrixXd reference(2, 3);
  reference << 0, 0.5, 2, -4, 8, -16;
  EXPECT_EQ(0, user_jacobian_difference(reference, reference));
  Eigen::MatrixXd user = reference;
  user(1, 2) += 4;
  EXPECT_DOUBLE_EQ(0.25, user_jacobian_difference(user, reference));
}

TEST(ode_user_jacobian, nonfinite_entries_never_pass) {
  using stan::math::internal::user_jacobian_difference;
  const Eigen::MatrixXd finite = Eigen::MatrixXd::Ones(2, 3);
  for (double bad : {not_a_number, inf, -inf}) {
    for (Eigen::Index k = 0; k < finite.size(); ++k) {
      Eigen::MatrixXd invalid = finite;
      invalid(k) = bad;
      EXPECT_EQ(inf, user_jacobian_difference(invalid, finite));
      EXPECT_EQ(inf, user_jacobian_difference(finite, invalid));
      EXPECT_EQ(inf, user_jacobian_difference(invalid, invalid));
    }
  }
}

TEST(ode_user_jacobian, point_checks_only_compare_used_columns) {
  const Eigen::VectorXd y = Eigen::VectorXd::Ones(2);
  const Eigen::MatrixXd lag = y;
  Eigen::MatrixXd ode_jac = Eigen::MatrixXd::Zero(2, 3);
  ode_jac(0, 0) = 2;
  ode_jac(1, 1) = -3;
  ode_jac.col(2).setConstant(not_a_number);
  Eigen::MatrixXd other_jac = Eigen::MatrixXd::Zero(2, 5);
  other_jac.leftCols(2) = ode_jac.leftCols(2);
  other_jac.middleCols(2, 2) = -Eigen::MatrixXd::Identity(2, 2);
  other_jac.col(4).setConstant(not_a_number);
  auto check_ode = [&](const Eigen::MatrixXd& jac) {
    return stan::math::ode_jacobian_error(
        ode_rhs(), constant_jacobian{jac}, 0.0, y, nullptr, 1.0);
  };
  auto check_dae = [&](const Eigen::MatrixXd& jac) {
    return stan::math::dae_jacobian_error(
        dae_rhs(), constant_jacobian{jac}, 0.0, y, y, nullptr, 1.0);
  };
  auto check_dde = [&](const Eigen::MatrixXd& jac) {
    return stan::math::dde_jacobian_error(
        dde_rhs(), constant_jacobian{jac}, 0.0, y, lag, nullptr, 1.0);
  };
  EXPECT_EQ(0, check_ode(ode_jac));
  EXPECT_EQ(0, check_dae(other_jac));
  EXPECT_EQ(0, check_dde(other_jac));
  for (double bad : {not_a_number, inf, -inf}) {
    // Both first and last compared columns: reduction order must not matter.
    for (Eigen::Index col : {0, 1}) {
      Eigen::MatrixXd invalid = ode_jac;
      invalid(1, col) = bad;
      EXPECT_EQ(inf, check_ode(invalid));
    }
    for (Eigen::Index col : {0, 3}) {
      Eigen::MatrixXd invalid = other_jac;
      invalid(1, col) = bad;
      EXPECT_EQ(inf, check_dae(invalid));
      EXPECT_EQ(inf, check_dde(invalid));
    }
  }
}

TEST(ode_user_jacobian, debug_check_rejects_nonfinite_used_entries) {
  const Eigen::VectorXd y = Eigen::VectorXd::Ones(2);
  Eigen::MatrixXd jac = Eigen::MatrixXd::Zero(2, 3);
  jac(0, 0) = 2;
  jac(1, 1) = -3;
  jac.col(2).setConstant(not_a_number);
  auto check = [&](const Eigen::MatrixXd& matrix) {
    return stan::math::internal::eval_user_jacobian(
        static_cast<std::tuple<double>*>(nullptr), "test",
        stan::math::internal::ode_jacobian_pair<ode_rhs, constant_jacobian>(
            ode_rhs(), constant_jacobian{matrix}),
        0.0, std::tie(y), nullptr, std::make_tuple(1.0), 1, {});
  };
  EXPECT_NO_THROW(check(jac));
  for (double bad : {not_a_number, inf, -inf}) {
    for (Eigen::Index col : {0, 1}) {
      Eigen::MatrixXd invalid = jac;
      invalid(1, col) = bad;
      EXPECT_THROW(check(invalid), std::domain_error);
    }
  }
}

TEST(ode_user_jacobian, singular_autodiff_reference_is_a_failed_check) {
  const Eigen::VectorXd y = Eigen::VectorXd::Zero(1);
  const constant_jacobian jac{Eigen::MatrixXd::Zero(1, 1)};
  EXPECT_EQ(inf, stan::math::ode_jacobian_error(singular_rhs(), jac, 0.0, y,
                                              nullptr));
  using pair_t = stan::math::internal::ode_jacobian_pair<singular_rhs,
                                                        constant_jacobian>;
  EXPECT_THROW(stan::math::internal::eval_user_jacobian(
                   static_cast<std::tuple<>*>(nullptr), "test",
                   pair_t(singular_rhs(), jac), 0.0, std::tie(y), nullptr,
                   std::make_tuple(), 0, {}),
               std::domain_error);
}

TEST(ode_user_jacobian, checked_solver_keeps_finite_values_and_gradients) {
  stan::math::nested_rev_autodiff nested;
  Eigen::Matrix<stan::math::var, -1, 1> y0(2);
  y0 << 1, 1;
  Eigen::MatrixXd jac = Eigen::MatrixXd::Zero(2, 3);
  jac(0, 0) = 2;
  jac(1, 1) = -3;
  jac.col(2).setConstant(not_a_number);
  const std::vector<double> times{0.1};
  const auto solution = stan::math::ode_rk45_tol(
      ode_rhs(), constant_jacobian{jac}, y0, 0.0, times, 1e-10, 1e-10,
      1000, nullptr, 1.0);
  EXPECT_NEAR(1.5 * std::exp(0.2) - 0.5, solution[0](0).val(), 1e-9);
  EXPECT_NEAR(std::exp(-0.3), solution[0](1).val(), 1e-9);
  solution[0](0).grad();
  EXPECT_NEAR(std::exp(0.2), y0(0).adj(), 1e-9);
  EXPECT_EQ(0, y0(1).adj());
  jac(1, 1) = not_a_number;
  EXPECT_THROW(stan::math::ode_rk45_tol(
                   ode_rhs(), constant_jacobian{jac}, y0, 0.0, times,
                   1e-10, 1e-10, 1000, nullptr, 1.0),
               std::domain_error);
}
