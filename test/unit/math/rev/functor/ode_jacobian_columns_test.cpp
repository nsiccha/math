#define STAN_MATH_CHECK_USER_JACOBIAN
#include <stan/math/rev.hpp>
#include <gtest/gtest.h>
#include <cmath>
#include <tuple>
#include <vector>

namespace {

struct integer_data_rhs {
  template <typename T_y, typename T_p>
  auto operator()(double, const T_y& y, std::ostream*,
                  const Eigen::VectorXi& data, const T_p& p) const {
    Eigen::Matrix<stan::return_type_t<T_y, T_p>, -1, 1> out(1);
    out(0) = p * y(0) + data.sum();
    return out;
  }
};

struct integer_data_jacobian {
  template <typename T_y>
  Eigen::MatrixXd operator()(double, const T_y& y, std::ostream*,
                             const Eigen::VectorXi&, double p) const {
    Eigen::MatrixXd jac(1, 2);
    jac << p, y(0);
    return jac;
  }
};

}  // namespace

TEST(ode_jacobian_columns, integral_eigen_types_have_no_columns) {
  stan::math::nested_rev_autodiff nested;
  const Eigen::VectorXi integers = Eigen::VectorXi::Ones(3);
  const Eigen::Matrix<int, 2, 2, Eigen::RowMajor> matrix
      = Eigen::Matrix<int, 2, 2, Eigen::RowMajor>::Ones();
  const auto tuple = std::make_tuple(integers, stan::math::var(1), 2.0);
  size_t count = 0;
  const auto columns = stan::math::internal::ode_jacobian_var_columns(
      count, matrix, 3.0, std::vector<Eigen::VectorXi>{integers}, tuple,
      stan::math::var(4));
  EXPECT_EQ(4, count);
  EXPECT_EQ((std::vector<size_t>{1, 3}), columns);
}

TEST(ode_jacobian_columns, point_check_accepts_integer_eigen_data) {
  stan::math::nested_rev_autodiff nested;
  const Eigen::VectorXd y = Eigen::VectorXd::Ones(1);
  const Eigen::VectorXi integers = Eigen::VectorXi::Ones(3);
  EXPECT_EQ(0, stan::math::ode_jacobian_error(
                   integer_data_rhs(), integer_data_jacobian(), 0.0, y,
                   nullptr, integers, 2.0));
  const stan::math::var p = 2.0;
  EXPECT_EQ(0, stan::math::ode_jacobian_error(
                   integer_data_rhs(), integer_data_jacobian(), 0.0, y,
                   nullptr, integers, p));
}

TEST(ode_jacobian_columns, checked_solver_keeps_parameter_gradients) {
  stan::math::nested_rev_autodiff nested;
  const Eigen::VectorXd y = Eigen::VectorXd::Ones(1);
  const Eigen::VectorXi integers = Eigen::VectorXi::Ones(3);
  const stan::math::var p = 2.0;
  const std::vector<double> times{0.1};
  const auto solution = stan::math::ode_rk45_tol(
      integer_data_rhs(), integer_data_jacobian(), y, 0.0, times,
      1e-10, 1e-10, 1000, nullptr, integers, p);
  EXPECT_NEAR(2.5 * std::exp(0.2) - 1.5, solution[0](0).val(), 1e-9);
  solution[0](0).grad();
  EXPECT_NEAR(0.75 - 0.5 * std::exp(0.2), p.adj(), 1e-9);
}
