#define STAN_MATH_CHECK_USER_JACOBIAN
#include <stan/math/rev.hpp>
#include <gtest/gtest.h>
#include <limits>
#include <tuple>
#include <vector>

namespace {

struct mixed_tuple_rhs {
  template <typename T_y, typename T_p>
  auto operator()(double, const Eigen::Matrix<T_y, -1, 1>& y, std::ostream*,
                  const std::tuple<T_p, double>& args) const {
    Eigen::Matrix<stan::return_type_t<T_y, T_p>, -1, 1> out(1);
    out(0) = std::get<0>(args) * y(0) + std::get<1>(args);
    return out;
  }
};

struct mixed_tuple_jacobian {
  bool correct;
  Eigen::MatrixXd operator()(double, const Eigen::VectorXd& y, std::ostream*,
                             const std::tuple<double, double>& args) const {
    Eigen::MatrixXd jac(1, 3);
    jac << std::get<0>(args), correct ? y(0) : 0,
        std::numeric_limits<double>::quiet_NaN();
    return jac;
  }
};

struct wrong_length_rhs {
  template <typename T>
  auto operator()(double, const Eigen::Matrix<T, -1, 1>& y,
                  std::ostream*) const {
    Eigen::Matrix<T, -1, 1> out(2);
    out << y(0), y(0);
    return out;
  }
};

struct one_state_jacobian {
  Eigen::MatrixXd operator()(double, const Eigen::VectorXd&,
                             std::ostream*) const {
    return Eigen::MatrixXd::Ones(1, 1);
  }
};

}  // namespace

TEST(ode_jacobian_tuple, debug_reference_preserves_mixed_tuple_activity) {
  using args_t = std::tuple<stan::math::var, double>;
  const Eigen::VectorXd y = Eigen::VectorXd::Constant(1, 2);
  const auto args = std::make_tuple(std::make_tuple(3.0, 4.0));
  const auto reference = stan::math::internal::autodiff_user_jacobian<false,
                                                                       args_t>(
      mixed_tuple_rhs(), 0.0, std::tie(y), nullptr, args);
  ASSERT_EQ(2, reference.cols());
  EXPECT_EQ(3, reference(0, 0));
  EXPECT_EQ(2, reference(0, 1));
  auto check = [&](bool correct) {
    using pair_t = stan::math::internal::ode_jacobian_pair<
        mixed_tuple_rhs, mixed_tuple_jacobian>;
    return stan::math::internal::eval_user_jacobian(
        static_cast<std::tuple<args_t>*>(nullptr), "test",
        pair_t(mixed_tuple_rhs(), mixed_tuple_jacobian{correct}), 0.0,
        std::tie(y), nullptr, args, 2, {0});
  };
  EXPECT_NO_THROW(check(true));
  EXPECT_THROW(check(false), std::domain_error);
}

TEST(ode_jacobian_tuple, point_check_keeps_vars_beside_data_only_fields) {
  stan::math::nested_rev_autodiff nested;
  const Eigen::VectorXd y = Eigen::VectorXd::Constant(1, 2);
  const auto args = std::make_tuple(stan::math::var(3), 4.0);
  EXPECT_EQ(0, stan::math::ode_jacobian_error(
                   mixed_tuple_rhs(), mixed_tuple_jacobian{true}, 0.0, y,
                   nullptr, args));
  EXPECT_EQ(2, stan::math::ode_jacobian_error(
                   mixed_tuple_rhs(), mixed_tuple_jacobian{false}, 0.0, y,
                   nullptr, args));
  EXPECT_EQ(0, std::get<0>(args).adj());
}

TEST(ode_jacobian_tuple, nested_container_activity_follows_original_leaves) {
  stan::math::nested_rev_autodiff nested;
  using inner_t = std::tuple<stan::math::var, double, int>;
  using original_t = std::tuple<double, std::vector<inner_t>>;
  const auto values = std::make_tuple(
      1.0, std::vector<std::tuple<double, double, int>>{{2.0, 3.0, 4},
                                                     {5.0, 6.0, 7}});
  const auto promoted
      = stan::math::internal::promote_arg_to_var<original_t, false>(values);
  size_t count = 0;
  const auto columns = stan::math::internal::ode_jacobian_var_columns(
      count, promoted);
  EXPECT_EQ(5, count);
  EXPECT_EQ((std::vector<size_t>{1, 3}), columns);
}

TEST(ode_jacobian_tuple, mismatched_reference_dimensions_throw) {
  const Eigen::VectorXd y = Eigen::VectorXd::Ones(1);
  EXPECT_THROW(stan::math::ode_jacobian_error(
                   wrong_length_rhs(), one_state_jacobian(), 0.0, y, nullptr),
               std::invalid_argument);
  EXPECT_THROW(stan::math::internal::user_jacobian_difference(
                   Eigen::MatrixXd::Zero(1, 2), Eigen::MatrixXd::Zero(1, 1)),
               std::invalid_argument);
}
