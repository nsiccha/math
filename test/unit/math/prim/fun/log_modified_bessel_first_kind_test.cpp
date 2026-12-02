#include <stan/math/prim.hpp>
#include <test/unit/math/prim/fun/binary_scalar_tester.hpp>
#include <boost/math/special_functions/bessel.hpp>
#include <gtest/gtest.h>
#include <limits>

TEST(MathFunctions, log_modified_bessel_first_kind) {
  using stan::math::log_modified_bessel_first_kind;
  using std::log;
  using std::sqrt;

  EXPECT_FLOAT_EQ(log_modified_bessel_first_kind(sqrt(3), sqrt(2)),
                  log(boost::math::cyl_bessel_i(sqrt(3), sqrt(2))));

  EXPECT_FLOAT_EQ(log_modified_bessel_first_kind(0.5, 10),
                  log(sqrt(2 / (M_PI * 10)) * std::sinh(10)));

  EXPECT_FLOAT_EQ(log_modified_bessel_first_kind(-0.5, 10),
                  log(sqrt(2 / (M_PI * 10)) * std::cosh(10)));

  // code branches for z > 100 and v sufficiently small
  EXPECT_FLOAT_EQ(log_modified_bessel_first_kind(.1, 100),
                  log_modified_bessel_first_kind(.1, 100 + 1e-14));

  // code branches when v is -1
  EXPECT_FLOAT_EQ(-0.5706479874908312, log_modified_bessel_first_kind(-1, 1));
  EXPECT_FLOAT_EQ(-0.5706479874908312,
                  log_modified_bessel_first_kind(-1 + 1e-16, 1));

  // code branches at v = 0
  EXPECT_FLOAT_EQ(0.235914358507179,
                  log_modified_bessel_first_kind(0, 1));  // integers promoted
  EXPECT_FLOAT_EQ(0.235914358507179, log_modified_bessel_first_kind(1e-16, 1));

  EXPECT_FLOAT_EQ(5.82456472298118,
                  log_modified_bessel_first_kind(0, 7.75 - 5e-16));
  EXPECT_FLOAT_EQ(5.82456472298118, log_modified_bessel_first_kind(0, 7.75));
  EXPECT_FLOAT_EQ(5.82456472298118,
                  log_modified_bessel_first_kind(1e-16, 7.75));

  EXPECT_FLOAT_EQ(495.974007668107,
                  log_modified_bessel_first_kind(0, 500 - 1e-13));
  EXPECT_FLOAT_EQ(495.974007668107, log_modified_bessel_first_kind(0, 500));
  EXPECT_FLOAT_EQ(495.974007668107, log_modified_bessel_first_kind(1e-16, 500));

  // code branches at v = 1
  EXPECT_FLOAT_EQ(-0.570647987490831,
                  log_modified_bessel_first_kind(1, 1));  // integers promoted
  EXPECT_FLOAT_EQ(-0.570647987490831,
                  log_modified_bessel_first_kind(1 + 1e-16, 1));

  EXPECT_FLOAT_EQ(5.75527527206771,
                  log_modified_bessel_first_kind(1, 7.75 - 5e-16));
  EXPECT_FLOAT_EQ(5.75527527206771, log_modified_bessel_first_kind(1, 7.75));
  EXPECT_FLOAT_EQ(5.75527527206771,
                  log_modified_bessel_first_kind(1 + 1e-16, 7.75));

  EXPECT_FLOAT_EQ(495.973006666268,
                  log_modified_bessel_first_kind(1, 500 - 1e-13));
  EXPECT_FLOAT_EQ(495.973006666268, log_modified_bessel_first_kind(1, 500));
  EXPECT_FLOAT_EQ(495.973006666268,
                  log_modified_bessel_first_kind(1 + 1e-16, 500));

  // limiting cases
  EXPECT_EQ(0, log_modified_bessel_first_kind(0, 0));
  EXPECT_EQ(-std::numeric_limits<double>::infinity(),
            log_modified_bessel_first_kind(1, 0));
  EXPECT_EQ(std::numeric_limits<double>::infinity(),
            log_modified_bessel_first_kind(-0.1, 0));
}

TEST(MathFunctions, log_modified_bessel_first_kind_throw) {
  double nan = std::numeric_limits<double>::quiet_NaN();
  using stan::math::log_modified_bessel_first_kind;

  EXPECT_THROW(log_modified_bessel_first_kind(1, nan), std::domain_error);
  EXPECT_THROW(log_modified_bessel_first_kind(nan, 1), std::domain_error);
  EXPECT_THROW(log_modified_bessel_first_kind(.5, -2), std::domain_error);
  EXPECT_THROW(log_modified_bessel_first_kind(-2, 1), std::domain_error);
}

TEST(MathFunctions, log_modified_bessel_first_kind_large_argument) {
  using stan::math::log_modified_bessel_first_kind;
  // log(besseli(v, z)), evaluated with mpmath 1.3.0 at 80 decimal digits.
  const double cases[][3] = {
      {2, 1000, 995.6253078894531},
      {2, 38416, 38409.80289799914},
      {7, 38416, 38409.80231229806},
      {16, 38416, 38409.79961807312},
      {-1, 101, 97.76976979523602},
      {-0.5, 101, 97.7735012083747},
      {0.1, 101, 97.77469527048133},
      {0.5, 101, 97.7735012083747},
      {1.5, 101, 97.76355087752152},
      {2.5, 101, 97.7436512158147},
      {10, 100.001, 96.27863339088076},
      {100, 10001, 9994.975882946515},
      {1000, 1e6, 999991.6733061045}};
  for (const auto& c : cases) {
    SCOPED_TRACE(::testing::Message() << "v=" << c[0] << ", z=" << c[1]);
    EXPECT_NEAR(c[2], log_modified_bessel_first_kind(c[0], c[1]),
                2 * stan::math::EPSILON * std::abs(c[2]));
  }
  // Products such as 2*pi*z and v*v must not overflow in the expansion.
  EXPECT_EQ(1e308, log_modified_bessel_first_kind(2, 1e308));
  EXPECT_EQ(1e308, log_modified_bessel_first_kind(1e154, 1e308));
  EXPECT_NEAR(995.6253078894531, log_modified_bessel_first_kind(2, 1000),
              2e-13);
}

TEST(MathFunctions, log_modified_bessel_first_kind_vec) {
  auto f = [](const auto& x1, const auto& x2) {
    using stan::math::log_modified_bessel_first_kind;
    return log_modified_bessel_first_kind(x1, x2);
  };

  Eigen::VectorXd in1(3);
  in1 << 1.8, 3.24, 1.8;
  Eigen::VectorXd in2(3);
  in2 << 7.3, 0.7, 2.8;
  stan::test::binary_scalar_tester(f, in1, in2);
}

TEST(MathFunctions, log_modified_bessel_first_kind_aki_regression) {
  // https://github.com/stan-dev/cmdstan/issues/1324#issuecomment-3206462728

  using stan::math::log_modified_bessel_first_kind;
  double rho = 0.5;
  double alpha = 2.0;
  int M = 20;

  double a = (1 / stan::math::pow(rho, 2));
  Eigen::Matrix<double, -1, 1> q = stan::math::exp(stan::math::add(
      stan::math::log(alpha),
      stan::math::multiply(
          0.5,
          stan::math::add(
              (stan::math::log(2) - a),
              stan::math::to_vector(stan::math::log_modified_bessel_first_kind(
                  stan::math::linspaced_int_array(M, 1, M), a))))));
}
