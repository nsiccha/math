#include <stan/math/mix.hpp>
#include <gtest/gtest.h>

TEST(MathMixScalFun, log_modified_bessel_first_kind_large_argument_first_order) {
  using stan::math::fvar;
  using stan::math::log_modified_bessel_first_kind;
  using stan::math::var;
  // d/dv log(I_v(z)) and d/dz (log(I_v(z)) - z), respectively.
  // mpmath 1.3.0, diff(log(besseli(v, z))), at 80 decimal digits.
  const double cases[][4] = {
      {2, 1000, -0.002000999747744599, -0.000498123123946726},
      {2, 38416, -5.2062318582128564e-05, -1.3014139705879141e-05},
      {7, 38416, -0.0001822181141113523, -1.2998893227783424e-05},
      {16, 38416, -0.00041649853680297925, -1.2928759431537293e-05},
      {-1, 101, 0.009950372524104594, -0.004913365164445841},
      {-0.5, 101, 0.0049752487751340176, -0.0049504950495049506},
      {0.1, 101, -0.0009950537560453631, -0.004962376909837115},
      {0.5, 101, -0.0049752487751340176, -0.0049504950495049506},
      {1.5, 101, -0.014925246249363302, -0.0048514851485148515},
      {2.5, 101, -0.024873743953169693, -0.004653495346504654},
      {10, 100.001, -0.10033348374419895, 2.5201431585836257e-05},
      {100, 10001, -0.009999333394993929, -2.49950006561672e-09},
      {1000, 1e6, -0.00100000033333345, 2.5000025000021875e-13}};
  for (const auto& c : cases) {
    SCOPED_TRACE(::testing::Message() << "v=" << c[0] << ", z=" << c[1]);
    stan::math::nested_rev_autodiff nested;
    var v = c[0];
    var z = c[1];
    var y = log_modified_bessel_first_kind(v, z) - z;
    y.grad();
    EXPECT_NEAR(c[2], v.adj(), 5e-16);
    EXPECT_NEAR(c[3], z.adj(), 5e-16);

    fvar<double> fv(c[0], 1);
    fvar<double> fz(c[1], 1);
    EXPECT_NEAR(c[2], log_modified_bessel_first_kind(fv, c[1]).d_, 5e-16);
    EXPECT_NEAR(c[3], (log_modified_bessel_first_kind(c[0], fz) - fz).d_,
                5e-16);
  }
}
