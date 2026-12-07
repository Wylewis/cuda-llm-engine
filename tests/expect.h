#pragma once

#include <cmath>
#include <cstdio>

namespace test {

inline int failures = 0;

inline void expect(bool condition, const char* expression, const char* file, int line) {
  if (!condition) {
    ++failures;
    std::printf("FAIL  %s:%d  %s\n", file, line, expression);
  }
}

inline float max_abs_error(const float* actual, const float* expected, int count) {
  float worst = 0.f;
  for (int i = 0; i < count; ++i) {
    const float error = std::fabs(actual[i] - expected[i]);
    if (error > worst) {
      worst = error;
    }
  }
  return worst;
}

inline int finish(const char* name) {
  std::printf("%s  %s\n", failures == 0 ? "PASS" : "FAIL", name);
  return failures == 0 ? 0 : 1;
}

}

#define EXPECT_TRUE(condition) test::expect((condition), #condition, __FILE__, __LINE__)
