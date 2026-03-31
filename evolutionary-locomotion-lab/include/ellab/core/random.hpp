#pragma once

#include <random>

namespace ellab {

class Rng {
 public:
  explicit Rng(int seed);

  double uniform(double lo, double hi);
  double normal(double mean, double stdev);
  int uniform_int(int lo, int hi);
  bool chance(double p);

  std::mt19937& engine() { return eng_; }

 private:
  std::mt19937 eng_;
};

}  // namespace ellab
