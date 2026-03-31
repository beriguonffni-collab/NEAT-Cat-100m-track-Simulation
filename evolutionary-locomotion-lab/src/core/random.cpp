#include "ellab/core/random.hpp"

namespace ellab {

Rng::Rng(int seed) : eng_(static_cast<unsigned int>(seed)) {}

double Rng::uniform(double lo, double hi) {
  std::uniform_real_distribution<double> dist(lo, hi);
  return dist(eng_);
}

double Rng::normal(double mean, double stdev) {
  std::normal_distribution<double> dist(mean, stdev);
  return dist(eng_);
}

int Rng::uniform_int(int lo, int hi) {
  std::uniform_int_distribution<int> dist(lo, hi);
  return dist(eng_);
}

bool Rng::chance(double p) {
  return uniform(0.0, 1.0) < p;
}

}  // namespace ellab
