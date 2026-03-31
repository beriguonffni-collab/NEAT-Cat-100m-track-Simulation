#pragma once

#include <vector>

#include "ellab/core/config.hpp"
#include "ellab/neural/genome.hpp"

namespace ellab {

struct EvalResult {
  double fitness{0.0};
  double distance{0.0};
  double energy_spent{0.0};
  double stability{0.0};
  bool fell{false};
};

EvalResult evaluate_genome(const Genome& genome, const PhysicsConfig& phy, const MorphologyConfig& morph,
                           const EvolutionConfig& evo);

}  // namespace ellab
