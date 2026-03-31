#pragma once

#include "ellab/core/config.hpp"
#include "ellab/neural/genome.hpp"

namespace ellab {

void replay_genome_ascii(const Genome& genome, const PhysicsConfig& phy, const MorphologyConfig& morph,
                         int steps, int width = 100);

}  // namespace ellab
