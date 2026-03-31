#include "ellab/physics/terrain.hpp"

#include <cmath>

namespace ellab {

double terrain_height(double x, TerrainType terrain) {
  switch (terrain) {
    case TerrainType::Slope:
      return 0.12 * x;
    case TerrainType::Stairs: {
      const double step_w = 0.8;
      const double step_h = 0.12;
      return std::floor(x / step_w) * step_h;
    }
    case TerrainType::Obstacles:
      return 0.08 * std::sin(2.8 * x) + 0.04 * std::sin(7.5 * x);
    case TerrainType::Flat:
    default:
      return 0.0;
  }
}

}  // namespace ellab
