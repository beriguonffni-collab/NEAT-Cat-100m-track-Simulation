#include "ellab/core/config.hpp"

namespace ellab {

TerrainType terrain_from_string(const std::string& s) {
  if (s == "slope") return TerrainType::Slope;
  if (s == "stairs") return TerrainType::Stairs;
  if (s == "obstacles") return TerrainType::Obstacles;
  return TerrainType::Flat;
}

std::string to_string(TerrainType terrain) {
  switch (terrain) {
    case TerrainType::Slope:
      return "slope";
    case TerrainType::Stairs:
      return "stairs";
    case TerrainType::Obstacles:
      return "obstacles";
    case TerrainType::Flat:
    default:
      return "flat";
  }
}

}  // namespace ellab
