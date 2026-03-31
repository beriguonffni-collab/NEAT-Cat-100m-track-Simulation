#include <cstdlib>
#include <iostream>
#include <string>

#include "ellab/core/config.hpp"
#include "ellab/evolution/trainer.hpp"

namespace {

bool read_arg(int argc, char** argv, const std::string& key, std::string& value) {
  for (int i = 1; i + 1 < argc; ++i) {
    if (argv[i] == key) {
      value = argv[i + 1];
      return true;
    }
  }
  return false;
}

}  // namespace

int main(int argc, char** argv) {
  ellab::PhysicsConfig phy;
  ellab::MorphologyConfig morph;
  ellab::EvolutionConfig evo;

  std::string val;
  if (read_arg(argc, argv, "--population", val)) evo.population_size = std::stoi(val);
  if (read_arg(argc, argv, "--generations", val)) evo.generations = std::stoi(val);
  if (read_arg(argc, argv, "--worlds", val)) evo.worlds = std::stoi(val);
  if (read_arg(argc, argv, "--seed", val)) evo.seed = std::stoi(val);
  if (read_arg(argc, argv, "--eval-seconds", val)) phy.eval_seconds = std::stod(val);
  if (read_arg(argc, argv, "--terrain", val)) phy.terrain = ellab::terrain_from_string(val);
  if (read_arg(argc, argv, "--run-name", val)) evo.run_name = val;

  ellab::EvolutionTrainer trainer(phy, morph, evo);
  trainer.train();

  return 0;
}
