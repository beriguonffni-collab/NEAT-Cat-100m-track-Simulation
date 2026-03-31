#include <iostream>
#include <string>

#include "ellab/core/config.hpp"
#include "ellab/evolution/trainer.hpp"

int main() {
  ellab::PhysicsConfig phy;
  ellab::MorphologyConfig morph;
  ellab::EvolutionConfig evo;

  std::cout << "Evolutionary Locomotion Lab Dashboard (CLI)\n";
  std::cout << "Population [default 400]: ";
  std::string line;
  std::getline(std::cin, line);
  if (!line.empty()) evo.population_size = std::stoi(line);

  std::cout << "Generations [default 150]: ";
  std::getline(std::cin, line);
  if (!line.empty()) evo.generations = std::stoi(line);

  std::cout << "Worlds [default 8]: ";
  std::getline(std::cin, line);
  if (!line.empty()) evo.worlds = std::stoi(line);

  std::cout << "Run name [default default_run]: ";
  std::getline(std::cin, line);
  if (!line.empty()) evo.run_name = line;

  ellab::EvolutionTrainer trainer(phy, morph, evo);
  trainer.train([](const ellab::MetricRow& row) {
    std::cout << "[dashboard] gen=" << row.generation << " best=" << row.best_fitness
              << " avg=" << row.avg_fitness << "\n";
  });

  return 0;
}
