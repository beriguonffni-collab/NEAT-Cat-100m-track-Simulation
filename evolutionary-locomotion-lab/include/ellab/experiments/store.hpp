#pragma once

#include <string>
#include <vector>

#include "ellab/core/config.hpp"
#include "ellab/neural/genome.hpp"

namespace ellab {

struct MetricRow {
  int generation{0};
  double best_fitness{0.0};
  double avg_fitness{0.0};
  double best_distance{0.0};
  double best_energy{0.0};
  double best_stability{0.0};
  int fall_count{0};
};

std::string ensure_run_dir(const EvolutionConfig& evo);
void save_manifest(const std::string& run_dir, const PhysicsConfig& phy, const MorphologyConfig& morph,
                   const EvolutionConfig& evo);
void save_metrics(const std::string& run_dir, const std::vector<MetricRow>& rows);

void save_checkpoint(const std::string& run_dir, int generation, const Genome& best_genome,
                     const std::vector<Genome>& best_by_generation);
bool load_checkpoint(const std::string& path, Genome& best, std::vector<Genome>& history,
                     int& generation);

std::vector<std::string> list_runs(const std::string& base_dir);

}  // namespace ellab
