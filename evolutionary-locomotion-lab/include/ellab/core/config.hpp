#pragma once

#include <string>

namespace ellab {

enum class TerrainType { Flat, Slope, Stairs, Obstacles };

struct PhysicsConfig {
  double gravity = -9.81;
  double dt = 1.0 / 60.0;
  double eval_seconds = 12.0;
  TerrainType terrain = TerrainType::Flat;
};

struct MorphologyConfig {
  int limb_count = 4;
  int joints_per_limb = 2;

  double spine_length = 0.70;
  double spine_height = 0.16;
  double thigh_length = 0.28;
  double shank_length = 0.26;

  double hip_min = -1.2;
  double hip_max = 1.2;
  double knee_min = -1.9;
  double knee_max = 0.2;

  double muscle_power = 45.0;
  double joint_damping = 6.0;
  double energy_max = 100.0;
  double energy_recovery_rate = 0.20;
  double energy_cost_scale = 0.26;
};

struct EvolutionConfig {
  int population_size = 400;
  int generations = 150;
  int worlds = 8;
  int seed = 42;

  int elite_count = 24;
  int tournament_size = 5;
  double crossover_rate = 0.75;
  double mutation_rate = 0.92;
  double weight_mutation_std = 0.30;
  double bias_mutation_std = 0.20;
  double add_connection_rate = 0.10;
  double add_node_rate = 0.05;

  double fall_penalty = 4.0;
  double energy_penalty_scale = 0.00025;
  double stability_bonus_scale = 0.8;

  int checkpoint_every = 10;
  std::string out_dir = "experiments";
  std::string run_name = "default_run";
};

struct RuntimeConfig {
  PhysicsConfig physics{};
  MorphologyConfig morphology{};
  EvolutionConfig evolution{};
};

TerrainType terrain_from_string(const std::string& s);
std::string to_string(TerrainType terrain);

}  // namespace ellab
