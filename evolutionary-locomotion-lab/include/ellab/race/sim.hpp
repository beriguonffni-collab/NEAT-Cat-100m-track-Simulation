#pragma once

#include <array>
#include <string>
#include <vector>

#include "ellab/core/random.hpp"
#include "ellab/neural/genome.hpp"

namespace ellab {

struct RaceConfig {
  int population = 1000;
  double dt = 1.0 / 60.0;
  double track_length_m = 100.0;
  double base_accel = 8.5;
  double drag = 0.985;
  double attack_range = 1.0;
  double interaction_radius = 1.4;
  double respawn_x = 0.0;
  int elite = 50;
  int tournament = 6;
  double mutation_rate = 0.92;
  double crossover_rate = 0.75;
  double weight_std = 0.28;
  double bias_std = 0.20;
  double add_conn = 0.09;
  double add_node = 0.05;
  double evolve_every_seconds = 60.0;
  double checkpoint_every_seconds = 60.0;  // 1 minute
  int seed = 42;
  bool terrain_curriculum = false;
  double terrain_stage_seconds = 900.0;
  bool weather_curriculum = false;
  double weather_stage_seconds = 420.0;

  // Articulated cat biomechanics (simplified but physics-driven).
  double thigh_len = 0.18;
  double shank_len = 0.17;
  double hip_stiffness = 34.0;
  double knee_stiffness = 42.0;
  double joint_damping = 6.2;
  double traction_gain = 16.0;
  double aero_drag = 0.016;
  double body_height = 0.34;
};

struct CatAgent {
  Genome genome;
  CompiledNetwork net;

  double x = 0.0;
  double y = 0.34;
  double v = 0.0;
  double vy = 0.0;
  double pitch = 0.0;
  double pitch_v = 0.0;
  double torso_pitch = 0.0;
  double pelvis_pitch = 0.0;
  double head_pitch = 0.0;
  double spine_bend = 0.0;
  double health = 100.0;
  bool alive = true;
  double respawn_timer = 0.0;
  double life_pain_mul = 1.0;
  double life_pain_phase = 0.0;
  double respawn_x_offset = 0.0;
  double brain_noise_phase = 0.0;

  double age = 0.0;
  double life_time = 0.0;
  double last_finish_time = -1.0;
  double best_time = -1.0;
  int finishes = 0;
  int deaths = 0;

  double buff_mul = 1.0;
  double buff_t = 0.0;

  double reward_accum = 0.0;
  double pain_accum = 0.0;
  int species_id = 0;

  // Morphology genes (co-evolved with controller).
  double morph_leg_scale = 1.0;
  double morph_body_scale = 1.0;
  double morph_mass_scale = 1.0;
  double morph_power_scale = 1.0;
  double morph_height_offset = 0.0;

  // Animation state (render side)
  double gait_phase = 0.0;
  double attack_anim_t = 0.0;
  double drag_anim_t = 0.0;

  // 4-leg articulated state (front-left, front-right, back-left, back-right).
  std::array<double, 4> hip{{0.2, -0.2, 0.2, -0.2}};
  std::array<double, 4> knee{{-0.9, -0.9, -0.9, -0.9}};
  std::array<double, 4> hip_v{{0.0, 0.0, 0.0, 0.0}};
  std::array<double, 4> knee_v{{0.0, 0.0, 0.0, 0.0}};
  std::array<double, 4> prev_foot_x{{0.0, 0.0, 0.0, 0.0}};
  std::array<double, 4> a_hip_flex{{0.0, 0.0, 0.0, 0.0}};
  std::array<double, 4> a_hip_ext{{0.0, 0.0, 0.0, 0.0}};
  std::array<double, 4> a_knee_flex{{0.0, 0.0, 0.0, 0.0}};
  std::array<double, 4> a_knee_ext{{0.0, 0.0, 0.0, 0.0}};
  std::array<double, 4> muscle_energy{{1.0, 1.0, 1.0, 1.0}};
  std::array<double, 4> fatigue{{0.0, 0.0, 0.0, 0.0}};
};

struct LeaderboardEntry {
  int idx = -1;
  double best_time = 1e18;
  double sim_time_when_set = 0.0;
};

class RaceSimulation {
 public:
  explicit RaceSimulation(const RaceConfig& cfg, int seed = 42);

  void update();

  const RaceConfig& cfg() const { return cfg_; }
  const std::vector<CatAgent>& agents() const { return agents_; }
  const std::vector<LeaderboardEntry>& top10() const { return top10_; }

  double sim_time() const { return sim_time_; }
  double fastest_time_ever() const { return fastest_time_ever_; }
  bool has_fastest() const { return fastest_time_ever_ < 1e17; }
  int terrain_stage() const;
  double terrain_height_at(double x) const;
  double terrain_slope_at(double x) const;
  const char* terrain_name() const;
  int weather_stage() const;
  const char* weather_name() const;
  int species_count() const { return species_count_; }
  int dominant_species_size() const { return dominant_species_size_; }
  void set_sim_dir(const std::string& sim_dir) { sim_dir_ = sim_dir; }
  void set_last_render_fps(double fps) { last_snapshot_fps_ = fps; }

  // folder / persistence
  static std::string resolve_or_create_sim_dir(const std::string& root, int requested_sim);
  bool save_checkpoint(const std::string& sim_dir) const;
  bool load_checkpoint(const std::string& sim_dir);
  bool write_summary_txt(const std::string& sim_dir) const;

 private:
  struct SpeciesRef {
    int id = 0;
    int birth_generation = 1;
    Genome rep;
  };

  void step_agents();
  void apply_interactions();
  void maybe_evolve();
  void update_top10();
  void insert_global_time(int idx, double finish_time);

  RaceConfig cfg_;
  mutable Rng rng_;
  std::vector<CatAgent> agents_;
  std::vector<LeaderboardEntry> top10_;

  double sim_time_ = 0.0;
  double since_evolve_ = 0.0;
  double fastest_time_ever_ = 1e18;
  int generation_ = 1;
  int species_count_ = 1;
  int dominant_species_size_ = 0;
  int next_species_id_ = 1;
  std::vector<SpeciesRef> species_refs_;
  mutable std::string sim_dir_;
  mutable double last_snapshot_fps_ = 0.0;
  double respawn_release_cursor_ = 0.0;

  // versioned format for checkpoint compatibility across code changes.
  static constexpr int kCheckpointVersion = 13;
};

}  // namespace ellab
