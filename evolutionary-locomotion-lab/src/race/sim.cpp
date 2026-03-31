#include "ellab/race/sim.hpp"

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <limits>
#include <sstream>
#include <unordered_map>
#include <chrono>
#include <ctime>

#include "ellab/physics/articulated_cat.hpp"

namespace ellab {
namespace fs = std::filesystem;

namespace {
constexpr int kInputCount = 19;
constexpr int kOutputCount = 12;  // global4 + 4 hip drives + 4 knee drives

void write_genome(std::ostream& os, const Genome& g) {
  os << g.input_count << ' ' << g.output_count << ' ' << g.next_hidden_id << '\n';
  os << g.hidden_nodes.size() << '\n';
  for (const auto& n : g.hidden_nodes) os << n.node_id << ' ' << n.bias << '\n';
  os << g.connections.size() << '\n';
  for (const auto& c : g.connections) os << c.src << ' ' << c.dst << ' ' << c.weight << ' ' << c.enabled << '\n';
}

bool read_genome(std::istream& is, Genome& g) {
  if (!(is >> g.input_count >> g.output_count >> g.next_hidden_id)) return false;
  size_t hn = 0;
  is >> hn;
  g.hidden_nodes.clear();
  g.hidden_nodes.reserve(hn);
  for (size_t i = 0; i < hn; ++i) {
    NodeGene n{};
    is >> n.node_id >> n.bias;
    g.hidden_nodes.push_back(n);
  }
  size_t cn = 0;
  is >> cn;
  g.connections.clear();
  g.connections.reserve(cn);
  for (size_t i = 0; i < cn; ++i) {
    ConnectionGene c{};
    is >> c.src >> c.dst >> c.weight >> c.enabled;
    g.connections.push_back(c);
  }
  return static_cast<bool>(is);
}

double fitness_of(const CatAgent& a, double track_len) {
  double score = a.reward_accum - 0.35 * a.pain_accum;
  score += a.x;
  score += 35.0 * a.finishes;
  if (a.best_time > 0.0) {
    score += std::max(0.0, 160.0 - 8.0 * a.best_time);
  }
  score -= 6.0 * a.deaths;
  score += std::max(0.0, (track_len - std::abs(track_len - a.x)) * 0.2);
  return score;
}

struct Objectives {
  double speed = 0.0;
  double efficiency = 0.0;
  double stability = 0.0;
};

Objectives objectives_of(const CatAgent& a, double track_len) {
  Objectives o;
  o.speed = a.x + static_cast<double>(a.finishes) * track_len;
  if (a.best_time > 0.0) o.speed += 120.0 / std::max(0.25, a.best_time);

  double work = std::max(1.0, a.age);
  o.efficiency = (a.reward_accum - 0.35 * a.pain_accum) / work - 3.5 * a.deaths;

  double upright = 1.0 - std::min(1.0, std::abs(a.pitch) / 0.7);
  double life = std::clamp(a.health / 100.0, 0.0, 1.0);
  o.stability = 0.65 * upright + 0.35 * life - 0.05 * a.deaths;
  return o;
}

bool dominates(const Objectives& a, const Objectives& b) {
  bool ge = (a.speed >= b.speed) && (a.efficiency >= b.efficiency) && (a.stability >= b.stability);
  bool g = (a.speed > b.speed) || (a.efficiency > b.efficiency) || (a.stability > b.stability);
  return ge && g;
}

struct ParetoMeta {
  std::vector<int> rank;
  std::vector<double> crowding;
};

ParetoMeta build_pareto(const std::vector<Objectives>& obj) {
  const int n = static_cast<int>(obj.size());
  std::vector<int> dom_count(n, 0);
  std::vector<std::vector<int>> dominates_list(n);
  std::vector<std::vector<int>> fronts;
  fronts.push_back({});

  for (int i = 0; i < n; ++i) {
    for (int j = 0; j < n; ++j) {
      if (i == j) continue;
      if (dominates(obj[i], obj[j])) dominates_list[i].push_back(j);
      else if (dominates(obj[j], obj[i])) ++dom_count[i];
    }
    if (dom_count[i] == 0) fronts[0].push_back(i);
  }

  std::vector<int> rank(n, 0);
  for (size_t f = 0; f < fronts.size(); ++f) {
    std::vector<int> next;
    for (int i : fronts[f]) {
      rank[i] = static_cast<int>(f);
      for (int j : dominates_list[i]) {
        --dom_count[j];
        if (dom_count[j] == 0) next.push_back(j);
      }
    }
    if (!next.empty()) fronts.push_back(std::move(next));
  }

  std::vector<double> crowding(n, 0.0);
  for (const auto& front : fronts) {
    if (front.empty()) continue;
    if (front.size() <= 2) {
      for (int i : front) crowding[i] = 1e9;
      continue;
    }
    auto add_crowding = [&](auto getter) {
      std::vector<int> ord = front;
      std::sort(ord.begin(), ord.end(), [&](int a, int b) { return getter(obj[a]) < getter(obj[b]); });
      crowding[ord.front()] = crowding[ord.back()] = 1e9;
      double lo = getter(obj[ord.front()]);
      double hi = getter(obj[ord.back()]);
      double span = std::max(1e-9, hi - lo);
      for (size_t k = 1; k + 1 < ord.size(); ++k) {
        if (crowding[ord[k]] >= 1e8) continue;
        double prev = getter(obj[ord[k - 1]]);
        double next = getter(obj[ord[k + 1]]);
        crowding[ord[k]] += (next - prev) / span;
      }
    };
    add_crowding([](const Objectives& o) { return o.speed; });
    add_crowding([](const Objectives& o) { return o.efficiency; });
    add_crowding([](const Objectives& o) { return o.stability; });
  }

  return {std::move(rank), std::move(crowding)};
}

double genome_distance(const Genome& a, const Genome& b) {
  auto key_of = [](const ConnectionGene& c) { return (static_cast<long long>(c.src) << 32) ^ c.dst; };
  std::unordered_map<long long, double> aw;
  std::unordered_map<long long, double> bw;
  aw.reserve(a.connections.size() * 2 + 1);
  bw.reserve(b.connections.size() * 2 + 1);
  for (const auto& c : a.connections) aw[key_of(c)] = c.weight;
  for (const auto& c : b.connections) bw[key_of(c)] = c.weight;

  int matching = 0;
  int disjoint = 0;
  double wdiff = 0.0;
  for (const auto& kv : aw) {
    auto it = bw.find(kv.first);
    if (it == bw.end()) ++disjoint;
    else {
      ++matching;
      wdiff += std::abs(kv.second - it->second);
    }
  }
  for (const auto& kv : bw) {
    if (!aw.count(kv.first)) ++disjoint;
  }
  double n = static_cast<double>(std::max(1, static_cast<int>(std::max(a.connections.size(), b.connections.size()))));
  double d_disjoint = disjoint / n;
  double d_weight = (matching > 0) ? (wdiff / matching) : 1.0;
  double d_hidden =
      std::abs(static_cast<double>(static_cast<int>(a.hidden_nodes.size()) - static_cast<int>(b.hidden_nodes.size()))) /
      static_cast<double>(std::max(1, static_cast<int>(std::max(a.hidden_nodes.size(), b.hidden_nodes.size()))));
  return 1.0 * d_disjoint + 0.45 * d_weight + 0.25 * d_hidden;
}

double clampd(double v, double lo, double hi) { return std::max(lo, std::min(hi, v)); }

void clamp_morphology(CatAgent& a) {
  a.morph_leg_scale = clampd(a.morph_leg_scale, 0.72, 1.35);
  a.morph_body_scale = clampd(a.morph_body_scale, 0.75, 1.30);
  a.morph_mass_scale = clampd(a.morph_mass_scale, 0.70, 1.45);
  a.morph_power_scale = clampd(a.morph_power_scale, 0.70, 1.45);
  a.morph_height_offset = clampd(a.morph_height_offset, -0.10, 0.10);
}

double agent_body_height(const RaceConfig& cfg, const CatAgent& a) {
  return std::max(0.18, cfg.body_height * a.morph_body_scale + a.morph_height_offset);
}

int terrain_stage_from_time(const RaceConfig& cfg, double sim_time) {
  if (!cfg.terrain_curriculum) return 0;
  if (cfg.terrain_stage_seconds <= 1.0) return 3;
  int s = static_cast<int>(sim_time / cfg.terrain_stage_seconds);
  return std::clamp(s, 0, 3);
}

int weather_stage_from_time(const RaceConfig& cfg, double sim_time) {
  if (!cfg.weather_curriculum) return 0;
  if (cfg.weather_stage_seconds <= 1.0) return 3;
  int s = static_cast<int>(sim_time / cfg.weather_stage_seconds);
  return std::clamp(s % 4, 0, 3);
}

double terrain_height(int stage, double x) {
  if (stage <= 0) return 0.0;
  if (stage == 1) {
    if (x < 15.0) return 0.0;
    return 0.06 * (x - 15.0) / 85.0;
  }
  if (stage == 2) {
    return 0.03 * std::sin(0.23 * x) + 0.012 * std::sin(0.9 * x + 0.7);
  }
  double y = 0.02 * std::sin(0.18 * x);
  double p = std::fmod(std::max(0.0, x - 8.0), 12.0);
  if (p >= 6.2 && p <= 7.2) y += 0.07;
  return y;
}

double weather_drag_mul(int wstage) {
  switch (wstage) {
    case 1: return 1.20;  // headwind
    case 2: return 0.95;  // tailwind
    case 3: return 1.35;  // rain
    default: return 1.00; // clear
  }
}

double weather_mu_mul(int wstage) {
  switch (wstage) {
    case 3: return 0.72;  // slick ground
    default: return 1.00;
  }
}

double weather_wind_accel_base(int wstage) {
  switch (wstage) {
    case 1: return -0.85; // headwind
    case 2: return +0.75; // tailwind
    case 3: return -0.35; // rainy gusts
    default: return 0.0;
  }
}

double terrain_slope(int stage, double x) {
  if (stage <= 0) return 0.0;
  if (stage == 1) {
    if (x < 15.0) return 0.0;
    return 0.06 / 85.0;
  }
  if (stage == 2) {
    return 0.03 * 0.23 * std::cos(0.23 * x) + 0.012 * 0.9 * std::cos(0.9 * x + 0.7);
  }
  double s = 0.02 * 0.18 * std::cos(0.18 * x);
  return s;
}

void randomize_morphology(CatAgent& a, Rng& rng) {
  a.morph_leg_scale = 1.0 + rng.uniform(-0.08, 0.08);
  a.morph_body_scale = 1.0 + rng.uniform(-0.07, 0.07);
  a.morph_mass_scale = 1.0 + rng.uniform(-0.09, 0.09);
  a.morph_power_scale = 1.0 + rng.uniform(-0.10, 0.10);
  a.morph_height_offset = rng.uniform(-0.03, 0.03);
  clamp_morphology(a);
}

}  // namespace

RaceSimulation::RaceSimulation(const RaceConfig& cfg, int seed) : cfg_(cfg), rng_(seed) {
  agents_.reserve(cfg_.population);
  for (int i = 0; i < cfg_.population; ++i) {
    CatAgent a;
    randomize_morphology(a, rng_);
    a.x = rng_.uniform(0.0, cfg_.track_length_m * 0.20);
    a.health = rng_.uniform(65.0, 100.0);
    a.life_time = rng_.uniform(0.0, 25.0);
    a.life_pain_mul = rng_.uniform(0.55, 1.55);
    a.life_pain_phase = rng_.uniform(0.0, 6.28318530718);
    a.respawn_x_offset = rng_.uniform(-1.0, cfg_.track_length_m * 0.18);
    a.brain_noise_phase = rng_.uniform(0.0, 6.28318530718);
    a.y = terrain_height(terrain_stage(), a.x) + agent_body_height(cfg_, a);
    a.genome = Genome::random_dense(kInputCount, kOutputCount, rng_);
    a.net = a.genome.compile();
    agents_.push_back(std::move(a));
  }
  top10_.clear();
  species_refs_.clear();
  next_species_id_ = 1;
  respawn_release_cursor_ = 0.0;
}

void RaceSimulation::update() {
  step_agents();
  // Temporarily disable cat-vs-cat interactions (attacks/tugs) for cleaner sprint learning.
  // apply_interactions();

  sim_time_ += cfg_.dt;
  since_evolve_ += cfg_.dt;

  if (since_evolve_ >= cfg_.evolve_every_seconds) {
    maybe_evolve();
    since_evolve_ = 0.0;
  }

  update_top10();
}

void RaceSimulation::step_agents() {
  const int t_stage = terrain_stage();
  const int w_stage = weather_stage();
  const int n_agents = static_cast<int>(agents_.size());
  const int start_idx = (n_agents > 0) ? rng_.uniform_int(0, n_agents - 1) : 0;
  for (int k = 0; k < n_agents; ++k) {
    const int idx = (start_idx + k) % n_agents;
    auto& a = agents_[idx];
    // Deterministic per-agent diversity so health drain/respawn does not fully synchronize.
    const double h = std::sin((idx + 1) * 12.9898 + 78.233);
    const double id01 = 0.5 + 0.5 * h;  // [0,1]
    const double phase = (idx + 1) * 1.371 + a.life_pain_phase;
    const double pain_base = a.life_pain_mul;
    const double pain_wave = 0.78 + 0.44 * (0.5 + 0.5 * std::sin(sim_time_ * 0.73 + phase));  // [0.78,1.22]
    const double pain_mul = std::clamp(pain_base * pain_wave, 0.35, 1.95);
    const double respawn_jitter = a.respawn_x_offset + (-0.7 + 1.4 * id01);

    if (!a.alive) {
      if (sim_time_ < a.respawn_timer) continue;

      const double body_h = agent_body_height(cfg_, a);
      a.alive = true;
      a.health = 100.0;
      a.x = std::clamp(cfg_.respawn_x + respawn_jitter, -5.0, cfg_.track_length_m * 0.35);
      a.v = 0.0;
      a.y = terrain_height(t_stage, a.x) + body_h;
      a.vy = 0.0;
      a.pitch = 0.0;
      a.pitch_v = 0.0;
      a.torso_pitch = 0.0;
      a.pelvis_pitch = 0.0;
      a.head_pitch = 0.0;
      a.spine_bend = 0.0;
      a.buff_mul = 1.0;
      a.buff_t = 0.0;
      a.life_time = 0.0;
      a.respawn_timer = sim_time_;
      a.life_pain_mul = rng_.uniform(0.55, 1.55);
      a.life_pain_phase = rng_.uniform(0.0, 6.28318530718);
      a.respawn_x_offset = rng_.uniform(-1.0, cfg_.track_length_m * 0.18);
      a.brain_noise_phase = rng_.uniform(0.0, 6.28318530718);
      a.muscle_energy = {1.0, 1.0, 1.0, 1.0};
      a.fatigue = {0.0, 0.0, 0.0, 0.0};
      continue;
    }

    a.age += cfg_.dt;
    a.life_time += cfg_.dt;

    if (a.buff_t > 0.0) {
      a.buff_t -= cfg_.dt;
      if (a.buff_t <= 0.0) {
        a.buff_t = 0.0;
        a.buff_mul = 1.0;
      }
    }
    a.attack_anim_t = std::max(0.0, a.attack_anim_t - cfg_.dt);
    a.drag_anim_t = std::max(0.0, a.drag_anim_t - cfg_.dt);

    double dist_to_goal = std::max(0.0, cfg_.track_length_m - a.x);
    double nearest_ahead = 999.0;
    double nearest_behind = 999.0;

    for (const auto& b : agents_) {
      if (&a == &b) continue;
      if (!b.alive) continue;
      double dx = b.x - a.x;
      if (dx >= 0.0) nearest_ahead = std::min(nearest_ahead, dx);
      else nearest_behind = std::min(nearest_behind, -dx);
    }

    std::vector<double> in = {
        a.x / cfg_.track_length_m,
        a.v / 25.0,
        a.health / 100.0,
        a.pitch / 0.7,
        dist_to_goal / cfg_.track_length_m,
        std::min(nearest_ahead, 25.0) / 25.0,
        std::min(nearest_behind, 25.0) / 25.0,
        a.buff_mul / 8.0,
        (a.finishes > 0 ? 1.0 : 0.0),
        std::sin(1.73 * a.age + a.brain_noise_phase),
        std::sin(a.age * 0.5),
    };
    for (int leg = 0; leg < 4; ++leg) {
      in.push_back(a.hip[leg] / 1.6);
      in.push_back(a.knee[leg] / 2.2);
    }

    auto out = a.net.forward(in);
    if (out.size() < 12) out.resize(12, 0.0);

    const double drive = std::clamp(out[0], -1.0, 1.0);
    const double attack_bias = std::clamp(out[1], -1.0, 1.0);
    const double drag_bias = std::clamp(out[2], -1.0, 1.0);
    const double jitter = std::clamp(out[3], -1.0, 1.0);

    bio::CatLocomotionState st;
    st.x = a.x;
    st.y = a.y;
    st.v = a.v;
    st.vy = a.vy;
    st.pitch = a.pitch;
    st.pitch_v = a.pitch_v;
    st.torso_pitch = a.torso_pitch;
    st.pelvis_pitch = a.pelvis_pitch;
    st.head_pitch = a.head_pitch;
    st.spine_bend = a.spine_bend;
    st.gait_phase = a.gait_phase;
    for (int leg = 0; leg < 4; ++leg) {
      st.legs[leg].hip = a.hip[leg];
      st.legs[leg].knee = a.knee[leg];
      st.legs[leg].hip_v = a.hip_v[leg];
      st.legs[leg].knee_v = a.knee_v[leg];
      st.legs[leg].prev_foot_x = a.prev_foot_x[leg];
      st.legs[leg].a_hip_flex = a.a_hip_flex[leg];
      st.legs[leg].a_hip_ext = a.a_hip_ext[leg];
      st.legs[leg].a_knee_flex = a.a_knee_flex[leg];
      st.legs[leg].a_knee_ext = a.a_knee_ext[leg];
      st.legs[leg].muscle_energy = a.muscle_energy[leg];
      st.legs[leg].fatigue = a.fatigue[leg];
    }

    const double body_h = agent_body_height(cfg_, a);
    const double gy = terrain_height(t_stage, a.x);
    const double gs = terrain_slope(t_stage, a.x);

    bio::CatLocomotionParams p;
    p.thigh_len = cfg_.thigh_len * a.morph_leg_scale;
    p.shank_len = cfg_.shank_len * a.morph_leg_scale;
    p.hip_stiffness = cfg_.hip_stiffness * a.morph_power_scale;
    p.knee_stiffness = cfg_.knee_stiffness * a.morph_power_scale;
    p.joint_damping = cfg_.joint_damping;
    p.traction_gain = cfg_.traction_gain;
    p.aero_drag = cfg_.aero_drag * weather_drag_mul(w_stage);
    p.body_height = body_h;
    p.ground_y = gy;
    p.ground_slope = gs;
    p.mu_ground *= weather_mu_mul(w_stage);
    p.wind_accel = weather_wind_accel_base(w_stage) + 0.18 * std::sin(0.8 * sim_time_ + 0.12 * a.x);
    p.drive_accel = cfg_.base_accel * (0.8 + 0.2 * a.morph_power_scale);
    p.base_drag = cfg_.drag;
    p.body_mass *= a.morph_mass_scale * a.morph_body_scale;
    p.body_inertia *= a.morph_mass_scale * a.morph_body_scale * a.morph_body_scale;

    bio::ControlInputs u;
    u.drive = drive;
    u.attack_bias = attack_bias;
    u.drag_bias = drag_bias;
    u.jitter = jitter;
    u.buff_mul = a.buff_mul;
    for (int leg = 0; leg < 4; ++leg) {
      u.hip_drive[leg] = std::clamp(out[4 + leg], -1.0, 1.0);
      u.knee_drive[leg] = std::clamp(out[8 + leg], -1.0, 1.0);
    }

    auto step_out = bio::step_cat(st, p, u, cfg_.dt);
    a.reward_accum -= 0.0018 * step_out.metabolic_cost * cfg_.dt;

    a.v = st.v;
    a.v = std::clamp(a.v, -6.0, 130.0);
    a.y = st.y;
    a.vy = st.vy;
    a.pitch = st.pitch;
    a.pitch_v = st.pitch_v;
    a.torso_pitch = st.torso_pitch;
    a.pelvis_pitch = st.pelvis_pitch;
    a.head_pitch = st.head_pitch;
    a.spine_bend = st.spine_bend;
    a.gait_phase = st.gait_phase;
    for (int leg = 0; leg < 4; ++leg) {
      a.hip[leg] = st.legs[leg].hip;
      a.knee[leg] = st.legs[leg].knee;
      a.hip_v[leg] = st.legs[leg].hip_v;
      a.knee_v[leg] = st.legs[leg].knee_v;
      a.prev_foot_x[leg] = st.legs[leg].prev_foot_x;
      a.a_hip_flex[leg] = st.legs[leg].a_hip_flex;
      a.a_hip_ext[leg] = st.legs[leg].a_hip_ext;
      a.a_knee_flex[leg] = st.legs[leg].a_knee_flex;
      a.a_knee_ext[leg] = st.legs[leg].a_knee_ext;
      a.muscle_energy[leg] = st.legs[leg].muscle_energy;
      a.fatigue[leg] = st.legs[leg].fatigue;
    }

    a.x += a.v * cfg_.dt;
    a.x = std::max(-5.0, a.x);

    // Pain model: 100m => 2% hp/s, 50m => 1%, 25m => 0.5%.
    dist_to_goal = std::max(0.0, cfg_.track_length_m - a.x);
    double pain_hp_per_sec = 2.0 * std::clamp(dist_to_goal / cfg_.track_length_m, 0.0, 1.0);
    double pain = pain_hp_per_sec * pain_mul * cfg_.dt;
    a.health -= pain;
    a.pain_accum += pain;

    if (a.x >= cfg_.track_length_m) {
      double t = a.life_time;
      a.last_finish_time = t;
      if (a.best_time < 0.0 || t < a.best_time) a.best_time = t;
      ++a.finishes;
      a.reward_accum += 80.0;
      a.buff_mul = 8.5;  // huge reward boost (10x "attack high" scale intent)
      a.buff_t = 5.0;
      fastest_time_ever_ = std::min(fastest_time_ever_, t);
      insert_global_time(static_cast<int>(&a - &agents_[0]), t);

      // Continue long-run loop.
      a.x = rng_.uniform(0.0, cfg_.track_length_m * 0.06);
      a.v = 0.0;
      a.y = terrain_height(t_stage, a.x) + body_h;
      a.vy = 0.0;
      a.pitch = 0.0;
      a.pitch_v = 0.0;
      a.torso_pitch = 0.0;
      a.pelvis_pitch = 0.0;
      a.head_pitch = 0.0;
      a.spine_bend = 0.0;
      a.life_time = rng_.uniform(0.0, 2.5);
      // Keep health continuous across finish so overhead value reflects real depletion.
      a.health = std::clamp(a.health, 0.0, 100.0);
      a.muscle_energy = {1.0, 1.0, 1.0, 1.0};
      a.fatigue = {0.0, 0.0, 0.0, 0.0};
    }

    if (a.health <= 0.0) {
      ++a.deaths;
      a.reward_accum -= 8.0;
      a.alive = false;
      a.health = 0.0;
      a.v = 0.0;
      a.vy = 0.0;
      a.buff_mul = 1.0;
      a.buff_t = 0.0;
      // Queue-based release: minimum 15s dead, then stagger respawns across time.
      const double release_base = sim_time_ + 15.0;
      respawn_release_cursor_ = std::max(respawn_release_cursor_, release_base);
      a.respawn_timer = respawn_release_cursor_;
      respawn_release_cursor_ += rng_.uniform(0.12, 0.35);  // randomized release cadence
    }
  }
}

int RaceSimulation::terrain_stage() const { return terrain_stage_from_time(cfg_, sim_time_); }

double RaceSimulation::terrain_height_at(double x) const { return terrain_height(terrain_stage(), x); }

double RaceSimulation::terrain_slope_at(double x) const { return terrain_slope(terrain_stage(), x); }

const char* RaceSimulation::terrain_name() const {
  switch (terrain_stage()) {
    case 0: return "Flat";
    case 1: return "Slope";
    case 2: return "Waves";
    default: return "Hurdles";
  }
}

int RaceSimulation::weather_stage() const { return weather_stage_from_time(cfg_, sim_time_); }

const char* RaceSimulation::weather_name() const {
  switch (weather_stage()) {
    case 0: return "Clear";
    case 1: return "Headwind";
    case 2: return "Tailwind";
    default: return "Rain";
  }
}

void RaceSimulation::apply_interactions() {
  const int n = static_cast<int>(agents_.size());
  for (int i = 0; i < n; ++i) {
    for (int j = i + 1; j < n; ++j) {
      double dx = std::abs(agents_[i].x - agents_[j].x);
      if (dx > cfg_.interaction_radius) continue;

      // Attack chance from neural stochasticity proxy.
      bool i_attack = rng_.chance(0.03);
      bool j_attack = rng_.chance(0.03);

      if (i_attack) {
        agents_[j].health -= 1.0;
        agents_[i].reward_accum += 4.0;
        agents_[i].buff_mul = std::max(agents_[i].buff_mul, 1.75);
        agents_[i].buff_t = std::max(agents_[i].buff_t, 5.0);
        agents_[i].attack_anim_t = std::max(agents_[i].attack_anim_t, 0.28);
      }
      if (j_attack) {
        agents_[i].health -= 1.0;
        agents_[j].reward_accum += 4.0;
        agents_[j].buff_mul = std::max(agents_[j].buff_mul, 1.75);
        agents_[j].buff_t = std::max(agents_[j].buff_t, 5.0);
        agents_[j].attack_anim_t = std::max(agents_[j].attack_anim_t, 0.28);
      }

      // Tug/drag interaction reward.
      if (dx <= cfg_.attack_range && rng_.chance(0.025)) {
        int lead = (agents_[i].x >= agents_[j].x) ? i : j;
        int lag = (lead == i) ? j : i;
        agents_[lag].v *= 0.65;
        agents_[lead].reward_accum += 2.5;
        agents_[lead].buff_mul = std::max(agents_[lead].buff_mul, 1.5);
        agents_[lead].buff_t = std::max(agents_[lead].buff_t, 5.0);
        agents_[lead].drag_anim_t = std::max(agents_[lead].drag_anim_t, 0.45);
        agents_[lag].drag_anim_t = std::max(agents_[lag].drag_anim_t, 0.25);
      }
    }
  }
}

void RaceSimulation::maybe_evolve() {
  const int n = static_cast<int>(agents_.size());
  if (n == 0) return;

  std::vector<double> speed_fit;
  speed_fit.reserve(n);
  std::vector<double> scalar_fit;
  scalar_fit.reserve(n);
  for (int i = 0; i < n; ++i) {
    speed_fit.push_back(objectives_of(agents_[i], cfg_.track_length_m).speed);
    scalar_fit.push_back(fitness_of(agents_[i], cfg_.track_length_m));
  }

  std::vector<int> order(n);
  for (int i = 0; i < n; ++i) order[i] = i;
  std::sort(order.begin(), order.end(), [&](int a, int b) {
    if (speed_fit[a] != speed_fit[b]) return speed_fit[a] > speed_fit[b];
    return scalar_fit[a] > scalar_fit[b];
  });

  std::vector<CatAgent> next;
  next.reserve(agents_.size());
  const int t_stage = terrain_stage();

  struct SpeciesData {
    int id = 0;
    int birth_generation = 1;
    int rep = -1;
    std::vector<int> members;
    double shared = 0.0;
  };
  std::vector<SpeciesData> species;
  species.reserve(64);
  constexpr double kSpecThresh = 0.95;
  for (int idx : order) {
    int sid = -1;
    for (int s = 0; s < static_cast<int>(species.size()); ++s) {
      if (genome_distance(agents_[idx].genome, agents_[species[s].rep].genome) <= kSpecThresh) {
        sid = s;
        break;
      }
    }
    if (sid < 0) {
      SpeciesData snew;
      snew.rep = idx;
      species.push_back(std::move(snew));
      sid = static_cast<int>(species.size()) - 1;
    }
    species[sid].members.push_back(idx);
  }

  for (auto& s : species) {
    const double denom = std::max(1.0, static_cast<double>(s.members.size()));
    for (int idx : s.members) {
      double f = std::max(0.0, speed_fit[idx]);
      s.shared += (f + 1.0) / denom;
    }
    s.shared = std::max(1e-6, s.shared);
  }

  // Assign stable species IDs by matching new representatives to previous generation representatives.
  std::vector<bool> ref_used(species_refs_.size(), false);
  std::vector<SpeciesRef> next_refs;
  next_refs.reserve(species.size());
  for (auto& s : species) {
    int best_ref = -1;
    double best_d = std::numeric_limits<double>::infinity();
    for (int r = 0; r < static_cast<int>(species_refs_.size()); ++r) {
      if (ref_used[r]) continue;
      double d = genome_distance(agents_[s.rep].genome, species_refs_[r].rep);
      if (d < best_d) {
        best_d = d;
        best_ref = r;
      }
    }

    if (best_ref >= 0 && best_d <= kSpecThresh * 1.15) {
      ref_used[best_ref] = true;
      s.id = species_refs_[best_ref].id;
      s.birth_generation = species_refs_[best_ref].birth_generation;
    } else {
      s.id = next_species_id_++;
      s.birth_generation = generation_;
    }

    for (int idx : s.members) agents_[idx].species_id = s.id;
    next_refs.push_back(SpeciesRef{s.id, s.birth_generation, agents_[s.rep].genome.copy()});
  }
  species_refs_ = std::move(next_refs);

  // Persist lineage rows per evolve event.
  if (!sim_dir_.empty()) {
    fs::create_directories(sim_dir_);
    fs::path lineage_path = fs::path(sim_dir_) / "SPECIES_LINEAGE.csv";
    bool write_header = !fs::exists(lineage_path);
    std::ofstream lin(lineage_path, std::ios::app);
    if (lin) {
      if (write_header) {
        lin << "generation,species_id,birth_generation,size,shared_fitness,best_scalar,mean_scalar\n";
      }
      for (const auto& s : species) {
        double best_sf = -1e18;
        double mean_sf = 0.0;
        for (int idx : s.members) {
          best_sf = std::max(best_sf, scalar_fit[idx]);
          mean_sf += scalar_fit[idx];
        }
        mean_sf /= std::max(1, static_cast<int>(s.members.size()));
        lin << generation_ << ',' << s.id << ',' << s.birth_generation << ','
            << s.members.size() << ',' << s.shared << ',' << best_sf << ',' << mean_sf << '\n';
      }
    }
  }
  species_count_ = static_cast<int>(species.size());
  dominant_species_size_ = 0;
  for (const auto& s : species) dominant_species_size_ = std::max(dominant_species_size_, static_cast<int>(s.members.size()));

  for (int i = 0; i < cfg_.elite && i < n; ++i) {
    CatAgent c = agents_[order[i]];
    c.net = c.genome.compile();
    // Keep elite physical lifecycle state to avoid generation-wide synchronization spikes.
    c.x = std::clamp(c.x + rng_.uniform(-0.5, 0.5), -5.0, cfg_.track_length_m * 0.40);
    c.y = terrain_height(t_stage, c.x) + agent_body_height(cfg_, c);
    c.v *= 0.6;
    c.vy = 0.0;
    c.pitch_v = 0.0;
    if (!c.alive) {
      c.health = 0.0;
      c.respawn_timer = std::max(sim_time_, c.respawn_timer) + rng_.uniform(0.0, 0.9);
    }
    c.life_pain_phase += rng_.uniform(0.0, 0.9);
    c.respawn_x_offset += rng_.uniform(-0.6, 0.6);
    c.brain_noise_phase += rng_.uniform(0.0, 0.9);
    c.reward_accum = 0.0;
    c.pain_accum = 0.0;
    c.finishes = 0;
    c.deaths = 0;
    c.last_finish_time = -1.0;
    c.best_time = -1.0;
    c.buff_mul = 1.0;
    c.buff_t = 0.0;
    c.species_id = agents_[order[i]].species_id;
    next.push_back(std::move(c));
  }

  auto pick_species = [&]() {
    double total = 0.0;
    for (const auto& s : species) total += s.shared;
    if (total <= 0.0) return rng_.uniform_int(0, static_cast<int>(species.size()) - 1);
    double r = rng_.uniform(0.0, total);
    double acc = 0.0;
    for (int i = 0; i < static_cast<int>(species.size()); ++i) {
      acc += species[i].shared;
      if (r <= acc) return i;
    }
    return static_cast<int>(species.size()) - 1;
  };

  auto pick_from_species = [&](int sid) {
    const auto& mem = species[sid].members;
    int k = std::max(2, std::min(cfg_.tournament, static_cast<int>(mem.size())));
    int best = mem[rng_.uniform_int(0, static_cast<int>(mem.size()) - 1)];
    for (int i = 1; i < k; ++i) {
      int cand = mem[rng_.uniform_int(0, static_cast<int>(mem.size()) - 1)];
      bool cand_better = (speed_fit[cand] > speed_fit[best]) ||
                         (speed_fit[cand] == speed_fit[best] && scalar_fit[cand] > scalar_fit[best]);
      if (cand_better) best = cand;
    }
    return best;
  };

  while (static_cast<int>(next.size()) < cfg_.population) {
    int s1 = pick_species();
    int p1_idx = pick_from_species(s1);
    int p2_idx = p1_idx;
    if (rng_.chance(0.82)) {
      p2_idx = pick_from_species(s1);
    } else {
      int s2 = pick_species();
      p2_idx = pick_from_species(s2);
    }
    const CatAgent& pa = agents_[p1_idx];
    const CatAgent& pb = agents_[p2_idx];
    const Genome& p1 = pa.genome;
    const Genome& p2 = pb.genome;

    Genome child = rng_.chance(cfg_.crossover_rate) ? crossover(p1, p2, rng_) : p1.copy();
    if (rng_.chance(cfg_.mutation_rate)) {
      child.mutate(rng_, cfg_.weight_std, cfg_.bias_std, cfg_.add_conn, cfg_.add_node);
    }

    // Inherit runtime state from one parent so the whole generation is not phase-reset together.
    CatAgent c = rng_.chance(0.5) ? pa : pb;
    c.genome = std::move(child);
    c.net = c.genome.compile();
    auto inherit = [&](double av, double bv) {
      if (rng_.chance(0.5)) return av;
      if (rng_.chance(0.5)) return bv;
      return 0.5 * (av + bv);
    };
    c.morph_leg_scale = inherit(pa.morph_leg_scale, pb.morph_leg_scale);
    c.morph_body_scale = inherit(pa.morph_body_scale, pb.morph_body_scale);
    c.morph_mass_scale = inherit(pa.morph_mass_scale, pb.morph_mass_scale);
    c.morph_power_scale = inherit(pa.morph_power_scale, pb.morph_power_scale);
    c.morph_height_offset = inherit(pa.morph_height_offset, pb.morph_height_offset);
    if (rng_.chance(0.42)) c.morph_leg_scale += rng_.normal(0.0, 0.035);
    if (rng_.chance(0.42)) c.morph_body_scale += rng_.normal(0.0, 0.030);
    if (rng_.chance(0.38)) c.morph_mass_scale += rng_.normal(0.0, 0.040);
    if (rng_.chance(0.42)) c.morph_power_scale += rng_.normal(0.0, 0.042);
    if (rng_.chance(0.45)) c.morph_height_offset += rng_.normal(0.0, 0.010);
    clamp_morphology(c);
    c.x = std::clamp(c.x + rng_.uniform(-1.2, 1.2), -5.0, cfg_.track_length_m * 0.40);
    c.y = terrain_height(t_stage, c.x) + agent_body_height(cfg_, c);
    c.v *= 0.45;
    c.vy = 0.0;
    c.pitch_v = 0.0;
    c.health = std::clamp(c.health + rng_.uniform(-14.0, 10.0), 8.0, 100.0);
    c.life_time = std::max(0.0, c.life_time + rng_.uniform(-7.0, 6.0));
    c.life_pain_mul = std::clamp(c.life_pain_mul + rng_.uniform(-0.25, 0.25), 0.50, 1.65);
    c.life_pain_phase += rng_.uniform(0.0, 1.4);
    c.respawn_x_offset += rng_.uniform(-0.9, 0.9);
    c.brain_noise_phase += rng_.uniform(0.0, 1.1);
    if (!c.alive) {
      c.health = 0.0;
      c.respawn_timer = std::max(sim_time_, c.respawn_timer) + rng_.uniform(0.0, 1.3);
    }
    c.reward_accum = 0.0;
    c.pain_accum = 0.0;
    c.finishes = 0;
    c.deaths = 0;
    c.last_finish_time = -1.0;
    c.best_time = -1.0;
    c.buff_mul = 1.0;
    c.buff_t = 0.0;
    c.species_id = rng_.chance(0.5) ? pa.species_id : pb.species_id;
    next.push_back(std::move(c));
  }

  // Replace only a fraction of the worst agents each evolution tick.
  // This avoids whole-population phase resets that can reintroduce lockstep behavior.
  const int replace_n = std::max(1, static_cast<int>(0.35 * n));
  const int offspring_start = std::min(cfg_.elite, static_cast<int>(next.size()) - 1);
  const int offspring_count = std::max(1, static_cast<int>(next.size()) - offspring_start);
  for (int r = 0; r < replace_n; ++r) {
    const int dst_idx = order[n - 1 - r];  // worst performers in current population
    const int src_idx = offspring_start + (r % offspring_count);
    agents_[dst_idx] = next[src_idx];
  }
  ++generation_;
}

void RaceSimulation::update_top10() {
  std::sort(top10_.begin(), top10_.end(), [](const auto& a, const auto& b) { return a.best_time < b.best_time; });
  if (top10_.size() > 10) top10_.resize(10);
}

void RaceSimulation::insert_global_time(int idx, double finish_time) {
  // Keep only the best time per agent index.
  for (auto it = top10_.begin(); it != top10_.end(); ++it) {
    if (it->idx == idx) {
      if (finish_time >= it->best_time) return;  // not an improvement
      top10_.erase(it);  // improved: remove old record before reinserting
      break;
    }
  }

  LeaderboardEntry e;
  e.idx = idx;
  e.best_time = finish_time;
  e.sim_time_when_set = sim_time_;

  auto it = std::upper_bound(top10_.begin(), top10_.end(), e.best_time,
                             [](double t, const LeaderboardEntry& row) { return t < row.best_time; });
  top10_.insert(it, e);
  if (top10_.size() > 10) top10_.resize(10);
}

std::string RaceSimulation::resolve_or_create_sim_dir(const std::string& root, int requested_sim) {
  fs::create_directories(root);
  if (requested_sim > 0) {
    fs::path p = fs::path(root) / ("sim " + std::to_string(requested_sim));
    fs::create_directories(p);
    return p.string();
  }

  int max_n = 0;
  for (const auto& e : fs::directory_iterator(root)) {
    if (!e.is_directory()) continue;
    auto name = e.path().filename().string();
    if (name.rfind("sim ", 0) == 0) {
      try {
        int n = std::stoi(name.substr(4));
        max_n = std::max(max_n, n);
      } catch (...) {
      }
    }
  }

  fs::path p = fs::path(root) / ("sim " + std::to_string(max_n + 1));
  fs::create_directories(p);
  return p.string();
}

bool RaceSimulation::save_checkpoint(const std::string& sim_dir) const {
  sim_dir_ = sim_dir;
  fs::create_directories(sim_dir);
  fs::path checkpoint_path = fs::path(sim_dir) / "checkpoint.txt";
  std::ofstream out(checkpoint_path);
  if (!out) return false;

  out << "ELLAB_RACE_CHECKPOINT " << kCheckpointVersion << '\n';
  out << cfg_.population << ' ' << cfg_.dt << ' ' << cfg_.track_length_m << ' ' << cfg_.seed << '\n';
  out << sim_time_ << ' ' << since_evolve_ << ' ' << fastest_time_ever_ << ' ' << generation_ << '\n';
  out << next_species_id_ << ' ' << species_refs_.size() << '\n';
  for (const auto& ref : species_refs_) {
    out << ref.id << ' ' << ref.birth_generation << '\n';
    write_genome(out, ref.rep);
  }
  out << top10_.size() << '\n';
  for (const auto& e : top10_) {
    out << e.idx << ' ' << e.best_time << ' ' << e.sim_time_when_set << '\n';
  }
  out << agents_.size() << '\n';

  for (const auto& a : agents_) {
    out << a.x << ' ' << a.y << ' ' << a.v << ' ' << a.vy << ' ' << a.pitch << ' ' << a.pitch_v << ' '
        << a.torso_pitch << ' ' << a.pelvis_pitch << ' ' << a.head_pitch << ' ' << a.spine_bend << ' '
        << a.health << ' ' << a.age << ' ' << a.life_time << ' ' << a.last_finish_time
        << ' ' << a.best_time << ' ' << a.finishes << ' ' << a.deaths << ' ' << a.buff_mul << ' ' << a.buff_t << ' '
        << a.reward_accum << ' ' << a.pain_accum << ' ' << a.species_id << ' '
        << a.morph_leg_scale << ' ' << a.morph_body_scale << ' ' << a.morph_mass_scale << ' ' << a.morph_power_scale << ' ' << a.morph_height_offset << ' '
        << a.gait_phase << ' ' << a.attack_anim_t << ' ' << a.drag_anim_t << ' ' << (a.alive ? 1 : 0) << ' ' << a.respawn_timer << ' '
        << a.life_pain_mul << ' ' << a.life_pain_phase << ' ' << a.respawn_x_offset << ' ' << a.brain_noise_phase << '\n';
    for (int leg = 0; leg < 4; ++leg) {
      out << a.hip[leg] << ' ' << a.knee[leg] << ' ' << a.hip_v[leg] << ' ' << a.knee_v[leg] << ' ' << a.prev_foot_x[leg]
          << ' ' << a.a_hip_flex[leg] << ' ' << a.a_hip_ext[leg] << ' ' << a.a_knee_flex[leg] << ' ' << a.a_knee_ext[leg]
          << ' ' << a.muscle_energy[leg] << ' ' << a.fatigue[leg] << '\n';
    }
    write_genome(out, a.genome);
  }

  out.flush();
  out.close();

  // Append every latest checkpoint snapshot to allcheckpoints.txt history log.
  {
    fs::path history_path = fs::path(sim_dir) / "allcheckpoints.txt";
    std::ifstream in_checkpoint(checkpoint_path);
    bool write_header = !fs::exists(history_path) || fs::file_size(history_path) == 0;
    std::ofstream out_history(history_path, std::ios::app);
    if (in_checkpoint && out_history) {
      if (write_header) {
        out_history << "EVOLUTIONARY LOCOMOTION LAB - ALL CHECKPOINT HISTORY\n";
        out_history << "=====================================================\n";
        out_history << "This file is an append-only, human-readable history of every checkpoint save.\n";
        out_history << "Each snapshot block contains:\n";
        out_history << "1) A detailed summary section (easy to read)\n";
        out_history << "2) The exact raw checkpoint payload copied from checkpoint.txt (machine/state truth)\n";
        out_history << "\n";
        out_history << "How to interpret major values:\n";
        out_history << "- sim_time: total simulation seconds elapsed.\n";
        out_history << "- wall_clock_local: your local machine time at snapshot save.\n";
        out_history << "- render_fps_at_snapshot: latest FPS value reported by the viewer at save moment.\n";
        out_history << "- generation: current evolution generation index.\n";
        out_history << "- fastest_time_ever: best completed 100m time ever seen. '1e+18' means no finish yet.\n";
        out_history << "- population: number of active agents in this run.\n";
        out_history << "- species_count / dominant_species_size: diversity status from speciation step.\n";
        out_history << "- top10_count: number of valid global top-times currently known.\n";
        out_history << "- checkpoint_version: serialization format version.\n";
        out_history << "\n";
        out_history << "Per-agent key fields in raw payload (in order):\n";
        out_history << "x y v vy pitch pitch_v torso_pitch pelvis_pitch head_pitch spine_bend\n";
        out_history << "health age life_time last_finish_time best_time finishes deaths\n";
        out_history << "buff_mul buff_t reward_accum pain_accum species_id\n";
        out_history << "morph_leg_scale morph_body_scale morph_mass_scale morph_power_scale morph_height_offset\n";
        out_history << "gait_phase attack_anim_t drag_anim_t alive respawn_timer life_pain_mul life_pain_phase respawn_x_offset brain_noise_phase\n";
        out_history << "\n";
        out_history << "Then for each of 4 legs per agent:\n";
        out_history << "hip knee hip_v knee_v prev_foot_x a_hip_flex a_hip_ext a_knee_flex a_knee_ext muscle_energy fatigue\n";
        out_history << "\n";
        out_history << "Then genome blocks:\n";
        out_history << "- input_count output_count next_hidden_id\n";
        out_history << "- hidden node list\n";
        out_history << "- connection list\n";
        out_history << "\n";
        out_history << "NOTE:\n";
        out_history << "- This file can grow large over long runs.\n";
        out_history << "- Use SIM_SUMMARY.txt for quick current status.\n";
        out_history << "- Use SPECIES_LINEAGE.csv for generation-by-generation species trends.\n";
        out_history << "=====================================================\n\n";
      }

      out_history << "----- CHECKPOINT SNAPSHOT BEGIN -----\n";
      out_history << "summary.generation=" << generation_ << "\n";
      {
        auto now = std::chrono::system_clock::now();
        std::time_t tt = std::chrono::system_clock::to_time_t(now);
        std::tm tm_local{};
#if defined(_WIN32)
        localtime_s(&tm_local, &tt);
#else
        localtime_r(&tt, &tm_local);
#endif
        std::ostringstream ts;
        ts << std::put_time(&tm_local, "%Y-%m-%d %H:%M:%S");
        out_history << "summary.wall_clock_local=" << ts.str() << "\n";
      }
      out_history << "summary.sim_time_seconds=" << sim_time_ << "\n";
      {
        long long total_sec = static_cast<long long>(std::floor(std::max(0.0, sim_time_)));
        long long hh = total_sec / 3600;
        long long mm = (total_sec / 60) % 60;
        long long ss = total_sec % 60;
        out_history << "summary.sim_time_hms=" << hh << "h "
                    << std::setw(2) << std::setfill('0') << mm << "m "
                    << std::setw(2) << std::setfill('0') << ss << "s\n";
      }
      out_history << "summary.render_fps_at_snapshot=" << last_snapshot_fps_ << "\n";
      out_history << "summary.population=" << agents_.size() << "\n";
      out_history << "summary.species_count=" << species_count_ << "\n";
      out_history << "summary.dominant_species_size=" << dominant_species_size_ << "\n";
      out_history << "summary.fastest_time_ever=" << fastest_time_ever_ << "\n";
      out_history << "summary.top10_count=" << top10_.size() << "\n";
      out_history << "summary.checkpoint_version=" << kCheckpointVersion << "\n";
      out_history << "summary.track_length_m=" << cfg_.track_length_m << "\n";
      out_history << "summary.dt=" << cfg_.dt << "\n";
      out_history << "summary.seed=" << cfg_.seed << "\n";
      out_history << "summary.terrain_curriculum=" << (cfg_.terrain_curriculum ? "true" : "false") << "\n";
      out_history << "summary.weather_curriculum=" << (cfg_.weather_curriculum ? "true" : "false") << "\n";
      out_history << "summary.evolve_every_seconds=" << cfg_.evolve_every_seconds << "\n";
      out_history << "summary.checkpoint_every_seconds=" << cfg_.checkpoint_every_seconds << "\n";
      out_history << "----- RAW CHECKPOINT PAYLOAD -----\n";
      out_history << in_checkpoint.rdbuf();
      out_history << "\n----- CHECKPOINT SNAPSHOT END -----\n\n";
    }
  }

  return write_summary_txt(sim_dir);
}

bool RaceSimulation::load_checkpoint(const std::string& sim_dir) {
  sim_dir_ = sim_dir;
  std::ifstream in(fs::path(sim_dir) / "checkpoint.txt");
  if (!in) return false;

  std::string magic;
  int version = 0;
  in >> magic >> version;
  if (magic != "ELLAB_RACE_CHECKPOINT") return false;
  if (version < 1 || version > kCheckpointVersion) return false;

  int pop = 0;
  double dt = 0.0;
  double track = 0.0;
  int seed = 0;
  in >> pop >> dt >> track >> seed;

  cfg_.population = pop;
  cfg_.dt = dt;
  cfg_.track_length_m = track;
  cfg_.seed = seed;

  in >> sim_time_ >> since_evolve_ >> fastest_time_ever_ >> generation_;
  next_species_id_ = 1;
  species_refs_.clear();
  if (version >= 9) {
    size_t refn = 0;
    in >> next_species_id_ >> refn;
    species_refs_.reserve(refn);
    for (size_t i = 0; i < refn; ++i) {
      SpeciesRef ref{};
      in >> ref.id >> ref.birth_generation;
      if (!read_genome(in, ref.rep)) return false;
      species_refs_.push_back(std::move(ref));
    }
  }

  top10_.clear();
  if (version >= 2) {
    size_t topn = 0;
    in >> topn;
    top10_.reserve(topn);
    for (size_t i = 0; i < topn; ++i) {
      LeaderboardEntry e{};
      in >> e.idx >> e.best_time >> e.sim_time_when_set;
      top10_.push_back(e);
    }
  }

  size_t n = 0;
  in >> n;
  agents_.clear();
  agents_.reserve(n);

  for (size_t i = 0; i < n; ++i) {
    CatAgent a;
    if (version >= 13) {
      in >> a.x >> a.y >> a.v >> a.vy >> a.pitch >> a.pitch_v >> a.torso_pitch >> a.pelvis_pitch >> a.head_pitch >> a.spine_bend
         >> a.health >> a.age >> a.life_time >> a.last_finish_time >> a.best_time >> a.finishes >> a.deaths >> a.buff_mul >> a.buff_t >> a.reward_accum >> a.pain_accum
         >> a.species_id
         >> a.morph_leg_scale >> a.morph_body_scale >> a.morph_mass_scale >> a.morph_power_scale >> a.morph_height_offset
         >> a.gait_phase >> a.attack_anim_t >> a.drag_anim_t;
      int alive_i = 1;
      in >> alive_i >> a.respawn_timer >> a.life_pain_mul >> a.life_pain_phase >> a.respawn_x_offset >> a.brain_noise_phase;
      a.alive = (alive_i != 0);
    } else if (version >= 12) {
      in >> a.x >> a.y >> a.v >> a.vy >> a.pitch >> a.pitch_v >> a.torso_pitch >> a.pelvis_pitch >> a.head_pitch >> a.spine_bend
         >> a.health >> a.age >> a.life_time >> a.last_finish_time >> a.best_time >> a.finishes >> a.deaths >> a.buff_mul >> a.buff_t >> a.reward_accum >> a.pain_accum
         >> a.species_id
         >> a.morph_leg_scale >> a.morph_body_scale >> a.morph_mass_scale >> a.morph_power_scale >> a.morph_height_offset
         >> a.gait_phase >> a.attack_anim_t >> a.drag_anim_t;
      int alive_i = 1;
      in >> alive_i >> a.respawn_timer >> a.life_pain_mul >> a.life_pain_phase >> a.respawn_x_offset;
      a.alive = (alive_i != 0);
      a.brain_noise_phase = rng_.uniform(0.0, 6.28318530718);
    } else if (version >= 11) {
      in >> a.x >> a.y >> a.v >> a.vy >> a.pitch >> a.pitch_v >> a.torso_pitch >> a.pelvis_pitch >> a.head_pitch >> a.spine_bend
         >> a.health >> a.age >> a.life_time >> a.last_finish_time >> a.best_time >> a.finishes >> a.deaths >> a.buff_mul >> a.buff_t >> a.reward_accum >> a.pain_accum
         >> a.species_id
         >> a.morph_leg_scale >> a.morph_body_scale >> a.morph_mass_scale >> a.morph_power_scale >> a.morph_height_offset
         >> a.gait_phase >> a.attack_anim_t >> a.drag_anim_t;
      int alive_i = 1;
      in >> alive_i >> a.respawn_timer >> a.life_pain_mul >> a.life_pain_phase >> a.respawn_x_offset;
      a.alive = (alive_i != 0);
      // v11 stored respawn_timer as relative seconds.
      a.respawn_timer = sim_time_ + std::max(0.0, a.respawn_timer);
      a.brain_noise_phase = rng_.uniform(0.0, 6.28318530718);
    } else if (version >= 10) {
      in >> a.x >> a.y >> a.v >> a.vy >> a.pitch >> a.pitch_v >> a.torso_pitch >> a.pelvis_pitch >> a.head_pitch >> a.spine_bend
         >> a.health >> a.age >> a.life_time >> a.last_finish_time >> a.best_time >> a.finishes >> a.deaths >> a.buff_mul >> a.buff_t >> a.reward_accum >> a.pain_accum
         >> a.species_id
         >> a.morph_leg_scale >> a.morph_body_scale >> a.morph_mass_scale >> a.morph_power_scale >> a.morph_height_offset
         >> a.gait_phase >> a.attack_anim_t >> a.drag_anim_t;
      int alive_i = 1;
      in >> alive_i >> a.respawn_timer;
      a.alive = (alive_i != 0);
      a.life_pain_mul = 1.0;
      a.life_pain_phase = 0.0;
      a.respawn_x_offset = 0.0;
      a.brain_noise_phase = rng_.uniform(0.0, 6.28318530718);
    } else if (version >= 9) {
      in >> a.x >> a.y >> a.v >> a.vy >> a.pitch >> a.pitch_v >> a.torso_pitch >> a.pelvis_pitch >> a.head_pitch >> a.spine_bend
         >> a.health >> a.age >> a.life_time >> a.last_finish_time >> a.best_time >> a.finishes >> a.deaths >> a.buff_mul >> a.buff_t >> a.reward_accum >> a.pain_accum
         >> a.species_id
         >> a.morph_leg_scale >> a.morph_body_scale >> a.morph_mass_scale >> a.morph_power_scale >> a.morph_height_offset;
      a.alive = (a.health > 0.0);
      a.respawn_timer = 0.0;
      a.life_pain_mul = 1.0;
      a.life_pain_phase = 0.0;
      a.respawn_x_offset = 0.0;
      a.brain_noise_phase = rng_.uniform(0.0, 6.28318530718);
    } else if (version >= 8) {
      in >> a.x >> a.y >> a.v >> a.vy >> a.pitch >> a.pitch_v >> a.torso_pitch >> a.pelvis_pitch >> a.head_pitch >> a.spine_bend
         >> a.health >> a.age >> a.life_time >> a.last_finish_time >> a.best_time >> a.finishes >> a.deaths >> a.buff_mul >> a.buff_t >> a.reward_accum >> a.pain_accum
         >> a.morph_leg_scale >> a.morph_body_scale >> a.morph_mass_scale >> a.morph_power_scale >> a.morph_height_offset;
      a.species_id = 0;
    } else if (version >= 6) {
      in >> a.x >> a.y >> a.v >> a.vy >> a.pitch >> a.pitch_v >> a.torso_pitch >> a.pelvis_pitch >> a.head_pitch >> a.spine_bend
         >> a.health >> a.age >> a.life_time >> a.last_finish_time >> a.best_time >> a.finishes >> a.deaths >> a.buff_mul >> a.buff_t >> a.reward_accum >> a.pain_accum;
      a.species_id = 0;
      a.morph_leg_scale = 1.0;
      a.morph_body_scale = 1.0;
      a.morph_mass_scale = 1.0;
      a.morph_power_scale = 1.0;
      a.morph_height_offset = 0.0;
    } else if (version >= 5) {
      in >> a.x >> a.y >> a.v >> a.vy >> a.pitch >> a.pitch_v >> a.health >> a.age >> a.life_time >> a.last_finish_time >> a.best_time >> a.finishes >> a.deaths >> a.buff_mul >> a.buff_t >> a.reward_accum >> a.pain_accum;
      a.torso_pitch = a.pitch;
      a.pelvis_pitch = a.pitch;
      a.head_pitch = 0.0;
      a.spine_bend = 0.0;
      a.species_id = 0;
      a.morph_leg_scale = 1.0;
      a.morph_body_scale = 1.0;
      a.morph_mass_scale = 1.0;
      a.morph_power_scale = 1.0;
      a.morph_height_offset = 0.0;
    } else {
      in >> a.x >> a.v >> a.health >> a.age >> a.life_time >> a.last_finish_time >> a.best_time >> a.finishes >> a.deaths >> a.buff_mul >> a.buff_t >> a.reward_accum >> a.pain_accum;
      a.y = cfg_.body_height;
      a.vy = 0.0;
      a.pitch = 0.0;
      a.pitch_v = 0.0;
      a.torso_pitch = 0.0;
      a.pelvis_pitch = 0.0;
      a.head_pitch = 0.0;
      a.spine_bend = 0.0;
      a.species_id = 0;
      a.morph_leg_scale = 1.0;
      a.morph_body_scale = 1.0;
      a.morph_mass_scale = 1.0;
      a.morph_power_scale = 1.0;
      a.morph_height_offset = 0.0;
    }
    clamp_morphology(a);
    if (a.life_pain_mul <= 0.0) a.life_pain_mul = 1.0;
    if (version >= 3 && version < 10) {
      in >> a.gait_phase >> a.attack_anim_t >> a.drag_anim_t;
    }
    if (version >= 4) {
      for (int leg = 0; leg < 4; ++leg) {
        in >> a.hip[leg] >> a.knee[leg] >> a.hip_v[leg] >> a.knee_v[leg] >> a.prev_foot_x[leg];
        if (version >= 5) {
          in >> a.a_hip_flex[leg] >> a.a_hip_ext[leg] >> a.a_knee_flex[leg] >> a.a_knee_ext[leg];
          if (version >= 7) {
            in >> a.muscle_energy[leg] >> a.fatigue[leg];
          } else {
            a.muscle_energy[leg] = 1.0;
            a.fatigue[leg] = 0.0;
          }
        }
      }
    }
    if (!read_genome(in, a.genome)) return false;
    a.net = a.genome.compile();
    agents_.push_back(std::move(a));
  }

  // Break lockstep after loading legacy or synchronized checkpoints.
  for (size_t i = 0; i < agents_.size(); ++i) {
    auto& a = agents_[i];
    if (a.life_pain_mul <= 0.0 || !std::isfinite(a.life_pain_mul)) a.life_pain_mul = rng_.uniform(0.55, 1.55);
    if (!std::isfinite(a.life_pain_phase)) a.life_pain_phase = 0.0;
    if (!std::isfinite(a.respawn_x_offset)) a.respawn_x_offset = 0.0;
    if (!std::isfinite(a.brain_noise_phase)) a.brain_noise_phase = rng_.uniform(0.0, 6.28318530718);
    if (!a.alive) a.health = 0.0;
    a.life_pain_phase += rng_.uniform(0.0, 6.28318530718);
    a.respawn_x_offset += rng_.uniform(-1.0, cfg_.track_length_m * 0.18);
    if (!a.alive) {
      a.respawn_timer = std::max(a.respawn_timer, sim_time_);
      a.respawn_timer += 0.11 * static_cast<double>(i % 97);
    }
  }
  respawn_release_cursor_ = sim_time_ + 15.0;

  // Backward compatibility: reconstruct leaderboard when loading old checkpoint formats.
  if (version < 2) {
    for (int i = 0; i < static_cast<int>(agents_.size()); ++i) {
      if (agents_[i].best_time > 0.0) insert_global_time(i, agents_[i].best_time);
    }
  }

  update_top10();
  return true;
}

bool RaceSimulation::write_summary_txt(const std::string& sim_dir) const {
  std::ofstream out(fs::path(sim_dir) / "SIM_SUMMARY.txt");
  if (!out) return false;
  out << "FastestTimeSeconds=";
  if (has_fastest()) out << fastest_time_ever_ << '\n';
  else out << "N/A\n";
  out << "SimRuntimeSeconds=" << sim_time_ << '\n';
  out << "Generation=" << generation_ << '\n';
  out << "Population=" << agents_.size() << '\n';
  out << "SpeciesCount=" << species_count_ << '\n';
  out << "DominantSpeciesSize=" << dominant_species_size_ << '\n';
  out << "CheckpointVersion=" << kCheckpointVersion << '\n';
  return true;
}

}  // namespace ellab
