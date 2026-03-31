#include "ellab/experiments/store.hpp"

#include <algorithm>
#include <filesystem>
#include <fstream>
#include <sstream>

namespace ellab {
namespace fs = std::filesystem;

namespace {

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

}  // namespace

std::string ensure_run_dir(const EvolutionConfig& evo) {
  fs::path p = fs::path(evo.out_dir) / evo.run_name;
  fs::create_directories(p / "checkpoints");
  return p.string();
}

void save_manifest(const std::string& run_dir, const PhysicsConfig& phy, const MorphologyConfig& morph,
                   const EvolutionConfig& evo) {
  std::ofstream out(fs::path(run_dir) / "manifest.json");
  out << "{\n";
  out << "  \"physics\": {\"dt\": " << phy.dt << ", \"eval_seconds\": " << phy.eval_seconds
      << ", \"terrain\": \"" << to_string(phy.terrain) << "\"},\n";
  out << "  \"morphology\": {\"limb_count\": " << morph.limb_count
      << ", \"joints_per_limb\": " << morph.joints_per_limb << "},\n";
  out << "  \"evolution\": {\"population_size\": " << evo.population_size
      << ", \"generations\": " << evo.generations << ", \"worlds\": " << evo.worlds << "}\n";
  out << "}\n";
}

void save_metrics(const std::string& run_dir, const std::vector<MetricRow>& rows) {
  std::ofstream out(fs::path(run_dir) / "metrics.csv");
  out << "generation,best_fitness,avg_fitness,best_distance,best_energy,best_stability,fall_count\n";
  for (const auto& r : rows) {
    out << r.generation << ',' << r.best_fitness << ',' << r.avg_fitness << ',' << r.best_distance << ','
        << r.best_energy << ',' << r.best_stability << ',' << r.fall_count << '\n';
  }
}

void save_checkpoint(const std::string& run_dir, int generation, const Genome& best_genome,
                     const std::vector<Genome>& best_by_generation) {
  std::ostringstream name;
  name << "gen_";
  name.width(4);
  name.fill('0');
  name << generation << ".ckpt";

  std::ofstream out(fs::path(run_dir) / "checkpoints" / name.str());
  out << generation << '\n';
  write_genome(out, best_genome);
  out << best_by_generation.size() << '\n';
  for (const auto& g : best_by_generation) write_genome(out, g);
}

bool load_checkpoint(const std::string& path, Genome& best, std::vector<Genome>& history,
                     int& generation) {
  std::ifstream in(path);
  if (!in) return false;

  in >> generation;
  if (!read_genome(in, best)) return false;

  size_t hn = 0;
  in >> hn;
  history.clear();
  history.reserve(hn);
  for (size_t i = 0; i < hn; ++i) {
    Genome g;
    if (!read_genome(in, g)) return false;
    history.push_back(g);
  }
  return true;
}

std::vector<std::string> list_runs(const std::string& base_dir) {
  std::vector<std::string> out;
  if (!fs::exists(base_dir)) return out;
  for (const auto& e : fs::directory_iterator(base_dir)) {
    if (e.is_directory()) out.push_back(e.path().string());
  }
  std::sort(out.begin(), out.end());
  return out;
}

}  // namespace ellab
