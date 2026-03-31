#include <filesystem>
#include <iostream>
#include <string>

#include "ellab/core/config.hpp"
#include "ellab/experiments/store.hpp"
#include "ellab/visualization/replay.hpp"

namespace fs = std::filesystem;

int main(int argc, char** argv) {
  if (argc < 2) {
    std::cerr << "Usage: ellab_replay <run_dir> [--generation-index N]\n";
    return 1;
  }

  std::string run_dir = argv[1];
  int generation_index = -1;
  for (int i = 2; i + 1 < argc; ++i) {
    if (std::string(argv[i]) == "--generation-index") generation_index = std::stoi(argv[i + 1]);
  }

  fs::path checkpoint_dir = fs::path(run_dir) / "checkpoints";
  if (!fs::exists(checkpoint_dir)) {
    std::cerr << "Checkpoint dir missing: " << checkpoint_dir << "\n";
    return 1;
  }

  fs::path latest;
  for (const auto& e : fs::directory_iterator(checkpoint_dir)) {
    if (!e.is_regular_file()) continue;
    if (latest.empty() || e.path().filename().string() > latest.filename().string()) latest = e.path();
  }
  if (latest.empty()) {
    std::cerr << "No checkpoint files in " << checkpoint_dir << "\n";
    return 1;
  }

  ellab::Genome best;
  std::vector<ellab::Genome> history;
  int generation = 0;
  if (!ellab::load_checkpoint(latest.string(), best, history, generation)) {
    std::cerr << "Failed to load checkpoint: " << latest << "\n";
    return 1;
  }

  ellab::PhysicsConfig phy;
  ellab::MorphologyConfig morph;

  if (!history.empty()) {
    int idx = generation_index >= 0 ? generation_index : static_cast<int>(history.size()) - 1;
    idx = std::max(0, std::min(idx, static_cast<int>(history.size()) - 1));
    ellab::replay_genome_ascii(history[idx], phy, morph, 500);
  } else {
    ellab::replay_genome_ascii(best, phy, morph, 500);
  }

  return 0;
}
