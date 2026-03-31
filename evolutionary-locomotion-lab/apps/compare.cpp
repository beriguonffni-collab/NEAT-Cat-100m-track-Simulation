#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>

namespace fs = std::filesystem;

struct Row {
  int generation = 0;
  double best = 0.0;
  double avg = 0.0;
  double dist = 0.0;
};

int main(int argc, char** argv) {
  if (argc < 2) {
    std::cerr << "Usage: ellab_compare <run_dir...>\n";
    return 1;
  }

  for (int i = 1; i < argc; ++i) {
    fs::path p = fs::path(argv[i]) / "metrics.csv";
    std::ifstream in(p);
    if (!in) {
      std::cerr << "Missing metrics: " << p << "\n";
      continue;
    }

    std::string line;
    std::getline(in, line);
    Row best_row;
    Row last;
    bool has = false;
    while (std::getline(in, line)) {
      std::stringstream ss(line);
      std::string tok;
      Row r;
      std::getline(ss, tok, ','); r.generation = std::stoi(tok);
      std::getline(ss, tok, ','); r.best = std::stod(tok);
      std::getline(ss, tok, ','); r.avg = std::stod(tok);
      std::getline(ss, tok, ','); r.dist = std::stod(tok);
      last = r;
      if (!has || r.best > best_row.best) best_row = r;
      has = true;
    }
    if (!has) continue;

    std::cout << fs::path(argv[i]).filename().string() << " | best=" << best_row.best << " @gen "
              << best_row.generation << " | last_avg=" << last.avg << " | last_dist=" << last.dist << "\n";
  }
  return 0;
}
