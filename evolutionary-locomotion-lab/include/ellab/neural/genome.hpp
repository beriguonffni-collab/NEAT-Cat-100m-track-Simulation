#pragma once

#include <unordered_map>
#include <vector>

#include "ellab/core/random.hpp"

namespace ellab {

struct NodeGene {
  int node_id{};
  double bias{};
};

struct ConnectionGene {
  int src{};
  int dst{};
  double weight{};
  bool enabled{true};
};

class CompiledNetwork {
 public:
  std::vector<int> order;
  std::unordered_map<int, std::vector<std::pair<int, double>>> incoming;
  std::unordered_map<int, double> biases;
  std::vector<int> output_ids;

  std::vector<double> forward(const std::vector<double>& inputs) const;
};

class Genome {
 public:
  int input_count{0};
  int output_count{0};
  int next_hidden_id{100};

  std::vector<NodeGene> hidden_nodes;
  std::vector<ConnectionGene> connections;

  static Genome random_dense(int input_count, int output_count, Rng& rng);
  Genome copy() const;
  CompiledNetwork compile() const;

  void mutate(Rng& rng, double weight_std, double bias_std, double add_connection_rate,
              double add_node_rate);
};

Genome crossover(const Genome& a, const Genome& b, Rng& rng);
const Genome& tournament_select(const std::vector<std::pair<double, int>>& scored_indices,
                                const std::vector<Genome>& population, int size, Rng& rng);

}  // namespace ellab
