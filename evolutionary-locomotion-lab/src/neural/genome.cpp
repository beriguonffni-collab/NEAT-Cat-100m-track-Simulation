#include "ellab/neural/genome.hpp"

#include <algorithm>
#include <cmath>
#include <unordered_set>

namespace ellab {
namespace {
constexpr int kOutputBase = 10000;
}

std::vector<double> CompiledNetwork::forward(const std::vector<double>& inputs) const {
  std::unordered_map<int, double> values;
  values.reserve(order.size() + 16);
  for (int i = 0; i < static_cast<int>(inputs.size()); ++i) values[i] = inputs[i];

  for (int node_id : order) {
    if (node_id < static_cast<int>(inputs.size())) continue;
    double total = 0.0;
    auto bit = biases.find(node_id);
    if (bit != biases.end()) total = bit->second;

    auto it = incoming.find(node_id);
    if (it != incoming.end()) {
      for (const auto& edge : it->second) {
        auto vit = values.find(edge.first);
        if (vit != values.end()) total += vit->second * edge.second;
      }
    }
    values[node_id] = std::tanh(total);
  }

  std::vector<double> out;
  out.reserve(output_ids.size());
  for (int oid : output_ids) {
    auto it = values.find(oid);
    out.push_back(it == values.end() ? 0.0 : it->second);
  }
  return out;
}

Genome Genome::random_dense(int in_count, int out_count, Rng& rng) {
  Genome g;
  g.input_count = in_count;
  g.output_count = out_count;
  for (int i = 0; i < in_count; ++i) {
    for (int o = 0; o < out_count; ++o) {
      g.connections.push_back({i, kOutputBase + o, rng.uniform(-1.0, 1.0), true});
    }
  }
  return g;
}

Genome Genome::copy() const { return *this; }

CompiledNetwork Genome::compile() const {
  CompiledNetwork cn;

  for (const auto& c : connections) {
    if (!c.enabled) continue;
    cn.incoming[c.dst].push_back({c.src, c.weight});
  }
  for (const auto& n : hidden_nodes) cn.biases[n.node_id] = n.bias;
  for (int o = 0; o < output_count; ++o) {
    cn.output_ids.push_back(kOutputBase + o);
    if (!cn.biases.count(kOutputBase + o)) cn.biases[kOutputBase + o] = 0.0;
  }

  cn.order.reserve(input_count + hidden_nodes.size() + output_count);
  for (int i = 0; i < input_count; ++i) cn.order.push_back(i);
  std::vector<int> hidden_ids;
  hidden_ids.reserve(hidden_nodes.size());
  for (const auto& n : hidden_nodes) hidden_ids.push_back(n.node_id);
  std::sort(hidden_ids.begin(), hidden_ids.end());
  for (int id : hidden_ids) cn.order.push_back(id);
  for (int o = 0; o < output_count; ++o) cn.order.push_back(kOutputBase + o);

  return cn;
}

void Genome::mutate(Rng& rng, double weight_std, double bias_std, double add_connection_rate,
                    double add_node_rate) {
  for (auto& c : connections) {
    if (rng.chance(0.85)) c.weight += rng.normal(0.0, weight_std);
  }
  for (auto& n : hidden_nodes) {
    if (rng.chance(0.70)) n.bias += rng.normal(0.0, bias_std);
  }

  if (rng.chance(add_connection_rate)) {
    std::vector<int> sources;
    std::vector<int> dests;
    for (int i = 0; i < input_count; ++i) sources.push_back(i);
    for (const auto& n : hidden_nodes) {
      sources.push_back(n.node_id);
      dests.push_back(n.node_id);
    }
    for (int o = 0; o < output_count; ++o) dests.push_back(kOutputBase + o);

    for (int tries = 0; tries < 30 && !sources.empty() && !dests.empty(); ++tries) {
      int src = sources[rng.uniform_int(0, static_cast<int>(sources.size()) - 1)];
      int dst = dests[rng.uniform_int(0, static_cast<int>(dests.size()) - 1)];
      if (src >= dst) continue;
      bool exists = false;
      for (const auto& c : connections) {
        if (c.src == src && c.dst == dst) {
          exists = true;
          break;
        }
      }
      if (exists) continue;
      connections.push_back({src, dst, rng.uniform(-1.0, 1.0), true});
      break;
    }
  }

  if (rng.chance(add_node_rate) && !connections.empty()) {
    std::vector<int> candidates;
    for (int i = 0; i < static_cast<int>(connections.size()); ++i) {
      if (connections[i].enabled && connections[i].src < connections[i].dst) candidates.push_back(i);
    }
    if (!candidates.empty()) {
      int pick = candidates[rng.uniform_int(0, static_cast<int>(candidates.size()) - 1)];
      auto old = connections[pick];
      connections[pick].enabled = false;

      int new_id = next_hidden_id++;
      hidden_nodes.push_back({new_id, rng.uniform(-0.1, 0.1)});
      connections.push_back({old.src, new_id, 1.0, true});
      connections.push_back({new_id, old.dst, old.weight, true});
    }
  }
}

Genome crossover(const Genome& a, const Genome& b, Rng& rng) {
  Genome child;
  child.input_count = a.input_count;
  child.output_count = a.output_count;
  child.next_hidden_id = std::max(a.next_hidden_id, b.next_hidden_id);

  std::unordered_map<int, double> nmap;
  for (const auto& n : a.hidden_nodes) nmap[n.node_id] = n.bias;
  for (const auto& n : b.hidden_nodes) {
    if (nmap.count(n.node_id) && rng.chance(0.5)) nmap[n.node_id] = n.bias;
    else if (!nmap.count(n.node_id)) nmap[n.node_id] = n.bias;
  }
  for (const auto& it : nmap) child.hidden_nodes.push_back({it.first, it.second});

  auto key_of = [](const ConnectionGene& c) { return (static_cast<long long>(c.src) << 32) ^ c.dst; };
  std::unordered_map<long long, ConnectionGene> cmap;
  for (const auto& c : a.connections) cmap[key_of(c)] = c;
  for (const auto& c : b.connections) {
    auto key = key_of(c);
    if (cmap.count(key) && rng.chance(0.5)) cmap[key] = c;
    else if (!cmap.count(key)) cmap[key] = c;
  }
  for (const auto& it : cmap) child.connections.push_back(it.second);
  return child;
}

const Genome& tournament_select(const std::vector<std::pair<double, int>>& scored_indices,
                                const std::vector<Genome>& population, int size, Rng& rng) {
  int k = std::max(1, std::min(size, static_cast<int>(scored_indices.size())));
  int best_idx = scored_indices[rng.uniform_int(0, static_cast<int>(scored_indices.size()) - 1)].second;
  double best_score = -1e100;
  for (int i = 0; i < k; ++i) {
    const auto& cand = scored_indices[rng.uniform_int(0, static_cast<int>(scored_indices.size()) - 1)];
    if (cand.first > best_score) {
      best_score = cand.first;
      best_idx = cand.second;
    }
  }
  return population[best_idx];
}

}  // namespace ellab
