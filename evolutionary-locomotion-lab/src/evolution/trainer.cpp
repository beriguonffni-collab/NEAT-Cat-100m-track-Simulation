#include "ellab/evolution/trainer.hpp"

#include <algorithm>
#include <future>
#include <iostream>
#include <numeric>

namespace ellab {

EvolutionTrainer::EvolutionTrainer(const PhysicsConfig& phy, const MorphologyConfig& morph,
                                   const EvolutionConfig& evo)
    : phy_(phy), morph_(morph), evo_(evo), rng_(evo.seed) {
  const int input_count = morph_.limb_count * morph_.joints_per_limb * 3 + morph_.limb_count + 1;
  const int output_count = morph_.limb_count * morph_.joints_per_limb;

  population_.reserve(evo_.population_size);
  for (int i = 0; i < evo_.population_size; ++i) {
    population_.push_back(Genome::random_dense(input_count, output_count, rng_));
  }

  run_dir_ = ensure_run_dir(evo_);
  save_manifest(run_dir_, phy_, morph_, evo_);
}

std::vector<EvalResult> EvolutionTrainer::evaluate_population() const {
  const int workers = std::max(1, evo_.worlds);
  if (workers == 1) {
    std::vector<EvalResult> out;
    out.reserve(population_.size());
    for (const auto& g : population_) out.push_back(evaluate_genome(g, phy_, morph_, evo_));
    return out;
  }

  std::vector<std::future<std::vector<EvalResult>>> futures;
  futures.reserve(workers);
  const int chunk = (static_cast<int>(population_.size()) + workers - 1) / workers;

  for (int w = 0; w < workers; ++w) {
    int begin = w * chunk;
    int end = std::min(static_cast<int>(population_.size()), begin + chunk);
    if (begin >= end) break;

    futures.push_back(std::async(std::launch::async, [this, begin, end]() {
      std::vector<EvalResult> part;
      part.reserve(end - begin);
      for (int i = begin; i < end; ++i) part.push_back(evaluate_genome(population_[i], phy_, morph_, evo_));
      return part;
    }));
  }

  std::vector<EvalResult> out;
  out.reserve(population_.size());
  for (auto& f : futures) {
    auto batch = f.get();
    out.insert(out.end(), batch.begin(), batch.end());
  }
  return out;
}

void EvolutionTrainer::reproduce(const std::vector<std::pair<double, int>>& scored_indices) {
  std::vector<Genome> next;
  next.reserve(population_.size());

  for (int i = 0; i < evo_.elite_count && i < static_cast<int>(scored_indices.size()); ++i) {
    next.push_back(population_[scored_indices[i].second].copy());
  }

  while (static_cast<int>(next.size()) < evo_.population_size) {
    const auto& p1 = tournament_select(scored_indices, population_, evo_.tournament_size, rng_);
    const auto& p2 = tournament_select(scored_indices, population_, evo_.tournament_size, rng_);

    Genome child = rng_.chance(evo_.crossover_rate) ? crossover(p1, p2, rng_) : p1.copy();
    if (rng_.chance(evo_.mutation_rate)) {
      child.mutate(rng_, evo_.weight_mutation_std, evo_.bias_mutation_std, evo_.add_connection_rate,
                   evo_.add_node_rate);
    }
    next.push_back(std::move(child));
  }

  population_ = std::move(next);
}

std::vector<MetricRow> EvolutionTrainer::train(const ProgressCallback& callback) {
  std::vector<MetricRow> metrics;
  metrics.reserve(evo_.generations);
  std::vector<Genome> best_history;
  best_history.reserve(evo_.generations);

  for (int gen = 1; gen <= evo_.generations; ++gen) {
    auto evals = evaluate_population();

    std::vector<std::pair<double, int>> scored;
    scored.reserve(evals.size());
    for (int i = 0; i < static_cast<int>(evals.size()); ++i) scored.push_back({evals[i].fitness, i});
    std::sort(scored.begin(), scored.end(), [](const auto& a, const auto& b) { return a.first > b.first; });

    const EvalResult& best_eval = evals[scored.front().second];
    double avg = 0.0;
    for (const auto& s : scored) avg += s.first;
    avg /= static_cast<double>(scored.size());

    int falls = 0;
    for (const auto& e : evals) {
      if (e.fell) ++falls;
    }

    MetricRow row;
    row.generation = gen;
    row.best_fitness = scored.front().first;
    row.avg_fitness = avg;
    row.best_distance = best_eval.distance;
    row.best_energy = best_eval.energy_spent;
    row.best_stability = best_eval.stability;
    row.fall_count = falls;
    metrics.push_back(row);

    best_history.push_back(population_[scored.front().second].copy());

    if (callback) callback(row);

    std::cout << "gen=" << gen << " best=" << row.best_fitness << " avg=" << row.avg_fitness
              << " dist=" << row.best_distance << " falls=" << row.fall_count << "\n";

    if (gen % evo_.checkpoint_every == 0 || gen == evo_.generations) {
      save_checkpoint(run_dir_, gen, population_[scored.front().second], best_history);
    }

    reproduce(scored);
  }

  save_metrics(run_dir_, metrics);
  return metrics;
}

}  // namespace ellab
