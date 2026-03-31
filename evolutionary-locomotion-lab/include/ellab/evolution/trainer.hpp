#pragma once

#include <functional>
#include <vector>

#include "ellab/core/config.hpp"
#include "ellab/core/random.hpp"
#include "ellab/experiments/store.hpp"
#include "ellab/neural/genome.hpp"
#include "ellab/simulation/evaluator.hpp"

namespace ellab {

using ProgressCallback = std::function<void(const MetricRow&)>;

class EvolutionTrainer {
 public:
  EvolutionTrainer(const PhysicsConfig& phy, const MorphologyConfig& morph, const EvolutionConfig& evo);

  std::vector<MetricRow> train(const ProgressCallback& callback = nullptr);

 private:
  std::vector<EvalResult> evaluate_population() const;
  void reproduce(const std::vector<std::pair<double, int>>& scored_indices);

  PhysicsConfig phy_;
  MorphologyConfig morph_;
  EvolutionConfig evo_;
  mutable Rng rng_;

  std::vector<Genome> population_;
  std::string run_dir_;
};

}  // namespace ellab
