#include "ellab/simulation/evaluator.hpp"

#include <algorithm>
#include <cmath>
#include <vector>

#include "ellab/physics/lite_physics.hpp"

namespace ellab {
namespace {
constexpr double kPi = 3.14159265358979323846;
}

EvalResult evaluate_genome(const Genome& genome, const PhysicsConfig& phy, const MorphologyConfig& morph,
                           const EvolutionConfig& evo) {
  LiteCreature creature(phy, morph);
  auto net = genome.compile();
  const int joints = creature.joint_count();

  std::vector<double> energy(joints, morph.energy_max);
  double energy_spent = 0.0;
  double stability_acc = 0.0;
  int stability_steps = 0;

  const int steps = static_cast<int>(phy.eval_seconds / phy.dt);
  for (int s = 0; s < steps; ++s) {
    std::vector<double> inputs;
    inputs.reserve(joints * 3 + morph.limb_count + 1);

    for (int i = 0; i < joints; ++i) {
      inputs.push_back(creature.joint_angle(i) / kPi);
      inputs.push_back(creature.joint_speed(i) / 12.0);
      inputs.push_back(energy[i] / morph.energy_max);
    }
    for (int leg = 0; leg < morph.limb_count; ++leg) inputs.push_back(creature.foot_contact(leg));
    inputs.push_back(creature.body_angle() / kPi);

    std::vector<double> outputs = net.forward(inputs);
    if (static_cast<int>(outputs.size()) < joints) outputs.resize(joints, 0.0);

    std::vector<double> power_scale(joints, 1.0);
    for (int i = 0; i < joints; ++i) {
      double act = std::abs(std::clamp(outputs[i], -1.0, 1.0));
      double strength = std::max(0.05, energy[i] / morph.energy_max);
      power_scale[i] = strength;
      double cost = act * morph.energy_cost_scale * morph.muscle_power * phy.dt;
      energy[i] = std::max(0.0, energy[i] - cost);
      energy[i] = std::min(morph.energy_max, energy[i] + morph.energy_recovery_rate * morph.energy_max * phy.dt);
    }

    energy_spent += creature.apply_joint_targets(outputs, power_scale, phy.dt);
    creature.step(phy.dt);

    stability_acc += std::max(0.0, 1.0 - std::abs(creature.body_angle()));
    ++stability_steps;

    if (creature.is_fallen()) break;
  }

  EvalResult out;
  out.distance = creature.x();
  out.energy_spent = energy_spent;
  out.stability = (stability_steps > 0) ? stability_acc / stability_steps : 0.0;
  out.fell = creature.is_fallen();

  out.fitness = out.distance;
  out.fitness -= evo.energy_penalty_scale * out.energy_spent;
  out.fitness += evo.stability_bonus_scale * out.stability;
  if (out.fell) out.fitness -= evo.fall_penalty;

  return out;
}

}  // namespace ellab
