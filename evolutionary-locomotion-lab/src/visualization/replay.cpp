#include "ellab/visualization/replay.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <iostream>
#include <string>
#include <thread>
#include <vector>

#include "ellab/physics/lite_physics.hpp"

namespace ellab {
namespace {
constexpr double kPi = 3.14159265358979323846;
}

void replay_genome_ascii(const Genome& genome, const PhysicsConfig& phy, const MorphologyConfig& morph,
                         int steps, int width) {
  LiteCreature creature(phy, morph);
  auto net = genome.compile();
  const int joints = creature.joint_count();
  std::vector<double> energy(joints, morph.energy_max);

  for (int step = 0; step < steps; ++step) {
    std::vector<double> inputs;
    for (int i = 0; i < joints; ++i) {
      inputs.push_back(creature.joint_angle(i) / kPi);
      inputs.push_back(creature.joint_speed(i) / 12.0);
      inputs.push_back(energy[i] / morph.energy_max);
    }
    for (int leg = 0; leg < morph.limb_count; ++leg) inputs.push_back(creature.foot_contact(leg));
    inputs.push_back(creature.body_angle() / kPi);

    auto out = net.forward(inputs);
    if (static_cast<int>(out.size()) < joints) out.resize(joints, 0.0);

    std::vector<double> power(joints, 1.0);
    for (int i = 0; i < joints; ++i) {
      double act = std::abs(std::clamp(out[i], -1.0, 1.0));
      power[i] = std::max(0.05, energy[i] / morph.energy_max);
      energy[i] = std::max(0.0, energy[i] - act * morph.energy_cost_scale * morph.muscle_power * phy.dt);
      energy[i] = std::min(morph.energy_max, energy[i] + morph.energy_recovery_rate * morph.energy_max * phy.dt);
    }

    creature.apply_joint_targets(out, power, phy.dt);
    creature.step(phy.dt);

    std::string line(width, '.');
    int pos = static_cast<int>(std::round(creature.x() * 3.0)) + width / 4;
    pos = std::clamp(pos, 0, width - 1);
    line[pos] = 'C';

    std::cout << "\r" << line << " x=" << creature.x() << " v=" << creature.velocity()
              << " angle=" << creature.body_angle() << "   " << std::flush;

    std::this_thread::sleep_for(std::chrono::milliseconds(25));
  }
  std::cout << "\n";
}

}  // namespace ellab
