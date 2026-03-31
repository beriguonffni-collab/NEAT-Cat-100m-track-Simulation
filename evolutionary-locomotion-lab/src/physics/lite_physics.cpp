#include "ellab/physics/lite_physics.hpp"

#include <algorithm>
#include <cmath>

namespace ellab {

LiteCreature::LiteCreature(const PhysicsConfig& physics, const MorphologyConfig& morph)
    : physics_(physics), morph_(morph), joint_count_(morph.limb_count * morph.joints_per_limb) {
  angles_.assign(joint_count_, 0.0);
  speeds_.assign(joint_count_, 0.0);
}

double LiteCreature::foot_contact(int leg) const {
  int hip = leg * 2;
  int knee = hip + 1;
  if (knee >= joint_count_) return 0.0;
  return (angles_[knee] < -0.6 && std::abs(angles_[hip]) < 0.9) ? 1.0 : 0.0;
}

double LiteCreature::apply_joint_targets(const std::vector<double>& targets,
                                         const std::vector<double>& power_scale, double dt) {
  double effort = 0.0;
  double traction = 0.0;
  int contacts = 0;

  for (int i = 0; i < joint_count_; ++i) {
    double t = 0.0;
    if (i < static_cast<int>(targets.size())) t = std::clamp(targets[i], -1.0, 1.0);
    double p = (i < static_cast<int>(power_scale.size())) ? std::max(0.05, power_scale[i]) : 1.0;

    double desired_speed = 7.0 * t;
    double gain = 14.0 * p;
    speeds_[i] += (desired_speed - speeds_[i]) * gain * dt;
    speeds_[i] *= 0.92;
    angles_[i] += speeds_[i] * dt;

    if (i % 2 == 0) angles_[i] = std::clamp(angles_[i], morph_.hip_min, morph_.hip_max);
    else angles_[i] = std::clamp(angles_[i], morph_.knee_min, morph_.knee_max);

    effort += std::abs(speeds_[i]) * p * dt * morph_.muscle_power;
  }

  for (int leg = 0; leg < morph_.limb_count; ++leg) {
    int hip = leg * 2;
    int knee = hip + 1;
    if (knee >= joint_count_) continue;

    if (foot_contact(leg) > 0.5) {
      ++contacts;
      traction += -(speeds_[hip] + 0.45 * speeds_[knee]);
    }
  }

  if (contacts > 0) vx_ += 0.1 * (traction / contacts);
  vx_ *= 0.988;
  x_ += vx_ * dt;

  double sum_hip = 0.0;
  double sum_knee = 0.0;
  for (int i = 0; i < joint_count_; i += 2) sum_hip += angles_[i];
  for (int i = 1; i < joint_count_; i += 2) sum_knee += angles_[i];

  body_angle_ = 0.18 * std::tanh(sum_hip * 0.1);
  body_height_ = 0.44 + 0.03 * std::tanh(-sum_knee * 0.08);

  return effort;
}

void LiteCreature::step(double dt) {
  (void)dt;
}

bool LiteCreature::is_fallen() const {
  return std::abs(body_angle_) > 1.2 || body_height_ < 0.22;
}

}  // namespace ellab
