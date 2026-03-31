#pragma once

#include <vector>

#include "ellab/core/config.hpp"

namespace ellab {

class LiteCreature {
 public:
  LiteCreature(const PhysicsConfig& physics, const MorphologyConfig& morph);

  int joint_count() const { return joint_count_; }

  double x() const { return x_; }
  double velocity() const { return vx_; }
  double body_angle() const { return body_angle_; }
  double body_height() const { return body_height_; }

  double joint_angle(int i) const { return angles_[i]; }
  double joint_speed(int i) const { return speeds_[i]; }
  double foot_contact(int leg) const;

  double apply_joint_targets(const std::vector<double>& targets, const std::vector<double>& power_scale,
                             double dt);
  void step(double dt);
  bool is_fallen() const;

 private:
  PhysicsConfig physics_;
  MorphologyConfig morph_;
  int joint_count_{0};

  double x_{0.0};
  double vx_{0.0};
  double body_angle_{0.0};
  double body_height_{0.45};

  std::vector<double> angles_;
  std::vector<double> speeds_;
};

}  // namespace ellab
