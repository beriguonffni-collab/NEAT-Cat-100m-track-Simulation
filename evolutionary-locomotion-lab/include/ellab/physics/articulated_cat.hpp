#pragma once

#include <array>

namespace ellab::bio {

struct LegState {
  double hip = 0.0;
  double knee = -0.9;
  double hip_v = 0.0;
  double knee_v = 0.0;
  double prev_foot_x = 0.0;
  double a_hip_flex = 0.0;
  double a_hip_ext = 0.0;
  double a_knee_flex = 0.0;
  double a_knee_ext = 0.0;
  double muscle_energy = 1.0;  // [0,1]
  double fatigue = 0.0;        // [0,1]
};

struct CatLocomotionState {
  double x = 0.0;
  double y = 0.34;
  double v = 0.0;
  double vy = 0.0;
  double pitch = 0.0;
  double pitch_v = 0.0;
  double torso_pitch = 0.0;
  double pelvis_pitch = 0.0;
  double head_pitch = 0.0;
  double spine_bend = 0.0;
  double gait_phase = 0.0;
  std::array<LegState, 4> legs{};
};

struct CatLocomotionParams {
  double thigh_len = 0.18;
  double shank_len = 0.17;
  double hip_stiffness = 34.0;
  double knee_stiffness = 42.0;
  double joint_damping = 6.2;
  double traction_gain = 16.0;
  double aero_drag = 0.016;
  double body_height = 0.34;
  double drive_accel = 8.5;
  double base_drag = 0.985;
  double body_mass = 4.8;      // kg-ish
  double body_inertia = 0.23;  // simplified pitch inertia
  double gravity = 9.81;
  double mu_ground = 0.95;
  double hip_tau_max = 16.0;
  double knee_tau_max = 18.0;
  double activation_tau = 0.045;
  double spine_stiffness = 22.0;
  double spine_damping = 5.5;
  double pelvis_stiffness = 18.0;
  double tendon_k = 18.0;
  double tendon_c = 1.2;
  double energy_use_scale = 0.0045;
  double energy_recovery = 0.18;
  double fatigue_gain = 0.30;
  double fatigue_recovery = 0.14;
  double ground_y = 0.0;      // local terrain height at COM x
  double ground_slope = 0.0;  // d(ground_y)/dx around COM
  double wind_accel = 0.0;    // m/s^2 signed along +X
};

struct ControlInputs {
  double drive = 0.0;
  double attack_bias = 0.0;
  double drag_bias = 0.0;
  double jitter = 0.0;
  double buff_mul = 1.0;
  std::array<double, 4> hip_drive{{0.0, 0.0, 0.0, 0.0}};   // [-1,1]
  std::array<double, 4> knee_drive{{0.0, 0.0, 0.0, 0.0}};  // [-1,1]
};

struct StepOutput {
  double traction_force = 0.0;
  int contacts = 0;
  double metabolic_cost = 0.0;
};

StepOutput step_cat(CatLocomotionState& state, const CatLocomotionParams& p,
                    const ControlInputs& u, double dt);

}  // namespace ellab::bio
