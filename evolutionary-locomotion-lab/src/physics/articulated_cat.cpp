#include "ellab/physics/articulated_cat.hpp"

#include <algorithm>
#include <cmath>

namespace ellab::bio {
namespace {

struct HillMuscleParams {
  double f_max = 1.0;
  double v_max = 7.0;
  double moment_arm = 0.06;
};

double hill_force(double activation, double norm_len, double norm_vel, const HillMuscleParams& p) {
  activation = std::clamp(activation, 0.0, 1.0);
  double fl = std::exp(-std::pow((norm_len - 1.0) / 0.45, 2.0));
  double fv = (norm_vel < 0.0) ? (1.0 - norm_vel / 1.5) : (1.0 / (1.0 + norm_vel));
  fv = std::clamp(fv, 0.25, 2.0);
  return p.f_max * activation * fl * fv;
}

double oriented_box_halfheight(double hx, double hy, double angle_rad) {
  double c = std::abs(std::cos(angle_rad));
  double s = std::abs(std::sin(angle_rad));
  return hx * s + hy * c;
}

double joint_torque_hill(double angle, double vel, double target, const HillMuscleParams& p,
                         double joint_damping, double activation) {
  double err = target - angle;
  double norm_len = 1.0 + 0.30 * err;
  double norm_vel = vel / std::max(1e-6, p.v_max);
  double f = hill_force(activation, norm_len, norm_vel, p);
  double sign = (err >= 0.0) ? 1.0 : -1.0;
  return sign * p.moment_arm * f - joint_damping * vel;
}

}  // namespace

StepOutput step_cat(CatLocomotionState& state, const CatLocomotionParams& p,
                    const ControlInputs& u, double dt) {
  static constexpr double kLegPhase[4] = {0.0, 3.14159265358979323846, 3.14159265358979323846, 0.0};

  HillMuscleParams hip_m{p.hip_stiffness, 8.0, 0.060};
  HillMuscleParams knee_m{p.knee_stiffness, 9.0, 0.055};

  double drive = std::clamp(u.drive, -1.0, 1.0);
  double gait_rate = 2.2 + 1.3 * std::max(0.0, drive);
  state.gait_phase += gait_rate * dt;

  StepOutput out;
  double sum_fx = 0.0;
  double sum_fy = -p.body_mass * p.gravity;
  double sum_tau_pitch = 0.0;

  // Multi-segment torso/pelvis articulation around the main body pitch.
  // These are dynamically coupled spring-damper offsets, not pure visual parameters.
  double spine_target = 0.24 * std::tanh(0.8 * u.drive) + 0.10 * u.drag_bias - 0.08 * u.attack_bias;
  double pelvis_target = -0.18 * std::tanh(0.7 * u.drive) + 0.06 * u.attack_bias;
  state.spine_bend += (spine_target - state.spine_bend) * (p.spine_stiffness * dt);
  state.torso_pitch += (state.pitch + state.spine_bend - state.torso_pitch) * (p.spine_damping * dt);
  state.pelvis_pitch += (state.pitch + pelvis_target - state.pelvis_pitch) * (p.pelvis_stiffness * dt);
  state.head_pitch += ((0.18 * u.attack_bias + 0.10 * u.drag_bias) - state.head_pitch) * (7.0 * dt);

  for (int leg = 0; leg < 4; ++leg) {
    auto& l = state.legs[leg];
    double phase = state.gait_phase * 3.0 + kLegPhase[leg] + 0.5 * u.jitter;

    double hip_target = 0.55 * std::sin(phase) + 0.10 * u.attack_bias - 0.08 * u.drag_bias + 0.20 * u.hip_drive[leg];
    double knee_target = -1.00 + 0.45 * std::sin(phase + 1.2) - 0.08 * u.attack_bias + 0.10 * u.drag_bias + 0.22 * u.knee_drive[leg];

    double muscle_mul = (0.35 + 0.65 * std::max(0.0, drive)) * std::max(0.10, u.buff_mul);

    // Activation dynamics (first-order muscle activation ODE).
    double u_hip = std::clamp(0.5 * (u.hip_drive[leg] + 1.0), 0.0, 1.0);
    double u_knee = std::clamp(0.5 * (u.knee_drive[leg] + 1.0), 0.0, 1.0);
    double u_hip_ext = 1.0 - u_hip;
    double u_knee_ext = 1.0 - u_knee;

    double k_act = dt / std::max(1e-6, p.activation_tau);
    l.a_hip_flex += (u_hip - l.a_hip_flex) * k_act;
    l.a_hip_ext += (u_hip_ext - l.a_hip_ext) * k_act;
    l.a_knee_flex += (u_knee - l.a_knee_flex) * k_act;
    l.a_knee_ext += (u_knee_ext - l.a_knee_ext) * k_act;

    l.a_hip_flex = std::clamp(l.a_hip_flex, 0.0, 1.0);
    l.a_hip_ext = std::clamp(l.a_hip_ext, 0.0, 1.0);
    l.a_knee_flex = std::clamp(l.a_knee_flex, 0.0, 1.0);
    l.a_knee_ext = std::clamp(l.a_knee_ext, 0.0, 1.0);

    double a_hip_net = std::clamp(l.a_hip_flex - l.a_hip_ext + 0.5, 0.0, 1.0);
    double a_knee_net = std::clamp(l.a_knee_flex - l.a_knee_ext + 0.5, 0.0, 1.0);

    // Per-leg energy/fatigue states reduce force output under sustained load.
    l.muscle_energy = std::clamp(l.muscle_energy, 0.0, 1.0);
    l.fatigue = std::clamp(l.fatigue, 0.0, 1.0);
    double force_state = (0.28 + 0.72 * l.muscle_energy) * (1.0 - 0.70 * l.fatigue);
    force_state = std::clamp(force_state, 0.12, 1.0);

    double hip_tau = joint_torque_hill(l.hip, l.hip_v, hip_target, hip_m, p.joint_damping, a_hip_net) *
                     p.hip_tau_max * muscle_mul * force_state;
    double knee_tau = joint_torque_hill(l.knee, l.knee_v, knee_target, knee_m, p.joint_damping, a_knee_net) *
                      p.knee_tau_max * muscle_mul * force_state;

    // Tendon-like recoil around an operating posture with damping.
    double tendon_hip = -p.tendon_k * (l.hip - 0.05) - p.tendon_c * l.hip_v;
    double tendon_knee = -p.tendon_k * 0.9 * (l.knee + 1.05) - p.tendon_c * 0.9 * l.knee_v;
    hip_tau += tendon_hip;
    knee_tau += tendon_knee;

    l.hip_v += hip_tau * dt;
    l.knee_v += knee_tau * dt;
    l.hip += l.hip_v * dt;
    l.knee += l.knee_v * dt;

    l.hip = std::clamp(l.hip, -1.2, 1.2);
    l.knee = std::clamp(l.knee, -2.0, 0.25);

    // Explicit joint-limit constraint stabilization (Baumgarte-like).
    if (l.hip <= -1.2 || l.hip >= 1.2) l.hip_v *= 0.3;
    if (l.knee <= -2.0 || l.knee >= 0.25) l.knee_v *= 0.3;

    double foot_x = p.thigh_len * std::sin(l.hip) + p.shank_len * std::sin(l.hip + l.knee);
    double foot_y = p.body_height - p.thigh_len * std::cos(l.hip) - p.shank_len * std::cos(l.hip + l.knee);
    double ground_foot_y = p.ground_y + p.ground_slope * foot_x;
    double foot_vx = (foot_x - l.prev_foot_x) / std::max(1e-6, dt);
    l.prev_foot_x = foot_x;

      bool contact = foot_y <= ground_foot_y;
      if (contact) {
      ++out.contacts;
      // Normal force via penetration correction + damping.
      double pen = ground_foot_y - foot_y;
      double fn = std::max(0.0, 850.0 * pen + 32.0 * std::max(0.0, -state.vy));
      // Coulomb-like friction impulse with cap.
      double ft_des = (-foot_vx) * p.traction_gain;
      double ft_lim = p.mu_ground * fn;
      double ft = std::clamp(ft_des, -ft_lim, ft_lim);
      out.traction_force += ft;
      sum_fx += ft;
      sum_fy += fn;

      // Pitch torque from contact point relative to COM.
      double hip_offset = (leg < 2) ? 0.13 : -0.20;  // front vs hind
      double rx = hip_offset + foot_x;
      sum_tau_pitch += rx * fn;
    }

    double effort = std::abs(hip_tau) + std::abs(knee_tau);
    out.metabolic_cost += effort;
    l.muscle_energy = std::clamp(l.muscle_energy - p.energy_use_scale * effort * dt + p.energy_recovery * dt, 0.0, 1.0);
    l.fatigue = std::clamp(l.fatigue + p.fatigue_gain * effort * 0.001 * dt - p.fatigue_recovery * dt, 0.0, 1.0);
  }

  double force = sum_fx + drive * p.drive_accel * 0.8 - p.aero_drag * state.v * std::abs(state.v) + p.wind_accel * p.body_mass;
  // Body linear + pitch dynamics.
  state.v += (force / std::max(0.1, p.body_mass)) * dt;
  state.vy += (sum_fy / std::max(0.1, p.body_mass)) * dt;
  state.y += state.vy * dt;

  // Multi-segment rigid-body collision proxy solver (torso + pelvis + head), iterative constraints.
  struct SegmentProxy {
    double x_off;
    double y_off;
    double hx;
    double hy;
    double angle;
    double mass_w;
  };
  SegmentProxy segs[3] = {
      {-0.02, 0.00, 0.17, 0.09, state.torso_pitch, 0.55},  // torso
      {-0.24, -0.01, 0.10, 0.075, state.pelvis_pitch, 0.30},  // pelvis
      {+0.19, +0.02, 0.09, 0.075, state.head_pitch, 0.15},  // head
  };

  for (int iter = 0; iter < 3; ++iter) {
    for (int si = 0; si < 3; ++si) {
      const auto& s = segs[si];
      double cy = state.y + s.y_off;
      double hh = oriented_box_halfheight(s.hx, s.hy, s.angle);
      double ground_seg_y = p.ground_y + p.ground_slope * s.x_off;
      double bottom = cy - hh;
      if (bottom < ground_seg_y) {
        double pen = ground_seg_y - bottom;
        state.y += pen * (0.75 + 0.25 * s.mass_w);
        if (state.vy < 0.0) state.vy *= 0.2;

        // Segment-specific rotational correction.
        double sign = (s.x_off >= 0.0) ? +1.0 : -1.0;
        state.pitch += sign * pen * 0.18;
        state.pitch_v *= 0.6;
        state.torso_pitch += sign * pen * 0.06;
        state.pelvis_pitch -= sign * pen * 0.05;
        state.head_pitch += sign * pen * 0.08;
      }
    }
  }

  if (state.y < p.ground_y + p.body_height) {
    state.y = p.ground_y + p.body_height;
    if (state.vy < 0.0) state.vy = 0.0;
  }

  state.pitch_v += (sum_tau_pitch / std::max(0.05, p.body_inertia)) * dt;
  state.pitch_v *= 0.95;
  state.pitch += state.pitch_v * dt;
  state.pitch = std::clamp(state.pitch, -0.55, 0.55);
  state.v *= p.base_drag;

  return out;
}

}  // namespace ellab::bio
