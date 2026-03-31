#include "ellab/visualization/glfw_viewer.hpp"

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <iostream>
#include <string>
#include <vector>

#include "ellab/core/config.hpp"
#include "ellab/experiments/store.hpp"
#include "ellab/neural/genome.hpp"
#include "ellab/physics/lite_physics.hpp"

#ifdef ELLAB_ENABLE_GLFW
#include <GLFW/glfw3.h>
#endif

namespace ellab {

namespace {

struct Vec3 {
  double x{0.0};
  double y{0.0};
  double z{0.0};
};

Vec3 operator+(const Vec3& a, const Vec3& b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
Vec3 operator-(const Vec3& a, const Vec3& b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
Vec3 operator*(const Vec3& a, double s) { return {a.x * s, a.y * s, a.z * s}; }

double dot(const Vec3& a, const Vec3& b) { return a.x * b.x + a.y * b.y + a.z * b.z; }

Vec3 cross(const Vec3& a, const Vec3& b) {
  return {
      a.y * b.z - a.z * b.y,
      a.z * b.x - a.x * b.z,
      a.x * b.y - a.y * b.x,
  };
}

Vec3 normalize(const Vec3& v) {
  double n = std::sqrt(std::max(1e-12, dot(v, v)));
  return {v.x / n, v.y / n, v.z / n};
}

struct ReplayState {
  LiteCreature creature;
  Genome genome;
  CompiledNetwork net;
  std::vector<double> energy;
  MorphologyConfig morph;
  PhysicsConfig phy;

  bool paused{false};
  bool god_mode{false};
  bool q_was_down{false};
  bool p_was_down{false};
  bool mouse_inited{false};

  // 3D camera
  Vec3 cam_pos{0.0, 2.2, 8.0};
  double yaw_deg{-90.0};
  double pitch_deg{-10.0};
  double move_speed{8.0};
  double mouse_sens{0.08};
  double last_mouse_x{0.0};
  double last_mouse_y{0.0};

  ReplayState(const Genome& g, const PhysicsConfig& p, const MorphologyConfig& m)
      : creature(p, m), genome(g), net(genome.compile()), energy(creature.joint_count(), m.energy_max), morph(m), phy(p) {}
};

#ifdef ELLAB_ENABLE_GLFW

void glfw_error_cb(int code, const char* desc) {
  std::cerr << "GLFW error [" << code << "]: " << (desc ? desc : "(no description)") << "\n";
}

void set_perspective(double fov_deg, double aspect, double z_near, double z_far) {
  double top = std::tan(fov_deg * 0.5 * 3.14159265358979323846 / 180.0) * z_near;
  double right = top * aspect;
  glFrustum(-right, right, -top, top, z_near, z_far);
}

void set_look_at(const Vec3& eye, const Vec3& target, const Vec3& up) {
  Vec3 f = normalize(target - eye);
  Vec3 s = normalize(cross(f, up));
  Vec3 u = cross(s, f);

  double m[16] = {
      s.x, u.x, -f.x, 0.0,
      s.y, u.y, -f.y, 0.0,
      s.z, u.z, -f.z, 0.0,
      -dot(s, eye), -dot(u, eye), dot(f, eye), 1.0,
  };
  glLoadMatrixd(m);
}

void draw_grid(double cx, double cz, int half_cells, double step) {
  glColor3f(0.22f, 0.28f, 0.36f);
  glLineWidth(1.0f);
  glBegin(GL_LINES);
  for (int i = -half_cells; i <= half_cells; ++i) {
    double x = cx + i * step;
    glVertex3d(x, 0.0, cz - half_cells * step);
    glVertex3d(x, 0.0, cz + half_cells * step);

    double z = cz + i * step;
    glVertex3d(cx - half_cells * step, 0.0, z);
    glVertex3d(cx + half_cells * step, 0.0, z);
  }
  glEnd();
}

void draw_box(const Vec3& c, const Vec3& s, float r, float g, float b) {
  const double hx = s.x * 0.5;
  const double hy = s.y * 0.5;
  const double hz = s.z * 0.5;

  glColor3f(r, g, b);
  glBegin(GL_QUADS);
  // +X
  glVertex3d(c.x + hx, c.y - hy, c.z - hz);
  glVertex3d(c.x + hx, c.y + hy, c.z - hz);
  glVertex3d(c.x + hx, c.y + hy, c.z + hz);
  glVertex3d(c.x + hx, c.y - hy, c.z + hz);
  // -X
  glVertex3d(c.x - hx, c.y - hy, c.z + hz);
  glVertex3d(c.x - hx, c.y + hy, c.z + hz);
  glVertex3d(c.x - hx, c.y + hy, c.z - hz);
  glVertex3d(c.x - hx, c.y - hy, c.z - hz);
  // +Y
  glVertex3d(c.x - hx, c.y + hy, c.z - hz);
  glVertex3d(c.x - hx, c.y + hy, c.z + hz);
  glVertex3d(c.x + hx, c.y + hy, c.z + hz);
  glVertex3d(c.x + hx, c.y + hy, c.z - hz);
  // -Y
  glVertex3d(c.x - hx, c.y - hy, c.z + hz);
  glVertex3d(c.x - hx, c.y - hy, c.z - hz);
  glVertex3d(c.x + hx, c.y - hy, c.z - hz);
  glVertex3d(c.x + hx, c.y - hy, c.z + hz);
  // +Z
  glVertex3d(c.x - hx, c.y - hy, c.z + hz);
  glVertex3d(c.x + hx, c.y - hy, c.z + hz);
  glVertex3d(c.x + hx, c.y + hy, c.z + hz);
  glVertex3d(c.x - hx, c.y + hy, c.z + hz);
  // -Z
  glVertex3d(c.x + hx, c.y - hy, c.z - hz);
  glVertex3d(c.x - hx, c.y - hy, c.z - hz);
  glVertex3d(c.x - hx, c.y + hy, c.z - hz);
  glVertex3d(c.x + hx, c.y + hy, c.z - hz);
  glEnd();
}

void draw_segment(const Vec3& a, const Vec3& b, float width, float r, float g, float bl) {
  glColor3f(r, g, bl);
  glLineWidth(width);
  glBegin(GL_LINES);
  glVertex3d(a.x, a.y, a.z);
  glVertex3d(b.x, b.y, b.z);
  glEnd();
}

void step_sim(ReplayState& s) {
  const int joints = s.creature.joint_count();
  std::vector<double> inputs;
  inputs.reserve(joints * 3 + s.morph.limb_count + 1);

  constexpr double kPi = 3.14159265358979323846;
  for (int i = 0; i < joints; ++i) {
    inputs.push_back(s.creature.joint_angle(i) / kPi);
    inputs.push_back(s.creature.joint_speed(i) / 12.0);
    inputs.push_back(s.energy[i] / s.morph.energy_max);
  }
  for (int leg = 0; leg < s.morph.limb_count; ++leg) inputs.push_back(s.creature.foot_contact(leg));
  inputs.push_back(s.creature.body_angle() / kPi);

  auto out = s.net.forward(inputs);
  if (static_cast<int>(out.size()) < joints) out.resize(joints, 0.0);

  std::vector<double> power(joints, 1.0);
  for (int i = 0; i < joints; ++i) {
    double act = std::abs(std::clamp(out[i], -1.0, 1.0));
    power[i] = std::max(0.05, s.energy[i] / s.morph.energy_max);
    s.energy[i] = std::max(0.0, s.energy[i] - act * s.morph.energy_cost_scale * s.morph.muscle_power * s.phy.dt);
    s.energy[i] = std::min(s.morph.energy_max,
                           s.energy[i] + s.morph.energy_recovery_rate * s.morph.energy_max * s.phy.dt);
  }

  s.creature.apply_joint_targets(out, power, s.phy.dt);
  s.creature.step(s.phy.dt);
}

Vec3 forward_from_angles(double yaw_deg, double pitch_deg) {
  double yaw = yaw_deg * 3.14159265358979323846 / 180.0;
  double pitch = pitch_deg * 3.14159265358979323846 / 180.0;
  Vec3 f{
      std::cos(pitch) * std::cos(yaw),
      std::sin(pitch),
      std::cos(pitch) * std::sin(yaw),
  };
  return normalize(f);
}

void update_creative_camera(GLFWwindow* window, ReplayState& s, double dt_wall) {
  // Mouse look
  double mx = 0.0, my = 0.0;
  glfwGetCursorPos(window, &mx, &my);
  if (!s.mouse_inited) {
    s.last_mouse_x = mx;
    s.last_mouse_y = my;
    s.mouse_inited = true;
  }
  double dx = mx - s.last_mouse_x;
  double dy = my - s.last_mouse_y;
  s.last_mouse_x = mx;
  s.last_mouse_y = my;

  s.yaw_deg += dx * s.mouse_sens;
  s.pitch_deg -= dy * s.mouse_sens;
  s.pitch_deg = std::clamp(s.pitch_deg, -89.0, 89.0);

  double speed = s.move_speed * std::max(0.001, dt_wall);
  if (glfwGetKey(window, GLFW_KEY_LEFT_SHIFT) == GLFW_PRESS || glfwGetKey(window, GLFW_KEY_RIGHT_SHIFT) == GLFW_PRESS) {
    speed *= 3.0;
  }

  Vec3 forward = forward_from_angles(s.yaw_deg, s.pitch_deg);
  Vec3 world_up{0.0, 1.0, 0.0};
  Vec3 right = normalize(cross(forward, world_up));

  if (glfwGetKey(window, GLFW_KEY_W) == GLFW_PRESS) s.cam_pos = s.cam_pos + forward * speed;
  if (glfwGetKey(window, GLFW_KEY_S) == GLFW_PRESS) s.cam_pos = s.cam_pos - forward * speed;
  if (glfwGetKey(window, GLFW_KEY_A) == GLFW_PRESS) s.cam_pos = s.cam_pos - right * speed;
  if (glfwGetKey(window, GLFW_KEY_D) == GLFW_PRESS) s.cam_pos = s.cam_pos + right * speed;
  if (glfwGetKey(window, GLFW_KEY_SPACE) == GLFW_PRESS) s.cam_pos.y += speed;
  if (glfwGetKey(window, GLFW_KEY_LEFT_CONTROL) == GLFW_PRESS || glfwGetKey(window, GLFW_KEY_RIGHT_CONTROL) == GLFW_PRESS) {
    s.cam_pos.y -= speed;
  }
}

void render_scene(const ReplayState& s, int w, int h) {
  glViewport(0, 0, w, h);
  glEnable(GL_DEPTH_TEST);

  glMatrixMode(GL_PROJECTION);
  glLoadIdentity();
  set_perspective(70.0, static_cast<double>(w) / std::max(1.0, static_cast<double>(h)), 0.05, 500.0);

  glMatrixMode(GL_MODELVIEW);
  glLoadIdentity();

  Vec3 eye;
  Vec3 target;
  Vec3 up{0.0, 1.0, 0.0};

  if (s.god_mode) {
    eye = s.cam_pos;
    target = eye + forward_from_angles(s.yaw_deg, s.pitch_deg);
  } else {
    // Follow cam in 3D
    eye = {s.creature.x() - 6.0, 2.8, 6.0};
    target = {s.creature.x() + 1.2, 0.9, 0.0};
  }
  set_look_at(eye, target, up);

  glClearColor(0.08f, 0.10f, 0.14f, 1.0f);
  glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);

  // Ground slab
  draw_box({s.creature.x(), -0.05, 0.0}, {120.0, 0.1, 120.0}, 0.16f, 0.22f, 0.30f);
  draw_grid(s.creature.x(), 0.0, 80, 0.5);

  // Creature body
  const double cx = s.creature.x();
  const double body_y = s.creature.body_height();
  const double bl = s.morph.spine_length;
  const double bh = s.morph.spine_height;
  draw_box({cx, body_y, 0.0}, {bl, bh, 0.28}, 0.90f, 0.66f, 0.40f);

  // Legs as 3D lines with slight z offsets (left/right pairs)
  for (int leg = 0; leg < s.morph.limb_count; ++leg) {
    const double side_z = (leg % 2 == 0) ? -0.16 : 0.16;
    const double along = (leg / 2 == 0) ? -0.22 : 0.22;

    const double hip_x = cx + along;
    const double hip_y = body_y - bh * 0.45;

    const double hip = s.creature.joint_angle(leg * 2);
    const double knee = s.creature.joint_angle(leg * 2 + 1);

    const double knee_x = hip_x + s.morph.thigh_length * std::sin(hip);
    const double knee_y = hip_y - s.morph.thigh_length * std::cos(hip);

    const double foot_a = hip + knee;
    const double foot_x = knee_x + s.morph.shank_length * std::sin(foot_a);
    const double foot_y = knee_y - s.morph.shank_length * std::cos(foot_a);

    Vec3 p1{hip_x, hip_y, side_z};
    Vec3 p2{knee_x, knee_y, side_z};
    Vec3 p3{foot_x, foot_y, side_z};
    draw_segment(p1, p2, 5.0f, 0.95f, 0.91f, 0.82f);
    draw_segment(p2, p3, 4.0f, 0.95f, 0.91f, 0.82f);
  }
}

#endif

}  // namespace

int run_glfw_viewer(const std::string& run_dir, int generation_index) {
#ifndef ELLAB_ENABLE_GLFW
  std::cerr << "GLFW/OpenGL viewer is not enabled in this build.\n";
  std::cerr << "Install GLFW + OpenGL dev packages and rebuild, or use ellab_replay for terminal replay.\n";
  (void)run_dir;
  (void)generation_index;
  return 2;
#else
  namespace fs = std::filesystem;
  std::cerr << "[viewer] run_dir=" << run_dir << " generation_index=" << generation_index << "\n";

  fs::path checkpoint_dir = fs::path(run_dir) / "checkpoints";
  if (!fs::exists(checkpoint_dir)) {
    std::cerr << "Checkpoint dir missing: " << checkpoint_dir << "\n";
    return 1;
  }

  fs::path latest;
  for (const auto& e : fs::directory_iterator(checkpoint_dir)) {
    if (!e.is_regular_file()) continue;
    if (latest.empty() || e.path().filename().string() > latest.filename().string()) latest = e.path();
  }
  if (latest.empty()) {
    std::cerr << "No checkpoints found in " << checkpoint_dir << "\n";
    return 1;
  }
  std::cerr << "[viewer] checkpoint=" << latest << "\n";

  Genome best;
  std::vector<Genome> history;
  int generation = 0;
  if (!load_checkpoint(latest.string(), best, history, generation)) {
    std::cerr << "Failed to load checkpoint: " << latest << "\n";
    return 1;
  }
  std::cerr << "[viewer] checkpoint generation=" << generation << " history_size=" << history.size() << "\n";

  Genome selected = best;
  if (!history.empty()) {
    int idx = generation_index >= 0 ? generation_index : static_cast<int>(history.size()) - 1;
    idx = std::max(0, std::min(idx, static_cast<int>(history.size()) - 1));
    selected = history[idx];
  }

  glfwSetErrorCallback(glfw_error_cb);
  if (!glfwInit()) {
    std::cerr << "glfwInit failed\n";
    return 1;
  }
  std::cerr << "[viewer] glfwInit ok\n";

  // Keep compatibility profile style calls available.
  glfwWindowHint(GLFW_CONTEXT_VERSION_MAJOR, 2);
  glfwWindowHint(GLFW_CONTEXT_VERSION_MINOR, 1);

  GLFWwindow* window = glfwCreateWindow(1280, 720, "Evolutionary Locomotion Lab Viewer", nullptr, nullptr);
  if (!window) {
    std::cerr << "glfwCreateWindow failed\n";
    glfwTerminate();
    return 1;
  }
  std::cerr << "[viewer] window created\n";

  glfwMakeContextCurrent(window);
  glfwSwapInterval(1);

  PhysicsConfig phy;
  MorphologyConfig morph;
  ReplayState state(selected, phy, morph);
  long long frame_count = 0;

  double last_t = glfwGetTime();
  while (!glfwWindowShouldClose(window)) {
    glfwPollEvents();

    if (glfwGetKey(window, GLFW_KEY_ESCAPE) == GLFW_PRESS) {
      glfwSetWindowShouldClose(window, 1);
    }

    // Pause toggle on P
    bool p_down = glfwGetKey(window, GLFW_KEY_P) == GLFW_PRESS;
    if (p_down && !state.p_was_down) state.paused = !state.paused;
    state.p_was_down = p_down;

    // God mode toggle on Q
    bool q_down = glfwGetKey(window, GLFW_KEY_Q) == GLFW_PRESS;
    if (q_down && !state.q_was_down) {
      state.god_mode = !state.god_mode;
      state.mouse_inited = false;
      if (state.god_mode) {
        state.cam_pos = {state.creature.x() - 2.0, 2.0, 4.0};
        state.yaw_deg = -20.0;
        state.pitch_deg = -10.0;
        glfwSetInputMode(window, GLFW_CURSOR, GLFW_CURSOR_DISABLED);
      } else {
        glfwSetInputMode(window, GLFW_CURSOR, GLFW_CURSOR_NORMAL);
      }
    }
    state.q_was_down = q_down;

    double now = glfwGetTime();
    double dt_wall = std::clamp(now - last_t, 0.0, 0.1);
    last_t = now;

    if (!state.paused) {
      int sim_steps = std::clamp(static_cast<int>(dt_wall / phy.dt), 1, 6);
      for (int i = 0; i < sim_steps; ++i) step_sim(state);
    }

    if (state.god_mode) {
      update_creative_camera(window, state, dt_wall);
    }

    int w = 1280, h = 720;
    glfwGetFramebufferSize(window, &w, &h);
    render_scene(state, w, h);

    std::string mode = state.god_mode ? "GOD 3D [Q toggle | WASD move | Space up | Ctrl down | Mouse look | Shift boost]"
                                      : "FOLLOW 3D [Q for Creative Cam]";
    std::string title = "Evolutionary Locomotion Lab | x=" + std::to_string(state.creature.x()) +
                        " | v=" + std::to_string(state.creature.velocity()) +
                        " | " + (state.paused ? "PAUSED [P toggle]" : "RUNNING [P toggle]") +
                        " | " + mode;
    glfwSetWindowTitle(window, title.c_str());

    glfwSwapBuffers(window);
    ++frame_count;
  }

  std::cerr << "[viewer] loop ended, frames=" << frame_count << "\n";
  glfwDestroyWindow(window);
  glfwTerminate();
  return 0;
#endif
}

}  // namespace ellab
