#include <algorithm>
#include <cctype>
#include <cstdio>
#include <cmath>
#include <filesystem>
#include <iostream>
#include <string>
#include <vector>

#include "ellab/race/sim.hpp"

#ifdef ELLAB_ENABLE_GLFW
#include <GLFW/glfw3.h>
#endif

namespace fs = std::filesystem;

namespace {

int arg_int(int argc, char** argv, const std::string& key, int def) {
  for (int i = 1; i + 1 < argc; ++i) {
    if (std::string(argv[i]) == key) return std::stoi(argv[i + 1]);
  }
  return def;
}

std::string arg_string(int argc, char** argv, const std::string& key, const std::string& def) {
  for (int i = 1; i + 1 < argc; ++i) {
    if (std::string(argv[i]) == key) return argv[i + 1];
  }
  return def;
}

#ifdef ELLAB_ENABLE_GLFW

struct Vec3 {
  double x, y, z;
};

Vec3 sub(const Vec3& a, const Vec3& b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
Vec3 add(const Vec3& a, const Vec3& b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
Vec3 mul(const Vec3& a, double s) { return {a.x * s, a.y * s, a.z * s}; }
Vec3 cross(const Vec3& a, const Vec3& b) {
  return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}
double dot(const Vec3& a, const Vec3& b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
Vec3 norm(const Vec3& v) {
  double n = std::sqrt(std::max(1e-12, dot(v, v)));
  return {v.x / n, v.y / n, v.z / n};
}

void set_perspective(double fov_deg, double aspect, double zn, double zf) {
  double top = std::tan(fov_deg * 0.5 * 3.14159265358979323846 / 180.0) * zn;
  double right = top * aspect;
  glFrustum(-right, right, -top, top, zn, zf);
}

void set_look_at(const Vec3& eye, const Vec3& target, const Vec3& up) {
  Vec3 f = norm(sub(target, eye));
  Vec3 s = norm(cross(f, up));
  Vec3 u = cross(s, f);
  double m[16] = {
      s.x, u.x, -f.x, 0.0,
      s.y, u.y, -f.y, 0.0,
      s.z, u.z, -f.z, 0.0,
      -dot(s, eye), -dot(u, eye), dot(f, eye), 1.0,
  };
  glLoadMatrixd(m);
}

void draw_box(const Vec3& c, const Vec3& s, float r, float g, float b) {
  double hx = s.x * 0.5, hy = s.y * 0.5, hz = s.z * 0.5;
  glColor3f(r, g, b);
  glBegin(GL_QUADS);
  // +Y
  glVertex3d(c.x - hx, c.y + hy, c.z - hz);
  glVertex3d(c.x + hx, c.y + hy, c.z - hz);
  glVertex3d(c.x + hx, c.y + hy, c.z + hz);
  glVertex3d(c.x - hx, c.y + hy, c.z + hz);
  // -Y
  glVertex3d(c.x - hx, c.y - hy, c.z + hz);
  glVertex3d(c.x + hx, c.y - hy, c.z + hz);
  glVertex3d(c.x + hx, c.y - hy, c.z - hz);
  glVertex3d(c.x - hx, c.y - hy, c.z - hz);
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
  // +Z
  glVertex3d(c.x - hx, c.y - hy, c.z + hz);
  glVertex3d(c.x - hx, c.y + hy, c.z + hz);
  glVertex3d(c.x + hx, c.y + hy, c.z + hz);
  glVertex3d(c.x + hx, c.y - hy, c.z + hz);
  // -Z
  glVertex3d(c.x + hx, c.y - hy, c.z - hz);
  glVertex3d(c.x + hx, c.y + hy, c.z - hz);
  glVertex3d(c.x - hx, c.y + hy, c.z - hz);
  glVertex3d(c.x - hx, c.y - hy, c.z - hz);
  glEnd();
}

void draw_box_oriented_z(const Vec3& c, const Vec3& s, double angle_rad, float r, float g, float b) {
  glPushMatrix();
  glTranslated(c.x, c.y, c.z);
  glRotated(angle_rad * 180.0 / 3.14159265358979323846, 0.0, 0.0, 1.0);
  draw_box({0.0, 0.0, 0.0}, s, r, g, b);
  glPopMatrix();
}

void draw_line3d(const Vec3& a, const Vec3& b, float r, float g, float bl, float w = 1.0f) {
  glColor3f(r, g, bl);
  glLineWidth(w);
  glBegin(GL_LINES);
  glVertex3d(a.x, a.y, a.z);
  glVertex3d(b.x, b.y, b.z);
  glEnd();
}

void draw_seg3d_xy(double x0, double y0, double x1, double y1, double z, float r, float g, float b) {
  draw_box({0.5 * (x0 + x1), 0.5 * (y0 + y1), z}, {std::abs(x1 - x0), std::abs(y1 - y0), 0.010}, r, g, b);
}

void draw_digit7_3d(double x, double y, double z, double s, int d, float r, float g, float b) {
  static const int mask[10] = {
      0b1111110, 0b0110000, 0b1101101, 0b1111001, 0b0110011,
      0b1011011, 0b1011111, 0b1110000, 0b1111111, 0b1111011,
  };
  if (d < 0 || d > 9) return;
  int m = mask[d];
  double t = 0.16 * s;
  double w = 0.8 * s;
  double h = 1.3 * s;
  if (m & (1 << 6)) draw_seg3d_xy(x + t, y + h - t, x + w - t, y + h, z, r, g, b);
  if (m & (1 << 5)) draw_seg3d_xy(x + w - t, y + h * 0.5 + t * 0.2, x + w, y + h - t, z, r, g, b);
  if (m & (1 << 4)) draw_seg3d_xy(x + w - t, y + t, x + w, y + h * 0.5 - t * 0.2, z, r, g, b);
  if (m & (1 << 3)) draw_seg3d_xy(x + t, y, x + w - t, y + t, z, r, g, b);
  if (m & (1 << 2)) draw_seg3d_xy(x, y + t, x + t, y + h * 0.5 - t * 0.2, z, r, g, b);
  if (m & (1 << 1)) draw_seg3d_xy(x, y + h * 0.5 + t * 0.2, x + t, y + h - t, z, r, g, b);
  if (m & (1 << 0)) draw_seg3d_xy(x + t, y + h * 0.5 - t * 0.5, x + w - t, y + h * 0.5 + t * 0.5, z, r, g, b);
}

void draw_damage_popup_3d(double x, double y, double z, int damage_int, double fade_t) {
  float c = static_cast<float>(std::clamp(fade_t, 0.0, 1.0));
  std::string txt = "-" + std::to_string(std::max(0, damage_int));
  double s = 0.10;
  double pen = x - 0.5 * s * static_cast<double>(txt.size());
  double yy = y + (1.0 - fade_t) * 0.25;
  for (char ch : txt) {
    if (ch >= '0' && ch <= '9') {
      draw_digit7_3d(pen, yy, z, s, ch - '0', c, c, c);
      pen += 1.0 * s;
    } else if (ch == '-') {
      draw_seg3d_xy(pen + 0.10 * s, yy + 0.60 * s, pen + 0.70 * s, yy + 0.76 * s, z, c, c, c);
      pen += 0.8 * s;
    }
  }
}

double draw_text3d_small(double x, double y, double z, double s, const std::string& txt, float r, float g, float b) {
  double pen = x;
  for (char ch : txt) {
    if (ch >= '0' && ch <= '9') {
      draw_digit7_3d(pen, y, z, s, ch - '0', r, g, b);
      pen += 1.0 * s;
    } else if (ch == '-') {
      draw_seg3d_xy(pen + 0.10 * s, y + 0.60 * s, pen + 0.70 * s, y + 0.76 * s, z, r, g, b);
      pen += 0.8 * s;
    } else if (ch == '.') {
      draw_seg3d_xy(pen + 0.20 * s, y + 0.08 * s, pen + 0.34 * s, y + 0.22 * s, z, r, g, b);
      pen += 0.45 * s;
    }
  }
  return pen;
}

void draw_cat_articulated(const ellab::CatAgent& c, double z_lane) {
  double body_s = std::clamp(c.morph_body_scale, 0.65, 1.40);
  double leg_s = std::clamp(c.morph_leg_scale, 0.65, 1.45);
  double speed_t = std::clamp(std::abs(c.v) / 30.0, 0.0, 1.0);
  double attack_t = std::clamp(c.attack_anim_t * 4.0, 0.0, 1.0);
  double drag_t = std::clamp(c.drag_anim_t * 2.0, 0.0, 1.0);
  double bob = 0.03 * body_s * std::sin(c.gait_phase * 2.1) * (0.4 + speed_t);

  double x = c.x;
  double y = c.y + 0.08 + bob;
  double z = z_lane;

  double health_t = std::clamp(c.health / 100.0, 0.0, 1.0);
  float fur_r = static_cast<float>(0.82 - 0.30 * (1.0 - health_t));
  float fur_g = static_cast<float>(0.64 - 0.24 * (1.0 - health_t));
  float fur_b = static_cast<float>(0.45 - 0.18 * (1.0 - health_t));

  // Torso + pelvis + head + tail (articulated segments from phase-3 dynamics).
  draw_box_oriented_z({x - 0.02 * body_s, y, z}, {0.34 * body_s, 0.18 * body_s, 0.14 * body_s}, c.torso_pitch, fur_r, fur_g, fur_b);
  draw_box_oriented_z({x - 0.24 * body_s, y - 0.01 * body_s, z}, {0.20 * body_s, 0.15 * body_s, 0.12 * body_s}, c.pelvis_pitch, fur_r * 0.95f, fur_g * 0.95f, fur_b * 0.95f);
  draw_box_oriented_z({x + 0.19 * body_s + 0.06 * attack_t, y + 0.02 * body_s, z}, {0.18 * body_s, 0.15 * body_s, 0.12 * body_s}, c.head_pitch, fur_r * 1.05f, fur_g * 1.03f, fur_b * 1.03f);
  draw_box_oriented_z({x + 0.30 * body_s + 0.10 * attack_t, y + 0.02 * body_s, z}, {0.08 * body_s, 0.06 * body_s, 0.10 * body_s}, c.head_pitch + 0.25 * attack_t, 0.95f, 0.93f, 0.90f);  // muzzle snap

  draw_box({x - 0.39 * body_s, y + 0.02 * body_s + 0.06 * drag_t, z}, {0.18 * body_s, 0.04 * body_s, 0.04 * body_s}, fur_r * 0.85f, fur_g * 0.85f, fur_b * 0.85f);
  draw_box({x - 0.50 * body_s, y + 0.07 * body_s + 0.08 * drag_t, z}, {0.14 * body_s, 0.03 * body_s, 0.03 * body_s}, fur_r * 0.82f, fur_g * 0.82f, fur_b * 0.82f);

  // Four legs with gait cycle.
  auto draw_leg = [&](double hx, double hz, int leg) {
    double h = c.hip[leg];
    double k = c.knee[leg];
    double attack_push = 0.05 * attack_t;
    double drag_brace = 0.04 * drag_t;

    double cp = std::cos(c.pitch);
    double sp = std::sin(c.pitch);
    auto rot = [&](double lx, double ly) {
      return std::pair<double, double>{lx * cp - ly * sp, lx * sp + ly * cp};
    };

    auto [rhipx, rhipy] = rot(0.0, -0.02);
    Vec3 hip{hx + rhipx, y + rhipy, hz};
    Vec3 knee{hx + (0.18 * leg_s) * std::sin(h) - drag_brace, (y - 0.02 * body_s) - (0.18 * leg_s) * std::cos(h), hz};
    Vec3 paw{knee.x + (0.17 * leg_s) * std::sin(h + k) + attack_push - drag_brace, knee.y - (0.17 * leg_s) * std::cos(h + k), hz};
    if (paw.y < 0.06) paw.y = 0.06;  // simple ground clamp for visual consistency.

    draw_line3d(hip, knee, 0.95f, 0.90f, 0.82f, 3.2f);
    draw_line3d(knee, paw, 0.93f, 0.88f, 0.80f, 3.0f);
  };

  draw_leg(x + 0.08 * body_s, z - 0.07 * body_s, 0);  // front-left
  draw_leg(x + 0.08 * body_s, z + 0.07 * body_s, 1);  // front-right
  draw_leg(x - 0.20 * body_s, z - 0.07 * body_s, 2);  // back-left
  draw_leg(x - 0.20 * body_s, z + 0.07 * body_s, 3);  // back-right

  // Health bar above head (solid 3D fill so depletion is obvious at any zoom).
  double hp = std::clamp(c.health, 0.0, 100.0);
  double hpn = hp / 100.0;
  float hr = 0.15f, hg = 0.95f, hb = 0.20f;      // green > 50%
  if (hp <= 50.0) { hr = 0.95f; hg = 0.90f; hb = 0.20f; }  // yellow <= 50%
  if (hp <= 20.0) { hr = 0.95f; hg = 0.18f; hb = 0.15f; }  // red <= 20%
  if (hp <= 5.0) { hr = 0.02f; hg = 0.02f; hb = 0.02f; }   // black <= 5%

  double bar_y = y + 0.265 * body_s;
  double bar_w = 0.44 * body_s;
  double bar_h = 0.022 * body_s;
  double bar_d = 0.020 * body_s;
  double bar_x0 = x - 0.5 * bar_w;

  // Health bar: depth-safe thick lines so ratio/color stay readable at all angles.
  draw_line3d({bar_x0, bar_y, z + 0.020}, {bar_x0 + bar_w, bar_y, z + 0.020}, 0.08f, 0.08f, 0.08f, 8.0f);

  // Remaining health fill.
  double fill_w = bar_w * hpn;
  if (fill_w > 0.0001) {
    draw_line3d({bar_x0, bar_y, z + 0.022}, {bar_x0 + fill_w, bar_y, z + 0.022}, hr, hg, hb, 7.0f);
  }

  // Exact health value with 4 decimals (e.g. 2.0000).
  char hpbuf[32];
  std::snprintf(hpbuf, sizeof(hpbuf), "%.4f", hp);
  std::string hp_txt(hpbuf);
  double txt_s = 0.062 * body_s;
  double txt_w_est = txt_s * static_cast<double>(hp_txt.size());
  draw_text3d_small(x - 0.5 * txt_w_est, bar_y + 0.040, z + 0.016, txt_s, hp_txt, 1.0f, 1.0f, 1.0f);

}

void draw_rect2d(double x0, double y0, double x1, double y1, float r, float g, float b) {
  glColor3f(r, g, b);
  glBegin(GL_QUADS);
  glVertex2d(x0, y0);
  glVertex2d(x1, y0);
  glVertex2d(x1, y1);
  glVertex2d(x0, y1);
  glEnd();
}

void draw_seg(double x0, double y0, double x1, double y1) {
  glBegin(GL_QUADS);
  glVertex2d(x0, y0);
  glVertex2d(x1, y0);
  glVertex2d(x1, y1);
  glVertex2d(x0, y1);
  glEnd();
}

void draw_digit7(double x, double y, double s, int d, float r, float g, float b) {
  static const int mask[10] = {
      0b1111110, 0b0110000, 0b1101101, 0b1111001, 0b0110011,
      0b1011011, 0b1011111, 0b1110000, 0b1111111, 0b1111011,
  };
  if (d < 0 || d > 9) return;
  int m = mask[d];
  double t = 0.12 * s;
  double w = 0.8 * s;
  double h = 1.4 * s;
  glColor3f(r, g, b);
  if (m & (1 << 6)) draw_seg(x + t, y + h - t, x + w - t, y + h);         // a
  if (m & (1 << 5)) draw_seg(x + w - t, y + h * 0.5 + t * 0.2, x + w, y + h - t); // b
  if (m & (1 << 4)) draw_seg(x + w - t, y + t, x + w, y + h * 0.5 - t * 0.2);     // c
  if (m & (1 << 3)) draw_seg(x + t, y, x + w - t, y + t);                 // d
  if (m & (1 << 2)) draw_seg(x, y + t, x + t, y + h * 0.5 - t * 0.2);     // e
  if (m & (1 << 1)) draw_seg(x, y + h * 0.5 + t * 0.2, x + t, y + h - t); // f
  if (m & (1 << 0)) draw_seg(x + t, y + h * 0.5 - t * 0.5, x + w - t, y + h * 0.5 + t * 0.5); // g
}

void draw_digit7_bold(double x, double y, double s, int d, float r, float g, float b) {
  // Shadow underlay for readability on any background.
  draw_digit7(x + 1.6, y - 1.2, s, d, 0.03f, 0.03f, 0.03f);
  // Multi-pass main strokes to make segments look thicker/bolder.
  draw_digit7(x, y, s, d, r, g, b);
  draw_digit7(x + 0.9, y, s, d, r, g, b);
  draw_digit7(x, y + 0.8, s, d, r, g, b);
}

void draw_number(double x, double y, double s, double value, int decimals, float r, float g, float b) {
  if (!std::isfinite(value) || value < 0.0) return;
  long long p10 = 1;
  for (int i = 0; i < decimals; ++i) p10 *= 10;
  long long v = static_cast<long long>(std::round(value * p10));
  std::string txt = std::to_string(v);
  if (decimals > 0) {
    if (static_cast<int>(txt.size()) <= decimals) txt = std::string(decimals + 1 - txt.size(), '0') + txt;
    txt.insert(txt.end() - decimals, '.');
  }

  double pen = x;
  for (char c : txt) {
    if (c >= '0' && c <= '9') {
      draw_digit7_bold(pen, y, s, c - '0', r, g, b);
      pen += 1.0 * s;
    } else if (c == '.') {
      draw_rect2d(pen + 0.20 * s, y + 0.03 * s, pen + 0.32 * s, y + 0.15 * s, r, g, b);
      pen += 0.45 * s;
    }
  }
}

void draw_unit_char_core(double x, double y, double s, char c, float r, float g, float b) {
  double t = 0.19 * s;
  double w = 0.75 * s;
  double h = 1.35 * s;
  glColor3f(r, g, b);
  if (c == 'h') {
    draw_seg(x, y, x + t, y + h);
    draw_seg(x + w - t, y, x + w, y + h);
    draw_seg(x + t, y + 0.55 * h - 0.5 * t, x + w - t, y + 0.55 * h + 0.5 * t);
  } else if (c == 'f') {
    draw_seg(x, y, x + t, y + h);
    draw_seg(x + t, y + h - t, x + w, y + h);
    draw_seg(x + t, y + 0.55 * h - 0.5 * t, x + 0.74 * w, y + 0.55 * h + 0.5 * t);
  } else if (c == 'p') {
    draw_seg(x, y, x + t, y + h);
    draw_seg(x + t, y + h - t, x + w - t, y + h);
    draw_seg(x + w - t, y + 0.52 * h, x + w, y + h - t);
    draw_seg(x + t, y + 0.52 * h - 0.5 * t, x + w - t, y + 0.52 * h + 0.5 * t);
  } else if (c == 'm') {
    draw_seg(x, y, x + t, y + h);
    draw_seg(x + w - t, y, x + w, y + h);
    draw_seg(x + 0.36 * w, y + 0.25 * h, x + 0.36 * w + t, y + h);
    draw_seg(x + t, y + h - t, x + 0.36 * w, y + h);
    draw_seg(x + 0.36 * w + t, y + h - t, x + w - t, y + h);
  } else if (c == 's') {
    draw_digit7_bold(x, y, s, 5, r, g, b);
  }
}

void draw_unit_char(double x, double y, double s, char c, float r, float g, float b) {
  // Shadow underlay.
  draw_unit_char_core(x + 1.4, y - 1.0, s, c, 0.03f, 0.03f, 0.03f);
  // Main strokes.
  draw_unit_char_core(x, y, s, c, r, g, b);
  draw_unit_char_core(x + 0.8, y, s, c, r, g, b);
}

double draw_digits(double x, double y, double s, const std::string& txt, float r, float g, float b) {
  double pen = x;
  for (char c : txt) {
    if (c >= '0' && c <= '9') {
      draw_digit7_bold(pen, y, s, c - '0', r, g, b);
      pen += 1.0 * s;
    }
  }
  return pen;
}

double timer_text_width(double digit_s, std::size_t hour_digits) {
  const double unit_s = digit_s * 0.88;
  const double hour_w = static_cast<double>(hour_digits) * digit_s;
  const double mm_w = 2.0 * digit_s;
  const double ss_w = 2.0 * digit_s;
  const double unit_w = 0.75 * unit_s;
  const double unit_pad = 6.0;
  const double group_gap = 20.0;
  return hour_w + unit_pad + unit_w + group_gap +
         mm_w + unit_pad + unit_w + group_gap +
         ss_w + unit_pad + unit_w;
}

double unit_char_width(double unit_s) { return 0.75 * unit_s; }

double label_width(double unit_s, std::size_t n_chars) {
  if (n_chars == 0) return 0.0;
  return n_chars * unit_char_width(unit_s) + (n_chars - 1) * (0.20 * unit_s);
}

double value_label_width(double digit_s, std::size_t digits, std::size_t label_chars) {
  const double unit_s = digit_s * 0.88;
  return static_cast<double>(digits) * digit_s + 6.0 + label_width(unit_s, label_chars);
}

double draw_label(double x, double y, double unit_s, const std::string& lbl, float r, float g, float b) {
  double pen = x;
  for (char c : lbl) {
    char lc = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    draw_unit_char(pen, y, unit_s, lc, r, g, b);
    pen += unit_char_width(unit_s) + 0.20 * unit_s;
  }
  return pen;
}

Vec3 forward_from_angles(double yaw_deg, double pitch_deg) {
  double yaw = yaw_deg * 3.14159265358979323846 / 180.0;
  double pitch = pitch_deg * 3.14159265358979323846 / 180.0;
  return norm({std::cos(pitch) * std::cos(yaw), std::sin(pitch), std::cos(pitch) * std::sin(yaw)});
}

Vec3 forward_from_yaw(double yaw_deg) {
  double yaw = yaw_deg * 3.14159265358979323846 / 180.0;
  return norm({std::cos(yaw), 0.0, std::sin(yaw)});
}

Vec3 screen_ray_dir(int fb_w, int fb_h, double mx, double my, double yaw_deg, double pitch_deg, double fov_deg) {
  double nx = (2.0 * mx / std::max(1, fb_w)) - 1.0;
  double ny = 1.0 - (2.0 * my / std::max(1, fb_h));
  double aspect = static_cast<double>(fb_w) / std::max(1, fb_h);
  double tan_half = std::tan(fov_deg * 0.5 * 3.14159265358979323846 / 180.0);
  double px = nx * aspect * tan_half;
  double py = ny * tan_half;
  Vec3 cam_dir = norm({px, py, -1.0});

  double yaw = yaw_deg * 3.14159265358979323846 / 180.0;
  double pitch = pitch_deg * 3.14159265358979323846 / 180.0;
  double cy = std::cos(yaw), sy = std::sin(yaw);
  double cp = std::cos(pitch), sp = std::sin(pitch);

  // Rotate from camera local to world (yaw then pitch).
  Vec3 d1{cam_dir.x * cy - cam_dir.z * sy, cam_dir.y, cam_dir.x * sy + cam_dir.z * cy};
  Vec3 d2{d1.x, d1.y * cp - d1.z * sp, d1.y * sp + d1.z * cp};
  return norm(d2);
}

#endif

}  // namespace

int main(int argc, char** argv) {
  ellab::RaceConfig cfg;
  cfg.population = arg_int(argc, argv, "--population", 1000);
  cfg.seed = arg_int(argc, argv, "--seed", 42);

  std::string root = arg_string(argc, argv, "--root", "experiments");
  int sim_id = arg_int(argc, argv, "--sim", -1);

  std::string sim_dir = ellab::RaceSimulation::resolve_or_create_sim_dir(root, sim_id);
  ellab::RaceSimulation sim(cfg, cfg.seed);
  sim.set_sim_dir(sim_dir);

  if (fs::exists(fs::path(sim_dir) / "checkpoint.txt")) {
    sim.load_checkpoint(sim_dir);
  }

#ifndef ELLAB_ENABLE_GLFW
  std::cerr << "GLFW UI not enabled in this build.\n";
  return 2;
#else
  if (!glfwInit()) {
    std::cerr << "glfwInit failed\n";
    return 1;
  }

  glfwWindowHint(GLFW_CONTEXT_VERSION_MAJOR, 2);
  glfwWindowHint(GLFW_CONTEXT_VERSION_MINOR, 1);
  GLFWwindow* win = glfwCreateWindow(1720, 960, "ELLAB Race", nullptr, nullptr);
  if (!win) {
    glfwTerminate();
    return 1;
  }
  glfwMakeContextCurrent(win);
  glfwSwapInterval(1);

  double last_t = glfwGetTime();
  double sim_accum = 0.0;
  double save_accum = 0.0;
  double fps_accum = 0.0;
  int fps_frames = 0;
  int fps_display = 0;
  bool f_was_down = false;
  bool space_was_down = false;
  double space_last_press_t = -10.0;
  bool suppress_space_toggle = false;
  bool esc_was_down = false;
  bool v_was_down = false;
  bool lmb_was_down = false;
  bool is_maximized = false;
  bool paused = false;
  bool walk_mode = false;
  double walk_vy = 0.0;
  constexpr double kWalkEyeHeight = 1.75;
  bool mouse_captured = false;
  double esc_last_press_t = -10.0;

  // Spawn directly in creative/god camera mode.
  Vec3 cam_pos{36.0, 14.0, 20.0};
  double yaw_deg = -32.0;
  double pitch_deg = -18.0;
  double last_mx = 0.0;
  double last_my = 0.0;
  bool mouse_inited = false;
  std::vector<double> damage_emit_accum;
  std::vector<double> damage_popup_t;
  std::vector<double> damage_popup_value;
  std::vector<double> damage_loss_accum;
  std::vector<double> prev_health;

  while (!glfwWindowShouldClose(win)) {
    glfwPollEvents();

    // Click on sim window to capture mouse (hard lock).
    bool lmb_down = glfwGetMouseButton(win, GLFW_MOUSE_BUTTON_LEFT) == GLFW_PRESS;
    if (lmb_down && !lmb_was_down && !mouse_captured) {
      glfwSetInputMode(win, GLFW_CURSOR, GLFW_CURSOR_DISABLED);
      mouse_captured = true;
      mouse_inited = false;
    }
    lmb_was_down = lmb_down;

    // Esc behavior:
    // 1st press when captured -> unlock only.
    // when unlocked, double-press Esc quickly -> exit.
    bool esc_down = glfwGetKey(win, GLFW_KEY_ESCAPE) == GLFW_PRESS;
    if (esc_down && !esc_was_down) {
      double now_esc = glfwGetTime();
      if (mouse_captured) {
        glfwSetInputMode(win, GLFW_CURSOR, GLFW_CURSOR_NORMAL);
        mouse_captured = false;
        mouse_inited = false;
        esc_last_press_t = now_esc;
      } else {
        if (now_esc - esc_last_press_t <= 0.35) {
          glfwSetWindowShouldClose(win, 1);
        }
        esc_last_press_t = now_esc;
      }
    }
    esc_was_down = esc_down;
    bool space_down = glfwGetKey(win, GLFW_KEY_SPACE) == GLFW_PRESS;
    if (space_down && !space_was_down) {
      double now_space = glfwGetTime();
      if (now_space - space_last_press_t <= 0.30) {
        walk_mode = !walk_mode;
        suppress_space_toggle = true;
      } else if (!suppress_space_toggle) {
        if (walk_mode) {
          double gy = sim.terrain_height_at(cam_pos.x) + kWalkEyeHeight;
          bool grounded = cam_pos.y <= gy + 0.03;
          if (grounded) walk_vy = 3.9;
        } else {
          paused = !paused;
        }
      }
      space_last_press_t = now_space;
    } else if (!space_down) {
      suppress_space_toggle = false;
    }
    space_was_down = space_down;

    bool f_down = glfwGetKey(win, GLFW_KEY_F) == GLFW_PRESS;
    if (f_down && !f_was_down) {
      if (!is_maximized) {
        glfwMaximizeWindow(win);
        is_maximized = true;
      } else {
        glfwRestoreWindow(win);
        is_maximized = false;
      }
    }
    f_was_down = f_down;

    double now = glfwGetTime();
    double dt = std::clamp(now - last_t, 0.0, 0.10);
    last_t = now;
    fps_accum += dt;
    fps_frames += 1;
    if (fps_accum >= 0.25) {
      fps_display = static_cast<int>(std::round(static_cast<double>(fps_frames) / std::max(1e-6, fps_accum)));
      fps_accum = 0.0;
      fps_frames = 0;
    }

    if (!paused) {
      sim_accum += dt;
      int steps = 0;
      while (sim_accum >= cfg.dt && steps < 6) {
        sim.update();
        sim_accum -= cfg.dt;
        ++steps;
      }
      // If we're far behind, drop excess to keep interaction responsive.
      if (steps == 6 && sim_accum > cfg.dt * 6.0) sim_accum = cfg.dt * 2.0;
    }

    if (mouse_captured) {
      double mx = 0.0, my = 0.0;
      glfwGetCursorPos(win, &mx, &my);
      if (!mouse_inited) {
        last_mx = mx;
        last_my = my;
        mouse_inited = true;
      }
      double dx = mx - last_mx;
      double dy = my - last_my;
      last_mx = mx;
      last_my = my;

      const double mouse_sens = 0.08;
      yaw_deg += dx * mouse_sens;
      pitch_deg -= dy * mouse_sens;
      pitch_deg = std::clamp(pitch_deg, -89.0, 89.0);
    }

    double speed = 14.0 * std::max(0.001, dt);
    if (walk_mode) speed = 5.8 * std::max(0.001, dt);
    if (glfwGetKey(win, GLFW_KEY_LEFT_SHIFT) == GLFW_PRESS || glfwGetKey(win, GLFW_KEY_RIGHT_SHIFT) == GLFW_PRESS) {
      speed *= 3.0;
    }
    Vec3 fwd = walk_mode ? forward_from_yaw(yaw_deg) : forward_from_angles(yaw_deg, pitch_deg);
    Vec3 right = norm(cross(fwd, {0.0, 1.0, 0.0}));
    if (glfwGetKey(win, GLFW_KEY_W) == GLFW_PRESS) cam_pos = add(cam_pos, mul(fwd, speed));
    if (glfwGetKey(win, GLFW_KEY_S) == GLFW_PRESS) cam_pos = sub(cam_pos, mul(fwd, speed));
    if (glfwGetKey(win, GLFW_KEY_A) == GLFW_PRESS) cam_pos = sub(cam_pos, mul(right, speed));
    if (glfwGetKey(win, GLFW_KEY_D) == GLFW_PRESS) cam_pos = add(cam_pos, mul(right, speed));
    if (!walk_mode) {
      if (glfwGetKey(win, GLFW_KEY_E) == GLFW_PRESS) cam_pos.y += speed;
      if (glfwGetKey(win, GLFW_KEY_LEFT_CONTROL) == GLFW_PRESS || glfwGetKey(win, GLFW_KEY_RIGHT_CONTROL) == GLFW_PRESS) {
        cam_pos.y -= speed;
      }
    } else {
      // Gentle gravity + terrain collision for walk mode.
      walk_vy -= 4.6 * dt;
      cam_pos.y += walk_vy * dt;
      double gy = sim.terrain_height_at(cam_pos.x) + kWalkEyeHeight;
      if (cam_pos.y < gy) {
        cam_pos.y = gy;
        walk_vy = 0.0;
      }
    }

    bool v_down = glfwGetKey(win, GLFW_KEY_V) == GLFW_PRESS;
    if (v_down && !v_was_down) {
      int fbw = 1720, fbh = 960;
      glfwGetFramebufferSize(win, &fbw, &fbh);
      double mx = 0.0, my = 0.0;
      glfwGetCursorPos(win, &mx, &my);
      Vec3 rd = screen_ray_dir(fbw, fbh, mx, my, yaw_deg, pitch_deg, 60.0);
      if (std::abs(rd.y) > 1e-6 || std::abs(rd.x) > 1e-6) {
        double t_prev = 0.0;
        double f_prev = cam_pos.y - (sim.terrain_height_at(cam_pos.x) + kWalkEyeHeight);
        double hit_t = -1.0;
        for (double t = 1.0; t <= 800.0; t += 1.0) {
          Vec3 p = add(cam_pos, mul(rd, t));
          double f = p.y - (sim.terrain_height_at(p.x) + kWalkEyeHeight);
          if (f_prev >= 0.0 && f <= 0.0) {
            double lo = t_prev, hi = t;
            for (int it = 0; it < 12; ++it) {
              double mid = 0.5 * (lo + hi);
              Vec3 pm = add(cam_pos, mul(rd, mid));
              double fm = pm.y - (sim.terrain_height_at(pm.x) + kWalkEyeHeight);
              if (fm > 0.0) lo = mid;
              else hi = mid;
            }
            hit_t = 0.5 * (lo + hi);
            break;
          }
          t_prev = t;
          f_prev = f;
        }
        if (hit_t > 0.0) {
          Vec3 dest = add(cam_pos, mul(rd, hit_t));
          cam_pos.x = dest.x;
          cam_pos.z = dest.z;
          cam_pos.y = sim.terrain_height_at(cam_pos.x) + kWalkEyeHeight;
          walk_vy = 0.0;
        }
      }
    }
    v_was_down = v_down;

    save_accum += dt;
    if (save_accum >= cfg.checkpoint_every_seconds) {
      sim.set_last_render_fps(static_cast<double>(fps_display));
      sim.save_checkpoint(sim_dir);
      sim.write_summary_txt(sim_dir);
      save_accum = 0.0;
    }

    int w = 1720, h = 960;
    glfwGetFramebufferSize(win, &w, &h);

    // 3D world pass
    glViewport(0, 0, w, h);
    glEnable(GL_DEPTH_TEST);
    glMatrixMode(GL_PROJECTION);
    glLoadIdentity();
    set_perspective(60.0, static_cast<double>(w) / std::max(1, h), 0.1, 1000.0);

    glMatrixMode(GL_MODELVIEW);
    glLoadIdentity();
    set_look_at(cam_pos, add(cam_pos, forward_from_angles(yaw_deg, pitch_deg)), {0.0, 1.0, 0.0});

    glClearColor(0.06f, 0.07f, 0.10f, 1.0f);
    glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);

    // Terrain-aligned track (world-static, camera moves independently).
    for (int xi = -10; xi < 130; ++xi) {
      double x0 = static_cast<double>(xi);
      double x1 = x0 + 1.0;
      double gy0 = sim.terrain_height_at(x0);
      double gy1 = sim.terrain_height_at(x1);
      double gy = 0.5 * (gy0 + gy1);
      draw_box({x0 + 0.5, gy - 0.16, 0.0}, {1.02, 0.30, 26.0}, 0.14f, 0.18f, 0.24f);
    }

    for (int m = 0; m <= 100; ++m) {
      float c = (m % 10 == 0) ? 0.75f : 0.35f;
      double gy = sim.terrain_height_at(static_cast<double>(m));
      draw_line3d({static_cast<double>(m), gy + 0.012, -11.5}, {static_cast<double>(m), gy + 0.012, 11.5}, c, c, c,
                  (m % 10 == 0) ? 2.0f : 1.0f);
    }

    // finish line
    double gy100 = sim.terrain_height_at(100.0);
    draw_line3d({100.0, gy100 + 0.02, -12.0}, {100.0, gy100 + 2.5, -12.0}, 1.0f, 0.95f, 0.2f, 3.0f);
    draw_line3d({100.0, gy100 + 0.02, 12.0}, {100.0, gy100 + 2.5, 12.0}, 1.0f, 0.95f, 0.2f, 3.0f);

    const auto& cats = sim.agents();
    double avg_energy = 0.0;
    double avg_fatigue = 0.0;
    if (damage_emit_accum.size() != cats.size()) {
      damage_emit_accum.assign(cats.size(), 0.0);
      damage_popup_t.assign(cats.size(), 0.0);
      damage_popup_value.assign(cats.size(), 0.0);
      damage_loss_accum.assign(cats.size(), 0.0);
      prev_health.assign(cats.size(), 100.0);
      for (size_t i = 0; i < cats.size(); ++i) prev_health[i] = cats[i].health;
    }
    const size_t visible_count = std::min<size_t>(cats.size(), 180);  // reduce lane overlap so health text is truthful/legible
    for (size_t vi = 0; vi < visible_count; ++vi) {
      size_t i = (vi * cats.size()) / std::max<size_t>(1, visible_count);
      const auto& c = cats[i];
      if (!c.alive) {
        continue;  // dead cats are off-cycle; skip rendering to avoid "stuck corpse" confusion
      }
      for (int leg = 0; leg < 4; ++leg) {
        avg_energy += c.muscle_energy[leg];
        avg_fatigue += c.fatigue[leg];
      }

      if (!paused) {
        // Accumulate real HP loss per cat (ignores respawn jumps back up).
        double d_hp = prev_health[i] - c.health;
        if (d_hp >= 0.0 && d_hp < 50.0) damage_loss_accum[i] += d_hp;
        if (c.health > prev_health[i] + 5.0) damage_loss_accum[i] = 0.0;  // respawn/reset guard
        prev_health[i] = c.health;

        damage_emit_accum[i] += dt;
        if (damage_emit_accum[i] >= 1.0) {
          damage_emit_accum[i] -= 1.0;
          damage_popup_value[i] = damage_loss_accum[i];
          damage_loss_accum[i] = 0.0;
          damage_popup_t[i] = 1.0;
        }
      }
      if (damage_popup_t[i] > 0.0) {
        damage_popup_t[i] = std::max(0.0, damage_popup_t[i] - dt);
      }
      int lane = static_cast<int>(vi);
      double z = -11.0 + lane * (22.0 / std::max(1, static_cast<int>(visible_count - 1)));
      draw_cat_articulated(c, z);
      if (damage_popup_t[i] > 0.0) {
        int dmg_i = std::max(0, static_cast<int>(std::round(damage_popup_value[i])));
        if (dmg_i > 0) draw_damage_popup_3d(c.x, c.y + 0.54, z, dmg_i, damage_popup_t[i]);
      }
    }
    if (visible_count > 0) {
      avg_energy /= (4.0 * static_cast<double>(visible_count));
      avg_fatigue /= (4.0 * static_cast<double>(visible_count));
    }

    // 2D HUD overlay pass
    glDisable(GL_DEPTH_TEST);
    glMatrixMode(GL_PROJECTION);
    glLoadIdentity();
    glOrtho(0.0, static_cast<double>(w), 0.0, static_cast<double>(h), -1.0, 1.0);
    glMatrixMode(GL_MODELVIEW);
    glLoadIdentity();

    // Left black HUD panel
    draw_rect2d(20, h - 30, 460, 40, 0.02f, 0.02f, 0.02f);
    draw_rect2d(20, h - 36, 460, h - 30, 0.85f, 0.07f, 0.09f);

    // Top 10 times in red numeric style
    const auto& top = sim.top10();
    draw_number(38, h - 63, 14, avg_energy * 100.0, 1, 0.90f, 0.12f, 0.14f);
    draw_number(170, h - 63, 14, avg_fatigue * 100.0, 1, 0.90f, 0.12f, 0.14f);
    for (size_t i = 0; i < top.size(); ++i) {
      double y = h - 85 - i * 70;
      draw_number(38, y, 20, static_cast<double>(i + 1), 0, 0.90f, 0.12f, 0.14f);
      draw_number(120, y, 20, top[i].best_time, 2, 0.90f, 0.12f, 0.14f);
    }

    // Bottom-right fastest time ever (big white)
    draw_rect2d(w - 430, 40, w - 20, 180, 0.03f, 0.03f, 0.03f);
    if (sim.has_fastest()) {
      draw_number(w - 410, 70, 44, sim.fastest_time_ever(), 2, 1.0f, 1.0f, 1.0f);
    }

    // Top-right runtime timer: HHh MMm SSs (hours unbounded).
    long long total_sec = static_cast<long long>(std::floor(std::max(0.0, sim.sim_time())));
    long long hours = total_sec / 3600;
    long long mins = (total_sec / 60) % 60;
    long long secs = total_sec % 60;
    std::string hh = std::to_string(hours);
    if (hours < 10) hh = "0" + hh;
    std::string mm = (mins < 10 ? "0" : "") + std::to_string(mins);
    std::string ss = (secs < 10 ? "0" : "") + std::to_string(secs);

    const double s = 26.0;
    const double margin_r = 20.0;
    const double margin_t = 20.0;
    const double timer_w = timer_text_width(s, hh.size());
    std::string fps_txt = std::to_string(std::max(0, fps_display));
    const double fps_w = value_label_width(s, fps_txt.size(), 3);  // FPS
    const double block_gap = 26.0;
    const double text_w = fps_w + block_gap + timer_w;
    const double panel_pad_x = 18.0;
    const double panel_pad_y = 20.0;
    const double panel_w = text_w + 2.0 * panel_pad_x;
    const double panel_h = 92.0;
    const double panel_x1 = static_cast<double>(w) - margin_r;
    const double panel_x0 = panel_x1 - panel_w;
    const double panel_y1 = static_cast<double>(h) - margin_t;
    const double panel_y0 = panel_y1 - panel_h;
    draw_rect2d(panel_x0, panel_y0, panel_x1, panel_y1, 0.03f, 0.03f, 0.03f);

    double px = panel_x0 + panel_pad_x;
    double py = panel_y0 + panel_pad_y;
    // FPS block (left side of panel), same style.
    px = draw_digits(px, py, s, fps_txt, 1.0f, 1.0f, 1.0f);
    double unit_s = s * 0.88;
    px = draw_label(px + 6.0, py, unit_s, "fps", 1.0f, 1.0f, 1.0f);
    px += block_gap;

    px = draw_digits(px, py, s, hh, 1.0f, 1.0f, 1.0f);
    draw_unit_char(px + 6.0, py, s * 0.88, 'h', 1.0f, 1.0f, 1.0f);
    px += 26.0 + 0.75 * (s * 0.88);
    px = draw_digits(px, py, s, mm, 1.0f, 1.0f, 1.0f);
    draw_unit_char(px + 6.0, py, s * 0.88, 'm', 1.0f, 1.0f, 1.0f);
    px += 26.0 + 0.75 * (s * 0.88);
    px = draw_digits(px, py, s, ss, 1.0f, 1.0f, 1.0f);
    draw_unit_char(px + 6.0, py, s * 0.88, 's', 1.0f, 1.0f, 1.0f);

    std::string title = "ELLAB 100m 3D | best=" + (sim.has_fastest() ? std::to_string(sim.fastest_time_ever()) : std::string("N/A")) +
                        "s | sim_time=" + std::to_string(sim.sim_time()) + " | " +
                        "evo=SpeedDominant | " +
                        "species=" + std::to_string(sim.species_count()) + " dom=" + std::to_string(sim.dominant_species_size()) + " | " +
                        "terrain=" + std::string(sim.terrain_name()) + " | " +
                        "weather=" + std::string(sim.weather_name()) + " | " +
                        "mode=" + std::string(walk_mode ? "Walk" : "Fly") + " | " +
                        (paused ? "PAUSED [Space]" : "RUNNING [Space]") +
                        " | dbl-Space walk | Space jump(walk) | V teleport-cursor | click lock + Esc unlock + Esc Esc quit | E/Ctrl + Shift | F maximize | " + sim_dir;
    glfwSetWindowTitle(win, title.c_str());

    glfwSwapBuffers(win);
  }

  sim.set_last_render_fps(static_cast<double>(fps_display));
  sim.save_checkpoint(sim_dir);
  sim.write_summary_txt(sim_dir);

  glfwDestroyWindow(win);
  glfwTerminate();
  return 0;
#endif
}
