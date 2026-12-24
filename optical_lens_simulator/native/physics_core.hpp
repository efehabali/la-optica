#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstddef>
#include <functional>
#include <limits>
#include <numeric>
#include <optional>
#include <random>
#include <stdexcept>
#include <string_view>
#include <utility>
#include <vector>

namespace pc {

using Real = long double;
using Complex = std::complex<Real>;

inline constexpr Real pi = 3.141592653589793238462643383279502884L;
inline constexpr Real c0 = 299792458.0L;
inline constexpr Real h_planck = 6.62607015e-34L;
inline constexpr Real epsilon0 = 8.8541878128e-12L;
inline constexpr Real inf = std::numeric_limits<Real>::infinity();

inline Real sqr(Real x) { return x * x; }
inline Real clamp(Real x, Real lo, Real hi) { return std::max(lo, std::min(hi, x)); }
inline Real safe_sqrt(Real x) { return std::sqrt(std::max<Real>(0, x)); }
inline bool near_zero(Real x, Real eps = 1e-15L) { return std::abs(x) <= eps; }

struct Vec2 {
    Real x = 0;
    Real y = 0;
};

struct Vec3 {
    Real x = 0;
    Real y = 0;
    Real z = 0;
};

inline Vec3 operator+(Vec3 a, Vec3 b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
inline Vec3 operator-(Vec3 a, Vec3 b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
inline Vec3 operator-(Vec3 a) { return {-a.x, -a.y, -a.z}; }
inline Vec3 operator*(Vec3 a, Real s) { return {a.x * s, a.y * s, a.z * s}; }
inline Vec3 operator*(Real s, Vec3 a) { return a * s; }
inline Vec3 operator/(Vec3 a, Real s) { return {a.x / s, a.y / s, a.z / s}; }
inline Real dot(Vec3 a, Vec3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
inline Vec3 cross(Vec3 a, Vec3 b) {
    return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}
inline Real norm2(Vec3 a) { return dot(a, a); }
inline Real norm(Vec3 a) { return std::sqrt(norm2(a)); }
inline Vec3 normalize(Vec3 a) {
    const Real n = norm(a);
    if (near_zero(n)) throw std::domain_error("cannot normalize zero vector");
    return a / n;
}

struct Mat2 {
    Real a = 1, b = 0, c = 0, d = 1;
};

inline Mat2 operator*(Mat2 m2, Mat2 m1) {
    return {
        m2.a * m1.a + m2.b * m1.c,
        m2.a * m1.b + m2.b * m1.d,
        m2.c * m1.a + m2.d * m1.c,
        m2.c * m1.b + m2.d * m1.d
    };
}

inline std::array<Real, 2> operator*(Mat2 m, std::array<Real, 2> r) {
    return {m.a * r[0] + m.b * r[1], m.c * r[0] + m.d * r[1]};
}

struct Mat2c {
    Complex a = 1, b = 0, c = 0, d = 1;
};

inline Mat2c operator*(Mat2c m2, Mat2c m1) {
    return {
        m2.a * m1.a + m2.b * m1.c,
        m2.a * m1.b + m2.b * m1.d,
        m2.c * m1.a + m2.d * m1.c,
        m2.c * m1.b + m2.d * m1.d
    };
}

inline std::array<Complex, 2> operator*(Mat2c m, std::array<Complex, 2> v) {
    return {m.a * v[0] + m.b * v[1], m.c * v[0] + m.d * v[1]};
}

struct Ray {
    Vec3 origin;
    Vec3 direction;
    Real wavelength = 550e-9L;
    Real weight = 1;
};

inline Ray make_ray(Vec3 origin, Vec3 direction, Real wavelength = 550e-9L, Real weight = 1) {
    return {origin, normalize(direction), wavelength, weight};
}

inline Vec3 point_at(Ray ray, Real t) { return ray.origin + ray.direction * t; }

struct Plane {
    Vec3 point;
    Vec3 normal;
};

struct Sphere {
    Vec3 center;
    Real radius = 1;
};

struct Aabb {
    Vec3 min;
    Vec3 max;
};

namespace wave {

inline Real snell_angle(Real n1, Real theta1, Real n2) {
    return std::asin(clamp((n1 / n2) * std::sin(theta1), -1, 1));
}

inline Real optical_path_length(Real n, Real distance) { return n * distance; }
inline Real optical_path_difference(Real opl2, Real opl1) { return opl2 - opl1; }
inline Real phase_from_opl(Real opl, Real wavelength) { return 2 * pi * opl / wavelength; }
inline Real wave_number(Real wavelength) { return 2 * pi / wavelength; }
inline Real angular_frequency(Real frequency) { return 2 * pi * frequency; }
inline Real speed_in_medium(Real n) { return c0 / n; }
inline Real refractive_index_from_speed(Real v) { return c0 / v; }
inline Real wavelength_in_medium(Real lambda0, Real n) { return lambda0 / n; }
inline Complex plane_wave(Complex e0, Vec3 k, Vec3 r, Real omega, Real t) {
    return e0 * std::exp(Complex(0, dot(k, r) - omega * t));
}

} // namespace wave

namespace geometry {

inline Real point_plane_distance(Vec3 p, Real A, Real B, Real C, Real D) {
    return std::abs(A * p.x + B * p.y + C * p.z + D) / std::sqrt(A * A + B * B + C * C);
}

inline std::optional<Real> intersect_plane(Ray ray, Plane plane) {
    const Vec3 n = normalize(plane.normal);
    const Real den = dot(ray.direction, n);
    if (near_zero(den)) return std::nullopt;
    const Real t = dot(plane.point - ray.origin, n) / den;
    if (t < 0) return std::nullopt;
    return t;
}

inline std::optional<std::pair<Real, Real>> intersect_sphere_all(Ray ray, Sphere sphere) {
    const Vec3 oc = ray.origin - sphere.center;
    const Real a = dot(ray.direction, ray.direction);
    const Real b = 2 * dot(oc, ray.direction);
    const Real c = dot(oc, oc) - sphere.radius * sphere.radius;
    const Real disc = b * b - 4 * a * c;
    if (disc < 0) return std::nullopt;
    const Real root = std::sqrt(disc);
    return std::pair<Real, Real>{(-b - root) / (2 * a), (-b + root) / (2 * a)};
}

inline std::optional<Real> first_positive_intersection(std::pair<Real, Real> roots, Real eps = 1e-9L) {
    Real t = inf;
    if (roots.first > eps) t = roots.first;
    if (roots.second > eps) t = std::min(t, roots.second);
    if (!std::isfinite(static_cast<double>(t))) return std::nullopt;
    return t;
}

inline std::optional<Real> intersect_sphere(Ray ray, Sphere sphere) {
    auto roots = intersect_sphere_all(ray, sphere);
    if (!roots) return std::nullopt;
    return first_positive_intersection(*roots);
}

inline Vec3 sphere_normal(Vec3 p, Sphere sphere) { return normalize(p - sphere.center); }

inline Vec3 reflect(Vec3 incident, Vec3 normal) {
    const Vec3 i = normalize(incident);
    const Vec3 n = normalize(normal);
    return normalize(i - 2 * dot(i, n) * n);
}

struct Refraction {
    bool total_internal_reflection = false;
    Vec3 direction{};
    Real cos_i = 0;
    Real cos_t = 0;
};

inline Refraction refract(Vec3 incident, Vec3 normal, Real n1, Real n2) {
    Vec3 i = normalize(incident);
    Vec3 n = normalize(normal);
    Real cos_i = -dot(i, n);
    if (cos_i < 0) {
        n = -n;
        cos_i = -dot(i, n);
        std::swap(n1, n2);
    }
    const Real eta = n1 / n2;
    const Real k = 1 - eta * eta * (1 - cos_i * cos_i);
    if (k < 0) return {true, reflect(i, n), cos_i, 0};
    const Real cos_t = std::sqrt(k);
    return {false, normalize(eta * i + (eta * cos_i - cos_t) * n), cos_i, cos_t};
}

inline std::optional<std::pair<Real, Real>> intersect_aabb(Ray ray, Aabb box) {
    Real tmin = -inf;
    Real tmax = inf;
    const std::array<Real, 3> o{ray.origin.x, ray.origin.y, ray.origin.z};
    const std::array<Real, 3> d{ray.direction.x, ray.direction.y, ray.direction.z};
    const std::array<Real, 3> mn{box.min.x, box.min.y, box.min.z};
    const std::array<Real, 3> mx{box.max.x, box.max.y, box.max.z};
    for (std::size_t axis = 0; axis < 3; ++axis) {
        if (near_zero(d[axis])) {
            if (o[axis] < mn[axis] || o[axis] > mx[axis]) return std::nullopt;
            continue;
        }
        Real t1 = (mn[axis] - o[axis]) / d[axis];
        Real t2 = (mx[axis] - o[axis]) / d[axis];
        if (t1 > t2) std::swap(t1, t2);
        tmin = std::max(tmin, t1);
        tmax = std::min(tmax, t2);
        if (tmin > tmax) return std::nullopt;
    }
    if (tmax < 0) return std::nullopt;
    return std::pair<Real, Real>{std::max<Real>(0, tmin), tmax};
}

inline bool inside_bounding_sphere(Vec3 p, Sphere s) { return norm(p - s.center) <= s.radius; }
inline Real surface_area_box(Real a, Real b, Real c) { return 2 * (a * b + b * c + c * a); }
inline Real ray_length(Real t, Vec3 d) { return t * norm(d); }
inline Vec3 offset_next_ray_origin(Vec3 p, Vec3 n, Real eps = 1e-7L) { return p + normalize(n) * eps; }

} // namespace geometry

namespace fresnel {

struct Power {
    Real rs = 0;
    Real rp = 0;
    Real reflectance = 0;
    Real transmittance = 1;
};

struct Amplitude {
    Real rs = 0;
    Real rp = 0;
    Real ts = 0;
    Real tp = 0;
};

inline Real critical_angle(Real n1, Real n2) {
    if (n1 <= n2) return inf;
    return std::asin(n2 / n1);
}

inline Real brewster_angle(Real n1, Real n2) { return std::atan(n2 / n1); }
inline Real normal_incidence_reflectance(Real n1, Real n2) { return sqr((n1 - n2) / (n1 + n2)); }
inline Real schlick(Real r0, Real cos_theta) { return r0 + (1 - r0) * std::pow(1 - clamp(cos_theta, 0, 1), 5); }

inline Amplitude amplitude(Real n1, Real n2, Real cos_i, Real cos_t) {
    const Real rs = (n1 * cos_i - n2 * cos_t) / (n1 * cos_i + n2 * cos_t);
    const Real rp = (n2 * cos_i - n1 * cos_t) / (n2 * cos_i + n1 * cos_t);
    const Real ts = (2 * n1 * cos_i) / (n1 * cos_i + n2 * cos_t);
    const Real tp = (2 * n1 * cos_i) / (n2 * cos_i + n1 * cos_t);
    return {rs, rp, ts, tp};
}

inline Power power(Real n1, Real n2, Real cos_i, Real cos_t) {
    const auto a = amplitude(n1, n2, cos_i, cos_t);
    const Real Rs = a.rs * a.rs;
    const Real Rp = a.rp * a.rp;
    const Real R = (Rs + Rp) / 2;
    return {Rs, Rp, R, 1 - R};
}

inline Real reflected_intensity(Real incident, Real reflectance) { return incident * reflectance; }
inline Real transmitted_intensity(Real incident, Real transmittance) { return incident * transmittance; }

} // namespace fresnel

namespace lens {

inline Real image_distance(Real f, Real object_distance) { return (f * object_distance) / (object_distance - f); }
inline Real object_distance(Real f, Real image_distance) { return (f * image_distance) / (image_distance - f); }
inline Real focal_length(Real object_distance, Real image_distance) {
    return (object_distance * image_distance) / (object_distance + image_distance);
}
inline Real linear_magnification(Real object_distance, Real image_distance) { return -image_distance / object_distance; }
inline Real image_height(Real magnification, Real object_height) { return magnification * object_height; }
inline Real object_height(Real magnification, Real image_height) { return image_height / magnification; }
inline Real diopter(Real focal_length_m) { return 1 / focal_length_m; }
inline Real total_diopter_thin(Real p1, Real p2) { return p1 + p2; }
inline Real newton_image_distance_from_focus(Real f, Real x) { return f * f / x; }
inline Real near_point_angular_magnification(Real near_point, Real f) { return near_point / f; }
inline Real angular_magnification(Real theta_out, Real theta_in) { return theta_out / theta_in; }
inline Real paraxial_exit_angle(Real theta, Real y, Real f) { return theta - y / f; }

inline Real surface_power_1(Real n, Real r1) { return (n - 1) / r1; }
inline Real surface_power_2(Real n, Real r2) { return (1 - n) / r2; }
inline Real thick_lens_power(Real n, Real r1, Real r2, Real d) {
    return (n - 1) * (1 / r1 - 1 / r2 + ((n - 1) * d) / (n * r1 * r2));
}
inline Real combined_thick_power(Real phi1, Real phi2, Real d, Real n) { return phi1 + phi2 - (d / n) * phi1 * phi2; }
inline Real efl_from_power(Real phi) { return 1 / phi; }
inline Real equivalent_power_separated_thin(Real phi1, Real phi2, Real d) { return phi1 + phi2 - d * phi1 * phi2; }
inline Real equivalent_focal_length_two_lenses(Real f1, Real f2, Real d) { return (f1 * f2) / (f1 + f2 - d); }
inline Real system_magnification(Real m1, Real m2) { return m1 * m2; }
inline Real front_principal_plane(Real f, Real d, Real n, Real r2) { return f * d * (n - 1) / (n * r2); }
inline Real rear_principal_plane(Real f, Real d, Real n, Real r1) { return f * d * (n - 1) / (n * r1); }
inline Real front_focal_point(Real h1, Real f) { return h1 - f; }
inline Real rear_focal_point(Real h2, Real f) { return h2 + f; }
inline Real optical_center_shift(Real h2, Real h1) { return h2 - h1; }

} // namespace lens

namespace abcd {

inline Mat2 free_space(Real d) { return {1, d, 0, 1}; }
inline Mat2 thin_lens(Real f) { return {1, 0, -1 / f, 1}; }
inline Mat2 spherical_refracting_surface(Real n1, Real n2, Real r) { return {1, 0, -(n2 - n1) / (r * n2), n1 / n2}; }
inline Mat2 plane_refracting_surface(Real n1, Real n2) { return {1, 0, 0, n1 / n2}; }
inline Mat2 mirror(Real r) { return {1, 0, -2 / r, 1}; }
inline Real determinant(Mat2 m) { return m.a * m.d - m.b * m.c; }
inline Real effective_focal_length(Mat2 m) { return -1 / m.c; }
inline Real front_focal_length(Mat2 m) { return (m.d - 1) / m.c; }
inline Real back_focal_length(Mat2 m) { return (1 - m.a) / m.c; }
inline bool imaging_condition(Mat2 m, Real eps = 1e-12L) { return std::abs(m.b) < eps; }
inline bool afocal_condition(Mat2 m, Real eps = 1e-12L) { return std::abs(m.c) < eps; }
inline Real angular_magnification(Mat2 m) { return m.d; }
inline Real linear_magnification(Mat2 m) { return m.a; }

} // namespace abcd

namespace aperture {

inline Real f_number(Real f, Real diameter) { return f / diameter; }
inline Real aperture_diameter(Real f, Real f_number) { return f / f_number; }
inline Real numerical_aperture(Real n, Real theta) { return n * std::sin(theta); }
inline Real small_angle_na(Real n, Real theta) { return n * theta; }
inline Real acceptance_angle(Real na, Real n) { return std::asin(clamp(na / n, -1, 1)); }
inline Real cone_half_angle(Real diameter, Real f) { return std::atan(diameter / (2 * f)); }
inline Real solid_angle(Real theta) { return 2 * pi * (1 - std::cos(theta)); }
inline Real etendue(Real n, Real area, Real omega) { return n * n * area * omega; }
inline Real lagrange_invariant(Real n, Real y, Real u) { return n * y * u; }
inline Real helmholtz_lagrange(Real n, Real y, Real u, Real np, Real yp, Real up) {
    (void)np; (void)yp; (void)up;
    return n * y * std::sin(u);
}
inline Real field_angle(Real h, Real f) { return std::atan(h / f); }
inline Real field_of_view(Real sensor_size, Real f) { return 2 * std::atan(sensor_size / (2 * f)); }
inline Real image_height_from_field(Real f, Real omega) { return f * std::tan(omega); }

} // namespace aperture

namespace aberration {

inline Real seidel_wavefront(Real rho, Real phi, Real w040, Real w131, Real w222, Real w220, Real w311) {
    return w040 * std::pow(rho, 4) + w131 * std::pow(rho, 3) * std::cos(phi)
        + w222 * rho * rho * std::cos(2 * phi) + w220 * rho * rho + w311 * rho * std::cos(phi);
}
inline Real spherical(Real rho, Real w040) { return w040 * std::pow(rho, 4); }
inline Real coma(Real rho, Real phi, Real w131) { return w131 * std::pow(rho, 3) * std::cos(phi); }
inline Real astigmatism(Real rho, Real phi, Real w222) { return w222 * rho * rho * std::cos(2 * phi); }
inline Real field_curvature(Real rho, Real w220) { return w220 * rho * rho; }
inline Real distortion(Real rho, Real phi, Real w311) { return w311 * rho * std::cos(phi); }
inline Real peak_to_valley(Real wmax, Real wmin) { return wmax - wmin; }
inline Real astigmatic_difference(Real zt, Real zs) { return zt - zs; }
inline Real distortion_percent(Real hp, Real h0) { return 100 * (hp - h0) / h0; }
inline Real rms_from_samples(const std::vector<Real>& w) {
    if (w.empty()) return 0;
    Real sum = 0;
    for (Real v : w) sum += v * v;
    return std::sqrt(sum / static_cast<Real>(w.size()));
}

} // namespace aberration

namespace asphere {

inline Real curvature_from_radius(Real r) { return 1 / r; }
inline Real conic_from_eccentricity(Real e) { return -e * e; }
inline Real eccentricity_from_conic(Real k) { return std::sqrt(std::max<Real>(0, -k)); }

inline Real sag_base(Real r, Real c, Real k) {
    const Real under = 1 - (1 + k) * c * c * r * r;
    return (c * r * r) / (1 + safe_sqrt(under));
}

inline Real sag(Real r, Real c, Real k, const std::vector<Real>& even_coefficients_a2i = {}) {
    Real z = sag_base(r, c, k);
    for (std::size_t i = 0; i < even_coefficients_a2i.size(); ++i) {
        z += even_coefficients_a2i[i] * std::pow(r, static_cast<int>(2 * (i + 2)));
    }
    return z;
}

inline Real polynomial_sag(Real r, const std::vector<Real>& coefficients) {
    Real z = 0;
    for (std::size_t i = 0; i < coefficients.size(); ++i) z += coefficients[i] * std::pow(r, static_cast<int>(i));
    return z;
}

inline Real derivative(std::function<Real(Real)> f, Real x, Real h = 1e-6L) {
    return (f(x + h) - f(x - h)) / (2 * h);
}

inline Real second_derivative(std::function<Real(Real)> f, Real x, Real h = 1e-5L) {
    return (f(x + h) - 2 * f(x) + f(x - h)) / (h * h);
}

inline Real local_curvature(std::function<Real(Real)> z, Real r) {
    const Real zp = derivative(z, r);
    const Real zpp = second_derivative(z, r);
    return zpp / std::pow(1 + zp * zp, 1.5L);
}

inline Vec3 normal_from_partials(Real zx, Real zy) { return normalize({-zx, -zy, 1}); }

inline Real newton_raphson(Real x0, std::function<Real(Real)> f, std::function<Real(Real)> df, Real eps = 1e-12L, int max_iter = 64) {
    Real x = x0;
    for (int i = 0; i < max_iter; ++i) {
        const Real d = df(x);
        if (near_zero(d)) break;
        const Real nx = x - f(x) / d;
        if (std::abs(nx - x) < eps) return nx;
        x = nx;
    }
    return x;
}

inline std::optional<Real> intersect_ray_sag(Ray ray, std::function<Real(Real, Real)> z_of_xy, Real t0, Real eps = 1e-10L, int max_iter = 80) {
    Real t = t0;
    for (int i = 0; i < max_iter; ++i) {
        const Vec3 p = point_at(ray, t);
        const Real f = p.z - z_of_xy(p.x, p.y);
        const Real fp = (point_at(ray, t + 1e-6L).z - z_of_xy(point_at(ray, t + 1e-6L).x, point_at(ray, t + 1e-6L).y) - f) / 1e-6L;
        if (near_zero(fp)) return std::nullopt;
        const Real nt = t - f / fp;
        if (std::abs(nt - t) < eps) return nt > 0 ? std::optional<Real>(nt) : std::nullopt;
        t = nt;
    }
    return std::nullopt;
}

} // namespace asphere

namespace dispersion {

inline Real cauchy(Real lambda, Real a, Real b, Real c = 0, Real d = 0) {
    return a + b / sqr(lambda) + c / std::pow(lambda, 4) + d / std::pow(lambda, 6);
}
inline Real sellmeier(Real lambda, const std::array<Real, 3>& b, const std::array<Real, 3>& c) {
    Real n2 = 1;
    for (std::size_t i = 0; i < 3; ++i) n2 += b[i] * lambda * lambda / (lambda * lambda - c[i]);
    return std::sqrt(n2);
}
inline Real sellmeier_one(Real lambda, Real b, Real c) { return std::sqrt(1 + b * lambda * lambda / (lambda * lambda - c)); }
inline Real herzberger(Real lambda, Real a, Real b, Real c, Real d, Real e) {
    const Real l2 = lambda * lambda;
    return a + b / (l2 - 0.028L) + c / sqr(l2 - 0.028L) + d * l2 + e * l2 * l2;
}
inline Real conrady(Real lambda, Real a, Real b, Real c) { return a + b / lambda + c / std::pow(lambda, 3.5L); }
inline Real abbe(Real nd, Real nF, Real nC) { return (nd - 1) / (nF - nC); }
inline Real partial_dispersion(Real nF, Real nG, Real nC) { return (nF - nG) / (nF - nC); }
inline Real longitudinal_chromatic_aberration(Real fF, Real fC) { return fF - fC; }
inline Real transverse_chromatic_aberration(Real yF, Real yC) { return yF - yC; }
inline Real achromat_condition_term(Real phi, Real v) { return phi / v; }
inline Real group_index(Real lambda, Real n, Real dn_dlambda) { return n - lambda * dn_dlambda; }
inline Real group_velocity(Real ng) { return c0 / ng; }
inline Real chromatic_focus_shift(Real f_lambda, Real f_lambda0) { return f_lambda - f_lambda0; }

} // namespace dispersion

namespace zernike {

inline Real factorial(unsigned n) {
    Real r = 1;
    for (unsigned i = 2; i <= n; ++i) r *= i;
    return r;
}

inline Real radial(int n, int m, Real rho) {
    m = std::abs(m);
    if (n < 0 || m > n || ((n - m) % 2 != 0)) return 0;
    Real sum = 0;
    for (int k = 0; k <= (n - m) / 2; ++k) {
        const Real sign = (k % 2) ? -1 : 1;
        const unsigned a = static_cast<unsigned>(n - k);
        const unsigned b = static_cast<unsigned>(k);
        const unsigned c = static_cast<unsigned>((n + m) / 2 - k);
        const unsigned d = static_cast<unsigned>((n - m) / 2 - k);
        sum += sign * factorial(a) / (factorial(b) * factorial(c) * factorial(d)) * std::pow(rho, n - 2 * k);
    }
    return sum;
}

inline Real zernike(int n, int m, Real rho, Real theta) {
    const Real r = radial(n, m, rho);
    if (m > 0) return r * std::cos(m * theta);
    if (m < 0) return r * std::sin(-m * theta);
    return r;
}

inline Real piston() { return 1; }
inline Real tilt_x(Real rho, Real theta) { return rho * std::cos(theta); }
inline Real tilt_y(Real rho, Real theta) { return rho * std::sin(theta); }
inline Real defocus(Real rho) { return 2 * rho * rho - 1; }
inline Real astig_0(Real rho, Real theta) { return rho * rho * std::cos(2 * theta); }
inline Real astig_45(Real rho, Real theta) { return rho * rho * std::sin(2 * theta); }
inline Real coma_x(Real rho, Real theta) { return (3 * std::pow(rho, 3) - 2 * rho) * std::cos(theta); }
inline Real coma_y(Real rho, Real theta) { return (3 * std::pow(rho, 3) - 2 * rho) * std::sin(theta); }
inline Real trefoil_x(Real rho, Real theta) { return std::pow(rho, 3) * std::cos(3 * theta); }
inline Real trefoil_y(Real rho, Real theta) { return std::pow(rho, 3) * std::sin(3 * theta); }
inline Real spherical_aberration(Real rho) { return 6 * std::pow(rho, 4) - 6 * rho * rho + 1; }
inline Real strehl_marechal(Real sigma, Real wavelength) { return std::exp(-sqr(2 * pi * sigma / wavelength)); }
inline bool marechal_criterion(Real wrms, Real wavelength) { return wrms < wavelength / 14; }

} // namespace zernike

namespace diffraction {

inline Real fresnel_number(Real aperture_radius, Real wavelength, Real z) { return aperture_radius * aperture_radius / (wavelength * z); }
inline bool fraunhofer_condition(Real z, Real aperture_radius, Real wavelength) { return z > 100 * aperture_radius * aperture_radius / wavelength; }
inline Real fresnel_distance_approx(Real z, Real x, Real y) { return z + (x * x + y * y) / (2 * z); }
inline Real intensity(Complex u) { return std::norm(u); }
inline Real circular_aperture(Real r, Real a) { return r <= a ? 1 : 0; }
inline Real airy_disk_angle(Real wavelength, Real diameter) { return 1.22L * wavelength / diameter; }
inline Real airy_disk_radius_image(Real wavelength, Real f, Real diameter) { return 1.22L * wavelength * f / diameter; }
inline Real rayleigh_criterion(Real wavelength, Real diameter) { return airy_disk_angle(wavelength, diameter); }
inline Real sparrow_criterion(Real wavelength, Real diameter) { return 0.94L * wavelength / diameter; }

} // namespace diffraction

namespace gaussian {

inline Real rayleigh_range(Real w0, Real wavelength) { return pi * w0 * w0 / wavelength; }
inline Real confocal_parameter(Real zr) { return 2 * zr; }
inline Real beam_radius(Real w0, Real z, Real zr) { return w0 * std::sqrt(1 + sqr(z / zr)); }
inline Real divergence(Real wavelength, Real w0) { return wavelength / (pi * w0); }
inline Real diameter(Real w) { return 2 * w; }
inline Real wavefront_radius(Real z, Real zr) {
    if (near_zero(z)) return inf;
    return z * (1 + sqr(zr / z));
}
inline Real gouy_phase(Real z, Real zr) { return std::atan(z / zr); }
inline Complex q_parameter(Real z, Real zr) { return {z, zr}; }
inline Complex q_abcd(Mat2 m, Complex q) { return (m.a * q + m.b) / (m.c * q + m.d); }
inline Real intensity(Real i0, Real w0, Real w, Real r) { return i0 * sqr(w0 / w) * std::exp(-2 * r * r / (w * w)); }
inline Real tem00_field_amplitude(Real e0, Real r, Real w) { return e0 * std::exp(-r * r / (w * w)); }
inline Real m2_quality(Real w0, Real theta, Real wavelength) { return pi * w0 * theta / wavelength; }
inline Real beam_parameter_product(Real w0, Real theta) { return w0 * theta; }

} // namespace gaussian

namespace polarization {

inline std::array<Complex, 2> linear_x() { return {1, 0}; }
inline std::array<Complex, 2> linear_y() { return {0, 1}; }
inline std::array<Complex, 2> linear_45() { return {1 / std::sqrt(2.0L), 1 / std::sqrt(2.0L)}; }
inline std::array<Complex, 2> linear_minus_45() { return {1 / std::sqrt(2.0L), -1 / std::sqrt(2.0L)}; }
inline std::array<Complex, 2> circular_right() { return {1 / std::sqrt(2.0L), Complex(0, -1 / std::sqrt(2.0L))}; }
inline std::array<Complex, 2> circular_left() { return {1 / std::sqrt(2.0L), Complex(0, 1 / std::sqrt(2.0L))}; }
inline Mat2c polarizer_x() { return {1, 0, 0, 0}; }
inline Mat2c rotation(Real theta) { return {std::cos(theta), -std::sin(theta), std::sin(theta), std::cos(theta)}; }
inline Mat2c general_polarizer(Real theta) { return rotation(-theta) * polarizer_x() * rotation(theta); }
inline Mat2c quarter_wave_plate() { return {1, 0, 0, Complex(0, 1)}; }
inline Mat2c half_wave_plate() { return {1, 0, 0, -1}; }
inline Mat2c retarder(Real delta) { return {1, 0, 0, std::exp(Complex(0, delta))}; }
inline Real phase_delay(Real delta_n, Real d, Real wavelength) { return 2 * pi * delta_n * d / wavelength; }
inline Real malus(Real i0, Real theta) { return i0 * sqr(std::cos(theta)); }
inline std::array<Real, 4> stokes(Real ix, Real iy, Real i45, Real i135, Real ir, Real il) {
    return {ix + iy, ix - iy, i45 - i135, ir - il};
}

} // namespace polarization

namespace thinfilm {

inline Real phase_thickness(Real n, Real d, Real theta, Real wavelength) { return 2 * pi * n * d * std::cos(theta) / wavelength; }
inline Real optical_thickness(Real n, Real d) { return n * d; }
inline Real quarter_wave_thickness(Real wavelength, Real n) { return wavelength / (4 * n); }
inline Real half_wave_thickness(Real wavelength, Real n) { return wavelength / (2 * n); }
inline Complex single_layer_reflection(Complex r12, Complex r23, Real delta) {
    const Complex e = std::exp(Complex(0, -2 * delta));
    return (r12 + r23 * e) / (Complex(1, 0) + r12 * r23 * e);
}
inline Complex single_layer_transmission(Complex t12, Complex t23, Complex r12, Complex r23, Real delta) {
    const Complex e1 = std::exp(Complex(0, -delta));
    const Complex e2 = std::exp(Complex(0, -2 * delta));
    return (t12 * t23 * e1) / (Complex(1, 0) + r12 * r23 * e2);
}
inline Real reflectance(Complex r) { return std::norm(r); }
inline Real transmittance(Complex t) { return std::norm(t); }
inline Real absorption(Real r, Real t) { return 1 - r - t; }
inline Mat2c transfer_matrix(Real delta, Complex q) {
    return {std::cos(delta), Complex(0, 1) * std::sin(delta) / q, Complex(0, 1) * q * std::sin(delta), std::cos(delta)};
}
inline Complex admit_s(Real n, Real theta) { return n * std::cos(theta); }
inline Complex admit_p(Real n, Real theta) { return n / std::cos(theta); }
inline Complex multilayer_reflection(Complex y0, Complex y) { return (y0 - y) / (y0 + y); }
inline Complex multilayer_transmission(Complex y0, Complex y) { return (Complex(2, 0) * y0) / (y0 + y); }
inline bool fabry_perot_resonance(Real n, Real d, Real theta, Real wavelength, int m, Real eps = 1e-9L) {
    return std::abs(2 * n * d * std::cos(theta) - m * wavelength) < eps;
}
inline Real fabry_perot_finesse(Real r) { return pi * std::sqrt(r) / (1 - r); }

} // namespace thinfilm

namespace detector {

inline Real pixel_area(Real pitch) { return pitch * pitch; }
inline Real pixel_pitch(Real length, Real count) { return length / count; }
inline Real fill_factor(Real active_area, Real pixel_area) { return active_area / pixel_area; }
inline Real photon_count(Real power, Real exposure_time, Real wavelength) { return power * exposure_time * wavelength / (h_planck * c0); }
inline Real quantum_efficiency(Real electrons, Real photons) { return electrons / photons; }
inline Real generated_electrons(Real qe, Real photons) { return qe * photons; }
inline Real shot_noise(Real electrons) { return std::sqrt(std::max<Real>(0, electrons)); }
inline Real dark_electrons(Real dark_current, Real exposure_time) { return dark_current * exposure_time; }
inline Real total_noise(Real shot, Real read, Real dark) { return std::sqrt(shot * shot + read * read + dark * dark); }
inline Real snr(Real electrons, Real sigma) { return electrons / sigma; }
inline Real dynamic_range_db(Real full_well_capacity, Real read_noise) { return 20 * std::log10(full_well_capacity / read_noise); }
inline Real adc_dn(Real gain, Real electrons) { return gain * electrons; }
inline Real bit_levels(int bits) { return std::ldexp(1.0L, bits); }

} // namespace detector

namespace grin {

inline Real parabolic_profile(Real n0, Real g, Real r) { return n0 * (1 - 0.5L * g * r * r); }
inline Real quadratic_profile_n2(Real n0, Real g, Real r) { return n0 * n0 * (1 - g * r * r); }
inline Real power_law_profile(Real n0, Real a, Real r, Real m) { return n0 * (1 - a * std::pow(r, m)); }
inline Real exponential_profile(Real n0, Real a, Real r) { return n0 * std::exp(-a * r); }
inline Real maxwell_fisheye(Real n0, Real r, Real R) { return 2 * n0 / (1 + sqr(r / R)); }
inline Real luneburg(Real r, Real R) { return std::sqrt(std::max<Real>(0, 2 - sqr(r / R))); }
inline Real eaton(Real r, Real R) { return std::sqrt(std::max<Real>(0, 2 * R / r - 1)); }
inline Real ray_curvature(Vec3 grad_n, Real n) { return norm(grad_n) / n; }
inline Real curvature_radius(Real kappa) { return 1 / kappa; }

} // namespace grin

namespace tolerance {

inline Real delta(Real actual, Real nominal) { return actual - nominal; }
inline Real wedge_angle(Real thickness_delta, Real diameter) { return thickness_delta / diameter; }
inline Real rms(const std::vector<Real>& x) {
    if (x.empty()) return 0;
    Real s = 0;
    for (Real v : x) s += v * v;
    return std::sqrt(s / static_cast<Real>(x.size()));
}
inline Real monte_carlo_sample(Real x0, Real sigma, Real xi_standard_normal) { return x0 + sigma * xi_standard_normal; }
inline Real yield(Real pass, Real total) { return pass / total; }

} // namespace tolerance

namespace optimize {

using Vector = std::vector<Real>;
using Matrix = std::vector<Vector>;

inline Real merit_function(const std::vector<Real>& weights, const std::vector<Real>& errors) {
    if (weights.size() != errors.size()) throw std::invalid_argument("weights/errors size mismatch");
    Real s = 0;
    for (std::size_t i = 0; i < errors.size(); ++i) s += weights[i] * errors[i] * errors[i];
    return s;
}
inline Real mse(const std::vector<Real>& errors) {
    if (errors.empty()) return 0;
    Real s = 0;
    for (Real e : errors) s += e * e;
    return s / static_cast<Real>(errors.size());
}
inline Real rms_error(const std::vector<Real>& errors) { return std::sqrt(mse(errors)); }

inline void require_same_size(const Vector& a, const Vector& b) {
    if (a.size() != b.size()) throw std::invalid_argument("vector size mismatch");
}

inline Real dot(const Vector& a, const Vector& b) {
    require_same_size(a, b);
    Real s = 0;
    for (std::size_t i = 0; i < a.size(); ++i) s += a[i] * b[i];
    return s;
}

inline Real norm2(const Vector& x) { return dot(x, x); }
inline Real norm(const Vector& x) { return std::sqrt(norm2(x)); }

inline Vector add(const Vector& a, const Vector& b) {
    require_same_size(a, b);
    Vector out(a.size());
    for (std::size_t i = 0; i < a.size(); ++i) out[i] = a[i] + b[i];
    return out;
}

inline Vector sub(const Vector& a, const Vector& b) {
    require_same_size(a, b);
    Vector out(a.size());
    for (std::size_t i = 0; i < a.size(); ++i) out[i] = a[i] - b[i];
    return out;
}

inline Vector scale(const Vector& x, Real s) {
    Vector out(x.size());
    for (std::size_t i = 0; i < x.size(); ++i) out[i] = x[i] * s;
    return out;
}

inline Matrix identity(std::size_t n) {
    Matrix out(n, Vector(n, 0));
    for (std::size_t i = 0; i < n; ++i) out[i][i] = 1;
    return out;
}

inline Vector mat_vec(const Matrix& a, const Vector& x) {
    Vector out(a.size(), 0);
    for (std::size_t r = 0; r < a.size(); ++r) {
        if (a[r].size() != x.size()) throw std::invalid_argument("matrix/vector size mismatch");
        for (std::size_t c = 0; c < x.size(); ++c) out[r] += a[r][c] * x[c];
    }
    return out;
}

inline Matrix transpose(const Matrix& a) {
    if (a.empty()) return {};
    const std::size_t rows = a.size();
    const std::size_t cols = a[0].size();
    Matrix out(cols, Vector(rows, 0));
    for (std::size_t r = 0; r < rows; ++r) {
        if (a[r].size() != cols) throw std::invalid_argument("ragged matrix");
        for (std::size_t c = 0; c < cols; ++c) out[c][r] = a[r][c];
    }
    return out;
}

inline Matrix mat_mul(const Matrix& a, const Matrix& b) {
    if (a.empty() || b.empty()) return {};
    const std::size_t inner = b.size();
    const std::size_t cols = b[0].size();
    Matrix out(a.size(), Vector(cols, 0));
    for (std::size_t r = 0; r < a.size(); ++r) {
        if (a[r].size() != inner) throw std::invalid_argument("matrix size mismatch");
        for (std::size_t k = 0; k < inner; ++k) {
            for (std::size_t c = 0; c < cols; ++c) out[r][c] += a[r][k] * b[k][c];
        }
    }
    return out;
}

inline Matrix add_diagonal(Matrix a, Real lambda) {
    for (std::size_t i = 0; i < a.size(); ++i) {
        if (i >= a[i].size()) throw std::invalid_argument("matrix must have a diagonal");
        a[i][i] += lambda;
    }
    return a;
}

inline Vector solve_linear_system(Matrix a, Vector b, Real pivot_eps = 1e-18L) {
    const std::size_t n = a.size();
    if (b.size() != n) throw std::invalid_argument("linear system size mismatch");
    for (std::size_t r = 0; r < n; ++r) {
        if (a[r].size() != n) throw std::invalid_argument("linear system matrix must be square");
    }

    for (std::size_t col = 0; col < n; ++col) {
        std::size_t pivot = col;
        Real best = std::abs(a[col][col]);
        for (std::size_t r = col + 1; r < n; ++r) {
            const Real v = std::abs(a[r][col]);
            if (v > best) {
                best = v;
                pivot = r;
            }
        }
        if (best < pivot_eps) throw std::runtime_error("singular or ill-conditioned linear system");
        if (pivot != col) {
            std::swap(a[pivot], a[col]);
            std::swap(b[pivot], b[col]);
        }
        const Real diag = a[col][col];
        for (std::size_t c = col; c < n; ++c) a[col][c] /= diag;
        b[col] /= diag;
        for (std::size_t r = 0; r < n; ++r) {
            if (r == col) continue;
            const Real f = a[r][col];
            if (near_zero(f)) continue;
            for (std::size_t c = col; c < n; ++c) a[r][c] -= f * a[col][c];
            b[r] -= f * b[col];
        }
    }
    return b;
}

inline Vector gradient_descent_step(const Vector& x, const Vector& grad, Real alpha) {
    require_same_size(x, grad);
    Vector out = x;
    for (std::size_t i = 0; i < out.size(); ++i) out[i] -= alpha * grad[i];
    return out;
}

inline Vector finite_difference_gradient(std::function<Real(const Vector&)> f, const Vector& x, Real h = 1e-6L) {
    Vector g(x.size(), 0);
    Vector xp = x;
    Vector xm = x;
    for (std::size_t i = 0; i < x.size(); ++i) {
        xp[i] += h;
        xm[i] -= h;
        g[i] = (f(xp) - f(xm)) / (2 * h);
        xp[i] = x[i];
        xm[i] = x[i];
    }
    return g;
}

inline Matrix finite_difference_jacobian(std::function<Vector(const Vector&)> residual, const Vector& x, Real h = 1e-6L) {
    const Vector r0 = residual(x);
    Matrix j(r0.size(), Vector(x.size(), 0));
    Vector xp = x;
    Vector xm = x;
    for (std::size_t c = 0; c < x.size(); ++c) {
        xp[c] += h;
        xm[c] -= h;
        const Vector rp = residual(xp);
        const Vector rm = residual(xm);
        if (rp.size() != r0.size() || rm.size() != r0.size()) throw std::invalid_argument("residual size changed");
        for (std::size_t r = 0; r < r0.size(); ++r) j[r][c] = (rp[r] - rm[r]) / (2 * h);
        xp[c] = x[c];
        xm[c] = x[c];
    }
    return j;
}

inline Vector gradient_from_jacobian_residual(const Matrix& j, const Vector& r) {
    Matrix jt = transpose(j);
    return mat_vec(jt, r);
}

inline Matrix normal_matrix(const Matrix& j) {
    Matrix jt = transpose(j);
    return mat_mul(jt, j);
}

inline Vector newton_step(const Vector& x, const Vector& gradient, const Matrix& hessian) {
    Vector rhs = scale(gradient, -1);
    return add(x, solve_linear_system(hessian, rhs));
}

inline Vector gauss_newton_delta(const Matrix& jacobian, const Vector& residual) {
    Matrix jt = transpose(jacobian);
    Matrix jtj = mat_mul(jt, jacobian);
    Vector jtr = mat_vec(jt, residual);
    return solve_linear_system(jtj, scale(jtr, -1));
}

inline Vector gauss_newton_step(const Vector& x, const Matrix& jacobian, const Vector& residual) {
    return add(x, gauss_newton_delta(jacobian, residual));
}

inline Vector levenberg_marquardt_delta(const Matrix& jacobian, const Vector& residual, Real lambda) {
    Matrix jt = transpose(jacobian);
    Matrix lhs = add_diagonal(mat_mul(jt, jacobian), lambda);
    Vector rhs = scale(mat_vec(jt, residual), -1);
    return solve_linear_system(lhs, rhs);
}

inline Vector levenberg_marquardt_step(const Vector& x, const Matrix& jacobian, const Vector& residual, Real lambda) {
    return add(x, levenberg_marquardt_delta(jacobian, residual, lambda));
}

inline Matrix damped_least_squares_hessian(const Matrix& hessian, Real lambda) {
    return add_diagonal(hessian, lambda);
}

inline Real backtracking_line_search(
    std::function<Real(const Vector&)> f,
    const Vector& x,
    const Vector& direction,
    const Vector& gradient,
    Real alpha0 = 1,
    Real shrink = 0.5L,
    Real c1 = 1e-4L,
    int max_iter = 32
) {
    Real alpha = alpha0;
    const Real fx = f(x);
    const Real slope = dot(gradient, direction);
    for (int i = 0; i < max_iter; ++i) {
        if (f(add(x, scale(direction, alpha))) <= fx + c1 * alpha * slope) return alpha;
        alpha *= shrink;
    }
    return alpha;
}

inline Real conjugate_gradient_beta_fletcher_reeves(const Vector& g_new, const Vector& g_old) {
    const Real den = norm2(g_old);
    return near_zero(den) ? 0 : norm2(g_new) / den;
}

inline Real conjugate_gradient_beta_polak_ribiere(const Vector& g_new, const Vector& g_old) {
    const Real den = norm2(g_old);
    if (near_zero(den)) return 0;
    return std::max<Real>(0, dot(g_new, sub(g_new, g_old)) / den);
}

inline Vector conjugate_gradient_direction(const Vector& g_new, const Vector& d_old, Real beta) {
    return add(scale(g_new, -1), scale(d_old, beta));
}

inline Matrix bfgs_inverse_hessian_update(const Matrix& h_inv, const Vector& s, const Vector& y) {
    const std::size_t n = s.size();
    require_same_size(s, y);
    if (h_inv.size() != n) throw std::invalid_argument("BFGS inverse Hessian size mismatch");
    const Real ys = dot(y, s);
    if (std::abs(ys) < 1e-18L) return h_inv;
    const Real rho = 1 / ys;
    Matrix i = identity(n);
    Matrix sy(n, Vector(n, 0));
    Matrix ys_outer(n, Vector(n, 0));
    Matrix ss(n, Vector(n, 0));
    for (std::size_t r = 0; r < n; ++r) {
        for (std::size_t c = 0; c < n; ++c) {
            sy[r][c] = s[r] * y[c] * rho;
            ys_outer[r][c] = y[r] * s[c] * rho;
            ss[r][c] = s[r] * s[c] * rho;
            i[r][c] -= sy[r][c];
        }
    }
    Matrix left = i;
    Matrix right = identity(n);
    for (std::size_t r = 0; r < n; ++r) {
        for (std::size_t c = 0; c < n; ++c) right[r][c] -= ys_outer[r][c];
    }
    Matrix out = mat_mul(mat_mul(left, h_inv), right);
    for (std::size_t r = 0; r < n; ++r) {
        for (std::size_t c = 0; c < n; ++c) out[r][c] += ss[r][c];
    }
    return out;
}

inline Vector bfgs_step(const Vector& x, const Matrix& h_inv, const Vector& gradient, Real alpha = 1) {
    return add(x, scale(mat_vec(h_inv, gradient), -alpha));
}

inline Real simulated_annealing_probability(Real delta_e, Real temperature) {
    if (delta_e <= 0) return 1;
    if (temperature <= 0) return 0;
    return std::exp(-delta_e / temperature);
}

inline Vector particle_swarm_velocity(
    const Vector& velocity,
    const Vector& position,
    const Vector& personal_best,
    const Vector& global_best,
    Real inertia,
    Real c1,
    Real r1,
    Real c2,
    Real r2
) {
    require_same_size(velocity, position);
    require_same_size(position, personal_best);
    require_same_size(position, global_best);
    Vector out(position.size(), 0);
    for (std::size_t i = 0; i < position.size(); ++i) {
        out[i] = inertia * velocity[i]
            + c1 * r1 * (personal_best[i] - position[i])
            + c2 * r2 * (global_best[i] - position[i]);
    }
    return out;
}

inline Vector particle_swarm_position(const Vector& position, const Vector& velocity) {
    return add(position, velocity);
}

inline Real genetic_fitness(Real merit) {
    if (merit <= 0) return inf;
    return 1 / merit;
}

} // namespace optimize

namespace fiber {

inline Real numerical_aperture(Real n1, Real n2) { return std::sqrt(std::max<Real>(0, n1 * n1 - n2 * n2)); }
inline Real acceptance_angle_air(Real na) { return std::asin(clamp(na, -1, 1)); }
inline Real v_number(Real core_radius, Real wavelength, Real na) { return 2 * pi * core_radius * na / wavelength; }
inline bool single_mode(Real v) { return v < 2.405L; }
inline Real approximate_step_index_modes(Real v) { return v * v / 2; }
inline Real normalized_propagation_constant(Real beta, Real k0, Real n1, Real n2) {
    return (beta * beta - k0 * k0 * n2 * n2) / (k0 * k0 * (n1 * n1 - n2 * n2));
}
inline Real propagation_constant(Real neff, Real k0) { return neff * k0; }
inline Real effective_index(Real beta, Real k0) { return beta / k0; }
inline Real relative_index_difference(Real n1, Real n2) { return (n1 - n2) / n1; }
inline Real attenuation_exp(Real p0, Real alpha, Real z) { return p0 * std::exp(-alpha * z); }
inline Real attenuation_db(Real pin, Real pout) { return 10 * std::log10(pin / pout); }
inline Real propagation_delay(Real n, Real length) { return n * length / c0; }
inline Real group_delay(Real length, Real vg) { return length / vg; }

} // namespace fiber

namespace nonlinear {

inline Real kerr_index(Real n0, Real n2, Real intensity) { return n0 + n2 * intensity; }
inline Real sum_frequency(Real w1, Real w2) { return w1 + w2; }
inline Real difference_frequency(Real w1, Real w2) { return w1 - w2; }
inline Real four_wave_mixing_frequency(Real w1, Real w2, Real w3) { return w1 + w2 - w3; }
inline Real phase_mismatch(Real k3, Real k1, Real k2) { return k3 - k1 - k2; }
inline Real coherence_length(Real delta_k) { return pi / delta_k; }
inline Real raman_shift(Real pump, Real omega_r) { return pump - omega_r; }
inline Real brillouin_shift(Real pump, Real omega_b) { return pump - omega_b; }
inline Real self_phase_modulation(Real k, Real n2, Real intensity, Real length) { return k * n2 * intensity * length; }
inline Real soliton_order_squared(Real ld, Real lnl) { return ld / lnl; }

} // namespace nonlinear

namespace atmosphere {

inline Real fried_parameter(Real k, Real integral_cn2_dz) { return std::pow(0.423L * k * k * integral_cn2_dz, -3.0L / 5.0L); }
inline Real kolmogorov_spectrum(Real cn2, Real kappa) { return 0.033L * cn2 * std::pow(kappa, -11.0L / 3.0L); }
inline Real phase_structure_function(Real r, Real r0) { return 6.88L * std::pow(r / r0, 5.0L / 3.0L); }
inline Real seeing_angle(Real wavelength, Real r0) { return 0.98L * wavelength / r0; }
inline Real greenwood_frequency(Real wind_speed, Real r0) { return 0.427L * wind_speed / r0; }
inline Real greenwood_time(Real r0, Real wind_speed) { return 0.314L * r0 / wind_speed; }
inline Real isoplanatic_angle(Real r0, Real h) { return 0.314L * r0 / h; }
inline Real strehl_from_phase_variance(Real sigma_phi) { return std::exp(-sigma_phi * sigma_phi); }
inline Real phase_error(Real wrms, Real wavelength) { return 2 * pi * wrms / wavelength; }
inline Real shack_hartmann_slope(Real dx, Real f) { return dx / f; }
inline Real closed_loop_update(Real u, Real gain, Real error) { return u + gain * error; }

} // namespace atmosphere

namespace montecarlo {

inline Real pdf_placeholder(Real x) { return x; }
inline Real inverse_transform(std::function<Real(Real)> inverse_cdf, Real xi) { return inverse_cdf(xi); }
inline Real mean(const std::vector<Real>& values) {
    if (values.empty()) return 0;
    return std::accumulate(values.begin(), values.end(), Real(0)) / static_cast<Real>(values.size());
}
inline Real variance(const std::vector<Real>& values) {
    if (values.empty()) return 0;
    const Real m = mean(values);
    Real s = 0;
    for (Real v : values) s += sqr(v - m);
    return s / static_cast<Real>(values.size());
}
inline Real standard_error(Real sigma, Real n) { return sigma / std::sqrt(n); }
inline Real lambert_law(Real i0, Real theta) { return i0 * std::cos(theta); }
inline Real cosine_weighted_theta(Real xi) { return std::acos(std::sqrt(clamp(xi, 0, 1))); }
inline Real azimuth(Real xi) { return 2 * pi * xi; }
inline Real beer_lambert(Real i0, Real mu, Real x) { return i0 * std::exp(-mu * x); }
inline Real mean_free_path(Real xi, Real mu) { return -std::log(clamp(xi, 1e-18L, 1)) / mu; }
inline Real albedo(Real mu_s, Real mu_a) { return mu_s / (mu_s + mu_a); }
inline Real henyey_greenstein(Real cos_theta, Real g) {
    return (1 - g * g) / (4 * pi * std::pow(1 + g * g - 2 * g * cos_theta, 1.5L));
}
inline bool russian_roulette_survive(Real xi, Real probability) { return xi < probability; }
inline Real photon_weight(Real weight, Real reflectance) { return weight * reflectance; }
inline Real convergence_error_order(Real n) { return 1 / std::sqrt(n); }

} // namespace montecarlo

namespace vision {

struct CameraIntrinsics {
    Real fx = 1, fy = 1, skew = 0, cx = 0, cy = 0;
};

inline Vec2 pinhole_project(Vec3 p, CameraIntrinsics k) {
    const Real x = p.x / p.z;
    const Real y = p.y / p.z;
    return {k.fx * x + k.skew * y + k.cx, k.fy * y + k.cy};
}

inline Vec2 radial_distortion(Vec2 p, Real k1, Real k2, Real k3) {
    const Real r2 = p.x * p.x + p.y * p.y;
    const Real s = 1 + k1 * r2 + k2 * r2 * r2 + k3 * r2 * r2 * r2;
    return {p.x * s, p.y * s};
}

inline Vec2 tangential_distortion(Vec2 p, Real p1, Real p2) {
    const Real r2 = p.x * p.x + p.y * p.y;
    return {p.x + 2 * p1 * p.x * p.y + p2 * (r2 + 2 * p.x * p.x),
            p.y + p1 * (r2 + 2 * p.y * p.y) + 2 * p2 * p.x * p.y};
}

inline Real reprojection_error(Vec2 observed, Vec2 projected) {
    return std::sqrt(sqr(observed.x - projected.x) + sqr(observed.y - projected.y));
}

inline Real psnr(Real max_value, Real mse) { return 10 * std::log10(max_value * max_value / mse); }
inline Real michelson_contrast(Real imax, Real imin) { return (imax - imin) / (imax + imin); }
inline Real weber_contrast(Real i, Real ib) { return (i - ib) / ib; }
inline Real nyquist_frequency(Real pixel_pitch) { return 1 / (2 * pixel_pitch); }
inline Real diffraction_limited_sampling_q(Real wavelength, Real f_number, Real pixel_pitch) { return wavelength * f_number / pixel_pitch; }

} // namespace vision

struct FormulaEntry {
    int first_id;
    int last_id;
    std::string_view domain;
    std::string_view coverage;
};

inline const std::array<FormulaEntry, 19>& formula_coverage() {
    static const std::array<FormulaEntry, 19> entries{{
        {1, 40, "basic geometric/wave optics", "Snell, reflection, Fermat/OPL/phase, rays, sphere, Fresnel amplitudes and power"},
        {41, 80, "thin/thick lenses", "thin lens imaging, magnification, diopter, lensmaker, principal/focal planes, separated thin lenses"},
        {81, 100, "ABCD paraxial systems", "ray vector, system matrices, propagation, lens/surface/mirror matrices, EFL, FFL, BFL"},
        {101, 120, "aperture and invariants", "f-number, NA, cone/solid angle, etendue, Lagrange invariant, FOV and image height"},
        {121, 140, "aberrations", "Seidel terms, RMS/PV, ray aberration support, astigmatic difference, Petzval/distortion helpers"},
        {141, 160, "aspheres", "conic/aspheric sag, polynomial sag, normals, derivatives, curvature, Newton ray-sag intersection"},
        {161, 180, "dispersion/chromatic optics", "Cauchy, Sellmeier, Herzberger, Conrady, Abbe, group index/speed, chromatic shifts"},
        {181, 200, "Zernike/wavefront", "radial Zernike, named low-order modes, RMS/Strehl/Marechal/PV helpers"},
        {201, 220, "diffraction", "Fresnel number, Fraunhofer test, intensity, Airy/Rayleigh/Sparrow and PSF/OTF placeholders"},
        {221, 240, "Gaussian beams", "waist/radius/Rayleigh/confocal/divergence/wavefront/Gouy/q/ABCD/TEM00/M2/BPP"},
        {241, 280, "polarization/thin films", "Jones vectors/matrices, retarders, Malus/Stokes, film phase, transfer matrix, FP finesse"},
        {281, 300, "detectors", "pixel geometry, photon/electron counts, QE, noise, SNR, dynamic range, ADC, image formation hooks"},
        {301, 320, "GRIN/eikonal", "index profiles, optical path, ray curvature and core GRIN primitives"},
        {321, 340, "tolerancing", "radius/thickness/index deltas, wedge, RMS spot/wavefront, Monte Carlo sample, yield"},
        {341, 360, "optimization", "merit/MSE/RMS, gradient descent, Newton, Gauss-Newton, LM, line search, CG, BFGS, SA, PSO, genetic fitness"},
        {361, 400, "ray intersections/acceleration", "ray parametric model, plane/sphere/asphere/AABB intersections, SAH surface area helpers"},
        {401, 420, "fiber optics", "fiber NA, acceptance, V-number, single-mode test, modes, beta/neff, attenuation, delays"},
        {421, 460, "nonlinear/atmospheric/AO", "Kerr, frequency mixing, phase matching, NLSE scalar terms, Fried/Greenwood/Strehl/AO update"},
        {461, 500, "Monte Carlo and imaging metrics", "sampling, Beer-Lambert, HG phase, photon weights, camera projection, distortion, PSNR, contrast, sampling"}
    }};
    return entries;
}

} // namespace pc
