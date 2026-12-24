"""Independent meridional reference using analytic intersections and angle Snell.

No production geometry, normal, intersection or refraction helper is imported.
Coordinates are (height, optical-axis position), in mm.
"""
import math
import numpy as np


def trace_lens(height, radius1, radius2, thickness, n_lens, n_medium, parabolic_front=False):
    point = np.array([height, -50.], dtype=float)
    direction = np.array([0., 1.])
    for index, (radius, vertex, n1, n2) in enumerate([
        (radius1, -thickness / 2, n_medium, n_lens),
        (radius2, thickness / 2, n_lens, n_medium),
    ]):
        if math.isinf(radius):
            distance = (vertex - point[1]) / direction[1]
            point = point + distance * direction
            normal = np.array([0., -1.])
        elif parabolic_front and index == 0:
            a = direction[0] ** 2 / (2 * radius)
            b = point[0] * direction[0] / radius - direction[1]
            c = point[0] ** 2 / (2 * radius) + vertex - point[1]
            roots = [-c / b] if abs(a) < 1e-20 else np.roots([a, b, c])
            distance = min(float(t.real) for t in roots if abs(t.imag) < 1e-10 and t.real > 1e-9)
            point = point + distance * direction
            normal = np.array([point[0] / radius, -1.])
        else:
            center = np.array([0., vertex + radius])
            offset = point - center
            b = 2 * np.dot(offset, direction)
            c = np.dot(offset, offset) - radius ** 2
            root = math.sqrt(b * b - 4 * c)
            candidates = []
            for distance in [(-b - root) / 2, (-b + root) / 2]:
                hit = point + distance * direction
                if distance > 1e-9 and (hit[1] - center[1]) * radius <= 0:
                    candidates.append((distance, hit))
            _, point = min(candidates, key=lambda item: item[0])
            normal = point - center
        normal /= np.linalg.norm(normal)
        if np.dot(normal, direction) > 0:
            normal = -normal
        forward_normal = -normal
        normal_angle = math.atan2(forward_normal[0], forward_normal[1])
        incident_angle = math.atan2(direction[0], direction[1]) - normal_angle
        incident_angle = math.atan2(math.sin(incident_angle), math.cos(incident_angle))
        transmitted_angle = normal_angle + math.asin(n1 / n2 * math.sin(incident_angle))
        direction = np.array([math.sin(transmitted_angle), math.cos(transmitted_angle)])
    return point, direction


def spot_statistics(heights, radius1, radius2, thickness, n_lens, n_medium, screen_z, parabolic_front=False):
    exit_points, directions = zip(*[trace_lens(h, radius1, radius2, thickness, n_lens, n_medium, parabolic_front) for h in heights])
    exit_points, directions = np.array(exit_points), np.array(directions)
    slopes = directions[:, 0] / directions[:, 1]
    intercepts = exit_points[:, 0] - slopes * exit_points[:, 1]
    centered_slope = slopes - np.mean(slopes)
    centered_intercept = intercepts - np.mean(intercepts)
    focus_z = -np.dot(centered_slope, centered_intercept) / np.dot(centered_slope, centered_slope)
    hits = slopes * screen_z + intercepts
    radii = np.abs(hits - np.mean(hits))
    sorted_radii = np.concatenate([[0.], np.sort(radii)])
    cumulative = np.concatenate([[0.], np.arange(1, len(radii) + 1) / len(radii)])
    return {'focus_z_mm': float(focus_z), 'rms_mm': float(np.sqrt(np.mean(radii ** 2))),
            'EE80_mm': float(np.interp(.8, cumulative, sorted_radii)),
            'EE90_mm': float(np.interp(.9, cumulative, sorted_radii)),
            'exit_points': exit_points, 'directions': directions}
