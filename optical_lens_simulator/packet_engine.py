"""Time-stepped propagation on the same sag surfaces used by the lens mesh."""

import numpy as np

C_MM_PS = 0.299792458
ENGINE_VERSION = "time-stepped-packets-v2"


def surface_height(lens, surface, points):
    radius = np.hypot(points[:, 0], points[:, 1])
    profiles = lens._surface_profiles(radius)
    height = profiles[surface - 1].copy()
    height[radius > lens.properties.diameter_mm / 2 + 1e-9] = np.nan
    return height


def surface_normals(lens, surface, points):
    if hasattr(lens, 'surface_normals'):
        return lens.surface_normals(surface, points)
    epsilon = max(1e-3, lens.properties.diameter_mm * 1e-4)
    slopes = []
    for axis in (0, 1):
        plus, minus = points.copy(), points.copy()
        plus[:, axis] += epsilon
        minus[:, axis] -= epsilon
        derivative = (surface_height(lens, surface, plus) - surface_height(lens, surface, minus)) / (2 * epsilon)
        slopes.append(np.where(np.isfinite(derivative), derivative, 0.0))
    normals = np.column_stack([-slopes[0], -slopes[1], np.ones(len(points))])
    if surface == 1:
        normals *= -1
    return normals / np.linalg.norm(normals, axis=1, keepdims=True)


def refract(directions, normals, n1, n2):
    """Vector Snell law with normals facing the incident direction."""
    directions = np.asarray(directions, dtype=float).copy()
    normals = np.asarray(normals, dtype=float).copy()
    directions /= np.linalg.norm(directions, axis=1, keepdims=True)
    normals /= np.linalg.norm(normals, axis=1, keepdims=True)
    cosine = -np.sum(normals * directions, axis=1)
    normals[cosine < 0] *= -1
    cosine = np.abs(cosine)
    ratio = n1 / n2
    discriminant = 1 - ratio ** 2 * (1 - cosine ** 2)
    valid = discriminant >= 0
    output = directions.copy()
    output[valid] = ratio * directions[valid] + (ratio * cosine[valid] - np.sqrt(discriminant[valid]))[:, None] * normals[valid]
    output /= np.linalg.norm(output, axis=1, keepdims=True)
    return output, valid


def reflect(directions, normals):
    return directions - 2 * np.sum(directions * normals, axis=1)[:, None] * normals


def _march_to_surface(lens, surface, origins, directions, start_times, n, dt_ps):
    """Advance packets on a global time grid, resolving a surface within its step."""
    count = len(origins)
    points = origins.copy()
    times = start_times.copy()
    hits = np.zeros(count, dtype=bool)
    active = directions[:, 2] > 1e-10
    aperture = lens.properties.diameter_mm / 2
    radial = np.linspace(0, aperture, 513)
    height_max = float(np.max(lens._surface_profiles(radial)[surface - 1]))
    stop_z = height_max + max(1., lens.properties.center_thickness_mm)
    active &= origins[:, 2] <= stop_z
    speed = C_MM_PS / n
    # A cylinder clips every step so a ray cannot skip across the clear aperture.
    for _ in range(20000):
        indices = np.flatnonzero(active)
        if not len(indices):
            break
        p, d = points[indices], directions[indices]
        phase = np.remainder(times[indices], dt_ps)
        duration = dt_ps - phase
        duration[duration < dt_ps * 1e-9] = dt_ps
        distance = speed * duration
        lower, upper = np.zeros(len(indices)), distance.copy()
        a = np.sum(d[:, :2] ** 2, axis=1)
        b = 2 * np.sum(p[:, :2] * d[:, :2], axis=1)
        c = np.sum(p[:, :2] ** 2, axis=1) - aperture ** 2
        slanted = a > 1e-20
        discriminant = b ** 2 - 4 * a * c
        root = np.sqrt(np.maximum(discriminant, 0))
        lower[slanted] = np.maximum(0, (-b[slanted] - root[slanted]) / (2 * a[slanted]))
        upper[slanted] = np.minimum(distance[slanted], (-b[slanted] + root[slanted]) / (2 * a[slanted]))
        in_aperture = np.where(slanted, discriminant >= 0, c <= 1e-9) & (lower <= upper)
        start = p + d * lower[:, None]
        end = p + d * upper[:, None]
        f_start = start[:, 2] - surface_height(lens, surface, start)
        f_end = end[:, 2] - surface_height(lens, surface, end)
        crossing = in_aperture & np.isfinite(f_start) & np.isfinite(f_end) & (f_start * f_end <= 0)
        local = np.flatnonzero(crossing)
        if len(local):
            lo, hi = lower[local].copy(), upper[local].copy()
            initial = f_start[local].copy()
            for _ in range(40):
                mid = (lo + hi) / 2
                candidate = p[local] + d[local] * mid[:, None]
                value = candidate[:, 2] - surface_height(lens, surface, candidate)
                left = initial * value <= 0
                hi[left] = mid[left]
                lo[~left] = mid[~left]
                initial[~left] = value[~left]
            travel = (lo + hi) / 2
            found = indices[local]
            points[found] = p[local] + d[local] * travel[:, None]
            times[found] += travel / speed
            hits[found] = True
            active[found] = False
        continuing = indices[~crossing]
        points[continuing] += directions[continuing] * distance[~crossing, None]
        times[continuing] += duration[~crossing]
        active[continuing] &= points[continuing, 2] <= stop_z
    if np.any(active):
        raise ValueError("Packet step budget exceeded. Increase packet_step_mm for this design.")
    return points, times, hits


def trace_packets(lens, origins, directions, n_medium, n_lens, vacuum_step_mm=1.):
    """Return one entry and exit event per packet, plus explicit validity masks."""
    if not np.isfinite(vacuum_step_mm) or vacuum_step_mm <= 0:
        raise ValueError("packet_step_mm must be finite and positive")
    origins = np.asarray(origins, dtype=float).reshape(-1, 3)
    directions = np.asarray(directions, dtype=float).reshape(-1, 3).copy()
    directions /= np.linalg.norm(directions, axis=1, keepdims=True)
    dt_ps = vacuum_step_mm / C_MM_PS
    count = len(origins)
    entry, entry_t, entry_hit = _march_to_surface(lens, 1, origins, directions, np.zeros(count), n_medium, dt_ps)
    entry_normals = np.zeros_like(entry)
    entry_normals[entry_hit] = surface_normals(lens, 1, entry[entry_hit])
    inside = directions.copy()
    entry_pass = np.zeros(count, dtype=bool)
    inside[entry_hit], entry_pass[entry_hit] = refract(directions[entry_hit], entry_normals[entry_hit], n_medium, n_lens)
    entered = entry_hit & entry_pass
    exit_points, exit_times = entry.copy(), entry_t.copy()
    exit_hit = np.zeros(count, dtype=bool)
    if np.any(entered):
        exit_points[entered], exit_times[entered], exit_hit[entered] = _march_to_surface(lens, 2, entry[entered], inside[entered], entry_t[entered], n_lens, dt_ps)
    exit_normals = np.zeros_like(entry)
    exit_normals[exit_hit] = surface_normals(lens, 2, exit_points[exit_hit])
    outgoing = inside.copy()
    exit_pass = np.zeros(count, dtype=bool)
    outgoing[exit_hit], exit_pass[exit_hit] = refract(inside[exit_hit], exit_normals[exit_hit], n_lens, n_medium)
    return dict(origins=origins, incident_directions=directions, entry=entry, exit=exit_points,
                entry_t_ps=entry_t, exit_t_ps=exit_times, inside_directions=inside,
                outgoing_directions=outgoing, entry_normals=entry_normals, exit_normals=exit_normals,
                entry_hit=entry_hit, entered=entered, exit_hit=exit_hit,
                valid=exit_hit & exit_pass, tir_entry=entry_hit & ~entry_pass,
                tir_exit=exit_hit & ~exit_pass, dt_ps=dt_ps)


def sample_packet(trace, index, screen_z, n_medium, n_lens):
    """Store regular time samples and the two physical interface events for one packet."""
    if not trace['valid'][index]:
        raise ValueError("Selected packet does not leave the lens")
    direction = trace['outgoing_directions'][index]
    distance = (screen_z - trace['exit'][index, 2]) / direction[2]
    if distance <= 0:
        raise ValueError("Screen lies behind the selected outgoing packet")
    end = trace['exit'][index] + direction * distance
    end_t = trace['exit_t_ps'][index] + distance * n_medium / C_MM_PS
    events = [
        (0., trace['origins'][index], trace['incident_directions'][index], n_medium, 'başlangıç'),
        (trace['entry_t_ps'][index], trace['entry'][index], trace['inside_directions'][index], n_lens, 'giriş'),
        (trace['exit_t_ps'][index], trace['exit'][index], direction, n_medium, 'çıkış'),
        (end_t, end, direction, n_medium, 'ekran'),
    ]
    rows = []
    event_times = np.array([item[0] for item in events])
    regular_times = np.arange(0, end_t, trace['dt_ps'])
    times = np.sort(np.concatenate([regular_times, event_times]))
    for time_ps in times:
        if rows and time_ps - rows[-1]['t_ps'] < 1e-9:
            continue
        event_index = min(np.searchsorted(event_times, time_ps + 1e-10, side='right') - 1, 3)
        start_t, point, vector, n, label = events[event_index]
        position = point + vector * C_MM_PS / n * (time_ps - start_t)
        is_event = abs(time_ps - start_t) < 1e-9
        rows.append(dict(p=position.tolist(), direction=vector.tolist(), t_ps=float(time_ps), n=float(n), event=label if is_event else 'adım'))
    return rows
