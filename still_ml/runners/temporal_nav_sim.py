"""Controlled synthetic non-Markovian crossing-intersection & occlusion benchmark.

Designed specifically to BREAK single-frame Markovian shortcuts:
  - Robot approaches/navigates a 4-way intersection flanked by opaque corner walls.
  - Fast dynamic obstacles cross behind those walls (complete occlusion for 0.4-1.0 s)
    and burst LiDAR sector dropouts blind 25-40% of rays for 3-5 consecutive frames.
  - Risk targets label whether a crossing obstacle enters sector s within [0.5s, 1.0s, 1.5s].
  - Strictly causal 40-dim raw ego-observable input (36 raw LiDAR sectors + v, w, sin, cos).
    Clearly labeled as a synthetic temporal-stress benchmark separate from Gazebo Env A-C.
"""

from __future__ import annotations

import math
import numpy as np


def _ray_circle_dist(ox: float, oy: float, dx: np.ndarray, dy: np.ndarray, cx: float, cy: float, r: float, r_max: float) -> np.ndarray:
    fx, fy = ox - cx, oy - cy
    b = 2.0 * (fx * dx + fy * dy)
    c = fx * fx + fy * fy - r * r
    disc = b * b - 4.0 * c
    out = np.full(dx.shape, r_max, dtype=np.float32)
    hit = disc >= 0.0
    if np.any(hit):
        sd = np.sqrt(disc[hit])
        t = (-b[hit] - sd) * 0.5
        valid = t >= 0.0
        vals = out[hit]
        vals[valid] = np.minimum(vals[valid], np.clip(t[valid], 0.0, r_max))
        out[hit] = vals
    return out


def _ray_aabb_dist(ox: float, oy: float, dx: np.ndarray, dy: np.ndarray, x0: float, y0: float, x1: float, y1: float, r_max: float) -> np.ndarray:
    inv_x = np.where(np.abs(dx) > 1e-8, 1.0 / np.where(np.abs(dx) > 1e-8, dx, 1.0), 1e9)
    inv_y = np.where(np.abs(dy) > 1e-8, 1.0 / np.where(np.abs(dy) > 1e-8, dy, 1.0), 1e9)
    tx1 = (x0 - ox) * inv_x
    tx2 = (x1 - ox) * inv_x
    ty1 = (y0 - oy) * inv_y
    ty2 = (y1 - oy) * inv_y
    tmin = np.maximum(np.minimum(tx1, tx2), np.minimum(ty1, ty2))
    tmax = np.minimum(np.maximum(tx1, tx2), np.maximum(ty1, ty2))
    hit = (tmax >= 0.0) & (tmin <= tmax) & (tmin >= 0.0)
    return np.where(hit, np.clip(tmin, 0.0, r_max), r_max).astype(np.float32)


def generate_occluded_splits(seed: int = 0) -> dict[str, dict]:
    """Generate X1 (slow occluded crossing), X2 (fast bidirectional), X3 (fast + burst dropouts)."""
    rng = np.random.default_rng(seed)
    n_sec = 36
    n_out = 12
    r_min, r_max = 0.16, 6.0
    dt = 0.1
    horizons = (5, 10, 15)  # 0.5 s, 1.0 s, 1.5 s
    max_h = max(horizons)

    # Corner occluding walls around central intersection [-0.9, 0.9]^2
    walls = [
        (-2.6,  1.0, -0.9,  2.6),
        ( 0.9,  1.0,  2.6,  2.6),
        (-2.6, -2.6, -0.9, -1.0),
        ( 0.9, -2.6,  2.6, -1.0),
    ]
    local_angles = np.linspace(-math.pi, math.pi, n_sec, endpoint=False, dtype=np.float32)
    out_bins = np.array_split(np.arange(n_sec), n_out)

    configs = {
        "X1": dict(n_eps=22, ep_len=85, n_movers=3, speed_rng=(0.90, 1.30), dropout_prob=0.05, burst_len=3, noise=0.02),
        "X2": dict(n_eps=22, ep_len=85, n_movers=4, speed_rng=(1.25, 1.85), dropout_prob=0.12, burst_len=4, noise=0.04),
        "X3": dict(n_eps=22, ep_len=85, n_movers=5, speed_rng=(1.60, 2.30), dropout_prob=0.22, burst_len=5, noise=0.07),
    }

    splits = {}
    for env, cfg in configs.items():
        all_x, all_y, all_ep = [], [], []
        train_cut = int(cfg["n_eps"] * 0.72)
        tr_x, tr_y, tr_ep, ev_x, ev_y, ev_ep = [], [], [], [], [], []
        tr_off = 0
        ev_off = 0

        for ei in range(cfg["n_eps"]):
            T = cfg["ep_len"]
            # Robot cruises toward/through the intersection with slight heading variation
            rx = float(rng.uniform(-0.35, 0.35))
            ry = float(rng.uniform(-3.6, -2.6))
            gy = 3.2
            gx = float(rng.uniform(-0.4, 0.4))
            rv = float(rng.uniform(0.32, 0.55))
            ryaw = math.pi / 2.0 + float(rng.uniform(-0.12, 0.12))

            # Crossing obstacles moving along horizontal corridors occluded by the 4 walls
            movers = []
            for _ in range(cfg["n_movers"]):
                side = int(rng.choice([-1, 1]))
                mx = side * float(rng.uniform(1.8, 3.8))
                my = float(rng.uniform(-0.75, 0.75))
                ms = -side * float(rng.uniform(*cfg["speed_rng"]))
                mr = float(rng.uniform(0.24, 0.34))
                movers.append([mx, my, ms, mr])

            xs = np.zeros((T, 40), dtype=np.float32)
            # Track true future robot/mover proximity (unoccluded oracle ONLY for target label!)
            robot_xy = np.zeros((T, 2), dtype=np.float32)
            mover_hist = np.zeros((T, len(movers), 3), dtype=np.float32)
            robot_yaw = np.zeros(T, dtype=np.float32)

            drop_left = 0
            drop_mask = np.zeros(n_sec, dtype=bool)

            for t in range(T):
                # Advance kinematics
                ang_g = math.atan2(gy - ry, gx - rx) - ryaw
                rw = float(np.clip(0.8 * math.sin(ang_g), -0.6, 0.6))
                ryaw += rw * dt
                rx += rv * math.cos(ryaw) * dt
                ry += rv * math.sin(ryaw) * dt
                robot_xy[t] = (rx, ry)
                robot_yaw[t] = ryaw

                for mv in movers:
                    mv[0] += mv[2] * dt
                    if abs(mv[0]) > 4.2:
                        mv[2] = -mv[2]
                        mv[0] = math.copysign(4.15, mv[0])
                mover_hist[t] = [(m[0], m[1], m[3]) for m in movers]

                # 2D raycast with wall occlusion!
                world_ang = local_angles + ryaw
                dx = np.cos(world_ang)
                dy = np.sin(world_ang)
                ranges = np.full(n_sec, r_max, dtype=np.float32)
                for (x0, y0, x1, y1) in walls:
                    ranges = np.minimum(ranges, _ray_aabb_dist(rx, ry, dx, dy, x0, y0, x1, y1, r_max))
                for (mx, my, _, mr) in movers:
                    ranges = np.minimum(ranges, _ray_circle_dist(rx, ry, dx, dy, mx, my, mr, r_max))

                # Sensor noise + burst multi-frame sector dropouts
                ranges = np.clip(ranges + rng.normal(0.0, cfg["noise"], size=n_sec).astype(np.float32), r_min, r_max)
                if drop_left > 0:
                    ranges[drop_mask] = r_max
                    drop_left -= 1
                elif rng.random() < cfg["dropout_prob"]:
                    width = int(rng.integers(6, 13))
                    start = int(rng.integers(0, n_sec))
                    drop_mask = np.zeros(n_sec, dtype=bool)
                    for k in range(width):
                        drop_mask[(start + k) % n_sec] = True
                    ranges[drop_mask] = r_max
                    drop_left = cfg["burst_len"] - 1

                prox = 1.0 - np.clip((ranges - r_min) / (r_max - r_min), 0.0, 1.0)
                xs[t, :n_sec] = prox
                xs[t, n_sec:] = [rv / 0.70, rw / 2.80, math.sin(ang_g), math.cos(ang_g)]

            # Construct strictly future crossing-hazard risk labels [T - max_h, 36]
            n_lbl = T - max_h
            ys = np.zeros((n_lbl, n_out * len(horizons)), dtype=np.float32)
            for t in range(n_lbl):
                rx0, ry0 = robot_xy[t]
                yaw0 = robot_yaw[t]
                for hi, h in enumerate(horizons):
                    for ft in range(t + 1, t + h + 1):
                        fx, fy = robot_xy[ft]
                        for (mx, my, mr) in mover_hist[ft]:
                            dist = math.hypot(mx - fx, my - fy) - mr
                            if dist < 0.80:
                                rel_a = math.atan2(my - ry0, mx - rx0) - yaw0
                                rel_a = (rel_a + math.pi) % (2.0 * math.pi) - math.pi
                                idx_s = int(np.clip(((rel_a + math.pi) / (2.0 * math.pi)) * n_sec, 0, n_sec - 1))
                                sec_out = idx_s // (n_sec // n_out)
                                ys[t, hi * n_out + sec_out] = 1.0

            if ei < train_cut:
                tr_x.append(xs[:n_lbl]); tr_y.append(ys); tr_ep.append(tr_off); tr_off += n_lbl
            else:
                ev_x.append(xs[:n_lbl]); ev_y.append(ys); ev_ep.append(ev_off); ev_off += n_lbl

        splits[env] = {
            "x_train": np.concatenate(tr_x, axis=0),
            "y_train": np.concatenate(tr_y, axis=0),
            "ep_train": np.asarray(tr_ep, dtype=np.int64),
            "x_eval": np.concatenate(ev_x, axis=0),
            "y_eval": np.concatenate(ev_y, axis=0),
            "ep_eval": np.asarray(ev_ep, dtype=np.int64),
        }
    return splits
