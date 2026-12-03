"""Floor geometry of a calibrated camera: approximate person-forklift distance, forklift motion, closing speed and TTC.

A camera's floor calibration is the optional "ground" block of its entry in the site file
(site_config.py), as web/tools/calibrate.html writes it:

    "cameras": {"CAM01": {"name": "Dock east", "zone": "Dock",
                          "ground": {"image_points": [[x, y], ...],        # pixels, 4 or more floor points
                                     "world_points": [[X, Y], ...],        # metres, same order
                                     "image_size": [1920, 1080],           # the frame the points were clicked on
                                     "homography": [[...], [...], [...]],  # image -> floor; fitted when left out
                                     "reprojection_rmse_m": 0.03,
                                     "forklift_depth_m": 2.0}}}

check_block() validates it; Calibration maps a box in the video's own pixels to the floor. The
person's floor point is the bottom-centre of the box (the feet). The forklift's footprint is the
floor segment under the box's bottom edge, which on a downward-looking camera is the part of the
vehicle nearest the camera, extruded away from the camera by forklift_depth_m. A box that touches
the bottom of the image has no visible floor contact and gives no distance. A person whose box ends
inside the forklift's box may stand behind the vehicle with the feet hidden: that distance is marked
uncertain (feet_maybe_hidden).

Tracker follows people and forklifts over the sampled frames (IoU, then box-centre distance), and
pair_kinematics() gives a pair's distance, the forklift's floor speed, its closing speed (its own
velocity toward the person, so a parked forklift never closes) and the time to contact. severity()
turns them into a ranking tier. None of it changes which candidates exist: the frozen detector and
pair rule (vision._pairs, compact_vision.group_candidates) are untouched, and these numbers only order
and group the morning list (incidents.py).

All of it is an estimate from boxes on one camera image, not a measurement: on synthetic footage with
the feet visible the typical error was about 0.25-0.3 m, and 1-2 m with hidden feet or far from the
calibrated area. Standard library only, like the server.
"""
from __future__ import annotations

import math

DEFAULT_FORKLIFT_DEPTH_M = 2.0  # depth of the footprint behind the visible bottom edge
BOTTOM_TOLERANCE_PX = 2.0  # a box this close to the bottom image edge has no visible floor contact
MIN_POINTS = 4
MATCH_TOLERANCE_M = 0.05  # a stored homography may map its own points this much worse than a fresh fit
TRACK = {"iou_min": 0.3, "centre_gate": 1.0, "max_age_s": 2.5}
SEVERITY = {"distance_m": 1.5, "ttc_s": 2.0, "min_closing_mps": 0.3}
SEVERITY_ORDER = {"high": 3, "medium": 2, "low": 1, "unknown": 0}


# Calibration

def solve(matrix: list, vector: list) -> list:
    """Gaussian elimination with partial pivoting; ValueError when the system is singular."""
    n = len(vector)
    rows = [list(map(float, matrix[i])) + [float(vector[i])] for i in range(n)]
    for col in range(n):
        pivot = max(range(col, n), key=lambda r: abs(rows[r][col]))
        if abs(rows[pivot][col]) < 1e-12:
            raise ValueError("the floor points do not fix a homography (three of them on one line?)")
        rows[col], rows[pivot] = rows[pivot], rows[col]
        for r in range(n):
            if r != col and rows[r][col]:
                factor = rows[r][col] / rows[col][col]
                rows[r] = [a - factor * b for a, b in zip(rows[r], rows[col])]
    return [rows[i][n] / rows[i][i] for i in range(n)]


def matmul(a: list, b: list) -> list:
    return [[sum(a[i][k] * b[k][j] for k in range(3)) for j in range(3)] for i in range(3)]


def normalizer(points: list) -> tuple[list, list]:
    """Hartley normalisation: centroid to the origin, mean distance sqrt(2); returns (T, T inverse)."""
    cx = sum(p[0] for p in points) / len(points)
    cy = sum(p[1] for p in points) / len(points)
    mean = sum(math.hypot(p[0] - cx, p[1] - cy) for p in points) / len(points) or 1.0
    s = math.sqrt(2) / mean
    return [[s, 0, -s * cx], [0, s, -s * cy], [0, 0, 1]], [[1 / s, 0, cx], [0, 1 / s, cy], [0, 0, 1]]


def apply(h: list, x: float, y: float) -> tuple[float, float, float]:
    return (h[0][0] * x + h[0][1] * y + h[0][2], h[1][0] * x + h[1][1] * y + h[1][2], h[2][0] * x + h[2][1] * y + h[2][2])


def fit_homography(image_points: list, world_points: list) -> list:
    """Image -> floor homography from 4 or more correspondences: least squares with H[2][2] = 1, on normalised points."""
    if len(image_points) < MIN_POINTS or len(image_points) != len(world_points):
        raise ValueError(f"need at least {MIN_POINTS} image points and as many floor points")
    ti, ti_inv = normalizer(image_points)
    tw, tw_inv = normalizer(world_points)
    rows, values = [], []
    for (x, y), (wx, wy) in zip(image_points, world_points):
        u, v, _ = apply(ti, x, y)
        X, Y, _ = apply(tw, wx, wy)
        rows.append([u, v, 1, 0, 0, 0, -u * X, -v * X]); values.append(X)
        rows.append([0, 0, 0, u, v, 1, -u * Y, -v * Y]); values.append(Y)
    normal = [[sum(r[i] * r[j] for r in rows) for j in range(8)] for i in range(8)]
    target = [sum(r[i] * v for r, v in zip(rows, values)) for i in range(8)]
    h = solve(normal, target) + [1.0]
    hn = [h[0:3], h[3:6], h[6:9]]
    full = matmul(tw_inv, matmul(hn, ti))
    if abs(full[2][2]) < 1e-15:
        raise ValueError("the fitted homography is degenerate")
    return [[v / full[2][2] for v in row] for row in full]


def project(h: list, x: float, y: float) -> tuple[float, float] | None:
    X, Y, w = apply(h, x, y)
    if abs(w) < 1e-12:
        return None
    point = (X / w, Y / w)
    return point if all(math.isfinite(v) for v in point) else None


def rmse(h: list, image_points: list, world_points: list) -> float:
    errors = []
    for (x, y), (wx, wy) in zip(image_points, world_points):
        p = project(h, x, y)
        errors.append(math.inf if p is None else (p[0] - wx) ** 2 + (p[1] - wy) ** 2)
    return math.sqrt(sum(errors) / len(errors))


def finite_pairs(value, name: str, where: str) -> list:
    if not isinstance(value, list) or not all(isinstance(p, (list, tuple)) and len(p) == 2 for p in value):
        raise ValueError(f"{where}: {name} must be a list of [x, y] pairs")
    pairs = []
    for p in value:
        try:
            pair = [float(p[0]), float(p[1])]
        except (TypeError, ValueError):
            raise ValueError(f"{where}: {name} holds a value that is not a number") from None
        if not all(math.isfinite(v) for v in pair):
            raise ValueError(f"{where}: {name} holds a value that is not a finite number")
        pairs.append(pair)
    return pairs


def check_block(block, where: str = "ground") -> dict:
    """A camera's "ground" block, checked and completed (homography fitted when missing, reprojection error recomputed).

    Raises ValueError naming what is wrong: fewer than 4 points, point lists of different lengths,
    values that are not finite numbers, a homography that is not a finite 3 x 3 matrix or does not
    map its own points onto their floor positions, or an image size or forklift depth out of range.
    """
    if not isinstance(block, dict):
        raise ValueError(f"{where} must be an object with image_points and world_points")
    image = finite_pairs(block.get("image_points"), "image_points", where)
    world = finite_pairs(block.get("world_points"), "world_points", where)
    if len(image) < MIN_POINTS:
        raise ValueError(f"{where}: at least {MIN_POINTS} floor points are needed, not {len(image)}")
    if len(image) != len(world):
        raise ValueError(f"{where}: image_points and world_points must list the same points ({len(image)} and {len(world)})")
    fitted = fit_homography(image, world)
    stored = block.get("homography")
    if stored is not None:
        if not (isinstance(stored, list) and len(stored) == 3 and all(isinstance(r, list) and len(r) == 3 for r in stored)):
            raise ValueError(f"{where}: homography must be a 3 x 3 matrix")
        try:
            stored = [[float(v) for v in row] for row in stored]
        except (TypeError, ValueError):
            raise ValueError(f"{where}: homography holds a value that is not a number") from None
        if not all(math.isfinite(v) for row in stored for v in row) or abs(stored[2][2]) < 1e-15:
            raise ValueError(f"{where}: homography must hold finite numbers with a non-zero last entry")
        stored = [[v / stored[2][2] for v in row] for row in stored]
        if rmse(stored, image, world) > rmse(fitted, image, world) + MATCH_TOLERANCE_M:
            raise ValueError(f"{where}: the homography does not map image_points onto world_points; fit it again")
    homography = stored or fitted
    size = block.get("image_size")
    if size is not None:
        try:
            size = [int(size[0]), int(size[1])]
        except (TypeError, ValueError, IndexError, KeyError):
            raise ValueError(f"{where}: image_size must be [width, height] in pixels") from None
        if min(size) <= 0:
            raise ValueError(f"{where}: image_size must be [width, height] in pixels")
    depth = block.get("forklift_depth_m", DEFAULT_FORKLIFT_DEPTH_M)
    try:
        depth = float(depth)
    except (TypeError, ValueError):
        raise ValueError(f"{where}: forklift_depth_m must be a number of metres") from None
    if not 0 < depth <= 10:
        raise ValueError(f"{where}: forklift_depth_m must be above 0 and at most 10 metres")
    signs = {apply(homography, x, y)[2] > 0 for x, y in image}
    if len(signs) != 1:
        raise ValueError(f"{where}: the floor points lie on both sides of the horizon; click points on the floor")
    return {"image_points": image, "world_points": world, "image_size": size, "homography": homography,
            "reprojection_rmse_m": round(rmse(homography, image, world), 4), "forklift_depth_m": depth}


class Calibration:
    """A checked ground block applied to one video: boxes in the video's pixels, floor points in metres.

    width and height are the video's; the block's points were clicked on a frame of image_size, so
    box coordinates are scaled to it first. A pixel on the far side of the horizon has no floor point.
    """

    def __init__(self, block: dict, width: float, height: float):
        self.block = block
        self.h = block["homography"]
        self.depth = float(block.get("forklift_depth_m") or DEFAULT_FORKLIFT_DEPTH_M)
        self.height = float(height)
        size = block.get("image_size")
        self.sx = size[0] / float(width) if size and width else 1.0
        self.sy = size[1] / float(height) if size and height else 1.0
        x, y = block["image_points"][0]
        self.sign = 1.0 if apply(self.h, x, y)[2] > 0 else -1.0

    def floor(self, x: float, y: float) -> tuple[float, float] | None:
        X, Y, w = apply(self.h, x * self.sx, y * self.sy)
        if w * self.sign <= 1e-12:
            return None
        point = (X / w, Y / w)
        return point if all(math.isfinite(v) for v in point) else None

    def touches_bottom(self, box) -> bool:
        return box[3] >= self.height - BOTTOM_TOLERANCE_PX

    def person_point(self, box):
        """The feet: the bottom-centre of the person box, or None when it touches the bottom of the image."""
        return None if self.touches_bottom(box) else self.floor((box[0] + box[2]) / 2, box[3])

    def forklift_point(self, box):
        """A floor point that moves with the forklift: the bottom-centre of its box."""
        return None if self.touches_bottom(box) else self.floor((box[0] + box[2]) / 2, box[3])

    def footprint(self, box):
        """The forklift's floor quadrilateral: the bottom edge extruded away from the camera by the depth; None if not visible."""
        if self.touches_bottom(box):
            return None
        x1, y1, x2, y2 = box[:4]
        lift = max(4.0, 0.05 * (y2 - y1))
        points = [self.floor(x1, y2), self.floor((x1 + x2) / 2, y2), self.floor(x2, y2), self.floor((x1 + x2) / 2, y2 - lift)]
        if any(p is None for p in points):
            return None
        a, c, b, up = points
        away = (up[0] - c[0], up[1] - c[1])
        norm = math.hypot(*away)
        if norm < 1e-9:
            return [a, b]
        u = (away[0] / norm * self.depth, away[1] / norm * self.depth)
        return [a, b, (b[0] + u[0], b[1] + u[1]), (a[0] + u[0], a[1] + u[1])]

    def distance(self, person_box, forklift_box) -> float | None:
        """Approximate floor distance (m) from the person's feet to the forklift's footprint; 0 inside it."""
        foot, shape = self.person_point(person_box), self.footprint(forklift_box)
        if foot is None or shape is None:
            return None
        return distance_to_polygon(foot, shape)


def segment_distance(p, a, b) -> float:
    ab = (b[0] - a[0], b[1] - a[1])
    length = ab[0] ** 2 + ab[1] ** 2
    t = 0.0 if length == 0 else max(0.0, min(1.0, ((p[0] - a[0]) * ab[0] + (p[1] - a[1]) * ab[1]) / length))
    return math.hypot(p[0] - (a[0] + t * ab[0]), p[1] - (a[1] + t * ab[1]))


def inside(p, polygon) -> bool:
    found = False
    for i in range(len(polygon)):
        a, b = polygon[i], polygon[(i + 1) % len(polygon)]
        if (a[1] > p[1]) != (b[1] > p[1]) and p[0] < a[0] + (p[1] - a[1]) * (b[0] - a[0]) / (b[1] - a[1]):
            found = not found
    return found


def distance_to_polygon(p, polygon) -> float:
    if len(polygon) == 2:
        return segment_distance(p, polygon[0], polygon[1])
    if inside(p, polygon):
        return 0.0
    return min(segment_distance(p, polygon[i], polygon[(i + 1) % len(polygon)]) for i in range(len(polygon)))


def feet_maybe_hidden(person_box, forklift_box) -> bool:
    """The person's box ends inside the forklift's: the person may be behind or on the vehicle, the feet hidden.

    Then the box bottom is not the feet. Racks, pallets and other people hide feet too, which boxes alone cannot tell.
    """
    p, k = person_box, forklift_box
    overlap = min(p[2], k[2]) - max(p[0], k[0])
    return p[3] < k[3] - 2 and p[3] > k[1] and overlap > 0.3 * (p[2] - p[0])


# Tracking over the sampled frames

def iou(a, b) -> float:
    z = max(0.0, min(a[2], b[2]) - max(a[0], b[0])) * max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - z
    return z / union if union > 0 else 0.0


def centre(box):
    return ((box[0] + box[2]) / 2, (box[1] + box[3]) / 2)


class Tracker:
    """Greedy per-class tracking: a detection joins the open track whose last box overlaps it most (IoU >= iou_min),
    else the nearest by box-centre distance in units of the track's box diagonal (<= centre_gate), else starts a track.
    A track not seen for max_age_s is closed. With a calibration each point also carries its floor point."""

    def __init__(self, calibration: Calibration | None = None, settings: dict | None = None):
        self.cfg = {**TRACK, **(settings or {})}
        self.calibration = calibration
        self.tracks, self.next_id = [], {"person": 1, "forklift": 1}

    def point(self, time_s: float, name: str, confidence: float, box) -> dict:
        floor = None
        if self.calibration is not None:
            floor = (self.calibration.person_point if name == "person" else self.calibration.forklift_point)(box)
        return {"t": time_s, "box": list(box), "conf": confidence, "floor": floor}

    def update(self, time_s: float, detections: list) -> list:
        """Assign one frame's detections [(class, confidence, box)] to tracks; returns [(track, detection index)]."""
        out = []
        for name in ("person", "forklift"):
            found = [(i, d) for i, d in enumerate(detections) if d[0] == name]
            live = [t for t in self.tracks if t["cls"] == name and time_s - t["pts"][-1]["t"] <= self.cfg["max_age_s"]]
            options = []
            for track in live:
                last = track["pts"][-1]["box"]
                diagonal = math.hypot(last[2] - last[0], last[3] - last[1]) or 1.0
                for i, d in found:
                    overlap = iou(last, d[2])
                    gap = math.dist(centre(last), centre(d[2])) / diagonal
                    if overlap >= self.cfg["iou_min"]:
                        options.append((0, -overlap, track["id"], i))
                    elif gap <= self.cfg["centre_gate"]:
                        options.append((1, gap, track["id"], i))
            options.sort()
            taken_tracks, taken = set(), set()
            by_id = {t["id"]: t for t in live}
            for _, _, track_id, i in options:
                if track_id in taken_tracks or i in taken:
                    continue
                taken_tracks.add(track_id); taken.add(i)
                by_id[track_id]["pts"].append(self.point(time_s, *detections[i]))
                out.append((by_id[track_id], i))
            for i, d in found:
                if i not in taken:
                    track = {"id": f"{name[0]}{self.next_id[name]}", "cls": name, "pts": [self.point(time_s, *d)]}
                    self.next_id[name] += 1
                    self.tracks.append(track)
                    out.append((track, i))
        return out


def slope(samples: list) -> float | None:
    """Least-squares slope of [(t, value)]; None with fewer than two times."""
    if len(samples) < 2:
        return None
    mean_t = sum(t for t, _ in samples) / len(samples)
    mean_v = sum(v for _, v in samples) / len(samples)
    den = sum((t - mean_t) ** 2 for t, _ in samples)
    return None if den <= 0 else sum((t - mean_t) * (v - mean_v) for t, v in samples) / den


def velocity(track: dict, time_s: float, window_s: float):
    """Floor velocity (m/s, x and y) from a least-squares fit over [time_s - window_s, time_s]; None with < 2 points."""
    points = [p for p in track["pts"] if time_s - window_s - 1e-6 <= p["t"] <= time_s + 1e-6 and p["floor"] is not None]
    vx = slope([(p["t"], p["floor"][0]) for p in points])
    vy = slope([(p["t"], p["floor"][1]) for p in points])
    return None if vx is None or vy is None else (vx, vy)


def displacement(track: dict, start_s: float, end_s: float, metric: bool):
    """How far a forklift moved in [start_s, end_s]: (metres on the floor, "m") or, uncalibrated, (box widths, "box_widths")."""
    points = [p for p in track["pts"] if start_s - 1e-6 <= p["t"] <= end_s + 1e-6]
    if len(points) < 2:
        return None
    if metric and all(p["floor"] is not None for p in points):
        a = points[0]["floor"]
        return max(math.dist(p["floor"], a) for p in points), "m"
    a = centre(points[0]["box"])
    width = max(1.0, points[0]["box"][2] - points[0]["box"][0])
    return max(math.dist(centre(p["box"]), a) for p in points) / width, "box_widths"


def at_time(track: dict, time_s: float):
    return next((p for p in reversed(track["pts"]) if abs(p["t"] - time_s) < 1e-6), None)


def pair_kinematics(person: dict, forklift: dict, time_s: float, calibration: Calibration, window_s: float) -> dict | None:
    """Distance now, whether the feet may be hidden, the forklift's floor speed, its closing speed toward the person and TTC.

    Closing speed is the forklift's own floor velocity projected on the direction from the forklift to
    the person, so a parked forklift has none even when someone walks up to it. TTC is distance over
    closing speed, given while the forklift closes at more than 0.05 m/s (severity() uses it from 0.3 m/s).
    """
    p, f = at_time(person, time_s), at_time(forklift, time_s)
    if p is None or f is None:
        return None
    distance = calibration.distance(p["box"], f["box"])
    v = velocity(forklift, time_s, window_s)
    speed = math.hypot(*v) if v is not None else None
    closing = ttc = None
    if distance is not None and v is not None and p["floor"] is not None and f["floor"] is not None:
        to_person = (p["floor"][0] - f["floor"][0], p["floor"][1] - f["floor"][1])
        norm = math.hypot(*to_person)
        if norm > 1e-6:
            closing = (v[0] * to_person[0] + v[1] * to_person[1]) / norm
            if closing > 0.05:
                ttc = distance / closing
    return {"distance_m": distance, "feet_maybe_hidden": feet_maybe_hidden(p["box"], f["box"]),
            "forklift_speed_mps": speed, "closing_mps": closing, "ttc_s": ttc}


def severity(distance_m, ttc_s, closing_mps, forklift_moving, rule: dict | None = None) -> str:
    """The ranking tier of a candidate; it orders the morning list and never removes a candidate.

    high     closer than distance_m while the forklift moves, or TTC below ttc_s while it closes at min_closing_mps or more
    medium   closer than twice distance_m, or the forklift moves toward the person
    low      everything else, such as a parked forklift with someone walking past
    unknown  no distance: the camera has no floor calibration, or the floor contact is not visible
    """
    r = {**SEVERITY, **(rule or {})}
    if distance_m is None:
        return "unknown"
    closing = closing_mps is not None and closing_mps >= r["min_closing_mps"]
    if (distance_m < r["distance_m"] and forklift_moving) or (closing and ttc_s is not None and ttc_s < r["ttc_s"]):
        return "high"
    if distance_m < 2 * r["distance_m"] or (closing and forklift_moving):
        return "medium"
    return "low"
