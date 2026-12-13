"""
Turns designs into a sequence of stitch points for the punch needle.

A pattern is made from strokes (continuous lines) the needle follows. These will be stored as an
(N, 2) numpy array of x, y points (in m) that sit rel to the fabric frame (center of the fabric /
at the midpoint of the mounts april tags). Every source, including generated shapes, CV lines, fill
mask, and generated drawings, becomes clean and ordered strokes.
"""

import heapq

import cv2
import numpy as np


def as_stroke(points, tolerance=1e-6):
    """
    Convert pts to a clean stroke array.

    Drop rows that contain NaN or infinite values, as well as pts that repeat the prev pt (any pt
    closer than the tol). That way every segment between consecutive pts has a length.

    :param points: sequence of (x, y) pts in meters
    :param tolerance: dist in meters below which two points count as the same pt
    :return: (N, 2) float array (could have less pts then the inputted array)
    """
    stroke = np.asarray(points, dtype=float)
    if stroke.size == 0:
        return np.empty((0, 2))
    if stroke.ndim != 2 or stroke.shape[1] != 2:
        raise ValueError(f'Expected (x, y) pts, got an array of shape {stroke.shape}')

    # Only keep the rows where both x and y are real #'s
    stroke = stroke[np.all(np.isfinite(stroke), axis=1)]
    if len(stroke) < 2:
        return stroke

    # Dist from each pt to the next + rm pts that dont move
    steps = np.linalg.norm(np.diff(stroke, axis=0), axis=1)
    # Keep exactly N points long
    keep = np.concatenate(([True], steps > tolerance))
    return stroke[keep]


def stroke_length(stroke):
    """
    Return the length of a stroke, measured along its pts.

    :param stroke: (N, 2) array from as_stroke
    :return: total length in meters, 0.0 if less than two pts
    """
    if len(stroke) < 2:
        return 0.0
    # length of each step vector
    return float(np.sum(np.linalg.norm(np.diff(stroke, axis=0), axis=1)))


# BEGIN CITATION [2a]
def corner_indices(stroke, corner_angle_deg=30.0):
    """
    Find pts where a stroke turns sharply.

    The turn at a pt is the angle between the arriving and leaving segments (0 deg
    if straight).

    :param stroke: (N, 2) array from as_stroke
    :param corner_angle_deg: turns larger than this will count as corners
    :return: sorted array of indices of corner points (never the first or last point)
    """
    if len(stroke) < 3:
        return np.array([], dtype=int)
    steps = np.diff(stroke, axis=0)
    # Dir of each step as an angle, then .diff to get the turn at each point
    headings = np.arctan2(steps[:, 1], steps[:, 0])
    turns = np.diff(headings)
    # Wrap each turn into [-pi, pi), that way a turn of 350 degs reads as -10 degs
    turns = (turns + np.pi) % (2 * np.pi) - np.pi
    # turns[i] happens at point i + 1 (between step i and step i + 1).
    return np.nonzero(np.abs(turns) > np.radians(corner_angle_deg))[0] + 1


def resample(stroke, spacing, corner_angle_deg=30.0, closed=False):
    """
    Place stitch points along a stroke, no further apart than spacing.

    Sharp corners are kept as stitch pts, that way shapes keep their tips. Btwn
    corners the stitches are spread evenly, and the # of gaps is rounded up, so
    no gap is longer than spacing.

    :param stroke: (N, 2) array from as_stroke (no repeated pts)
    :param spacing: largest allowed dist between stitches, in m
    :param corner_angle_deg: turns larger than this kept as stitch pts (can be round)
    :param closed: True if stroke is a loop, avoids restitching of first/last stitch
    :return: (M, 2) array that starts at the first pt and ends at the last
    :raises ValueError: if spacing is not positive
    """
    if spacing <= 0:
        raise ValueError(f'spacing must be positive, got {spacing}')
    if len(stroke) < 2:
        return stroke.copy()

    # A loop also needs a closing segment, from last point back to the first
    if closed and np.linalg.norm(stroke[-1] - stroke[0]) > 1e-6:
        stroke = np.vstack((stroke, stroke[:1]))

    # Split the stroke at its corners -> then resample each piece again
    breaks = np.concatenate(([0], corner_indices(stroke, corner_angle_deg), [len(stroke) - 1]))

    # One section of the stroke between two corners (we cut at corners) = piece
    pieces = [stroke[:1]]
    for start, end in zip(breaks[:-1], breaks[1:]):
        stop = end + 1
        piece = _resample_piece(stroke[start:stop], spacing)
        # skip the first point (it ends the previous piece)
        pieces.append(piece[1:])
    points = np.vstack(pieces)
    # For a loop the last pt lands back at the first pt, dont re-punch
    return points[:-1] if closed else points


def _resample_piece(piece, spacing):
    """
    Spread points evenly along a piece of stroke that has no corners (one piece).

    :param piece: (K, 2) array, K >= 2, with no repeated pts
    :param spacing: largest allowed distance btwn pts, in m
    :return: pts from the piece's first pt to its last
    """
    # Dist along the piece at each of its pts
    distance = np.concatenate(([0.0], np.cumsum(np.linalg.norm(np.diff(piece, axis=0), axis=1))))
    # Round up, so gaps are never longer than spacing. The tiny 1e-9 keeps an exact fit
    count = max(1, int(np.ceil(distance[-1] / spacing - 1e-9)))
    targets = np.linspace(0.0, distance[-1], count + 1)
    x = np.interp(targets, distance, piece[:, 0])
    y = np.interp(targets, distance, piece[:, 1])
    return np.column_stack((x, y))


# END CITATION [2a]


def travel_directions(points):
    """
    Return the heading the needle should face for each stitch pt.

    The needle reaches stitch pt i by sliding over from pt i - 1, and its open side
    must lead that slide. So the heading for pt i is the dir from pt i - 1 to pt i.
    The robot turns the needle to this heading after lifting out of hole i - 1, slides
    to point i, then punches. Note that The first pt has no point before it, so it uses
    the dir toward the second pt.

    :param points: (M, 2) array of stitch pt, M >= 2, no repeated pts
    :return: (M,) array, entry i is the angle of the slide that ends at
        point i (entry 0: the slide that starts at point 0), in radians from
        +x toward +y, in [-pi, pi]
    :raises ValueError: if there are fewer than two pts
    """
    if len(points) < 2:
        raise ValueError('Need at least two points to know the dir of travel')
    steps = np.diff(points, axis=0)
    headings = np.arctan2(steps[:, 1], steps[:, 0])
    return np.concatenate(([headings[0]], headings))


def split_at_gaps(points, max_gap):
    """
    Split ordered pts into strokes wherever two neighbors are too far apart.

    Gaps up to max_gap are kept, resample later bridges them with ordinary
    stitches. A larger gap means the line really stops there, so the needle
    should lift and travel instead of stitching across empty fabric.

    :param points: (N, 2) ordered points in meters
    :param max_gap: largest gap in meters that still counts as the same line
    :return: list of (K, 2) arrays in the original order; empty list for no points
    """
    if len(points) == 0:
        return []
    steps = np.linalg.norm(np.diff(points, axis=0), axis=1)
    # A cut goes after every step that is too long
    cuts = np.nonzero(steps > max_gap)[0] + 1
    return np.split(points, cuts)


# BEGIN CITATION [2c]


def order_points(points, max_gap):
    """
    Chain unordered points into strokes, nearest neighbor first.

    Start from the point furthest from the middle of the pts (for a line,
    that is one of its ends), then keep stepping to the closest point not
    used yet. If the closest one is more than max_gap away, the stroke ends
    and a new one starts from the points that are left.

    This greedy nearest-neighbor ordering is simple and fast but not always
    the best order, it can leave short stray strokes, which should be
    filtered out by length afterwards.

    :param points: (N, 2) points in meters, in any order
    :param max_gap: largest gap in meters that still counts as the same line
    :return: list of (K, 2) arrays, each ordered along its line
    """
    remaining = np.asarray(points, dtype=float)
    strokes = []
    while len(remaining) > 0:
        # Start a new stroke at the point furthest from the middle of what is left
        spread = np.linalg.norm(remaining - remaining.mean(axis=0), axis=1)
        start = np.argmax(spread)
        stroke = [remaining[start]]
        remaining = np.delete(remaining, start, axis=0)

        # Walk to the nearest unused point until the next one is too far away
        while len(remaining) > 0:
            distances = np.linalg.norm(remaining - stroke[-1], axis=1)
            nearest = np.argmin(distances)
            if distances[nearest] > max_gap:
                break
            stroke.append(remaining[nearest])
            remaining = np.delete(remaining, nearest, axis=0)

        strokes.append(np.array(stroke))
    return strokes


# END CITATION [2c]


def is_closed(stroke, close_tolerance):
    """
    Decide whether a stroke is a loop.

    It is a loop if its two ends are within tol of each other. Strokes shorter than twice
    the tol are never loops, so a short straight dash is not mistaken for a tiny circle.

    :param stroke: (N, 2) ordered points in meters
    :param close_tolerance: largest end-to-end distance in meters for a loop
    :return: True if the stroke is a loop
    """
    if len(stroke) < 3 or stroke_length(stroke) <= 2 * close_tolerance:
        return False
    return bool(np.linalg.norm(stroke[-1] - stroke[0]) <= close_tolerance)


def simplify(stroke, tolerance, closed=False):
    """
    Straighten the small wobbles and pixel staircases out of a the sharpie's stroke.

    Use OpenCV's approxPolyDP to keep only the pts needed so that the simplified
    line never strays more than tol from the original. This way a staircase of pixels
    becomes one straight segment, while real corners are kept.

    :param stroke: (N, 2) ordered pts in m
    :param tolerance: largest allowed dist in m from the og line
    :param closed: True if the stroke is a loop
    :return: (M, 2) array with M <= N points
    """
    if len(stroke) < 3:
        return stroke.copy()
    # give 32-bit floats shaped (N, 1, 2) to OpenCV
    curve = stroke.astype(np.float32).reshape(-1, 1, 2)
    simple = cv2.approxPolyDP(curve, tolerance, closed)
    return simple.reshape(-1, 2).astype(float)


def strokes_from_points(
    points,
    spacing,
    max_gap,
    simplify_tolerance,
    ordered=False,
    min_length=None,
    corner_angle_deg=30.0,
):
    """
    Turn raw line pts (for example from CV) into stitch ready strokes.

    Steps -> clean the pts, put them in order (or, if they already are,
    split them at big gaps), drop short stray strokes, simplify each stroke,
    then resample it at the stitch spacing.

    :param points: (N, 2) pts in meters, in the fabric frame
    :param spacing: largest dist between stitches, in meters
    :param max_gap: largest gap in meters that still counts as the same line,
        also how close the two ends of a loop must be
    :param simplify_tolerance: check out simplify, in meters
    :param ordered: True if the pts already run along the line in order
    :param min_length: strokes shorter than this are dropped, in meters
        (default: two stitches)
    :param corner_angle_deg: check out resample
    :return: list of (stitch_points, closed) tuples, one per stroke
    """
    if min_length is None:
        min_length = 2 * spacing
    cleaned = as_stroke(points)
    raw_strokes = split_at_gaps(cleaned, max_gap) if ordered else order_points(cleaned, max_gap)

    result = []
    for stroke in raw_strokes:
        # Clean again bc ordering can put a repeated pixel right next to itself
        stroke = as_stroke(stroke)
        if stroke_length(stroke) < min_length:
            continue
        closed = is_closed(stroke, max_gap)
        stroke = simplify(stroke, simplify_tolerance, closed)
        result.append((resample(stroke, spacing, corner_angle_deg, closed), closed))
    return result


# ................................................................................................
# NOTE: DEFAULT SHAPES!!! + ability to translate and rotate them

SHAPE_NAMES = ('line', 'circle', 'square', 'star', 'heart', 'northwestern_n')


# Begin Citation [10c]
def northwestern_n(size, infill=0.0015):
    """
    Generate a continuous filled Northwestern N pattern.

    :param size: total height of N in meters
    :param infill: maximum spacing between infill rows in meters
    :return: array of ordered XY points
    """
    if size <= 0 or infill <= 0:
        raise ValueError('size and infill must be positive')

    # Scale reference logo coordinates to meters
    scale = size / 486.0
    step = infill / scale

    def samples(knots):
        """Generate evenly spaced rows, preserving corners."""
        result = []
        for a, b in zip(knots[:-1], knots[1:]):
            n = max(1, int(np.ceil(abs(b - a) / step)))
            result.extend(np.linspace(a, b, n, endpoint=False))
        return [*result, knots[-1]]

    # LEFT SIDE ------------------------------------------
    left = []
    for i, y in enumerate(samples([499, 434, 313, 13])):
        x = np.interp(y, [13, 313, 434, 499], [140, 140, 212, 212])
        row = [(103, y), (x, y)]
        left.extend(row if i % 2 == 0 else row[::-1])
    # Connect to diagonal
    left.append((140, 13))

    # DIAGONAL -------------------------------------------
    diagonal = []
    for i, x in enumerate(samples([140, 178, 334, 372])):
        top = np.interp(x, [140, 178, 372], [13, 13, 342])
        bottom = np.interp(x, [140, 334, 372], [170, 499, 499])
        row = [(x, top), (x, bottom)]
        diagonal.extend(row if i % 2 == 0 else row[::-1])
    # Connect to right side
    diagonal.append((372, 499))

    # RIGHT SIDE -----------------------------------------
    # Rotate the left side 180 degrees and reverse it
    right = 512.0 - np.asarray(left[::-1])

    # Combine all three sections
    points = np.vstack((left, diagonal, right))

    # Remove consecutive duplicate points
    keep = np.r_[True, np.any(np.diff(points, axis=0) != 0, axis=1)]
    points = points[keep]

    # Center at (0, 0), convert to meters, flip Y
    return (points - [256, 256]) * [scale, -scale]


# End Citation [10c]


def make_shape(name, size):
    """
    Return a generated shape as stroke centered on the origin.

    :param name: one of the defult shape names
    :param size: overall size of the shape in meters, depending on shape, could be line
        length, circle diam, square side, star tip to tip diam, or heart width
    :return: (stroke, closed), an (N, 2) array in meters and whether the shape is a loop
    :raises ValueError: for an unknown name or a size that is not positive
    """
    if size <= 0:
        raise ValueError(f'size must be positive, got {size}')
    half = size / 2

    if name == 'line':
        # note how False bc is not a closed loop shape
        return np.array([(-half, 0.0), (half, 0.0)]), False

    if name == 'circle':
        # 64 short straight sides -> each turn is 360 / 64 = 5.6 deg, which keeps us well
        # under the 30 deg corner rule, so resample treats it as smooth
        angles = np.linspace(0.0, 2 * np.pi, 64, endpoint=False)
        return half * np.column_stack((np.cos(angles), np.sin(angles))), True

    if name == 'square':
        return np.array([(-half, -half), (half, -half), (half, half), (-half, half)]), True

    if name == 'star':
        # 10 corners going round all the way around, the first tip points up (+y) and  notches
        # sit at 40% of the tip radius
        angles = np.pi / 2 + np.arange(10) * np.pi / 5
        radii = np.where(np.arange(10) % 2 == 0, half, 0.4 * half)
        return np.column_stack((radii * np.cos(angles), radii * np.sin(angles))), True

    if name == 'heart':
        # Parametric heart curve, MathWorld "Heart Curve" eqs. (9)-(10), Citation [3].
        # x runs from -16 to 16, so scale by size / 32 to get the width
        t = np.linspace(0.0, 2 * np.pi, 200, endpoint=False)
        x = 16 * np.sin(t) ** 3
        y = 13 * np.cos(t) - 5 * np.cos(2 * t) - 2 * np.cos(3 * t) - np.cos(4 * t)
        # to center it vertically too
        y = y - (y.max() + y.min()) / 2
        return (size / 32) * np.column_stack((x, y)), True

    # BEGIN_CITATION [5b]
    if name == 'northwestern_n':
        return northwestern_n(size), False
    # END_CITATION

    raise ValueError(f'Unknown shape {name!r}, choose from {", ".join(SHAPE_NAMES)}')


def place(stroke, center=(0.0, 0.0), rotation_deg=0.0):
    """
    Rot a stroke/shape ab the origin, then move it so the origin lands on center.

    Allowing us to move the shape or rot it where the future GUI or parameters say.
    Will be handled / kept in the boundary box with a later update.

    :param stroke: (N, 2) array in meters
    :param center: (x, y) in meters where the shape's origin should end up
    :param rotation_deg: CCW rot in degs
    :return: new (N, 2) array; the input is not changed
    """
    angle = np.radians(rotation_deg)
    rotation = np.array(
        [
            [np.cos(angle), -np.sin(angle)],
            [np.sin(angle), np.cos(angle)],
        ]
    )
    # Points are rows, so multiply by the transposed rot matrix
    return stroke @ rotation.T + np.asarray(center, dtype=float)


# BEGIN CITATION [2f]
def _shape_mask(image, max_side_px):
    """
    Split a picture into shape (255) and background (0).

    The shape is the dark part of a light picture, the light part of a dark one, or the opaque
    part if the picture has transparency. A 1 px empty frame is added around the mask, so a
    shape touching the picture's edge still gets a closed outline.

    :param image: picture as an array, grayscale (H, W), BGR (H, W, 3) or BGRA (H, W, 4)
    :param max_side_px: bigger pictures are shrunk to this many pixels first, for speed
    :return: (H + 2, W + 2) uint8 mask
    """
    image = np.asarray(image)
    if image.dtype != np.uint8:
        # 16-bit or float pictures -> 0..255
        image = cv2.convertScaleAbs(image, alpha=255.0 / max(float(image.max()), 1e-9))
    if max(image.shape[:2]) > max_side_px:
        factor = max_side_px / max(image.shape[:2])
        image = cv2.resize(image, None, fx=factor, fy=factor, interpolation=cv2.INTER_AREA)

    if image.ndim == 3 and image.shape[2] == 4 and image[:, :, 3].min() < 128:
        # for a transparent pic the shape is wtv is opaque
        mask = (image[:, :, 3] > 127).astype(np.uint8) * 255
    else:
        gray = image if image.ndim == 2 else cv2.cvtColor(image[:, :, :3], cv2.COLOR_BGR2GRAY)
        gray = cv2.GaussianBlur(gray, (3, 3), 0)
        # Otsu picks the gray level that best splits the picture in two; dark -> 255
        _, mask = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        # If the border came out as shape, the background is the dark part: flip it
        border = np.concatenate((mask[0], mask[-1], mask[:, 0], mask[:, -1]))
        if border.mean() > 127:
            mask = cv2.bitwise_not(mask)

    return cv2.copyMakeBorder(mask, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)


def contour_from_image(image, size, max_side_px=1000):
    """
    Trace the outline of the biggest shape in a picture.

    The shape is the dark part of a light picture, the light part of a dark one, or the opaque
    part if the picture has transparency. Only its outer edge is kept (holes are ignored). The
    outline is scaled so that its larger side is size, centered on the origin, with +y up.

    :param image: picture as an array, grayscale (H, W), BGR (H, W, 3) or BGRA (H, W, 4)
    :param size: larger side of the outline in meters
    :param max_side_px: bigger pictures are shrunk to this many pixels first, for speed
    :return: (stroke, closed), the (N, 2) outline in meters and True (an outline is a loop)
    :raises ValueError: if size is not positive or no shape is found in the picture
    """
    if size <= 0:
        raise ValueError(f'size must be positive, got {size}')
    mask = _shape_mask(image, max_side_px)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        raise ValueError('no shape found in the picture')
    biggest = max(contours, key=cv2.contourArea)
    if cv2.contourArea(biggest) < 20:
        raise ValueError('no shape found in the picture (only specks)')

    # pixel (col, row) -> x right, y up, centered on the outline's bounding box
    points = biggest.reshape(-1, 2).astype(float) * (1.0, -1.0)
    low, high = points.min(axis=0), points.max(axis=0)
    points -= (low + high) / 2
    return points * (size / max(high - low)), True


# END CITATION


def _along(loop, step):
    """Return points of a closed pixel loop about step px apart, as indices into loop."""
    lengths = np.linalg.norm(np.diff(loop, axis=0, append=loop[:1]), axis=1)
    distance = np.concatenate(([0.0], np.cumsum(lengths)))[:-1]
    keep = np.searchsorted(distance, np.arange(0.0, distance[-1], step))
    return np.unique(keep)


def fill_from_image(image, size, spacing, max_side_px=1000, min_end_gap=0.012):
    """
    Plan one continuous stroke that outlines the biggest shape in a picture and fills it.

    The outline is stitched first, then the inside is filled with rows spacing apart, going
    back and forth like a lawnmower. Holes inside the shape (like a flower's center) are left
    empty, with their edge stitched. When the next row cannot be reached in a straight line
    (a dog's legs, a hole), the stroke gets there through the shape along its shortest path,
    so the needle never leaves the fabric between stitches. Sizing and placement are the same
    as contour_from_image: larger side = size, centered on the origin, +y up.

    :param image: picture as an array, grayscale (H, W), BGR (H, W, 3) or BGRA (H, W, 4)
    :param size: larger side of the shape in meters
    :param spacing: distance between fill rows and between stitches in a row, in meters
    :param max_side_px: bigger pictures are shrunk to this many pixels first, for speed
    :param min_end_gap: the stroke's two ends are kept at least this far apart in meters, so
        it is never mistaken for a loop (pattern_node closes strokes whose ends meet)
    :return: (stroke, closed), the (N, 2) ordered points in meters and False (not a loop)
    :raises ValueError: if size or spacing is not positive or no shape is found
    """
    if size <= 0 or spacing <= 0:
        raise ValueError(f'size and spacing must be positive, got {size}, {spacing}')
    mask = _shape_mask(image, max_side_px)
    contours, hierarchy = cv2.findContours(mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    outers = [i for i in range(len(contours)) if hierarchy[0][i][3] < 0]
    if not outers:
        raise ValueError('no shape found in the picture')
    outer = max(outers, key=lambda i: cv2.contourArea(contours[i]))
    if cv2.contourArea(contours[outer]) < 20:
        raise ValueError('no shape found in the picture (only specks)')
    holes = [i for i in range(len(contours)) if hierarchy[0][i][3] == outer
             and cv2.contourArea(contours[i]) > 20]

    # the shape alone: the biggest outline filled, its holes cut out
    shape = np.zeros_like(mask)
    cv2.drawContours(shape, contours, outer, 255, cv2.FILLED)
    for i in holes:
        cv2.drawContours(shape, contours, i, 0, cv2.FILLED)
    inside = cv2.distanceTransform(shape, cv2.DIST_L2, 5)  # px to the nearest edge

    outline = contours[outer].reshape(-1, 2).astype(float)
    low, high = outline.min(axis=0), outline.max(axis=0)
    metres_per_px = size / max(high - low)
    step = spacing / metres_per_px  # px between rows and between stitches

    # every place the needle may go, as graph nodes: a grid inside the shape, plus points
    # along the outline and along each hole's edge
    center = (low + high) / 2
    xs = center[0] + step * np.arange(-np.ceil((center[0] - low[0]) / step),
                                      np.ceil((high[0] - center[0]) / step) + 1)
    ys = center[1] + step * np.arange(-np.ceil((center[1] - low[1]) / step),
                                      np.ceil((high[1] - center[1]) / step) + 1)
    gx, gy = np.meshgrid(xs, ys)
    rows, cols = np.indices(gx.shape)
    ix = np.clip(np.rint(gx).astype(int), 0, shape.shape[1] - 1)
    iy = np.clip(np.rint(gy).astype(int), 0, shape.shape[0] - 1)
    depth = inside[iy, ix]
    on_grid = depth >= 0.5                  # may travel here
    to_fill = depth >= 0.6 * step           # fill rows stay off the stitched edges
    grid_id = -np.ones(gx.shape, int)
    grid_id[on_grid] = np.arange(on_grid.sum())
    nodes = [np.column_stack((gx[on_grid], gy[on_grid]))]
    count = int(on_grid.sum())

    loops = []  # node ids of the outline, then of each hole edge, in order around
    for loop in [outline] + [contours[i].reshape(-1, 2).astype(float) for i in holes]:
        picked = loop[_along(loop, step / 2)]
        loops.append(np.arange(count, count + len(picked)))
        nodes.append(picked)
        count += len(picked)
    points = np.vstack(nodes)

    def clear(a, b):
        """Whether the straight hop from node a to node b stays inside the shape."""
        for t in (0.25, 0.5, 0.75):
            x, y = np.rint(points[a] + t * (points[b] - points[a])).astype(int)
            if not (0 <= y < shape.shape[0] and 0 <= x < shape.shape[1]) or not shape[y, x]:
                return False
        return True

    neighbors = [[] for _ in range(count)]

    def link(a, b):
        d = float(np.linalg.norm(points[a] - points[b]))
        neighbors[a].append((b, d))
        neighbors[b].append((a, d))

    for (r, c) in zip(rows[on_grid], cols[on_grid]):
        for dr, dc in ((0, 1), (1, -1), (1, 0), (1, 1)):
            r2, c2 = r + dr, c + dc
            if 0 <= r2 < gx.shape[0] and 0 <= c2 < gx.shape[1] and grid_id[r2, c2] >= 0:
                if clear(grid_id[r, c], grid_id[r2, c2]):
                    link(grid_id[r, c], grid_id[r2, c2])
    for loop in loops:
        for a, b in zip(loop, np.roll(loop, -1)):
            link(a, b)
        for a in loop:
            near = np.nonzero(np.linalg.norm(points[:len(nodes[0])] - points[a], axis=1)
                              <= 1.5 * step)[0]
            for b in near:
                if clear(a, b):
                    link(a, b)

    # the fill rows: runs of fill points next to each other
    runs = []  # (row, first column, last column, node ids left to right)
    for r in range(gx.shape[0]):
        run = []
        for c in range(gx.shape[1] + 1):
            if c < gx.shape[1] and to_fill[r, c]:
                run.append(c)
            elif run:
                runs.append((r, run[0], run[-1], [int(grid_id[r, k]) for k in run]))
                run = []

    # boustrophedon cells: stack runs into regions where rows neither split nor merge, so
    # each region is filled back and forth without long jumps (a U gives three: its bottom
    # and two arms)
    below = {i: [] for i in range(len(runs))}
    above = {i: [] for i in range(len(runs))}
    for i, (r, c0, c1, _) in enumerate(runs):
        for j, (r2, d0, d1, _) in enumerate(runs):
            if r2 == r + 1 and d0 <= c1 + 1 and d1 >= c0 - 1:
                below[i].append(j)
                above[j].append(i)
    cell_of = {}
    cells = []  # each a list of run indices, top row first
    for i in range(len(runs)):
        if len(above[i]) == 1 and len(below[above[i][0]]) == 1:
            cell = cell_of[above[i][0]]
            cells[cell].append(i)
        else:
            cell = len(cells)
            cells.append([i])
        cell_of[i] = cell
    cells_above = [set() for _ in cells]
    for i in range(len(runs)):
        for j in below[i]:
            if cell_of[i] != cell_of[j]:
                cells_above[cell_of[j]].add(cell_of[i])

    def shortest(start):
        """Dijkstra from start: (distance, previous node) for every node."""
        best = np.full(count, np.inf)
        previous = -np.ones(count, int)
        best[start] = 0.0
        queue = [(0.0, start)]
        while queue:
            d, a = heapq.heappop(queue)
            if d > best[a]:
                continue
            for b, w in neighbors[a]:
                if d + w < best[b]:
                    best[b] = d + w
                    previous[b] = a
                    heapq.heappush(queue, (d + w, b))
        return best, previous

    def go_to(order, target, route=None):
        """Add the stitches that lead from the end of order to node target."""
        here = order[-1]
        if here == target:
            return
        if np.linalg.norm(points[here] - points[target]) <= 1.5 * step and clear(here, target):
            order.append(target)
            return
        best, previous = route if route is not None else shortest(here)
        if not np.isfinite(best[target]):
            order.append(target)  # cut off from the rest (should not happen): hop straight
            return
        hop = []
        n = target
        while n != here:
            hop.append(int(n))
            n = previous[n]
        order += hop[::-1]

    def plan(first):
        """Outline from node first, then every cell and hole edge; return the node order."""
        outline_ids = [int(n) for n in loops[0]]
        k = outline_ids.index(first)
        order = outline_ids[k:] + outline_ids[:k] + [first]
        done = set()
        holes_left = [[int(n) for n in loop] for loop in loops[1:]]

        def stitch_nearby_holes():
            for hole in list(holes_left):
                gaps = np.linalg.norm(points[hole] - points[order[-1]], axis=1)
                if gaps.min() <= 3 * step:
                    entry = hole[int(np.argmin(gaps))]
                    go_to(order, entry)
                    k = hole.index(entry)
                    order.extend(hole[k:] + hole[:k] + [entry])
                    holes_left.remove(hole)

        while len(done) < len(cells):
            route = shortest(order[-1])
            best = route[0]
            # a cell is ready once every cell feeding into it from above is done
            ready = [c for c in range(len(cells)) if c not in done and cells_above[c] <= done]
            if not ready:
                ready = [c for c in range(len(cells)) if c not in done]
            options = []
            for c in ready:
                top, bottom = runs[cells[c][0]][3], runs[cells[c][-1]][3]
                # look one cell ahead: also count the way from where this cell would end
                # (its other end) to the nearest cell still to do
                others = [runs[cells[o][k]][3][e] for o in range(len(cells))
                          if o not in done and o != c for k in (0, -1) for e in (0, -1)]
                for end, from_top in ((top[0], True), (top[-1], True),
                                      (bottom[0], False), (bottom[-1], False)):
                    exit_run = bottom if from_top else top
                    ahead = 0.0
                    if others:
                        ahead = min(float(np.linalg.norm(points[x] - points[o]))
                                    for x in (exit_run[0], exit_run[-1]) for o in others)
                    options.append((best[end] + ahead, c, end, from_top))
            _, c, entry, from_top = min(options)
            done.add(c)
            sequence = cells[c] if from_top else cells[c][::-1]
            go_to(order, entry, route)
            for i in sequence:
                ids = runs[i][3]
                if np.linalg.norm(points[ids[0]] - points[order[-1]]) > \
                        np.linalg.norm(points[ids[-1]] - points[order[-1]]):
                    ids = ids[::-1]
                go_to(order, ids[0])
                order.extend(ids[1:])
            stitch_nearby_holes()
        while holes_left:  # holes no row came close to
            hole = holes_left[0]
            gaps = np.linalg.norm(points[hole] - points[order[-1]], axis=1)
            entry = hole[int(np.argmin(gaps))]
            go_to(order, entry)
            k = hole.index(entry)
            order.extend(hole[k:] + hole[:k] + [entry])
            holes_left.pop(0)
        return order

    # start the outline where the stroke's two ends end up far apart
    order = plan(int(loops[0][0]))
    for _ in range(3):
        gap = np.linalg.norm(points[order[0]] - points[order[-1]]) * metres_per_px
        if gap >= min_end_gap:
            break
        far = int(loops[0][np.argmax(np.linalg.norm(points[loops[0]] - points[order[-1]],
                                                    axis=1))])
        order = plan(far)

    stroke = points[order] * (1.0, -1.0)
    stroke -= center * (1.0, -1.0)
    return as_stroke(stroke * metres_per_px), False
