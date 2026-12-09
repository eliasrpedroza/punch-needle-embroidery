"""
Turns designs into a grid of stitch points for the punch needle.

A pattern is made from strokes (continuous lines) the needle follows. These will be stored as an
(N, 2) numpy array of x, y points (in m) that sit rel to the fabric frame (center of the fabric /
at the midpoint of the mounts april tags). Every source, including generated shapes, CV lines, fill
mask, and generated drawings, becomes clean and ordered strokes.
"""

import numpy as np

def as_stroke(points, tolerance=1e-6):
    """
    Convert pts to a clean stroke array.

    Drop rows that contain NaN or infinite values, as well as pts that repeat the prev pt (any pt
    closer than the tol). That way every segment between consecutive pts has a length.

    :param points: sequence of (x, y) pts in metres
    :param tolerance: dist in metres below which two points count as the same pt
    :return: (N, 2) float array (could have less pts then the inputted array)
    """
    stroke = np.asarray(points, dtype=float)
    if stroke.size == 0:
        return np.empty((0, 2))
    if stroke.ndim != 2 or stroke.shape[1] != 2:
        raise ValueError(f'Expected (x, y) pts, got an array of shape {stroke.shape}')

    # Only keep the rows where both x and y are real #'s
    stroke = stroke[np.all(np.isinfinite(stroke), axis=1)]
    if len(stroke) < 2:
        return stroke

    # Dist from each pt to the next + rm pts that dont move
    steps = np.linalg.norm(np.diff(stroke, axis=0), axis=1)
    keep = np.concatenate(([True], steps > tolerance))
    return stroke[keep]


def stroke_length(stroke):
    """
    Return the length of a stroke, measured along its pts.

    :param stroke: (N, 2) array from as_stroke
    :return: total length in metres, 0.0 if less than two pts
    """
    if len(stroke) < 2:
        return 0.0
    # length of each step vector
    return float(np.sum(np.linalg.norm(np.diff(stroke, axis=0), axis=1)))
