# Code Reviewed by Claude
"""Unit tests for the pattern library, motion_planning/pattern.py."""

import cv2
from motion_planning.pattern import as_stroke
from motion_planning.pattern import contour_from_image
from motion_planning.pattern import corner_indices
from motion_planning.pattern import fill_from_image
from motion_planning.pattern import is_closed
from motion_planning.pattern import make_shape
from motion_planning.pattern import order_points
from motion_planning.pattern import place
from motion_planning.pattern import resample
from motion_planning.pattern import SHAPE_NAMES
from motion_planning.pattern import simplify
from motion_planning.pattern import split_at_gaps
from motion_planning.pattern import stroke_length
from motion_planning.pattern import strokes_from_points
from motion_planning.pattern import travel_directions
import numpy as np
import pytest


def test_as_stroke_keeps_clean_points():
    """Clean input passes through unchanged."""
    stroke = as_stroke([(0.0, 0.0), (0.01, 0.0), (0.01, 0.02)])
    assert stroke.shape == (3, 2)


def test_as_stroke_removes_repeated_points():
    """A point equal to the one before it is dropped."""
    stroke = as_stroke([(0.0, 0.0), (0.0, 0.0), (0.01, 0.0)])
    assert stroke.shape == (2, 2)


def test_as_stroke_drops_nan_rows():
    """Rows with NaN are dropped."""
    stroke = as_stroke([(0.0, 0.0), (np.nan, 0.0), (0.01, 0.0)])
    assert stroke.shape == (2, 2)


def test_as_stroke_empty():
    """No points gives an empty (0, 2) array."""
    assert as_stroke([]).shape == (0, 2)


def test_as_stroke_rejects_wrong_shape():
    """A flat list of numbers is not a list of (x, y) points."""
    with pytest.raises(ValueError):
        as_stroke([1.0, 2.0, 3.0])


def test_stroke_length():
    """A 3-4-5 path: 0.03 m along x, then 0.04 m along y."""
    stroke = as_stroke([(0.0, 0.0), (0.03, 0.0), (0.03, 0.04)])
    assert stroke_length(stroke) == pytest.approx(0.07)


def test_stroke_length_single_point():
    """One point has no length."""
    assert stroke_length(as_stroke([(0.0, 0.0)])) == 0.0


def gaps(points):
    """Return the distances btwn consecutive points."""
    return np.linalg.norm(np.diff(points, axis=0), axis=1)


def test_corner_indices_straight_line():
    """A straight line has no corners."""
    stroke = as_stroke([(0.0, 0.0), (0.01, 0.0), (0.02, 0.0)])
    assert len(corner_indices(stroke)) == 0


def test_corner_indices_right_angle():
    """An L shape has one corner, at the middle point."""
    stroke = as_stroke([(0.0, 0.0), (0.02, 0.0), (0.02, 0.02)])
    assert list(corner_indices(stroke)) == [1]


def test_corner_indices_gentle_bend():
    """A 10 deg bend is below the 30 deg default, so it is not a corner."""
    bend = np.radians(10.0)
    stroke = as_stroke(
        [(0.0, 0.0), (0.02, 0.0), (0.02 + 0.02 * np.cos(bend), 0.02 * np.sin(bend))]
    )
    assert len(corner_indices(stroke)) == 0


def test_resample_exact_fit():
    """0.03 m at 0.005 m spacing gives 6 gaps (7 points), not 7 gaps."""
    points = resample(as_stroke([(0.0, 0.0), (0.03, 0.0)]), 0.005)
    assert len(points) == 7
    np.testing.assert_allclose(gaps(points), 0.005)


def test_resample_rounds_up():
    """0.025 m at 0.01 m spacing needs 3 gaps of about 0.0083 m, all <= spacing."""
    points = resample(as_stroke([(0.0, 0.0), (0.025, 0.0)]), 0.01)
    assert len(points) == 4
    assert np.all(gaps(points) <= 0.01 + 1e-12)


def test_resample_keeps_ends():
    """The first and last points of the stroke are kept exactly."""
    stroke = as_stroke([(0.0, 0.0), (0.013, 0.007), (0.031, 0.002)])
    points = resample(stroke, 0.005)
    np.testing.assert_allclose(points[0], stroke[0])
    np.testing.assert_allclose(points[-1], stroke[-1])


def test_resample_keeps_corner():
    """The corner of an L shape is a stitch point."""
    points = resample(as_stroke([(0.0, 0.0), (0.02, 0.0), (0.02, 0.02)]), 0.006)
    assert np.any(np.all(np.isclose(points, (0.02, 0.0)), axis=1))


def test_resample_star_like_zigzag():
    """Every gap on a sharp zig-zag is at most the spacing."""
    stroke = as_stroke([(0.0, 0.0), (0.02, 0.04), (0.04, 0.0), (0.06, 0.04)])
    points = resample(stroke, 0.005)
    assert np.all(gaps(points) <= 0.005 + 1e-12)


def test_resample_rejects_bad_spacing():
    """Spacing must be positive."""
    with pytest.raises(ValueError):
        resample(as_stroke([(0.0, 0.0), (0.01, 0.0)]), 0.0)


SQUARE = [(0.0, 0.0), (0.02, 0.0), (0.02, 0.02), (0.0, 0.02)]


def test_resample_closed_square_stitches_every_side_once():
    """A 20 mm square at 5 mm spacing: 4 stitches per side, start not repeated."""
    points = resample(as_stroke(SQUARE), 0.005, closed=True)
    assert len(points) == 16
    assert not np.allclose(points[0], points[-1])


def test_resample_closed_includes_closing_gap():
    """Every gap, including the one from the last point back to the first, is <= spacing."""
    points = resample(as_stroke(SQUARE), 0.005, closed=True)
    loop = np.vstack((points, points[:1]))
    assert np.all(gaps(loop) <= 0.005 + 1e-12)


def test_resample_closed_input_already_repeating_start():
    """A loop that already ends at its start gives the same stitches."""
    repeated = resample(as_stroke(SQUARE + [SQUARE[0]]), 0.005, closed=True)
    plain = resample(as_stroke(SQUARE), 0.005, closed=True)
    np.testing.assert_allclose(repeated, plain)


def test_travel_directions_l_shape():
    """Along +x the direction is 0, after the corner, along +y, it is pi / 2."""
    points = resample(as_stroke([(0.0, 0.0), (0.02, 0.0), (0.02, 0.02)]), 0.01)
    np.testing.assert_allclose(travel_directions(points), [0, 0, 0, np.pi / 2, np.pi / 2])


def test_travel_directions_backwards():
    """Moving along -x is pi (or -pi)."""
    directions = travel_directions(as_stroke([(0.02, 0.0), (0.0, 0.0)]))
    assert np.allclose(np.abs(directions), np.pi)


def test_travel_directions_needs_two_points():
    """One point has no direction."""
    with pytest.raises(ValueError):
        travel_directions(as_stroke([(0.0, 0.0)]))


def test_make_shape_line():
    """A line is open, centered, and as long as the size."""
    stroke, closed = make_shape('line', 0.04)
    assert not closed
    assert stroke_length(stroke) == pytest.approx(0.04)
    np.testing.assert_allclose(stroke.mean(axis=0), (0.0, 0.0), atol=1e-12)


def test_make_shape_circle_radius():
    """Every circle point is half the size (a radius length) from the center."""
    stroke, closed = make_shape('circle', 0.04)
    assert closed
    np.testing.assert_allclose(np.linalg.norm(stroke, axis=1), 0.02)


def test_make_shape_square_stitches():
    """A 20 mm square at 5 mm spacing gives 16 stitches, like the hand made one."""
    stroke, closed = make_shape('square', 0.02)
    points = resample(as_stroke(stroke), 0.005, closed=closed)
    assert len(points) == 16


def test_make_shape_star_radii():
    """Star tips sit at half the size, notches at 40 % of that."""
    stroke, _ = make_shape('star', 0.05)
    radii = np.linalg.norm(stroke, axis=1)
    np.testing.assert_allclose(radii[0::2], 0.025)
    np.testing.assert_allclose(radii[1::2], 0.01)


def test_make_shape_heart_width():
    """The heart is as wide as the size."""
    stroke, closed = make_shape('heart', 0.05)
    assert closed
    assert stroke[:, 0].max() - stroke[:, 0].min() == pytest.approx(0.05, rel=1e-3)


@pytest.mark.parametrize('name', SHAPE_NAMES)
def test_every_shape_resamples_within_spacing(name):
    """Every shape can be stitched with no gap longer than the spacing."""
    stroke, closed = make_shape(name, 0.05)
    points = resample(as_stroke(stroke), 0.005, closed=closed)
    loop = np.vstack((points, points[:1])) if closed else points
    assert np.all(gaps(loop) <= 0.005 + 1e-9)


def test_make_shape_rejects_bad_input():
    """Unknown names and non-positive sizes are errors."""
    with pytest.raises(ValueError):
        make_shape('triangle', 0.05)
    with pytest.raises(ValueError):
        make_shape('square', 0.0)


def test_place_rotates_then_moves():
    """(1 cm, 0) turned 90 deg is (0, 1 cm), then shifted by the center."""
    moved = place(np.array([(0.01, 0.0)]), center=(0.1, 0.2), rotation_deg=90.0)
    np.testing.assert_allclose(moved, [(0.1, 0.21)], atol=1e-12)


def test_split_at_gaps_one_big_gap():
    """A 10 mm jump splits a line into two strokes, 1 mm steps stay together."""
    left = np.column_stack((np.arange(0.0, 0.0051, 0.001), np.zeros(6)))
    right = left + (0.015, 0.0)
    strokes = split_at_gaps(np.vstack((left, right)), max_gap=0.003)
    assert [len(s) for s in strokes] == [6, 6]


def test_split_at_gaps_no_gap():
    """Evenly spaced points stay one stroke."""
    points = np.column_stack((np.arange(0.0, 0.01, 0.001), np.zeros(10)))
    assert len(split_at_gaps(points, max_gap=0.003)) == 1


def test_split_at_gaps_empty():
    """No points, no strokes."""
    assert split_at_gaps(np.empty((0, 2)), max_gap=0.003) == []


def shuffled(points):
    """Return the points in a random but repeatable order."""
    return points[np.random.default_rng(0).permutation(len(points))]


def test_order_points_shuffled_line():
    """Shuffled points along a line come back as one stroke, end to end."""
    line = np.column_stack((np.linspace(0.0, 0.05, 51), np.zeros(51)))
    strokes = order_points(shuffled(line), max_gap=0.003)
    assert len(strokes) == 1
    steps = np.diff(strokes[0][:, 0])
    assert np.all(steps > 0) or np.all(steps < 0)  # x only grows, or only shrinks


def test_order_points_two_lines():
    """Two lines 20 mm apart become two strokes."""
    line = np.column_stack((np.linspace(0.0, 0.03, 31), np.zeros(31)))
    both = np.vstack((line, line + (0.0, 0.02)))
    strokes = order_points(shuffled(both), max_gap=0.003)
    assert sorted(len(s) for s in strokes) == [31, 31]


def test_order_points_circle_is_closed():
    """Shuffled circle points come back as one loop."""
    angles = np.linspace(0.0, 2 * np.pi, 60, endpoint=False)
    circle = 0.02 * np.column_stack((np.cos(angles), np.sin(angles)))
    strokes = order_points(shuffled(circle), max_gap=0.004)
    assert len(strokes) == 1
    assert is_closed(strokes[0], close_tolerance=0.004)


def test_is_closed_open_line_and_tiny_stroke():
    """A line is not a loop, and neither is a dash shorter than twice the tolerance."""
    assert not is_closed(as_stroke([(0.0, 0.0), (0.05, 0.0)]), 0.004)
    assert not is_closed(as_stroke([(0.0, 0.0), (0.002, 0.0), (0.0, 0.001)]), 0.004)


def pixel_line(length_px=100, slope=0.5, metres_per_px=0.0005):
    """Return a sloped line the way a camera image gives it: a staircase of pixels."""
    x = np.arange(length_px)
    y = np.round(x * slope)
    return np.column_stack((x, y)) * metres_per_px


def test_pixel_staircase_has_fake_corners():
    """Without simplify, the pixel steps look like many sharp corners."""
    assert len(corner_indices(as_stroke(pixel_line()))) > 0


def test_simplify_straightens_staircase():
    """Simplify turns the staircase into one straight segment and keeps its ends."""
    stair = as_stroke(pixel_line())
    simple = simplify(stair, tolerance=0.0005)
    assert len(simple) == 2
    np.testing.assert_allclose(simple[[0, -1]], stair[[0, -1]], atol=1e-6)


def test_simplify_keeps_real_corner():
    """A dense L shape keeps its corner."""
    bottom = np.column_stack((np.linspace(0.0, 0.02, 41), np.zeros(41)))
    side = np.column_stack((np.full(40, 0.02), np.linspace(0.0005, 0.02, 40)))
    simple = simplify(as_stroke(np.vstack((bottom, side))), tolerance=0.0005)
    assert any(np.allclose(p, (0.02, 0.0), atol=1e-6) for p in simple)


def test_strokes_from_points_shuffled_pixel_line():
    """Shuffled pixels of a sloped line give one open, smooth, evenly stitched stroke."""
    strokes = strokes_from_points(
        shuffled(pixel_line()), spacing=0.005, max_gap=0.002, simplify_tolerance=0.0005
    )
    assert len(strokes) == 1
    points, closed = strokes[0]
    assert not closed
    assert len(corner_indices(points)) == 0
    assert np.all(gaps(points) <= 0.005 + 1e-9)


def test_strokes_from_points_circle_is_closed():
    """Shuffled points around a circle give one loop."""
    angles = np.linspace(0.0, 2 * np.pi, 200, endpoint=False)
    circle = 0.02 * np.column_stack((np.cos(angles), np.sin(angles)))
    strokes = strokes_from_points(
        shuffled(circle), spacing=0.005, max_gap=0.002, simplify_tolerance=0.0002
    )
    assert len(strokes) == 1
    assert strokes[0][1]


def test_strokes_from_points_drops_stray_point():
    """A lone speck far from the line is not stitched."""
    points = np.vstack((pixel_line(), [(0.1, 0.1)]))
    strokes = strokes_from_points(
        shuffled(points), spacing=0.005, max_gap=0.002, simplify_tolerance=0.0005
    )
    assert len(strokes) == 1


def test_strokes_from_points_ordered_with_gap():
    """Ordered points with a 10 mm jump become two strokes."""
    line = np.column_stack((np.linspace(0.0, 0.02, 41), np.zeros(41)))
    points = np.vstack((line, line + (0.03, 0.0)))
    strokes = strokes_from_points(
        points, spacing=0.005, max_gap=0.002, simplify_tolerance=0.0005, ordered=True
    )
    assert len(strokes) == 2


# Below are tests for image mode
def white_picture(height=200, width=200):
    """Return a white BGR picture."""
    return np.full((height, width, 3), 255, dtype=np.uint8)


def test_contour_from_image_rectangle_size_and_center():
    """A 100 x 60 px black box: larger side = size, centered, 5:3 like the box."""
    picture = white_picture()
    picture[40:100, 30:130] = 0
    stroke, closed = contour_from_image(picture, 0.05)
    assert closed
    width, height = np.ptp(stroke, axis=0)
    assert max(width, height) == pytest.approx(0.05)
    assert width / height == pytest.approx(99 / 59)
    np.testing.assert_allclose((stroke.min(axis=0) + stroke.max(axis=0)) / 2, 0.0, atol=1e-12)


def test_contour_from_image_y_points_up():
    """A triangle with its tip at the top of the picture has its tip at +y."""
    picture = white_picture()
    cv2.fillPoly(picture, [np.array([(100, 20), (40, 180), (160, 180)])], (0, 0, 0))
    stroke, _ = contour_from_image(picture, 0.05)
    tip = stroke[np.argmax(stroke[:, 1])]
    assert abs(tip[0]) < 0.002


def test_contour_from_image_keeps_biggest_shape():
    """Of a big and a small blob, the outline is the big one's."""
    picture = white_picture()
    picture[20:120, 20:120] = 0
    picture[150:170, 150:190] = 0
    stroke, _ = contour_from_image(picture, 0.05)
    width, height = np.ptp(stroke, axis=0)
    assert width == pytest.approx(height)


def test_contour_from_image_light_shape_on_dark():
    """A white disk on black is traced as the disk, not the picture's border."""
    picture = np.zeros((200, 200), dtype=np.uint8)
    cv2.circle(picture, (100, 100), 50, 255, -1)
    stroke, _ = contour_from_image(picture, 0.04)
    radii = np.linalg.norm(stroke, axis=1)
    assert radii.max() - radii.min() < 0.002


def test_contour_from_image_transparent_picture():
    """In a transparent picture the opaque part is the shape, whatever its color."""
    picture = np.zeros((100, 100, 4), dtype=np.uint8)
    picture[:, :, :3] = 255
    picture[10:90, 30:70, 3] = 255
    stroke, _ = contour_from_image(picture, 0.06)
    width, height = np.ptp(stroke, axis=0)
    assert height == pytest.approx(0.06)
    assert width < height


def test_contour_from_image_blank_picture():
    """A picture with nothing on it is an error, and so is a bad size."""
    with pytest.raises(ValueError):
        contour_from_image(white_picture(), 0.05)
    picture = white_picture()
    picture[40:100, 30:130] = 0
    with pytest.raises(ValueError):
        contour_from_image(picture, 0.0)


def test_contour_from_image_stitches_within_spacing():
    """The traced outline can be stitched as a loop with no gap longer than the spacing."""
    picture = white_picture()
    cv2.fillPoly(picture, [np.array([(100, 20), (40, 180), (160, 180)])], (0, 0, 0))
    stroke, closed = contour_from_image(picture, 0.05)
    points = resample(as_stroke(stroke), 0.004, closed=closed)
    loop = np.vstack((points, points[:1]))
    assert np.all(gaps(loop) <= 0.004 + 1e-9)


def ring_picture():
    """Return a black ring (40 px hole) on white: a shape with a hole in it."""
    picture = np.full((300, 300), 255, dtype=np.uint8)
    cv2.circle(picture, (150, 150), 120, 0, -1)
    cv2.circle(picture, (150, 150), 40, 255, -1)
    return picture


def u_picture():
    """Return a black U on white: one shape whose rows split in two."""
    picture = white_picture()
    picture[30:170, 30:70] = 0
    picture[30:170, 130:170] = 0
    picture[130:170, 30:170] = 0
    return picture


def test_fill_from_image_is_one_open_stroke_with_short_steps():
    """The fill is one open stroke; no step is longer than a diagonal grid hop."""
    stroke, closed = fill_from_image(u_picture(), 0.05, 0.003)
    assert not closed
    assert np.all(gaps(stroke) <= 0.003 * np.sqrt(2) * 1.05)
    assert np.linalg.norm(stroke[0] - stroke[-1]) >= 0.012


def test_fill_from_image_covers_the_shape():
    """Every point well inside the U has a stitch within one spacing."""
    stroke, _ = fill_from_image(u_picture(), 0.05, 0.003)
    # same placement as the stroke: larger side 0.05 m, centered, +y up
    outline, _ = contour_from_image(u_picture(), 0.05)
    scale = 0.05 / 139.0  # the U is 140 px wide, 139 px between its edge pixels
    rows, cols = np.mgrid[40:160:6, 40:160:6]
    inside = u_picture()[rows, cols, 0] == 0
    targets = np.column_stack((cols[inside] - 99.5, 99.5 - rows[inside])) * scale
    nearest = np.min(np.linalg.norm(targets[:, None, :] - stroke[None, :, :], axis=2), axis=1)
    assert np.all(nearest <= 0.003)
    assert np.ptp(stroke, axis=0) == pytest.approx(np.ptp(outline, axis=0), abs=1e-9)


def test_fill_from_image_leaves_holes_empty():
    """No stitch lands inside the ring's hole, and its edge is stitched."""
    stroke, _ = fill_from_image(ring_picture(), 0.06, 0.003)
    radii = np.linalg.norm(stroke, axis=1)
    hole = 0.06 * 40 / 240
    assert radii.min() >= hole - 0.0005
    assert np.sum(radii < hole + 0.001) > 10


def test_fill_from_image_stays_inside_the_shape():
    """Every stitch of the U lands on the U, not in its gap."""
    stroke, _ = fill_from_image(u_picture(), 0.05, 0.003)
    scale = 0.05 / 139.0
    cols = np.rint(stroke[:, 0] / scale + 99.5).astype(int)
    rows = np.rint(99.5 - stroke[:, 1] / scale).astype(int)
    on_shape = u_picture()[np.clip(rows, 0, 199), np.clip(cols, 0, 199), 0] == 0
    assert on_shape.mean() > 0.97  # edge stitches sit on the boundary pixel


def test_fill_from_image_bad_input():
    """A blank picture, or a size or spacing that is not positive, is an error."""
    with pytest.raises(ValueError):
        fill_from_image(white_picture(), 0.05, 0.003)
    with pytest.raises(ValueError):
        fill_from_image(u_picture(), 0.0, 0.003)
    with pytest.raises(ValueError):
        fill_from_image(u_picture(), 0.05, 0.0)
