"""Unit tests for the pattern library, motion_planning/pattern.py."""

import numpy as np
import pytest

from motion_planning.pattern import as_stroke, stroke_length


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
