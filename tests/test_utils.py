"""Tests for the colormap helpers in vape4d.utils."""

import matplotlib
import numpy as np
import pytest
from matplotlib.colors import Colormap, LinearSegmentedColormap, ListedColormap

from vape4d.utils import diverging_alpha, linear_increasing_alpha

LISTED = "viridis"
SEGMENTED = "coolwarm"


def alpha(cmap, x):
    return cmap(np.asarray(x, dtype=float))[..., 3]


@pytest.mark.parametrize("name", [LISTED, SEGMENTED])
def test_diverging_alpha(name):
    cmap = diverging_alpha(matplotlib.colormaps[name])
    a = alpha(cmap, [0.0, 0.5, 1.0])
    assert a[0] == pytest.approx(1.0, abs=0.01)
    assert a[1] == pytest.approx(0.0, abs=0.01)
    assert a[2] == pytest.approx(1.0, abs=0.01)


@pytest.mark.parametrize("name", [LISTED, SEGMENTED])
def test_linear_increasing_alpha(name):
    cmap = linear_increasing_alpha(matplotlib.colormaps[name])
    x = np.linspace(0, 1, 11)
    np.testing.assert_allclose(alpha(cmap, x), x, atol=0.01)


@pytest.mark.parametrize("name", [LISTED, SEGMENTED])
def test_colors_unchanged(name):
    original = matplotlib.colormaps[name]
    x = np.linspace(0, 1, 11)
    for fn in (diverging_alpha, linear_increasing_alpha):
        np.testing.assert_allclose(fn(original)(x)[:, :3], original(x)[:, :3])


@pytest.mark.parametrize("name", [LISTED, SEGMENTED])
@pytest.mark.parametrize("fn", [diverging_alpha, linear_increasing_alpha])
def test_registered_colormap_not_modified(fn, name):
    # matplotlib.colormaps[...] hands out shallow copies, so a helper that mutates
    # the color data in place would change the globally registered colormap.
    # Compare fresh copies: an already evaluated colormap caches its lookup table.
    x = np.linspace(0, 1, 11)
    before = matplotlib.colormaps[name](x)
    for _ in range(2):
        fn(matplotlib.colormaps[name])
    np.testing.assert_array_equal(matplotlib.colormaps[name](x), before)


@pytest.mark.parametrize("fn", [diverging_alpha, linear_increasing_alpha])
def test_unsupported_colormap_type(fn):
    class Custom(Colormap):
        pass

    with pytest.raises(TypeError):
        fn(Custom("custom"))


def test_fixture_types():
    # guard against matplotlib changing the type of the colormaps used above
    assert isinstance(matplotlib.colormaps[LISTED], ListedColormap)
    assert isinstance(matplotlib.colormaps[SEGMENTED], LinearSegmentedColormap)
