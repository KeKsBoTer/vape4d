"""Tests for vape4d.render (offline rendering through the Rust extension)."""

import matplotlib
import numpy as np
import pytest

import vape4d

SIZE = 64  # small images keep the tests fast, even on a software renderer


def blob_volume(t: int = 2, n: int = 16) -> np.ndarray:
    """[T, D, H, W] volume: a Gaussian blob whose width changes over time."""
    x = np.linspace(-1, 1, n)
    z, y, x = np.meshgrid(x, x, x, indexing="ij")
    r2 = x**2 + y**2 + z**2
    sigmas = np.linspace(0.3, 0.8, t)
    return np.stack([np.exp(-r2 / (2 * s**2)) for s in sigmas]).astype(np.float32)


@pytest.fixture
def volume() -> np.ndarray:
    return blob_volume()


@pytest.fixture
def cmap():
    return matplotlib.colormaps["viridis"]


def render(volume, cmap, **kwargs):
    kwargs.setdefault("width", SIZE)
    kwargs.setdefault("height", SIZE)
    return vape4d.render(volume, cmap, **kwargs)


# --- output shape and type ---------------------------------------------------


def test_single_time_returns_image(volume, cmap):
    img = render(volume, cmap, time=0.5)
    assert img.shape == (SIZE, SIZE, 4)
    assert img.dtype == np.uint8


@pytest.mark.parametrize(
    "time", [[0.0, 0.5, 1.0], np.array([0.0, 0.5, 1.0])], ids=["list", "ndarray"]
)
def test_multiple_times_return_frames(volume, cmap, time):
    frames = render(volume, cmap, time=time)
    assert frames.shape == (3, SIZE, SIZE, 4)


def test_single_element_list_returns_image(volume, cmap):
    assert render(volume, cmap, time=[0.5]).shape == (SIZE, SIZE, 4)


def test_non_square_shape_is_height_by_width(volume, cmap):
    img = render(volume, cmap, width=96, height=48)
    assert img.shape == (48, 96, 4)
    # the volume is centered, so the image is symmetric left/right and top/bottom
    # (a transposed buffer would break this)
    rgb = img[..., :3].astype(int)
    assert np.abs(rgb - rgb[:, ::-1]).mean() < 2
    assert np.abs(rgb - rgb[::-1, :]).mean() < 2


def test_renders_something(volume, cmap):
    img = render(volume, cmap)
    assert img[..., :3].max() > 0


def test_deterministic(volume, cmap):
    np.testing.assert_array_equal(render(volume, cmap), render(volume, cmap))


def test_default_colormap(volume):
    assert vape4d.render(volume, width=SIZE, height=SIZE).shape == (SIZE, SIZE, 4)


# --- input layouts -----------------------------------------------------------


def test_5d_single_channel_matches_4d(volume, cmap):
    times = [0.0, 1.0]
    np.testing.assert_array_equal(
        render(volume[:, None], cmap, time=times), render(volume, cmap, time=times)
    )


def test_3d_matches_single_timestep(volume, cmap):
    np.testing.assert_array_equal(render(volume[0], cmap), render(volume[:1], cmap))


@pytest.mark.parametrize("dtype", [np.float16, np.float32, np.float64])
def test_dtypes(volume, cmap, dtype):
    np.testing.assert_array_equal(
        render(volume.astype(dtype), cmap), render(volume.astype(np.float16), cmap)
    )


def test_non_contiguous_input(volume, cmap):
    flipped = volume[:, ::-1]
    assert not flipped.flags["C_CONTIGUOUS"]
    np.testing.assert_array_equal(
        render(flipped, cmap), render(np.ascontiguousarray(flipped), cmap)
    )


def test_multiple_channels_rejected(volume, cmap):
    with pytest.raises(ValueError, match="one channel"):
        render(np.stack([volume, volume], axis=1), cmap)


@pytest.mark.parametrize("shape", [(16, 16), (1, 1, 1, 16, 16, 16)])
def test_wrong_ndim_rejected(cmap, shape):
    with pytest.raises(ValueError, match="volume must have shape"):
        render(np.zeros(shape, dtype=np.float32), cmap)


# --- parameters ----------------------------------------------------------------


def test_time_selects_frame(volume, cmap):
    first, last = render(volume, cmap, time=[0.0, 1.0])
    assert not np.array_equal(first, last)


def test_constant_volume_is_time_invariant(cmap):
    static = np.repeat(blob_volume(t=1), 2, axis=0)
    first, last = render(static, cmap, time=[0.0, 1.0])
    np.testing.assert_array_equal(first, last)


def test_background_color(volume, cmap):
    img = render(volume, cmap, background=(1.0, 0.0, 0.0, 1.0))
    # the corners lie outside the projected volume
    for corner in (img[0, 0], img[0, -1], img[-1, 0], img[-1, -1]):
        np.testing.assert_array_equal(corner, [255, 0, 0, 255])


@pytest.mark.parametrize(
    "kwargs",
    [
        {"vmin": 0.5},
        {"vmax": 0.5},
        {"distance_scale": 10.0},
        {"camera_angle": (1.0, 0.5)},
        {"spatial_interpolation": "nearest"},
    ],
    ids=lambda kw: next(iter(kw)),
)
def test_parameter_changes_image(volume, cmap, kwargs):
    assert not np.array_equal(render(volume, cmap), render(volume, cmap, **kwargs))


def test_temporal_interpolation(volume, cmap):
    linear = render(volume, cmap, time=0.4, temporal_interpolation="linear")
    nearest = render(volume, cmap, time=0.4, temporal_interpolation="nearest")
    first = render(volume, cmap, time=0.0)
    assert not np.array_equal(linear, nearest)
    # 0.4 is closer to the first of the two frames
    np.testing.assert_array_equal(nearest, first)


def test_interpolation_is_case_insensitive(volume, cmap):
    np.testing.assert_array_equal(
        render(volume, cmap, spatial_interpolation="Nearest"),
        render(volume, cmap, spatial_interpolation="nearest"),
    )


@pytest.mark.parametrize("arg", ["spatial_interpolation", "temporal_interpolation"])
def test_invalid_interpolation_rejected(volume, cmap, arg):
    with pytest.raises(TypeError, match="Invalid interpolation mode"):
        render(volume, cmap, **{arg: "cubic"})
