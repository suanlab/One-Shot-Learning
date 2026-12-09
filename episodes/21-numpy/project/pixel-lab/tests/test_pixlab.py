"""pixel-lab 검사: NumPy 연산이 반복문 · 수학적 성질과 맞는지"""
import numpy as np
import pytest

from pixlab import adjust, color, filters, geometry, io


@pytest.fixture
def img():
    return io.make_sample(48, 64)


def test_sample_shape_and_range(img):
    assert img.shape == (48, 64, 3) and img.dtype == np.float32
    assert 0 <= img.min() and img.max() <= 1


def test_grayscale_weights(img):
    g = adjust.grayscale(img)
    assert g.shape == img.shape[:2]
    assert np.allclose(g[5, 7], 0.299 * img[5, 7, 0] + 0.587 * img[5, 7, 1] + 0.114 * img[5, 7, 2])
    assert np.allclose(adjust.grayscale(np.ones((2, 2, 3), np.float32)), 1)


def test_flip_and_rotate_return_to_start(img):
    assert np.array_equal(geometry.flip_h(geometry.flip_h(img)), img)
    assert np.array_equal(geometry.rotate90(img, 4), img)
    assert geometry.rotate90(img).shape == (64, 48, 3)


def test_flip_is_a_view(img):
    assert np.shares_memory(geometry.flip_h(img), img)


def test_convolve_matches_loop(img):
    k = filters.gaussian_kernel(5, 1.2)
    small = img[:12, :15]
    assert np.allclose(filters.convolve(small, k), filters.convolve_loop(small, k), atol=1e-5)


def test_blur_keeps_flat_image():
    flat = np.full((20, 20, 3), 0.4, np.float32)
    assert np.allclose(filters.blur(flat), 0.4, atol=1e-5)
    assert np.allclose(filters.edges(flat), 0, atol=1e-5)


def test_edges_find_vertical_line():
    a = np.zeros((10, 10), np.float32)
    a[:, 5:] = 1
    e = filters.edges(a)
    assert e[:, 4:6].mean() > 0.5 and e[:, :2].max() < 1e-6


def test_resize_and_mosaic_shapes(img):
    assert geometry.resize_nearest(img, 24, 32).shape == (24, 32, 3)
    assert geometry.mosaic(img, 8).shape == (48, 64, 3)


def test_kmeans_uses_k_colors(img):
    out, centers = color.kmeans_colors(img, k=4)
    assert centers.shape == (4, 3)
    assert len(np.unique(out.reshape(-1, 3), axis=0)) <= 4


def test_equalize_spreads_values(img):
    dark = img * 0.3
    eq = adjust.equalize(dark)
    assert eq.max() > 0.95 and adjust.grayscale(dark).max() < 0.4
