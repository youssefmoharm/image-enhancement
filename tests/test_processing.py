"""Checks that each technique does what its name says."""
import numpy as np

import server


def test_histogram_equalization_stretches_contrast(low_contrast_rgb):
    out = server.histogram_equalization(low_contrast_rgb)
    assert out.shape == low_contrast_rgb.shape
    assert np.ptp(out) > np.ptp(low_contrast_rgb) * 3


def test_gaussian_blur_reduces_variance(low_contrast_rgb):
    assert server.gaussian_blur(low_contrast_rgb).std() < low_contrast_rgb.std()


def test_sharpen_increases_local_contrast(low_contrast_rgb):
    blurred = server.gaussian_blur(low_contrast_rgb)
    assert server.sharpen(blurred).std() > blurred.std()


def test_edge_detection_finds_a_square_outline():
    img = np.zeros((50, 50, 3), np.uint8)
    img[15:35, 15:35] = 255
    edges = server.edge_detection(img)[:, :, 0]
    assert edges[15, 25] == 255 or edges[14, 25] == 255  # on the border
    assert edges[25, 25] == 0  # flat interior
    assert edges[2, 2] == 0  # flat background


def test_complement_inverts():
    img = np.array([[[0, 128, 255]]], np.uint8)
    assert server.complement(img).tolist() == [[[255, 127, 0]]]


def test_noise_then_denoise_recovers_image():
    clean = np.full((80, 80, 3), 120, np.uint8)
    noisy = server.salt_and_pepper(clean, amount=0.05, seed=1)
    assert (noisy != clean).any()
    restored = server.denoise(noisy)
    assert np.abs(restored.astype(int) - clean).mean() < np.abs(noisy.astype(int) - clean).mean() / 5


def test_every_technique_keeps_shape(low_contrast_rgb):
    for name, fn in server.TECHNIQUES.items():
        assert fn(low_contrast_rgb).shape == low_contrast_rgb.shape, name
