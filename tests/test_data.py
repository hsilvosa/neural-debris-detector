import numpy as np

from neural_debris.data import normalize_image


def test_uint16_normalization_and_channel_expansion():
    image = np.array([[0, 65535]], dtype=np.uint16)
    result = normalize_image(image)
    assert result.shape == (1, 2, 3)
    assert result.dtype == np.float32
    assert np.all(result[0, 0] == 0)
    assert np.all(result[0, 1] == 255)


def test_float_unit_range_is_scaled():
    result = normalize_image(np.array([[0.5]], dtype=np.float32))
    assert np.allclose(result, 127.5)

