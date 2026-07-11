import numpy as np
import pandas as pd
import pytest

from neural_debris.submission import build_submission, decode_predictions, encode_predictions, validate_submission


def test_box_clipping_and_round_trip():
    encoded = encode_predictions(np.array([[-2, 10, 20, 1030]], dtype=float), np.array([0.75]))
    decoded = decode_predictions(encoded)
    assert decoded.tolist() == [[0.75, 0.0, 10.0, 20.0, 1014.0]]


def test_empty_predictions_use_single_space():
    assert encode_predictions(np.empty((0, 4)), np.empty(0)) == " "
    assert decode_predictions(" ").shape == (0, 5)


def test_submission_contract():
    frame = build_submission([
        {"image_id": "1", "prediction_string": " "},
        {"image_id": "2", "prediction_string": "0.5 1 2 3 4"},
    ])
    validate_submission(frame, ["1", "2"])


def test_invalid_prediction_group_is_rejected():
    frame = pd.DataFrame({"id": [0], "image_id": ["1"], "prediction_string": ["0.5 1"]})
    with pytest.raises(ValueError):
        validate_submission(frame, ["1"])

