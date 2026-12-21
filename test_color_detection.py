import runpy
import sys
from unittest.mock import patch

import cv2
import numpy as np
import pytest


def run(path):
    with patch.object(sys, "argv", ["color_detection.py", "--image", str(path)]):
        runpy.run_path("color_detection.py", run_name="__main__")


def test_bad_file_never_opens_a_window(tmp_path):
    path = tmp_path / "bad.png"
    path.write_bytes(b"invalid image")
    with patch("cv2.namedWindow") as window, pytest.raises(SystemExit) as error:
        run(path)
    assert error.value.code == 2
    window.assert_not_called()


@pytest.mark.parametrize("value", [np.empty((0, 0)), cv2.error("decode")])
def test_empty_or_failed_decode(value):
    with patch("cv2.imread", side_effect=[value]), pytest.raises(SystemExit) as error:
        run("image.jpg")
    assert error.value.code == 2


def test_display_error_is_controlled():
    with patch("cv2.namedWindow", side_effect=cv2.error("display")), pytest.raises(SystemExit) as error:
        run("colorpic.jpg")
    assert error.value.code == 2


def test_valid_sample_can_exit():
    with patch("cv2.namedWindow"), patch("cv2.setMouseCallback"), patch("cv2.imshow") as show, patch("cv2.waitKey", return_value=27):
        run("colorpic.jpg")
    show.assert_called_once()
