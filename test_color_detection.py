import runpy
import sys
from pathlib import Path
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


SCRIPT = Path(__file__).resolve().parent / "color_detection.py"


def double_click(path, *points):
    """Double-click each point in turn, then press Esc. Return every frame shown and label drawn."""
    state = {}
    shown = []
    remaining = list(points)
    idle = [-1]  # One more pass, so the last label is shown.

    def wait(_):
        if not remaining:
            return idle.pop() if idle else 27
        x, y = remaining.pop(0)
        state["callback"](cv2.EVENT_LBUTTONDBLCLK, x, y, 0, None)
        return -1

    with patch.object(sys, "argv", ["color_detection.py", "--image", str(path)]), \
            patch("cv2.namedWindow"), patch("cv2.destroyAllWindows"), \
            patch("cv2.setMouseCallback", side_effect=lambda _, f: state.update(callback=f)), \
            patch("cv2.imshow", side_effect=lambda _, frame: shown.append(frame.copy())), \
            patch("cv2.waitKey", side_effect=wait), \
            patch("cv2.putText", wraps=cv2.putText) as text:
        runpy.run_path(str(SCRIPT), run_name="__main__")
    return shown, [call.args[1] for call in text.call_args_list]


def test_second_click_on_the_label_reads_the_original_image(tmp_path):
    image = np.zeros((200, 800, 3), np.uint8)
    image[:100] = (0, 0, 255)  # Red in OpenCV's blue, green, red order.
    image[100:] = (255, 0, 0)
    path = tmp_path / "two.png"
    cv2.imwrite(str(path), image)
    # The first click is on blue. Its label covers the red area that gets the second click.
    shown, labels = double_click(path, (400, 150), (700, 40))
    assert [label.split(" R=")[1] for label in labels] == ["0 G=0 B=255", "255 G=0 B=0"]
    # Each label is still visible in the window.
    assert shown[-2][40, 700].tolist() == [255, 0, 0] and shown[-1][40, 700].tolist() == [0, 0, 255]


def test_runs_from_another_folder(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    _, labels = double_click(SCRIPT.with_name("colorpic.jpg"), (500, 300))
    assert len(labels) >= 1
