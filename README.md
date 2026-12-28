# Color_Detection

Double-click a point in an image to see its closest color name and RGB values. Press Esc to close the window.

```bash
pip install opencv-python pandas
python color_detection.py --image colorpic.jpg
```

The label covers part of the picture. Clicking the label still reads the original image underneath it.

Files:

- `color_detection.py`: the program.
- `colorpic.jpg`: a sample image.
- `colors.csv`: color names with their hex and RGB values. It must stay beside the program. You can run the program from any folder.
- `test_color_detection.py`: tests. Run them with `pip install pytest` and `python -m pytest -q`.
