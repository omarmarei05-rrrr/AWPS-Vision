"""AWPS object detection package.

Pure Python at import time: no camera, audio, torch or ultralytics imports happen here, so the
package imports cleanly on the laptop and on Colab. Hardware and model
backends are imported lazily inside the classes that need them.
"""

__version__ = "0.1.0"
