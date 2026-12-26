# AWPS-Vision desktop program

Double-click **`AWPS-Vision.bat`**. The window opens at once; the models take a short while to load.
It uses the detector, the text reader and the voices of `..\live_app`. On a new computer, run `..\live_app\setup.bat` once first.
Everything runs on this computer. After setup it needs no internet.

| Screen | What it does |
|---|---|
| Live camera | Start the camera. It reads by itself when the detector sees text; press Space to read at any time. |
| Photos | Add photos (or drop them on the window), see and hear the answer, save the results. Six examples are included. |
| How it works | The 6 steps from picture to sentence, shown on the photo chosen in Photos |
| Results | Detector accuracy per class and the reading test |

White boxes are objects, yellow boxes are text. Unsure text (confidence below 0.75) is never shown or spoken.

- **Saved results** go to `output\<date and time>\`: marked pictures, `results.csv` (opens in Excel) and `results.json`.
- **Finished readings are remembered** in `saved\readings.json`, so a photo opens at once the next time. "Read again" reads it anew.
- **Settings** are the ones in `..\live_app\config.json`.
- **If it does not start**, look in `gui.log`.

| File | What it is |
|---|---|
| `gui.py` | starts everything; serves the page to the window, on this computer only |
| `photos.py`, `live.py`, `voice.py` | the photo list, the camera, the speech |
| `web\` | the page: `index.html`, `app.css`, `app.js`, fonts (open licences inside) |
| `test_gui.py` | quick checks: `python test_gui.py` |

The window is Microsoft Edge without its address bar (Chrome if there is no Edge). Closing it stops the program.
