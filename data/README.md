# Data provenance

These tables and feature arrays come from the four capture analyses for the course report. Original screenshots and game journals are held separately. The reported repeatability starts at the image measurement stage described below.

| Folder | Measurement and validation provenance |
|---|---|
| `stars` | Thirteen September 22 views at twelve systems. Descriptor arrays and paired system errors from the geometric revisit. Reference calibration arrays retain focal lengths and rotations only. The density and nine-view files contain saved summary results from separate experiments. |
| `black_hole` | Fifty-seven sets of pooled forward-image features from the November 5–14 capture campaign with provisional locations and session labels. `predictions.csv` contains the scored 57-position runs. `shell.json` and `volumetric.json` identify their own held-out groups and metrics. |
| `moon` | Forty images from the November 4 and 6 lunar passes. Limb fits, star matches, HUD labels and scored targets come from the moon analysis. The terrain control reuses the independent limb calibration and reports whether each target was localized. |
| `orbits` | Three November observing stops. The A and BC tables contain the accepted points from image registration. The preliminary start encodes the original single-planet and secondary-planet fits. The journal reference is used after fitting. Alternative scale fits are recorded in `scale_controls.csv`. |

Typical stored arrays use `float32` for features and `float64` for geometry. NumPy arrays use the compressed NPZ format. CSV distances use units in column names.
