# Temple & Webster image columns for Marpipe

GitHub Actions downloads the feed from FTP every day, sorts each image into
white background or lifestyle, and publishes:

https://raw.githubusercontent.com/YOUR-USERNAME/YOUR-REPO/main/output/image_columns.csv

Columns: id, img_white_background, img_lifestyle (first image of each type, in feed order).

- How the check works: an image counts as white background when at least 90% of
  the pixels along each of its four edges are near-white (or transparent).
  Anything else is lifestyle.
- Fix a wrong call: add a line to overrides.csv: image_url,white_background (or lifestyle).
- Every image result: data/image_cache.csv (edge_white_min shows how white the
  least-white edge was; values near 0.9 are borderline).
- Last run summary: output/last_run.txt
- Settings (thresholds, column names): top of classify_images.py, or env lines in the workflow.
