# Temple & Webster image columns for Marpipe

GitHub Actions downloads the feed from FTP every day and puts every product image
into exactly one of three groups:

1. **do_not_use**: the image shows readable text (measurements, dimension
   diagrams, infographics, captions, badges, logos). This check runs first, even
   for white backgrounds.
2. **white_background**: no text, and the edges of the photo are mostly white.
3. **lifestyle**: no text, and the edges are not mostly white.

Output: https://raw.githubusercontent.com/YOUR-USERNAME/YOUR-REPO/main/output/image_columns.csv

| column | contents |
|---|---|
| id | product id from the feed |
| white_background_images | all white-background images, comma-separated, feed order |
| lifestyle_images | all lifestyle images |
| do_not_use_images | all images with text / diagrams / infographics |
| img_white_background | first white-background image (single URL for Marpipe image fields) |
| img_lifestyle | first lifestyle image |

## Running it
- **Actions → Update image columns → Run workflow**
  - `preview` (default): checks 300 random images only and writes
    `output/preview.csv`. Nothing else changes.
  - `full`: updates the feed columns. It is split over 10 parallel jobs.
- Runs `full` automatically every day at 13:00 UTC (midnight Sydney in summer).

## Fixing a wrong call
Add a line to `overrides.csv`: `image_url,category`, where category is
`white_background`, `lifestyle` or `do_not_use`.

## How the checks work
- Text: RapidOCR (offline, no API key). An image counts as having text when at
  least 2 letters or digits are read with confidence >= 0.80.
- Background: the share of near-white pixels is measured along each of the four
  edges. White background = an average of at least 0.70 AND at least one edge
  at 0.90 or above.
- Every image's result is stored in `data/image_cache.csv` (category, edge
  scores, the text that was read).
