"""
Temple & Webster image classifier for Marpipe (rule v3)
=======================================================

Every image in the feed is put in exactly ONE of three groups:

  1. do_not_use        - measurements, dimension diagrams, badges, headlines or
                         callouts placed beside the product. Text printed on the
                         product itself (art titles, doormats, packaging) is fine.
                         This check runs FIRST, even for white backgrounds.
                         Also close-up crops on a white background (the product
                         runs off the edge of the frame).
  2. white_background  - no text, the whole product is in frame on white.
  3. lifestyle         - everything else (scenes).

Text is found with RapidOCR (an offline text detector + reader bundled with its
models, no API key). See rule v6 below for which text counts.

Modes (set by the workflow):
  python classify_images.py preview            check a random sample only and write
                                               output/preview.csv (nothing else changes)
  python classify_images.py shard I N          check this job's share (1 of N) of the
                                               images that still need checking
  python classify_images.py merge RESULTS_DIR  combine the shard results into the
                                               cache and rebuild the output CSV
  python classify_images.py all                shard 0 of 1 + merge (local testing)

Output: output/image_columns.csv, one row per product, in feed order:
  id,
  white_background_images, lifestyle_images, do_not_use_images   (all images of
      that type, comma-separated, in feed order; each image in only one column)
  img_white_background, img_lifestyle   (just the first image of each type, for
      Marpipe image fields)

Manual fixes: overrides.csv (image_url,category), category = white_background,
lifestyle or do_not_use. Overrides always win.
"""

import csv
import io
import os
import re
import sys
import time
import zlib
import random
import ftplib
import threading
import urllib.parse
from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor

import requests
from PIL import Image

# --------------------------------------------------------------------------
# Settings (environment variables in the workflow file override these)
# --------------------------------------------------------------------------
FEED_URL = os.environ.get("FEED_URL", "").strip()
ID_COLUMN = os.environ.get("ID_COLUMN", "").strip()
IMAGE_COLUMNS = os.environ.get("IMAGE_COLUMNS", "").strip()

MAX_NEW_IMAGES = int(os.environ.get("MAX_NEW_IMAGES", "400000"))  # per job
PROCESSES = int(os.environ.get("PROCESSES", str(os.cpu_count() or 2)))
THREADS_PER_PROCESS = int(os.environ.get("THREADS_PER_PROCESS", "4"))
TIME_BUDGET_MIN = float(os.environ.get("TIME_BUDGET_MIN", "300"))
PREVIEW_SIZE = int(os.environ.get("PREVIEW_SIZE", "300"))
PREVIEW_SEED = os.environ.get("PREVIEW_SEED", "1")

# Text check (rule v6, Dec 2026: text printed ON the product is allowed)
# An image is do_not_use when it has:
#   - a measurement ("120cm", "W270mm", "40x50"), or
#   - 2+ separate numbers (dimension diagrams), or
#   - text OUTSIDE the product: badges ("Trim Kit Only"), headlines and feature callouts
#     placed on the white background next to the product.
# Text on the product itself (art print titles, a doormat or cushion with words,
# packaging, signatures) and text inside room photos is allowed.
OCR_SIDE = int(os.environ.get("OCR_SIDE", "640"))            # image is shrunk to this before reading
MIN_TEXT_SCORE = float(os.environ.get("MIN_TEXT_SCORE", "0.80"))
PRODUCT_MARGIN = 0.02    # the product's outline is widened by 2% before testing text position

# Background check
WHITE_LEVEL = int(os.environ.get("WHITE_LEVEL", "235"))
PALE_LEVEL = int(os.environ.get("PALE_LEVEL", "215"))    # pale grey counts as background...
PALE_TINT = int(os.environ.get("PALE_TINT", "12"))       # ...if it has (almost) no colour
TOUCH_MIN = float(os.environ.get("TOUCH_MIN", "0.70"))   # one side may be touched (legs, shadow)
EDGE_WIDTH = 0.03
THUMB = 256

RULE = "v8"
CORNER = 0.08            # corner squares (8% of width/height)
# Background rule v5 (tuned on the preview, Dec 2026):
#   white_background = the outermost pixels on all four sides are white (BORDER_CLEAN),
#                      i.e. the whole product is in frame, and the edge strips are mostly white
#   close-up crop    = mostly white background but the product runs off the frame
#                      -> do_not_use (Glen's decision), unless both bottom corners are
#                      dark (a floor: that is a room scene -> lifestyle)
BORDER_CLEAN = float(os.environ.get("BORDER_CLEAN", "0.95"))
WHITE_EDGE_MEAN = float(os.environ.get("WHITE_EDGE_MEAN", "0.25"))
CROP_BORDER_MAX = float(os.environ.get("CROP_BORDER_MAX", "0.99"))  # a crop needs one truly white side
CROP_EDGE_MEAN = float(os.environ.get("CROP_EDGE_MEAN", "0.45"))
CROP_EDGE_MAX = float(os.environ.get("CROP_EDGE_MAX", "0.90"))
MEASURE_RE = re.compile(r"\d\s*(mm|cm|m|kg|ml|l|in|°|\"|x\s*\d)\b|\b[whd]\s*\d{2,}", re.I)

ROOT = os.path.dirname(os.path.abspath(__file__))
FEED_FILE = os.path.join(ROOT, "data", "feed.csv")
CACHE_FILE = os.path.join(ROOT, "data", "image_cache.csv")
OVERRIDES_FILE = os.path.join(ROOT, "overrides.csv")
OUTPUT_FILE = os.path.join(ROOT, "output", "image_columns.csv")
SUMMARY_FILE = os.path.join(ROOT, "output", "last_run.txt")
PREVIEW_FILE = os.path.join(ROOT, "output", "preview.csv")
PREVIEW_SUMMARY = os.path.join(ROOT, "output", "preview_summary.txt")
RESULTS_DIR = os.path.join(ROOT, "results")

WHITE, LIFESTYLE, DNU, STUDIO, FAILED = "white_background", "lifestyle", "do_not_use", "studio", "failed"
CATEGORIES = (WHITE, LIFESTYLE, DNU, STUDIO)
# v8 settings
PURE_LEVEL = int(os.environ.get("PURE_LEVEL", "248"))     # studio white is (almost) 255; room walls are not
STUDIO_MAX_SD = float(os.environ.get("STUDIO_MAX_SD", "20"))
STUDIO_MAX_BRIGHT = float(os.environ.get("STUDIO_MAX_BRIGHT", "200"))
CACHE_FIELDS = ["image_url", "category", "reason", "edges", "borders", "corners", "text", "rule", "checked_at"]

ID_GUESSES = ["id", "sku", "product_id", "item_id", "g:id"]
MAIN_IMAGE_GUESSES = ["image_link", "image_url", "image", "g:image_link", "main_image"]
EXTRA_IMAGE_GUESSES = ["additional_image_link", "additional_image_links", "additional_images",
                       "g:additional_image_link"]

csv.field_size_limit(min(sys.maxsize, 2**31 - 1))


# --------------------------------------------------------------------------
# Feed
# --------------------------------------------------------------------------
def download_feed():
    if not FEED_URL:
        sys.exit("FEED_URL secret is not set. Add it under Settings -> Secrets and variables -> Actions.")
    os.makedirs(os.path.dirname(FEED_FILE), exist_ok=True)
    scheme = FEED_URL.split("://", 1)[0].lower()
    if scheme in ("http", "https"):
        r = requests.get(FEED_URL, timeout=300)
        r.raise_for_status()
        with open(FEED_FILE, "wb") as f:
            f.write(r.content)
        return
    if scheme != "ftp":
        sys.exit("FEED_URL must start with ftp://, http:// or https://")
    # Parse by hand so passwords containing / # % : ; [ { < etc. can be pasted as-is
    rest = FEED_URL[len("ftp://"):]
    creds, _, hostpath = rest.rpartition("@")
    user, _, pwd = creds.partition(":")
    user = user or "anonymous"
    hostport, _, path = hostpath.partition("/")
    path = "/" + path
    host, _, port = hostport.partition(":")
    print("Downloading feed from FTP")  # host and user deliberately not printed: logs of a public repo are public
    last_err = None
    for attempt in range(3):
        try:
            with ftplib.FTP() as ftp:
                ftp.connect(host, int(port) if port else 21, timeout=120)
                ftp.login(user, pwd)
                ftp.set_pasv(True)
                with open(FEED_FILE, "wb") as f:
                    ftp.retrbinary(f"RETR {path}", f.write)
            return
        except ftplib.all_errors as e:
            last_err = e
            print(f"  FTP attempt {attempt + 1} failed: {e}")
            time.sleep(10)
    sys.exit(f"Could not download the feed from FTP: {last_err}")


def read_feed():
    with open(FEED_FILE, "rb") as f:
        text = f.read().decode("utf-8-sig", errors="replace")
    # Pick the delimiter from the header line only, then read with standard CSV quoting
    # so descriptions containing line breaks stay inside their own row.
    header = text.split("\n", 1)[0]
    delim = max([",", "\t", "|", ";"], key=header.count)
    rows = list(csv.DictReader(io.StringIO(text, newline=""), delimiter=delim))
    if not rows:
        sys.exit("The feed downloaded but contains no rows.")
    return rows, list(rows[0].keys())


def pick_columns(headers):
    lower = {h.lower().strip(): h for h in headers}
    id_col = ID_COLUMN or next((lower[g] for g in ID_GUESSES if g in lower), None)
    if not id_col or id_col not in headers:
        sys.exit(f"Could not find the ID column. Set ID_COLUMN. Columns are: {headers}")
    if IMAGE_COLUMNS:
        img_cols = [c.strip() for c in IMAGE_COLUMNS.split(",") if c.strip()]
    else:
        img_cols = [lower[g] for g in MAIN_IMAGE_GUESSES + EXTRA_IMAGE_GUESSES if g in lower]
        for h in headers:
            hl = h.lower()
            if h not in img_cols and "image" in hl and ("link" in hl or "url" in hl):
                img_cols.append(h)
    missing = [c for c in img_cols if c not in headers]
    if not img_cols or missing:
        sys.exit(f"Could not find the image columns {missing or ''}. Set IMAGE_COLUMNS. Columns are: {headers}")
    print(f"ID column: {id_col} | image columns: {img_cols}")
    return id_col, img_cols


def split_urls(value):
    if not value:
        return []
    value = value.strip()
    for sep in ["|", ";", "\n", " ,", ", "]:
        value = value.replace(sep, ",")
    return [p.strip() for p in value.split(",") if p.strip().lower().startswith(("http://", "https://"))]


def images_per_row(rows, img_cols):
    out = []
    for row in rows:
        urls = []
        for col in img_cols:
            for u in split_urls(row.get(col, "")):
                if u not in urls:
                    urls.append(u)
        out.append(urls)
    return out


def load_feed():
    download_feed()
    rows, headers = read_feed()
    id_col, img_cols = pick_columns(headers)
    row_images = images_per_row(rows, img_cols)
    all_urls = list(dict.fromkeys(u for urls in row_images for u in urls))
    return rows, id_col, row_images, all_urls


# --------------------------------------------------------------------------
# Cache and overrides
# --------------------------------------------------------------------------
def load_cache():
    cache = {}
    if os.path.exists(CACHE_FILE):
        with open(CACHE_FILE, newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                cache[r["image_url"]] = r
    return cache


def save_cache(cache):
    os.makedirs(os.path.dirname(CACHE_FILE), exist_ok=True)
    tmp = CACHE_FILE + ".tmp"
    with open(tmp, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=CACHE_FIELDS)
        w.writeheader()
        for url in sorted(cache):
            w.writerow({k: cache[url].get(k, "") for k in CACHE_FIELDS})
    os.replace(tmp, CACHE_FILE)


def load_overrides():
    out = {}
    if os.path.exists(OVERRIDES_FILE):
        with open(OVERRIDES_FILE, newline="", encoding="utf-8-sig") as f:
            for r in csv.DictReader(f):
                url = (r.get("image_url") or "").strip()
                cat = (r.get("category") or "").strip().lower().replace(" ", "_").replace("-", "_")
                if cat == "do_not_use_images":
                    cat = DNU
                if url and cat in CATEGORIES:
                    out[url] = cat
    return out


def needs_check(url, cache, overrides):
    if url in overrides:
        return False
    c = cache.get(url)
    return c is None or c.get("category") == FAILED or c.get("rule") != RULE


# --------------------------------------------------------------------------
# Image checks (run inside worker processes)
# --------------------------------------------------------------------------
_ocr = None
_local = threading.local()


def _init_worker():
    global _ocr
    import logging
    logging.disable(logging.WARNING)
    from rapidocr_onnxruntime import RapidOCR
    _ocr = RapidOCR(use_cls=False, det_limit_side_len=OCR_SIDE, det_limit_type="max",
                    max_side_len=OCR_SIDE, intra_op_num_threads=1, inter_op_num_threads=1)


def _session():
    s = getattr(_local, "s", None)
    if s is None:
        s = requests.Session()
        s.headers["User-Agent"] = "Mozilla/5.0 (Marpipe image classifier)"
        _local.s = s
    return s


def flatten_on_white(img):
    if img.mode in ("RGBA", "LA") or (img.mode == "P" and "transparency" in img.info):
        rgba = img.convert("RGBA")
        bg = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
        return Image.alpha_composite(bg, rgba).convert("RGB")
    return img.convert("RGB")


def product_box(small, text_boxes):
    """Bounding box (x0, y0, x1, y1) of the largest non-white object, ignoring the text."""
    import numpy as np
    import cv2
    a = np.asarray(small)
    mask = (a < WHITE_LEVEL).any(axis=2).astype(np.uint8)
    for x0, y0, x1, y1 in text_boxes:
        mask[max(0, y0 - 2):y1 + 2, max(0, x0 - 2):x1 + 2] = 0
    mask = cv2.dilate(mask, np.ones((7, 7), np.uint8))
    # fill enclosed areas so a frame counts together with everything inside it
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    mask = np.zeros_like(mask)
    cv2.drawContours(mask, contours, -1, 1, thickness=-1)
    n, _, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if n <= 1:
        return None
    i = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    x, y, w, h = stats[i, :4]
    mx, my = PRODUCT_MARGIN * a.shape[1], PRODUCT_MARGIN * a.shape[0]
    return (x - mx, y - my, x + w + mx, y + h + my)


def find_text(img):
    """Return (do_not_use, description of the text found)."""
    import numpy as np  # noqa
    small = img.copy()
    small.thumbnail((OCR_SIDE, OCR_SIDE))
    arr = np.asarray(small)[:, :, ::-1].copy()  # RGB -> BGR
    result, _ = _ocr(arr, use_cls=False)
    pieces = []  # (text, height share, box)
    for box, txt, score in result or []:
        txt = (txt or "").strip()
        alnum = len(re.findall(r"[A-Za-z0-9]", txt))
        if float(score) < MIN_TEXT_SCORE or alnum < 2:
            continue
        xs, ys = [p[0] for p in box], [p[1] for p in box]
        pieces.append((txt, (max(ys) - min(ys)) / small.size[1],
                       (int(min(xs)), int(min(ys)), int(max(xs)), int(max(ys)))))
    if not pieces:
        return False, ""
    numbers = [t for t, _, _ in pieces if re.fullmatch(r"[\d\s.,()°x×-]+", t) and len(re.findall(r"\d", t)) >= 2]
    # a clock face only shows 1-12: not a dimension diagram
    ints = [int(x) for t in numbers for x in re.findall(r"\d+", t)]
    if ints and all(i <= 12 for i in ints):
        numbers = []
    pbox = product_box(small, [b for _, _, b in pieces])
    outside = []
    for t, _, (x0, y0, x1, y1) in pieces:
        if len(re.findall(r"[A-Za-z0-9]", t)) < 3 and not re.search(r"\d\d", t):
            continue
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        if (pbox is None or not (pbox[0] <= cx <= pbox[2] and pbox[1] <= cy <= pbox[3])) \
                and on_badge(np.asarray(small), (x0, y0, x1, y1)):
            outside.append(t)   # text on a coloured box beside the product ("Trim Kit Only")
    dnu = bool(any(MEASURE_RE.search(t) for t, _, _ in pieces) or len(numbers) >= 2 or outside)
    desc = " | ".join(f"{t} ({h:.1%}{', outside' if t in outside else ''})" for t, h, _ in pieces)
    return dnu, desc


def on_badge(a, box):
    """True if the text sits on a solid coloured (non-white) box."""
    import numpy as np
    x0, y0, x1, y1 = box
    pad = max(3, int((y1 - y0) * 0.6))
    H, W = a.shape[:2]
    X0, Y0, X1, Y1 = max(0, x0 - pad), max(0, y0 - pad), min(W, x1 + pad), min(H, y1 + pad)
    region = a[Y0:Y1, X0:X1].reshape(-1, 3).astype(int)
    inner = np.zeros((Y1 - Y0, X1 - X0), bool)
    inner[max(0, y0 - Y0):y1 - Y0, max(0, x0 - X0):x1 - X0] = True
    ring = region[~inner.reshape(-1)]
    if len(ring) < 20:
        return False
    med = np.median(ring, axis=0)
    close = (np.abs(ring - med).max(axis=1) <= 40).mean()   # share of the ring in the box colour
    return med.min() < 225 and close >= 0.6


def is_background(r, g, b):
    """Pure white, or a pale colourless grey (light studio backdrops, soft shadows)."""
    lo, hi = min(r, g, b), max(r, g, b)
    return lo >= WHITE_LEVEL or (lo >= PALE_LEVEL and hi - lo <= PALE_TINT)


def edge_white_shares(img):
    img = img.copy()
    img.thumbnail((THUMB, THUMB))
    w, h = img.size
    ew, eh = max(1, round(w * EDGE_WIDTH)), max(1, round(h * EDGE_WIDTH))
    px = img.load()

    def share(x0, y0, x1, y1):
        total = white = 0
        for y in range(y0, y1):
            for x in range(x0, x1):
                r, g, b = px[x, y]
                total += 1
                if is_background(r, g, b):
                    white += 1
        return white / total if total else 0

    edges = [share(0, 0, w, eh), share(0, h - eh, w, h), share(0, 0, ew, h), share(w - ew, 0, w, h)]
    cw, ch = max(1, round(w * CORNER)), max(1, round(h * CORNER))
    corners = [share(0, 0, cw, ch), share(w - cw, 0, w, ch), share(0, h - ch, cw, h), share(w - cw, h - ch, w, h)]
    # outermost 2 pixel rows/columns: does the product run off the frame?
    borders = [share(0, 0, w, 2), share(0, h - 2, w, h), share(0, 0, 2, h), share(w - 2, 0, w, h)]

    def stats(x0, y0, x1, y1):
        """(share of pure studio white, mean grey level, spread, colourfulness)"""
        n = pure = 0
        vals, tint = [], 0
        for y in range(y0, y1):
            for x in range(x0, x1):
                r, g, b = px[x, y]
                n += 1
                if min(r, g, b) >= PURE_LEVEL:
                    pure += 1
                vals.append((r + g + b) / 3)
                tint += max(r, g, b) - min(r, g, b)
        m = sum(vals) / n
        sd = (sum((v - m) ** 2 for v in vals) / n) ** 0.5
        return pure / n, m, sd, tint / n

    edge_stats = [stats(0, 0, w, eh), stats(0, h - eh, w, h), stats(0, 0, ew, h), stats(w - ew, 0, w, h)]
    border_stats = [stats(0, 0, w, 2), stats(0, h - 2, w, h), stats(0, 0, 2, h), stats(w - 2, 0, w, h)]
    return edges, corners, borders, edge_stats, border_stats


def is_studio(border_stats):
    """Plain dark or grey studio backdrop: all four sides one even, colourless tone."""
    means = [m for _, m, _, _ in border_stats]
    return (all(sd <= STUDIO_MAX_SD for _, _, sd, _ in border_stats)
            and all(t <= 15 for _, _, _, t in border_stats)
            and max(means) - min(means) <= 45
            and sum(means) / 4 < STUDIO_MAX_BRIGHT)


def is_band(borders):
    """White bars on two opposite sides, product running evenly to the other two
    (panoramic art, canvases, runners). Not a crop."""
    t, b, l, r = borders
    if t >= BORDER_CLEAN and b >= BORDER_CLEAN and l < BORDER_CLEAN and r < BORDER_CLEAN:
        return abs(l - r) <= 0.1
    if l >= BORDER_CLEAN and r >= BORDER_CLEAN and t < BORDER_CLEAN and b < BORDER_CLEAN:
        return abs(t - b) <= 0.1
    return False


def classify(url):
    last = None
    for attempt in range(3):
        try:
            r = _session().get(url, timeout=30)
            if r.status_code == 404:
                return {"image_url": url, "category": FAILED, "edges": "", "text": "404"}
            r.raise_for_status()
            img = Image.open(io.BytesIO(r.content))
            img.draft("RGB", (1024, 1024))
            img = flatten_on_white(img)
            shares, corners, borders, edge_stats, border_stats = edge_white_shares(img)
            pure_edges = [p for p, _, _, _ in edge_stats]
            pure_borders = [p for p, _, _, _ in border_stats]
            mean_edge = sum(shares) / 4
            has_text, text = find_text(img)             # 1. text check first
            if has_text:
                cat, reason = DNU, "text"
            elif sum(x >= BORDER_CLEAN for x in borders) >= 3 and min(borders) >= TOUCH_MIN \
                    and mean_edge >= WHITE_EDGE_MEAN:
                cat, reason = WHITE, "whole product on white"
            elif is_band(borders):
                cat, reason = WHITE, "edge-to-edge product on white"
            elif sum(pure_edges) / 4 >= CROP_EDGE_MEAN and max(pure_edges) >= CROP_EDGE_MAX \
                    and max(pure_borders) >= CROP_BORDER_MAX \
                    and not (corners[2] < 0.5 and corners[3] < 0.5):
                # judged on PURE studio white only, so bright white-walled rooms stay lifestyle
                cat, reason = DNU, "close-up crop on white"
            elif is_studio(border_stats):
                cat, reason = STUDIO, "plain dark or grey studio backdrop"
            else:
                cat, reason = LIFESTYLE, "scene"
            return {"image_url": url, "category": cat, "reason": reason,
                    "edges": "|".join(f"{x:.3f}" for x in shares),
                    "borders": "|".join(f"{x:.2f}" for x in borders),
                    "corners": "|".join(f"{x:.2f}" for x in corners), "text": text[:160]}
        except Exception as e:
            last = e
            time.sleep(2 * (attempt + 1))
    return {"image_url": url, "category": FAILED, "edges": "", "text": f"error: {str(last)[:80]}"}


def classify_chunk(urls):
    with ThreadPoolExecutor(max_workers=THREADS_PER_PROCESS) as pool:
        return list(pool.map(classify, urls))


def run_checks(urls, out_path, start):
    """Check urls in parallel and append results to out_path as they finish."""
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    stamp = time.strftime("%Y-%m-%d")
    fields = CACHE_FIELDS
    new = not os.path.exists(out_path)
    done = 0
    chunks = [urls[i:i + 100] for i in range(0, len(urls), 100)]
    with open(out_path, "a", newline="", encoding="utf-8") as f, \
            ProcessPoolExecutor(max_workers=PROCESSES, initializer=_init_worker) as pool:
        w = csv.DictWriter(f, fieldnames=fields)
        if new:
            w.writeheader()
        pending = []
        it = iter(chunks)
        for _ in range(PROCESSES * 2):
            c = next(it, None)
            if c:
                pending.append(pool.submit(classify_chunk, c))
        while pending:
            fut = pending.pop(0)
            for res in fut.result():
                res.update(rule=RULE, checked_at=stamp)
                w.writerow(res)
                done += 1
            f.flush()
            if done % 2000 < 100:
                print(f"  checked {done}/{len(urls)} ({(time.time() - start) / 60:.1f} min)", flush=True)
            if (time.time() - start) / 60 > TIME_BUDGET_MIN:
                print("Time budget reached; the rest will be checked on the next run.")
                for p in pending:
                    p.cancel()
                break
            c = next(it, None)
            if c:
                pending.append(pool.submit(classify_chunk, c))
    return done


# --------------------------------------------------------------------------
# Modes
# --------------------------------------------------------------------------
def mode_shard(index, total):
    start = time.time()
    rows, id_col, row_images, all_urls = load_feed()
    cache, overrides = load_cache(), load_overrides()
    todo = [u for u in all_urls if needs_check(u, cache, overrides)]
    mine = [u for u in todo if zlib.crc32(u.encode()) % total == index][:MAX_NEW_IMAGES]
    print(f"{len(all_urls)} unique images, {len(todo)} need checking, this job (shard {index + 1} of {total}) takes {len(mine)}")
    if not mine:
        return
    done = run_checks(mine, os.path.join(RESULTS_DIR, f"results_{index}.csv"), start)
    print(f"Shard {index + 1}/{total}: checked {done} images in {(time.time() - start) / 60:.1f} min")


def mode_merge(results_dir):
    start = time.time()
    rows, id_col, row_images, all_urls = load_feed()
    cache, overrides = load_cache(), load_overrides()
    added = 0
    if os.path.isdir(results_dir):
        for name in sorted(os.listdir(results_dir)):
            if name.endswith(".csv"):
                with open(os.path.join(results_dir, name), newline="", encoding="utf-8") as f:
                    for r in csv.DictReader(f):
                        if r.get("image_url"):
                            cache[r["image_url"]] = r
                            added += 1
    save_cache(cache)

    def category(url):
        if url in overrides:
            return overrides[url]
        c = cache.get(url)
        if c is None or c.get("rule") != RULE:
            return None                     # not checked with the current rule yet
        return c["category"]

    os.makedirs(os.path.dirname(OUTPUT_FILE), exist_ok=True)
    tmp = OUTPUT_FILE + ".tmp"
    n = {"white": 0, "life": 0, "dnu": 0, "studio": 0, "pending": 0}
    with open(tmp, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["id", "main_image_type", "white_background_images", "lifestyle_images",
                    "do_not_use_images", "img_white_background", "img_lifestyle",
                    "studio_images", "img_studio"])
        skipped = 0
        for row, urls in zip(rows, row_images):
            if not urls or not (row.get(id_col) or "").strip():
                skipped += 1            # broken row (e.g. a description split by a line break)
                continue
            groups = {WHITE: [], LIFESTYLE: [], DNU: [], STUDIO: []}
            for u in urls:
                c = category(u)
                if c in groups:
                    groups[c].append(u)
                elif c is None:
                    n["pending"] += 1
            n["white"] += bool(groups[WHITE])
            n["life"] += bool(groups[LIFESTYLE])
            n["dnu"] += bool(groups[DNU])
            n["studio"] += bool(groups[STUDIO])
            main = category(urls[0]) or ""
            w.writerow([row[id_col], main, ",".join(groups[WHITE]), ",".join(groups[LIFESTYLE]),
                        ",".join(groups[DNU]), (groups[WHITE] or [""])[0], (groups[LIFESTYLE] or [""])[0],
                        ",".join(groups[STUDIO]), (groups[STUDIO] or [""])[0]])
    os.replace(tmp, OUTPUT_FILE)

    cats = [category(u) for u in all_urls]
    summary = (
        f"Run finished {time.strftime('%Y-%m-%d %H:%M UTC', time.gmtime())} (rule {RULE})\n"
        f"Products: {len(rows) - skipped}\n"
        f"Unique images: {len(all_urls)} | white background: {cats.count(WHITE)} | "
        f"lifestyle: {cats.count(LIFESTYLE)} | do not use: {cats.count(DNU)} | studio: {cats.count(STUDIO)} | "
        f"failed: {cats.count(FAILED)} | not yet checked with {RULE}: {cats.count(None)}\n"
        f"Products with a white-background image: {n['white']}\n"
        f"Products with a lifestyle image: {n['life']}\n"
        f"Products with a do-not-use image: {n['dnu']}\n"
        f"Products with a studio-backdrop image: {n['studio']}\n"
        f"Images checked this run: {added}\n"
        f"Feed rows skipped (no id or no image link): {skipped}\n"
    )
    with open(SUMMARY_FILE, "w") as f:
        f.write(summary)
    print(summary)


def mode_preview():
    start = time.time()
    rows, id_col, row_images, all_urls = load_feed()
    rnd = random.Random(PREVIEW_SEED)
    sample = rnd.sample(all_urls, min(PREVIEW_SIZE, len(all_urls)))
    if os.path.exists(PREVIEW_FILE):
        os.remove(PREVIEW_FILE)
    run_checks(sample, PREVIEW_FILE, start)
    with open(PREVIEW_FILE, newline="", encoding="utf-8") as f:
        res = list(csv.DictReader(f))
    counts = {c: sum(r["category"] == c for r in res) for c in CATEGORIES + (FAILED,)}
    summary = (f"Preview of {len(res)} random images (rule {RULE}), "
               f"{time.strftime('%Y-%m-%d %H:%M UTC', time.gmtime())}\n"
               + "\n".join(f"{k}: {v}" for k, v in counts.items())
               + f"\nTime: {(time.time() - start) / 60:.1f} min\n")
    with open(PREVIEW_SUMMARY, "w") as f:
        f.write(summary)
    print(summary)


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "all"
    if mode == "preview":
        mode_preview()
    elif mode == "shard":
        mode_shard(int(sys.argv[2]), int(sys.argv[3]))
    elif mode == "merge":
        mode_merge(sys.argv[2] if len(sys.argv) > 2 else RESULTS_DIR)
    elif mode == "all":
        mode_shard(0, 1)
        mode_merge(RESULTS_DIR)
    else:
        sys.exit(f"Unknown mode {mode}")
