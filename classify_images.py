"""
Temple & Webster image classifier for Marpipe (rule v3)
=======================================================

Every image in the feed is put in exactly ONE of three groups:

  1. do_not_use        - the image shows readable text: words, measurements,
                         dimension diagrams, infographics, captions, badges.
                         This check runs FIRST, even for white backgrounds.
  2. white_background  - no text, and the edges of the photo are mostly white.
  3. lifestyle         - no text, and the edges are not mostly white.

Text is found with RapidOCR (an offline text detector + reader bundled with its
models, no API key). A hit needs at least MIN_TEXT_CHARS letters/digits read with
confidence >= MIN_TEXT_SCORE, which filters out patterns (rugs, wallpaper) that
look a little like text.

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

# Text check
OCR_SIDE = int(os.environ.get("OCR_SIDE", "640"))            # image is shrunk to this before reading
MIN_TEXT_SCORE = float(os.environ.get("MIN_TEXT_SCORE", "0.80"))
MIN_TEXT_CHARS = int(os.environ.get("MIN_TEXT_CHARS", "2"))

# Background check (rule v2, tuned on a visual check of real T&W images)
WHITE_LEVEL = int(os.environ.get("WHITE_LEVEL", "235"))
EDGE_MEAN = float(os.environ.get("EDGE_MEAN", "0.70"))
EDGE_MAX = float(os.environ.get("EDGE_MAX", "0.90"))
EDGE_WIDTH = 0.03
THUMB = 256

RULE = "v3"

ROOT = os.path.dirname(os.path.abspath(__file__))
FEED_FILE = os.path.join(ROOT, "data", "feed.csv")
CACHE_FILE = os.path.join(ROOT, "data", "image_cache.csv")
OVERRIDES_FILE = os.path.join(ROOT, "overrides.csv")
OUTPUT_FILE = os.path.join(ROOT, "output", "image_columns.csv")
SUMMARY_FILE = os.path.join(ROOT, "output", "last_run.txt")
PREVIEW_FILE = os.path.join(ROOT, "output", "preview.csv")
PREVIEW_SUMMARY = os.path.join(ROOT, "output", "preview_summary.txt")
RESULTS_DIR = os.path.join(ROOT, "results")

WHITE, LIFESTYLE, DNU, FAILED = "white_background", "lifestyle", "do_not_use", "failed"
CATEGORIES = (WHITE, LIFESTYLE, DNU)
CACHE_FIELDS = ["image_url", "category", "edges", "text", "rule", "checked_at"]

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
    try:
        dialect = csv.Sniffer().sniff(text[:20000], delimiters=",\t|;")
    except csv.Error:
        dialect = csv.excel
    rows = list(csv.DictReader(io.StringIO(text), dialect=dialect))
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
    _ocr = RapidOCR(params={
        "Global.use_cls": False,
        "Global.max_side_len": OCR_SIDE,
        "Det.limit_side_len": OCR_SIDE,
        "Det.limit_type": "max",
        "Global.intra_op_num_threads": 1,
        "Global.inter_op_num_threads": 1,
    })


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


def find_text(img):
    """Return the readable text found in the image ('' if none)."""
    import numpy as np
    small = img.copy()
    small.thumbnail((OCR_SIDE, OCR_SIDE))
    arr = np.asarray(small)[:, :, ::-1].copy()  # RGB -> BGR
    result, _ = _ocr(arr)
    hits = []
    for box, txt, score in result or []:
        chars = len(re.findall(r"[A-Za-z0-9]", txt or ""))
        if float(score) >= MIN_TEXT_SCORE and chars >= MIN_TEXT_CHARS:
            hits.append(txt.strip())
    return " | ".join(hits)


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
                if r >= WHITE_LEVEL and g >= WHITE_LEVEL and b >= WHITE_LEVEL:
                    white += 1
        return white / total if total else 0

    return [share(0, 0, w, eh), share(0, h - eh, w, h), share(0, 0, ew, h), share(w - ew, 0, w, h)]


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
            shares = edge_white_shares(img)
            edges = "|".join(f"{x:.3f}" for x in shares)
            text = find_text(img)                       # 1. text check first
            if text:
                cat = DNU
            elif sum(shares) / 4 >= EDGE_MEAN and max(shares) >= EDGE_MAX:
                cat = WHITE                             # 2. background check
            else:
                cat = LIFESTYLE
            return {"image_url": url, "category": cat, "edges": edges, "text": text[:120]}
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
    n = {"white": 0, "life": 0, "dnu": 0, "pending": 0}
    with open(tmp, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["id", "white_background_images", "lifestyle_images", "do_not_use_images",
                    "img_white_background", "img_lifestyle"])
        for row, urls in zip(rows, row_images):
            groups = {WHITE: [], LIFESTYLE: [], DNU: []}
            for u in urls:
                c = category(u)
                if c in groups:
                    groups[c].append(u)
                elif c is None:
                    n["pending"] += 1
            n["white"] += bool(groups[WHITE])
            n["life"] += bool(groups[LIFESTYLE])
            n["dnu"] += bool(groups[DNU])
            w.writerow([row[id_col], ",".join(groups[WHITE]), ",".join(groups[LIFESTYLE]),
                        ",".join(groups[DNU]), (groups[WHITE] or [""])[0], (groups[LIFESTYLE] or [""])[0]])
    os.replace(tmp, OUTPUT_FILE)

    cats = [category(u) for u in all_urls]
    summary = (
        f"Run finished {time.strftime('%Y-%m-%d %H:%M UTC', time.gmtime())} (rule {RULE})\n"
        f"Products: {len(rows)}\n"
        f"Unique images: {len(all_urls)} | white background: {cats.count(WHITE)} | "
        f"lifestyle: {cats.count(LIFESTYLE)} | do not use: {cats.count(DNU)} | "
        f"failed: {cats.count(FAILED)} | not yet checked with {RULE}: {cats.count(None)}\n"
        f"Products with a white-background image: {n['white']}\n"
        f"Products with a lifestyle image: {n['life']}\n"
        f"Products with a do-not-use image: {n['dnu']}\n"
        f"Images checked this run: {added}\n"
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
