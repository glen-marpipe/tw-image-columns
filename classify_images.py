"""
Temple & Webster image classifier for Marpipe
=============================================

Runs on GitHub Actions on a schedule. Each run:
  1. Downloads the product feed from the FTP server (URL kept in a GitHub secret).
  2. Collects every image of every product (main image plus additional images).
  3. Checks each NEW image once: if all four edges of the picture are (almost)
     pure white, or transparent, it is a white-background product shot;
     otherwise it is a lifestyle image. Results are remembered in
     data/image_cache.csv, so later runs only download new images.
  4. Writes output/image_columns.csv with one row per product:
        id, img_white_background, img_lifestyle
     Each column holds the first image of that type, in feed order.

Manual fixes: add a row to overrides.csv (image_url,category) where category is
"white_background" or "lifestyle". Overrides always win over the automatic check.
"""

import csv
import io
import os
import sys
import time
import ftplib
import urllib.parse
from concurrent.futures import ThreadPoolExecutor, as_completed

import requests
from PIL import Image

# --------------------------------------------------------------------------
# Settings (can be overridden by environment variables in the workflow file)
# --------------------------------------------------------------------------
FEED_URL = os.environ.get("FEED_URL", "").strip()          # ftp://user:pass@host/path.csv
ID_COLUMN = os.environ.get("ID_COLUMN", "").strip()        # blank = auto-detect
IMAGE_COLUMNS = os.environ.get("IMAGE_COLUMNS", "").strip()  # blank = auto-detect, else comma list

# Maximum number of new images checked per run. The first run on a big catalogue
# may need several runs to catch up; unchecked images are picked up next run.
MAX_NEW_IMAGES = int(os.environ.get("MAX_NEW_IMAGES", "20000"))
WORKERS = int(os.environ.get("WORKERS", "16"))
TIME_BUDGET_MIN = float(os.environ.get("TIME_BUDGET_MIN", "300"))  # stop checking after this

# White-background test
WHITE_LEVEL = int(os.environ.get("WHITE_LEVEL", "235"))   # 0-255; a pixel is "white" if R,G,B all >= this
EDGE_SHARE = float(os.environ.get("EDGE_SHARE", "0.90"))  # share of white pixels needed on EACH edge
EDGE_WIDTH = 0.03                                         # edge strip = 3% of width/height
THUMB = 256                                               # images are shrunk to this size before checking

ROOT = os.path.dirname(os.path.abspath(__file__))
FEED_FILE = os.path.join(ROOT, "data", "feed.csv")
CACHE_FILE = os.path.join(ROOT, "data", "image_cache.csv")
OVERRIDES_FILE = os.path.join(ROOT, "overrides.csv")
OUTPUT_FILE = os.path.join(ROOT, "output", "image_columns.csv")
SUMMARY_FILE = os.path.join(ROOT, "output", "last_run.txt")

WHITE, LIFESTYLE, FAILED = "white_background", "lifestyle", "failed"
ID_GUESSES = ["id", "sku", "product_id", "item_id", "g:id"]
MAIN_IMAGE_GUESSES = ["image_link", "image_url", "image", "g:image_link", "main_image"]
EXTRA_IMAGE_GUESSES = ["additional_image_link", "additional_image_links", "additional_images",
                       "g:additional_image_link"]

csv.field_size_limit(min(sys.maxsize, 2**31 - 1))
session = requests.Session()
session.headers["User-Agent"] = "Mozilla/5.0 (Marpipe image classifier)"


# --------------------------------------------------------------------------
# Feed
# --------------------------------------------------------------------------
def download_feed():
    if not FEED_URL:
        sys.exit("FEED_URL secret is not set. Add it under Settings -> Secrets and variables -> Actions.")
    os.makedirs(os.path.dirname(FEED_FILE), exist_ok=True)
    u = urllib.parse.urlparse(FEED_URL)
    if u.scheme in ("http", "https"):
        r = session.get(FEED_URL, timeout=300)
        r.raise_for_status()
        with open(FEED_FILE, "wb") as f:
            f.write(r.content)
        return
    if u.scheme != "ftp":
        sys.exit(f"FEED_URL must start with ftp://, http:// or https:// (got {u.scheme}://)")
    # Parse by hand so passwords containing / # % : ; [ { < etc. can be pasted as-is
    rest = FEED_URL[len("ftp://"):]
    creds, _, hostpath = rest.rpartition("@")
    user, _, pwd = creds.partition(":")
    user = user or "anonymous"
    hostport, _, path = hostpath.partition("/")
    path = "/" + path
    host, _, port = hostport.partition(":")
    print(f"Downloading feed from ftp://{host}{path} as {user}")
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
        raw = f.read()
    text = raw.decode("utf-8-sig", errors="replace")
    sample = text[:20000]
    try:
        dialect = csv.Sniffer().sniff(sample, delimiters=",\t|;")
    except csv.Error:
        dialect = csv.excel
    rows = list(csv.DictReader(io.StringIO(text), dialect=dialect))
    if not rows:
        sys.exit("The feed downloaded but contains no rows.")
    return rows, list(rows[0].keys())


def pick_columns(headers):
    lower = {h.lower().strip(): h for h in headers}
    if ID_COLUMN:
        id_col = ID_COLUMN
    else:
        id_col = next((lower[g] for g in ID_GUESSES if g in lower), None)
    if not id_col or id_col not in headers:
        sys.exit(f"Could not find the ID column. Set ID_COLUMN. Columns are: {headers}")

    if IMAGE_COLUMNS:
        img_cols = [c.strip() for c in IMAGE_COLUMNS.split(",") if c.strip()]
    else:
        img_cols = [lower[g] for g in MAIN_IMAGE_GUESSES + EXTRA_IMAGE_GUESSES if g in lower]
        # also catch numbered columns such as image_link_2, additional_image_link_3
        for h in headers:
            hl = h.lower()
            if h not in img_cols and ("image" in hl) and ("link" in hl or "url" in hl):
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
    parts = [p.strip() for p in value.split(",")]
    return [p for p in parts if p.lower().startswith(("http://", "https://"))]


def images_per_row(rows, img_cols):
    out = []
    for row in rows:
        seen, urls = set(), []
        for col in img_cols:
            for url in split_urls(row.get(col, "")):
                if url not in seen:
                    seen.add(url)
                    urls.append(url)
        out.append(urls)
    return out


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
    fields = ["image_url", "category", "edge_white_min", "checked_at"]
    tmp = CACHE_FILE + ".tmp"
    with open(tmp, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for url in sorted(cache):
            w.writerow({k: cache[url].get(k, "") for k in fields})
    os.replace(tmp, CACHE_FILE)


def load_overrides():
    out = {}
    if os.path.exists(OVERRIDES_FILE):
        with open(OVERRIDES_FILE, newline="", encoding="utf-8-sig") as f:
            for r in csv.DictReader(f):
                url = (r.get("image_url") or "").strip()
                cat = (r.get("category") or "").strip().lower().replace(" ", "_")
                if url and cat in (WHITE, LIFESTYLE):
                    out[url] = cat
    return out


# --------------------------------------------------------------------------
# White-background check
# --------------------------------------------------------------------------
def edge_white_shares(img):
    """Return the share of white pixels on the top, bottom, left and right edges."""
    if img.mode in ("RGBA", "LA") or (img.mode == "P" and "transparency" in img.info):
        rgba = img.convert("RGBA")
        bg = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
        img = Image.alpha_composite(bg, rgba)
    img = img.convert("RGB")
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
            r = session.get(url, timeout=30)
            if r.status_code == 404:
                return url, FAILED, ""
            r.raise_for_status()
            img = Image.open(io.BytesIO(r.content))
            img.draft("RGB", (THUMB * 2, THUMB * 2))  # fast JPEG decode at reduced size
            shares = edge_white_shares(img)
            m = min(shares)
            return url, (WHITE if m >= EDGE_SHARE else LIFESTYLE), f"{m:.3f}"
        except Exception as e:  # network error, bad image, etc.
            last = e
            time.sleep(2 * (attempt + 1))
    print(f"  could not check {url}: {last}")
    return url, FAILED, ""


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------
def main():
    start = time.time()
    download_feed()
    rows, headers = read_feed()
    id_col, img_cols = pick_columns(headers)
    row_images = images_per_row(rows, img_cols)

    cache = load_cache()
    overrides = load_overrides()

    # Failed images are retried on later runs
    all_urls = list(dict.fromkeys(u for urls in row_images for u in urls))
    todo = [u for u in all_urls
            if u not in overrides and (u not in cache or cache[u]["category"] == FAILED)]
    print(f"{len(rows)} products, {len(all_urls)} unique images, {len(todo)} to check this run")
    todo = todo[:MAX_NEW_IMAGES]

    done = 0
    stamp = time.strftime("%Y-%m-%d")
    with ThreadPoolExecutor(max_workers=WORKERS) as pool:
        futures = [pool.submit(classify, u) for u in todo]
        for fut in as_completed(futures):
            url, cat, score = fut.result()
            cache[url] = {"image_url": url, "category": cat, "edge_white_min": score, "checked_at": stamp}
            done += 1
            if done % 500 == 0:
                print(f"  checked {done}/{len(todo)}")
                save_cache(cache)
            if (time.time() - start) / 60 > TIME_BUDGET_MIN:
                print("Time budget reached; the rest will be checked on the next run.")
                for f in futures:
                    f.cancel()
                break
    save_cache(cache)

    def category(url):
        if url in overrides:
            return overrides[url]
        c = cache.get(url)
        return c["category"] if c else None

    os.makedirs(os.path.dirname(OUTPUT_FILE), exist_ok=True)
    counts = {WHITE: 0, LIFESTYLE: 0, "both": 0, "neither": 0}
    pending_rows = 0
    tmp = OUTPUT_FILE + ".tmp"
    with open(tmp, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["id", "img_white_background", "img_lifestyle"])
        for row, urls in zip(rows, row_images):
            white = next((u for u in urls if category(u) == WHITE), "")
            life = next((u for u in urls if category(u) == LIFESTYLE), "")
            if any(category(u) is None for u in urls):
                pending_rows += 1
            counts[WHITE] += bool(white)
            counts[LIFESTYLE] += bool(life)
            counts["both"] += bool(white and life)
            counts["neither"] += not (white or life)
            w.writerow([row[id_col], white, life])
    os.replace(tmp, OUTPUT_FILE)

    cats = [category(u) for u in all_urls]
    summary = (
        f"Run finished {time.strftime('%Y-%m-%d %H:%M UTC', time.gmtime())}\n"
        f"Products: {len(rows)}\n"
        f"Unique images: {len(all_urls)} | white background: {cats.count(WHITE)} | "
        f"lifestyle: {cats.count(LIFESTYLE)} | failed: {cats.count(FAILED)} | "
        f"not yet checked: {cats.count(None)}\n"
        f"Products with a white-background image: {counts[WHITE]}\n"
        f"Products with a lifestyle image: {counts[LIFESTYLE]}\n"
        f"Products with both: {counts['both']} | with neither: {counts['neither']}\n"
        f"Products still waiting on unchecked images: {pending_rows}\n"
        f"Images checked this run: {done} in {(time.time() - start) / 60:.1f} min\n"
    )
    with open(SUMMARY_FILE, "w") as f:
        f.write(summary)
    print(summary)


if __name__ == "__main__":
    main()
