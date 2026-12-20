"""Best-effort lookup of real reference images for a free-text character
description, used to ground the image model on the character's actual look instead
of relying purely on the checkpoint's (often shaky) text-conditioned
knowledge of names. Two sources, tried in order:

  1. Wikipedia (opensearch -> page summary thumbnail + a few more images from
     the same article). Fast, no key needed, good hit rate for anything with
     an article - including most existing franchise characters. Several
     images of the same character (different angles/art) give the model a
     more representative idea than any single shot, which can be an
     unusually posed/cropped/stylized outlier.
  2. Openverse (openly-licensed image search). Fallback for things without
     a Wikipedia page. Low hit rate for copyrighted characters by design
     (it only indexes openly-licensed images), but it's the only no-key
     general image search available without scraping a search engine.

Brand-new/obscure fictional characters with no web presence yet will simply
find nothing here - that's an inherent limit of "search the web for it",
not a bug. Callers should treat an empty list as "fall back to self-generation".
"""
import json
import re
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np
from PIL import Image

def _has_face(image_path: Path) -> bool:
    """Is a PERSON actually depicted in the picture (a face and a head, not a building or a sidewalk star that carries the person's name in its
    file name)? A person detector (pose_detect: YOLOX, ONNX, CPU) answers; OpenCV 5 no longer has the Haar cascade this used. Without the
    detector models every picture passes."""
    import pose_detect
    if not pose_detect.available():
        return True
    import numpy as np
    from PIL import Image
    try:
        img = np.array(Image.open(image_path).convert("RGB"))[:, :, ::-1].copy()
        box = pose_detect.detect_person(img)
    except Exception:
        return False
    return box is not None and (box[2] - box[0]) * (box[3] - box[1]) > 0.03 * img.shape[0] * img.shape[1]


USER_AGENT = "sprite-forge-prototype/0.1 (local personal project)"
SKIP_FILENAME_HINTS = ("icon", "logo", "commons-logo", "edit-icon", ".svg", "wikidata", "disambig",
                        "_with_", "_and_", "_meets_", "_at_", "&", "%26")  # "X with/and Y" photos
# dilute identity - Commons titles favor a literal "&" over "and" ("Charlie
# Kirk & Donald Trump (53067467229).jpg" slipped through the "_and_" check
# for exactly this reason), so match both the raw title and its URL-encoded
# form.
SKIP_SENSITIVE_HINTS = ("shooting_scene", "crime_scene", "assassination", "memorial_service",
                         "funeral", "vigil", "gunman", "shooter")  # a subject's Wikipedia article
# can cover their death, not just their life - raised concretely by a
# "Charlie Kirk" run whose media list included a "shooting scene aerial
# view" image once the per-article image cap went up. Wrong on every level
# as an identity source for a cartoon sprite even setting the
# technical mismatch aside, so this is filtered regardless of whether the
# article otherwise passed the keyword-overlap relevance check.


def _get_json(url: str) -> dict | None:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            return json.loads(resp.read())
    except Exception:
        return None


_STOPWORDS = {"from", "the", "a", "an", "of", "by", "in", "with", "and",
              "marvel", "dc", "comics"}


def wiki_host(text: str) -> str:
    """The Wikipedia of the language the text is written in: a name in Cyrillic is an article of ru.wikipedia, not of en."""
    return "ru.wikipedia.org" if re.search("[а-яА-ЯёЁ]", text) else "en.wikipedia.org"


def _opensearch_title(query: str) -> str | None:
    url = (f"https://{wiki_host(query)}/w/api.php?action=opensearch&format=json"
           f"&limit=1&namespace=0&search={urllib.parse.quote(query)}")
    result = _get_json(url)
    if result and len(result) >= 2 and result[1]:
        return result[1][0]
    return None


def _fulltext_search_title(query: str) -> str | None:
    url = (f"https://{wiki_host(query)}/w/api.php?action=query&list=search&format=json"
           f"&srlimit=1&srsearch={urllib.parse.quote(query)}")
    result = _get_json(url)
    hits = (result or {}).get("query", {}).get("search")
    return hits[0]["title"] if hits else None


def _wikipedia_title(query: str) -> str | None:
    # Descriptions in this project are written "<name/character phrase>,
    # <visual details...>" (e.g. "Iron Man from Marvel, red and gold armor").
    # Everything after the first comma is styling detail that only dilutes
    # opensearch's prefix/title match (and can even drag full-text search
    # onto a wrong, tangentially-related article) - so try the name alone
    # first, stripped of stopwords/publisher noise ("from Marvel" -> "Iron
    # Man"), before falling back to the full text.
    name_prefix = " ".join(
        w for w in query.split(",", 1)[0].split() if w.lower() not in _STOPWORDS
    )
    stripped = " ".join(w for w in query.split() if w.lower() not in _STOPWORDS)

    title = None
    for candidate in (name_prefix, query, stripped):
        if candidate:
            title = _opensearch_title(candidate)
            if title:
                break
    if not title:
        title = _fulltext_search_title(name_prefix or query)

    # Both opensearch and full-text search are relevance/fuzzy-ranked under
    # the hood, not a strict prefix match - for a query with no real
    # matching subject (an invented description, or non-English text
    # en.wikipedia.org has nothing to match against) they still return their
    # single best-ranked guess, which can be completely unrelated. Seen for
    # real: "Cool gorilla in sunglasses" -> actor Kadeem Hardison (via
    # full-text); "Дворник" (Cyrillic, no transliteration attempted) ->
    # an unrelated Russian film article (via opensearch itself). Requiring
    # the match to actually share a real word with the query catches both
    # without touching the common case of a genuine subject with
    # non-matching stopwords/case/word-order.
    if title and _significant_words(name_prefix or query) & _significant_words(title):
        return title
    return None


def _significant_words(title: str) -> set[str]:
    words = {w.lower() for w in title.replace("(", " ").replace(")", " ").split()}
    return words - _STOPWORDS - {"marvel", "comics", "character", "film", "dc"}


def _base_filename(url: str) -> str:
    """Strip query string, thumb-resolution folder, and "NNNpx-" resize
    prefix so the same image at different resolutions dedupes to one key."""
    name = url.split("?")[0].rsplit("/", 1)[-1]
    if "px-" in name:
        name = name.split("px-", 1)[1]
    return name.lower()


def _wikipedia_images(query: str, max_images: int) -> list[str]:
    title = _wikipedia_title(query)
    if not title:
        return []

    urls, seen = [], set()

    def add(url: str):
        if url.startswith("//"):
            url = "https:" + url
        key = _base_filename(url)
        if key not in seen:
            seen.add(key)
            urls.append(url)

    summary = _get_json(f"https://{wiki_host(query)}/api/rest_v1/page/summary/{urllib.parse.quote(title)}")
    if summary:
        image = summary.get("originalimage") or summary.get("thumbnail")
        if image:
            add(image["source"])

    if len(urls) < max_images:
        # media-list gives every image embedded in the article - includes
        # unrelated photos (an actor, a writer, an inspiration source), so
        # filter to filenames that actually mention the subject.
        keywords = _significant_words(title)
        media = _get_json(f"https://{wiki_host(query)}/api/rest_v1/page/media-list/{urllib.parse.quote(title)}")
        for item in (media or {}).get("items", []):
            if item.get("type") != "image":
                continue
            file_title = item.get("title", "")
            if any(hint in file_title.lower() for hint in SKIP_FILENAME_HINTS):
                continue
            if any(hint in file_title.lower() for hint in SKIP_SENSITIVE_HINTS):
                continue
            if keywords and not any(k in file_title.lower() for k in keywords):
                continue
            source = item.get("original", {}).get("source")
            if not source:
                srcset = item.get("srcset") or []
                source = srcset[0].get("src") if srcset else None
            if not source:
                continue
            add(source)
            if len(urls) >= max_images:
                break

    return urls[:max_images]


def _openverse_images(query: str, max_images: int) -> list[str]:
    url = ("https://api.openverse.org/v1/images/?format=json"
           f"&page_size={max_images}&q={urllib.parse.quote(query)}")
    result = _get_json(url)
    if not result or not result.get("results"):
        return []
    return [r["url"] for r in result["results"] if r.get("url")][:max_images]


SEARXNG_URL = "http://127.0.0.1:8888"
SEARXNG_START = Path(__file__).resolve().parent.parent / "searxng_start.bat"   # starts the local SearXNG (README.md: Search)


def _ensure_searxng(wait: int = 60) -> bool:
    """The local SearXNG answers, or it is started (it is a program of its own, left running in the background)."""
    import subprocess
    import time

    def up() -> bool:
        try:
            urllib.request.urlopen(SEARXNG_URL + "/healthz", timeout=3).read()
            return True
        except Exception:
            return False
    if up():
        return True
    if not SEARXNG_START.exists():
        return False
    subprocess.Popen(["cmd", "/c", str(SEARXNG_START)], creationflags=getattr(subprocess, "DETACHED_PROCESS", 0) | getattr(subprocess, "CREATE_NO_WINDOW", 0))
    deadline = time.time() + wait
    while time.time() < deadline:
        if up():
            return True
        time.sleep(2)
    return False


def _searxng_images(query: str, max_images: int) -> list[str]:
    """Image search of the whole web through the local SearXNG (a meta search engine that asks Bing, Pinterest, Wikimedia and others; no key,
    no limit): for a person or a character that has no free picture on Wikipedia or Openverse. Only results whose title shares a word with the
    query are kept (the engines also return what merely looks like it)."""
    if not _ensure_searxng():
        return []
    result = _get_json(f"{SEARXNG_URL}/search?format=json&categories=images&q={urllib.parse.quote(query)}")
    words = {w.lower() for w in query.replace(",", " ").split() if len(w) > 3}
    urls = []
    for item in (result or {}).get("results", []):
        src = item.get("img_src") or ""
        title = (item.get("title") or "").lower()
        if src.startswith("http") and not src.lower().endswith((".svg", ".gif")) and (not words or any(w in title for w in words)):
            urls.append(src)
    return urls[:max_images]


def _brave_images(query: str, max_images: int) -> list[str]:
    """Image search of the whole web through the Brave Search API, if the local SearXNG is not there (an API key in the environment variable BRAVE_API_KEY; the free plan is
    enough). The sources above only know free pictures: a person or a character with no free picture (a streamer) is found only here. Search
    engines without a key (DuckDuckGo, Bing, Yandex) answer a program with a robot check, which is not something to get round."""
    import os
    key = os.environ.get("BRAVE_API_KEY")
    if not key:
        return []
    req = urllib.request.Request("https://api.search.brave.com/res/v1/images/search?count=%d&q=%s" % (min(max_images, 50), urllib.parse.quote(query)),
                                 headers={"X-Subscription-Token": key, "Accept": "application/json"})
    try:
        data = json.loads(urllib.request.urlopen(req, timeout=15).read())
    except Exception:
        return []
    return [r["properties"]["url"] for r in data.get("results", []) if r.get("properties", {}).get("url")][:max_images]


def _download(url: str, out_path: Path) -> Path | None:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    try:
        with urllib.request.urlopen(req, timeout=15) as resp:
            data = resp.read()
    except Exception:
        return None
    if len(data) < 2048:  # too small to be a real photo/artwork
        return None
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(data)
    return out_path


def find_reference_images(character_description: str, out_dir: Path, max_images: int = 5) -> list[Path]:
    # web_reference_{i}.png only ever gets overwritten for i in range(this
    # run's own hit count) - if an earlier character's search found more
    # images than this one does, its higher-indexed leftovers survive
    # untouched in out_dir and a later glob scoops them
    # up as if they belonged to this character (seen for real: an "Iron Man"
    # run that found only 2 images still archived a stale 3rd reference -
    # a young Donald Trump military-academy photo - left over from an
    # earlier, unrelated character's run). Clear every previous
    # web_reference*.png before writing this run's own, so a short result
    # here can never inherit a longer one's leftovers.
    for stale in out_dir.glob("web_reference*.png"):
        stale.unlink()

    # Fetch a bigger pool than we need so there's room to drop non-face
    # candidates (a building, a sidewalk star) and still hit max_images -
    # face detection only tells us "is a person visible", so a character
    # that's genuinely non-human/non-photographic (no candidate has a
    # detectable face at all) falls back to the un-filtered pool instead of
    # being filtered down to nothing.
    pool_size = max_images + 5

    # SearXNG before Openverse: Openverse matches tags, not what the picture shows ("Shrek" gave a man at an airport, a home-made
    # costume and a statue), and the first source that answers is the only one used
    for source_fn in (_wikipedia_images, _searxng_images, _openverse_images, _brave_images):
        urls = source_fn(character_description, pool_size)
        if not urls:
            continue
        downloaded = []
        for i, url in enumerate(urls):
            path = _download(url, out_dir / f"_candidate_{i}.png")
            if path:
                downloaded.append((url, path))
        if not downloaded:
            continue

        # Rank face-containing candidates first rather than excluding
        # non-face ones outright - a legitimate reference can lack a
        # detectable frontal face (an action pose, a helmet, a stylized
        # cover) without being wrong the way a building or a sidewalk star
        # is, so this still fills the full quota from the next-best
        # candidates when there aren't enough face hits to do it alone.
        with_face = [(u, p) for u, p in downloaded if _has_face(p)]
        without_face = [(u, p) for u, p in downloaded if (u, p) not in with_face]
        chosen = (with_face + without_face)[:max_images]

        saved = []
        for i, (url, path) in enumerate(chosen):
            final_path = out_dir / f"web_reference_{i}.png"
            path.replace(final_path)
            saved.append(final_path)
        for _, path in downloaded:
            if path.exists():  # leftover candidates beyond max_images, or ones with no face when some did
                path.unlink()

        if saved:
            print(f"Found {len(saved)} reference image(s) via {source_fn.__name__} "
                  f"({len(with_face)}/{len(downloaded)} had a detectable face): "
                  f"{[u for u, _ in chosen]}")
            return saved
    print("No web reference found, will rely on self-generated reference only.")
    return []


MONOCHROME_SATURATION_THRESHOLD = 0.08  # measured: real color photos (Trump,
# Charlie Kirk, Iron Man official art) all sit at 0.43-0.58 mean saturation;
# genuinely monochrome ones (every real "Gigachad" meme photo found) sit at
# 0.0-0.005 - a wide, clean gap with plenty of margin either side.


def _mean_saturation(image_path: Path) -> float:
    arr = np.array(Image.open(image_path).convert("RGB")).astype(float)
    maxc, minc = arr.max(axis=2), arr.min(axis=2)
    sat = (maxc - minc) / np.maximum(maxc, 1)
    return float(sat.mean())


def detect_shared_visual_trait(image_paths: list[Path]) -> str | None:
    """The image model conditions on these images directly, but the TEXT prompt is
    a second, independent signal (see translate_to_english's docstring for
    why that matters) - one that can state a trait no single reference image
    guarantees on its own. A character whose every real photo is monochrome
    (confirmed: a manual search for more "Gigachad" references - prompted by
    noticing Wikipedia's media list had only one image to work with at all -
    turned up several more, all black-and-white, 0.0-0.005 mean saturation
    against 0.43-0.58 for an ordinary color photo) has that as a genuine
    defining trait, not an artifact of which photo happened to get picked.
    Only fires when EVERY given image agrees, so a single black-and-white
    photo mixed in with color ones (just an old photo, not a trait) doesn't
    trigger it."""
    if len(image_paths) < 2:
        return None  # one image agreeing with itself isn't a pattern - could just be a dim/shadowy shot
    try:
        saturations = [_mean_saturation(p) for p in image_paths]
    except Exception:
        return None
    if all(s < MONOCHROME_SATURATION_THRESHOLD for s in saturations):
        return "black and white, monochrome, grayscale"
    return None


def find_reference_image(character_description: str, out_path: Path) -> Path | None:
    """Back-compat single-image wrapper."""
    images = find_reference_images(character_description, out_path.parent, max_images=1)
    if not images:
        return None
    images[0].rename(out_path)
    return out_path


# ---------------------------------------------------------------------------------------------- a meme about the character
RASTER = (".jpg", ".jpeg", ".png", ".gif", ".webp")


GENERIC = {"streamer", "стример", "cool", "русский", "russian", "the", "from", "with", "marvel", "character", "персонаж", "man", "male"}


def search_queries(*names: str) -> list[str]:
    """The names to search the web with, in order: every name as it is, then without what follows "from", "in", "with", "of", then its first
    two words, then each word of it on its own (the longest and most telling first, generic ones such as "streamer" left out: "Стример Папич"
    finds nothing as a whole and "Папич" finds what is needed). The first name should be the prompt as the user wrote it: a name in
    Russian is not found as a transliteration."""
    out = []
    for name in names:
        words = name.split()
        if not words:
            continue
        cuts = [i for i, w in enumerate(words) if w.lower() in ("from", "in", "with", "of")]
        out += [name, " ".join(words[:cuts[0]]) if cuts else name, " ".join(words[:2])]
    # single words only of the FIRST name (the prompt as the user wrote it): a word of its translation is a guess ("Дворник" -> "street sweeper"
    # -> "street" finds Street Fighter)
    singles = {w.strip(",.") for w in names[0].split() if len(w.strip(",.")) >= 4 and w.lower().strip(",.") not in GENERIC} if names else set()
    if any(len(name.split()) > 1 for name in names[:1]):
        out += sorted(singles, key=lambda w: -len(w))
    return list(dict.fromkeys(q for q in out if q))


def find_meme(names: "str | list[str]", out_dir: Path) -> dict | None:
    """A meme for the first of the search_queries of `names` that finds one."""
    for query in search_queries(*([names] if isinstance(names, str) else names)):
        found = _find_meme(query, out_dir)
        if found:
            return found
    return None


def _find_meme(name: str, out_dir: Path) -> dict | None:
    """A meme about the character from the web (Wikimedia Commons, then Openverse: the two sources that need no key and allow the use of
    the picture): the best raster image whose title or tags say meme and name the character. Saved as out_dir/meme.<ext> with meme.json (the
    title, the page and the licence, to show them with it). None when nothing is found: not every character has a meme."""
    words = [w.lower() for w in name.replace(",", " ").split() if len(w) > 2]
    candidates = []   # (title, image url, page url, licence)
    try:   # imgflip: the meme templates, found by name; its first hits are the real memes of the character
        req = urllib.request.Request(f"https://imgflip.com/memesearch?q={urllib.parse.quote(name)}", headers={"User-Agent": USER_AGENT})
        html = urllib.request.urlopen(req, timeout=15).read().decode("utf-8", "ignore")
        for alt, src in re.findall(r'alt="([^"]*)"\s+src="(//i\.imgflip\.com/[^"]+)"', html):
            candidates.append((alt + " meme", "https:" + src, "https://imgflip.com/memesearch?q=" + urllib.parse.quote(name),
                               "imgflip meme template (the picture belongs to its owners)"))
    except Exception:
        pass
    commons = _get_json("https://commons.wikimedia.org/w/api.php?action=query&format=json&generator=search&gsrnamespace=6&gsrlimit=15"
                        f"&gsrsearch={urllib.parse.quote(name + ' meme')}&prop=imageinfo&iiprop=url|size|extmetadata")
    for page in ((commons or {}).get("query", {}).get("pages", {}) or {}).values():
        info = (page.get("imageinfo") or [{}])[0]
        meta = info.get("extmetadata", {})
        candidates.append((page.get("title", ""), info.get("url", ""), info.get("descriptionurl", ""),
                           meta.get("LicenseShortName", {}).get("value", "")))
    openverse = _get_json(f"https://api.openverse.org/v1/images/?format=json&page_size=15&q={urllib.parse.quote(name + ' meme')}")
    for item in (openverse or {}).get("results", []) or []:
        candidates.append((item.get("title") or "", item.get("url") or "", item.get("foreign_landing_url") or "", item.get("license") or ""))
    scored = []
    for title, url, page, licence in candidates:
        if not url or not url.lower().split("?")[0].endswith(RASTER):
            continue
        text = title.lower()
        score = 3 * ("meme" in text) + sum(w in text for w in words)
        tokens = set(re.findall(r"\w+", text))
        if "meme" in text and (not words or any(w in tokens for w in words)):   # it says meme and names the character as a WORD ("papichulo" is not "papich")
            scored.append((score, title, url, page, licence))
    for score, title, url, page, licence in sorted(scored, key=lambda s: -s[0]):
        suffix = "." + url.lower().split("?")[0].rsplit(".", 1)[1]
        saved = _download(url, out_dir / f"meme{suffix}")
        if saved is None:
            continue
        try:
            Image.open(saved).verify()
        except Exception:
            saved.unlink(missing_ok=True)
            continue
        info = {"file": saved.name, "title": title, "page": page, "licence": licence, "url": url}
        (out_dir / "meme.json").write_text(json.dumps(info, indent=2, ensure_ascii=False), encoding="utf-8")
        return info
    return None
