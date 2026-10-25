"""The design of every ninja bot, made from what the band really is (laptop: Ollama + the web), before any picture exists.

    python bots_design.py [b001 b002 ...]      -> design/<id>.json (and design/<id>/photos)

For each band of bots.json:
  1. photos of the band from the web (sprite_forge/reference_lookup: Wikipedia, Openverse, SearXNG),
  2. what the musicians wear and play, read from the photos by the vision model (qwen2.5vl),
  3. what the band is about (Wikipedia) and what the songs mean, as the text model knows them,
  4. the design of an ORIGINAL ninja that a fan recognises as this band: face and hair, the outfit (not the Naruto cliche), the props, the
     palette and a visual motif taken from the meaning of the songs.
The pictures are then drawn from the design (bots_corpus.py), never from the band's name alone: a bare name gives "a man in a suit".
"""
import base64
import io
import json
import re
import sys
import urllib.request
from pathlib import Path

from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent.parent / "sprite_forge"))

import llm_flavor      # noqa: E402
import reference_lookup  # noqa: E402
import vlm             # noqa: E402

DESIGN = HERE / "design"
PHOTO_QUESTION = ("These are musicians of a band. Describe in two short sentences what they wear (garments, colours, hats, makeup, masks), "
                  "their hair and the instruments or objects they hold. Name only what you can see.")


def ask_photo(path: Path) -> str:
    im = Image.open(path).convert("RGB")
    im.thumbnail((896, 896))
    buf = io.BytesIO()
    im.save(buf, "PNG")
    body = {"model": vlm.MODEL, "stream": False, "keep_alive": "10m", "think": False,
            "messages": [{"role": "user", "content": PHOTO_QUESTION, "images": [base64.b64encode(buf.getvalue()).decode()]}],
            "options": {"temperature": 0.1, "num_ctx": 4096, "num_predict": 220}}
    req = urllib.request.Request(f"{vlm.OLLAMA}/api/chat", json.dumps(body).encode(), {"Content-Type": "application/json"})
    return json.loads(urllib.request.urlopen(req, timeout=600).read())["message"]["content"].strip()


JUDGE_QUESTION = ("Is this a real photograph of ONE person (a portrait or a live performance where one person is clearly the subject), as opposed to a "
                  "document, passport, form, scan, text, drawing, poster, painting, statue, building, object, or a photo of several people? "
                  "Answer ONLY \"yes\" or \"no\".")


def is_person_photo(path: Path) -> bool:
    """The search by the name of a person returns the scans of his documents and photos of other people next to him; the vision model refuses
    to describe those. Only a photo of one person goes on."""
    im = Image.open(path).convert("RGB")
    im.thumbnail((768, 768))
    buf = io.BytesIO()
    im.save(buf, "PNG")
    body = {"model": vlm.MODEL, "stream": False, "keep_alive": "10m", "think": False,
            "messages": [{"role": "user", "content": JUDGE_QUESTION, "images": [base64.b64encode(buf.getvalue()).decode()]}],
            "options": {"temperature": 0.0, "num_ctx": 4096, "num_predict": 8}}
    req = urllib.request.Request(f"{vlm.OLLAMA}/api/chat", json.dumps(body).encode(), {"Content-Type": "application/json"})
    answer = json.loads(urllib.request.urlopen(req, timeout=600).read())["message"]["content"].strip().lower()
    return answer.startswith("yes")


def photo_pool(queries: list, folder: Path, want: int = 4) -> list:
    """Photos of one person for the first queries that give any: every candidate goes through is_person_photo, the rest are dropped."""
    kept: list = []
    for n, query in enumerate(queries):
        pool_dir = folder / f"_q{n}"
        pool_dir.mkdir(exist_ok=True)
        for p in reference_lookup.find_reference_images(query, pool_dir, max_images=8):
            if len(kept) >= want:
                break
            try:
                ok = is_person_photo(p)
            except Exception as e:
                print(f"  judge failed on {p.name}: {type(e).__name__}", flush=True)
                ok = False
            print(f"    {query[:30]} / {p.name}: {'kept' if ok else 'dropped'}", flush=True)
            if ok:
                target = folder / f"web_reference_{len(kept)}.png"
                target.write_bytes(p.read_bytes())
                kept.append(target)
        if len(kept) >= want:
            break
    return kept


def design_prompt(group: str, wiki: str, seen: list[str], frontman: str = "") -> str:
    lead = (f"The frontman of the band is {frontman}: take HIS face, hair and typical clothes as the main visual reference of the character (a "
            f"stylised anime character, not a portrait of the person)."+""+chr(10)) if frontman else ""
    return (
        f"Band: {group}.\nAbout the band (Wikipedia): {wiki or 'unknown'}\n"
        f"What the vision model saw on photos of the band: {' | '.join(seen) or 'no photos'}\n{lead}\n"
        f"Design ONE original anime ninja character that a fan of this band recognises at once, using what you really know about the band: its "
        f"most iconic stage look, the hair, the clothes, the instruments, the album-cover imagery, and the MEANING of its best known songs "
        f"(what they are about). It is a different, original person, not a copy of any musician and not a known anime character (not Naruto, not Kakashi). "
        f"Bandages, a headband, pouches, a mask, a scarf, whiskers or any other ninja gear are fine only when they belong to THIS band's image; "
        f"do not give every band the same gear: the ninja side is a fresh costume idea that fits the band (a hood, tabi boots, a katana, shuriken, "
        f"a sash, an instrument turned into a weapon...).\n"
        f"Trust the photos over your memory when they disagree, and never invent a detail the band is not known for. Answer ONLY a JSON object with these keys, every value a short English phrase of visual facts a painter can draw:\n"
        f'"face_hair": the face and the hair, the age and the build;\n'
        f'"outfit": the ninja costume built from the band\'s stage clothes (garments, materials, colours);\n'
        f'"props": what the character holds or carries (an instrument turned into a weapon, a prop from the album covers);\n'
        f'"palette": the three main colours of the band\'s imagery;\n'
        f'"motif": ONE visual motif from the meaning of the songs, drawn as a symbol on the clothes or as a small effect around the hands '
        f'(an object or an abstract emblem, NEVER a person, a ghost, a spirit or a silhouette);\n'
        f'"songs": the two or three best known songs and what they are about, in one line;\n'
        f'"signature": the ONE most recognisable visual trait that fans know this band by (a hairstyle, a facial hair, a piece of clothing, a prop, '
        f'a mask, an instrument), as a short phrase, and it must appear in the design above;\n'
        f'"logo": the band\'s logo as a PICTORIAL emblem described by its SHAPE only (a lightning bolt, a tongue, a skull, a star...), to be worn as '
        f'a small patch; letters cannot be drawn, so answer "none" when the logo is only lettering.')


def extra_prompt(design: dict) -> str:
    """The two keys added after the first 64 designs were made (signature, logo): asked again from the design and what the photos showed."""
    return (f"Band: {design['group']}. Design of its ninja: {design['face_hair']}; {design['outfit']}; {design['props']}; palette {design['palette']}.\n"
            f"What the photos of the band showed: {' | '.join(design.get('seen') or []) or 'no photos'}\n\n"
            f"Answer ONLY a JSON object with two keys, short English phrases:\n"
            f'"signature": the ONE most recognisable visual trait that fans know this band by (a hairstyle, a facial hair, a piece of clothing, a prop, '
            f'a mask, an instrument);\n'
            f'"logo": the band\'s logo as a PICTORIAL emblem described by its SHAPE only (a lightning bolt, a tongue, a skull, a star...), to be worn as '
            f'a small patch; letters cannot be drawn, so answer "none" when the logo is only lettering.')


def add_extra(path: Path) -> None:
    design = json.loads(path.read_text(encoding="utf-8"))
    if "signature" in design and "logo" in design:
        return
    data = llm_flavor._parse_json_response(llm_flavor._chat_safe(extra_prompt(design), temperature=0.3))
    design["signature"] = str(data.get("signature", "")).strip()
    design["logo"] = str(data.get("logo", "")).strip()
    path.write_text(json.dumps(design, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"{design['id']} {design['group']}: signature {design['signature'][:60]} | logo {design['logo'][:50]}", flush=True)


def is_cyrillic(text: str) -> bool:
    return any("а" <= ch.lower() <= "я" or ch.lower() == "ё" for ch in text)


def frontman_of(group: str, wiki: str | None) -> str:
    """The leader of the band (its singer), as the model names him in the language of the band: photos of the BAND by its name are scarce and
    often wrong for the bands of the Russian rock (a radio station sign instead of the musicians), photos of the PERSON are many."""
    prompt = (f"Band: {group}.\nAbout the band (Wikipedia): {wiki or 'unknown'}\n\n"
              f"Who is the frontman of this band: the lead singer who founded or led it and whom its fans picture first? Answer ONLY his full name in "
              f"the original language of the band (Cyrillic for a Russian band), nothing else.")
    name = llm_flavor._chat_safe(prompt, temperature=0.1).strip().splitlines()[0].strip(" .\"'*")
    return name if 2 <= len(name) <= 60 else ""


def wikipedia(group: str, english: str, solo: bool = False) -> str | None:
    """The summary of the band: the English article for a Latin name, the Russian one for a Cyrillic name (the prompt as the user wrote it first)."""
    import urllib.parse
    if any("а" <= ch.lower() <= "я" for ch in group):
        found = reference_lookup._get_json("https://ru.wikipedia.org/w/api.php?action=opensearch&format=json&limit=1&search=" + urllib.parse.quote(group + " группа"))
        title = (found[1] or [None])[0] if found else None
        if title:
            summary = reference_lookup._get_json("https://ru.wikipedia.org/api/rest_v1/page/summary/" + urllib.parse.quote(title))
            if summary and summary.get("extract"):
                return summary["extract"][:1500]
    for query in ((english, f"{english} musician") if solo else (f"{english} band", english)):
        wiki = llm_flavor.fetch_wikipedia_extract(query)
        if wiki:
            return wiki
    return None


REVIEW_KEYS = ("band_look", "ninja_touch", "face_hair", "props", "palette", "motif", "signature", "logo")


def review_prompt(design: dict) -> str:
    current = {k: design.get(k, "") for k in REVIEW_KEYS}
    return (f"Band: {design.get('en', design['group'])}.\nWhat the photos of the band showed: {' | '.join(design.get('seen') or []) or 'no photos'}\n"
            f"The songs and what they mean: {design.get('songs', '')}\n\n"
            f"This is the design of an anime ninja made to evoke the band:\n{json.dumps(current, ensure_ascii=False, indent=1)}\n\n"
            f"Check it against what you really know about the band's look and meaning: the colours the band is known for (a wrong colour is the most "
            f"common error), the masks, the face paint, the hair, the clothes, the instruments, the album-cover imagery, the meaning of its songs. "
            f"Correct every detail that contradicts the band, and add the one that fans would miss most. Keep the band first with only a touch of ninja (a scarf or mask over the lower face, wraps, a sash, tabi, a "
            f"weapon) and keep every value a short English phrase of visual facts. Answer ONLY the corrected JSON object with "
            f"the same keys.")


def review(path: Path) -> bool:
    """A second look at the design with the same model: the first pass sometimes gets a colour or a mask of the band wrong (a pink Slipknot).
    Returns True when something changed."""
    design = json.loads(path.read_text(encoding="utf-8"))
    if design.get("reviewed"):
        return False
    data = llm_flavor._parse_json_response(llm_flavor._chat_safe(review_prompt(design), temperature=0.2))
    changed = [k for k in REVIEW_KEYS if str(data.get(k, "")).strip() and str(data.get(k)).strip() != design.get(k, "")]
    for k in changed:
        design.setdefault("before_review", {})[k] = design.get(k, "")
        design[k] = str(data[k]).strip()
    design["reviewed"] = True
    path.write_text(json.dumps(design, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"{design['id']} {design['group']}: reviewed, changed {','.join(changed) or 'nothing'}", flush=True)
    return bool(changed)


def touch_prompt(design: dict) -> str:
    return (f"Band: {design.get('en', design['group'])}. The look of its anime character: {design.get('band_look', '')}; face and hair: "
            f"{design.get('face_hair', '')}.\n\n"
            f"Add a light ninja flavour to this character WITHOUT covering the face: NO mask, NO cowl, NO scarf over the nose or the mouth, NO hood "
            f"that hides the face or the hair (a mask only if the band's own look already has one). Use a few of these instead, the ones that fit "
            f"THIS band best and different from a generic list: wraps on the forearms or the shins, a wide sash with a knot, tabi boots or "
            f"sandals, a scarf around the neck only, a katana or a staff on the back, a shuriken or kunai on the belt, an armoured shoulder or "
            f"gauntlet, a forehead band. Answer ONLY a JSON object {{\"ninja_touch\": \"a short English phrase\"}}.")


def retouch(path: Path) -> None:
    """The first designs covered the lower face of nearly every character with the same mask (a mouth showing through it): the ninja flavour is
    asked again, without a mask on the face."""
    design = json.loads(path.read_text(encoding="utf-8"))
    if design.get("touch2"):
        return
    data = llm_flavor._parse_json_response(llm_flavor._chat_safe(touch_prompt(design), temperature=0.5))
    new = str(data.get("ninja_touch", "")).strip()
    if new:
        design["before_touch"] = design.get("ninja_touch", "")
        design["ninja_touch"] = new
    design["touch2"] = True
    path.write_text(json.dumps(design, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"{design['id']} {design['group']}: touch {design['ninja_touch'][:90]}", flush=True)


def evict_llm() -> None:
    try:
        req = urllib.request.Request(f"{llm_flavor.OLLAMA_HOST}/api/generate", json.dumps({"model": llm_flavor.MODEL, "keep_alive": 0}).encode(),
                                     {"Content-Type": "application/json"})
        urllib.request.urlopen(req, timeout=30).read()
    except Exception:
        pass


def make(entry: dict, force: bool = False) -> dict:
    group = entry["group"]
    english = entry.get("en", group)
    folder = DESIGN / entry["id"]
    folder.mkdir(parents=True, exist_ok=True)
    old = DESIGN / f"{entry['id']}.json"
    kept = json.loads(old.read_text(encoding="utf-8")) if old.exists() and not force else {}   # a redesign keeps what the photos showed
    if force:
        for stale in folder.glob("web_reference*.png"):
            stale.unlink()
    photos = sorted(folder.glob("web_reference*.png"))
    wiki = wikipedia(group, english, bool(entry.get("solo")))
    frontman = kept.get("frontman") or (frontman_of(group, wiki) if is_cyrillic(group) else "")   # photos of the person, not of the band
    if not photos:
        queries = ([frontman, f"{frontman} {group}"] if frontman else []) + (
            [f"{group} группа", f"{english} band"] if is_cyrillic(group) else [f"{group} musician"] if entry.get("solo") else [f"{group} band"])
        photos = photo_pool(queries, folder)
    seen = list(kept.get("seen") or [])
    if vlm.MODEL != llm_flavor.MODEL and not seen:
        evict_llm()   # on a 6 GB card the text model and the vision model do not fit together
    for p in (photos[:3] if not seen else []):
        try:
            seen.append(ask_photo(p))
        except Exception as e:
            print(f"  vlm failed on {p.name}: {type(e).__name__}", flush=True)
    if vlm.MODEL != llm_flavor.MODEL:
        vlm.unload()
    label = group if group == english else f"{english} ({group})"
    raw = llm_flavor._chat_safe(design_prompt(label, wiki or "", seen, frontman), temperature=0.7)
    data = llm_flavor._parse_json_response(raw)
    keys = ("face_hair", "outfit", "props", "palette", "motif", "songs", "signature", "logo")
    design = {k: str(data.get(k, "")).strip() for k in keys}
    design.update(id=entry["id"], group=group, en=english, seed=entry["seed"], frontman=frontman, photos=[p.name for p in photos], seen=seen)
    path = DESIGN / f"{entry['id']}.json"
    path.write_text(json.dumps(design, indent=2, ensure_ascii=False), encoding="utf-8")
    return design


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    bots = json.loads((HERE / "bots.json").read_text(encoding="utf-8"))
    only = {a for a in sys.argv[1:] if not a.startswith("--")}
    DESIGN.mkdir(exist_ok=True)
    with llm_flavor.llm_session():
        for entry in bots:
            if only and entry["id"] not in only:
                continue
            done = DESIGN / f"{entry['id']}.json"
            if done.exists() and "--force" not in sys.argv:
                add_extra(done)
                continue
            d = make(entry, force="--force" in sys.argv)
            print(f"{entry['id']} {entry['group']}: frontman {d['frontman'] or '-'}; {len(d['photos'])} photos; {d['outfit'][:80]} | {d['motif'][:40]}", flush=True)


if __name__ == "__main__":
    main()
