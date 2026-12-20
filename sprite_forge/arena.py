"""The background of a fight, made for the two characters that fight: the LLM (on the machine that plans) invents a place that both of them
belong to or that is funny for the pair, SDXL paints it wide, with no characters in it and a clear floor in the lower third.

    python arena.py <slug_a> <slug_b>            -> arenas/<slug_a>__<slug_b>/{place.json,arena.png}   (text on the laptop, picture where SDXL is)
    python arena.py <slug_a> <slug_b> --text     only the text of the place
"""
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

ARENAS = HERE / "arenas"
WIDTH, HEIGHT = 1344, 768
STYLE = ("16-bit pixel art fighting game stage background, wide side view, a clear flat floor in the lower third of the picture, the "
         "scenery in the distance with depth, rich colours, detailed, no characters, no people, no text, no logos")


def place_text(plans: list[dict]) -> dict:
    import llm_flavor
    who = " and ".join(f"{p['description']} ({p.get('identity', '')[:160]})" for p in plans)
    prompt = (f"Two characters fight each other in a 2D fighting game: {who}.\n"
              "Invent ONE place for the arena of their fight: a place that fits both of them, or a funny clash between their worlds. "
              "Family-friendly, nothing about real tragedies. Describe only the SCENERY (no characters, no people, no text), under 40 words, "
              'present tense, concrete things to paint. Reply as strict JSON: {"name": "2-4 words", "scene": "..."} and nothing else.')
    with llm_flavor.llm_session():
        for _ in range(3):
            raw = llm_flavor._chat_safe(prompt, temperature=0.9)
            match = re.search(r"\{.*\}", raw, re.DOTALL)
            try:
                data = json.loads(match.group(0)) if match else {}
            except ValueError:
                continue
            if data.get("name") and data.get("scene"):
                return {"name": str(data["name"]), "scene": str(data["scene"])}
    return {"name": "Empty arena", "scene": "an empty stone arena under a cloudy sky"}


def draw(folder: Path, seed: int) -> Path:
    import comfy
    import sdxl
    place = json.loads((folder / "place.json").read_text(encoding="utf-8"))
    scene = re.sub(r"[^.]*\b(fighters?|figures?|characters?|people|persons?|duel|battl\w*|square off|squares off)\b[^.]*\.?", "", place["scene"], flags=re.I).strip() or place["name"]
    prompt = f"{scene}. {STYLE}."   # the scene may only be scenery: a sentence that names a fighter or a figure is dropped
    out = folder / "arena.png"
    comfy.resilient(sdxl.render, prompt, seed, out, WIDTH, HEIGHT, loras=[(sdxl.PIXEL, 0.4)],
                    extra_negative="characters, people, person, fighters, fighter, figure, figures, silhouette, silhouettes, crowd, text, watermark, ui, close-up, portrait")
    return out


if __name__ == "__main__":
    a, b = sys.argv[1], sys.argv[2]
    folder = ARENAS / f"{a}__{b}"
    folder.mkdir(parents=True, exist_ok=True)
    if not (folder / "place.json").exists():
        plans = [json.loads((HERE / "characters" / s / "plan.json").read_text(encoding="utf-8")) for s in (a, b)]
        (folder / "place.json").write_text(json.dumps(place_text(plans), indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.loads((folder / "place.json").read_text(encoding="utf-8")), flush=True)
    if "--text" not in sys.argv:
        print("saved", draw(folder, abs(hash((a, b))) % 100000), flush=True)
