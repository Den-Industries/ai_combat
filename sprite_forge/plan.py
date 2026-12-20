"""Phase 1 of a character: everything that needs the local LLM (Ollama), the web or the CPU - and
nothing that needs the image model. A batch runs this for every character first, so the 6 GB card
is never asked to hold the LLM and Klein at once.

The result is plan.json in the character's folder: the translated and enriched description, the
character design sheet (spec), the identity photos, the catchphrase and its voice line, the
ultimate, the four special moves (and their names shouted), a meme from the web and the particle concept. Every step is stored as soon as it
is done, so an interrupted plan resumes where it stopped.
"""
import json
from pathlib import Path

import character_sounds
import character_spec
import llm_flavor
import loudness
import reference_lookup
import sprites
import tts
import voice_fx

MAX_PHOTOS = 3


def _load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def make_plan(description: str, seed: int, char_dir: Path, references_dir: Path | None = None) -> dict:
    """Plan of one character, written to char_dir/plan.json. `references_dir` holds the identity photos
    (the folder is filled from the web when it has none)."""
    char_dir.mkdir(parents=True, exist_ok=True)
    print("=== Plan ===", flush=True)
    path = char_dir / "plan.json"
    plan = _load(path)
    if plan.get("description") not in (None, description) or plan.get("seed") not in (None, seed):
        plan = {}  # the folder belonged to another run: start over
    plan.update({"description": description, "seed": seed})

    def step(key: str, fn):
        if key not in plan:
            plan[key] = fn()
            path.write_text(json.dumps(plan, indent=2, ensure_ascii=False), encoding="utf-8")
            print(f"  [plan] {key}: {json.dumps(plan[key], ensure_ascii=False)[:300]}", flush=True)
        return plan[key]

    with llm_flavor.llm_session():
        image_description = step("image_description", lambda: llm_flavor.translate_to_english(description))
        context = step("context", lambda: llm_flavor.fetch_wikipedia_extract(description, image_description))   # the request as written first
        step("catchphrase", lambda: llm_flavor.generate_catchphrase(description, context))
        enriched = step("enriched_description",
                        lambda: llm_flavor.enrich_description_from_wikipedia(image_description, context))
        nonhuman = step("nonhuman", lambda: llm_flavor.classify_body_plan(image_description, context))
        # asked on the ORIGINAL text: the translation flattens a rare word ("ушанка") into "fur hat"
        features = step("features", lambda: llm_flavor.extract_named_items(description, context))

        def photos() -> list[str]:
            folder = references_dir or char_dir / "references"
            folder.mkdir(parents=True, exist_ok=True)
            found = sorted(folder.glob("*.png")) + sorted(folder.glob("*.jpg"))
            if not found:
                found = []
                for query in dict.fromkeys([description, image_description]):   # the prompt as the user wrote it first: a name in Russian is not found by its transliteration
                    found = reference_lookup.find_reference_images(query, folder, max_images=MAX_PHOTOS)
                    if found:
                        break
            return [str(p) for p in found[:MAX_PHOTOS + 2]]

        photo_paths = [Path(p) for p in step("photos", photos)]
        shared_trait = step("shared_trait", lambda: (reference_lookup.detect_shared_visual_trait(photo_paths)
                                                     if photo_paths else None))
        base = step("base_description", lambda: f"{enriched}, {shared_trait}" if shared_trait else enriched)
        monochrome = step("monochrome", lambda: sprites.is_monochrome_description(base))
        spec = step("spec", lambda: character_spec.generate_spec(base, context, nonhuman, monochrome, features,
                                                                 grounded=bool(photo_paths)))
        look = step("iconic_look", lambda: llm_flavor.describe_iconic_look(base, context) if photo_paths else "")
        step("face_covered", lambda: llm_flavor.has_covered_face(base, context))
        identity = step("identity", lambda: character_spec.describe_character(spec, base, nonhuman) + (f" {look}" if look else ""))
        step("extras", lambda: llm_flavor.body_extras(identity, context))
        step("proportions", lambda: llm_flavor.body_proportions(identity, context))   # short legs, a big head ...: a mild nudge of the template   # a tail, long ears, horns, wings: drawn onto the depth maps
        step("avoid", lambda: llm_flavor.things_to_avoid(identity, context))   # what is drawn wrongly onto it: clothes on an animal, a tail on the back
        attack = step("special_attack", lambda: llm_flavor.generate_special_attack(base, context))
        step("special_moves", lambda: llm_flavor.generate_special_moves(base, context))
        step("particle", lambda: dict(zip(("noun", "parts"),
                                          llm_flavor.generate_particle_concept(image_description, context, attack))))
        step("voice_type", lambda: {"archetype": llm_flavor.classify_voice_archetype(image_description),
                                    "gender": llm_flavor.classify_voice_gender(image_description)})

    def voice() -> str:  # Piper on the CPU: no VRAM involved
        kind = plan["voice_type"]
        raw = tts.synthesize(plan["catchphrase"], char_dir / "voice" / "catchphrase_raw.wav", gender=kind["gender"])
        final = loudness.normalize(voice_fx.apply_archetype(raw, char_dir / "voice" / "catchphrase.wav", kind["archetype"]), char_dir / "voice" / "catchphrase.wav")
        raw.unlink(missing_ok=True)
        return str(final)

    step("voice", voice)

    def special_voices() -> dict:   # the names of the ultimate and the specials, shouted in the voice of the character (paths in the folder)
        kind = plan["voice_type"]
        names = {"ultimate": plan["special_attack"]["name"],
                 **{slot: move["name"] for slot, move in zip(llm_flavor.SPECIAL_SLOTS, plan["special_moves"])}}
        out = {}
        for key, text in names.items():
            raw = tts.synthesize(text.rstrip("!.") + "!", char_dir / "voice" / f"special_{key}_raw.wav", gender=kind["gender"])
            made = voice_fx.apply_archetype(raw, char_dir / "voice" / f"special_{key}.wav", kind["archetype"])
            loudness.normalize(made, made)   # the same comfortable level as every other sound
            raw.unlink(missing_ok=True)
            out[key] = f"voice/special_{key}.wav"
        return out

    step("special_voices", special_voices)

    def meme() -> dict | None:   # a meme about the character from the web (None: this character has none)
        return reference_lookup.find_meme([description, image_description, character_sounds.latin(description)], char_dir / "meme")   # the prompt as written first

    step("meme", meme)
    step("sounds", lambda: character_sounds.generate([description, image_description], char_dir / "sounds"))   # three sounds that fit the name (the sound generator)
    return plan
