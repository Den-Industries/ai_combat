"""Load a character package (sprite_forge/characters/<slug>/character_package.json, format 2) into ready-to-draw pygame frame
lists per animation, plus its MoveData for each of the special moves (see hitboxes.build_special_movedata).

Every animation is a strip of square cells (see sprites.pixelate: every frame gets forced to UPSCALE_TO x UPSCALE_TO before being
laid into the strip), so slicing is just "cell size = sheet height". The paths in the package are relative to the character's folder.
"""
import json
from pathlib import Path

import pygame

import hitboxes as hb

CHARACTERS_DIR = Path(__file__).resolve().parent / "characters"

# the states of the old fighting_game.py that are named differently in the package (every animation is also under its own name)
STATE_ALIASES = {"walk": "run", "hit_reaction": "hit"}


def _slice_sheet(path: Path) -> list[pygame.Surface]:
    sheet = pygame.image.load(str(path)).convert_alpha()
    cell = sheet.get_height()
    count = sheet.get_width() // cell
    return [sheet.subsurface((i * cell, 0, cell, cell)).copy() for i in range(count)]


class Character:
    def __init__(self, slug: str):
        self.slug = slug
        d = CHARACTERS_DIR / slug
        self.package = json.loads((d / "character_package.json").read_text(encoding="utf-8"))
        self.name = slug.replace("_", " ").title()
        self.description = self.package["description"]
        self.signature_color = self.package.get("signature_color", "#ffffff")
        self.frames: dict[str, list[pygame.Surface]] = {
            name: _slice_sheet(d / entry["spritesheet"]) for name, entry in self.package["animations"].items()}
        for state, name in STATE_ALIASES.items():
            self.frames[state] = self.frames[name]
        self.fps = {name: entry["fps"] for name, entry in self.package["animations"].items()}

        self.portrait = pygame.image.load(str(d / self.package["portrait"])).convert_alpha()
        particle_path = d / self.package["particle"]
        self.particle = pygame.image.load(str(particle_path)).convert_alpha() if particle_path.exists() else None

        self.moves: dict[str, hb.MoveData] = dict(hb.BASIC_MOVES)
        self.specials: list[hb.MoveData] = [
            hb.build_special_movedata({**move, "is_ranged": move["slot"] == "neutral"}) for move in self.package["specials"]]
        self.ultimate_image = pygame.image.load(str(d / self.package["ultimate"]["image"])).convert_alpha()
        self.special_images = {move["slot"]: pygame.image.load(str(d / move["image"])).convert_alpha() for move in self.package["specials"]}

        ragdoll_dir = d / self.package["ragdoll_parts_dir"]
        self.ragdoll_manifest = json.loads((ragdoll_dir / "manifest.json").read_text(encoding="utf-8"))
        self.ragdoll_images = {
            name: pygame.image.load(str(ragdoll_dir / info["file"])).convert_alpha()
            for name, info in self.ragdoll_manifest.items()
        }

        meme = self.package.get("meme")   # shown on the loading screen
        self.meme = pygame.image.load(str(d / meme["file"])).convert_alpha() if meme and (d / meme["file"]).exists() else None
        # sounds of the character (from the web): the game plays one of them during a special attack
        self.sounds = [pygame.mixer.Sound(str(d / f)) for f in self.package.get("sounds", []) if (d / f).exists()]
        self.special_voices = {key: pygame.mixer.Sound(str(d / v)) for key, v in
                               {**{m["slot"]: m.get("voice") for m in self.package["specials"]}, "ultimate": self.package["ultimate"].get("voice")}.items()
                               if v and (d / v).exists()}   # the shouted name of the special

        voice_path = d / self.package["voice_line"] if self.package.get("voice_line") else None
        self.voice = pygame.mixer.Sound(str(voice_path)) if voice_path and voice_path.exists() else None


def list_available() -> list[str]:
    if not CHARACTERS_DIR.exists():
        return []
    return sorted(p.name for p in CHARACTERS_DIR.iterdir() if (p / "character_package.json").exists())


def find_by_query(query: str) -> str | None:
    query = query.strip().lower().replace(" ", "")
    for slug in list_available():
        pkg = json.loads((CHARACTERS_DIR / slug / "character_package.json").read_text(encoding="utf-8"))
        haystack = (slug + pkg["description"]).lower().replace(" ", "")
        if query and query in haystack:
            return slug
    return None
