"""A character package (characters/<slug>/character_package.json, format 2) ready for the game: every animation as pygame frames scaled to
one fighter height, facing right and mirrored, with the figure's box in each frame (the hurtbox and the reach of a move come from it);
the specials, the ultimate, the particle, the portrait, the ragdoll parts and the sounds.

Every animation is a strip of square cells (cell = strip height) with the feet on the bottom edge of the cell and the body in its middle,
so a frame is drawn with the middle of its bottom edge on the fighter's feet. The paths in the package are relative to the character's folder.
"""
import json
import random
from pathlib import Path

import pygame

CHARACTERS_DIR = Path(__file__).resolve().parent / "characters"
FIGHTER_HEIGHT = 150   # px on the 1280x720 screen: every fighter stands this tall (their standing frame), whatever its cell


def _trim(surface: pygame.Surface) -> pygame.Surface:
    box = surface.get_bounding_rect(min_alpha=8)
    return surface.subsurface(box).copy() if box.w and box.h else surface


def _scaled(surface: pygame.Surface, factor: float) -> pygame.Surface:
    w, h = max(1, round(surface.get_width() * factor)), max(1, round(surface.get_height() * factor))
    return pygame.transform.smoothscale(surface, (w, h))


class Frame:
    """One picture of the fighter: the surface facing right and mirrored, the figure's box (in the surface's pixels, facing right) and the
    point of the surface that stands on the fighter's feet."""

    def __init__(self, surface: pygame.Surface, box: tuple, foot: tuple):
        self.right = surface
        self.left = pygame.transform.flip(surface, True, False)
        self.box = box
        self.foot = foot

    def image(self, facing: int) -> pygame.Surface:
        return self.right if facing > 0 else self.left


def _sound(path: Path, volume: float = 1.0) -> pygame.mixer.Sound | None:
    if not path.exists() or not pygame.mixer.get_init():
        return None
    try:
        sound = pygame.mixer.Sound(str(path))
    except pygame.error:
        return None
    sound.set_volume(volume)
    return sound


class Character:
    def __init__(self, slug: str):
        self.slug = slug
        d = CHARACTERS_DIR / slug
        pkg = json.loads((d / "character_package.json").read_text(encoding="utf-8"))
        self.package = pkg
        self.name = display_name(slug, pkg)
        self.description = pkg.get("description", "")
        self.catchphrase = pkg.get("catchphrase", "")
        self.color = hex_to_rgb(pkg.get("signature_color", "#ffffff"))

        strips = {name: pygame.image.load(str(d / e["spritesheet"])).convert_alpha() for name, e in pkg["animations"].items()}
        idle = pkg["animations"]["idle"]
        cell = strips["idle"].get_height()
        x0, y0, x1, y1 = idle["boxes"][0] if idle.get("boxes") else (0, 0, cell, cell)
        self.scale = FIGHTER_HEIGHT / max(1, y1 - y0)
        self.frames: dict[str, list[Frame]] = {}
        self.fps: dict[str, float] = {}
        for name, entry in pkg["animations"].items():
            strip = strips[name]
            c = strip.get_height()
            factor = self.scale * cell / c
            boxes = entry.get("boxes") or [None] * (strip.get_width() // c)
            frames = []
            for i in range(strip.get_width() // c):
                surf = _scaled(strip.subsurface((i * c, 0, c, c)), factor)
                if i < len(boxes) and boxes[i]:
                    box = tuple(round(v * factor) for v in boxes[i])
                else:
                    b = surf.get_bounding_rect(min_alpha=8)
                    box = (b.left, b.top, b.right, b.bottom)
                frames.append(Frame(surf, box, (surf.get_width() / 2, surf.get_height())))
            self.frames[name] = frames
            self.fps[name] = float(entry.get("fps", 12))

        def picture(rel: str, height: float) -> Frame | None:
            path = d / rel
            if not rel or not path.exists():
                return None
            surf = _trim(pygame.image.load(str(path)).convert_alpha())
            surf = _scaled(surf, height / surf.get_height())
            return Frame(surf, (0, 0, surf.get_width(), surf.get_height()), (surf.get_width() / 2, surf.get_height()))

        # the specials are free pictures of the whole figure in action: drawn a little taller than the fighter (they carry effects)
        self.specials = {m["slot"]: m for m in pkg.get("specials", [])}
        self.special_frames = {slot: picture(m.get("image", ""), FIGHTER_HEIGHT * 1.3) for slot, m in self.specials.items()}
        self.ultimate = pkg.get("ultimate", {})
        self.ultimate_art = _trim(pygame.image.load(str(d / self.ultimate["image"])).convert_alpha()) if self.ultimate.get("image") else None

        portrait = d / pkg.get("portrait", "")
        self.portrait = _trim(pygame.image.load(str(portrait)).convert_alpha()) if pkg.get("portrait") and portrait.exists() else self.frames["idle"][0].right
        particle = d / pkg.get("particle", "")
        self.particle = _trim(pygame.image.load(str(particle)).convert_alpha()) if pkg.get("particle") and particle.exists() else None

        # ragdoll parts: only for the knock-out explosion, at the scale of the fighter (the assembled T-pose stands as tall as the fighter)
        self.ragdoll: list[pygame.Surface] = []
        rag = d / pkg.get("ragdoll_parts_dir", "ragdoll/parts")
        if (rag / "manifest.json").exists():
            manifest = json.loads((rag / "manifest.json").read_text(encoding="utf-8"))
            assembled = rag.parent / "assembled.png"
            tall = _trim(pygame.image.load(str(assembled)).convert_alpha()).get_height() if assembled.exists() else 900
            for info in manifest.values():
                if (rag / info["file"]).exists():
                    self.ragdoll.append(_scaled(pygame.image.load(str(rag / info["file"])).convert_alpha(), FIGHTER_HEIGHT * 1.1 / tall))

        meme = pkg.get("meme")   # shown on the loading screen
        self.meme = pygame.image.load(str(d / meme["file"])).convert_alpha() if meme and (d / meme["file"]).exists() else None
        # the character's own sounds (from the web) play under the ultimate; every special shouts its name
        self.sounds = [s for s in (_sound(d / f, 0.55) for f in pkg.get("sounds", [])) if s]
        self.voices = {m["slot"]: _sound(d / m["voice"]) for m in pkg.get("specials", []) if m.get("voice")}
        if self.ultimate.get("voice"):
            self.voices["ultimate"] = _sound(d / self.ultimate["voice"])
        self.voice = _sound(d / pkg["voice_line"]) if pkg.get("voice_line") else None

    def random_sound(self) -> pygame.mixer.Sound | None:
        return random.choice(self.sounds) if self.sounds else None


def hex_to_rgb(s: str) -> tuple[int, int, int]:
    s = s.lstrip("#")
    try:
        return tuple(int(s[i:i + 2], 16) for i in (0, 2, 4))
    except ValueError:
        return 255, 255, 255


def display_name(slug: str, pkg: dict) -> str:
    """The name the player typed (the description), else the slug in words."""
    text = (pkg.get("description") or "").strip()
    return text[:1].upper() + text[1:] if 0 < len(text) <= 28 else slug.replace("_", " ").title()


def list_available() -> list[str]:
    if not CHARACTERS_DIR.exists():
        return []
    return sorted(p.name for p in CHARACTERS_DIR.iterdir() if (p / "character_package.json").exists())


def preview(slug: str) -> tuple[pygame.Surface | None, dict]:
    """The portrait and the package of a character without loading all of its frames (the select screen)."""
    d = CHARACTERS_DIR / slug
    try:
        pkg = json.loads((d / "character_package.json").read_text(encoding="utf-8"))
        return _trim(pygame.image.load(str(d / pkg["portrait"])).convert_alpha()), pkg
    except (OSError, KeyError, ValueError, pygame.error):
        return None, {}
