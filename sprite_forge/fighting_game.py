"""First playable prototype: local 2-player fighting game, one keyboard
split left/right MK-style. Character select is sequential text entry (P1
picks, then P2): typing something that matches an already-archived
character (character_loader.find_by_query) loads it instantly; typing
anything else runs the full generation pipeline right there (run cycle,
moveset, specials, ragdoll, voice - the same forge.py used everywhere
else), with a progress screen, then loads the result. That takes several minutes - there's no way around actually
generating the assets - but it's the whole point of the project, so it runs
inline rather than requiring a separate manual step beforehand.

Controls
--------
Player 1 (left hand):     Player 2 (right hand):
  Move:  W A S D             Move:  Arrow keys
  Block: Q                   Block: U
  High Punch (hook):  R      High Punch (hook):  I
  Low  Punch (jab):   F      Low  Punch (jab):   K
  High Kick:           T      High Kick:           O
  Low  Kick:           G      Low  Kick:           L
  Special (cycles 1-6): E    Special (cycles 1-6): P
"""
import json
import math
import random
import re
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import pygame

import sfx

import hitboxes as hb
from character_loader import CHARACTERS_DIR, Character, find_by_query, list_available

SCREEN_W, SCREEN_H = 1280, 720
GROUND_SCREEN_Y = 600
PPU = 2.8                      # screen pixels per game-world unit
FPS = 60
STAGE_MARGIN = 60
MAX_HEALTH = 100
ROUNDS_TO_WIN = 2

SPRITE_FORGE_DIR = Path(__file__).resolve().parent
PY_EXE = r"D:/Projects/ai_combat/ComfyUI_windows_portable/python_embeded/python.exe"
# generation (forge.py) needs the zenv environment: scikit-image, torch 2.8 (the game itself runs on PY_EXE)
FORGE_PY_EXE = r"D:/Projects/ai_combat/zenv/Scripts/python.exe"

# Shared visual identity with the project's web galleries (Fighter Roster,
# Character Forge etc.) - dark arcade-marquee ground, amber accent.
BG = (11, 10, 15)
BG_RAISED = (22, 20, 30)
BG_RAISED_2 = (30, 28, 38)
ACCENT = (255, 176, 32)
ACCENT_DIM = (122, 87, 20)
TEXT = (242, 237, 226)
TEXT_DIM = (155, 145, 165)
GOOD = (95, 213, 118)
P1_COLOR = (224, 72, 72)
P2_COLOR = (72, 122, 224)
DANGER = (255, 90, 90)


def make_fonts() -> dict[str, pygame.font.Font]:
    """Arial Black/Impact-family display face for headers (the same
    "arcade marquee" treatment used across the project's web pages), a clean
    body face, and monospace for stats/timers - with graceful fallback since
    not every Windows install has the same font set registered."""
    available = pygame.font.get_fonts()

    def pick(candidates: list[str], size: int, bold: bool = False) -> pygame.font.Font:
        for name in candidates:
            if name in available:
                return pygame.font.SysFont(name, size, bold=bold)
        return pygame.font.SysFont(None, size, bold=True)

    display_names = ["arialblack", "impact", "bahnschrift", "arial"]
    body_names = ["segoeui", "arial", "verdana"]
    return {
        "huge": pick(display_names, 56, bold=True),
        "display": pick(display_names, 30, bold=True),
        "display_sm": pick(display_names, 20, bold=True),
        "body": pick(body_names, 22),
        "body_sm": pick(body_names, 17),
        "mono": pygame.font.SysFont("consolas", 22),
        "mono_sm": pygame.font.SysFont("consolas", 15),
    }


_SOUND_CACHE: dict[str, pygame.mixer.Sound] = {}


def play_sfx(path: Path | None, volume: float = 1.0):
    if path is None or not path.exists():
        return
    key = str(path)
    if key not in _SOUND_CACHE:
        try:
            _SOUND_CACHE[key] = pygame.mixer.Sound(key)
        except pygame.error:
            return
    snd = _SOUND_CACHE[key]
    snd.set_volume(volume)
    snd.play()


def play_move_sfx(state: str, blocked: bool, volume: float = 0.7):
    key = "block" if blocked else state
    play_sfx(sfx.move_sfx(key), volume)


def play_announcer(key: str, volume: float = 0.9):
    play_sfx(sfx.announcer(key), volume)


def make_stage_background(w: int, h: int, ground_y: int) -> pygame.Surface:
    """Vertical gradient + a soft radial glow over the ground line, instead
    of a flat fill - drawn once at startup into its own Surface and blitted
    every frame, so the per-frame cost is one blit, not a gradient redraw."""
    surf = pygame.Surface((w, h))
    top = (14, 13, 20)
    bottom = (26, 23, 34)
    for y in range(h):
        t = y / h
        color = tuple(int(top[i] + (bottom[i] - top[i]) * t) for i in range(3))
        pygame.draw.line(surf, color, (0, y), (w, y))

    # Normal alpha blending, not BLEND_RGBA_ADD - additive mode ignores each
    # ellipse's own alpha as a blend *weight* and just adds its full RGB to
    # the destination every time, so 65 stacked "faint" ellipses saturated
    # into one solid amber block instead of a soft falloff.
    glow = pygame.Surface((w, 260), pygame.SRCALPHA)
    cx = w // 2
    for i in range(130, 0, -2):
        alpha = int(26 * (1 - i / 130))
        pygame.draw.ellipse(glow, (*ACCENT, alpha), (cx - i * 4, 130 - i, i * 8, i * 2))
    surf.blit(glow, (0, ground_y - 130))
    return surf

CONTROLS_P1 = {
    "left": pygame.K_a, "right": pygame.K_d, "up": pygame.K_w, "down": pygame.K_s,
    "block": pygame.K_q, "hook": pygame.K_r, "jab": pygame.K_f,
    "high_kick": pygame.K_t, "low_kick": pygame.K_g, "special": pygame.K_e,
}
CONTROLS_P2 = {
    "left": pygame.K_LEFT, "right": pygame.K_RIGHT, "up": pygame.K_UP, "down": pygame.K_DOWN,
    "block": pygame.K_u, "hook": pygame.K_i, "jab": pygame.K_k,
    "high_kick": pygame.K_o, "low_kick": pygame.K_l, "special": pygame.K_p,
}

ATTACK_KEYS = ("hook", "jab", "high_kick", "low_kick", "special")


def world_to_screen(x: float, y: float) -> tuple[int, int]:
    return int(SCREEN_W / 2 + x * PPU), int(GROUND_SCREEN_Y - y * PPU)


class RagdollPiece:
    def __init__(self, image: pygame.Surface, x: float, y: float, vx: float, vy: float):
        self.image = image
        self.x, self.y = x, y
        self.vx, self.vy = vx, vy
        self.angle = 0.0
        self.spin = random.uniform(-6, 6)

    def update(self):
        self.vy -= 0.5
        self.x += self.vx
        self.y += self.vy
        self.angle += self.spin
        if self.y < 0:
            self.y = 0
            self.vy *= -0.35
            self.vx *= 0.7
            self.spin *= 0.6

    def draw(self, surf: pygame.Surface):
        img = pygame.transform.rotate(self.image, self.angle)
        sx, sy = world_to_screen(self.x, self.y)
        rect = img.get_rect(center=(sx, sy))
        surf.blit(img, rect)


class Projectile:
    def __init__(self, image: pygame.Surface | None, x: float, y: float, facing: int,
                 move: hb.MoveData, owner: "Fighter"):
        self.image = image
        self.x, self.y, self.facing = x, y, facing
        self.move = move
        self.owner = owner
        self.dead = False

    def update(self):
        self.x += self.facing * self.move.projectile_speed
        if abs(self.x) > SCREEN_W / PPU:
            self.dead = True

    def hitbox(self) -> hb.Box:
        return hb.projectile_hitbox(self.x, self.y, self.facing)

    def draw(self, surf: pygame.Surface):
        if self.image is None:
            return
        size = int(hb.STANDING_HEIGHT * 0.22 * PPU)
        img = pygame.transform.smoothscale(self.image, (size, size))
        sx, sy = world_to_screen(self.x, self.y)
        surf.blit(img, img.get_rect(center=(sx, sy)))


class Fighter:
    def __init__(self, char: Character, x: float, facing: int, controls: dict):
        self.char = char
        self.x = x
        self.y = 0.0
        self.vy = 0.0
        self.vx = 0.0
        self.facing = facing
        self.controls = controls
        self.health = MAX_HEALTH
        self.state = "idle"
        self.state_timer = 0
        self.current_move: hb.MoveData | None = None
        self.hit_registered = False
        self.blocking = False
        self.special_index = 0
        self.hitstun = 0
        self.blockstun = 0
        self.ko_triggered = False
        self.anim_timer = 0.0
        self.hitflash_timer = 0
        self._prev_attack_keys = {"hook": False, "jab": False, "high_kick": False,
                                   "low_kick": False, "special": False}

    @property
    def next_special_name(self) -> str:
        return self.char.specials[self.special_index % len(self.char.specials)].name

    @property
    def alive(self) -> bool:
        return self.health > 0

    def scale_for(self, img: pygame.Surface) -> pygame.Surface:
        h = img.get_height()
        scale = (hb.STANDING_HEIGHT * PPU) / h
        w = int(img.get_width() * scale)
        return pygame.transform.smoothscale(img, (w, int(h * scale)))

    def current_frames(self) -> list[pygame.Surface]:
        return self.char.frames.get(self.state) or self.char.frames["idle"]

    def hurtbox(self) -> hb.Box:
        state_key = self.state if self.state in hb.HURTBOXES else "idle"
        if self.state in hb.BASIC_MOVES or self.state == "special":
            state_key = "attack" if self.state in hb.BASIC_MOVES else "special"
        if self.state == "jump":
            state_key = "jump"
        return hb.hurtbox_for(state_key, self.x, self.y, self.facing)

    def start_move(self, move: hb.MoveData, state_name: str):
        self.state = state_name
        self.state_timer = 0
        self.current_move = move
        self.hit_registered = False
        self.vx = 0  # attacks root the character in place - no sliding through a jab

    def locked(self) -> bool:
        return self.hitstun > 0 or self.blockstun > 0 or self.current_move is not None

    def handle_input(self, keys, opponent_x: float):
        c = self.controls
        # Edge-detect attack keys (this frame's held-vs-previous-frame's
        # held), computed and stored *before* any early return below, so a
        # key still held down from before the last attack started doesn't
        # look like a fresh press the instant current_move clears - without
        # this, holding a button fires the move once, then immediately
        # refires it again and again the moment recovery ends, since
        # pygame.key.get_pressed() reports "held" every frame, not "just
        # pressed". Only a real release-then-press counts as a new attack.
        attack_keys = ("hook", "jab", "high_kick", "low_kick", "special")
        pressed_now = {k: keys[c[k]] for k in attack_keys}
        just_pressed = {k: pressed_now[k] and not self._prev_attack_keys[k] for k in attack_keys}
        self._prev_attack_keys = pressed_now

        if self.hitstun > 0:
            self.hitstun -= 1
            return
        if self.blockstun > 0:
            self.blockstun -= 1
            return

        if self.current_move is not None:
            return  # mid-attack: committed until recovery finishes (see update())

        if self.state == "ko":
            return

        self.blocking = keys[c["block"]] and self.y == 0
        if self.blocking:
            self.state = "block"
            return

        # face the opponent automatically, like MK
        self.facing = 1 if opponent_x >= self.x else -1

        if keys[c["down"]] and self.y == 0:
            self.state = "crouch"
            return

        for key_name in ("hook", "jab", "high_kick", "low_kick"):
            if just_pressed[key_name]:
                self.start_move(hb.BASIC_MOVES[key_name], key_name)
                return
        if just_pressed["special"]:
            move = self.char.specials[self.special_index % len(self.char.specials)]
            self.special_index += 1
            self.start_move(move, "special")
            return

        if keys[c["up"]] and self.y == 0:
            self.vy = 11.5
        if keys[c["left"]]:
            self.vx = -3.6
        elif keys[c["right"]]:
            self.vx = 3.6
        else:
            self.vx = 0
        self.state = "jump" if self.y > 0 else ("walk" if self.vx != 0 else "idle")

    def physics(self):
        if self.hitflash_timer > 0:
            self.hitflash_timer -= 1
        if self.y > 0 or self.vy > 0:
            self.vy -= 0.6
            self.y = max(self.y + self.vy, 0)
            if self.y == 0:
                self.vy = 0
        self.x += self.vx
        self.x = max(-SCREEN_W / (2 * PPU) + STAGE_MARGIN, min(SCREEN_W / (2 * PPU) - STAGE_MARGIN, self.x))

    def advance_attack(self) -> bool:
        """Returns True while an attack's hitbox should be tested this frame."""
        move = self.current_move
        self.state_timer += 1
        active_now = move.startup <= self.state_timer < move.startup + move.active
        if self.state_timer >= move.total_frames:
            self.current_move = None
            self.state = "idle"
        return active_now and not self.hit_registered

    def take_hit(self, move: hb.MoveData, from_facing: int):
        blocked = self.blocking and not move.unblockable
        push = move.knockback * (1 if from_facing >= 0 else -1)
        self.x += push * 0.35
        self.vx = 0
        sfx_state = "grab" if move.is_grab else ("special" if move.name not in hb.BASIC_MOVES else move.name)
        play_move_sfx(sfx_state, blocked)
        self.hitflash_timer = 4
        if blocked:
            self.blockstun = move.blockstun
            self.current_move = None
        else:
            self.health -= move.damage
            self.hitstun = move.hitstun
            self.current_move = None
            self.state = "hit_reaction"
            self.state_timer = 0
            if self.health <= 0:
                self.health = 0
                self.state = "ko"


def resolve_combat(a: Fighter, b: Fighter, projectiles: list[Projectile]):
    for attacker, defender in ((a, b), (b, a)):
        if attacker.current_move is None:
            continue
        active = attacker.advance_attack()
        if not active:
            continue
        move = attacker.current_move
        if move.is_ranged:
            # ranged specials spawn a projectile once, on their first active frame,
            # instead of testing a hitbox glued to the attacker
            attacker.hit_registered = True
            spawn_y = attacker.y + hb.STANDING_HEIGHT * 0.5
            projectiles.append(Projectile(attacker.char.particle, attacker.x + attacker.facing * 30,
                                           spawn_y, attacker.facing, move, attacker))
            continue
        box = hb.attack_hitbox(move, attacker.x, attacker.y, attacker.facing)
        if box.overlaps(defender.hurtbox()):
            defender.take_hit(move, attacker.facing)
            attacker.hit_registered = True

    for proj in projectiles:
        proj.update()
        target = b if proj.owner is a else a
        if not proj.dead and proj.hitbox().overlaps(target.hurtbox()):
            target.take_hit(proj.move, proj.facing)
            proj.dead = True
    projectiles[:] = [p for p in projectiles if not p.dead]


def spawn_ragdoll(fighter: Fighter) -> list[RagdollPiece]:
    pieces = []
    for name, img in fighter.char.ragdoll_images.items():
        img = fighter.scale_for(img)
        vx = random.uniform(-4, 4) * fighter.facing * -1 + random.uniform(-2, 2)
        vy = random.uniform(6, 12)
        pieces.append(RagdollPiece(img, fighter.x + random.uniform(-10, 10), fighter.y + 60, vx, vy))
    return pieces


def draw_health_bar(surf, x, y, w, h, frac, color):
    frac = max(frac, 0)
    fill_color = DANGER if frac < 0.25 else color
    bar_rect = (x, y, w, h)
    pygame.draw.rect(surf, BG_RAISED_2, bar_rect, border_radius=h // 2)
    if frac > 0:
        pygame.draw.rect(surf, fill_color, (x, y, max(int(w * frac), h), h), border_radius=h // 2)
    pygame.draw.rect(surf, TEXT, bar_rect, 2, border_radius=h // 2)


def draw_portrait(surf, portrait: pygame.Surface, box: pygame.Rect, border_color):
    pygame.draw.rect(surf, BG_RAISED, box, border_radius=8)
    scale = min(box.w / portrait.get_width(), box.h / portrait.get_height())
    size = (max(int(portrait.get_width() * scale), 1), max(int(portrait.get_height() * scale), 1))
    scaled = pygame.transform.smoothscale(portrait, size)
    prev_clip = surf.get_clip()
    surf.set_clip(box)
    surf.blit(scaled, scaled.get_rect(center=box.center))
    surf.set_clip(prev_clip)
    pygame.draw.rect(surf, border_color, box, 3, border_radius=8)


def hex_to_rgb(s: str) -> tuple[int, int, int]:
    s = s.lstrip("#")
    return tuple(int(s[i:i + 2], 16) for i in (0, 2, 4))


def slugify(text: str) -> str:
    s = re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")
    return s[:40] or "character"


def generate_character_on_demand(screen, fonts, description: str) -> str | None:
    """Runs forge.py (the same full pipeline used
    everywhere else in this project) as a subprocess and shows a progress
    screen while it works - a subprocess rather than calling the generation
    functions in-process so a crash or hang in there can't take the game
    down with it, and so the pygame event loop / window stays responsive
    (still redrawing, still able to process the OS QUIT event) the whole
    time instead of freezing for however many minutes generation takes."""
    slug = slugify(description)
    log_path = CHARACTERS_DIR / slug / "_gen_log.txt"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    seed = random.randint(0, 2**32 - 1)

    with open(log_path, "w", encoding="utf-8") as log_file:
        proc = subprocess.Popen(
            # -u: unbuffered stdout - without it, prints sit in Python's
            # block-buffer (since stdout here is a file, not a TTY) and
            # don't reach the log until the buffer fills or the process
            # exits, so the "current step" progress display below would
            # just show stale/blank text for most of the run.
            [FORGE_PY_EXE, "-u", "forge.py", description, "--seed", str(seed), "--slug", slug],
            cwd=str(SPRITE_FORGE_DIR), stdout=log_file, stderr=subprocess.STDOUT,
            # Env override must come AFTER the **os.environ spread, not
            # before - a dict literal's later keys win, so {"PYTHONUTF8":
            # "1", **os.environ} actually lets an inherited PYTHONUTF8 value
            # silently overwrite the "1" instead of the other way around.
            env={**__import__("os").environ, "PYTHONUTF8": "1", "PYTHONIOENCODING": "utf-8"},
        )

        clock = pygame.time.Clock()
        start = time.time()
        spinner, frame = "◐◓◑◒", 0
        pipeline_stages = [
            "Plan", "Reference", "Portrait", "Run cycle", "Attacks and poses",
            "Special moves", "Particle", "Ragdoll", "Package",
        ]
        while proc.poll() is None:
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    proc.terminate()
                    pygame.quit(); sys.exit()

            screen.fill(BG)
            head = fonts["display"].render(f"Generating {spinner[frame % 4]}", True, ACCENT)
            screen.blit(head, (60, 50))
            name = fonts["body"].render(f'“{description}”', True, TEXT)
            screen.blit(name, (60, 96))

            try:
                lines = log_path.read_text(encoding="utf-8", errors="ignore").strip().splitlines()
            except OSError:
                lines = []
            stage_lines = [l.strip("= ").strip() for l in lines if l.strip().startswith("===")]
            latest = stage_lines[-1] if stage_lines else ""
            matched_idx = -1
            for i, name_sub in enumerate(pipeline_stages):
                if any(name_sub.lower() in sl.lower() for sl in stage_lines):
                    matched_idx = i

            y = 150
            for i, name_sub in enumerate(pipeline_stages):
                if i < matched_idx:
                    mark, color = "●", GOOD
                elif i == matched_idx:
                    mark, color = spinner[frame % 4], ACCENT
                else:
                    mark, color = "·", TEXT_DIM
                row = fonts["body_sm"].render(f"{mark}  {name_sub}", True, color)
                screen.blit(row, (60, y))
                y += 30

            elapsed = int(time.time() - start)
            info = fonts["mono_sm"].render(
                f"Elapsed {elapsed // 60}m {elapsed % 60:02d}s  ·  usually 10-20 min  ·  window stays open",
                True, TEXT_DIM,
            )
            screen.blit(info, (60, SCREEN_H - 90))
            detail = latest if latest else (lines[-1][:110] if lines else "")
            detail_label = fonts["mono_sm"].render(detail[:110], True, (100, 170, 210))
            screen.blit(detail_label, (60, SCREEN_H - 60))
            pygame.display.flip()
            frame += 1
            clock.tick(8)

    if proc.returncode != 0:
        return None

    return slug


def show_generation_error(screen, fonts, description: str):
    screen.fill(BG)
    head = fonts["display"].render("Generation failed", True, DANGER)
    screen.blit(head, (60, 60))
    msg = fonts["body"].render(f'“{description}”', True, TEXT)
    screen.blit(msg, (60, 116))
    hint = fonts["body_sm"].render(
        "See characters/<name>/_gen_log.txt for details. Press any key or click to try again.", True, TEXT_DIM,
    )
    screen.blit(hint, (60, 156))
    pygame.display.flip()
    waiting = True
    while waiting:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                pygame.quit(); sys.exit()
            if event.type in (pygame.KEYDOWN, pygame.MOUSEBUTTONDOWN):
                waiting = False


_preview_cache: dict[str, tuple[pygame.Surface | None, dict]] = {}


def _load_preview(slug: str) -> tuple[pygame.Surface | None, dict]:
    if slug not in _preview_cache:
        try:
            pkg = json.loads((CHARACTERS_DIR / slug / "character_package.json").read_text(encoding="utf-8"))
            portrait = pygame.image.load(pkg["portrait"]).convert_alpha()
        except Exception:
            portrait, pkg = None, {}
        _preview_cache[slug] = (portrait, pkg)
    return _preview_cache[slug]


def character_select(screen, fonts, player_label: str, accent: tuple[int, int, int]) -> str:
    """Two ways to confirm, deliberately - typing + Enter can fail for
    reasons outside our control (window focus, a keyboard/OS that doesn't
    deliver K_RETURN, remote-desktop input quirks), so every character also
    gets a clickable button and there's an on-screen CONFIRM button next to
    the text box. Mouse click always works when a keyboard event doesn't.

    Confirming text that matches an archived character loads it instantly;
    confirming anything else generates it from scratch (see
    generate_character_on_demand) - typing literally anything and getting a
    playable character back is the actual point of the project."""
    query = ""
    clock = pygame.time.Clock()

    confirm_button = pygame.Rect(60, 178, 160, 46)
    preview_box = pygame.Rect(SCREEN_W - 320, 60, 260, 260)

    def confirm(text: str) -> str | None:
        text = text.strip()
        slug = find_by_query(text)
        if slug:
            return slug
        if not text:
            return None
        result = generate_character_on_demand(screen, fonts, text)
        if result is None:
            show_generation_error(screen, fonts, text)
            return None
        _preview_cache.pop(result, None)
        return result

    while True:
        available = list_available()
        char_buttons = []
        by = 360
        for slug in available:
            char_buttons.append((pygame.Rect(60, by, 240, 46), slug))
            by += 58

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                pygame.quit(); sys.exit()
            if event.type == pygame.KEYDOWN:
                if event.key in (pygame.K_RETURN, pygame.K_KP_ENTER):
                    slug = confirm(query)
                    if slug:
                        return slug
                elif event.key == pygame.K_BACKSPACE:
                    query = query[:-1]
                else:
                    ch = event.unicode
                    if ch.isprintable():
                        query += ch
            if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                if confirm_button.collidepoint(event.pos):
                    slug = confirm(query)
                    if slug:
                        return slug
                for rect, slug in char_buttons:
                    if rect.collidepoint(event.pos):
                        return slug

        mouse_pos = pygame.mouse.get_pos()
        screen.fill(BG)
        pygame.draw.rect(screen, BG_RAISED, (0, 0, SCREEN_W, 40))
        eyebrow = fonts["mono_sm"].render(f"CHARACTER SELECT · {player_label}", True, accent)
        screen.blit(eyebrow, (60, 11))

        title = fonts["display"].render("Type any character", True, TEXT)
        screen.blit(title, (60, 64))

        box_rect = pygame.Rect(60, 118, 420, 46)
        pygame.draw.rect(screen, BG_RAISED, box_rect, border_radius=6)
        pygame.draw.rect(screen, accent if query else (60, 56, 70), box_rect, 2, border_radius=6)
        cursor = "_" if (pygame.time.get_ticks() // 500) % 2 == 0 else " "
        box = fonts["body"].render(query + cursor, True, TEXT)
        screen.blit(box, (box_rect.x + 12, box_rect.y + 10))

        match = find_by_query(query)
        button_active = bool(query.strip())
        pygame.draw.rect(screen, GOOD if button_active else BG_RAISED_2, confirm_button, border_radius=8)
        confirm_label = fonts["display_sm"].render("CONFIRM", True, BG if button_active else TEXT_DIM)
        screen.blit(confirm_label, confirm_label.get_rect(center=confirm_button.center))

        if match:
            status_text, status_color = f"● load existing: {match}", GOOD
        elif query.strip():
            status_text, status_color = "> new character — will generate (~10-20 min)", accent
        else:
            status_text, status_color = "", TEXT_DIM
        status = fonts["body_sm"].render(status_text, True, status_color)
        screen.blit(status, (240, 191))

        pick_label = fonts["mono_sm"].render("— or pick an existing fighter —", True, TEXT_DIM)
        screen.blit(pick_label, (60, 332))
        for rect, slug in char_buttons:
            hovered = rect.collidepoint(mouse_pos)
            pygame.draw.rect(screen, BG_RAISED_2 if hovered else BG_RAISED, rect, border_radius=8)
            pygame.draw.rect(screen, accent if hovered else ACCENT_DIM, rect, 2, border_radius=8)
            label = fonts["body_sm"].render(slug.replace("_", " "), True, TEXT)
            screen.blit(label, label.get_rect(midleft=(rect.x + 14, rect.centery)))

        # live preview panel: portrait + catchphrase for whatever currently matches
        pygame.draw.rect(screen, BG_RAISED, preview_box, border_radius=10)
        if match:
            portrait, pkg = _load_preview(match)
            pygame.draw.rect(screen, accent, preview_box, 2, border_radius=10)
            if portrait:
                inner = preview_box.inflate(-24, -24)
                inner.height -= 40
                scale = min(inner.w / portrait.get_width(), inner.h / portrait.get_height())
                size = (max(int(portrait.get_width() * scale), 1), max(int(portrait.get_height() * scale), 1))
                scaled = pygame.transform.smoothscale(portrait, size)
                screen.blit(scaled, scaled.get_rect(midtop=(preview_box.centerx, preview_box.y + 12)))
            name_label = fonts["display_sm"].render(match.replace("_", " ").title(), True, TEXT)
            screen.blit(name_label, name_label.get_rect(midbottom=(preview_box.centerx, preview_box.bottom - 34)))
            phrase = pkg.get("catchphrase", "")
            if phrase:
                phrase_label = fonts["mono_sm"].render(f"“{phrase[:34]}”", True, TEXT_DIM)
                screen.blit(phrase_label, phrase_label.get_rect(midbottom=(preview_box.centerx, preview_box.bottom - 12)))
        else:
            pygame.draw.rect(screen, (40, 38, 50), preview_box, 2, border_radius=10)
            hint = fonts["mono_sm"].render("preview", True, TEXT_DIM)
            screen.blit(hint, hint.get_rect(center=preview_box.center))

        pygame.display.flip()
        clock.tick(FPS)


def play_round_intro(screen, fonts, stage_bg, p1, p2, round_num: int):
    """"ROUND N" then "FIGHT!" - held on screen with the announcer voice
    lines we already had in the SFX pack but never actually played."""
    play_announcer(f"round_{round_num}" if round_num <= 3 else "prepare_yourself")
    clock = pygame.time.Clock()
    for label, hold_ms, color in ((f"ROUND {round_num}", 900, TEXT), ("FIGHT!", 550, ACCENT)):
        if label == "FIGHT!":
            play_announcer("fight")
        elapsed = 0
        while elapsed < hold_ms:
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    pygame.quit(); sys.exit()
            screen.blit(stage_bg, (0, 0))
            draw_portrait(screen, p1.char.portrait, pygame.Rect(20, 16, 56, 56), P1_COLOR)
            draw_portrait(screen, p2.char.portrait, pygame.Rect(SCREEN_W - 76, 16, 56, 56), P2_COLOR)
            t = fonts["huge"].render(label, True, color)
            shadow = fonts["huge"].render(label, True, BG)
            rect = t.get_rect(center=(SCREEN_W // 2, SCREEN_H // 2 - 40))
            screen.blit(shadow, rect.move(3, 3))
            screen.blit(t, rect)
            pygame.display.flip()
            dt = clock.tick(FPS)
            elapsed += dt


def show_victory_screen(screen, fonts, stage_bg, winner: "Fighter", winner_color, hold_ms=2200):
    """Non-blocking (keeps redrawing every frame) instead of the old
    pygame.time.wait() call, which froze the whole window - including
    ignoring the OS close button - for the duration of the pause."""
    if winner.char.voice:
        winner.char.voice.play()
    play_announcer("flawless_victory" if winner.health >= MAX_HEALTH else "winner")
    clock = pygame.time.Clock()
    elapsed = 0
    while elapsed < hold_ms:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                pygame.quit(); sys.exit()
        screen.blit(stage_bg, (0, 0))
        box = pygame.Rect(0, 0, 300, 300)
        box.center = (SCREEN_W // 2, SCREEN_H // 2 - 40)
        draw_portrait(screen, winner.char.portrait, box, winner_color)
        name = fonts["huge"].render(f"{winner.char.name.upper()} WINS", True, ACCENT)
        screen.blit(name, name.get_rect(center=(SCREEN_W // 2, box.bottom + 46)))
        if winner.char.package.get("catchphrase"):
            phrase = fonts["body"].render(f"“{winner.char.package['catchphrase']}”", True, TEXT_DIM)
            screen.blit(phrase, phrase.get_rect(center=(SCREEN_W // 2, box.bottom + 88)))
        pygame.display.flip()
        elapsed += clock.tick(FPS)


def main():
    pygame.init()
    pygame.mixer.init()
    screen = pygame.display.set_mode((SCREEN_W, SCREEN_H))
    pygame.display.set_caption("sprite_forge fighting prototype")

    # Windows often refuses to hand keyboard focus to a window opened by a
    # non-interactive parent process (a launched script, not something the
    # user clicked) - the window appears but every keypress goes nowhere
    # until the user manually clicks it. Force focus at startup instead of
    # relying on that click.
    if sys.platform == "win32":
        try:
            import ctypes
            hwnd = pygame.display.get_wm_info()["window"]
            ctypes.windll.user32.SetForegroundWindow(hwnd)
            ctypes.windll.user32.BringWindowToTop(hwnd)
        except Exception:
            pass

    fonts = make_fonts()
    clock = pygame.time.Clock()
    stage_bg = make_stage_background(SCREEN_W, SCREEN_H, GROUND_SCREEN_Y)

    slug1 = character_select(screen, fonts, "PLAYER 1", P1_COLOR)
    slug2 = character_select(screen, fonts, "PLAYER 2", P2_COLOR)
    char1, char2 = Character(slug1), Character(slug2)

    def new_round():
        f1 = Fighter(char1, -150, 1, CONTROLS_P1)
        f2 = Fighter(char2, 150, -1, CONTROLS_P2)
        return f1, f2

    p1, p2 = new_round()
    projectiles: list[Projectile] = []
    ragdoll: list[RagdollPiece] = []
    round_over_timer = 0
    p1_rounds = p2_rounds = 0
    round_number = 1
    shake_timer = 0
    play_round_intro(screen, fonts, stage_bg, p1, p2, round_number)

    running = True
    while running:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False

        keys = pygame.key.get_pressed()

        if p1.state != "ko" and p2.state != "ko":
            p1.handle_input(keys, p2.x)
            p2.handle_input(keys, p1.x)
            p1.physics()
            p2.physics()
            # keep players from swapping sides through each other
            if p1.x < p2.x and p1.x + 40 > p2.x - 40:
                overlap = (p1.x + 40) - (p2.x - 40)
                p1.x -= overlap / 2
                p2.x += overlap / 2
            resolve_combat(p1, p2, projectiles)
            if p1.hitflash_timer == 4 or p2.hitflash_timer == 4:
                shake_timer = 6
        else:
            for p in (p1, p2):
                if p.state == "ko" and not p.ko_triggered:
                    p.ko_triggered = True
                    ragdoll.extend(spawn_ragdoll(p))
            round_over_timer += 1
            for piece in ragdoll:
                piece.update()
            if round_over_timer > FPS * 2.5:
                p1_won_round = p2.state == "ko"
                winner_fighter = p1 if p1_won_round else p2
                if p1_won_round:
                    p1_rounds += 1
                else:
                    p2_rounds += 1
                round_over_timer = 0
                ragdoll.clear()
                match_over = max(p1_rounds, p2_rounds) >= ROUNDS_TO_WIN
                if match_over:
                    winner_color = P1_COLOR if p1_won_round else P2_COLOR
                    show_victory_screen(screen, fonts, stage_bg, winner_fighter, winner_color)
                    slug1 = character_select(screen, fonts, "PLAYER 1", P1_COLOR)
                    slug2 = character_select(screen, fonts, "PLAYER 2", P2_COLOR)
                    char1, char2 = Character(slug1), Character(slug2)
                    p1_rounds = p2_rounds = 0
                    round_number = 0  # about to become 1 below
                round_number += 1
                p1, p2 = new_round()
                play_round_intro(screen, fonts, stage_bg, p1, p2, round_number)

        # --- draw ---
        if shake_timer > 0:
            shake_timer -= 1
            shake_off = (random.randint(-5, 5), random.randint(-3, 3))
        else:
            shake_off = (0, 0)

        screen.blit(stage_bg, shake_off)
        pygame.draw.line(screen, (60, 55, 70), (shake_off[0], GROUND_SCREEN_Y + shake_off[1]),
                          (SCREEN_W + shake_off[0], GROUND_SCREEN_Y + shake_off[1]), 3)

        for p in (p1, p2):
            if p.ko_triggered:
                continue  # replaced by scattered ragdoll pieces below
            frames = p.current_frames()
            idx = min(int(p.anim_timer), len(frames) - 1) if frames else 0
            p.anim_timer += 0.15 * len(frames) if frames else 0
            if frames and p.anim_timer >= len(frames):
                p.anim_timer = 0
            img = p.scale_for(frames[idx]) if frames else None
            if img:
                if p.facing < 0:
                    img = pygame.transform.flip(img, True, False)
                if p.hitflash_timer > 0:
                    img = img.copy()
                    # RGB_ADD (not RGBA_ADD) so alpha is left alone - adding
                    # to alpha too would turn transparent background pixels
                    # solid white instead of just brightening the sprite.
                    img.fill((255, 255, 255), special_flags=pygame.BLEND_RGB_ADD)
                sx, sy = world_to_screen(p.x, p.y)
                rect = img.get_rect(midbottom=(sx, GROUND_SCREEN_Y))
                rect.y -= int(p.y * PPU)
                screen.blit(img, rect.move(shake_off))

        for piece in ragdoll:
            piece.draw(screen)
        for proj in projectiles:
            proj.draw(screen)

        p1_portrait_box = pygame.Rect(20, 16, 56, 56)
        p2_portrait_box = pygame.Rect(SCREEN_W - 76, 16, 56, 56)
        draw_portrait(screen, p1.char.portrait, p1_portrait_box, P1_COLOR)
        draw_portrait(screen, p2.char.portrait, p2_portrait_box, P2_COLOR)

        draw_health_bar(screen, 90, 22, 440, 26, p1.health / MAX_HEALTH, P1_COLOR)
        draw_health_bar(screen, SCREEN_W - 530, 22, 440, 26, p2.health / MAX_HEALTH, P2_COLOR)
        screen.blit(fonts["body_sm"].render(p1.char.name, True, TEXT), (90, 52))
        p2_name = fonts["body_sm"].render(p2.char.name, True, TEXT)
        screen.blit(p2_name, (SCREEN_W - 90 - p2_name.get_width(), 52))

        # which special move each button-press will actually fire next -
        # the 4-button+cycling-special scheme is unreadable without this
        p1_special = fonts["mono_sm"].render(f"special → {p1.next_special_name}", True, ACCENT)
        screen.blit(p1_special, (90, 76))
        p2_special = fonts["mono_sm"].render(f"{p2.next_special_name} ← special", True, ACCENT)
        screen.blit(p2_special, (SCREEN_W - 90 - p2_special.get_width(), 76))

        rounds_label = fonts["display_sm"].render(f"{p1_rounds} – {p2_rounds}", True, TEXT)
        screen.blit(rounds_label, rounds_label.get_rect(midtop=(SCREEN_W / 2, 24)))

        pygame.display.flip()
        clock.tick(FPS)

    pygame.quit()


if __name__ == "__main__":
    main()
