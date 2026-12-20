"""AI Combat: a platform fighter (Smash / Brawlhalla style) for the characters sprite_forge makes. Damage is a percent, not a health bar:
the more a fighter has taken, the further a hit throws them, and a fighter thrown past the edge of the screen loses a life (and blows apart
into the parts of its ragdoll). Three lives each.

A new fighter is made from the select screen: the player types who it is (any language), forge.py runs the whole pipeline on this
machine (the progress, the meme of the character while it works) and the new fighter is added to the roster.

    python game.py

Controls (a gamepad works too: stick or d-pad, A jump, X attack, B special, LB/RB shield, Y ultimate)
    player 1:  A D move, W jump (and "up"), S down / fast fall / drop through, F attack, G special, H shield, R ultimate
    player 2:  arrows,   K attack, L special, J shield, I ultimate (or the numpad: 1 2 3 0)
    attack/special + a direction: a different move (up, down, forward); Esc: pause
"""
import json
import math
import os
import random
import re
import subprocess
import sys
import time
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")

import pygame  # noqa: E402

import sfx  # noqa: E402
from character_loader import CHARACTERS_DIR, Character, Frame, display_name, list_available, preview  # noqa: E402

W, H = 1280, 720
FPS = 60
ROOT = HERE.parent
FORGE_PYTHON = Path(os.environ.get("SPRITE_PYTHON") or next(   # the pipeline's environment (torch, ComfyUI): comfy.ZENV_PYTHON
    (p for p in (ROOT / "zenv/Scripts/python.exe", ROOT / "ComfyUI_windows_portable/python_embeded/python.exe") if p.exists()),
    ROOT / "zenv/Scripts/python.exe"))
ARENAS = HERE / "arenas"
STOCKS = 3
NEW_PICK = "+gen:"   # a pick of a fighter yet to be made: its description follows
# the pipeline runs without a window and below normal priority: the game and the desktop stay responsive while a fighter is drawn
BACKGROUND = getattr(subprocess, "CREATE_NO_WINDOW", 0) | getattr(subprocess, "BELOW_NORMAL_PRIORITY_CLASS", 0)

# colours of the interface
BG = (12, 14, 24)
PANEL = (20, 24, 39)
PANEL_2 = (34, 41, 60)
ACCENT = (255, 220, 92)
TEXT = (247, 246, 239)
DIM = (168, 179, 200)
GOOD = (95, 213, 118)
BAD = (255, 90, 90)
PLAYER_COLORS = [(255, 106, 137), (87, 224, 242)]

# ------------------------------------------------------------------------------------------------- the stage
STAGE = pygame.Rect(230, 540, 820, 70)            # the main stage: its top is the floor
PLATFORMS = [pygame.Rect(330, 405, 220, 12), pygame.Rect(730, 405, 220, 12), pygame.Rect(530, 280, 220, 12)]   # soft: jump through from below
BLAST = pygame.Rect(-240, -360, W + 480, H + 560)   # past this rectangle a fighter is knocked out
RESPAWN = (W // 2, 140)

# ------------------------------------------------------------------------------------------------- physics (per frame at 60 fps)
GRAVITY = 0.62
MAX_FALL = 11.0
FAST_FALL = 16.0
RUN = 5.6
AIR_SPEED = 5.0
AIR_ACCEL = 0.5
JUMP = -13.8
AIR_JUMP = -12.6
TUMBLE_SPEED = 12.5        # a launch at least this fast tumbles (the hit frame spins) instead of the hit pose
LAUNCH_DRAG = 0.965        # a launched fighter slows down by this factor per frame (horizontally)
SHIELD_MAX = 60.0


@dataclass(frozen=True)
class Move:
    anim: str          # the animation of the package it shows
    length: int        # frames
    active: tuple      # the part of the move that hits (fractions of its length)
    damage: float
    base: float        # launch speed at 0 %
    growth: float      # launch speed added per percent of the one hit
    angle: float       # degrees: 0 forward, 90 up, -90 down
    reach: str         # which part of the figure's box hits: front, front_low, front_high, up, down, body, wave
    sound: str = "jab"


MOVES = {
    "jab": Move("jab", 18, (0.3, 0.6), 4, 3.0, 0.035, 30, "front", "jab"),
    "forward": Move("hook", 26, (0.35, 0.6), 9, 4.6, 0.095, 36, "front", "hook"),
    "down": Move("low_kick", 24, (0.35, 0.6), 8, 4.0, 0.08, 20, "front_low", "low_kick"),
    "up": Move("high_kick", 30, (0.35, 0.6), 11, 5.0, 0.11, 72, "front_high", "high_kick"),
    "air": Move("air_forward", 26, (0.25, 0.65), 9, 4.4, 0.095, 40, "front", "hook"),
    "air_up": Move("air_up", 24, (0.25, 0.6), 8, 4.6, 0.095, 86, "up", "high_kick"),
    "air_down": Move("air_down", 30, (0.3, 0.6), 11, 4.0, 0.09, -70, "down", "low_kick"),
    "side_special": Move("side", 32, (0.2, 0.8), 11, 5.2, 0.10, 30, "front", "special"),
    "up_special": Move("up", 34, (0.1, 0.6), 8, 5.0, 0.08, 80, "body", "special"),
    "down_special": Move("down", 40, (0.0, 0.0), 12, 5.6, 0.105, 55, "wave", "special"),
    "neutral_special": Move("neutral", 34, (0.0, 0.0), 0, 0, 0, 0, "body", "special"),
}
PROJECTILE = Move("particle", 0, (0, 1), 7, 3.6, 0.055, 25, "body", "special")
ULTIMATE = Move("ultimate", 0, (0, 1), 25, 7.5, 0.13, 42, "body", "special")
WAVE = Move("wave", 0, (0, 1), 12, 5.6, 0.105, 55, "body", "special")

_SOUNDS: dict[str, pygame.mixer.Sound] = {}


def play(path: Path | None, volume: float = 0.7) -> None:
    if not path or not pygame.mixer.get_init() or not path.exists():
        return
    key = str(path)
    if key not in _SOUNDS:
        try:
            _SOUNDS[key] = pygame.mixer.Sound(key)
        except pygame.error:
            return
    _SOUNDS[key].set_volume(volume)
    _SOUNDS[key].play()


def play_voice(sound, volume: float = 1.0) -> None:
    if sound is None:
        return
    channel = sound.play()
    if channel:
        channel.set_volume(volume)


# ------------------------------------------------------------------------------------------------- input
class Pad:
    """What a player (or the computer) asks for in one frame."""

    def __init__(self):
        self.x = 0          # -1, 0, 1
        self.y = 0          # -1 up, 1 down
        self.jump = False   # pressed this frame
        self.attack = False
        self.special = False
        self.shield = False  # held
        self.ult = False
        self.down_tap = False


KEYS = [
    dict(left=[pygame.K_a], right=[pygame.K_d], up=[pygame.K_w], down=[pygame.K_s], attack=[pygame.K_f], special=[pygame.K_g],
         shield=[pygame.K_h], ult=[pygame.K_r]),
    dict(left=[pygame.K_LEFT], right=[pygame.K_RIGHT], up=[pygame.K_UP], down=[pygame.K_DOWN], attack=[pygame.K_k, pygame.K_KP1],
         special=[pygame.K_l, pygame.K_KP2], shield=[pygame.K_j, pygame.K_KP3], ult=[pygame.K_i, pygame.K_KP0]),
]
GAMEPAD_BUTTONS = {"jump_button": (0,), "special": (1,), "attack": (2,), "ult": (3,), "shield": (4, 5)}
GAMEPAD_NAMES = {0: "A", 1: "B", 2: "X", 3: "Y", 4: "LB", 5: "RB"}
CONTROL_ROWS = [
    ("Движение", ("left", "right"), "Стик / крестовина"),
    ("Прыжок", ("up",), "A / вверх"),
    ("Быстрое падение / спуск", ("down",), "Вниз"),
    ("Удар", ("attack",), ""),
    ("Спецприём", ("special",), ""),
    ("Щит", ("shield",), ""),
    ("Ульта при полном заряде", ("ult",), ""),
]


def key_hint(player: int, *actions: str) -> str:
    names = {pygame.K_LEFT: "←", pygame.K_RIGHT: "→", pygame.K_UP: "↑", pygame.K_DOWN: "↓"}
    return " ".join(" / ".join(names.get(code, pygame.key.name(code).upper())
                               for code in KEYS[player][action]) for action in actions)


def fight_hints(player: int) -> str:
    keys = [pygame.key.name(KEYS[player][action][0]).upper() for action in ("attack", "special", "shield", "ult")]
    move = "WASD" if player == 0 else "↑ ← ↓ →"
    return f"{move}  Ходьба   {keys[0]}  Удар   {keys[1]}  Спец   {keys[2]}  Щит   {keys[3]}  Ульта"


class HumanInput:
    def __init__(self, keys: dict, joystick=None):
        self.keys = keys
        self.joy = joystick
        self.prev = {}

    def read(self, pressed_keys, events) -> Pad:
        held = {k: any(pressed_keys[c] for c in codes) for k, codes in self.keys.items()}
        if self.joy is not None:
            try:
                ax, ay = self.joy.get_axis(0), self.joy.get_axis(1)
                hat = self.joy.get_hat(0) if self.joy.get_numhats() else (0, 0)
                held["left"] |= ax < -0.5 or hat[0] < 0
                held["right"] |= ax > 0.5 or hat[0] > 0
                held["up"] |= ay < -0.6 or hat[1] > 0
                held["down"] |= ay > 0.6 or hat[1] < 0
                for action, buttons in GAMEPAD_BUTTONS.items():
                    held[action] = held.get(action, False) or any(
                        i < self.joy.get_numbuttons() and self.joy.get_button(i) for i in buttons)
            except pygame.error:
                pass
        edge = lambda k: held.get(k, False) and not self.prev.get(k, False)   # noqa: E731
        pad = Pad()
        pad.x = int(held["right"]) - int(held["left"])
        pad.y = int(held["down"]) - int(held["up"])
        pad.jump = edge("up") or edge("jump_button")
        pad.attack, pad.special, pad.ult = edge("attack"), edge("special"), edge("ult")
        pad.shield = held["shield"]
        pad.down_tap = edge("down")
        self.prev = held
        return pad


class ComputerInput:
    """A simple opponent: walks up, hits with the move that fits where the other one is, shields some hits, comes back to the stage."""

    def __init__(self, level: float = 0.6):
        self.level = level
        self.plan = Pad()
        self.wait = 0
        self.shield_for = 0

    def read(self, me: "Fighter", other: "Fighter", projectiles: list) -> Pad:
        pad = Pad()
        dx, dy = other.x - me.x, other.y - me.y
        off_stage = me.x < STAGE.left - 5 or me.x > STAGE.right + 5
        if off_stage and me.y > STAGE.top - 260:   # get back
            pad.x = 1 if me.x < STAGE.centerx else -1
            if me.vy > 0 and me.jumps > 0 and random.random() < 0.25:
                pad.jump = True
            elif me.vy > 0 and me.jumps == 0 and not me.up_used and me.y > STAGE.top - 60:
                pad.special, pad.y = True, -1
            return pad
        if self.shield_for > 0:
            self.shield_for -= 1
            pad.shield = True
            return pad
        threat = other.move and other.move_active() and abs(dx) < 140 and abs(dy) < 120
        if threat and me.on_ground and random.random() < 0.06 * self.level:
            self.shield_for = random.randint(12, 26)
            pad.shield = True
            return pad
        self.wait -= 1
        if self.wait > 0:
            pad.x, pad.y = self.plan.x, self.plan.y
            return pad
        self.wait = random.randint(4, 14) if random.random() < self.level else random.randint(14, 30)
        if other.state == "ko":
            pad.x = 1 if STAGE.centerx > me.x else -1
            self.plan = pad
            return pad
        near = abs(dx) < 105 and abs(dy) < 90
        if near:
            pad.x = 1 if dx > 0 else -1
            pad.attack = True
            r = random.random()
            if dy < -60:
                pad.y = -1
            elif not me.on_ground and dy > 50:
                pad.y = 1
            elif r < 0.3:
                pad.y = 1
            elif r < 0.45:
                pad.y = -1
            elif r < 0.6:
                pad.x = 0
            if random.random() < 0.15:
                pad.attack, pad.special = False, True
        else:
            pad.x = 1 if dx > 0 else -1
            if abs(dx) > 320 and abs(dy) < 80 and random.random() < 0.18 and not any(p.owner is me for p in projectiles):
                pad.x, pad.special = 0, True
                me.facing = 1 if dx > 0 else -1
            elif dy < -90 and abs(dx) < 260 and random.random() < 0.4:
                pad.jump = True
            elif abs(dx) > 180 and abs(dx) < 330 and random.random() < 0.08:
                pad.special = True
        if me.meter >= 100 and random.random() < 0.08:
            pad.ult = True
        self.plan = Pad()
        self.plan.x = pad.x
        return pad


# ------------------------------------------------------------------------------------------------- effects
class Spark:
    def __init__(self, x, y, color, size=1.0):
        self.x, self.y, self.color, self.size, self.t = x, y, color, size, 0
        self.rays = [(random.uniform(0, math.tau), random.uniform(0.6, 1.0)) for _ in range(7)]

    def update(self) -> bool:
        self.t += 1
        return self.t < 14

    def draw(self, s: pygame.Surface, shake):
        k = self.t / 14
        r = int((12 + 46 * k) * self.size)
        x, y = self.x + shake[0], self.y + shake[1]
        pygame.draw.circle(s, (255, 255, 255), (int(x), int(y)), max(1, int(r * 0.45 * (1 - k))))
        pygame.draw.circle(s, self.color, (int(x), int(y)), r, max(1, int(5 * (1 - k))))
        for a, l in self.rays:
            x2, y2 = x + math.cos(a) * r * 1.4 * l, y + math.sin(a) * r * 1.4 * l
            pygame.draw.line(s, (255, 240, 200), (x + math.cos(a) * r * 0.5, y + math.sin(a) * r * 0.5), (x2, y2), 3)


class Dust:
    def __init__(self, x, y, wide=1.0):
        self.x, self.y, self.wide, self.t = x, y, wide, 0

    def update(self) -> bool:
        self.t += 1
        return self.t < 20

    def draw(self, s, shake):
        k = self.t / 20
        w = int(40 + 120 * k * self.wide)
        surf = pygame.Surface((w * 2, 30), pygame.SRCALPHA)
        pygame.draw.ellipse(surf, (230, 220, 200, int(150 * (1 - k))), (0, 0, w * 2, 30), 0)
        s.blit(surf, (self.x - w + shake[0], self.y - 18 + shake[1]))


class Piece:
    """A part of a knocked-out fighter's ragdoll flying away."""

    def __init__(self, image, x, y, vx, vy):
        self.image, self.x, self.y, self.vx, self.vy = image, x, y, vx, vy
        self.angle, self.spin, self.t = 0.0, random.uniform(-18, 18), 0

    def update(self) -> bool:
        self.t += 1
        self.vy += 0.45
        self.x += self.vx
        self.y += self.vy
        self.angle += self.spin
        return self.t < 150 and self.y < H + 200

    def draw(self, s, shake):
        im = pygame.transform.rotate(self.image, self.angle)
        if self.t > 110:
            im.set_alpha(int(255 * (150 - self.t) / 40))
        s.blit(im, im.get_rect(center=(self.x + shake[0], self.y + shake[1])))


class Blast:
    """The flash where a fighter left the screen."""

    def __init__(self, x, y, angle, color):
        self.x, self.y, self.angle, self.color, self.t = x, y, angle, color, 0

    def update(self) -> bool:
        self.t += 1
        return self.t < 40

    def draw(self, s, shake):
        k = self.t / 40
        length, width = 900 * (0.4 + k), int(90 * (1 - k)) + 2
        dx, dy = math.cos(self.angle), math.sin(self.angle)
        pts = [(self.x - dx * length, self.y - dy * length), (self.x, self.y)]
        pygame.draw.line(s, self.color, *pts, width)
        pygame.draw.line(s, (255, 255, 255), *pts, max(1, width // 3))


class Projectile:
    def __init__(self, owner: "Fighter", image: pygame.Surface | None, x, y, facing):
        self.owner, self.x, self.y, self.facing, self.t = owner, x, y, facing, 0
        if image is None:
            image = pygame.Surface((40, 40), pygame.SRCALPHA)
            pygame.draw.circle(image, owner.char.color, (20, 20), 18)
        k = 72 / max(image.get_width(), image.get_height())
        image = pygame.transform.smoothscale(image, (max(1, int(image.get_width() * k)), max(1, int(image.get_height() * k))))
        self.image = image if facing > 0 else pygame.transform.flip(image, True, False)
        self.vx = 9.5 * facing

    def rect(self) -> pygame.Rect:
        r = self.image.get_rect(center=(self.x, self.y))
        return r.inflate(-r.w * 0.3, -r.h * 0.3)

    def update(self) -> bool:
        self.t += 1
        self.x += self.vx
        return self.t < 80 and -100 < self.x < W + 100

    def draw(self, s, shake):
        wob = math.sin(self.t * 0.6) * 4
        s.blit(self.image, self.image.get_rect(center=(self.x + shake[0], self.y + wob + shake[1])))


# ------------------------------------------------------------------------------------------------- the fighter
class Fighter:
    def __init__(self, char: Character, index: int, x: float, facing: int):
        self.char, self.index = char, index
        self.color = PLAYER_COLORS[index]
        self.stocks = STOCKS
        self.facing = facing
        self.spawn(x, STAGE.top, invincible=0)

    def spawn(self, x, y, invincible=120):
        self.x, self.y, self.vx, self.vy = float(x), float(y), 0.0, 0.0
        self.percent = 0.0
        self.meter = getattr(self, "meter", 0.0)
        self.state, self.t = "idle", 0
        self.move: Move | None = None
        self.move_name = ""
        self.hit_done = False
        self.on_ground = y >= STAGE.top - 0.5
        self.jumps = 1
        self.up_used = self.side_used = False
        self.fast = False
        self.drop_through = 0
        self.shield_hp = SHIELD_MAX
        self.invincible = invincible
        self.hitstun = 0
        self.tumble = False
        self.freeze = 0
        self.spin = 0.0
        self.platform_hold = invincible > 0 and y < STAGE.top - 1   # the respawn halo holds them until they move

    # ---------------------------------------------------------------- what is drawn
    def frame(self) -> Frame:
        c = self.char
        if self.move and self.move_name.endswith("special") and c.special_frames.get(self.move.anim):
            return c.special_frames[self.move.anim]   # a special shows its own picture
        if self.move:
            return self._pick(self.move.anim, self.t / max(1, self.move.length))
        if self.state == "hit":
            frames = c.frames["hit"]
            return frames[-1] if self.tumble else frames[min(len(frames) - 1, self.t * len(frames) // 16)]
        if self.state == "stunned":
            return c.frames["hit"][0]
        name = {"idle": "idle", "run": "run", "crouch": "crouch", "shield": "block", "land": "land", "helpless": "fall"}.get(self.state)
        if name is None:
            name = "jump" if self.vy < 0 else "fall"
        frames = c.frames[name]
        if name == "land":
            return frames[min(len(frames) - 1, self.t * len(frames) // 10)]
        return frames[int(self.t * c.fps[name] / FPS) % len(frames)]

    def _pick(self, anim: str, progress: float) -> Frame:
        frames = self.char.frames.get(anim) or self.char.frames["idle"]
        return frames[min(len(frames) - 1, int(progress * len(frames)))]

    def world_box(self, box, frame: Frame) -> pygame.Rect:
        x0, y0, x1, y1 = box
        fx, fy = frame.foot
        if self.facing > 0:
            left = self.x + (x0 - fx)
        else:
            left = self.x - (x1 - fx)
        return pygame.Rect(int(left), int(self.y + (y0 - fy)), max(1, int(x1 - x0)), max(1, int(y1 - y0)))

    def hurtbox(self) -> pygame.Rect:
        f = self.frame()
        r = self.world_box(f.box, f)
        return r.inflate(-r.w * 0.2, -r.h * 0.1)

    def hitbox(self) -> pygame.Rect | None:
        if not self.move or not self.move_active() or self.hit_done:
            return None
        f = self.frame()
        x0, y0, x1, y1 = f.box
        w, h = x1 - x0, y1 - y0
        cx = f.foot[0]
        reach = self.move.reach
        if reach.startswith("front"):
            a = max(x0, cx + 0.1 * w)
            if x1 - a < 26:
                a = x1 - 26
            top, bottom = {"front": (y0, y0 + 0.8 * h), "front_low": (y0 + 0.45 * h, y1 + 4), "front_high": (y0 - 8, y0 + 0.65 * h)}[reach]
            box = (a, top, x1 + 10, bottom)
        elif reach == "up":
            box = (x0 - 6, y0 - 12, x1 + 6, y0 + 0.5 * h)
        elif reach == "down":
            box = (x0 - 6, y0 + 0.5 * h, x1 + 6, y1 + 14)
        else:
            box = (x0 - 4, y0 - 4, x1 + 4, y1 + 4)
        return self.world_box(box, f)

    def move_active(self) -> bool:
        if not self.move:
            return False
        a, b = self.move.active
        return a * self.move.length <= self.t <= b * self.move.length and b > 0

    def actionable(self) -> bool:
        return self.state in ("idle", "run", "crouch", "air", "land") and not self.move and self.hitstun <= 0

    # ---------------------------------------------------------------- one frame
    def start(self, name: str, game: "Fight"):
        self.move, self.move_name, self.t, self.hit_done = MOVES[name], name, 0, False
        if name.endswith("special"):
            slot = MOVES[name].anim
            play_voice(self.char.voices.get(slot), 0.9)
            if name == "side_special":
                self.side_used = True
            if name == "up_special":
                self.up_used = True
                self.vy = -15.5
                self.on_ground = False
            if name == "down_special" and not self.on_ground:
                self.vy = 3

    def update(self, pad: Pad, game: "Fight"):
        if self.state == "ko":
            self.t += 1
            if self.t > 80 and self.stocks > 0:
                self.spawn(*RESPAWN)
            return
        if self.freeze > 0:
            self.freeze -= 1
            return
        self.t += 1
        self.invincible = max(0, self.invincible - 1)
        self.drop_through = max(0, self.drop_through - 1)
        if self.state != "shield":
            self.shield_hp = min(SHIELD_MAX, self.shield_hp + 0.18)

        if self.platform_hold:   # waiting on the respawn halo
            if pad.x or pad.jump or pad.y > 0 or self.invincible <= 0:
                self.platform_hold = False
                self.state, self.t = "air", 0
            else:
                self.state = "idle"
                return

        if pad.ult and self.meter >= 100 and (self.actionable() or self.state == "shield"):
            game.ultimate(self)
            return

        if self.hitstun > 0:
            self.hitstun -= 1
            self.vx *= LAUNCH_DRAG
            if self.tumble:
                self.spin += 18 * (1 if self.vx >= 0 else -1)
            if self.hitstun == 0:
                self.state, self.t, self.tumble = ("air" if not self.on_ground else "idle"), 0, False
        elif self.state == "stunned":
            self.vx *= 0.8
            if self.t > 150:
                self.state, self.t = "idle", 0
        elif self.move:
            self._update_move(pad, game)
        else:
            self._control(pad, game)
        self._physics(pad, game)

    def _control(self, pad: Pad, game: "Fight"):
        # attacks and specials first
        if pad.special and self.state != "helpless":
            if pad.y < 0 and not self.up_used:
                self.facing = pad.x or self.facing
                return self.start("up_special", game)
            if pad.y > 0:
                return self.start("down_special", game)
            if pad.x and not self.side_used:
                self.facing = pad.x
                return self.start("side_special", game)
            if pad.x == 0 or self.side_used:
                return self.start("neutral_special", game)
        if pad.attack and self.state != "helpless":
            if self.on_ground:
                if pad.y < 0:
                    name = "up"
                elif pad.y > 0:
                    name = "down"
                elif pad.x:
                    self.facing = pad.x
                    name = "forward"
                else:
                    name = "jab"
            else:
                name = "air_up" if pad.y < 0 else "air_down" if pad.y > 0 else "air"
            return self.start(name, game)
        if self.on_ground:
            if pad.shield and self.shield_hp > 0:
                if self.state != "shield":
                    self.state, self.t = "shield", 0
                self.shield_hp -= 0.28
                self.vx *= 0.6
                if self.shield_hp <= 0:
                    self.state, self.t = "stunned", 0
                    play(sfx.move_sfx("special"), 0.9)
                    self.vy = -9
                    self.on_ground = False
                return
            if self.state == "shield":
                self.state, self.t = "idle", 0
            if pad.jump:
                self.vy, self.on_ground, self.state, self.t = JUMP, False, "air", 0
                game.effects.append(Dust(self.x, self.y, 0.5))
                return
            if pad.down_tap and self.standing_on_platform():
                self.drop_through, self.on_ground, self.state = 14, False, "air"
                return
            if self.state == "land" and self.t < 8:
                self.vx *= 0.7
                return
            if pad.y > 0:
                self.state = "crouch" if self.state == "crouch" else self._enter("crouch")
                self.vx *= 0.6
            elif pad.x:
                self.facing = pad.x
                self.vx = pad.x * RUN
                if self.state != "run":
                    self._enter("run")
            else:
                self.vx *= 0.7
                if self.state != "idle":
                    self._enter("idle")
        else:
            if self.state not in ("air", "helpless"):
                self._enter("air")
            if pad.x:
                self.vx = max(-AIR_SPEED, min(AIR_SPEED, self.vx + pad.x * AIR_ACCEL))
            else:
                self.vx *= 0.96
            if pad.jump and self.jumps > 0 and self.state != "helpless":
                self.jumps -= 1
                self.vy, self.fast = AIR_JUMP, False
                if pad.x:
                    self.facing = pad.x
                game.effects.append(Dust(self.x, self.y + 10, 0.3))
            if pad.down_tap and self.vy > -2:
                self.fast = True

    def _enter(self, state: str) -> str:
        self.state, self.t = state, 0
        return state

    def _update_move(self, pad: Pad, game: "Fight"):
        m, name = self.move, self.move_name
        if name == "side_special":
            if 5 <= self.t <= 0.8 * m.length:
                self.vx, self.vy = 12.5 * self.facing, 0
            else:
                self.vx *= 0.8
        elif name == "up_special":
            if pad.x:
                self.vx = max(-3.5, min(3.5, self.vx + pad.x * 0.5))
        elif name == "neutral_special" and self.t == 12:
            r = self.hurtbox()
            game.projectiles.append(Projectile(self, self.char.particle, self.x + self.facing * r.w * 0.6, r.top + r.h * 0.4, self.facing))
            play(sfx.move_sfx("special"), 0.5)
        elif name == "down_special":
            if not self.on_ground:
                self.vy = 17
                self.t = min(self.t, 10)   # keeps the plunge going until the ground
            elif self.t == 14:
                game.wave(self)
        if self.on_ground and name.startswith("air"):   # landing cuts an aerial short
            self.move = None
            self._enter("land")
            return
        if self.t >= m.length:
            self.move = None
            if name == "up_special":
                self._enter("helpless")
            else:
                self._enter("idle" if self.on_ground else "air")

    def standing_on_platform(self) -> bool:
        return any(p.left <= self.x <= p.right and abs(self.y - p.top) < 1 for p in PLATFORMS)

    def _physics(self, pad: Pad, game: "Fight"):
        gravity_off = self.move_name == "side_special" and self.move and 5 <= self.t <= 0.8 * self.move.length
        if not self.on_ground and not gravity_off:
            limit = FAST_FALL if self.fast else MAX_FALL
            self.vy = min(limit if self.hitstun <= 0 else 30, self.vy + GRAVITY * (1.6 if self.fast else 1))
        prev_y = self.y
        self.x += self.vx
        self.y += self.vy
        if self.on_ground:   # walked off the edge
            if not self._support(self.y):
                self.on_ground = False
                if self.state in ("idle", "run", "crouch", "land", "shield"):
                    self._enter("air")
                self.jumps = max(self.jumps, 1)
            return
        if self.vy >= 0:
            floor = self._landing(prev_y)
            if floor is not None:
                self.y, self.on_ground, self.fast = floor, True, False
                bounce = self.hitstun > 0 and self.vy > 9 and self.tumble
                if bounce:   # a hard tumble bounces off the floor
                    self.vy *= -0.45
                    self.on_ground = False
                    game.effects.append(Dust(self.x, self.y, 1.0))
                    return
                self.vy = 0
                self.jumps, self.up_used, self.side_used = 1, False, False
                game.effects.append(Dust(self.x, self.y, 0.6))
                if self.hitstun > 0:
                    self.hitstun, self.tumble = 0, False
                if self.move is None or self.move_name.startswith("air"):
                    self.move = None
                    self._enter("land")
                if self.state == "helpless":
                    self._enter("land")

    def _support(self, y) -> bool:
        if STAGE.left <= self.x <= STAGE.right and abs(y - STAGE.top) < 1:
            return True
        return any(p.left <= self.x <= p.right and abs(y - p.top) < 1 for p in PLATFORMS) and self.drop_through == 0

    def _landing(self, prev_y) -> float | None:
        if STAGE.left <= self.x <= STAGE.right and prev_y <= STAGE.top + 1 <= self.y + 1 and self.y >= STAGE.top:
            return STAGE.top
        if self.drop_through == 0:
            for p in PLATFORMS:
                if p.left <= self.x <= p.right and prev_y <= p.top <= self.y:
                    return p.top
        return None

    def take_hit(self, move: Move, direction: int, game: "Fight", strength: float = 1.0) -> bool:
        """A hit lands on this fighter: the damage, then the launch (the percent after the hit makes it further). False: shielded."""
        if self.invincible > 0 or self.state == "ko":
            return False
        if self.state == "shield" and move is not ULTIMATE:
            self.shield_hp -= move.damage * 1.2
            self.vx = 3.5 * direction
            play(sfx.move_sfx("block"), 0.6)
            if self.shield_hp <= 0:
                self.state, self.t = "stunned", 0
                self.vy, self.on_ground = -9, False
            return False
        self.percent = min(999.0, self.percent + move.damage * strength)
        speed = (move.base + move.growth * self.percent) * strength
        angle = math.radians(move.angle)
        self.vx = math.cos(angle) * speed * direction
        self.vy = -math.sin(angle) * speed
        if self.vy < -1:
            self.on_ground = False
        elif self.on_ground and self.vy >= 0 and speed > 6:   # a spike on the ground pops them up
            self.vy, self.on_ground = -speed * 0.5, False
        self.hitstun = int(speed * 2.3) + 8
        self.tumble = speed >= TUMBLE_SPEED
        self.move, self.move_name, self.state, self.t, self.fast = None, "", "hit", 0, False
        self.freeze = 3 + int(move.damage / 3)
        self.meter = min(100.0, self.meter + move.damage * 0.3)
        return True

    def draw(self, s: pygame.Surface, shake, font):
        if self.state == "ko":
            return
        if self.invincible > 0 and (self.invincible // 4) % 2 == 0 and not self.platform_hold:
            return
        f = self.frame()
        img = f.image(self.facing)
        ox = f.foot[0] if self.facing > 0 else img.get_width() - f.foot[0]
        pos = (self.x - ox + shake[0], self.y - f.foot[1] + shake[1])
        if self.freeze > 0 and self.state == "hit":
            pos = (pos[0] + random.randint(-3, 3), pos[1])
        if self.platform_hold:
            pygame.draw.ellipse(s, (255, 240, 180), (self.x - 60 + shake[0], self.y - 6 + shake[1], 120, 14))
        if self.tumble and self.state == "hit":
            rot = pygame.transform.rotate(img, self.spin)
            body = pygame.Rect(pos, img.get_size())
            s.blit(rot, rot.get_rect(center=body.center))
        else:
            if self.state == "helpless":
                img = img.copy()
                img.fill((120, 120, 140, 255), special_flags=pygame.BLEND_RGBA_MULT)
            s.blit(img, pos)
        if self.state == "shield":
            r = self.hurtbox()
            radius = int(max(r.w, r.h) * 0.62 * (0.45 + 0.55 * self.shield_hp / SHIELD_MAX))
            bubble = pygame.Surface((radius * 2 + 4, radius * 2 + 4), pygame.SRCALPHA)
            pygame.draw.circle(bubble, (*self.color, 90), (radius + 2, radius + 2), radius)
            pygame.draw.circle(bubble, (*self.color, 220), (radius + 2, radius + 2), radius, 3)
            s.blit(bubble, bubble.get_rect(center=(r.centerx + shake[0], r.centery + shake[1])))
        if self.state == "stunned":
            for i in range(3):
                a = self.t * 0.15 + i * math.tau / 3
                r = self.hurtbox()
                pygame.draw.circle(s, ACCENT, (int(r.centerx + math.cos(a) * 30), int(r.top - 10 + math.sin(a) * 8)), 5)
        # the player's marker above the head
        r = self.hurtbox()
        tag = font.render(f"P{self.index + 1}", True, self.color)
        s.blit(tag, tag.get_rect(midbottom=(r.centerx + shake[0], r.top - 8 + shake[1])))


# ------------------------------------------------------------------------------------------------- one fight
class Fight:
    def __init__(self, chars: list[Character], inputs: list, background: pygame.Surface, fonts):
        self.fighters = [Fighter(chars[0], 0, STAGE.left + 200, 1), Fighter(chars[1], 1, STAGE.right - 200, -1)]
        self.inputs = inputs
        self.bg = background
        self.fonts = fonts
        self.effects: list = []
        self.projectiles: list[Projectile] = []
        self.shake_t = 0
        self.shake_power = 0
        self.cinematic = None   # (fighter, frames left) while an ultimate plays
        self.over_t = 0
        self.winner: Fighter | None = None
        self.intro = 150
        self.flash = 0
        self.ko_t = 0
        self.hud_portraits = [fit(char.portrait, 86, 86) for char in chars]

    # ---------------------------------------------------------------- events
    def shake(self, power, frames=12):
        self.shake_power, self.shake_t = max(self.shake_power, int(power)), max(self.shake_t, frames)

    def wave(self, f: Fighter):
        """The shockwave of the down special: both sides of the feet."""
        play(sfx.move_sfx("special"), 0.9)
        self.shake(7, 14)
        self.effects.append(Dust(f.x, f.y, 2.0))
        zone = pygame.Rect(int(f.x - 125), int(f.y - 70), 250, 80)
        for o in self.fighters:
            if o is not f and zone.colliderect(o.hurtbox()):
                self.land_hit(f, o, WAVE, 1 if o.x >= f.x else -1)

    def ultimate(self, f: Fighter):
        f.meter = 0
        self.cinematic = [f, 110]
        play_voice(f.char.voices.get("ultimate"), 1.0)
        sound = f.char.random_sound()
        if sound:
            sound.play(maxtime=3600, fade_ms=200)
        play(sfx.announcer("combo"), 0.6)

    def land_hit(self, attacker: Fighter, victim: Fighter, move: Move, direction: int, strength: float = 1.0):
        if victim.take_hit(move, direction, self, strength):
            attacker.meter = min(100.0, attacker.meter + move.damage * 0.55)
            attacker.freeze = max(attacker.freeze, victim.freeze)
            r = victim.hurtbox()
            self.effects.append(Spark(r.centerx - direction * r.w * 0.2, r.centery - r.h * 0.15, attacker.color, 1.0 + move.damage / 15))
            play(sfx.move_sfx(move.sound), 0.8)
            if math.hypot(victim.vx, victim.vy) > TUMBLE_SPEED:
                self.shake(6 + move.damage / 3, 14)
        else:
            r = victim.hurtbox()
            self.effects.append(Spark(r.centerx, r.centery, (180, 200, 255), 0.6))

    # ---------------------------------------------------------------- frame
    def update(self, keys, events):
        self.ko_t = max(0, self.ko_t - 1)
        if self.intro > 0:
            self.intro -= 1
            if self.intro == 120:
                play(sfx.announcer("ready"), 0.9)
            if self.intro == 30:
                play(sfx.announcer("fight"), 1.0)
            return
        if self.cinematic:
            self.cinematic[1] -= 1
            if self.cinematic[1] == 0:
                f = self.cinematic[0]
                self.cinematic = None
                self.flash = 14
                self.shake(16, 24)
                for o in self.fighters:
                    if o is not f and o.state != "ko":
                        self.land_hit(f, o, ULTIMATE, 1 if o.x >= f.x else -1)
            return
        if self.winner:
            self.over_t += 1
            for e in self.effects[:]:
                if not e.update():
                    self.effects.remove(e)
            return
        a, b = self.fighters
        pads = []
        for i, f in enumerate(self.fighters):
            src = self.inputs[i]
            other = self.fighters[1 - i]
            pads.append(src.read(f, other, self.projectiles) if isinstance(src, ComputerInput) else src.read(keys, events))
        for f, pad in zip(self.fighters, pads):
            f.update(pad, self)
        # hits
        for f in self.fighters:
            box = f.hitbox()
            if box is None:
                continue
            for o in self.fighters:
                if o is not f and o.state != "ko" and box.colliderect(o.hurtbox()):
                    f.hit_done = True
                    self.land_hit(f, o, f.move, f.facing)
        for p in self.projectiles[:]:
            alive = p.update()
            for o in self.fighters:
                if o is not p.owner and o.state != "ko" and p.rect().colliderect(o.hurtbox()):
                    self.land_hit(p.owner, o, PROJECTILE, p.facing)
                    alive = False
                    break
            if not alive:
                self.projectiles.remove(p)
        # turn to face each other when standing
        for f in self.fighters:
            o = self.fighters[1 - f.index]
            if f.state == "idle" and f.on_ground and not f.move and o.state != "ko":
                f.facing = 1 if o.x >= f.x else -1
        # knock-outs
        for f in self.fighters:
            if f.state != "ko" and not BLAST.collidepoint(f.x, f.y - 40):
                self.knock_out(f)
        for e in self.effects[:]:
            if not e.update():
                self.effects.remove(e)
        self.shake_t = max(0, self.shake_t - 1)
        self.flash = max(0, self.flash - 1)

    def knock_out(self, f: Fighter):
        ex, ey = min(max(f.x, 10), W - 10), min(max(f.y - 60, 10), H - 10)
        angle = math.atan2(f.y - 60 - H / 2, f.x - W / 2)
        self.effects.append(Blast(ex, ey, angle, f.char.color))
        for part in f.char.ragdoll:
            speed = random.uniform(8, 17)
            a = angle + math.pi + random.uniform(-0.9, 0.9)
            self.effects.append(Piece(part, ex, ey, math.cos(a) * speed, math.sin(a) * speed - 6))
        play(sfx.move_sfx("special"), 1.0)
        self.shake(14, 26)
        self.flash = 8
        self.ko_t = 55
        f.stocks -= 1
        f.state, f.t, f.move, f.hitstun, f.tumble = "ko", 0, None, 0, False
        f.x, f.y = W / 2, -9999
        if f.stocks <= 0:
            self.winner = self.fighters[1 - f.index]
            play(sfx.announcer("winner"), 1.0)
            play_voice(self.winner.char.voice, 1.0)

    # ---------------------------------------------------------------- picture
    def draw(self, s: pygame.Surface):
        shake = (random.randint(-self.shake_power, self.shake_power), random.randint(-self.shake_power, self.shake_power)) if self.shake_t else (0, 0)
        if not self.shake_t:
            self.shake_power = 0
        s.blit(self.bg, (0, 0))
        if shake != (0, 0):
            s.blit(self.bg, (shake[0] // 2, shake[1] // 2))
        draw_stage(s, shake)
        for f in sorted(self.fighters, key=lambda f: f.move is not None):
            f.draw(s, shake, self.fonts["small_bold"])
        for p in self.projectiles:
            p.draw(s, shake)
        for e in self.effects:
            e.draw(s, shake)
        for f in self.fighters:   # a bubble at the edge for a fighter off the screen
            if f.state != "ko" and not s.get_rect().inflate(-20, -20).collidepoint(f.x, f.y - 70):
                cx, cy = min(max(f.x, 40), W - 40), min(max(f.y - 70, 40), H - 190)
                pygame.draw.circle(s, f.color, (int(cx), int(cy)), 32)
                pygame.draw.circle(s, BG, (int(cx), int(cy)), 28)
                icon = fit(f.char.portrait, 52, 52)
                s.blit(icon, icon.get_rect(center=(cx, cy)))
        self.draw_hud(s)
        if self.cinematic:
            self.draw_cinematic(s)
        if self.flash:
            white = pygame.Surface((W, H))
            white.fill((255, 255, 255))
            white.set_alpha(int(200 * self.flash / 14))
            s.blit(white, (0, 0))
        if self.intro > 0:
            word = "ГОТОВЫ?" if self.intro > 30 else "В БОЙ!"
            self.callout(s, word, ACCENT)
        elif self.ko_t > 0 and not self.cinematic:
            self.callout(s, "НОКАУТ!" if not self.winner else "БОЙ ОКОНЧЕН", ACCENT)

    def callout(self, s, text, color):
        width = self.fonts["huge"].size(text)[0] + 88
        x, y = W // 2 - width // 2, 65
        pygame.draw.polygon(s, BG, [(x + 22, y), (x + width, y), (x + width - 22, y + 84), (x, y + 84)])
        pygame.draw.line(s, color, (x + 4, y + 81), (x + width - 22, y + 81), 3)
        label(s, self.fonts["huge"], text, (W // 2, y + 41), color, center=True)

    def draw_hud(self, s):
        fonts = self.fonts
        for f, icon, x in zip(self.fighters, self.hud_portraits, (24, W - 374)):
            card = pygame.Rect(x, 567, 350, 104)
            panel(s, card, PANEL_2)
            pygame.draw.rect(s, f.color, (card.left + 5, card.top + 13, 4, 78), border_radius=2)
            s.blit(icon, icon.get_rect(center=(card.left + 55, card.top + 48)))
            name = clip(fonts["small_bold"], f.char.name, 176)
            label(s, fonts["small_bold"], name, (card.left + 102, card.top + 11), TEXT)
            tag = "CPU" if isinstance(self.inputs[f.index], ComputerInput) else f"P{f.index + 1}"
            label(s, fonts["small_bold"], tag, (card.right - 52, card.top + 11), f.color)
            heat = min(1.0, f.percent / 150)
            col = (255, int(248 - 140 * heat), int(238 - 114 * heat))
            percent = "—" if f.stocks <= 0 else f"{int(f.percent)}%"
            label(s, fonts["display"], percent, (card.left + 101, card.top + 30), col)
            for i in range(STOCKS):
                center = (card.right - 25 - (STOCKS - 1 - i) * 19, card.top + 49)
                pygame.draw.circle(s, f.color if i < f.stocks else PANEL_2, center, 6)
            full = f.meter >= 100
            bar = pygame.Rect(card.left + 102, card.bottom - 15, card.w - 118, 5)
            pygame.draw.rect(s, PANEL_2, bar, border_radius=3)
            if f.meter > 0:
                pygame.draw.rect(s, ACCENT if full else f.color,
                                 (bar.x, bar.y, max(1, int(bar.w * f.meter / 100)), bar.h), border_radius=3)
            ready = "УЛЬТА ГОТОВА"
            if full and isinstance(self.inputs[f.index], HumanInput):
                ready += f"  ·  {key_hint(f.index, 'ult')}"
            label(s, fonts["mono"], ready if full else f"УЛЬТА  {int(f.meter)}%", (bar.x, bar.y - 20), ACCENT if full else DIM)

        pygame.draw.rect(s, BG, (0, H - 41, W, 41))
        pygame.draw.line(s, PANEL_2, (0, H - 41), (W, H - 41))
        label(s, fonts["small"], fight_hints(0), (24, H - 32), PLAYER_COLORS[0])
        if isinstance(self.inputs[1], HumanInput):
            hint = fight_hints(1)
            label(s, fonts["small"], hint, (W - 24 - fonts["small"].size(hint)[0], H - 32), PLAYER_COLORS[1])
        label(s, fonts["small_bold"], "F1  Управление   ·   Esc  Пауза", (W // 2, H - 21), TEXT, center=True)

    def draw_cinematic(self, s):
        f, left = self.cinematic
        k = 1 - left / 110
        dark = pygame.Surface((W, H), pygame.SRCALPHA)
        dark.fill((0, 0, 0, 170))
        s.blit(dark, (0, 0))
        stripe = pygame.Rect(0, H // 2 - 170, W, 340)
        pygame.draw.rect(s, f.char.color, stripe)
        pygame.draw.rect(s, f.color, stripe.inflate(0, 16), 6)
        art = f.char.ultimate_art or f.char.portrait
        art = fit(art, 620, 520)
        if f.facing < 0:
            art = pygame.transform.flip(art, True, False)
        slide = min(1.0, k * 4)   # the picture slides in from the player's side
        x = (W * 0.3 if f.index == 0 else W * 0.7) + (1 - slide) * (-900 if f.index == 0 else 900)
        s.blit(art, art.get_rect(center=(x, H // 2 + 20)))
        name = f.char.ultimate.get("name") or "УЛЬТИМЕЙТ"
        tx = W * 0.72 if f.index == 0 else W * 0.28
        label(s, self.fonts["huge"], name.upper()[:24], (tx, H // 2 - 30), TEXT, center=True, shadow=True)
        label(s, self.fonts["display"], f.char.name, (tx, H // 2 + 40), ACCENT, center=True, shadow=True)


def draw_stage(s, shake):
    top = STAGE.move(shake[0], shake[1])
    pygame.draw.polygon(s, BG, [(top.left, top.top), (top.right, top.top),
                                (top.right - 66, top.top + 115), (top.left + 66, top.top + 115)])
    pygame.draw.polygon(s, PANEL_2, [(top.left, top.top), (top.right, top.top),
                                     (top.right - 26, top.top + 32), (top.left + 26, top.top + 32)])
    pygame.draw.line(s, TEXT, top.topleft, top.topright, 4)
    for i, color in enumerate(PLAYER_COLORS):
        x = top.left + 29 if i == 0 else top.right - 98
        pygame.draw.line(s, color, (x, top.top + 13), (x + 69, top.top + 13), 4)
    for x in range(top.centerx - 24, top.centerx + 25, 16):
        pygame.draw.line(s, ACCENT, (x, top.top + 24), (x + 8, top.top + 12), 3)
    for p in PLATFORMS:
        r = p.move(shake[0], shake[1])
        pygame.draw.rect(s, BG, r, border_radius=4)
        pygame.draw.line(s, (157, 212, 229), (r.left + 4, r.top + 1), (r.right - 4, r.top + 1), 2)


# ------------------------------------------------------------------------------------------------- drawing helpers
def make_fonts() -> dict:
    available = pygame.font.get_fonts()

    def pick(names, size, bold=False):
        for n in names:
            if n in available:
                return pygame.font.SysFont(n, size, bold=bold)
        return pygame.font.Font(None, int(size * 1.3))

    display = ["impact", "bahnschrift", "arialblack", "arial"]
    body = ["segoeui", "arial", "verdana", "dejavusans"]
    return {"huge": pick(display, 64), "display": pick(display, 34), "title": pick(display, 92), "body": pick(body, 24),
            "small": pick(body, 18), "small_bold": pick(body, 18, True), "mono": pick(["consolas", "couriernew"], 16)}


def clip(font, text: str, width: int) -> str:
    """The text cut to `width` pixels with an ellipsis."""
    text = str(text)
    if font.size(text)[0] <= width:
        return text
    while text and font.size(text + "…")[0] > width:
        text = text[:-1]
    return text.rstrip() + "…"


def label(s, font, text, pos, color=TEXT, center=False, shadow=False):
    img = font.render(str(text), True, color)
    rect = img.get_rect(center=pos) if center else img.get_rect(topleft=pos)
    if shadow:
        sh = font.render(str(text), True, (0, 0, 0))
        s.blit(sh, rect.move(3, 3))
    s.blit(img, rect)
    return rect


def panel(s, rect, edge=None, fill=PANEL):
    pygame.draw.rect(s, fill, rect, border_radius=12)
    if edge:
        pygame.draw.rect(s, edge, rect, 3, border_radius=12)


def button(s, fonts, rect, text, active=False, accent=ACCENT, shortcut=""):
    hovered = rect.collidepoint(pygame.mouse.get_pos())
    pygame.draw.rect(s, accent if active else PANEL_2 if hovered else PANEL, rect, border_radius=8)
    if not active:
        pygame.draw.rect(s, accent if hovered else PANEL_2, rect, 1, border_radius=8)
    ink = BG if active else TEXT
    label(s, fonts["body"], text, (rect.left + 18, rect.centery - fonts["body"].get_height() // 2), ink)
    if shortcut:
        font = fonts["small_bold"]
        label(s, font, shortcut, (rect.right - font.size(shortcut)[0] - 16, rect.centery - font.get_height() // 2),
              ink if active else DIM)


def keycap(s, fonts, text, center, color=DIM):
    font = fonts["small_bold"]
    rect = pygame.Rect(0, 0, font.size(text)[0] + 16, 29)
    rect.center = center
    pygame.draw.rect(s, PANEL_2, rect, border_radius=5)
    pygame.draw.rect(s, color, rect, 1, border_radius=5)
    label(s, font, text, rect.center, color, center=True)


def scrim(s, alpha=184):
    shade = pygame.Surface(s.get_size(), pygame.SRCALPHA)
    shade.fill((*BG, alpha))
    s.blit(shade, (0, 0))


@lru_cache(maxsize=1)
def arcade_background() -> pygame.Surface:
    surf = pygame.Surface((W, H))
    for y in range(H):
        blend = y / H
        pygame.draw.line(surf, (12 + int(15 * blend), 15 + int(7 * blend), 26 + int(18 * blend)), (0, y), (W, y))
    for x in range(-H, W, 42):
        pygame.draw.aaline(surf, (38, 42, 63), (x, H), (x + H, 0))
    return surf


def footer(s, fonts, text):
    pygame.draw.rect(s, BG, (0, H - 50, W, 50))
    pygame.draw.line(s, PANEL_2, (32, H - 50), (W - 32, H - 50))
    label(s, fonts["small"], text, (36, H - 35), DIM)


def fit(img: pygame.Surface, w: int, h: int) -> pygame.Surface:
    k = min(w / img.get_width(), h / img.get_height())
    return pygame.transform.smoothscale(img, (max(1, int(img.get_width() * k)), max(1, int(img.get_height() * k))))


def cover(img: pygame.Surface, w: int, h: int) -> pygame.Surface:
    k = max(w / img.get_width(), h / img.get_height())
    big = pygame.transform.smoothscale(img, (int(img.get_width() * k) + 1, int(img.get_height() * k) + 1))
    return big.subsurface(((big.get_width() - w) // 2, (big.get_height() - h) // 2, w, h)).copy()


def wrap(font, text: str, width: int) -> list[str]:
    lines, line = [], ""
    for word in text.split():
        trial = f"{line} {word}".strip()
        if font.size(trial)[0] > width and line:
            lines.append(line)
            line = word
        else:
            line = trial
    return lines + ([line] if line else [])


def plain_background() -> pygame.Surface:
    surf = pygame.Surface((W, H))
    for y in range(H):
        k = y / H
        pygame.draw.line(surf, (int(18 + 30 * k), int(16 + 18 * k), int(34 + 20 * k)), (0, y), (W, y))
    return surf


class App:
    def __init__(self):
        pygame.mixer.pre_init(44100, -16, 2, 512)
        pygame.init()
        pygame.display.set_caption("AI Combat")
        self.screen = pygame.display.set_mode((W, H), pygame.SCALED | pygame.RESIZABLE)
        self.clock = pygame.time.Clock()
        self.fonts = make_fonts()
        pygame.joystick.init()
        self.joysticks = [pygame.joystick.Joystick(i) for i in range(pygame.joystick.get_count())]
        self._previews: dict[str, tuple] = {}

    def preview(self, slug: str) -> tuple:
        if slug not in self._previews:
            self._previews[slug] = preview(slug)
        return self._previews[slug]

    # ---------------------------------------------------------------- loop helpers
    def events(self) -> list:
        evs = pygame.event.get()
        for e in evs:
            if e.type == pygame.QUIT:
                pygame.quit()
                sys.exit()
            if e.type in (pygame.JOYDEVICEADDED, pygame.JOYDEVICEREMOVED):
                self.joysticks = [pygame.joystick.Joystick(i) for i in range(pygame.joystick.get_count())]
        return evs

    @staticmethod
    def nav(events, buttons=()) -> list[str | int]:
        """Menu keys of both players and the gamepads: up, down, left, right, ok, back."""
        out = []
        for e in events:
            if e.type == pygame.KEYDOWN:
                k = e.key
                if k in (pygame.K_UP, pygame.K_w):
                    out.append("up")
                elif k in (pygame.K_DOWN, pygame.K_s):
                    out.append("down")
                elif k in (pygame.K_LEFT, pygame.K_a):
                    out.append("left")
                elif k in (pygame.K_RIGHT, pygame.K_d):
                    out.append("right")
                elif k in (pygame.K_RETURN, pygame.K_KP_ENTER, pygame.K_SPACE, pygame.K_f, pygame.K_k):
                    out.append("ok")
                elif k in (pygame.K_ESCAPE, pygame.K_BACKSPACE):
                    out.append("back")
                elif k == pygame.K_F1:
                    out.append("help")
                elif k in (pygame.K_PAGEUP, pygame.K_PAGEDOWN):
                    out.append("page_up" if k == pygame.K_PAGEUP else "page_down")
            elif e.type == pygame.MOUSEBUTTONDOWN and e.button == 1:
                out.extend(i for i, rect in enumerate(buttons) if rect and rect.collidepoint(e.pos))
            elif e.type == pygame.MOUSEWHEEL and e.y:
                out.append("page_up" if e.y > 0 else "page_down")
            elif e.type == pygame.JOYHATMOTION:
                x, y = e.value
                out += ["left"] * (x < 0) + ["right"] * (x > 0) + ["up"] * (y > 0) + ["down"] * (y < 0)
            elif e.type == pygame.JOYBUTTONDOWN:
                out += ["ok"] if e.button == 0 else ["back"] if e.button == 1 else []
        return out

    def flip(self, fps=FPS):
        pygame.display.flip()
        self.clock.tick(fps)

    # ---------------------------------------------------------------- screens
    def run(self):
        while True:
            choice = self.menu()
            if choice in (None, 4):
                break
            if choice == 3:
                self.controls()
                continue
            if choice == 2:
                self.create()
                continue
            vs_cpu = choice == 0
            while (picks := self.select(vs_cpu)):
                destination = self.match(picks, vs_cpu)
                while destination == "rematch":
                    destination = self.match(picks, vs_cpu)
                if destination == "menu":
                    break
        pygame.quit()

    def menu(self):
        items = ["Против компьютера", "Два игрока", "Создать бойца", "Управление", "Выход"]
        buttons = [pygame.Rect(45, 326 + i * 58, 404, 49) for i in range(len(items))]
        cur = 0
        hero = self.menu_hero()
        while True:
            events = self.events()
            for n in self.nav(events, buttons):
                if n == "up":
                    cur = (cur - 1) % len(items)
                elif n == "down":
                    cur = (cur + 1) % len(items)
                elif n == "ok":
                    return cur
                elif n in range(len(items)):
                    return n
                elif n == "help":
                    return 3
                elif n == "back":
                    return None
            s = self.screen
            s.blit(arcade_background(), (0, 0))
            s.blit(hero, (469, 26))
            pygame.draw.rect(s, PLAYER_COLORS[0], (45, 53, 48, 5))
            pygame.draw.rect(s, PLAYER_COLORS[1], (100, 53, 48, 5))
            label(s, self.fonts["title"], "AI", (39, 61), TEXT)
            label(s, self.fonts["title"], "COMBAT", (39, 150), ACCENT)
            label(s, self.fonts["body"], "Выбей соперника с арены", (45, 262), DIM)
            for i, (rect, item) in enumerate(zip(buttons, items)):
                button(s, self.fonts, rect, item, i == cur, shortcut="F1" if i == 3 else "")
            footer(s, self.fonts, "↑ ↓  Выбор    ·    Enter  Подтвердить    ·    Esc  Назад")
            self.flip(30)

    def menu_hero(self) -> pygame.Surface:
        art = pygame.Surface((789, 620))
        slugs = list_available()
        art.blit(arcade_background(), (0, 0))
        if slugs:
            try:
                arena, _ = self.arena(slugs[0], slugs[-1])
                art.blit(cover(arena, *art.get_size()), (0, 0))
            except (OSError, pygame.error):
                pass
        scrim(art, 135)
        overlay = pygame.Surface(art.get_size(), pygame.SRCALPHA)
        pygame.draw.polygon(overlay, (*PLAYER_COLORS[0], 88), [(0, 0), (490, 0), (238, 620), (0, 620)])
        pygame.draw.polygon(overlay, (*PLAYER_COLORS[1], 78), [(538, 0), (789, 0), (789, 620), (286, 620)])
        art.blit(overlay, (0, 0))
        for (preferred, fallback), cx, flip, color in zip(
            (("gigachad", slugs[:1]), ("cool_gorilla_in_sunglasses_2", slugs[-1:])),
            (193, 592), (False, True), PLAYER_COLORS
        ):
            available = [preferred] if preferred in slugs else fallback
            if not available:
                continue
            img, pkg = self.preview(available[0])
            if img:
                im = fit(img, 418, 475)
                if flip:
                    im = pygame.transform.flip(im, True, False)
                art.blit(im, im.get_rect(midbottom=(cx, 559)))
            pygame.draw.rect(art, BG, (cx - 146, 553, 292, 42), border_radius=6)
            name = clip(self.fonts["small_bold"], display_name(available[0], pkg), 270)
            label(art, self.fonts["small_bold"], name, (cx, 574), color, center=True)
        pygame.draw.polygon(art, ACCENT, [(349, 253), (470, 235), (440, 346), (321, 362)])
        label(art, self.fonts["huge"], "VS", (394, 299), BG, center=True)
        pygame.draw.rect(art, PANEL_2, art.get_rect(), 2)
        return art

    def controls(self, shot: pygame.Surface | None = None):
        back = pygame.Rect(922, 586, 246, 48)
        while True:
            if any(n in ("ok", "back", "help", 0) for n in self.nav(self.events(), [back])):
                return
            s, fonts = self.screen, self.fonts
            s.blit(arcade_background() if shot is None else shot, (0, 0))
            if shot is not None:
                scrim(s)
            panel(s, pygame.Rect(72, 45, 1136, 611), PANEL_2)
            label(s, fonts["huge"], "УПРАВЛЕНИЕ", (109, 66), ACCENT)
            keycap(s, fonts, "Esc", (1029, 107))
            label(s, fonts["small"], "Пауза", (1060, 94), DIM)
            centers = (545, 760, 1030)
            for title, x, color in zip(("ИГРОК 1", "ИГРОК 2", "ГЕЙМПАД"), centers, (*PLAYER_COLORS, TEXT)):
                label(s, fonts["small_bold"], title, (x, 178), color, center=True)
            for i, (action, keys, pad) in enumerate(CONTROL_ROWS):
                y = 217 + i * 47
                pygame.draw.rect(s, BG if i % 2 == 0 else PANEL, (108, y - 21, 1060, 43), border_radius=6)
                label(s, fonts["body"], action, (126, y - fonts["body"].get_height() // 2))
                pad = pad or " / ".join(GAMEPAD_NAMES[b] for b in GAMEPAD_BUTTONS[keys[0]])
                for text, x, color in zip((key_hint(0, *keys), key_hint(1, *keys), pad), centers, (*PLAYER_COLORS, DIM)):
                    keycap(s, fonts, text, (x, y), color)
            label(s, fonts["small"], "Направление + удар или спецприём меняет атаку.", (112, 550), TEXT)
            label(s, fonts["small"], "Прыгай дважды или жми вверх + спецприём, чтобы вернуться на арену.", (112, 580), DIM)
            label(s, fonts["small"], "У второго игрока цифры в скобках — на NumPad.", (112, 609), DIM)
            button(s, fonts, back, "Назад", True, shortcut="Esc")
            self.flip(30)

    def select(self, vs_cpu: bool) -> list[str] | None:
        picks: list[str] = []
        slugs = list_available()
        cur = 0
        cols, rows = 6, 2
        per_page = cols * rows
        prev_page = pygame.Rect(36, 599, 132, 42)
        next_page = pygame.Rect(182, 599, 132, 42)
        help_rect = pygame.Rect(1004, 604, 238, 42)
        back_rect = pygame.Rect(1034, 673, 208, 38)
        while True:
            if len(picks) == 2:
                pending = [p[len(NEW_PICK):] for p in picks if p.startswith(NEW_PICK)]
                if not pending:
                    return picks
                made = iter(self.generate_many(pending, [None if p.startswith(NEW_PICK) else p for p in picks]))
                picks = [next(made) if p.startswith(NEW_PICK) else p for p in picks]
                slugs = list_available()
                for slug in picks:
                    self._previews.pop(slug, None)
                if None not in picks:
                    return picks
                picks = [p for p in picks if p is not None]   # the one that failed is picked again
                cur = 0
            cards = slugs + ["+new"] + (["+random"] if slugs else [])
            pages = math.ceil(len(cards) / per_page)
            page = cur // per_page
            offset = page * per_page
            visible = cards[offset:offset + per_page]
            tiles = [pygame.Rect(36 + (i % cols) * 140, 132 + (i // cols) * 231, 128, 211)
                     for i in range(len(visible))]
            actions = [prev_page if page > 0 else None, next_page if page + 1 < pages else None,
                       help_rect, back_rect, *tiles]
            self.draw_roster(cards, picks, cur, vs_cpu, tiles, offset)
            if pages > 1:
                if actions[0]:
                    button(self.screen, self.fonts, prev_page, "← Стр.")
                if actions[1]:
                    button(self.screen, self.fonts, next_page, "Стр. →")
                label(self.screen, self.fonts["small"], f"{page + 1} / {pages}", (337, 610), DIM)
            hint = "WASD / стрелки  Выбор    ·    Enter или клик  Взять бойца"
            if pages > 1:
                hint += "    ·    Page Up / Page Down  Страницы"
            footer(self.screen, self.fonts, hint)
            button(self.screen, self.fonts, help_rect, "Управление", shortcut="F1")
            button(self.screen, self.fonts, back_rect, "Назад", shortcut="Esc")
            self.flip(30)
            events = self.events()
            pointer = next((e.pos for e in reversed(events) if e.type == pygame.MOUSEMOTION), None)
            if pointer is not None:
                cur = next((offset + i for i, tile in enumerate(tiles) if tile.collidepoint(pointer)), cur)
            for n in self.nav(events, actions):
                if n == "left":
                    cur = (cur - 1) % len(cards)
                elif n == "right":
                    cur = (cur + 1) % len(cards)
                elif n == "up":
                    cur = max(0, cur - cols)
                elif n == "down":
                    cur = min(len(cards) - 1, cur + cols)
                elif n in (0, 1, "page_up", "page_down"):
                    target = max(0, min(pages - 1, page + (-1 if n in (0, "page_up") else 1)))
                    cur = min(len(cards) - 1, target * per_page + cur % per_page)
                    break
                elif n in (2, "help"):
                    self.controls(self.screen.copy())
                    break
                elif n in (3, "back"):
                    if not picks:
                        return None
                    last = picks.pop()
                    cur = slugs.index(last) if last in slugs else len(slugs)
                    break
                elif n == "ok" or isinstance(n, int):
                    if isinstance(n, int):
                        cur = offset + n - 4
                    card = cards[cur]
                    if card == "+new":   # drawn once both are picked: one wait for the two players, not one each
                        text = self.ask("Новый боец", "Кто это? Например: «Шрек», «Наполеон», «кот в сапогах», «Iron Man»",
                                        "Enter — выбрать (боец будет создан, когда выберут оба), Esc — назад")
                        if text:
                            picks.append(NEW_PICK + text)
                    else:
                        picks.append(random.choice(slugs) if card == "+random" else card)
                    break

    def draw_roster(self, cards, picks, cur, vs_cpu, tiles, offset):
        s, fonts = self.screen, self.fonts
        s.blit(arcade_background(), (0, 0))
        label(s, fonts["huge"], "ВЫБОР БОЙЦОВ", (36, 24), TEXT)
        for i, side in enumerate(("ИГРОК 1", "КОМПЬЮТЕР" if vs_cpu else "ИГРОК 2")):
            r = pygame.Rect(696 + i * 278, 31, 268, 74)
            color = PLAYER_COLORS[i]
            panel(s, r, color if i == len(picks) else PANEL_2)
            label(s, fonts["small_bold"], side, (r.left + 14, r.top + 10), color)
            if i < len(picks) and picks[i].startswith(NEW_PICK):
                name = f"Новый: {picks[i][len(NEW_PICK):]}"
            elif i < len(picks):
                slug = picks[i]
                name = display_name(slug, self.preview(slug)[1])
            else:
                name = "Выбирает бойца" if i == len(picks) else "Ожидает выбора"
            label(s, fonts["small"], clip(fonts["small"], name, r.w - 28), (r.left + 14, r.top + 37), TEXT)
        for i, r in enumerate(tiles, offset):
            card = cards[i]
            active = i == cur
            fill = PANEL_2 if active or r.collidepoint(pygame.mouse.get_pos()) else PANEL
            panel(s, r, ACCENT if active else PANEL_2, fill)
            portrait = pygame.Rect(r.left + 12, r.top + 12, r.w - 24, 150)
            pygame.draw.rect(s, BG, portrait, border_radius=8)
            pygame.draw.circle(s, fill, portrait.center, min(58, portrait.w // 2 - 8))
            if card.startswith("+"):
                label(s, fonts["huge"], "+" if card == "+new" else "?", portrait.center, ACCENT, center=True)
                name = "Создать" if card == "+new" else "Случайный"
            else:
                img, pkg = self.preview(card)
                name = display_name(card, pkg)
                if img:
                    im = fit(img, portrait.w - 10, portrait.h - 10)
                    s.blit(im, im.get_rect(midbottom=(portrait.centerx, portrait.bottom - 5)))
                for player, slug in enumerate(picks):
                    if slug == card:
                        keycap(s, fonts, f"P{player + 1}", (r.left + 35 + player * 38, r.top + 30), PLAYER_COLORS[player])
            label(s, fonts["small_bold"], clip(fonts["small_bold"], name, r.w - 20),
                  (r.centerx, r.bottom - 25), ACCENT if active else TEXT, center=True)
        info = pygame.Rect(881, 132, 361, 450)
        panel(s, info, PANEL_2)
        card = cards[cur]
        if card.startswith("+"):
            new = card == "+new"
            label(s, fonts["huge"], "+" if new else "?", (info.centerx, info.top + 112), ACCENT, center=True)
            label(s, fonts["display"], "Новый боец" if new else "Случайный боец",
                  (info.centerx, info.top + 216), TEXT, center=True)
            text = ("Опиши бойца на любом языке. Игра подготовит внешность, анимации, приёмы и голос."
                    if new else "Игра выберет любого бойца из готового состава.")
            for i, line in enumerate(wrap(fonts["body"], text, info.w - 46)):
                label(s, fonts["body"], line, (info.left + 23, info.top + 262 + i * 31), DIM)
        else:
            img, pkg = self.preview(card)
            pygame.draw.circle(s, PANEL_2, (info.centerx, info.top + 114), 95)
            if img:
                im = fit(img, 295, 206)
                s.blit(im, im.get_rect(midbottom=(info.centerx, info.top + 222)))
            name = clip(fonts["display"], display_name(card, pkg), info.w - 36)
            label(s, fonts["display"], name, (info.centerx, info.top + 245), ACCENT, center=True)
            if ultimate := (pkg.get("ultimate") or {}).get("name"):
                label(s, fonts["small_bold"], "УЛЬТА", (info.left + 18, info.top + 273), PLAYER_COLORS[len(picks)])
                label(s, fonts["small"], clip(fonts["small"], ultimate, info.w - 36), (info.left + 18, info.top + 296), TEXT)
            if specials := [m["name"] for m in pkg.get("specials", []) if m.get("name")]:
                label(s, fonts["small_bold"], "СПЕЦПРИЁМЫ", (info.left + 18, info.top + 327), PLAYER_COLORS[len(picks)])
                for i, line in enumerate(wrap(fonts["small"], " · ".join(specials), info.w - 36)[:2]):
                    label(s, fonts["small"], clip(fonts["small"], line, info.w - 36),
                          (info.left + 18, info.top + 350 + i * 21), TEXT)
            if phrase := pkg.get("catchphrase"):
                for i, line in enumerate(wrap(fonts["small"], f"«{phrase}»", info.w - 36)[:2]):
                    label(s, fonts["small"], clip(fonts["small"], line, info.w - 36),
                          (info.left + 18, info.top + 397 + i * 21), DIM)

    # ---------------------------------------------------------------- a new fighter
    def create(self) -> str | None:
        text = self.ask("Новый боец", "Кто это? Например: «Шрек», «Наполеон», «кот в сапогах», «Iron Man»")
        if not text:
            return None
        return self.generate(text)

    def ask(self, title, hint, keys="Enter — создать, Esc — назад") -> str | None:
        text = ""
        pygame.key.start_text_input()
        try:
            while True:
                for e in self.events():
                    if e.type == pygame.TEXTINPUT:
                        text = (text + e.text)[:60]
                    elif e.type == pygame.KEYDOWN:
                        if e.key == pygame.K_ESCAPE:
                            return None
                        if e.key == pygame.K_BACKSPACE:
                            text = text[:-1]
                        elif e.key in (pygame.K_RETURN, pygame.K_KP_ENTER) and text.strip():
                            return text.strip()
                s = self.screen
                s.fill(BG)
                label(s, self.fonts["huge"], title, (W // 2, 170), ACCENT, center=True)
                label(s, self.fonts["body"], hint, (W // 2, 250), DIM, center=True)
                box = pygame.Rect(W // 2 - 420, 310, 840, 70)
                panel(s, box, ACCENT)
                cursor = "|" if (pygame.time.get_ticks() // 400) % 2 else ""
                label(s, self.fonts["display"], text + cursor, (box.left + 20, box.top + 12), TEXT)
                label(s, self.fonts["small"], keys, (W // 2, 420), DIM, center=True)
                self.flip(30)
        finally:
            pygame.key.stop_text_input()

    def generate(self, description: str) -> str | None:
        return self.generate_many([description])[0]

    def generate_many(self, descriptions: list[str], arena_pair: list[str] | None = None) -> list[str | None]:
        """forge.py makes all the new fighters in one process of its own (a crash there does not take the game down): the LLM phase
        for all of them first, then the drawing, one after another. Returns the slug of each description, None where it failed.
        arena_pair: the picks of the coming match (slugs, or None for a fighter of this batch) - their arena is drawn at the end."""
        slugs, taken = [], set()
        for description in descriptions:
            base = re.sub(r"[^a-z0-9]+", "_", translit(description).lower()).strip("_")[:32] or "fighter"
            slug, n = base, 2
            while (CHARACTERS_DIR / slug / "character_package.json").exists() or slug in taken:
                slug, n = f"{base}_{n}", n + 1
            taken.add(slug)
            slugs.append(slug)
            (CHARACTERS_DIR / slug).mkdir(parents=True, exist_ok=True)
        failed = [None] * len(descriptions)
        if not FORGE_PYTHON.exists() or not (ROOT / "ComfyUI_windows_portable/ComfyUI/models/checkpoints/sd_xl_base_1.0_fp8.safetensors").exists():
            self.message("Генерация не установлена", "Нет нейросетей для рисования бойцов. Запусти install.bat: он докачает всё, что нужно.")
            return failed
        if not ensure_ollama():
            self.message("Не запускается Ollama", "Языковая модель нужна для описания бойца. Запусти install.bat ещё раз.")
            return failed
        if missing := missing_ollama_models():
            self.message("Нет языковых моделей", "В Ollama не скачаны: " + ", ".join(missing) + ". Запусти install.bat ещё раз.")
            return failed
        log_paths = [CHARACTERS_DIR / slug / "_forge_log.txt" for slug in slugs]
        log_path = log_paths[0]
        roster_path = CHARACTERS_DIR / slugs[0] / "_batch.json"
        roster_path.write_text(json.dumps([{"slug": slug, "description": d, "seed": random.randint(1, 99999)}
                                           for slug, d in zip(slugs, descriptions)], ensure_ascii=False), encoding="utf-8")
        env = {**os.environ, "PYTHONUTF8": "1", "PYTHONIOENCODING": "utf-8"}
        with open(log_path, "w", encoding="utf-8") as log:
            proc = subprocess.Popen([str(FORGE_PYTHON), "-u", "forge.py", "--roster", str(roster_path)], cwd=str(HERE),
                                    stdout=log, stderr=subprocess.STDOUT, env=env, creationflags=BACKGROUND)
        stages = [("Plan", "Описание, фото, голос"), ("Reference", "Внешность"), ("Portrait", "Портрет"), ("Special moves", "Спецприёмы"),
                  ("Particle", "Снаряд"), ("Animations (sheets)", "Анимации"), ("Animations (warped)", "Стойка и шаги"), ("Ragdoll", "Рэгдолл"),
                  ("Package", "Сборка")]
        start = time.time()
        memes: dict[str, object] = {}
        confirm = False
        while proc.poll() is None:
            for n in self.nav(self.events()):
                if n == "back":
                    if confirm:
                        kill_tree(proc)
                        proc.wait()
                        stop_generator()
                        return failed
                    confirm = True
                elif n == "ok":
                    confirm = False
            try:
                lines = log_path.read_text(encoding="utf-8", errors="ignore").splitlines()
            except OSError:
                lines = []
            # which fighter is drawn now ("[slug] drawing"), and the stages seen since it started
            drawing = [i for i, l in enumerate(lines) if l.startswith("[") and l.rstrip().endswith("] drawing")]
            who = next((k for k, slug in enumerate(slugs) if drawing and lines[drawing[-1]].startswith(f"[{slug}]")), 0)
            since = lines[drawing[-1]:] if drawing else lines
            seen = [l.strip("= ").strip() for l in since if l.startswith("===")]
            current = max([i for i, (key, _) in enumerate(stages) if key in seen] or [0])
            if not drawing:
                current = 0
            for slug in slugs:
                folder = CHARACTERS_DIR / slug
                if memes.get(slug) is None and (folder / "meme").exists():
                    files = list((folder / "meme").glob("meme.*"))
                    if files:
                        try:
                            memes[slug] = pygame.image.load(str(files[0])).convert()
                        except pygame.error:
                            memes[slug] = False
            meme = memes.get(slugs[who]) or next((m for m in memes.values() if m), None)
            s = self.screen
            s.fill(BG)
            title = f"Создаём: {descriptions[who]}"
            if len(slugs) > 1:
                title += f"  ({who + 1} из {len(slugs)})" if drawing else f"  (и ещё {len(slugs) - 1})"
            label(s, self.fonts["display"], clip(self.fonts["display"], title, W - 100), (50, 36), ACCENT)
            for i, (_, stage) in enumerate(stages):
                done, now = i < current, i == current
                mark = "✓" if done else ("•" if now else "·")
                col = GOOD if done else ACCENT if now else DIM
                if i == 0 and len(slugs) > 1:
                    stage += " — для всех бойцов"
                label(s, self.fonts["body"], f"{mark}  {stage}", (60, 110 + i * 40), col)
            el = int(time.time() - start)
            usual = "обычно 25–40 минут" + (" на бойца" if len(slugs) > 1 else "")
            label(s, self.fonts["body"], f"{el // 60}:{el % 60:02d}  ·  {usual}", (60, 110 + len(stages) * 40 + 20), TEXT)
            tail = next((l for l in reversed(lines) if l.strip()), "")
            label(s, self.fonts["mono"], tail.strip()[:120], (60, H - 70), DIM)
            label(s, self.fonts["small"], "Esc дважды — отменить" if not confirm else "Нажми Esc ещё раз, чтобы отменить (Enter — продолжить)",
                  (60, H - 40), BAD if confirm else DIM)
            if meme:
                im = fit(meme, 520, 420)
                r = im.get_rect(center=(W - 320, H // 2 - 10))
                panel(s, r.inflate(20, 20), PANEL_2)
                s.blit(im, r)
            else:
                spin = time.time() * 3
                for i in range(8):
                    a = spin + i * math.tau / 8
                    pygame.draw.circle(s, ACCENT if i == 0 else DIM, (int(W - 320 + math.cos(a) * 60), int(H // 2 + math.sin(a) * 60)), 9 - i)
            self.flip(10)
        made = [slug if (CHARACTERS_DIR / slug / "character_package.json").exists() else None for slug in slugs]
        for slug, path in zip(slugs, log_paths[1:]):   # every fighter folder keeps the journal of the batch it was made in
            try:
                path.write_text(log_path.read_text(encoding="utf-8", errors="ignore"), encoding="utf-8")
            except OSError:
                pass
        roster_path.unlink(missing_ok=True)
        if None in made:
            lines = log_path.read_text(encoding="utf-8", errors="ignore").splitlines() if log_path.exists() else []
            errors = [l for l in lines if re.match(r"\w+(\.\w+)*(Error|Exception)", l)]   # the last line of each traceback
            tail = errors[-1:] or lines[-3:]
            stop_generator()
            names = ", ".join(d for d, m in zip(descriptions, made) if m is None)
            self.message("Не получилось", f"Не удалось создать: {names}. Ошибка: " + " / ".join(t.strip() for t in tail)[:300]
                         + f"  (журнал: {log_path})")
            if not any(made):
                return made
        # the arena: of the coming match when both fighters are there, else the home arena of each new one (a failure costs only the arena)
        pairs = []
        if arena_pair:
            it = iter(made)
            pair = [p if p is not None else next(it) for p in arena_pair]
            if None not in pair:
                pairs.append(pair)
        if not pairs:
            pairs = [[slug, slug] for slug in made if slug]
        names = " и ".join(d for d, m in zip(descriptions, made) if m)
        for pair in pairs:
            with open(log_path, "a", encoding="utf-8") as log:
                home = subprocess.Popen([str(FORGE_PYTHON), "-u", "arena.py", *pair], cwd=str(HERE), stdout=log, stderr=subprocess.STDOUT,
                                        env=env, creationflags=BACKGROUND)
            while home.poll() is None:
                self.events()
                s = self.screen
                s.fill(BG)
                label(s, self.fonts["display"], f"{names}: готово", (W // 2, H // 2 - 40), GOOD, center=True)
                label(s, self.fonts["body"], "Рисуем арену…", (W // 2, H // 2 + 20), TEXT, center=True)
                self.flip(10)
        stop_generator()
        return made

    def message(self, title, text):
        while True:
            if any(n in ("ok", "back") for n in self.nav(self.events())):
                return None
            s = self.screen
            s.fill(BG)
            label(s, self.fonts["huge"], title, (W // 2, 200), BAD, center=True)
            for i, line in enumerate(wrap(self.fonts["body"], text, 1000)[:8]):
                label(s, self.fonts["body"], line, (W // 2, 290 + i * 34), TEXT, center=True)
            label(s, self.fonts["small"], "Enter — дальше", (W // 2, H - 60), DIM, center=True)
            self.flip(30)

    # ---------------------------------------------------------------- a match
    @staticmethod
    def arena(a: str, b: str) -> tuple[pygame.Surface, str]:
        """The arena made for this pair (arena.py), else the home arena of one of them (made with the fighter), else any. Nothing is
        drawn while the game runs: SDXL in the background would take the memory the game needs."""
        def pick(names):
            pics = [ARENAS / n / "arena.png" for n in names if (ARENAS / n / "arena.png").exists()]
            return random.choice(pics) if pics else None
        pic = (pick([f"{a}__{b}", f"{b}__{a}"]) or pick([f"{a}__{a}", f"{b}__{b}"])
               or (random.choice(list(ARENAS.glob("*/arena.png"))) if ARENAS.exists() and any(ARENAS.glob("*/arena.png")) else None))
        if pic is None:
            return plain_background(), ""
        return cover(pygame.image.load(str(pic)).convert(), W, H), place_name(pic.parent)

    def versus(self, chars: list[Character], place: str, bg: pygame.Surface):
        scene = bg.copy()
        scrim(scene, 142)
        for i, c in enumerate(chars):
            cx = 302 if i == 0 else W - 302
            color = PLAYER_COLORS[i]
            emblem = pygame.Surface((440, 440), pygame.SRCALPHA)
            pygame.draw.circle(emblem, (*color, 46), (220, 220), 204)
            pygame.draw.circle(emblem, (*color, 130), (220, 220), 204, 2)
            scene.blit(emblem, emblem.get_rect(center=(cx, 340)))
            if c.meme:
                meme = fit(c.meme, 166, 112)
                meme.set_alpha(224)
                r = meme.get_rect(center=(cx + (-1 if i == 0 else 1) * 142, 189))
                panel(scene, r.inflate(12, 12), color)
                scene.blit(meme, r)
            portrait = fit(c.portrait, 394, 399)
            if i == 1:
                portrait = pygame.transform.flip(portrait, True, False)
            scene.blit(portrait, portrait.get_rect(midbottom=(cx, 552)))
            panel(scene, pygame.Rect(cx - 248, 552, 496, 94), color)
            name = clip(self.fonts["display"], c.name, 446)
            label(scene, self.fonts["display"], name, (cx, 580), color, center=True)
            if c.catchphrase:
                phrase = clip(self.fonts["small"], f"«{c.catchphrase}»", 452)
                label(scene, self.fonts["small"], phrase, (cx, 621), TEXT, center=True)
        pygame.draw.polygon(scene, ACCENT, [(W // 2 - 60, 271), (W // 2 + 79, 249), (W // 2 + 54, 374), (W // 2 - 82, 395)])
        label(scene, self.fonts["huge"], "VS", (W // 2, 321), BG, center=True)
        if place:
            label(scene, self.fonts["small_bold"], clip(self.fonts["small_bold"], place, W - 80),
                  (W // 2, 52), TEXT, center=True, shadow=True)

        play_voice(chars[0].voice, 1.0)
        t0 = pygame.time.get_ticks()
        said = False
        advance = pygame.Rect(W // 2 - 116, H - 56, 232, 44)
        duration = 4200
        while (elapsed := pygame.time.get_ticks() - t0) < duration:
            if any(n in ("ok", 0) for n in self.nav(self.events(), [advance])) and elapsed > 800:
                break
            if not said and elapsed > 2000:
                play_voice(chars[1].voice, 1.0)
                said = True
            s = self.screen
            s.blit(scene, (0, 0))
            button(s, self.fonts, advance, "В бой", elapsed > 800, shortcut="Enter")
            pygame.draw.rect(s, ACCENT, (0, H - 3, int(W * elapsed / duration), 3))
            self.flip(30)

    def match(self, picks: list[str], vs_cpu: bool) -> str:
        s = self.screen
        s.blit(arcade_background(), (0, 0))
        label(s, self.fonts["display"], "Загрузка боя…", (W // 2, H // 2), ACCENT, center=True)
        pygame.display.flip()
        chars = [Character(p) for p in picks]
        bg, place = self.arena(*picks)
        self.versus(chars, place, bg)
        joys = list(self.joysticks)
        inputs = [HumanInput(KEYS[0], joys[0] if joys else None),
                  ComputerInput() if vs_cpu else HumanInput(KEYS[1], joys[1] if len(joys) > 1 else None)]
        fight = Fight(chars, inputs, bg, self.fonts)
        while True:
            events = self.events()
            nav = self.nav(events)
            pause = any(e.type == pygame.WINDOWFOCUSLOST or
                        (e.type == pygame.KEYDOWN and e.key == pygame.K_ESCAPE) for e in events)
            if not fight.winner and (pause or "help" in nav):
                if "help" in nav:
                    self.controls(s.copy())
                else:
                    destination = self.pause()
                    if destination:
                        return destination
                keys = pygame.key.get_pressed()
                for source in inputs:
                    if isinstance(source, HumanInput):
                        source.read(keys, [])
                continue
            fight.update(pygame.key.get_pressed(), events)
            fight.draw(s)
            if fight.winner and fight.over_t > 90:
                return self.results(fight)
            self.flip()

    def pause(self) -> str | None:
        cur = 0
        items = ["Продолжить", "Управление", "К выбору бойцов", "Главное меню"]
        rects = [pygame.Rect(441, 252 + i * 62, 398, 51) for i in range(len(items))]
        shot = self.screen.copy()
        while True:
            for n in self.nav(self.events(), rects):
                if n in ("up", "down"):
                    cur = (cur + (-1 if n == "up" else 1)) % len(items)
                elif n == "back":
                    return None
                elif n in ("ok", "help") or isinstance(n, int):
                    selected = 1 if n == "help" else cur if n == "ok" else n
                    if selected == 1:
                        self.controls(shot)
                        cur = 0
                        break
                    return (None, None, "select", "menu")[selected]
            s = self.screen
            s.blit(shot, (0, 0))
            scrim(s, 196)
            panel(s, pygame.Rect(397, 131, 486, 413), PANEL_2)
            label(s, self.fonts["huge"], "ПАУЗА", (W // 2, 193), ACCENT, center=True)
            for i, (rect, item) in enumerate(zip(rects, items)):
                button(s, self.fonts, rect, item, i == cur, shortcut=("Esc", "F1", "", "")[i])
            self.flip(30)

    def results(self, fight: Fight) -> str:
        winner = fight.winner
        cur = 0
        items = ["Реванш", "К выбору бойцов", "Главное меню"]
        rects = [pygame.Rect(656, 434 + i * 61, 521, 49) for i in range(len(items))]
        center = rects[0].centerx
        scene = arcade_background().copy()
        pygame.draw.polygon(scene, PANEL_2, [(0, 0), (721, 0), (520, H), (0, H)])
        pygame.draw.circle(scene, winner.color, (296, 366), 246, 3)
        p = fit(winner.char.portrait, 568, 585)
        scene.blit(p, p.get_rect(midbottom=(296, H - 22)))
        label(scene, self.fonts["title"], "ПОБЕДА", (center, 126), ACCENT, center=True)
        name = clip(self.fonts["display"], winner.char.name, 545)
        label(scene, self.fonts["display"], name, (center, 207), TEXT, center=True)
        side = "Компьютер" if isinstance(fight.inputs[winner.index], ComputerInput) else f"Игрок {winner.index + 1}"
        label(scene, self.fonts["small_bold"], f"{side}   ·   Жизни {winner.stocks}/{STOCKS}   ·   Урон {int(winner.percent)}%",
              (center, 254), winner.color, center=True)
        if winner.char.catchphrase:
            for i, line in enumerate(wrap(self.fonts["body"], f"«{winner.char.catchphrase}»", 521)[:3]):
                label(scene, self.fonts["body"], clip(self.fonts["body"], line, 521), (center, 305 + i * 30), DIM, center=True)
        rng = random.Random()
        confetti = [(rng.randrange(36, 584), rng.randrange(H), rng.randrange(60, 180), rng.choice((*PLAYER_COLORS, ACCENT)))
                    for _ in range(40)]
        start = pygame.time.get_ticks()
        while True:
            for n in self.nav(self.events(), rects):
                if n in ("up", "down"):
                    cur = (cur + (-1 if n == "up" else 1)) % len(items)
                elif n == "back":
                    return "select"
                elif n == "ok" or isinstance(n, int):
                    return ("rematch", "select", "menu")[cur if n == "ok" else n]
            s = self.screen
            s.blit(scene, (0, 0))
            time_on_screen = (pygame.time.get_ticks() - start) / 1000
            for x, y, speed, color in confetti:
                cx, cy = int(x + 16 * math.sin(time_on_screen * 3 + x)), int((y + time_on_screen * speed) % H)
                pygame.draw.polygon(s, color, [(cx - 3, cy), (cx, cy - 5), (cx + 3, cy), (cx, cy + 5)])
            for i, (rect, item) in enumerate(zip(rects, items)):
                button(s, self.fonts, rect, item, i == cur, shortcut="Enter" if i == cur else "")
            self.flip(30)


# ------------------------------------------------------------------------------------------------- outside the game
def place_name(folder: Path) -> str:
    try:
        return json.loads((folder / "place.json").read_text(encoding="utf-8")).get("name", "")
    except (OSError, ValueError):
        return ""


def ollama_up() -> bool:
    import urllib.request
    try:
        urllib.request.urlopen("http://127.0.0.1:11434/api/tags", timeout=2)
        return True
    except OSError:
        return False


def missing_ollama_models() -> list[str]:
    """The models of the pipeline (llm_flavor, vlm) that Ollama does not have: it answers 404 to a call of one of them."""
    import urllib.request
    host = os.environ.get("SPRITE_OLLAMA", "http://127.0.0.1:11434")   # the defaults of llm_flavor.py and vlm.py
    models = (os.environ.get("SPRITE_LLM_MODEL", "qwen2.5:7b-instruct"), os.environ.get("SPRITE_VLM_MODEL", "qwen2.5vl:3b"))
    try:
        with urllib.request.urlopen(f"{host}/api/tags", timeout=5) as resp:
            have = {m["name"] for m in json.loads(resp.read()).get("models", [])}
    except (OSError, ValueError):
        return []   # not answering is ensure_ollama's business
    have |= {name.removesuffix(":latest") for name in have}
    return [m for m in models if m not in have]


def ensure_ollama(wait: int = 40) -> bool:
    """The language models of the pipeline run in Ollama: start it when it does not answer."""
    up = ollama_up
    if up():
        return True
    exe = Path(os.environ.get("LOCALAPPDATA", "")) / "Programs/Ollama/ollama.exe"
    try:
        subprocess.Popen([str(exe) if exe.exists() else "ollama", "serve"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                         creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    except OSError:
        return False
    deadline = time.time() + wait
    while time.time() < deadline:
        if up():
            return True
        time.sleep(1)
    return False


def stop_generator() -> None:
    """ComfyUI goes when the fighter is done or cancelled: its models would keep the memory the game and the desktop need."""
    try:
        import comfy
        comfy.stop_server()
    except Exception as e:   # noqa: BLE001 - a ComfyUI that stays only costs memory
        print("could not stop ComfyUI:", e)


def kill_tree(proc: subprocess.Popen) -> None:
    """Stop forge.py with everything it started (not ComfyUI: it is started detached and stays for the next fighter)."""
    if os.name == "nt":
        subprocess.run(["taskkill", "/T", "/F", "/PID", str(proc.pid)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    else:
        proc.kill()


_CYRILLIC = dict(zip("абвгдеёжзийклмнопрстуфхцчшщъыьэюя",
                     ["a", "b", "v", "g", "d", "e", "e", "zh", "z", "i", "y", "k", "l", "m", "n", "o", "p", "r", "s", "t", "u", "f", "h", "ts",
                      "ch", "sh", "sch", "", "y", "", "e", "yu", "ya"]))


def translit(text: str) -> str:
    return "".join(_CYRILLIC.get(ch, ch) for ch in text.lower())


if __name__ == "__main__":
    App().run()
