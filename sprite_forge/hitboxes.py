"""Combat data: hurtboxes (where a character can BE hit) per state, and
frame-accurate hitboxes (where an attack CAN hit) per move, with real
startup/active/recovery windows - not just "attack = one big box while the
animation plays". Weak moves are fast/safe/low-damage, strong moves are
slow/risky/high-damage, matching the classic fighting-game risk/reward curve
the 4-button MK layout is built around.

All distances are in game-world units, independent of the source sprite's
raw pixel resolution - the renderer scales every character's sprite so its
STANDING_HEIGHT matches these units, so combat math never has to know or
care what resolution a particular generation run produced.
"""
from dataclasses import dataclass, field

STANDING_HEIGHT = 180
GROUND_Y = 0

# --- hurtboxes: (width, height, y_offset_from_feet) per state -------------
HURTBOXES = {
    "idle": (50, 170, 0),
    "walk": (50, 170, 0),
    "crouch": (62, 105, 0),
    "jump": (55, 150, 0),
    "block": (50, 170, 0),
    "hit_reaction": (58, 160, 0),
    "attack": (50, 170, 0),   # hurtbox while mid-attack, before/after the active window
    "special": (50, 170, 0),
    "grabbed": (50, 170, 0),
    "ko": (170, 40, 0),       # lying down
}


@dataclass
class MoveData:
    name: str
    startup: int          # frames (at 60fps) before the hitbox turns on
    active: int            # frames the hitbox can actually connect
    recovery: int          # frames after active before the character can act again
    range: float            # hitbox reach from the character's front edge
    height_lo: float        # hitbox vertical band, from the ground up
    height_hi: float
    damage: int
    knockback: float        # units of pushback applied to the defender on hit
    hitstun: int            # frames the defender is locked in hit_reaction
    blockstun: int          # frames the defender is locked (but not damaged) if blocked
    unblockable: bool = False
    is_grab: bool = False
    is_ranged: bool = False
    projectile_speed: float = 0.0

    @property
    def total_frames(self) -> int:
        return self.startup + self.active + self.recovery


# --- 4-button basic moveset -------------------------------------------------
# Weak attacks: fast startup, short recovery, low damage/knockback - safe
# pokes to punish with. Strong attacks: slow startup, long recovery, high
# damage/knockback - a real threat, but punishable if it misses or gets
# blocked. Kicks reach further than punches; low_kick sits in a lower band
# than the others (it's still catchable by the single universal block for
# this prototype - see BLOCK_UNBLOCKABLE_ONLY below - but the band matters
# for how it reads visually and leaves room for a future low/high block
# split without redesigning the data).
BASIC_MOVES = {
    "jab": MoveData("jab", startup=4, active=3, recovery=6,
                     range=45, height_lo=80, height_hi=150,
                     damage=6, knockback=8, hitstun=10, blockstun=6),
    "hook": MoveData("hook", startup=9, active=4, recovery=14,
                      range=55, height_lo=70, height_hi=155,
                      damage=14, knockback=18, hitstun=16, blockstun=10),
    "low_kick": MoveData("low_kick", startup=5, active=4, recovery=8,
                          range=50, height_lo=0, height_hi=55,
                          damage=7, knockback=6, hitstun=10, blockstun=6),
    "high_kick": MoveData("high_kick", startup=10, active=5, recovery=16,
                           range=60, height_lo=95, height_hi=175,
                           damage=16, knockback=20, hitstun=18, blockstun=11),
}

# Special moves are built per-character at load time (generate_moveset's LLM
# output decides is_grab/is_ranged), but share these baseline numbers -
# noticeably higher risk/reward than the 4 basics: slower and more
# committal, but hit much harder. See build_special_movedata().
SPECIAL_MELEE = dict(startup=20, active=6, recovery=20, range=65,
                      height_lo=40, height_hi=170, damage=25, knockback=30,
                      hitstun=22, blockstun=14)
SPECIAL_RANGED = dict(startup=16, active=4, recovery=18, range=999,
                       height_lo=60, height_hi=150, damage=20, knockback=22,
                       hitstun=18, blockstun=12, projectile_speed=9.0)
# active=4 only needs to be long enough for the hit_registered-guarded spawn
# in resolve_combat() to fire once - the projectile's own travel/lifetime is
# handled entirely separately by Projectile.update(). This used to be 999
# (confusing "how long the attacker is locked doing this move" with "how far
# the projectile should be able to travel"), which left the attacker unable
# to act for startup+active+recovery = 1033 frames (~17s at 60fps) after
# every ranged special - looked exactly like the character was stuck.
SPECIAL_GRAB = dict(startup=8, active=4, recovery=24, range=38,
                     height_lo=40, height_hi=140, damage=22, knockback=45,
                     hitstun=28, blockstun=0, unblockable=True)


def build_special_movedata(move: dict) -> MoveData:
    """move is one entry from llm_flavor.generate_special_moves()'s output,
    extended with an is_ranged flag (see generate_moveset.py)."""
    if move.get("is_grab"):
        base = {**SPECIAL_GRAB, "is_grab": True}
    elif move.get("is_ranged"):
        base = {**SPECIAL_RANGED, "is_ranged": True}
    else:
        base = dict(SPECIAL_MELEE)
    return MoveData(name=move["name"], **base)


# --- collision ---------------------------------------------------------------

@dataclass
class Box:
    """Axis-aligned box in world space (x grows toward player 2's side,
    y grows upward from the ground)."""
    x0: float
    x1: float
    y0: float
    y1: float

    def overlaps(self, other: "Box") -> bool:
        return self.x0 < other.x1 and self.x1 > other.x0 and self.y0 < other.y1 and self.y1 > other.y0


def hurtbox_for(state: str, x: float, y: float, facing: int) -> Box:
    w, h, y_off = HURTBOXES.get(state, HURTBOXES["idle"])
    return Box(x - w / 2, x + w / 2, GROUND_Y + y + y_off, GROUND_Y + y + y_off + h)


def attack_hitbox(move: MoveData, x: float, y: float, facing: int) -> Box:
    """facing = +1 (facing right) or -1 (facing left) - the hitbox extends
    from the attacker's front edge out to `move.range` in that direction."""
    front = x + facing * 25  # front edge of the body, roughly hurtbox half-width
    if facing >= 0:
        x0, x1 = front, front + move.range
    else:
        x0, x1 = front - move.range, front
    return Box(x0, x1, GROUND_Y + y + move.height_lo, GROUND_Y + y + move.height_hi)


def projectile_hitbox(px: float, py: float, facing: int, half_size: float = 15) -> Box:
    return Box(px - half_size, px + half_size, py - half_size, py + half_size)
