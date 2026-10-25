"""Base SFX library: Kenney's "Impact Sounds" and "Voiceover Pack (Fighter)"
(both CC0/public domain, sprite_forge/sfx/{impact,voiceover_fighter}/) mapped
to our moveset's move names and announcer beats. Character-specific voice
lines come from tts.py instead (see llm_flavor.py for why) - this module is
only the generic, character-agnostic layer every character shares.
"""
from pathlib import Path

SFX_DIR = Path(__file__).resolve().parent / "sfx"
IMPACT_DIR = SFX_DIR / "impact" / "Audio"
VOICEOVER_DIR = SFX_DIR / "voiceover_fighter" / "Audio"

# our 4-button moveset -> impact-sounds file stem (pick variant 000; there
# are 5 velocity/timbre variants 000-004 per category for round-robin if
# repetitive hits ever need variety)
MOVE_SFX = {
    "jab": "impactPunch_medium_000",
    "hook": "impactPunch_heavy_000",
    "low_kick": "impactSoft_medium_000",
    "high_kick": "impactSoft_heavy_000",
    "block": "impactPlate_light_000",
    "hit_reaction": "impactGeneric_light_000",
    "grab": "impactSoft_heavy_002",
    "special": "impactMetal_heavy_000",
}

FOOTSTEP_SURFACE = "concrete"  # footstep_concrete_000..004

ANNOUNCER = {
    "round_1": "round_1", "round_2": "round_2", "round_3": "round_3",
    "fight": "fight", "ready": "ready", "prepare_yourself": "prepare_yourself",
    "winner": "winner", "you_win": "you_win", "you_lose": "you_lose",
    "flawless_victory": "flawless_victory", "combo": "combo",
    "combo_breaker": "combo_breaker", "time": "time", "tie": "tie",
}


def move_sfx(move_name: str) -> Path | None:
    stem = MOVE_SFX.get(move_name)
    return (IMPACT_DIR / f"{stem}.ogg") if stem else None


def footstep(index: int = 0) -> Path:
    return IMPACT_DIR / f"footstep_{FOOTSTEP_SURFACE}_{index:03d}.ogg"


def announcer(key: str) -> Path | None:
    stem = ANNOUNCER.get(key)
    return (VOICEOVER_DIR / f"{stem}.ogg") if stem else None
