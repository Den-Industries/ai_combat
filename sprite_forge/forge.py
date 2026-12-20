"""Sprite Forge: free text in, a complete 2D platform-fighter character package out.

    python forge.py "Iron man from marvel" --seed 3005             # one character
    python forge.py --roster roster.json [--only pikachu,dvornik]  # a batch: the LLM phase for all
                                                                   # characters first, then the images
    options:  --slug NAME        folder name under characters/ (default: made from the description)
              --refs DIR         identity photos (default: references/<slug>/, else looked up on the web)
              --plan-only        stop after the LLM phase
              --use-plan         take characters/<slug>/plan.json as it is (no LLM, no web)
              --redo air,idle    throw these images away (a name or a prefix; `sheets`: all the sheets) and draw them again
              --reroll particle  ask the LLM again for these parts of the plan (particle, special_attack,
                                 special_moves, catchphrase) and draw the images that depend on them again

Everything lands in characters/<slug>/ and every finished image is kept there, so a run that was
interrupted (a crash, a reboot) continues from the first missing image when the same command is
repeated. Run it alone: SDXL, its ControlNet and the IP-Adapter fill the card. Nothing is checked and nothing is
drawn twice: the pipeline is built to be right the first time (README.md says why).

What is made, in order:
    reference   SDXL draws the character standing (depth ControlNet of the stance), identity from the photos through
                the IP-Adapter + the colour contract, the stance painted in the contract colours as the init picture
    portrait    SDXL: head and shoulders
    specials    SDXL, drawn almost freely (a weak skeleton behind each): the ultimate and one special move for each direction of the stick
    particle    SDXL: the projectile
    sheets      every sheet is ONE SDXL generation of all its frames (sheets.py): the run cycle, the attacks, the aerial
                attacks, the poses (crouch, block, jump, fall), the hit; the depth maps of the poses are the control
    warped      idle and land are not drawn: the reference is bent to the poses of a breathing stance (puppet.py)
    ragdoll     SDXL draws a T-pose (OpenPose ControlNet), the body is cut into parts along the skeleton (the KO explosion)
    package     animations/<name>/spritesheet.png (a strip of square cells, pixelated in the palette of the reference),
                character_package.json, master_sheet.png, demo/*.gif
"""
import argparse
import json
import re
import shutil
import sys
import time
import traceback
import zlib
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import body_depth
import character_spec
import colour_guide
import comfy
import compose_master_sheet
import demo
import face_pass
import llm_flavor
import plan as planner
import poses
import pose_methods
import puppet
import ragdoll
import sdxl
import sheet_prompts
import sheets
import sprites
import vlm

CHARACTERS_DIR = HERE / "characters"
REFERENCES_DIR = HERE / "references"

IMAGE = 1024   # side of the single pictures: SDXL is trained at about a megapixel, a smaller picture is worse (a particle at 512 came out a gray
               # block, the specials at 768 coarse) and not faster (the time of a generation is not in the pixels)
STYLE_WORDS = ("16-bit pixel art fighting game character sprite, SNES arcade style, clean 1-pixel dark outlines, flat colours "
               "with simple cell shading, a limited palette, no gradients, no photo realism, no 3d render.")
STYLE_LORAS: list = [(sdxl.PIXEL, 0.8)]   # the portrait and the particle: pixel art
REFERENCE_POSE = 0.6       # the OpenPose skeleton of the stance as a second control of the reference: two arms, two legs, in the right place
REFERENCE_PHOTOS = 0.6      # the weight of the photos (0.8 pulled a stray arm out of the photo of an armour; 0.6 keeps the face and the clothes)
REFERENCE_STEPS = 28       # the reference is the source of everything else: it gets more steps than the rest (reference_lab.py)
REFERENCE_WORDS = "Exactly two arms and two legs, both legs clearly visible and apart, one head, a complete anatomically correct body."
REFERENCE_LORAS: list = [(sdxl.PIXEL, 0.4)]   # the reference: reference_lab.py: a weaker LoRA is far more appealing (smooth shading, real details), the sprites are pixelated in the end anyway
GUIDE_DENOISE = 0.85
EXTRAS_DEPTH = 0.0   # > 0: the tail, ears, horns, wings as a depth control of their own (0.9 / 1.1 made the body worse than one map at 0.8)
BARE_WORDS = False   # a character that wears nothing is told so in the prompt (and its "avoid" weighted in the negative)
CREATURE_DEPTH, CREATURE_POSE = 0.8, 0.8   # the reference of a non-human: a human body only as a hint (the recipe of the approved Pikachu H7)
SPECIAL_SLOTS = llm_flavor.SPECIAL_SLOTS   # the direction of the stick of each special move (llm_flavor.SPECIAL_ROLES)
PORTRAIT_WORDS = ("A close-up portrait of the face: the head fills most of the picture, the face large and clear, only the neck and the top "
                  "of the shoulders below it, facing the viewer, slightly turned to the right.")
PORTRAIT_POSE = 0.8      # the bust skeleton behind a portrait (portrait_lab V1: without it, or at 0.35, the raised fist of the stance came along)
PORTRAIT_REFERENCE = {False: (0.9, 0.3), True: (0.7, 0.0)}   # (weight, start) of the head view of the reference for a human, a creature:
# it copies the layout of the view (the raised fist of the stance); for a human it acts after the bust is laid out (portrait_lab V7);
# a creature needs it from the first step (without it the bust skeleton and the words made Pikachu a girl in a hood: V1)
PORTRAIT_FACE = (0.8, 0.4)   # InstantID on a portrait of a real person: the face, the landmarks of the photo (a face turned to the viewer)
PORTRAIT_NEGATIVE ="full body, legs, standing figure, wide shot, hands, small head, far away"
SPECIAL_REFERENCE = 0.35   # the weight of the reference for a special move (0.9 gave every special the same stance)
SPECIAL_CFG = 7.0
SPECIAL_POSE = (0.45, 0.6)   # strength of the skeleton behind a special (poses.SPECIAL_POSES) and the share of the steps it acts for
SPECIAL_EFFECTS = ("with a few big bright effects (energy, flames, lightning or light beams) and every object named here drawn big "
                   "and clear")
SPECIAL_ANATOMY = "Anatomically correct body: one head, exactly two arms, two legs and two hands with five fingers each."
SPECIAL_NEGATIVE = ("(three arms:1.4), (extra arms:1.4), (extra hands:1.3), (extra legs:1.3), (deformed hands:1.2), extra limbs, "
                    "bad anatomy, multiple characters")
# (frames per second, loops) of the animations the game plays; anything else is played once at 12
TIMING = {"idle": (10, True), "run": (14, True), "land": (14, False), "hit": (10, False), "step_forward": (14, False), "step_back": (14, False)}
INBETWEEN = ("jab", "hook", "low_kick", "high_kick", "hit")   # the animations that get in-between frames: the drawn frames are bent to the poses between
GAPS = 2                                                      # them (puppet.inbetween, no model): this many frames in every gap between two drawn ones
WARPED = {"idle": poses.idle_poses, "land": poses.land_poses, "step_forward": lambda: poses.step_poses(True), "step_back": lambda: poses.step_poses(False)}   # drawn by bending the reference, not by the model


def special_prompt(identity: str, colours: str, description: str, ultimate: bool = False, effects: str = None,
                   anatomy: str = None) -> str:
    """The text of a special move: the action first, then the effects, the character (identity and colour contract) and the
    anatomy the picture must keep."""
    lead = "A dramatic dynamic fighting game " + ("ultimate attack" if ultimate else "special attack")
    return (f"{lead}: {description} {SPECIAL_EFFECTS if effects is None else effects}. {identity} {colours} Side view facing right, "
            f"the whole body visible from head to toe. {SPECIAL_ANATOMY if anatomy is None else anatomy} 16-bit pixel art fighting "
            f"game {'splash art' if ultimate else 'sprite'} with clean sharp outlines. Plain flat light gray background.")


def avoid(plan: dict) -> str:
    """The negative words of what this character does not have (plan["avoid"], llm_flavor.things_to_avoid), weighted: in a long generic
    negative they were too weak against "a fighter" (a naked Pikachu got a vest and boots)."""
    return ", ".join((f"({w}:1.4)" if BARE_WORDS else w) for w in dict.fromkeys(plan.get("avoid") or []))


CLOTHES = ("clothes", "clothing", "shirt", "pants", "trousers", "shoes", "boots", "vest", "jacket")


def bare(plan: dict) -> str:
    """The positive words of a character that wears nothing (its "avoid" names clothes): said, not only forbidden."""
    return ("It wears nothing at all: no clothes, no shoes, no gloves, its bare natural body. "
            if any(w in " ".join(plan.get("avoid") or []).lower() for w in CLOTHES) else "")


def slugify(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_") or "character"


class Character:
    def __init__(self, slug: str, plan: dict):
        self.slug, self.plan = slug, plan
        self.dir = CHARACTERS_DIR / slug
        self.frames = self.dir / "frames"
        self.frames.mkdir(parents=True, exist_ok=True)
        self.state_path = self.frames / "state.json"
        self.state = (json.loads(self.state_path.read_text(encoding="utf-8")) if self.state_path.exists()
                      else {"frames": {}})
        self.seed = plan["seed"]
        poses.set_profile(plan.get("proportions"), limits=True)   # the human template, nudged by the LLM's judgement of the build (mild limits)
        poses.set_extras(plan.get("extras"))   # its tail, ears, horns, wings on the body (body_depth): the model sees where they grow
        self._look = self._expected_colors = self._context = None

    # ------------------------------------------------------------------ bookkeeping
    def save(self) -> None:
        self.state_path.write_text(json.dumps(self.state, indent=2, ensure_ascii=False), encoding="utf-8")

    def rel(self, path: Path | str) -> str:
        """A path inside the character's folder, as the package keeps it (the folder moves between machines and into the game)."""
        return Path(path).resolve().relative_to(self.dir.resolve()).as_posix()

    @property
    def reference_rgba(self) -> Path:
        return self.dir / "reference_rgba.png"

    @property
    def reference(self) -> Path:   # the same figure on flat gray: what the IP-Adapter sees as the character
        return self.dir / "reference.png"

    @property
    def look(self) -> sprites.SpriteLook:
        if self._look is None:
            self._look = sprites.reference_look(self.reference_rgba)
        return self._look

    @property
    def expected_colors(self) -> dict:
        """The garment bands of the reference. A bare head is hair and skin: its colour changes with every pose, so the
        head band is only kept when the character wears something."""
        if self._expected_colors is None:
            bands = character_spec.measure_band_rgb(self.reference_rgba)
            if not self.plan["spec"].get("headwear"):
                bands.pop("headwear", None)
            self._expected_colors = bands
        return self._expected_colors

    def redo(self, names: list[str]) -> None:
        """Throw frames away to draw them again: a name or a prefix (`air`, `special`), or `sheets` for every frame of every sheet."""
        names = [n for name in names for n in ([p.name for g in poses.sheet_groups().values() for p in g] if name == "sheets" else [name])]
        for name in names:
            for key in [k for k in self.state["frames"] if k == name or k.startswith(name + "_")]:
                self.state["frames"].pop(key)
                (self.frames / f"{key}.png").unlink(missing_ok=True)
        self.save()

    # ------------------------------------------------------------------ one image
    def draw(self, name: str, make) -> Path:
        """Draw `name` once (no checks, no second tries: the pipeline is made reliable, not lucky) and cut the background out.
        `make(seed, raw_path)` draws. Returns the background-free image."""
        final = self.frames / f"{name}.png"
        if name in self.state["frames"] and final.exists():
            return final
        seed = self.seed + zlib.crc32(name.encode()) % 100000
        raw = self.frames / f"_{name}_raw.png"
        comfy.resilient(make, seed, raw)
        comfy.resilient(comfy.remove_background, raw, final)
        for scratch in self.frames.glob(f"_{name}_*"):
            scratch.unlink()
        self.state["frames"][name] = {}
        self.save()
        return final

    def photo_contract(self) -> dict | None:
        """The colour contract BEFORE the reference exists: from the passport when the LLM designed the colours, else from the
        look the VLM read on the photos (plan["look"], made in the planning phase)."""
        return sheet_prompts.from_spec(self.plan.get("spec")) or sheet_prompts.from_look(self.plan.get("look"))

    @property
    def colour_contract(self) -> dict:
        """The words for the colours of this character (sheet_prompts), made once and kept in plan.json, carried by every
        generation after the reference: the look of the photos plus the look the VLM reads on the drawn reference (what every
        later image must match); else the passport; else the colours measured on the reference."""
        if not self.plan.get("sheet_prompts"):
            reference_look = self.plan.get("look_reference")
            if reference_look is None and self.reference.exists():
                if comfy.server_up():
                    comfy.free_models()   # the VLM needs the card (on 6 GB it does not fit with ComfyUI's models)
                reference_look = vlm.describe([self.reference], limit=1) or {}
                self.plan["look_reference"] = reference_look
            contract = (sheet_prompts.from_look(sheet_prompts.merge_looks(self.plan.get("look"), reference_look or None))
                        or sheet_prompts.from_spec(self.plan.get("spec"))
                        or sheet_prompts.for_character(self.plan, self.reference_rgba))
            paint = contract.get("paint")
            if paint and self.reference_rgba.exists():   # the colours of the painted poses are the colours of the reference itself
                measured = character_spec.measure_band_rgb(self.reference_rgba)
                for key, band in (("outer", "top"), ("lower", "bottom"), ("shoes", "footwear")):
                    if band in measured:
                        paint[key] = [int(v) for v in measured[band]]
            self.plan["sheet_prompts"] = contract
            path = self.dir / "plan.json"
            if path.exists():
                path.write_text(json.dumps(self.plan, indent=2, ensure_ascii=False), encoding="utf-8")
        return self.plan["sheet_prompts"]

    @property
    def context(self) -> pose_methods.Context:
        if self._context is None:
            self._context = pose_methods.Context(
                reference=self.reference, reference_rgba=self.reference_rgba,
                identity=pose_methods.identity_text(self.plan, self.reference_rgba), work=self.frames,
                thickness=poses.build_thickness(self.reference_rgba), sheet=self.colour_contract)
        return self._context

    def views(self, names=("full", "upper", "lower")) -> list[Path]:
        return pose_methods.reference_views(self.context, names)

    # ------------------------------------------------------------------ stages
    def reference_inputs(self) -> dict:
        """What the reference picture is drawn from: the prompt, the photos (the identity, through the IP-Adapter), the depth of
        the stance (the pose of the sprite) and the colour contract known before any sprite exists."""
        plan = self.plan
        photos = [sheets.photo_figure(Path(p), self.frames / f"_photo_{i}.png") for i, p in enumerate(plan["photos"][:3])]
        covered = bool(plan.get("face_covered"))
        looks = ("The whole head is covered by a closed helmet or mask: no face, no skin and no hair are visible. "
                 if covered else "")
        upright = (("An anthropomorphic character standing upright on two legs like a fighter. " + bare(plan)) if plan["nonhuman"] else bare(plan)) if BARE_WORDS else             ("An anthropomorphic character standing upright on two legs like a human fighter. " if plan["nonhuman"] else "")
        mono = " The whole picture is black and white, in shades of gray only." if plan["monochrome"] else ""
        passport = self.photo_contract()   # the colours the LLM designed (an invented character) or the VLM read on the photos
        words = (sheet_prompts.positive(passport) + " ") if passport else ""
        prompt = (f"{plan['identity']} {words}{looks}{upright}A relaxed fighting stance, side view facing right, full body "
                  f"from head to toe. {REFERENCE_WORDS} {STYLE_WORDS}{mono} Plain flat light gray background, no shadow.")
        stance = poses.Pose("stance", poses.side_pose(**poses.STANCE), "", 0.0)
        separate = EXTRAS_DEPTH > 0 and any(v not in ("none", "normal", False) for v in poses.EXTRAS.values())
        depth = body_depth.render_body_depth(stance.points, self.frames / "_stance_depth.png", IMAGE, 1.0, 0.008, only="body" if separate else None)
        extras = None
        if separate:   # its tail, ears ...: a depth control of their own
            extras = body_depth.render_body_depth(stance.points, self.frames / "_stance_extras.png", IMAGE, 1.0, 0.008, only="extras")
        body_depth.render_body_depth(stance.points, self.frames / "_stance_all.png", IMAGE, 1.0, 0.008)   # where the figure must be
        guide = None
        if passport and passport.get("paint"):   # the stance painted in the colours of the contract: the colours as pixels
            guide = colour_guide.render(stance.points, self.frames / "_stance_guide.png", IMAGE, 1.0, passport["paint"],
                                        colour_guide.SKIN)
        skeleton = poses.render_skeleton(stance.points, self.frames / "_stance_skeleton.png", IMAGE)
        return {"prompt": prompt, "photos": photos, "depth": depth, "extras": extras, "skeleton": skeleton, "passport": passport, "guide": guide,
                "silhouette": self.frames / "_stance_all.png"}

    @staticmethod
    def stance_pixels() -> list:
        """The points of the stance in the pixels of the reference: the reference is drawn on them (its head is where they put it)."""
        k = IMAGE / poses.CANVAS
        return [None if p is None else (p[0] * k, p[1] * k) for p in poses.side_pose(**poses.STANCE)]

    def face_closeups(self) -> list[Path]:
        """Close-ups of the human face on the photos (face_pass), for the likeness of a real person; [] for a creature, a covered
        face, photos without one clear face."""
        if self.plan.get("nonhuman") or self.plan.get("face_covered"):
            return []
        if self.reference.exists() and not face_pass.has_face(self.reference, self.stance_pixels()):   # drawn in a helmet: not its face
            return []
        return face_pass.closeups([Path(p) for p in self.plan.get("photos", [])[:4]], self.frames)

    def stage_reference(self) -> None:
        if self.reference.exists() and self.reference_rgba.exists():
            return
        print("=== Reference ===", flush=True)
        inputs = self.reference_inputs()
        prompt, depth, passport = inputs["prompt"], inputs["depth"], inputs["passport"]
        print(f"  reference prompt: {prompt}", flush=True)

        # a creature is not held to the body of a human: the depth of the human stance at 0.99 and the stance painted as the start made a
        # faceless yellow mannequin of Pikachu; its approved reference (H7) came from the skeleton 0.8, the body depth 0.6 and no painted start
        creature = bool(self.plan.get("nonhuman"))
        depth_s, pose_s, guide = (CREATURE_DEPTH, CREATURE_POSE, None) if creature else (0.99, REFERENCE_POSE, inputs["guide"])

        negative = ", ".join(x for x in (sheet_prompts.negative(passport) if passport else "", avoid(self.plan)) if x)
        faces = self.face_closeups()

        def make(seed: int, raw: Path) -> Path:
            sdxl.render(prompt, seed, raw, IMAGE, IMAGE, references=inputs["photos"] or None, ref_weight=REFERENCE_PHOTOS,
                        controls=[(depth, sdxl.DEPTH, depth_s), (inputs["skeleton"], sdxl.OPENPOSE, pose_s)]
                        + ([(inputs["extras"], sdxl.DEPTH, EXTRAS_DEPTH)] if inputs["extras"] else []), loras=REFERENCE_LORAS,
                        init_image=guide, denoise=GUIDE_DENOISE, steps=REFERENCE_STEPS, extra_negative=negative)
            # the face of a real person: the head redrawn big from the faces on the photos (face_pass)
            head_words = f"{self.plan['identity']} {STYLE_WORDS}" + (" Black and white, shades of gray only." if self.plan["monochrome"] else "")
            if face_pass.redraw(raw, faces, head_words, seed + 1, IMAGE, negative, REFERENCE_LORAS, self.stance_pixels()):
                print("  the face redrawn from the photos (InstantID)", flush=True)
            return raw

        raw_copy = self.frames / "_drawn_reference.png"
        drawn = self.draw("reference", lambda seed, raw: shutil.copyfile(make(seed, raw), raw_copy))
        figure = Image.open(drawn).convert("RGBA")
        if raw_copy.exists():   # what the cut dropped inside the stance's silhouette (a pale tail) is given back
            figure = sprites.restore_expected(figure, Image.open(raw_copy), Image.open(inputs["silhouette"]))
        figure = sprites.keep_largest_component(figure)
        figure.save(self.reference_rgba)
        flat = Image.new("RGBA", figure.size, (128, 128, 128, 255))
        flat.alpha_composite(figure)
        flat.convert("RGB").save(self.reference)
        self.state["measured_rgb"] = {band: list(rgb) for band, rgb in self.expected_colors.items()}
        self.save()

    def stage_portrait(self) -> None:
        """A portrait: the head fills the picture. Only the head view of the reference goes through the IP-Adapter (the full and the upper
        views pulled the whole body back in: portrait_lab.py), the words ask for a face close-up, the negative forbids a body."""
        out = self.dir / "portrait" / "portrait.png"
        if out.exists():
            return
        print("=== Portrait ===", flush=True)
        prompt = (f"{self.context.identity} {sheet_prompts.positive(self.colour_contract)} {PORTRAIT_WORDS} 16-bit pixel art with clean "
                  f"sharp outlines. Plain flat light gray background.")
        views = self.views(("head",))
        faces = self.face_closeups()   # a real person: the face from the photos (InstantID), not only the small face of the reference
        creature = bool(self.plan.get("nonhuman"))
        bust = poses.render_skeleton(poses.BUST, self.frames / "_bust_skeleton.png", IMAGE)   # a portrait's composition, no raised fist
        drawn = self.draw("portrait", lambda seed, raw: sdxl.render(
            prompt, seed, raw, IMAGE, IMAGE, references=views, ref_weight=PORTRAIT_REFERENCE[creature][0], ip_start=PORTRAIT_REFERENCE[creature][1], loras=STYLE_LORAS,
            controls=[(bust, sdxl.OPENPOSE, PORTRAIT_POSE)],
            identity=faces or None, identity_weight=PORTRAIT_FACE[0], identity_landmarks=PORTRAIT_FACE[1],
            extra_negative=sheet_prompts.negative(self.colour_contract) + ", " + PORTRAIT_NEGATIVE))
        out.parent.mkdir(parents=True, exist_ok=True)
        sprites.crop_to_figure(sprites.keep_largest_component(Image.open(drawn).convert("RGBA"))).save(out)   # the figure fills the square

    def _special(self, slot: str, description: str, ultimate: bool = False) -> Path:
        """A special move is drawn almost FREELY: the action, the props and the effects the text names come FIRST in the prompt, the
        reference is held weak (a strong one makes every special the same stance), and only a weak skeleton (poses.SPECIAL_POSES: a
        throw, a charge, a rise, a strike down) stands behind it for the first half of the steps: it keeps the body right (two arms,
        two legs) and the figure at a size that leaves room for the effects (special_lab.py)."""
        prompt = special_prompt(self.context.identity, sheet_prompts.positive(self.colour_contract), description, ultimate)
        skeleton = poses.render_skeleton(poses.special_pose(slot), self.frames / f"_skeleton_{slot}.png", IMAGE)
        return self.draw("ultimate" if ultimate else f"special_{slot}", lambda seed, raw: sdxl.render(
            prompt, seed, raw, IMAGE, IMAGE, references=self.views(), ref_weight=SPECIAL_REFERENCE, cfg=SPECIAL_CFG,
            controls=[(skeleton, sdxl.OPENPOSE, *SPECIAL_POSE)],
            extra_negative=sheet_prompts.negative(self.colour_contract) + ", " + SPECIAL_NEGATIVE))

    def stage_specials(self) -> tuple[dict, list]:
        print("=== Special moves ===", flush=True)
        folder = self.dir / "specials"
        folder.mkdir(exist_ok=True)
        ultimate = dict(self.plan["special_attack"])
        voices = self.plan.get("special_voices") or {}
        voice_of = lambda key: voices[key] if key in voices and (self.dir / voices[key]).exists() else None
        ultimate["voice"] = voice_of("ultimate")
        ultimate["image"] = self.rel(shutil.copyfile(self._special("ultimate", ultimate["pose_description"], ultimate=True),
                                                     folder / "ultimate.png"))
        moves = []
        for slot, move in zip(SPECIAL_SLOTS, self.plan["special_moves"]):
            image = shutil.copyfile(self._special(slot, move["pose_description"]), folder / f"{slot}.png")
            moves.append({"slot": slot, "name": move["name"], "pose_description": move["pose_description"], "image": self.rel(image),
                          "voice": voice_of(slot)})
        (folder / "specials.json").write_text(json.dumps({"ultimate": ultimate, "moves": moves}, indent=2, ensure_ascii=False),
                                              encoding="utf-8")
        return ultimate, moves

    def stage_particle(self) -> tuple[Path, str]:
        out = self.dir / "particles" / "particle.png"
        concept = self.plan["particle"]
        label = f"{concept['noun']}: {concept['parts']}" if concept.get("parts") else concept["noun"]
        if out.exists():
            return out, label
        print("=== Particle ===", flush=True)
        print(f"  particle: {label}", flush=True)
        color = None
        if not self.plan["monochrome"] and "top" in self.expected_colors:
            color = sprites.describe_color(self.expected_colors["top"])
        prompt = particle_prompt(concept["noun"], concept.get("parts"), color, self.plan["monochrome"])
        print(f"    {prompt}", flush=True)
        raw = self.frames / "_particle_raw.png"
        comfy.resilient(sdxl.render, prompt, self.seed + 200, raw, IMAGE, IMAGE, loras=STYLE_LORAS)
        cut = self.frames / "_particle_0.png"
        comfy.resilient(comfy.remove_background, raw, cut)
        out.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(cut, out)
        sprites.normalize_particle(out)
        for scratch in self.frames.glob("_particle_*"):
            scratch.unlink()
        return out, label

    # ---- the animations
    def pose_sheet(self, plist: list, name: str) -> list[Path]:
        """The frames of one sheet, drawn as ONE generation (no retries) and cut out. Returns the cut figures."""
        finals = [self.frames / f"{p.name}.png" for p in plist]
        if all(p.name in self.state["frames"] and fp.exists() for p, fp in zip(plist, finals)):
            return finals
        seed = self.seed + zlib.crc32(name.encode()) % 100000
        for p, cut in zip(plist, sheets.draw(self.context, plist, seed, self.frames, negative_extra=avoid(self.plan))):
            shutil.copyfile(cut, self.frames / f"{p.name}.png")
            self.state["frames"][p.name] = {}
        for scratch in list(self.frames.glob("_cut_*")) + list(self.frames.glob("_cell*")) + list(self.frames.glob("_sheet_*")):
            scratch.unlink()
        self.save()
        return finals

    def _animation(self, name: str, plist: list, paths: list[Path], warped: bool = False, keys: list | None = None) -> dict:
        """The frames of one animation as a strip of square cells in the palette of the reference (sprites.make_sheet) and a GIF.
        Every frame is scaled to the size of the figure of the character; the frames of a warped animation all by the scale
        and the standing place of the reference they were bent from, so that nothing in them slides or pulses."""
        images = [Image.open(p) for p in paths]
        heights = [poses.body_height(p.points) for p in plist]
        anchor = None
        if warped:
            rest = Image.open(self.reference_rgba)
            scale = sprites.frame_scales([rest], [poses.STANDING_HEIGHT], poses.STANDING_HEIGHT, 1.0)[0]
            scales, anchor = [scale] * len(images), sprites.anchor_of(rest, scale)
        else:
            run = name == "run"
            scales = sprites.frame_scales(images, heights, None if run else poses.STANDING_HEIGHT, self.state.get("scale", 1.0))
            if run:   # the run cycle (the first sheet) sets the scale for poses whose body height cannot be used
                self.state["scale"] = float(np.median(scales))
                self.save()
        folder = self.dir / "animations" / name
        sheet, gif = folder / "spritesheet.png", folder / "preview.gif"
        sprites.make_sheet(paths, self.look, sheet, gif, [p.lift for p in plist], scales, anchor)
        fps, loop = TIMING.get(name, (12, False))
        keys = list(range(len(paths))) if keys is None else keys
        if len(keys) < len(paths):   # in-betweens: the same move at the same speed needs proportionally more frames per second
            fps = fps * (GAPS + 1)
        return {"frames": len(paths), "keyframes": keys, "spritesheet": self.rel(sheet), "gif": self.rel(gif), "fps": fps, "loop": loop,
                "source": "warp" if warped else "sdxl", "cell": sprites.UPSCALE_TO, "boxes": sprites.frame_boxes(sheet)}

    def _with_inbetweens(self, plist: list, paths: list[Path]) -> tuple[list, list, list]:
        """The drawn frames of a move with GAPS frames between every two of them: the nearer drawn frame bent to the skeleton between the
        two poses (puppet.inbetween). Returns the poses, the picture paths and the indices of the drawn frames."""
        out_poses, out_paths, keys = [], [], []
        for i, (pose, path) in enumerate(zip(plist, paths)):
            keys.append(len(out_paths))
            out_poses.append(pose)
            out_paths.append(path)
            if i == len(plist) - 1:
                break
            for g in range(1, GAPS + 1):
                t = g / (GAPS + 1)
                near = i if t < 0.5 else i + 1
                target = puppet.between_points(plist[i].points, plist[i + 1].points, t)
                name = f"{pose.name}_t{g}"
                frame = Path(self.frames / f"{name}.png")
                if not (name in self.state["frames"] and frame.exists()):
                    source = Image.open(paths[near]).convert("RGBA")
                    big = source.resize((poses.CANVAS, poses.CANVAS), Image.LANCZOS)
                    puppet.inbetween(big, plist[near].points, target).resize(source.size, Image.LANCZOS).save(frame)
                    self.state["frames"][name] = {}
                out_poses.append(poses.Pose(name, target, pose.text, pose.lift))
                out_paths.append(frame)
        self.save()
        return out_poses, out_paths, keys

    def stage_sheets(self) -> dict:
        print("=== Animations (sheets) ===", flush=True)
        animations = {}
        for group, plist in poses.sheet_groups().items():
            paths = self.pose_sheet(plist, group)
            by_animation: dict[str, list] = {}
            for p, path in zip(plist, paths):
                by_animation.setdefault(poses.animation_name(p), []).append((p, path))
            for name, items in by_animation.items():
                plist, paths = [p for p, _ in items], [path for _, path in items]
                keys = list(range(len(plist)))
                if name in INBETWEEN and len(plist) > 1:
                    plist, paths, keys = self._with_inbetweens(plist, paths)
                animations[name] = self._animation(name, plist, paths, keys=keys)
        return animations

    def stage_warped(self) -> dict:
        """Idle and land: the reference bent to the keypoints of the poses (puppet.py). Nothing is drawn."""
        print("=== Animations (warped) ===", flush=True)
        reference = Image.open(self.reference_rgba).convert("RGBA")
        rest = poses.side_pose(**poses.STANCE)
        animations = {}
        for name, make in WARPED.items():
            plist = make()
            paths = []
            for p in plist:
                path = self.frames / f"{p.name}.png"
                if not (p.name in self.state["frames"] and path.exists()):
                    puppet.pose(reference, rest, puppet.plant(p.points, rest), ghosts=None, smear=None).save(path)   # a small bend: nothing is cut out
                    self.state["frames"][p.name] = {}
                paths.append(path)
            animations[name] = self._animation(name, plist, paths, warped=True)
        self.save()
        return animations

    def stage_ragdoll(self) -> Path:
        parts = self.dir / "ragdoll" / "parts"
        if not (parts / "manifest.json").exists():
            print("=== Ragdoll ===", flush=True)
            ragdoll.generate_ragdoll(self.views(), self.context.identity + " " + sheet_prompts.positive(self.colour_contract),
                                     self.seed + 300, self.dir / "ragdoll", SPECIAL_NEGATIVE)
        return parts

    def make_monochrome(self) -> int:
        """A black-and-white character stays black and white in every image of the package. The strips get
        it from the palette of the reference; the single images (specials, portrait, particle, ragdoll)
        come straight from the model, which paints skin and flames in color. Idempotent."""
        images = list(self.frames.glob("*.png")) + list((self.dir / "portrait").glob("*.png")) + list((self.dir / "specials").glob("*.png"))
        images += list((self.dir / "particles").glob("*.png")) + list((self.dir / "ragdoll").glob("**/*.png"))
        for path in images:
            sprites.desaturate_png(path)
        return len(images)

    def stage_package(self, animations: dict, ultimate: dict, specials: list, particle: Path, label: str, ragdoll_dir: Path) -> dict:
        print("=== Package ===", flush=True)
        if self.plan["monochrome"]:
            print(f"  black-and-white character: {self.make_monochrome()} images made gray", flush=True)
        plan = self.plan
        voice = Path(plan["voice"]) if plan.get("voice") else None
        if voice and voice.exists() and self.dir.resolve() not in voice.resolve().parents:   # a plan made for another folder
            (self.dir / "voice").mkdir(exist_ok=True)
            voice = Path(shutil.copyfile(voice, self.dir / "voice" / voice.name))
        package = {
            "format": 2,
            "slug": self.slug,
            "description": plan["description"],
            "image_description": plan["image_description"],
            "identity": plan["identity"],
            "body_plan": "nonhuman" if plan["nonhuman"] else "human",
            "spec": plan["spec"],
            "identity_features": plan["features"],
            "measured_rgb": self.state.get("measured_rgb", {}),
            "seed": self.seed,
            "model": "sdxl-base-1.0",
            "catchphrase": plan["catchphrase"],
            "voice_line": self.rel(voice) if voice and voice.exists() else None,
            "sounds": ([f"sounds/{name}" for name in plan["sounds"]["files"] if (self.dir / "sounds" / name).exists()] if plan.get("sounds") else []),
            "meme": ({**plan["meme"], "file": f"meme/{plan['meme']['file']}"} if plan.get("meme") and (self.dir / "meme" / plan["meme"]["file"]).exists() else None),
            "voice_archetype": plan["voice_type"]["archetype"],
            "voice_gender": plan["voice_type"]["gender"],
            "signature_color": sprites.signature_color(self.reference_rgba),
            "reference": self.rel(self.reference),
            "portrait": self.rel(self.dir / "portrait" / "portrait.png"),
            "particle": self.rel(particle),
            "particle_theme": label,
            "ragdoll_parts_dir": self.rel(ragdoll_dir),
            "animations": animations,
            "ultimate": ultimate,
            "specials": specials,
        }
        (self.dir / "character_package.json").write_text(json.dumps(package, indent=2, ensure_ascii=False), encoding="utf-8")
        compose_master_sheet.compose(package, self.dir, self.dir / "master_sheet.png")
        demo.make_demos(self.dir, package)
        return package

    def build(self) -> dict:
        started = time.time()
        spent: dict[str, float] = {}

        def timed(name, stage, *args):
            t0 = time.time()
            result = stage(*args)
            spent[name] = time.time() - t0
            return result

        timed("reference", self.stage_reference)
        timed("portrait", self.stage_portrait)
        ultimate, specials = timed("specials", self.stage_specials)
        particle, label = timed("particle", self.stage_particle)
        animations = timed("sheets", self.stage_sheets)
        animations.update(timed("warped", self.stage_warped))
        ragdoll_dir = timed("ragdoll", self.stage_ragdoll)
        package = timed("package", self.stage_package, animations, ultimate, specials, particle, label, ragdoll_dir)
        total = time.time() - started
        print(f"[{self.slug}] done in {total / 60:.1f} min: " + ", ".join(f"{k} {v:.0f} s" for k, v in spent.items()), flush=True)
        self.state["timing"] = {**spent, "total": total}
        self.save()
        return package


def particle_prompt(noun: str, parts: str | None, color: str | None, grayscale: bool = False) -> str:
    """Plain language: what the object is and
    what it is made of, one object, a pixel-art icon, a flat background. The character's color goes only
    on an energy projectile that names no color itself; "glowing" only on energy (an object described as
    glowing turns into an effect)."""
    energy = bool(re.search(r"\b(?:energy|blast|bolt|lightning|thunder|beam|rays?|plasma|sparks?|flames?|fire\w*|"
                            r"pulse|spell|magic\w*|laser|shock\w*|electric\w*)\b", noun, re.IGNORECASE))
    names_a_color = bool(re.search(r"\b(?:red|orange|yellow|green|blue|purple|violet|pink|brown|black|white|gr[ae]y|"
                                   r"golden|gold|silver|cyan)\b", f"{noun} {parts or ''}", re.IGNORECASE))
    tint = f"{color} " if energy and color and "gray" not in color and not names_a_color else ""
    article = "an" if f"{tint}{noun}"[:1].lower() in "aeiou" else "a"
    detail = f": {parts}" if parts else ""
    glow = ", glowing with energy" if energy else ""
    gray = " Drawn only in black, white and shades of gray." if grayscale else ""
    return (f"A pixel art game item icon of {article} {tint}{noun}{detail}. A single object, centered and fully "
            f"visible, drawn in a clean 16-bit pixel art style with sharp outlines and simple shading{glow}.{gray} "
            f"Plain flat light gray background.")


# ------------------------------------------------------------------------------------- driver
def load_roster(path: Path, only: list[str] | None) -> list[dict]:
    entries = json.loads(path.read_text(encoding="utf-8"))
    return [e for e in entries if not only or e["slug"] in only]


# what a re-rolled plan part invalidates: plan keys, the images drawn from them
REROLL = {
    "particle": (["particle"], ["particles/particle.png"], []),
    "special_attack": (["special_attack", "special_voices"], ["specials/ultimate.png"], ["ultimate"]),
    "special_moves": (["special_moves", "special_voices"], [], ["special"]),
    "catchphrase": (["catchphrase", "voice"], [], []),
}


def reroll(char_dir: Path, parts: list[str]) -> None:
    path = char_dir / "plan.json"
    if not path.exists():
        return
    plan = json.loads(path.read_text(encoding="utf-8"))
    for part in parts:
        keys, files, frames = REROLL[part]
        for key in keys:
            plan.pop(key, None)
        for file in files:
            (char_dir / file).unlink(missing_ok=True)
        state_path = char_dir / "frames" / "state.json"
        if frames and state_path.exists():
            state = json.loads(state_path.read_text(encoding="utf-8"))
            for name in [k for k in state["frames"] if any(k == f or k.startswith(f + "_") for f in frames)]:
                state["frames"].pop(name)
                (char_dir / "frames" / f"{name}.png").unlink(missing_ok=True)
            state_path.write_text(json.dumps(state, indent=2, ensure_ascii=False), encoding="utf-8")
    path.write_text(json.dumps(plan, indent=2, ensure_ascii=False), encoding="utf-8")


def portable(plan: dict) -> dict:
    """The paths in a saved plan are absolute paths of the machine that made it: re-based onto this checkout."""
    def rebase(path: str) -> str:
        parts = Path(path).parts
        return str(HERE.joinpath(*parts[parts.index("sprite_forge") + 1:])) if "sprite_forge" in parts else path
    plan = dict(plan)
    plan["photos"] = [rebase(p) for p in plan.get("photos", [])]
    plan["faces"] = [rebase(p) for p in plan.get("faces", [])]
    if plan.get("voice"):
        plan["voice"] = rebase(plan["voice"])
    return plan


def run_batch(entries: list[dict], plan_only: bool = False, redo: list[str] = (), rerolled: list[str] = (),
              use_plan: bool = False) -> list[str]:
    """Returns the slugs that failed."""
    plans, failed = {}, []
    if comfy.server_up():
        comfy.free_models()   # the LLM needs the card now
    print(f"=== Phase 1: LLM, photos and voice for {len(entries)} character(s) ===", flush=True)
    for e in entries:
        slug = e.get("slug") or slugify(e["description"])
        refs = Path(e["refs"]) if e.get("refs") else REFERENCES_DIR / slug
        print(f"[{slug}] planning", flush=True)
        if rerolled:
            reroll(CHARACTERS_DIR / slug, list(rerolled))
        if use_plan:   # a machine without the LLM (the server): the plan made elsewhere
            plans[slug] = portable(json.loads((CHARACTERS_DIR / slug / "plan.json").read_text(encoding="utf-8")))
            continue
        try:   # one character that fails does not cost the others of the batch
            plans[slug] = planner.make_plan(e["description"], e["seed"], CHARACTERS_DIR / slug, refs)
            if plans[slug].get("photos") and not plans[slug].get("look"):
                look = vlm.describe(plans[slug]["photos"])
                if look:
                    plans[slug]["look"] = look
                    (CHARACTERS_DIR / slug / "plan.json").write_text(json.dumps(plans[slug], indent=2, ensure_ascii=False), encoding="utf-8")
        except Exception:
            failed.append(slug)
            plans.pop(slug, None)
            print(f"[{slug}] FAILED", flush=True)
            traceback.print_exc()
    if plan_only or not plans:
        return failed
    print("=== Phase 2: images (SDXL) ===", flush=True)
    comfy.ensure_server()
    comfy.free_models()
    for slug, plan in plans.items():
        print(f"[{slug}] drawing", flush=True)
        try:
            character = Character(slug, plan)
            if redo:
                character.redo(list(redo))
            character.build()
        except Exception:
            failed.append(slug)
            print(f"[{slug}] FAILED", flush=True)
            traceback.print_exc()
        comfy.free_models()
    return failed


def main() -> None:
    for stream in (sys.stdout, sys.stderr):   # a redirected console is cp1251 on Windows and the plan texts are not
        stream.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(description="Generate a complete character package with SDXL.")
    parser.add_argument("description", nargs="?")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--slug")
    parser.add_argument("--refs")
    parser.add_argument("--roster")
    parser.add_argument("--only", help="comma-separated slugs of the roster")
    parser.add_argument("--plan-only", action="store_true")
    parser.add_argument("--use-plan", action="store_true", help="take characters/<slug>/plan.json as it is (no LLM, no web)")
    parser.add_argument("--redo", default="", help="frame names or prefixes to draw again, comma-separated")
    parser.add_argument("--reroll", default="", help="plan parts to ask the LLM for again: " + ", ".join(REROLL))
    args = parser.parse_args()
    redo = [x for x in args.redo.split(",") if x]
    rerolled = [x for x in args.reroll.split(",") if x]
    if any(x not in REROLL for x in rerolled):
        parser.error(f"--reroll takes: {', '.join(REROLL)}")
    if args.roster:
        entries = load_roster(Path(args.roster), args.only.split(",") if args.only else None)
    elif args.description and args.seed is not None:
        entries = [{"slug": args.slug, "description": args.description, "seed": args.seed, "refs": args.refs}]
    else:
        parser.error("give a description and --seed, or --roster")
    failed = run_batch(entries, args.plan_only, redo, rerolled, args.use_plan)
    if failed:
        print("Failed: " + ", ".join(failed), flush=True)
        sys.exit(1)


if __name__ == "__main__":
    main()
