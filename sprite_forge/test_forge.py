"""Fast regression tests for the deterministic parts of the pipeline (no ComfyUI, no LLM).

Run: python test_forge.py
"""
import json
import re
import sys
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parent))

import character_spec as cs
import llm_flavor
import sprites


def _blob(size, boxes, color=(200, 50, 50), alpha=255):
    arr = np.zeros((size, size, 4), np.uint8)
    for x0, y0, x1, y1 in boxes:
        arr[y0:y1, x0:x1] = (*color, alpha)
    return Image.fromarray(arr, "RGBA")


# ------------------------------------------------------------------------------------ LLM text
def test_clean_catchphrase():
    assert llm_flavor.clean_catchphrase('Chad: "Let\'s settle this, pretty boy.') == "Let's settle this, pretty boy."
    assert llm_flavor.clean_catchphrase('"Бери меня, братва!"\nпояснение') == "Бери меня, братва!"
    assert llm_flavor.clean_catchphrase("Warning: you will lose") == "Warning: you will lose"
    assert llm_flavor.clean_catchphrase("Riiiiiiiiidium!") == "Riidium!"


def test_content_guard():
    unsafe = llm_flavor._UNSAFE_PATTERN
    assert unsafe.search("Assassination Threat") and unsafe.search("a school shooting")
    assert not unsafe.search("repulsor rays shooting from his gauntlets")
    assert llm_flavor._DEROGATORY_PATTERN.search("Tower of Lies")
    assert not llm_flavor._DEROGATORY_PATTERN.search("Tower of Light")
    text = "He led the group until his assassination in 2025. He wrote several books."
    out = llm_flavor._strip_unsafe_context(text)
    assert "assassination" not in out.lower() and "wrote several books" in out


def test_second_person_fallback():
    pattern = llm_flavor._SECOND_PERSON_PATTERN
    assert pattern.search("grabs the opponent by the collar")
    assert not pattern.search("raises both arms, muscles bulging")


def test_particle_text_checks():
    ok = llm_flavor._acceptable_particle_text
    assert ok("A small yellow lightning bolt, glowing")
    assert not ok("A fur-covered snowball")                      # drawn as an animal
    assert not ok("A gorilla-shaped cushion", {"gorilla"})       # names the character's species
    assert not ok("A shard of glass 碎片")                       # not plain English
    assert not ok("Hat body, ribbon, stars, number \"47\"")       # lettering is not drawable
    assert not ok("a red banner with a slogan")
    assert llm_flavor._GARMENT_NOUN.search("MAGA Hat") and not llm_flavor._GARMENT_NOUN.search("lightning bolt")
    assert llm_flavor._description_words("Cool gorilla in sunglasses") >= {"gorilla", "sunglasses"}
    bare = llm_flavor._BARE_GENERIC_NOUN
    assert bare.match("orb") and bare.match("a beam") and not bare.match("repulsor beam")
    assert llm_flavor._ABSTRACT_HEAD_NOUN.search("Gray Aura") and llm_flavor._ABSTRACT_HEAD_NOUN.search("Rally cry")
    assert not llm_flavor._ABSTRACT_HEAD_NOUN.search("lightning bolt")


def test_generic_projectiles_are_rejected():
    ok = lambda n: llm_flavor._usable_projectile(n, set())
    assert ok("briefcase") and ok("straw broom") and ok("lightning bolt") and ok("microphone")
    for bad in ("Power pearl", "metal disc", "Rally Wristband", "energy orb", "Speech Bubble", "Rally Cry", "MAGA Hat"):
        assert not ok(bad), bad


def test_named_items_must_occur_in_the_text():
    assert llm_flavor._occurs_in("шапка-ушанка", "Русский алкоголик в шапке ушанке")
    assert llm_flavor._occurs_in("orange vest", "Street sweeper in an orange vest")
    assert not llm_flavor._occurs_in("red hoodie", "Gigachad")      # an invention is rejected


# ---------------------------------------------------------------------------------- character spec
def test_spec_gender_and_named_items():
    raw = {"gender": "female", "age": "very old", "face": "stern face", "top_color": "red", "top_item": "jacket",
           "headwear": "none", "accessories": []}
    spec = cs.validate_spec(raw, "Russian male alcoholic in a fur hat", None, False, False, ["fur hat, plain hat"])
    assert spec["gender"] == "male", "explicit text beats the LLM's guess"
    assert spec["age"] == "old"
    assert "fur hat" in spec["headwear"], "a garment the user named must be on the sheet"
    prose = cs.describe_character(spec, "Russian male alcoholic in a fur hat", False)
    assert "an old man" in prose and "fur hat" in prose and "red jacket" in prose, prose
    mono = cs.validate_spec({}, "Gigachad, black and white", None, False, True, [], grounded=True,
                            guess_gender=lambda d: "male")
    assert "gray," not in cs.describe_character(mono, "Gigachad", False), "a color without a garment is dropped"


def test_spec_nonhuman_and_monochrome():
    spec = cs.validate_spec({"gender": "male", "top_color": "red", "top_item": "hoodie", "hair": "red hair"},
                            "Pikachu", None, True, False, [])
    assert spec["gender"] == "none" and spec["top_item"] == ""
    mono = cs.validate_spec({"top_color": "red", "top_item": "red hoodie", "hair": "red hair"},
                            "Gigachad, black and white", None, False, True, [], guess_gender=lambda d: "male")
    assert mono["top_color"] == "gray" and "red" not in mono["hair"]


def test_gender_cue_from_context_pronouns():
    assert cs.detect_gender("Pikachu", "It is a mouse. It has a tail.") is None
    assert cs.detect_gender("Charlie Kirk", "He founded a group. His books sold well. He hosts a show.") == "male"
    assert cs.detect_gender("A queen", None) == "female"


def test_garment_color_measurement_and_drift():
    with tempfile.TemporaryDirectory() as d:
        path = Path(d, "fig.png")
        arr = np.zeros((200, 100, 4), np.uint8)
        arr[0:25, 30:70] = (60, 40, 20, 255)         # dark brown hat
        arr[25:100, 20:80] = (200, 40, 40, 255)      # red top      (one connected figure)
        arr[100:170, 25:75] = (30, 60, 140, 255)     # blue trousers
        arr[170:200, 25:75] = (20, 20, 20, 255)      # black boots
        Image.fromarray(arr, "RGBA").save(path)
        got = cs.measure_garment_colors(path)
        assert got["top"] == "red" and got["bottom"] == "blue" and got["footwear"] == "black", got
        orange, lighter = Path(d, "o.png"), Path(d, "l.png")
        arr[100:170, 25:75] = (230, 130, 30, 255)
        Image.fromarray(arr, "RGBA").save(orange)
        arr[100:170, 25:75] = (60, 100, 200, 255)
        Image.fromarray(arr, "RGBA").save(lighter)
        expected = cs.measure_band_rgb(path)
        assert cs.color_drift(expected, orange) == ["bottom color drifted"]
        assert cs.color_drift(expected, lighter) == []
        charcoal, navy = Path(d, "c.png"), Path(d, "n.png")
        arr[100:170, 25:75] = (45, 55, 70, 255)
        Image.fromarray(arr, "RGBA").save(charcoal)
        arr[100:170, 25:75] = (20, 50, 170, 255)
        Image.fromarray(arr, "RGBA").save(navy)
        assert cs.color_drift(cs.measure_band_rgb(charcoal), navy) == ["bottom color drifted"]


def test_align_on_canvas():
    frame = _blob(200, [(0, 40, 60, 160)])             # a figure stuck to the left edge, feet at y=160
    out = sprites.align_on_canvas(frame, lift=0.0)
    ys, xs = np.where(np.array(out.getchannel("A")) >= sprites.ALPHA_KEEP)
    assert abs(xs.mean() - 100) <= 1, "centered horizontally"
    assert ys.max() == round(200 * sprites.BASELINE) - 1 + 1 or abs(ys.max() - 200 * sprites.BASELINE) <= 1
    air = sprites.align_on_canvas(frame, lift=None)
    assert np.array(air.getchannel("A"))[40:160].any(), "a jump keeps its height"
    shifted = sprites.align_on_canvas(_blob(200, [(150, 180, 199, 199)]), lift=0.0)   # must not crash on offsets
    assert shifted.size == (200, 200)
    kick = _blob(200, [(90, 30, 110, 190), (110, 100, 199, 112)])     # a long kick: centring the figure would push the foot out of the cell
    out = sprites.align_on_canvas(kick, lift=None)
    ys, xs = np.where(np.array(out.getchannel("A")) >= sprites.ALPHA_KEEP)
    assert xs.max() == 199 or xs.max() <= 198, "inside"
    assert xs.max() - xs.min() >= 99, "the whole kick is kept"
    tall = sprites.align_on_canvas(_blob(200, [(60, 0, 140, 199)]), lift=0.0, scale=1.3)   # scaled up past the cell: made smaller, not cut
    ys, xs = np.where(np.array(tall.getchannel("A")) >= sprites.ALPHA_KEEP)
    assert ys.min() >= 0 and ys.max() <= 199 and ys.max() - ys.min() >= 150


def test_palette_lock_snaps_to_reference():
    with tempfile.TemporaryDirectory() as d:
        figure, frame, sheet = Path(d, "fig.png"), Path(d, "frame.png"), Path(d, "sheet.png")
        arr = np.zeros((64, 64, 4), np.uint8)
        arr[:, :32] = (20, 90, 100, 255)
        arr[:, 32:] = (200, 120, 30, 255)
        Image.fromarray(arr, "RGBA").save(figure)
        off = np.zeros((64, 64, 4), np.uint8)
        off[8:56, 8:56] = (35, 60, 160, 255)         # a blue that is not in the reference palette
        Image.fromarray(off, "RGBA").save(frame)
        look = sprites.reference_look(figure)
        sprites.make_sheet([frame], look, sheet, lifts=[None])
        im = np.array(Image.open(sheet).convert("RGBA"))
        assert im.shape[0] == im.shape[1] == sprites.UPSCALE_TO
        px = im[sprites.UPSCALE_TO // 2, sprites.UPSCALE_TO // 2]
        reference_colors = {tuple(min(255, c * look.gain) for c in rgb) for rgb in ((20, 90, 100), (200, 120, 30))}
        assert min(sum(abs(int(a) - b) for a, b in zip(px[:3], c)) for c in reference_colors) < 60, (px, look.gain)


def test_monochrome_and_signature_color():
    assert sprites.is_monochrome_description("Gigachad, black and white, monochrome, grayscale")
    assert not sprites.is_monochrome_description("Pikachu")
    with tempfile.TemporaryDirectory() as d:
        path = Path(d, "x.png")
        _blob(32, [(4, 4, 28, 28)]).save(path)
        sprites.desaturate_png(path)
        px = np.array(Image.open(path))
        assert px[10, 10, 0] == px[10, 10, 1] == px[10, 10, 2] and px[10, 10, 3] == 255 and px[0, 0, 3] == 0
        gray = Path(d, "g.png")
        arr = np.full((100, 100, 4), (140, 140, 140, 255), np.uint8)
        arr[0:2, 0:5] = (100, 200, 90, 255)  # a few stray green pixels
        Image.fromarray(arr, "RGBA").save(gray)
        color = sprites.signature_color(gray)
        r, g, b = (int(color[i:i + 2], 16) for i in (1, 3, 5))
        assert max(r, g, b) - min(r, g, b) < 12, color


# ------------------------------------------------------------------------------------ poses, Klein
def test_frame_boxes_of_a_strip():
    with tempfile.TemporaryDirectory() as d:
        strip = Image.new("RGBA", (512, 256), (0, 0, 0, 0))
        ImageDraw.Draw(strip).rectangle([10, 20, 60, 200], fill=(200, 0, 0, 255))
        ImageDraw.Draw(strip).rectangle([256 + 100, 40, 256 + 240, 250], fill=(0, 200, 0, 255))
        strip.save(Path(d, "s.png"))
        assert sprites.frame_boxes(Path(d, "s.png")) == [[10, 20, 61, 201], [100, 40, 241, 251]]


def test_knees_of_idle_and_land_bend_forward():
    import poses
    ppi = poses.ppi
    for pose in poses.idle_poses() + poses.land_poses() + poses.step_poses(True) + poses.step_poses(False):
        for hip, knee, ankle in ((ppi.RHIP, ppi.RKNEE, ppi.RANKLE), (ppi.LHIP, ppi.LKNEE, ppi.LANKLE)):
            p = pose.points
            thigh = (p[knee][0] - p[hip][0], p[knee][1] - p[hip][1])
            shin = (p[ankle][0] - p[knee][0], p[ankle][1] - p[knee][1])
            assert thigh[0] * shin[1] - thigh[1] * shin[0] >= 0, f"{pose.name}: a knee bent backwards"


def test_the_knocked_down_ragdoll_falls_and_lies_on_the_floor():
    import poses
    import ragdoll
    frames = ragdoll.simulate_fall(poses.ragdoll_pose().points, floor=470.0)
    assert len(frames) > 40 and all(len(f) == len(ragdoll.SKELETON) for f in frames)
    for f in frames:
        assert all(y <= 470.0 for _, _, y in f), "no bone goes through the floor"
    assert frames[0][1][2] < 150 and frames[-1][1][2] > 350, "the torso is thrown from the air and ends near the floor"
    assert abs(frames[-1][1][0]) > 0.8, "it has turned over"


def test_inbetween_frames_follow_the_skeleton_between_two_poses():
    import poses
    import puppet
    a, b = poses.all_poses()["jab_1"].points, poses.all_poses()["jab_2"].points
    mid = puppet.between_points(a, b, 0.5)
    assert mid[poses.ppi.RWRIST][0] > a[poses.ppi.RWRIST][0] and mid[poses.ppi.RWRIST][0] < b[poses.ppi.RWRIST][0]
    figure = Image.new("RGBA", (poses.CANVAS, poses.CANVAS), (0, 0, 0, 0))
    ImageDraw.Draw(figure).rectangle([200, 60, 300, 440], fill=(200, 60, 60, 255))
    bent = puppet.inbetween(figure, a, mid)
    assert bent.size == figure.size and bent.getchannel("A").getbbox() is not None


def test_loudness_brings_quiet_and_loud_sounds_to_one_level():
    import loudness
    rate = loudness.RATE
    tone = np.sin(2 * np.pi * 440 * np.arange(rate) / rate)
    levels = []
    from scipy.io import wavfile
    with tempfile.TemporaryDirectory() as d:
        for gain in (0.01, 0.9):
            path = Path(d, f"t{gain}.wav")
            wavfile.write(str(path), rate, (tone * gain * 32767).astype(np.int16))
            out = loudness.normalize(path, Path(d, f"n{gain}.wav"))
            samples = loudness.decode(out)
            levels.append(loudness.level_db(samples))
            assert np.abs(samples).max() <= 10 ** (loudness.PEAK_DB / 20) + 0.01, "no peak above the ceiling"
    assert abs(levels[0] - levels[1]) < 2.0 and abs(levels[0] - loudness.TARGET_DB) < 3.0


def test_cyrillic_names_are_searched_for_sounds_as_latin():
    import character_sounds
    assert character_sounds.latin("Папич") == "Papich" and character_sounds.latin("Стример Папич") == "Streamer Papich".replace("Streamer", "Strimer")
    queries = character_sounds.sound_queries(["Стример Папич", "Streamer Papich"])
    assert queries[0] == "Стример Папич" and "Strimer Papich" in queries and "Papich" in queries


def test_poses_are_complete():
    import poses
    run = poses.run_poses()
    assert len(run) == 8
    attacks = poses.attack_poses()
    assert {k: len(v) for k, v in attacks.items()} == {"jab": 2, "hook": 3, "low_kick": 2, "high_kick": 3}
    air, utility = poses.air_poses(), poses.utility_poses()
    assert {k: len(v) for k, v in air.items()} == {"air": 3}
    assert {k: len(v) for k, v in utility.items()} == {"utility": 4, "hit": 2}
    groups = poses.sheet_groups()
    assert list(groups) == list(poses.SHEETS) and sum(len(g) for g in groups.values()) == 8 + 10 + 3 + 6
    assert all(len(g) <= 8 for g in groups.values()), "a sheet holds at most eight frames (4 x 2 cells of 384)"
    assert len(poses.all_poses()) == 8 + 10 + 3 + 6
    for pose in [p for seq in groups.values() for p in seq]:
        assert len(pose.points) == 18 and pose.text, pose.name
        assert poses.action_of(pose), pose.name
    for pose in run:   # the hand-drawn skeletons come both ways round and are mirrored to face right
        nose, neck = pose.points[0], pose.points[1]
        assert nose is None or neck is None or nose[0] >= neck[0], f"{pose.name} must face right"
    side = poses.side_pose()
    assert side[poses.ppi.RANKLE][1] <= poses.CANVAS * 0.95, "a grounded pose stands on the baseline"
    assert poses.animation_name(poses.Pose("run_3", side, "")) == "run" and poses.animation_name(poses.Pose("crouch", side, "")) == "crouch"
    assert "an animation of" in poses.sheet_action(groups["run"]) and "different poses" in poses.sheet_action(groups["utility"])
    with tempfile.TemporaryDirectory() as d:
        path = poses.render_mannequin(run[0].points, Path(d, "m.png"))
        assert Image.open(path).size == (poses.CANVAS, poses.CANVAS)


def test_puppet_warp_bends_the_figure_where_the_skeleton_goes():
    import poses
    import puppet
    rest = poses.side_pose(**poses.STANCE)
    size = 256
    figure = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    ImageDraw.Draw(figure).rectangle([100, 40, 150, 230], fill=(200, 60, 60, 255))
    same = puppet.pose(figure, rest, rest)
    assert np.abs(np.array(same).astype(int) - np.array(figure).astype(int)).max() <= 3, "the rest pose is the picture itself"
    idle = poses.idle_poses(12)
    assert len(idle) == 12 and idle[0].points != idle[6].points
    low, tall = idle[6].points, idle[0].points
    assert low[poses.ppi.NECK][1] > tall[poses.ppi.NECK][1], "the body sinks into the breath"
    planted = puppet.plant(low, rest)
    assert abs(planted[poses.ppi.RANKLE][0] - rest[poses.ppi.RANKLE][0]) < poses.CANVAS * 0.1
    assert max(planted[poses.ppi.RANKLE][1], planted[poses.ppi.LANKLE][1]) == max(rest[poses.ppi.RANKLE][1], rest[poses.ppi.LANKLE][1])
    bent = puppet.pose(figure, rest, puppet.plant(low, rest))
    assert bent.getchannel("A").getbbox() is not None
    arm = puppet.bend(rest, "r_arm", 90, 0)
    assert arm[poses.ppi.RELBOW] != rest[poses.ppi.RELBOW] and arm[poses.ppi.RSHOULDER] == rest[poses.ppi.RSHOULDER]


def test_sdxl_workflow_is_wired():
    import sdxl
    wf = sdxl.workflow("pose", 5, 768, 512, [("d.png", sdxl.DEPTH, 0.9, 0.85)], ["a.png", "b.png", "c.png"],
                       sdxl.Settings(cfg=7.0, negative="bad", checkpoint=sdxl.BASE, ip_weight_type="linear"))
    # the references are one batch (a -> a+b -> +c) and the IP-Adapter reads the last link
    assert wf["refbatch1"]["inputs"]["image1"] == ["ref", 0] and wf["refbatch2"]["inputs"]["image1"] == ["refbatch1", 0]
    assert wf["ip"]["inputs"]["image"] == ["refbatch2", 0]
    # the ControlNet acts for the first 85 % of the steps; the sampler takes the CFG and the negative prompt
    assert wf["apply0"]["inputs"]["end_percent"] == 0.85 and wf["apply0"]["inputs"]["strength"] == 0.9
    assert wf["sampler"]["inputs"]["cfg"] == 7.0 and wf["neg"]["inputs"]["text"] == "bad"
    assert wf["latent"]["inputs"]["width"] == 768 and wf["ckpt"]["inputs"]["ckpt_name"] == sdxl.BASE
    plain = sdxl.workflow("x", 1, 512, 512, [], None, sdxl.Settings())
    assert "ip" not in plain and "apply0" not in plain


def test_colour_contract_names_the_leaks():
    import sheet_prompts
    shares = {"dark blue": 0.55, "black": 0.2, "skin": 0.08, "red": 0.03, "white": 0.02}
    bands = {"top": "dark blue", "bottom": "dark blue", "footwear": "black"}
    accents = sheet_prompts.accent_colours(shares, bands)
    assert accents == ["red", "white"]
    never = sheet_prompts.deterministic(shares, bands, {})["never"]
    assert "red sleeves" in never and "white arms" in never and "dark blue sleeves" not in never
    # a colour that IS the garment colour of a band is never forbidden on that band
    never = sheet_prompts.deterministic({"red": 0.5, "white": 0.03}, {"top": "red", "bottom": "blue"}, {})["never"]
    assert "red sleeves" not in never and "white sleeves" in never


def test_forge_helpers():
    import forge
    assert forge.slugify("Iron man from marvel") == "iron_man_from_marvel"
    plain = forge.particle_prompt("broom", "long wooden handle, bundle of straw bristles", "yellow")
    assert "a broom: long wooden handle" in plain and "glowing" not in plain and "yellow" not in plain
    energy = forge.particle_prompt("lightning bolt", "jagged zigzag shape", "yellow")
    assert "a yellow lightning bolt" in energy and "glowing with energy" in energy
    assert not re.search(r"\bred\b", forge.particle_prompt("blue energy blast", "", "red"))   # names its color
    assert "an apple" in forge.particle_prompt("apple", "", None)
    assert "shades of gray" in forge.particle_prompt("apple", "", None, grayscale=True)


def test_make_monochrome():
    import forge
    with tempfile.TemporaryDirectory() as d:
        root = Path(d)
        (root / "frames").mkdir()
        (root / "portrait").mkdir()
        _blob(64, [(8, 8, 56, 56)]).save(root / "frames" / "move_0.png")
        _blob(64, [(8, 8, 56, 56)]).save(root / "portrait" / "portrait.png")
        character = forge.Character.__new__(forge.Character)
        character.dir, character.frames = root, root / "frames"
        assert character.make_monochrome() == 2
        px = np.array(Image.open(root / "portrait" / "portrait.png"))
        assert px[20, 20, 0] == px[20, 20, 1] == px[20, 20, 2] and px[20, 20, 3] == 255 and px[0, 0, 3] == 0


def test_ragdoll_parts_are_cut_at_the_size_of_the_picture():
    import poses
    import ragdoll
    pose = poses.ragdoll_pose()
    with tempfile.TemporaryDirectory() as d:
        for side in (512, 1024):   # SDXL draws the T-pose at 1024, the rig is on the 512 canvas
            body = poses.render_mask(pose.points, Path(d, "mask.png")) and Image.open(Path(d, "mask.png")).convert("L").resize((side, side))
            figure = Image.new("RGBA", (side, side), (0, 0, 0, 0))
            figure.paste(Image.new("RGBA", (side, side), (200, 80, 80, 255)), mask=body.point(lambda v: 255 if v > 40 else 0))
            manifest = ragdoll.export_ragdoll_parts(figure, pose.points, Path(d, f"out{side}"))
            assert len(manifest) == 10, (side, sorted(manifest))


def test_package_paths_are_relative_to_the_character_folder():
    import forge
    character = forge.Character.__new__(forge.Character)
    character.dir = Path(tempfile.gettempdir()) / "forge_test_character"
    assert character.rel(character.dir / "animations" / "idle" / "spritesheet.png") == "animations/idle/spritesheet.png"
    assert set(forge.WARPED) == {"idle", "land", "step_forward", "step_back"} and all(name in poses_names() for name in forge.WARPED)
    assert len(forge.SPECIAL_SLOTS) == len(__import__("llm_flavor").SPECIAL_ROLES)


def poses_names() -> set:
    import poses
    return {poses.animation_name(p) for group in (poses.idle_poses(), poses.land_poses(), poses.step_poses(True), poses.step_poses(False)) for p in group}


if __name__ == "__main__":
    tests = [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_") and callable(f)]
    for name, fn in tests:
        fn()
        print(f"ok  {name}")
    print(f"{len(tests)} tests passed")
