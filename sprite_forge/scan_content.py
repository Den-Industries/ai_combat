"""Scan every archived character's generated text (catchphrase, particle
theme, special attack, special moves) against the content guard patterns and
report duplicates. Read-only."""
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import llm_flavor

CHARACTERS = Path(__file__).resolve().parent / "characters"
bad = False
for pkg_path in sorted(CHARACTERS.glob("*/character_package.json")):
    if pkg_path.parent.name == "legacy":
        continue
    pkg = json.loads(pkg_path.read_text(encoding="utf-8"))
    items = [("catchphrase", pkg.get("catchphrase", "")), ("particle_theme", pkg.get("particle_theme", ""))]
    sa = pkg.get("ultimate") or {}
    items.append(("ultimate", f"{sa.get('name', '')} {sa.get('pose_description', '')}"))
    names = []
    for i, m in enumerate(pkg.get("specials", [])):
        items.append((f"move_{i}", f"{m['name']} {m.get('pose_description', '')}"))
        names.append(m["name"].strip().lower())
    for label, text in items:
        for pat_name, pat in (("unsafe", llm_flavor._UNSAFE_PATTERN), ("derogatory", llm_flavor._DEROGATORY_PATTERN)):
            if pat.search(text):
                bad = True
                print(f"[{pkg_path.parent.name}] {label}: {pat_name}: {text[:120]}")
    dupes = {n for n in names if names.count(n) > 1}
    if dupes:
        bad = True
        print(f"[{pkg_path.parent.name}] duplicate move names: {sorted(dupes)}")
print("FLAGGED" if bad else "clean")
