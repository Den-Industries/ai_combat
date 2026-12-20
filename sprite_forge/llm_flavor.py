"""Local LLM (Qwen2.5 7B via Ollama) integration: signature catchphrases
grounded on real Wikipedia text (same idea as reference_lookup.py's image
grounding, but for text), unique special-attack concepts, and a matching
projectile/particle theme per character.

Runs strictly before the ComfyUI image pipeline for a given character, never
alongside it - Ollama and ComfyUI never need to share VRAM at the same time,
which is what actually makes a 4GB-class local LLM workable on a 6GB card.
"""
import contextlib
import json
import os
import re
import sys
import urllib.parse
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from reference_lookup import _get_json, _wikipedia_title

OLLAMA_HOST = os.environ.get("SPRITE_OLLAMA", "http://127.0.0.1:11434")   # a bigger model on the server through a tunnel
# SPRITE_FORGE_LLM_CPU=1 runs the model on the CPU instead of the GPU: slower,
# but it lets an LLM call happen while ComfyUI is busy with an unrelated job
# (the whole project is built around the 6GB card never holding both at once).
_LLM_OPTIONS = {"num_gpu": 0} if os.environ.get("SPRITE_FORGE_LLM_CPU") else {}
MODEL = os.environ.get("SPRITE_LLM_MODEL", "qwen2.5:7b-instruct")   # the server runs a bigger one (bots_design)


_KEEP_ALIVE = "10s"


@contextlib.contextmanager
def llm_session():
    """Keep the model resident for a burst of LLM calls (a stage that makes a dozen
    of them reloads it from disk every time otherwise - ~15 s each on this card), and
    evict it the moment the burst ends so ComfyUI gets the VRAM back."""
    global _KEEP_ALIVE
    previous, _KEEP_ALIVE = _KEEP_ALIVE, "10m"
    try:
        yield
    finally:
        _KEEP_ALIVE = previous
        try:
            req = urllib.request.Request(
                f"{OLLAMA_HOST}/api/generate", data=json.dumps({"model": MODEL, "keep_alive": 0}).encode("utf-8"),
                headers={"Content-Type": "application/json"})
            urllib.request.urlopen(req, timeout=30).read()
        except Exception:
            pass  # the 10s default keep-alive will evict it anyway


def _chat_once(prompt: str, temperature: float) -> str:
    payload = {
        "model": MODEL,
        "prompt": prompt,
        "stream": False,
        "think": False,   # a reasoning model (gemma4, qwen3.x on the server) answers at once: the plan asks for facts, not for thought
        "options": {"temperature": temperature, **_LLM_OPTIONS},
        # Ollama's own default keeps a model resident in VRAM for 5 minutes
        # after its last call - long enough to still be loaded when the
        # ComfyUI stages that follow in the same run need that same VRAM,
        # which is exactly the concurrent-load case this project is built to
        # avoid on a 6GB card (see module docstring). A short keep_alive
        # evicts it promptly instead, at the cost of a cheap reload if two
        # LLM calls happen to land more than a few seconds apart.
        "keep_alive": _KEEP_ALIVE,
    }
    req = urllib.request.Request(
        f"{OLLAMA_HOST}/api/generate",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=420) as resp:
        data = json.loads(resp.read())
    return data["response"].strip().strip('"').strip()


# Themes that must never reach a generated character, whoever it is. Real
# people end up in the roster (a Wikipedia article can cover how someone died,
# and the model then builds a "special move" out of it - a grab called
# "Assassination Threat" for a man who was actually assassinated), and a
# family-friendly fighting game has no use for any of these anyway. The check
# is on the OUTPUT, in code: telling the model not to mention a word in the
# prompt only raises that word's probability, and the model does not reliably
# obey negations (see generate_particle_theme / enrich_description for the
# same lesson twice already).
_UNSAFE_PATTERN = re.compile(
    r"\w*(?:assassinat|murder|suicid|gunshot|(?:mass|school)\s+shooting|shot\s+dead|firing\s+squad|"
    r"public\s+execution|lynch|massacre|genocide|terroris|\brape)\w*",
    re.IGNORECASE,
)


def _chat(prompt: str, temperature: float = 0.9) -> str:
    return _chat_once(prompt, temperature)


# Terms that are fine in a villain's backstory but not in a move the game
# attributes to a real person (the model likes "Tower of Lies" for a
# politician); only the special-move lists are checked against this.
_DEROGATORY_PATTERN = re.compile(
    r"\b(?:lies|lying|liar|fraud|corrupt\w*|criminal|traitor|nazi|fascis\w*|racist|terrorist)\b",
    re.IGNORECASE,
)


def _chat_safe(prompt: str, temperature: float = 0.9, attempts: int = 3) -> str:
    """_chat with the content guard: regenerates when the output matches
    _UNSAFE_PATTERN, and as a last resort deletes the offending words."""
    out = ""
    for attempt in range(1, attempts + 1):
        out = _chat_once(prompt, temperature)
        if not _UNSAFE_PATTERN.search(out):
            return out
        print(f"  LLM output rejected by the content guard (attempt {attempt}/{attempts}): {out[:90]!r}")
    # never got a clean answer: drop the offending words rather than ship them
    return _UNSAFE_PATTERN.sub("", out)


def _parse_json_response(raw: str) -> dict:
    text = raw.strip()
    if text.startswith("```"):
        text = text.split("```", 2)[1]
        if text.startswith("json"):
            text = text[4:]
    return json.loads(text.strip())


def needs_translation(text: str) -> bool:
    return any(ord(ch) > 127 for ch in text)


def translate_to_english(character_description: str) -> str:
    """SD1.5's CLIP text encoder (unlike Qwen, which is genuinely
    multilingual) is trained almost entirely on English captions and has no
    reliable grip on Cyrillic or other non-Latin prompt text - a description
    that reads perfectly clearly to a Russian speaker still lands as near-
    noise once it reaches image generation. Seen for real: "Русский
    алкоголик в шапке ушанке" (an unambiguously masculine noun) still came
    out with a female reference image, because CLIP had nothing usable to
    condition gender on. Everything that actually conditions image
    generation (Wikipedia lookup, the locked description, particle/special-
    move theming) should run on this translated text instead of the raw
    input - except the catchphrase, which stays in the original language
    since a voice line in the character's own language is more in-character
    than translating that too.

    Skipped entirely for already-ASCII text (the common case) to avoid a
    pointless extra model call."""
    if not needs_translation(character_description):
        return character_description
    prompt = (
        f"The following text describes a person/character for a video game. "
        f"Translate it into English precisely and literally, preserving its exact "
        f"meaning - do not reinterpret it, do not invent unrelated traits, do not "
        f"substitute a different but loosely related concept or archetype (tested "
        f"failure case: a single-word occupation like \"Дворник\" - a person who "
        f"sweeps/cleans streets and yards - must not turn into an unrelated "
        f"archetype like \"beggar\" or \"vagrant\").\n\n"
        f"IMPORTANT: many languages (Russian included) mark the subject's gender "
        f"through noun/adjective endings in ways English does not (e.g. Russian "
        f"\"алкоголик\" is unambiguously a MALE alcoholic, but its literal English "
        f"translation \"alcoholic\" reads as gender-neutral - tested failure case: "
        f"translating it that way and dropping the gender produced a female image, "
        f"contradicting the original text). If the source text's grammar makes the "
        f"subject's gender unambiguous, make that explicit in the English output by "
        f"adding the word \"male\" or \"female\" - do not leave it implicit, since "
        f"an image generator has no access to the source language's grammar and "
        f"needs it spelled out. If the source text has no gender marking to begin "
        f"with (already-English text, or a genuinely gender-neutral description), "
        f"do not add one.\n\n"
        f"Text: {character_description}\n\n"
        f"Output ONLY the English translation, nothing else."
    )
    try:
        translated = _chat(prompt, temperature=0.2)
    except Exception:
        return character_description
    return translated or character_description


_CAST_MENTION_PATTERN = re.compile(
    r"\bvoiced?(?:\s+\w+){0,3}\s+by\b|\bvoice\s+actor|\bvoice\s+actress|\bportrayed\s+by\b|"
    r"\bplayed\s+by\b|\bperformed\s+by\b",
    re.IGNORECASE,
)


_UNSAFE_CLAUSE = re.compile(
    r",?\s*\b(?:until|after|following|before|since)\s+(?:his|her|their)\s+"
    r"(?:assassination|murder|death|killing)\b(?:\s+(?:in|on)\s+[\w ,]*?\d{4})?",
    re.IGNORECASE,
)


def _strip_unsafe_context(text: str) -> str:
    """Background text is fed into every flavor prompt, so a clause like "until
    his assassination in 2025" primes the model toward that theme in
    everything it writes (and the clause carries nothing a sprite needs).
    Cut the clause but keep the rest of the sentence - "served as executive
    director" is exactly the kind of fact the prompts want - then drop any
    sentence that still dwells on it."""
    text = _UNSAFE_CLAUSE.sub("", text)
    sentences = re.split(r"(?<=[.!?])\s+", text)
    return " ".join(x for x in sentences if not _UNSAFE_PATTERN.search(x))


def _strip_cast_mentions(text: str) -> str:
    """Wikipedia summaries of fictional characters/species routinely name
    real actors/voice actors in passing ("Pikachu has been primarily voiced
    in media by Ikue Ōtani") - the real person's own name/gender sits right
    next to the character's, and a 7B model reliably confuses the two even
    when explicitly warned against this exact sentence (tested: an in-prompt
    example naming this precise case didn't stop it from still outputting
    "female" for a character the article never genders at all). Stripping
    these sentences at the source removes the confusion instead of trying
    to out-prompt a model that won't reliably follow the instruction."""
    sentences = re.split(r"(?<=[.!?])\s+", text)
    kept = [s for s in sentences if not _CAST_MENTION_PATTERN.search(s)]
    return " ".join(kept)


def fetch_wikipedia_extract(*queries: str, max_chars: int = 1500) -> str | None:
    """The Wikipedia summary of the character: the queries in order (the request as the user wrote it first, in the Wikipedia of its language:
    "Папич" is an article of ru.wikipedia, its transliteration "Papič" is nothing in en.wikipedia), the first that finds an article wins."""
    from reference_lookup import wiki_host
    for query in dict.fromkeys(q for q in queries if q):
        title = _wikipedia_title(query)
        if not title:
            continue
        host = wiki_host(query)
        summary = _get_json(f"https://{host}/api/rest_v1/page/summary/{urllib.parse.quote(title)}")
        if (summary or {}).get("type") == "disambiguation":   # "Папич": a list of people and a village; the character is one of them
            title = _pick_meaning(host, title, queries)
            summary = _get_json(f"https://{host}/api/rest_v1/page/summary/{urllib.parse.quote(title)}") if title else None
        extract = (summary or {}).get("extract", "")
        extract = _strip_unsafe_context(_strip_cast_mentions(extract)) if extract else extract
        if extract:
            return extract[:max_chars]
    return None


def _pick_meaning(host: str, title: str, queries: tuple) -> str | None:
    """The article a disambiguation page means for this character: the language model picks it from the page's links, told the request and
    its translation (the translation usually says what the character is: "Streamer Papič")."""
    data = _get_json(f"https://{host}/w/api.php?action=query&prop=links&plnamespace=0&pllimit=60&format=json&titles={urllib.parse.quote(title)}")
    options = [l["title"] for page in ((data or {}).get("query", {}).get("pages", {}) or {}).values() for l in page.get("links", [])]
    if not options:
        return None
    listed = "\n".join(f"{i}. {o}" for i, o in enumerate(options, 1))
    answer = _chat_safe(f"A character for a fighting game is requested as: {' / '.join(q for q in queries if q)}.\n"
                        f"Which of these Wikipedia articles is about that character? Answer with the number only, 0 if none.\n{listed}", 0.0)
    m = re.search(r"\d+", answer or "")
    k = int(m.group()) if m else 0
    return options[k - 1] if 1 <= k <= len(options) else None


def enrich_description_from_wikipedia(character_description: str, context: str | None = None) -> str:
    """Fold a few concrete visual facts (gender, build, notable physical
    features) from the real Wikipedia text into the description used for
    image generation - the identity lock from photos alone isn't a
    hard constraint, and it visibly failed once already (a "Donald Trump"
    prompt, grounded only on headshot photos with no body/gender signal,
    came back as an unrelated woman). Text is a second, independent signal
    the model can't lose the way it can misweight a face crop.

    Deliberately light-touch: only add facts that are actually stated in the
    extract, and only ones a fighting-game sprite could visibly show (not
    biography/career details) - this augments the description, it doesn't
    rewrite it into something the user didn't ask for."""
    extract = context if context is not None else fetch_wikipedia_extract(character_description)
    if not extract:
        return character_description

    prompt = (
        f"Real background text about a character:\n\n{extract}\n\n"
        f"Most Wikipedia summaries like this one are pure biography (career, dates, titles) with "
        f"no physical description at all - that is the common case, not an edge case.\n\n"
        f"Extract ONLY these, and ONLY if directly supported by the text above:\n"
        f'1. Gender - ONLY from pronouns that refer to the character THEMSELVES (he/him -> '
        f'"male", she/her -> "female"). Text about a species/franchise/fictional character '
        f"routinely also names real people in passing - voice actors, writers, directors, "
        f"co-creators - whose own gender is irrelevant here even if the text uses gendered "
        f"pronouns or clearly gendered names for THEM (tested failure case: \"Pikachu has been "
        f"voiced by Ikue Ōtani\" names a real actress, but says nothing about Pikachu's own "
        f"gender, which this text never states at all - Pikachu must get nothing here, not "
        f"\"female\"). If the text calls the character \"it\", or never genders the character "
        f"itself at all, output nothing for this.\n"
        f"2. Any OTHER physical/visual trait (hair, build, notable feature) but ONLY if the text "
        f"explicitly states it about the character in those words - not something you separately "
        f"know about this person or character, not a guess, not a stereotype.\n\n"
        f"It is normal and expected for this to come back mostly or entirely empty - that means "
        f"the text had no such facts, which is common, not a failure. Do not fill gaps with "
        f"outside knowledge. Output ONLY a short comma-separated phrase (under 15 words, empty "
        f"string if nothing qualifies) - no labels, no explanation, no sentences."
    )
    facts = _chat(prompt, temperature=0.1)
    if not facts or len(facts) > 300:
        return character_description

    # The model unreliably hallucinates a gender from its own outside
    # knowledge even when explicitly told not to and even when the source
    # text has no gendered pronoun for the character at all - confirmed on
    # Pikachu, whose own extract only ever says "it", yet "female" came back
    # every time regardless of how the instruction above was worded.
    # Instead of trying to out-prompt that, verify independently in code:
    # strip any gender the model claimed unless the raw extract actually
    # contains a matching pronoun somewhere.
    facts = _drop_unsupported_gender(facts, extract)
    if not facts:
        return character_description
    return f"{character_description}, {facts}"


def _drop_unsupported_gender(facts: str, source_text: str) -> str:
    claims_female = re.search(r"\bfemale\b", facts, re.IGNORECASE)
    claims_male = re.search(r"\bmale\b", facts, re.IGNORECASE)
    if not (claims_female or claims_male):
        return facts
    has_she = re.search(r"\b(she|her|hers)\b", source_text, re.IGNORECASE)
    has_he = re.search(r"\b(he|him|his)\b", source_text, re.IGNORECASE)
    supported = (claims_female and has_she) or (claims_male and has_he)
    if supported:
        return facts
    facts = re.sub(r"\b(fe)?male\b,?\s*", "", facts, flags=re.IGNORECASE)
    return facts.strip(" ,")


def _context_block(context: str | None) -> str:
    if not context:
        return ""
    return f"Real background text about this character:\n\n{context}\n\n"


def generate_catchphrase(character_description: str, context: str | None = None) -> str:
    if context is None:
        context = fetch_wikipedia_extract(character_description)
    if context:
        prompt = (
            f"Here is real background text about a character:\n\n{context}\n\n"
            f"Write ONE short, punchy signature catchphrase (under 10 words) this character "
            f"would say before a fight, in the style of a 1990s arcade fighting game "
            f"(Mortal Kombat / Street Fighter). Base it on their actual known personality/traits "
            f"from the text above. Output ONLY the phrase, no quotes, no explanation."
        )
    else:
        prompt = (
            f"Character: {character_description}\n\n"
            f"Write ONE short, punchy signature catchphrase (under 10 words) this character "
            f"would say before a fight, in the style of a 1990s arcade fighting game "
            f"(Mortal Kombat / Street Fighter). Output ONLY the phrase, no quotes, no explanation."
        )
    return clean_catchphrase(_chat_safe(prompt))


def clean_catchphrase(raw: str) -> str:
    """The model sometimes answers like a script line - `Chad: "Let's settle
    this."` - and TTS would read the speaker label aloud, so keep only the
    first line, drop a leading `Name:` label and strip stray quotes."""
    line = next((x.strip() for x in raw.splitlines() if x.strip()), "")
    line = re.sub(r"^[^\W\d_][\w .'-]{0,30}:\s*(?=[\"“«])", "", line)  # label only when a quote follows
    line = re.sub(r"(\w)\1{3,}", r"\1\1", line)   # "Riiiiiiidium" would be sung by the TTS for a minute
    return line.strip(" \"“”«»")


def generate_special_attack(character_description: str, context: str | None = None) -> dict:
    trait = identify_defining_trait(character_description, context)
    prompt = (
        f"{_context_block(context)}Character: {character_description}\n"
        f"Their defining trait: {trait}\n\n"
        f"Invent ONE unique ultimate attack for this character, fitting a 2D platform fighting game in the "
        f"style of Smash Bros. Ground it in a concrete trait actually true of this character "
        f"(their real weapon/tool, their species, their stated power, or - if background text is "
        f"given above - a real fact from it), not a generic energy blast and not a random unrelated "
        f"theme. It must show a concrete OBJECT or CREATURE tied to this character that the character holds, "
        f"conjures or throws (a megaphone, a sword, a flaming bird, a giant stone fist: a prop, never clothing), "
        f"not just glowing hands. Build it around the defining trait above and the character's own body - never "
        f"around clothing or accessories named in the description (an accessory's name is not a "
        f"power). Keep every name and description family-friendly and never reference real-life "
        f"violence, death or tragedy. Reply as strict JSON with exactly these keys:\n"
        f'  "name": a short cool attack name (2-4 words)\n'
        f'  "pose_description": a vivid visual description of the character mid-attack, written '
        f"for an image generation prompt - describe their pose and what is visibly happening "
        f"(energy, projectiles, weapon, effect), under 30 words, third person, present tense. The character has "
        f"exactly two arms and two legs: use at most one prop per hand. Every effect "
        f"must be visible and concrete - say what it looks like and its color (a ring of red flames, "
        f"blue lightning arcs); never invisible waves, auras or voices\n"
        f"Output ONLY the JSON object, nothing else, no markdown fence."
    )
    attack = _parse_json_response(_chat_safe(prompt, temperature=0.8))
    attack["pose_description"] = make_solo_pose(attack["pose_description"])
    return attack


# The pose description goes straight into the image prompt, and the image model
# draws every person it is told about - "grabs the opponent by the collar" gets
# you two fighters in the sprite (Kirk's and Trump's grabs both did) however
# long the negative prompt is. So the second person is removed from the TEXT.
_SECOND_PERSON_PATTERN = re.compile(
    r"\b(?:opponents?|enem(?:y|ies)|foes?|victims?|adversar(?:y|ies)|rivals?|targets?|challengers?|"
    r"another \w+|other (?:fighter|person|character|player)s?|crowd|audience)\b",
    re.IGNORECASE,
)


def make_solo_pose(pose_description: str) -> str:
    if not _SECOND_PERSON_PATTERN.search(pose_description):
        return pose_description
    prompt = (
        f"Pose description for one sprite in a fighting game:\n{pose_description}\n\n"
        f"Rewrite it so that it describes ONLY the main character's own body and the visible "
        f"effects around them. Nobody else is in the picture: no opponent, no target, no second "
        f"person or creature. What the move does to an opponent is shown only through the "
        f"character's own pose and anything leaving their body. Keep the same energy, under 30 "
        f"words, third person, present tense. Output ONLY the rewritten description."
    )
    for _ in range(3):
        rewritten = _chat_safe(prompt, temperature=0.4).strip()
        if rewritten and not _SECOND_PERSON_PATTERN.search(rewritten):
            return rewritten
    # the model keeps mentioning the other fighter: cut the words instead
    stripped = re.sub(r"\b(?:the|their|an?)\s+(?=" + _SECOND_PERSON_PATTERN.pattern + ")", "", pose_description,
                      flags=re.IGNORECASE)
    return _SECOND_PERSON_PATTERN.sub("empty space ahead", stripped)


# the special moves of a platform fighter: one for each direction of the stick
SPECIAL_ROLES = ("a ranged attack: the character throws or fires something forward",
                 "a rushing attack: the character charges forward at the opponent",
                 "a rising attack: the character launches upward, high into the air",
                 "a heavy ground attack: the character strikes the ground and hits the area all around")


SPECIAL_SLOTS = ("neutral", "side", "up", "down")   # the roles above, by the direction of the stick


def generate_special_moves(character_description: str, context: str | None = None, count: int = len(SPECIAL_ROLES)) -> list[dict]:
    trait = identify_defining_trait(character_description, context)
    roles = "\n".join(f"  {i + 1}. {role}" for i, role in enumerate(SPECIAL_ROLES[:count]))
    prompt = (
        f"{_context_block(context)}Character: {character_description}\n"
        f"Their defining trait: {trait}\n\n"
        f"Invent {count} unique special attacks for this character, fitting a 2D platform fighting game in "
        f"the style of Smash Bros. In this order, the attacks are:\n{roles}\n"
        f"Ground them in concrete traits actually true of this character "
        f"(their real weapon/tool, their species, their stated power, or - if background text is "
        f"given above - real facts from it) rather than generic/interchangeable energy effects. "
        f"Build them around the defining trait above and the character's own body - never "
        f"around clothing or accessories named in the description (an accessory's name is not a "
        f"power). Keep every name and description family-friendly and never reference real-life "
        f"violence, death or tragedy. Make them visually distinct from each other - different poses, "
        f"different body positions, different energy/effect types - no two should look similar. "
        f"EVERY move must show a concrete OBJECT or CREATURE tied to this character that the character holds, "
        f"conjures or throws (a megaphone, a sword, a flaming bird, a giant stone fist: a prop, never clothing), "
        f"not just glowing hands. The character has exactly two arms and two legs: use at most one prop per hand.\n\n"
        f"Reply as a strict JSON array of {count} objects in that order, each with exactly these keys:\n"
        f'  "name": short cool attack name (2-4 words)\n'
        f'  "pose_description": vivid visual description of the character mid-move, written for an '
        f"image generation prompt - describe their pose and what is visibly happening (energy, "
        f"weapon, effect), under 30 words, third person, present tense, visually distinct from every "
        f"other move in this list\n"
        f"Output O\nY the JSON array, nothing else, no markdown fence."
    )
    # The model often repeats a name ("Deal or No Deal" twice in one list) and,
    # for real people, drifts into insults ("Tower of Lies") - neither is
    # something a prompt line fixes reliably, so the list is filtered here and
    # topped up from further attempts until it has `count` usable moves.
    moves: list[dict] = []
    seen_names: set[str] = set()
    for _ in range(3):
        for move in _parse_json_response(_chat_safe(prompt, temperature=0.95)):
            name_key = move["name"].strip().lower()
            if name_key in seen_names or _DEROGATORY_PATTERN.search(
                    f"{move['name']} {move.get('pose_description', '')}"):
                continue
            seen_names.add(name_key)
            moves.append(move)
        if len(moves) >= count:
            break
    moves = moves[:count]
    for move in moves:
        move["pose_description"] = make_solo_pose(move["pose_description"])
    return moves


VOICE_ARCHETYPES = ["robotic", "monstrous", "ethereal", "raspy_villain", "heroic_human"]


def classify_voice_archetype(character_description: str) -> str:
    prompt = (
        f"Character: {character_description}\n\n"
        f"Classify this character's voice into exactly one of these categories: "
        f"{', '.join(VOICE_ARCHETYPES)}.\n"
        f"Most characters are ordinary: choose heroic_human unless the description clearly says "
        f"otherwise (an animal or creature is monstrous, a machine or a suit of armor is robotic).\n"
        f'"robotic" = mechanical, cyborg, AI, powered armor.\n'
        f'"monstrous" = giant, ogre, demon, beast, inhuman creature.\n'
        f'"ethereal" = ghost, spirit, elemental, magic-being, not fully physical.\n'
        f'"raspy_villain" = human or human-like antagonist, sinister, gritty.\n'
        f'"heroic_human" = an ordinary or heroic human fighter, no special voice quality.\n'
        f"Output ONLY the single category word, nothing else."
    )
    answer = _chat(prompt, temperature=0.2).strip().lower()
    for a in VOICE_ARCHETYPES:
        if a in answer:
            return a
    return "heroic_human"


def classify_voice_gender(character_description: str) -> str:
    prompt = (
        f"Character: {character_description}\n\n"
        f"Is this character male or female? If unclear or ambiguous, guess the more likely reading. "
        f'Output ONLY one word: "male" or "female".'
    )
    answer = _chat(prompt, temperature=0.1).strip().lower()
    return "female" if "female" in answer else "male"


def classify_body_plan(character_description: str, context: str | None = None) -> bool:
    """True when the character is NOT a person (animal, mascot, creature, robot).
    The image stages use it to stop forcing human proportions - and the
    human-only fighter LoRA - onto non-humans.

    Asked as "does it have a human body and face?" rather than "is it human?":
    the second wording made the 7B model call a wizard non-human. Unanimous
    over three answers - a wrongly "non-human" person loses fighter-LoRA
    strength for nothing, a wrongly "human" mascot is merely the old behavior."""
    prompt = (
        f"{_context_block(context)}Character: {character_description}\n\n"
        f"Does this character have a human body and a human face (a person - real, fictional, "
        f"fantasy, in a costume or in armor), as opposed to an animal, creature, monster or mascot "
        f"body? Answer ONLY \"yes\" or \"no\"."
    )
    votes = [_chat(prompt, temperature=0.3).strip().lower() for _ in range(3)]
    return all(v.startswith("no") for v in votes)


_COLOR_WORDS = re.compile(
    r"\b(?:red|orange|yellow|green|blue|purple|violet|pink|brown|black|white|gr[ae]y|golden|gold|silver)\b",
    re.IGNORECASE,
)


BUILD_QUESTIONS = {
    "head": "how big is its head compared to its body",
    "legs": "how long are its legs compared to its body",
    "arms": "how long are its arms compared to its body",
    "width": "how wide and bulky is its body",
}
BUILD_SCALE = {   # the one-word answer -> the multiplier of the human template, mild on purpose (a strong profile made a doll of a person)
    "head": {"tiny": 0.92, "short": 0.96, "normal": 1.0, "long": 1.12, "huge": 1.25},
    "legs": {"tiny": 0.82, "short": 0.9, "normal": 1.0, "long": 1.08, "huge": 1.12},
    "arms": {"tiny": 0.82, "short": 0.9, "normal": 1.0, "long": 1.08, "huge": 1.12},
    "width": {"tiny": 0.92, "short": 0.96, "normal": 1.0, "long": 1.08, "huge": 1.2},
}


def body_proportions(character_description: str, context: str | None = None) -> dict:
    """The build of the character against a normal adult human (poses.PROFILE, 1.0 = as a human): one-word judgements (tiny .. huge) of the
    head, the legs, the arms and the width, three votes each, mapped to mild multipliers (BUILD_SCALE). A guess: it only nudges the template."""
    out = {}
    for part, question in BUILD_QUESTIONS.items():
        prompt = (f"{_context_block(context)}Character: {character_description}\n\nCompared to a normal adult human, {question}?\n"
                  f"Answer with ONE word from: tiny, short, normal, long, huge.")
        votes = [_chat(prompt, temperature=0.3).strip().lower().strip('. "') for _ in range(3)]
        votes = [v for v in votes if v in BUILD_SCALE[part]]
        word = max(set(votes), key=votes.count) if votes else "normal"
        out[part] = BUILD_SCALE[part][word]
    out["torso"] = 1.0
    return out


def extract_named_items(character_description: str, context: str | None = None) -> list[str]:
    """Garments, headwear and accessories the USER'S OWN text names, as English noun phrases.

    Two steps, because one step failed both ways: asked for "the character's distinctive features"
    the 7B model invents them (a red hoodie for a monochrome bodybuilder meme), and asked to translate
    in the same breath it flattened a Russian "шапка ушанка" into "fur hat". So:
      1. copy the named items verbatim from the text - and the code checks that every one really
         occurs in it, which makes inventions impossible;
      2. name each in English: the common word where there is one, the usual English name plus a
         short gloss for a culturally specific item ("ushanka (a fur hat with ear flaps)")."""
    prompt = (
        f"Character description written by a user: {character_description}\n\n"
        f"List every garment, piece of headwear or accessory that this description EXPLICITLY "
        f"names, copying each exactly as it is written in the description (same language, same "
        f"words). Never add one you imagine or know from elsewhere. If the description names "
        f"none, output exactly NONE. Otherwise output ONLY a comma-separated list."
    )
    for _ in range(3):
        raw = _chat_safe(prompt, temperature=0.2).strip()
        if raw.upper().startswith("NONE"):
            return []
        items = [x.strip(" .\"'-") for x in re.split(r"[,\n;]", raw) if x.strip(" .\"'-")]
        items = [x for x in items if 1 <= len(x.split()) <= 6 and _occurs_in(x, character_description)]
        if items:
            return [name for name in (_english_name(x, character_description) for x in items[:3]) if name]
    return []


def _occurs_in(item: str, text: str) -> bool:
    """True when the item's words are in the text, allowing inflection (Russian "шапке ушанке" for
    "шапка-ушанка"): a word counts when its stem - the word minus up to its last two letters -
    appears; at least half of the item's words must."""
    text = text.lower()
    words = [w for w in re.findall(r"[^\W\d_]+", item.lower()) if len(w) >= 3]
    if not words:
        return False
    hits = sum(w[:max(3, len(w) - 2)] in text for w in words)
    return hits * 2 >= len(words)


def _english_name(item: str, source_description: str) -> str:
    """English name of a named garment; "" when the model's answer is not plain ASCII. Colors the model
    adds on its own are removed (it said "red fur hat" for a hat nobody called red)."""
    if item.isascii():
        return item
    prompt = (
        f"Garment named in a user's text: {item}. Name it in English: the common English word if there "
        f"is one, otherwise its usual English name followed by a short gloss in parentheses saying what "
        f"it is made of and its distinctive parts (for example: ushanka (a fur hat with ear flaps)). "
        f"At most 10 words, no colors. Output ONLY the name."
    )
    name = _chat(prompt, temperature=0.2).strip(" .\"'")
    for color in _COLOR_WORDS.findall(name):
        if color.lower() not in source_description.lower():
            name = re.sub(rf"\b{color}\b\s*", "", name, flags=re.IGNORECASE)
    name = re.sub(r"\s+", " ", name).strip()
    return name if name and name.isascii() and len(name.split()) <= 12 else ""


# ----------------------------------------------------------------------------- particle concept
# Verbs that make the SUBJECT of a text an actor rather than an object: an image generator draws the
# grammatical subject, so "a gorilla throws a boulder" produced a gorilla.
_SCENE_PATTERN = re.compile(
    r"\b(throws?|throwing|hurls?|hurling|launch(?:es|ing)?|fires|firing|shoots?|swings?|swinging|"
    r"casts?|wields?|holds?|carries|emerges?|leaps?|jumps?|punch(?:es)?|kicks?|sweeps?)\b",
    re.IGNORECASE,
)
# Words that make the image model draw a living thing instead of an object.
_CREATURE_PATTERN = re.compile(
    r"\b(?:fur|furry|fluffy|hairy|feather\w*|eyes?|face|paws?|claws?|tails?|wings?|horns?|skulls?|"
    r"characters?|creatures?|animals?|pear-?shaped|egg-?shaped|bean|blob|teardrop|fists?|hands?|heads?|foot|feet)\b",
    re.IGNORECASE,
)
_BARE_GENERIC_NOUN = re.compile(r"^(?:an?\s+|the\s+)?(?:orbs?|balls?|spheres?|globes?|bubbles?|blasts?|beams?)$",
                                re.IGNORECASE)
# a projectile is an object; these head nouns name effects or qualities that cannot be drawn as one
_ABSTRACT_HEAD_NOUN = re.compile(
    r"\b(?:aura|shockwaves?|waves?|fields?|pulses?|force|presence|power|dominance|energy|glow|light|vibes?|"
    r"mist|smoke|fog|clouds?|slam|strike|attack|cry|shout|roar|yell|call|speech|voice|message|chant|slogan|"
    r"words?|sound|noise|echo|spirit|will|rage|anger)$", re.IGNORECASE)
_EFFECT_WORDS = re.compile(r"\b(?:glow\w*|aura|radiant|shimmer\w*|sparkl\w*|flicker\w*|luminous|light|rays?)\b",
                           re.IGNORECASE)
_GENERIC_WORDS = {"with", "from", "that", "this", "small", "cool", "male", "female", "man", "woman", "boy", "girl",
                  "wearing", "dressed", "black", "white", "gray", "grey", "monochrome", "grayscale", "very", "real"}
PARTICLE_ATTEMPTS = 3


def _description_words(character_description: str) -> set[str]:
    """Words of the character description (4+ letters). A particle that names the character's own species
    or name ("a gorilla-shaped cushion") gets drawn as that creature, so it is rejected."""
    return {w.lower() for w in re.findall(r"[A-Za-z]{4,}", character_description)} - _GENERIC_WORDS


# Things that cannot be drawn as one clean game projectile: lettering of any kind (an image model
# paints gibberish text and a logo is not a projectile), and clothing.
_LETTERING = re.compile(r"[\d\"“”]|\b(?:logos?|slogans?|letters?|lettering|text|words?|writing|printed|labels?|numbers?|"
                        r"banners?|signs?|flags?|posters?|merch\w*|brand\w*|speech|bubbles?|dialogue?|chat|buttons?|pins?|"
                        r"stickers?|medals?|cards?|photos?|portraits?|pictures?|faces?)\b", re.IGNORECASE)
_GARMENT_NOUN = re.compile(r"\b(?:hats?|caps?|beanies?|shirts?|t-shirts?|jackets?|coats?|scarf|scarves|neckties?|ties?|"
                           r"suits?|dress|shoes?|boots?|gloves?|socks?|trousers|pants|jeans|vests?|hoodies?|"
                           r"sweaters?|masks?)\b", re.IGNORECASE)


def _acceptable_particle_text(text: str, forbidden: set[str] = frozenset()) -> bool:
    if not text or not text.isascii() or _LETTERING.search(text):
        return False
    if _SCENE_PATTERN.search(text) or _CREATURE_PATTERN.search(text):
        return False
    return not any(w in forbidden for w in re.findall(r"[a-z]{4,}", text.lower()))


def parts_ok(parts: str) -> bool:
    """A usable "what it is made of" phrase: plain ASCII, short, no light effects (they turn the object
    into an effect) and no scene wording."""
    return (bool(parts) and parts.isascii() and len(parts.split()) <= 14 and not _EFFECT_WORDS.search(parts)
            and not re.search(r"\b(?:character|person|creature|animal|holds?|throws?|flies|flying)\b", parts, re.I))


def identify_defining_trait(character_description: str, context: str | None = None) -> str:
    """The one thing this character is known for (a power, a tool, a fact from the background) - what the
    special attacks are built on. Asked as its own short question with no examples in the prompt: a named
    example becomes an anchor the model latches onto."""
    prompt = (
        f"{_context_block(context)}Character: {character_description}\n\n"
        f"Name this character's single most iconic defining trait, as a short phrase. Prefer an elemental "
        f"power/ability they're known for, or their real weapon/tool, or (if given above) a concrete fact "
        f"from their background, over what KIND of being they physically are (human, animal, robot, etc). "
        f"Ignore what they're merely wearing or carrying as an accessory (clothing, glasses, jewelry) - that "
        f"is never the answer unless it is genuinely the only distinctive thing about them. Keep it "
        f"family-friendly and non-sexual, even if the background text above describes the character in "
        f"sexual/romantic terms.\n\n"
        f"Answer with just that trait, under 6 words, as a direct phrase - not a sentence, not a restated "
        f"question, not a category name."
    )
    return _chat_safe(prompt, temperature=0.3)


def _judge(question: str, votes: int = 3, need: int | None = None) -> bool:
    """A strict yes/no from the 7B model: it is much better at checking an answer than at producing a
    good one, so every generated concept is put to it. Unanimous yes over `votes` answers."""
    answers = [_chat_safe(f"{question}\nAnswer ONLY \"yes\" or \"no\".", temperature=0.3).strip().lower()
               for _ in range(votes)]
    return sum(a.startswith("yes") for a in answers) >= (need if need is not None else votes)


def _is_drawable_projectile(noun: str) -> bool:
    return _judge(
        f"In a 2D fighting game a character throws or shoots \"{noun}\". Is \"{noun}\" one concrete "
        f"physical object (or a simple energy shape like a fireball or a lightning bolt) that an artist "
        f"can draw as a small icon that is recognizable at a glance, with no writing, no charts and no "
        f"people on it?", need=2)


def _parts_describe(noun: str, parts: str) -> bool:
    return _judge(
        f"Does \"{parts}\" correctly describe what a \"{noun}\" looks like and is made of, "
        f"as a thrown object or projectile (not some other thing with the same name)?")


# Generic shapes that cost a character its identity: the same gray ball for everybody ("power pearl", "metal
# disc", "bowl"). A projectile has to be the character's own thing.
_GENERIC_SHAPE = re.compile(
    r"\b(?:orbs?|balls?|spheres?|pearls?|discs?|disks?|tokens?|stones?|gems?|cores?|rings?|bands?|wristbands?|"
    r"bracelets?|bowls?|dish|plates?|badges?|emblems?|seals?|medallions?|globes?|bubbles?|capsules?|pellets?)$",
    re.IGNORECASE)


def _usable_projectile(noun: str, forbidden: set[str]) -> bool:
    return (1 <= len(noun.split()) <= 4 and _acceptable_particle_text(noun, forbidden)
            and not _GARMENT_NOUN.search(noun) and not _BARE_GENERIC_NOUN.match(noun)
            and not _ABSTRACT_HEAD_NOUN.search(noun) and not _GENERIC_SHAPE.search(noun))


def _signature_projectile(character_description: str, context: str | None, forbidden: set[str],
                          rejected: list[str], special_attack: dict | None = None) -> str:
    """Five candidates in one question, each put through the code filters and the drawability judge, then the
    model picks the most iconic of the survivors (asked for one object it returned the first generic shape)."""
    attack = (f"Their special attack in the game: {special_attack['name']} - "
              f"{special_attack.get('pose_description', '')}\n" if special_attack else "")
    prompt = (
        f"{_context_block(context)}Character: {character_description}\n{attack}\n"
        f"List 5 different projectiles or thrown objects this character could throw in a 2D fighting game, one "
        f"per line, 1 to 4 words each. Each must be a concrete physical thing the character is famous for or "
        f"closely connected with - a signature tool, weapon, food item, prop, piece of equipment or instrument - "
        f"or a classic game projectile that fits their powers. Not a generic shape (ball, orb, disc, ring, "
        f"stone, gem), not clothing, not a logo or anything with writing on it, not a creature or a person, not "
        f"an abstract effect such as a shockwave or an aura. "
        f"{('Not these: ' + '; '.join(rejected) + '. ') if rejected else ''}"
        f"Output ONLY the 5 lines."
    )
    lines = [re.sub(r"^[\d.)\-\s]+", "", x).strip(" .\"'*") for x in _chat_safe(prompt, temperature=0.8).splitlines()]
    survivors = []
    for noun in dict.fromkeys(x for x in lines if x):
        if _usable_projectile(noun, forbidden) and _is_drawable_projectile(noun):
            survivors.append(noun)
        else:
            rejected.append(noun)
            print(f"  particle object rejected: {noun!r}")
    if len(survivors) <= 1:
        return survivors[0] if survivors else ""
    numbered = "\n".join(f"{i + 1}. {n}" for i, n in enumerate(survivors))
    answer = _chat_safe(f"{_context_block(context)}Character: {character_description}\n"
                        f"Which of these objects is most iconic for this character, the one a fan would "
                        f"immediately connect with them?\n{numbered}\nAnswer with the number only.",
                        temperature=0.2)
    match = re.search(r"\d+", answer)
    index = int(match.group()) - 1 if match else 0
    return survivors[index if 0 <= index < len(survivors) else 0]


def _particle_parts(noun: str, forbidden: set[str], character_description: str = "") -> str:
    """What the projectile is made of and shaped like, in a few plain words ("wooden handle, bundle of
    straw bristles"); "" when the model only produces effect wording. The character is named so that
    a name with several meanings is read the right way (a "thunderbolt" of Pikachu is not a cable)."""
    whose = f" (a projectile thrown by this character in a 2D fighting game: {character_description})" \
        if character_description else ""
    prompt = (
        f"Object: {noun}{whose}\n\n"
        f"Describe what this object is made of and what it looks like: its parts, shape, materials and "
        f"natural colors, in at most 12 words, plain English, as a comma-separated list of parts. Do not "
        f"mention light, glow, sparks or any effect, and do not mention people or creatures. Output ONLY the list."
    )
    for _ in range(3):
        parts = _chat_safe(prompt, temperature=0.4).strip(" .\"'")
        if parts_ok(parts) and _acceptable_particle_text(parts, forbidden) and _parts_describe(noun, parts):
            return parts
    return ""


def generate_particle_concept(character_description: str, context: str | None = None,
                              special_attack: dict | None = None) -> tuple[str, str]:
    """The character's signature projectile (a noun phrase) and what it is made of. The character's own
    special attack is passed in so the projectile belongs to the same game; a character with nothing
    canonical gets an object that suits its profession or body."""
    forbidden = _description_words(character_description)
    rejected: list[str] = []
    for _ in range(PARTICLE_ATTEMPTS):
        noun = _signature_projectile(character_description, context, forbidden, rejected, special_attack)
        if noun:
            return noun, _particle_parts(noun, forbidden, character_description)
    return "crystal shard", "a faceted, translucent crystal with a pointed tip"


def describe_iconic_look(character_description: str, context: str | None = None) -> str:
    """One plain sentence on how this character is drawn everywhere: costume, headwear or mask, key colors.
    For a known character the model knows it (Iron Man's armor is not a man in a red jacket) and the sentence
    goes into the reference prompt next to the photos; "" when the model does not know the character."""
    prompt = (
        f"{_context_block(context)}Character: {character_description}\n\n"
        f"If this is a well-known character (fictional or real), describe in ONE sentence of at most 30 words "
        f"how they are always drawn or seen: the costume, what is on the head (helmet, mask, hat, hair), "
        f"the face and the hair, the build, the key colors and the signature props. Plain English, visual facts about the person or creature "
        f"only: never where they are, what they sit at or what they do (no room, desk, computer, chair, stage, microphone). "
        f"If you do not know this character, output exactly NONE."
    )
    answer = (_chat_safe(prompt, temperature=0.2).strip().splitlines() or [""])[0]
    answer = answer.strip(" \"'")
    return "" if not answer or answer.upper().startswith("NONE") or not answer.isascii() else answer


def has_covered_face(character_description: str, context: str | None = None) -> bool:
    """True for a character whose face is normally hidden (a helmet, a full mask): the photos of such a
    character often show the face (the actor), and drawing it makes the character unrecognizable."""
    return _judge(f"{_context_block(context)}Character: {character_description}\n"
                  f"Is this character normally drawn with the whole face hidden behind a helmet, a full mask or "
                  f"a visor, so that no human face is visible?")


def things_to_avoid(character_description: str, context: str | None = None) -> list[str]:
    """What an artist might wrongly add to this character and it does not have: the negative prompt of its pictures. Pieces of clothing it
    never wears (a naked animal or creature: clothes, boots, gloves, a loincloth, a fur skirt) and a tail in the wrong place: a character
    with a tail gets the tail forbidden on its back, its shoulders and its head (it grows from the lower back), one without a tail any tail."""
    raw = _chat_safe(f"{_context_block(context)}Character: {character_description}\n\n"
                     f"An artist drawing this character as a full-body fighting game sprite might add clothing, accessories or body parts it "
                     f"does NOT have (for example clothes or a loincloth on an animal that wears none, shoes on bare paws, a cape on someone "
                     f"without one). List up to 8 such things this character must NOT have, comma-separated, plain English nouns, "
                     f"nothing else. Answer 'none' if there is nothing.", temperature=0.2)
    items = [w.strip(" .'\"").lower() for w in re.split(r"[,\n]", raw or "") if w.strip(" .'\"")]
    items = [w for w in items if w != "none" and len(w) < 40][:8]
    if _judge(f"{_context_block(context)}Character: {character_description}\nDoes this character have a tail?", votes=3, need=2):
        items += ["tail growing from the back", "tail growing from the shoulders", "tail on the head"]
    else:
        items.append("tail")
    return items


def body_extras(character_description: str, context: str | None = None) -> dict:
    """What the character has beyond a human body (poses.EXTRAS, drawn onto its depth maps): a tail (none | short | long), ears (normal |
    long: standing long ears | round: big round ears on top of the head), horns, wings. One-word answers, three votes each."""
    def word(question: str, choices: tuple, default: str) -> str:
        prompt = (f"{_context_block(context)}Character: {character_description}\n\n{question}\n"
                  f"Answer with ONE word from: {', '.join(choices)}.")
        votes = [_chat(prompt, temperature=0.3).strip().lower().strip('. "') for _ in range(3)]
        votes = [v for v in votes if v in choices]
        return max(set(votes), key=votes.count) if votes else default
    return {"tail": word("Does this character have a tail, and how long is it compared to its body?", ("none", "short", "long"), "none"),
            "ears": word("What ears does this character have? normal: like a human's or hidden; long: long ears standing up from the top of "
                         "the head; round: big round ears on top of the head.", ("normal", "long", "round"), "normal"),
            "horns": _judge(f"{_context_block(context)}Character: {character_description}\nDoes this character have horns?", votes=3, need=2),
            "wings": _judge(f"{_context_block(context)}Character: {character_description}\nDoes this character have wings?", votes=3, need=2)}
