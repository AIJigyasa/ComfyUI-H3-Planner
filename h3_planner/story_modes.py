"""What kind of video the Story Planner is making, and where its speech comes from.

Two controls, each meaning one thing.

FORMAT is how the piece is made: a cinematic advert, a creator talking to a
phone, a product film, a short story. It changes what the director plans
(structure, coverage, how much is said) and how every segment is written
(lens, light, camera, texture). ``style_direction`` is the user's own voice on
top, and wins where the two disagree.

DIALOGUE is where the words come from. It replaces the old pair of `dialogue`
and `audio_role`, which could be set to contradict each other: "spoken lines"
with "performed on camera" wrote invented lines into <d> AND told H3 the voice
track was the whole soundtrack, so the presenter lip-synced words the
recording never said.
"""

import os
import re

# --------------------------------------------------------------------------
# dialogue: where the words come from
# --------------------------------------------------------------------------

NONE = "none - picture only"
NATIVE = "written - characters speak (H3 voices)"
NARRATOR = "written - narrator voice-over (H3 voice)"
CLONE = "written - in the voice of the audio ref"
LIPSYNC = "recording - lip-synced on camera"
VOICEOVER = "recording - voice-over (off camera)"
MUSIC = "recording - music bed, nobody speaks"

SPEECH_MODES = (NATIVE, NARRATOR, CLONE, LIPSYNC, VOICEOVER, MUSIC, NONE)

SPEECH_HELP = (
    "where the words come from. WRITTEN modes: the planner writes the script "
    "and H3 speaks it - in voices it generates, as an off-camera narrator, or "
    "in the timbre of the connected audio ref. RECORDING modes: the connected "
    "audio IS the soundtrack and nothing is written - lip-synced by a "
    "character on screen, played as a voice-over, or a music bed under a "
    "silent picture. Quote the exact lines in the idea and the written modes "
    "use them word for word.")


class Speech:
    """One resolved dialogue mode. Every field is a decision, not a hint."""

    def __init__(self, mode, lines, uses_audio, audio_role, label):
        self.mode = mode
        self.lines = lines            # "required" | "if_brief" | "no"
        self.uses_audio = uses_audio
        self.audio_role = audio_role  # what the existing audio passes expect
        self.label = label

    @property
    def writes(self):
        return self.lines != "no"

    @property
    def narrator(self):
        return self.mode == NARRATOR

    @property
    def recording(self):
        return self.mode in (LIPSYNC, VOICEOVER, MUSIC)

    def __repr__(self):
        return "Speech(%r)" % self.mode


# Kept here so nodes_story can import one name; nodes_story re-exports it.
VOICE_SAMPLE = "voice sample (clone the timbre)"

_TABLE = {
    NONE: ("no", False, "background only",
           "nobody speaks; H3 renders picture and room tone only"),
    NATIVE: ("required", False, "background only",
             "the planner writes the script and H3 generates each "
             "character's voice"),
    NARRATOR: ("required", False, "background only",
               "the planner writes a narration and H3 generates one "
               "off-camera narrator voice; nobody on screen speaks"),
    CLONE: ("required", True, VOICE_SAMPLE,
            "the planner writes the script and H3 speaks it in the timbre "
            "of the connected audio ref (audio reference)"),
    LIPSYNC: ("no", True, "performed on camera",
              "the connected recording is the soundtrack; a character on "
              "screen lip-syncs it (audio reuse)"),
    VOICEOVER: ("no", True, "voice-over (off camera)",
                "the connected recording is the soundtrack, heard as a "
                "voice-over; nobody's mouth moves to it (audio reuse)"),
    MUSIC: ("no", True, "background only",
            "the connected recording is the music bed; nobody speaks "
            "(audio reuse)"),
}


def has_audio(cast):
    return any(m.get("kind") == "Audio" for m in (cast or {}).get("members", []))


def legacy_mode(dialogue, audio_role, cast):
    """The mode an old (dialogue, audio_role) pair meant.

    Saved workflows and scripts still pass the old values. "spoken lines"
    beside a reused soundtrack was the contradiction this module exists to end;
    it keeps its lines and the soundtrack is left out, loudly.
    """
    audio = has_audio(cast)
    if audio_role == VOICE_SAMPLE:
        return CLONE if audio else NATIVE
    if dialogue == "none":
        if not audio:
            return NONE
        return {"performed on camera": LIPSYNC,
                "voice-over (off camera)": VOICEOVER}.get(audio_role, MUSIC)
    return NATIVE


def resolve(dialogue, audio_role="", cast=None):
    """The Speech for this run. Raises when the mode needs audio that is absent.

    A mode that needs a recording, run without one, used to fall through to
    something else and say nothing. It stops here instead, naming the fix.
    """
    if dialogue in _TABLE:
        mode = dialogue
        soft = False
    else:
        mode = legacy_mode(dialogue, audio_role, cast)
        soft = dialogue == "auto" and mode == NATIVE
    lines, uses_audio, role, label = _TABLE[mode]
    if uses_audio and not has_audio(cast):
        raise ValueError(
            "dialogue is set to %r, which needs an audio reference, and the "
            "cast has none. Add the audio to the Cast Board (or wire it to a "
            "ref_audio input), or pick %r to have the voices generated."
            % (mode, NATIVE))
    if soft:
        lines = "if_brief"
    return Speech(mode, lines, uses_audio, role, label)


def used_cast(cast, speech):
    """The cast as this mode uses it: audio left out when nothing reads it.

    Left in, the summary claimed "audio reuse" and the soundscape said the
    track was the whole soundtrack, for a video whose voices are generated.
    """
    if not cast or speech.uses_audio:
        return cast
    kept = dict(cast)
    kept["members"] = [m for m in cast.get("members", [])
                       if m.get("kind") != "Audio"]
    kept["has_audio"] = False
    kept["audio_tag"] = ""
    counts = dict(cast.get("counts") or {})
    if counts:
        counts["Audio"] = 0
        kept["counts"] = counts
    return kept


def audio_seconds(cast):
    """Length of the first audio reference as it will be heard, or None.

    After its trim AND its speed: a 16s voice at 1.25x is a 12.8s recording,
    and planning 16s of lip-sync for it leaves the mouth moving to silence.
    """
    from . import media, paths
    for m in (cast or {}).get("members", []):
        if m.get("kind") != "Audio" or not m.get("file"):
            continue
        path = os.path.join(paths.cast_dir(), m["file"])
        length = None
        try:
            import soundfile
            info = soundfile.info(path)
            length = info.frames / float(info.samplerate)
        except Exception:
            try:
                import wave
                with wave.open(path) as w:
                    length = w.getnframes() / float(w.getframerate())
            except Exception:
                # mp4, m4a: a video card's own sound among them.
                try:
                    length = media.probe_media(path)["duration"]
                except Exception:
                    length = None
                if not length:
                    return None
        start, end = m.get("trim") or (0.0, None)
        speed = m.get("speed") or 1.0
        if m.get("soundtrack_of"):
            end = media.kept_video_end(start, end, speed)
        end = min(end, length) if end else length
        return max(0.0, end - (start or 0.0)) / speed
    return None


# --------------------------------------------------------------------------
# format: how the piece is made
# --------------------------------------------------------------------------

class Format:
    def __init__(self, name, director, writer, words_per_second, commercial,
                 closing):
        self.name = name
        self.director = director.strip()
        self.writer = writer.strip()
        # Spoken words per second of RUNTIME across the whole piece. A
        # commercial speaks for a little over half its length; a creator
        # talking to a phone speaks nearly all of it.
        self.words_per_second = words_per_second
        # A silent beat in the middle and a short closing line: right for a
        # commercial, wrong for a creator video or a conversation.
        self.commercial = commercial
        self.closing = closing


_VARY = """
VARY THE SHOT. A run of segments all framed the same way is the commonest way
a machine-written advert gives itself away: five mid-shots at eye level of one
person holding one object is not coverage, it is the same shot five times.
Across the piece you need real variety of SCALE, HEIGHT and MOVEMENT.
  - Open on something that establishes where we are: a wide, or a detail so
    close it is abstract. Not a mid-shot of the subject standing there.
  - Somewhere in the middle, at least one shot with NO PERSON in it: the
    product alone, a macro on its surface, material or lettering, light moving
    across it.
  - Change the camera height and the lens between segments. Eye level for every
    shot is a default, not a choice. Get low, get overhead, get close.
  - Give the camera something to do: a push, a rise, a lateral track, a rack
    focus. Never the same move twice in a row.
  - The closing shot is the hero: the most composed frame in the piece, and not
    another mid-shot of someone holding the thing.
"""

FORMATS = {}


def _add(name, **kw):
    FORMATS[name] = Format(name, **kw)


_add("cinematic ad",
     director="""
FORMAT: A CINEMATIC COMMERCIAL. Premium, composed, every frame deliberate.
STRUCTURE: hook in the first segment, then the need or tension, the reveal of
the product or idea, one concrete reason to care, and the payoff. One idea per
beat.
""" + _VARY,
     writer="""
WRITING STYLE: premium commercial cinematography. Name the lens and the
framing, the light and where it comes from (key, rim, practicals), the camera
move and its speed, and the texture of surfaces. Controlled, motivated light;
shallow depth where it isolates the subject. Performances are small and
specific: a glance, a breath, a hand settling. The product is always sharp,
correctly proportioned and unobstructed.""",
     words_per_second=1.5, commercial=True,
     closing="The final segment is silent or carries a tagline of six words or "
             "fewer.")

_add("UGC - creator talking to camera",
     director="""
FORMAT: UGC. One creator filming themselves on a phone, the way real people
post: in a real room they live in, talking straight into the lens.
STRUCTURE: a scroll-stopping hook in the first two seconds (a bold claim, a
question, a reaction), the problem they had, how they found the product, a
quick real demo in their hands, the result, and a casual call to action.
COVERAGE: the creator talking to camera carries most segments, in arm's-length
selfie framing or a phone propped on a surface. Cut between takes inside a
segment the way a creator jump-cuts. Insert handheld close-ups of the product
in their hand held up to the lens. Keep ONE room, ONE outfit, ONE time of day.
NEVER: crane, dolly, drone, slow-motion, product-on-a-plinth hero shots,
studio light, a shot with no person in it that looks like an advert.
""",
     writer="""
WRITING STYLE: shot on a smartphone front camera. Handheld with a slight
natural wobble or propped at arm's length, vertical composition, auto exposure,
available window or room light, real lived-in background slightly out of
order. No cinematic grade, no anamorphic, no shallow studio depth of field,
no smooth camera moves. The creator is animated and natural: eyebrows,
hand gestures, leaning into the lens, glancing at the product and back. Their
mouth visibly forms every word they say.""",
     words_per_second=2.3, commercial=False,
     closing="The final segment carries a short, casual call to action.")

_add("product showcase",
     director="""
FORMAT: A PRODUCT FILM. The product is the star and is on screen in every
segment. People, if any, are hands and partial figures that interact with it.
COVERAGE: macro details of material, finish, lettering and mechanism; light
sweeping across surfaces; slow reveals and rotations; the product in use in
one or two segments; a clean hero frame at the end.
""" + _VARY,
     writer="""
WRITING STYLE: high-end product cinematography. Describe surface, material and
finish precisely: brushed, matte, glossy, translucent, the way light rolls
across an edge. Slow, precise camera moves: push-ins, orbits, top-down slides,
rack focus between details. Clean controlled light, reflections placed
deliberately, dust-free surfaces. The product keeps its exact shape, colours,
proportions and printed text.""",
     words_per_second=1.0, commercial=True,
     closing="The final segment is the hero frame, silent or with a tagline of "
             "six words or fewer.")

_add("short film / story",
     director="""
FORMAT: A NARRATIVE SHORT. Characters, a want, an obstacle, a turn and a
resolution. Each segment moves the story one beat: something changes between
its first frame and its last.
COVERAGE: establish each new place, then play the scene in mediums, over-the-
shoulders and close-ups, holding on faces for the turns. Reaction shots matter
as much as lines. Keep screen direction and eyelines consistent within a scene.
DIALOGUE, when there is any, is a scene between people, not narration.
""",
     writer="""
WRITING STYLE: naturalistic film language. Blocking (who stands where, who
moves), eyelines, motivated light from windows and practicals, performance in
small physical detail: a jaw tightening, a pause before answering, hands
betraying what the face hides. The camera observes; it moves when the
character moves.""",
     words_per_second=1.3, commercial=False,
     closing="End on an image that resolves the story.")

_add("explainer / talking head",
     director="""
FORMAT: AN EXPLAINER. A presenter explains one thing clearly, one idea per
segment, in order. Alternate the presenter talking to camera with inserts that
SHOW the point: hands demonstrating, the object, a screen, a simple diagram.
Any on-screen text is quoted exactly in English double quotation marks.
""",
     writer="""
WRITING STYLE: clean and clear over atmospheric. Even, bright, flattering
light; eye-level, stable framing; the presenter centred or on a third, looking
into the lens. Inserts are sharp and legible. Gestures support the words.""",
     words_per_second=2.2, commercial=False,
     closing="The final segment sums up in one line.")

_add("social ad - hook first",
     director="""
FORMAT: A SHORT SOCIAL AD, vertical, built for a feed. The first second is a
pattern interrupt: an unexpected image, a fast move, a bold action. Pace is
fast: two to four cuts inside every segment, bold motion, strong graphic
compositions, the product shown early and often. Any on-screen text is quoted
exactly in English double quotation marks. It ends on the product and a call
to action.
""",
     writer="""
WRITING STYLE: punchy and kinetic. Snap zooms, whip pans, quick push-ins,
bold saturated light, strong silhouettes and graphic frames, vertical
composition that fills the screen. Every shot is readable in under two
seconds.""",
     words_per_second=2.0, commercial=False,
     closing="The final segment carries the call to action.")

_add("general video",
     director="""
FORMAT: A VIDEO told in continuous segments. Follow the brief's own intent for
structure, pacing and coverage.
""",
     writer="""
WRITING STYLE: clear, visual and specific: framing, light, camera movement and
action in every shot.""",
     words_per_second=1.6, commercial=False, closing="")

CUSTOM = "custom - my style direction only"
_add(CUSTOM, director="", writer="", words_per_second=1.6, commercial=False,
     closing="")

FORMAT_NAMES = tuple(FORMATS)

# How long an average shot runs in each format, (quick, slow) in seconds. It
# only sets how many shots the director is asked for; each one's length is the
# director's own choice.
SHOT_PACE = {
    "cinematic ad": (2.0, 3.5),
    "UGC - creator talking to camera": (3.0, 6.0),
    "product showcase": (2.0, 4.0),
    "short film / story": (2.5, 5.0),
    "explainer / talking head": (3.0, 6.0),
    "social ad - hook first": (1.2, 2.2),
}


def shot_pace(spec):
    return SHOT_PACE.get(spec.name, (2.0, 4.5))


# Notes written when a segment was the smallest thing planned. Read as shots,
# "two to four cuts inside every segment" would ask for cuts inside a shot.
_SHOT_WORDING = (
    ("two to four cuts inside every segment", "most shots run one to two seconds"),
    ("Cut between takes inside a\nsegment the way a creator jump-cuts.",
     "Cut between takes of the\nsame framing the way a creator jump-cuts."),
)


def for_shots(text):
    """A director note that says "segment", reworded for a shot list."""
    for old, new in _SHOT_WORDING:
        text = text.replace(old, new)
    for old, new in (("SEGMENT", "SHOT"), ("Segment", "Shot"),
                     ("segment", "shot")):
        text = text.replace(old, new)
    return text

# Old values, from the list the Story Planner shared with the Segment Prompter.
_LEGACY_FORMATS = {
    "auto": "general video", "short film": "short film / story",
    "cinematic ad": "cinematic ad", "ugc": "UGC - creator talking to camera",
    "product": "product showcase", "explainer": "explainer / talking head",
    "music video": "general video",
}


def format_spec(name):
    return FORMATS.get(name) or FORMATS[_LEGACY_FORMATS.get(name, "general video")]


def style_block(style_direction):
    text = (style_direction or "").strip()
    if not text:
        return ""
    return ("THE USER'S OWN STYLE DIRECTION. Follow it in every segment. Where "
            "it disagrees with the format notes above, it wins:\n" + text)


# --------------------------------------------------------------------------
# speech: what the director and the writer are told, and the repairs
# --------------------------------------------------------------------------

def director_block(speech, audio_tag=""):
    """The speech rules for the beat sheet, beyond the word budget."""
    if speech.mode == NARRATOR:
        return ("NARRATION. The words are spoken by ONE narrator who is never "
                "on screen; nobody on screen speaks. Put each segment's "
                "narration in its `dialogue` and set `speaker` to \"narrator\". "
                "Describe the narrator's voice once in `voices`: "
                '[{"subject": "narrator", "voice": "gender, age, tone, pace, '
                'accent"}].')
    if speech.mode == NATIVE:
        return ("VOICES. Every character who speaks gets ONE voice description "
                "in `voices`, used for the whole video: "
                '[{"subject": "<Subject 1>", "voice": "gender, age, tone, '
                'pace, accent"}]. Each clip is rendered separately, so the '
                "voice is only consistent if it is described the same way "
                "every time. Set each segment's `speaker` to the subject "
                "saying its line.")
    if speech.mode == LIPSYNC:
        return ("THE RECORDING %s IS THE SOUNDTRACK, and it plays straight "
                "through the whole video. Write NO dialogue: every `dialogue` "
                "is \"\". Name the character whose voice it is in `performer`. "
                "In each segment set `speaker` to that performer when their "
                "face is on screen speaking the recording, and to \"\" for a "
                "cutaway where the recording carries on over other pictures. "
                "Most segments should show them speaking."
                % (audio_tag or "<Audio 1>"))
    if speech.mode == VOICEOVER:
        return ("THE RECORDING %s IS A VOICE-OVER that plays straight through "
                "the whole video. Write NO dialogue: every `dialogue` is \"\" "
                "and every `speaker` is \"\". Plan pictures that illustrate "
                "what is being said; nobody on screen speaks."
                % (audio_tag or "<Audio 1>"))
    if speech.mode == MUSIC:
        return ("THE RECORDING %s IS THE MUSIC BED. Nobody speaks: every "
                "`dialogue` and `speaker` is \"\". Pace the cuts to music."
                % (audio_tag or "<Audio 1>"))
    if speech.mode == NONE:
        return ("NOBODY SPEAKS. Every `dialogue` and `speaker` is \"\". Tell "
                "the story in pictures.")
    return ""


def writer_block(speech, voices=()):
    """What the prose writer must understand about sound, for the written modes
    that nodes_story does not already cover (native voices and narration)."""
    if speech.mode == NONE:
        return ("NOBODY SPEAKS in this video. Write no <d> lines, no quoted "
                "words, and no one talking. overall_soundscape is room tone "
                "and the natural sound of the action only.")
    if speech.mode not in (NATIVE, NARRATOR):
        return ""
    rows = [v for v in voices if v.get("voice")]
    lines = [
        "NO AUDIO IS SUPPLIED. H3 generates every voice from this prompt.",
        "- Each spoken line is written in H3's dialogue form, verbatim as "
        "given, and nowhere else.",
        "- overall_soundscape describes the speaking voice in exactly the "
        "wording below, then room tone and the natural sound of the action.",
        "- non_diegetic_music is N/A: a score generated clip by clip cannot "
        "run continuously across the cuts; music is added in the edit.",
    ]
    if speech.mode == NARRATOR:
        lines += ["- The narrator is never on screen and no mouth on screen "
                  "moves to the narration. Write it as: The narrator (S1) "
                  "says, <d>[English] the words</d>."]
    if rows:
        lines += ["", "THE VOICES, identical in every segment:"]
        lines += ["  %s %s: %s" % (v["label"], v["speaker"], v["voice"])
                  for v in rows]
    return "\n".join(lines)


def native_voices(beats_voices, speakers_in_order, narrator=False):
    """[{subject, label, speaker, voice}] for generated speech, checked.

    ``beats_voices`` is the director's reply and is untrusted: a voice for a
    subject that never speaks is dropped, a speaker with no voice gets a plain
    one, and speaker IDs are handed out in order of first line.
    """
    given = {}
    for row in beats_voices or []:
        if not isinstance(row, dict):
            continue
        subject = str(row.get("subject") or "").strip()
        voice = re.sub(r"\s+", " ", str(row.get("voice") or "")).strip(" .")
        if subject and voice:
            given.setdefault(subject.lower(), voice[:160])
    order = list(dict.fromkeys(s for s in speakers_in_order if s))
    if narrator:
        order = ["narrator"]
    out = []
    for i, subject in enumerate(order):
        voice = given.get(subject.lower()) or (
            "a clear, natural speaking voice" if not narrator
            else "a warm, clear narrator's voice at an unhurried pace")
        out.append({"audio": "", "subject": subject,
                    "label": "The narrator" if subject == "narrator" else subject,
                    "speaker": "(S%d)" % (i + 1), "voice": voice})
    return out


def native_soundscape(voices, speaker_tags):
    """overall_soundscape for generated speech, the voices worded identically."""
    heard = [v for v in voices if v["subject"] in speaker_tags]
    if not heard:
        return ("Nobody speaks in this segment and no mouth moves to words. "
                "Room tone and the natural sound of the action only.")
    said = "; ".join("%s %s speaks with this voice: %s"
                     % (v["label"], v["speaker"], v["voice"].rstrip("."))
                     for v in heard)
    return ("Speech is generated with the picture: %s. That voice is the same "
            "in every part of the video. Room tone and the natural sound of "
            "the action under it; no score." % said)


# "say" and "speak" too: "mouth forming words as they say, <d>...</d>" left
# "as they say,." behind when only "says" was known.
_SPEECH_VERBS = (r"(?:says|said|say|adds|continues|announces|explains|replies|"
                 r"asks|whispers|shouts|speaks|speak|tells|calls out|"
                 r"delivers(?: the line)?)")

# "... and says, <d>[English] words</d>" as one clause, with the action before
# it kept: "<Subject 1> sits at the desk and says, <d>...</d>" keeps "<Subject
# 1> sits at the desk".
_SPOKEN_CLAUSE = re.compile(
    r"\s*,?\s*(?:(?:<\s*Subject\s*\d+\s*>|[Tt]he narrator(?:, off camera,)?)"
    r"\s*\(S\d+(?:,\s*S\d+)*\)\s*,?\s*)?"
    r"(?:\band\s+|\bthen\s+|\bas\s+(?:he|she|they)\s+)?\b"
    + _SPEECH_VERBS + r"\b[^.<\"“]{0,50}?[:,]?\s*<d>.*?</d>\s*[.!?]?",
    re.IGNORECASE | re.DOTALL)
# A made-up line in plain quotes, in a sentence about speaking. A quote in any
# other sentence ("the card reads \"CURIOS\"") is on-screen text and stays.
_QUOTED_CLAUSE = re.compile(
    r"\s*,?\s*(?:\band\s+)?\b(?:" + _SPEECH_VERBS[3:-1] + r"|speaking|voice|"
    r"mouth\w*|lips?|words?|lines?)\b[^.!?\"“”<]{0,60}?[:,]?\s*"
    r"[\"“][^\"”]{2,}[\"”]\s*[.!?]?", re.IGNORECASE)


def _tidy(text, drop_ids=True):
    if drop_ids:
        text = re.sub(r"\s*\(S\d+(?:,\s*S\d+)*\)", "", text)
    text = re.sub(r"[ \t]{2,}", " ", text)
    text = re.sub(r"\s+([,.;:!?])", r"\1", text)
    text = re.sub(r"([.!?])\s*[,.;]+", r"\1", text)
    text = re.sub(r"\b(and|then)\s*([.!?])", r"\2", text, flags=re.IGNORECASE)
    # a clause cut straight after a shot marker, or after a kept line
    text = re.sub(r"(\[\s*Shot\s+\d+\s*\](?:\s*At\s+\d{1,2}:\d{2}(?:\.\d+)?\s*,?)?)"
                  r"\s*[.,;]\s*", r"\1 ", text, flags=re.IGNORECASE)
    text = re.sub(r"</d>\s*[.,;]", "</d>", text)
    text = re.sub(r"^\s*[.,;]\s*", "", text)
    # a sentence left starting in lower case after a cut clause
    text = re.sub(r"([.!?]\s+)([a-z])", lambda m: m.group(1) + m.group(2).upper(),
                  text)
    return text.strip()


def _cut_speech(text):
    """Every spoken clause and bare <d> gone. Returns (text, count)."""
    text, a = _SPOKEN_CLAUSE.subn(". ", text or "")
    text, b = re.subn(r"\s*,?\s*<d>.*?</d>\s*,?", " ", text,
                      flags=re.IGNORECASE | re.DOTALL)
    text, c = _QUOTED_CLAUSE.subn(". ", text)
    return _tidy(text), a + b + c


def strip_all_speech(prompt):
    """Remove every spoken line, for a segment in which nobody speaks.

    Returns (prompt, removed). drop_spoken_lines is the wrong tool here: it
    leaves the person "speaking, mouth matching the recording", and in these
    modes nobody's mouth moves to anything.
    """
    removed = 0
    for key in ("summary", "detailed_description"):
        text, count = _cut_speech(prompt.get(key) or "")
        removed += count
        prompt[key] = text or "N/A"
    return prompt, removed


_SHOT = re.compile(r"\[\s*Shot\s+\d+\s*\](?:\s*At\s+\d{1,2}:\d{2}(?:\.\d+)?\s*,?)?",
                   re.IGNORECASE)


def enforce_script(prompt, line, label, hold=False):
    """The planned line, and only it, in H3 dialogue form. Returns (prompt, fixed).

    Asked to use the line verbatim, the writer wrote "Something I made up"
    instead, or a second line of its own in plain quotes. Whatever it wrote is
    cut and the planned line is put back as one sentence, where its first line
    was (or at the end of the first shot that is not the airlock hold):
        <Subject 1> (S1) says, <d>[English] Hi, I'm Ashish.</d>
    """
    body = prompt.get("detailed_description") or ""
    if not line:
        text, count = _cut_speech(body)
        prompt["detailed_description"] = text or "N/A"
        return prompt, count > 0
    words = line.strip()
    if not re.search(r"[.!?\u2026]$", words):
        words += "."
    wanted = "%s says, <d>[English] %s</d>" % (label, words)
    if wanted in body and body.count("<d>") == 1 and not _QUOTED_CLAUSE.search(body):
        return prompt, False
    first = _SPOKEN_CLAUSE.search(body) or re.search(r"<d>.*?</d>", body,
                                                     re.IGNORECASE | re.DOTALL)
    marker = "\u0000H3LINE\u0000"
    if first:
        body = body[:first.start()] + ". " + marker + " " + body[first.end():]
    text, _ = _cut_speech(body)
    if marker in text:
        text = text.replace(marker, wanted)
    else:
        shots = list(_SHOT.finditer(text))
        at = 1 if hold and len(shots) > 1 else 0
        end = shots[at + 1].start() if len(shots) > at + 1 else len(text)
        text = text[:end].rstrip() + " " + wanted + " " + text[end:].lstrip()
    prompt["detailed_description"] = _tidy(text, drop_ids=False)
    return prompt, True


_QUOTED = re.compile(r'["“]([^"”]{8,})["”]')


def quoted_script(idea):
    """The lines the brief quotes, in order."""
    return [q.strip() for q in _QUOTED.findall(idea or "") if q.strip()]


def _flat(text):
    return re.sub(r"[^a-z0-9]+", " ", (text or "").lower()).strip()


def missing_quotes(idea, segments):
    """Quoted lines of the brief that no segment speaks."""
    said = _flat(" ".join(s.get("dialogue") or "" for s in segments))
    out = []
    for q in quoted_script(idea):
        words = _flat(q).split()
        if not words:
            continue
        head = " ".join(words[:6])
        if head not in said:
            out.append(q)
    return out
