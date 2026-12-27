"""Refining one segment from a note: only the shot description may move.

    python tests/test_refine.py

The model is stubbed, and stubbed adversarially — a well-behaved stub would
prove nothing here, since the whole job is surviving a model that drops tags,
loses the spoken line, or rewrites sections it was told not to touch.
"""

import os
import shutil
import sys
import tempfile
import types

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Never the user's folders. Under ComfyUI's embedded Python folder_paths
# imports, paths.py then resolves to the REAL output directory, and every test
# project was written into ComfyUI/output/h3_planner beside the user's own.
# Blocking the import makes paths.py fall back to the throwaway home folder.
sys.modules["folder_paths"] = None

WORK = tempfile.mkdtemp(prefix="h3refine_")
os.environ["USERPROFILE"] = os.environ["HOME"] = WORK

from h3_planner import engine, refine, store  # noqa: E402

FAILED = []


def check(label, got, want):
    if got == want:
        print("  ok   %s" % label)
    else:
        FAILED.append(label)
        print("  FAIL %s\n       got  %r\n       want %r" % (label, got, want))


def ok(label, condition, detail=""):
    check(label + (" (%s)" % detail if detail else ""), bool(condition), True)


SECS = ("subject_definitions", "summary", "retention_analysis",
        "detailed_description", "overall_soundscape", "non_diegetic_music")

ORIGINAL = {
    "subject_definitions": "<Subject 1> a young man in a black jacket. "
                           "<Subject 2> a glass bottle with a gold cap.",
    "summary": "A rooftop at golden hour.",
    "retention_analysis": "<Subject 1>: fully_preserved. <Audio 1>: fully_copy.",
    "detailed_description": (
        "[Shot 1] Cinematic 35mm, <Subject 1> walks toward camera holding "
        "<Subject 2>. He says, <d>[English] This is the one.</d> "
        "[Shot 2] At 00:02.500, he lifts <Subject 2> to the light."),
    "overall_soundscape": "All audio comes from <Audio 1>, used exactly as "
                          "supplied. No additional sound is present.",
    "non_diegetic_music": "N/A - the audio is supplied by <Audio 1>.",
}

CONTEXT = {
    "style_prefix": "Cinematic 35mm",
    "world": "A rooftop at golden hour.",
    "backend": {"provider": "Ollama (Local)", "ollama_model": "qwen3-vl:8b",
                "ollama_url": "http://127.0.0.1:11434", "temperature": 0.3},
}


def seg_of(prompt=None, link="cut", state=store.PENDING):
    return {"id": "seg_02", "index": 1, "target_duration": 5.167,
            "render_duration": 5.167, "link": link, "state": state,
            "prompt": dict(prompt if prompt is not None else ORIGINAL),
            "seed": 1, "refine_seed": 2, "clips": {}}


def timeline_of(seg):
    return {"version": 1, "project": "t", "context": dict(CONTEXT),
            "segments": [seg]}


REPLIES = []


JUDGE = []


def stub(cfg, system, user, schema, required_keys=(), min_words=0, images=None):
    if system == refine.JUDGE_SYSTEM:
        STATE["judged"] += 1
        STATE["last_judge"] = user
        verdict = JUDGE.pop(0) if JUDGE else []
        if verdict == "raise":
            raise RuntimeError("judge offline")
        return {"unmet": verdict}, "stub"
    STATE["calls"] += 1
    STATE["last_user"] = user
    reply = REPLIES.pop(0) if REPLIES else None
    if reply is None:
        return None, "stub"
    if isinstance(reply, dict):
        return dict(reply), "stub"
    return ({"detailed_description": reply}, "stub")


STATE = {"calls": 0, "last_user": "", "judged": 0, "last_judge": ""}

engine.available = lambda: True
engine.backend_config = lambda **kw: types.SimpleNamespace(**kw)
engine.json_schema = lambda p, r: {}
engine.clean = lambda v: "" if v is None else str(v).strip()
engine.fix_shot_times = lambda t, d: t
engine.generate = stub

GOOD = ("[Shot 1] Cinematic 35mm, <Subject 1> walks AWAY from a low camera "
        "holding <Subject 2>. He says, <d>[English] This is the one.</d> "
        "[Shot 2] At 00:02.500, he lifts <Subject 2> to the light.")

try:
    # ----------------------------------------------------------------------
    print("\na good revision")
    STATE["calls"] = 0
    REPLIES[:] = [GOOD]
    seg = seg_of()
    msg = refine.refine_segment(timeline_of(seg), seg, "make it a low angle, "
                                "he should walk away from camera")
    ok("it reports what it did", "seg_02" in msg, msg[:80])
    check("one revision was enough", STATE["calls"], 1)
    check("and it was checked against the note once", STATE["judged"], 1)
    ok("the status says the note was met", "every point is met" in msg, msg)
    ok("the description changed",
       "walks AWAY" in seg["prompt"]["detailed_description"])

    for key in ("subject_definitions", "overall_soundscape",
                "non_diegetic_music"):
        check("%s is untouched" % key, seg["prompt"][key], ORIGINAL[key])
    ok("the summary keeps its words, with its task type in front",
       seg["prompt"]["summary"].endswith("A rooftop at golden hour.")
       and seg["prompt"]["summary"].startswith("["), seg["prompt"]["summary"])
    ok("the retention keeps its lines, and gains one for every reference used",
       "<Subject 1>: fully_preserved." in seg["prompt"]["retention_analysis"]
       and "<Subject 2>" in seg["prompt"]["retention_analysis"],
       seg["prompt"]["retention_analysis"])

    ok("the note reached the model", "low angle" in STATE["last_user"])
    ok("the model was told which tags must survive",
       "<Subject 1>" in STATE["last_user"] and "<Subject 2>" in STATE["last_user"])
    ok("and the spoken line", "This is the one" in STATE["last_user"])
    ok("the note is remembered on the segment",
       "low angle" in seg.get("refine_note", ""))
    ok("the spec hash changed, so the stored clip is invalidated",
       seg["spec_hash"] != store.spec_hash(
           dict(seg, prompt=ORIGINAL)))

    # ----------------------------------------------------------------------
    print("\nthe model misbehaving")

    # drops a tag -> rejected, retried, accepted on the second reply
    STATE["calls"] = 0
    JUDGE[:] = []
    REPLIES[:] = ["[Shot 1] Cinematic 35mm, a man walks away holding a bottle.",
                  GOOD]
    seg = seg_of()
    refine.refine_segment(timeline_of(seg), seg, "low angle")
    check("a dropped tag is retried", STATE["calls"], 2)
    ok("and the tags are back",
       "<Subject 1>" in seg["prompt"]["detailed_description"]
       and "<Subject 2>" in seg["prompt"]["detailed_description"])

    # drops the spoken line, twice -> refused, segment untouched
    STATE["calls"] = 0
    silent = ("[Shot 1] Cinematic 35mm, <Subject 1> walks away from a low "
              "camera holding <Subject 2>. [Shot 2] At 00:02.500, he lifts it.")
    REPLIES[:] = [silent, silent]
    seg = seg_of()
    before = dict(seg["prompt"])
    try:
        refine.refine_segment(timeline_of(seg), seg, "low angle")
        ok("losing the spoken line is refused", False, "it was accepted")
    except RuntimeError as ex:
        ok("losing the spoken line is refused", "spoken line" in str(ex),
           str(ex)[:90])
    check("and the segment is exactly as it was", seg["prompt"], before)

    # returns nothing at all
    STATE["calls"] = 0
    REPLIES[:] = [None, None]
    seg = seg_of()
    before = dict(seg["prompt"])
    try:
        refine.refine_segment(timeline_of(seg), seg, "low angle")
        ok("an empty reply is refused", False, "it was accepted")
    except RuntimeError:
        ok("an empty reply is refused", True)
    check("the segment survives that too", seg["prompt"], before)

    # tries to introduce a tag the segment never had
    STATE["calls"] = 0
    REPLIES[:] = [GOOD.replace("<Subject 2>", "<Subject 2> and <Video 1>")]
    seg = seg_of()
    refine.refine_segment(timeline_of(seg), seg, "add a video reference")
    ok("a tag the segment never cited is stripped",
       "<Video 1>" not in seg["prompt"]["detailed_description"],
       seg["prompt"]["detailed_description"][:110])

    # rewrites the style prefix away
    STATE["calls"] = 0
    REPLIES[:] = [GOOD.replace("[Shot 1] Cinematic 35mm, ", "[Shot 1] ")]
    seg = seg_of()
    refine.refine_segment(timeline_of(seg), seg, "low angle")
    ok("the style prefix is put back",
       seg["prompt"]["detailed_description"].startswith(
           "[Shot 1] Cinematic 35mm"),
       seg["prompt"]["detailed_description"][:60])

    # ----------------------------------------------------------------------
    print("\na note that changes who is on screen")
    # The user's seg_03 of a band video. The note stopped the singer singing
    # and gave the last shot to the drummer alone; the old refine rewrote the
    # description only, so retention still said "vocal performance directly
    # reused", and it refused to take anyone out of the shot.
    BAND = {
        "subject_definitions": (
            "<Subject 1> is lead singer, from <Picture 2>: long dark hair.\n"
            "<Subject 3> is drummer, from <Picture 2>: black beanie.\n"
            "<Subject 5> is keyboardist, from <Picture 2>: hooded jacket."),
        "summary": "[reference generation + audio reuse] The band plays on "
                   "the stage from <Picture 1>.",
        "retention_analysis": (
            "<Subject 1> (appears in [Shot 1], [Shot 2]): fully_preserved - "
            "lead singer's appearance and vocal performance directly reused. "
            "<Subject 3> (appears in [Shot 1], [Shot 2]): fully_preserved - "
            "drummer.<Subject 5> (appears in [Shot 2]): weak_reference - "
            "keyboardist. <Picture 1> ([Shot 1]): fully_preserved - stage. "
            "<Audio 1>: fully_copy, all shots."),
        "detailed_description": (
            "[Shot 1] Cinematic 35mm, <Subject 1> sings into the mic on "
            "<Picture 1> while <Subject 3> drums. [Shot 2] At 00:02.938, "
            "<Subject 3> hits the cymbals, <Subject 5> partially visible."),
        "overall_soundscape": "All audio comes from <Audio 1>. No additional "
                              "sound is present.",
        "non_diegetic_music": "N/A - the audio is supplied by <Audio 1>.",
    }
    NOTE = ("the lead singer is not singing. he is just headbanging with the "
            "music. in the last shot only the drummer, no lead singer or "
            "others.")
    HALF = {  # what the old refine produced: description half done
        "detailed_description": (
            "[Shot 1] Cinematic 35mm, <Subject 1> vibes away from the mic on "
            "<Picture 1> while <Subject 3> drums. [Shot 2] At 00:02.938, "
            "<Subject 3> hits the cymbals, <Subject 5> partially visible."),
        "summary": BAND["summary"],
        "retention_analysis": BAND["retention_analysis"]}
    FULL = {
        "detailed_description": (
            "[Shot 1] Cinematic 35mm, <Subject 1> headbangs to the music on "
            "<Picture 1>, mouth closed, while <Subject 3> drums. [Shot 2] At "
            "00:02.938, only <Subject 3> in frame, hitting the cymbals."),
        "summary": "[reference generation + audio reuse] The singer "
                   "headbangs; the last shot belongs to the drummer.",
        "retention_analysis": (
            "<Subject 1> (appears in [Shot 1]): fully_preserved - appearance "
            "and headbanging; no singing. <Subject 3> (appears in [Shot 1], "
            "[Shot 2]): fully_preserved - drummer. <Picture 1> ([Shot 1]): "
            "fully_preserved - stage. <Subject 5> (appears in [Shot 2]): "
            "weak_reference - keyboardist.")}

    STATE["calls"] = STATE["judged"] = 0
    REPLIES[:] = [HALF, FULL]
    JUDGE[:] = [["retention still says 'vocal performance directly reused'",
                 "<Subject 5> is still in the last shot"], []]
    seg = seg_of(prompt=BAND)
    msg = refine.refine_segment(timeline_of(seg), seg, NOTE)
    p = seg["prompt"]
    check("a half-done revision is sent back once", STATE["calls"], 2)
    ok("with exactly what was missing",
       "vocal performance directly reused" in STATE["last_user"]
       and "<Subject 5> is still in the last shot" in STATE["last_user"])
    ok("the judge saw every revised section, not just the description",
       "retention_analysis:" in STATE["last_judge"]
       and "summary:" in STATE["last_judge"])
    ok("the description, summary and retention all changed",
       "headbangs" in p["detailed_description"] and "headbangs" in p["summary"]
       and "no singing" in p["retention_analysis"], msg)
    ok("retention no longer keeps the singing",
       "vocal performance" not in p["retention_analysis"])
    ok("the keyboardist the note took out is gone from every section",
       all("<Subject 5>" not in p[k] for k in SECS), msg)
    ok("including his definition and his retention line",
       "keyboardist" not in p["subject_definitions"]
       and "keyboardist" not in p["retention_analysis"])
    ok("the others keep their definitions word for word",
       "<Subject 1> is lead singer, from <Picture 2>: long dark hair."
       in p["subject_definitions"]
       and "<Subject 3> is drummer" in p["subject_definitions"])
    ok("the sound sections are untouched",
       p["overall_soundscape"] == BAND["overall_soundscape"])
    ok("the status names who was taken out, and that the note is met",
       "took out <Subject 5>" in msg and "every point is met" in msg, msg)

    # the judge is never satisfied: kept, but said plainly
    STATE["calls"] = 0
    REPLIES[:] = [HALF, HALF]
    JUDGE[:] = [["the singer still sings"], ["the singer still sings"]]
    seg = seg_of(prompt=BAND)
    msg = refine.refine_segment(timeline_of(seg), seg, NOTE)
    ok("a revision that never meets the note says NOT DONE, and what",
       "NOT DONE: the singer still sings" in msg, msg)

    # qwen3-vl:8b on the real seg_03: the segment copied back, word for word,
    # every attempt. That was applied as a success that changed nothing.
    STATE["calls"] = 0
    ECHO = {k: BAND[k] for k in ("summary", "retention_analysis",
                                 "detailed_description")}
    REPLIES[:] = [ECHO, ECHO, ECHO]
    JUDGE[:] = [["the singer still sings"]] * 3
    seg = seg_of(prompt=BAND)
    before = dict(seg["prompt"])
    try:
        refine.refine_segment(timeline_of(seg), seg, NOTE)
        ok("a copy of the original is refused", False, "it was applied")
    except RuntimeError as ex:
        ok("a copy of the original is refused, and says why",
           "returned the segment unchanged" in str(ex), str(ex)[:120])
    check("and the segment is exactly as it was", seg["prompt"], before)
    ok("the model was told it copied the segment back",
       "returned the segment unchanged" in STATE["last_user"])
    check("it was given three tries", STATE["calls"], 3)
    ok("and asked to list its edits first", "edits" in refine.REFINE_SYSTEM)

    # the judge cannot be reached: the revision stands, unverified
    REPLIES[:] = [FULL]
    JUDGE[:] = ["raise"]
    seg = seg_of(prompt=BAND)
    msg = refine.refine_segment(timeline_of(seg), seg, NOTE)
    ok("an unreachable judge is reported, not hidden",
       "could not check it against your note" in msg, msg)

    # a subject taken out takes his spoken line with him
    SPEAKS = dict(BAND, detailed_description=BAND["detailed_description"]
                  + " <Subject 5> (S2) shouts, <d>[English] Louder!</d>")
    REPLIES[:] = [FULL]
    JUDGE[:] = [[]]
    seg = seg_of(prompt=SPEAKS)
    msg = refine.refine_segment(timeline_of(seg), seg, NOTE)
    ok("a line whose speaker the note removed is not required",
       "revised" in msg and "Louder" not in seg["prompt"]["detailed_description"],
       msg)

    # the planner's repairs apply to a refine too
    tl = timeline_of(seg_of(prompt=BAND))
    tl["context"]["plan"] = {"plan": {"performer": 1, "performance": "sings"}}
    tl["context"]["picture_jobs"] = {"1": "frame", "2": "identity"}
    seg = tl["segments"][0]
    REPLIES[:] = [dict(FULL, detailed_description=(
        "[Shot 1] Cinematic 35mm, the scene opens on <Picture 2> as "
        "<Subject 1> headbangs. <Subject 3> drums, mouth matching the "
        "words as he sings. [Shot 2] At 00:02.938, only <Subject 3>."))]
    JUDGE[:] = [[]]
    refine.refine_segment(tl, seg, NOTE)
    body = seg["prompt"]["detailed_description"]
    ok("a character sheet used as a frame becomes the stage picture",
       "opens on <Picture 1>" in body, body[:140])
    ok("and only the named performer may sing",
       "as he sings" not in body, body)

    # ----------------------------------------------------------------------
    print("\nrefusals")
    for kwargs, needle, label in (
        ({"note": ""}, "describe what should change", "an empty note"),
        ({"note": "x", "seg": seg_of(prompt={k: "" for k in SECS})},
         "no written prompt", "a segment with no prompt"),
        ({"note": "x", "seg": seg_of(state=store.LOCKED)},
         "locked", "a locked segment"),
    ):
        target = kwargs.get("seg") or seg_of()
        REPLIES[:] = [GOOD]
        try:
            refine.refine_segment(timeline_of(target), target, kwargs["note"])
            ok("refuses %s" % label, False, "it proceeded")
        except RuntimeError as ex:
            ok("refuses %s" % label, needle in str(ex), str(ex)[:80])

    # A Slicer or Beat Map timeline records no provider, because neither
    # uses a model. Refusing those made refine useless for the whole
    # music-video path, so it borrows local Ollama instead.
    seg = seg_of()
    tl = timeline_of(seg)
    tl["context"].pop("backend")
    REPLIES[:] = [GOOD]
    msg = refine.refine_segment(tl, seg, "low angle")
    ok("a timeline with no provider still refines", "revised" in msg,
       msg[:90])
    ok("and it says the model was borrowed", "local Ollama" in msg,
       msg[:120])
    ok("the revision still landed",
       "walks AWAY" in seg["prompt"]["detailed_description"])
    cfg, borrowed = refine.backend_config({})
    ok("the fallback is flagged as borrowed", borrowed)
    cfg2, borrowed2 = refine.backend_config(
        {"backend": {"provider": "Google Gemini"}})
    ok("a recorded provider is not borrowed", not borrowed2)

    # ----------------------------------------------------------------------
    print("\nthe API key is never written to disk")
    ctx = {}
    store.remember_backend(ctx, {
        "provider": "Google Gemini", "api_model": "gemini-2.0-flash",
        "api_key": "AIzaSyTOTALLY-SECRET", "temperature": 0.3,
        "ollama_url": "http://127.0.0.1:11434"})
    ok("the provider is remembered", ctx["backend"]["provider"] == "Google Gemini")
    ok("the model is remembered",
       ctx["backend"]["api_model"] == "gemini-2.0-flash")
    check("the key is absent", "api_key" in ctx["backend"], False)
    ok("and nowhere in the block at all",
       "SECRET" not in repr(ctx), repr(ctx)[:80])

finally:
    shutil.rmtree(WORK, ignore_errors=True)

print("\n%s" % ("FAILED: " + ", ".join(FAILED) if FAILED else "all checks passed"))
sys.exit(1 if FAILED else 0)
