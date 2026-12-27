"""Revise ONE segment's shot description from a note, in place.

The whole point is that nothing else moves. A plan is usually 80% right and one
shot is wrong, and replanning to fix that shot rewrites the other nine. So only
this segment changes, and in it only what the note affects.

The description, summary and retention are revised together. Revising the
description alone left a note to stop the singer singing with a retention line
still saying "vocal performance directly reused": H3 was told both.

The reference tags are guaranteed rather than requested: the set of tags this
segment may cite is read out of the prompt it already has, so a revision can
never introduce a tag the cast lacks. It may take one OUT, but only when the
note asks for that ("only the drummer"); otherwise a dropped tag is a lost
character and the revision is retried. A second model call checks the result
against the note, and the status says plainly what is still not done.

Runs inside the ComfyUI server process, from the timeline's own routes, so a
card can be fixed without re-queueing the graph.

Works on any H3 timeline whatever wrote it — Story Planner, Segment Prompter or
Slicer — because it reads the finished prompt rather than the planner's state.
"""

import difflib
import os
import re

from . import engine, splitter, store, vocals
from .nodes_plan import cited_tags, flatten_prompt
from .nodes_prompt import (SECTIONS, TAG_RE, bind_tags, canonical_subjects,
                           complete_retention, drop_placeholder_dialogue,
                           enforce_audio_exact, enforce_picture_jobs,
                           fix_summary_type, only_performer_sings,
                           renumber_shots, scope_to_shots, section_text,
                           strip_unknown_tags)

# Kept out of the timeline deliberately: a key written to disk travels with
# every workflow JSON and every screenshot. The provider is remembered, the
# secret is read from the environment when it is needed.
BACKEND_FIELDS = store.BACKEND_FIELDS

REFINE_SYSTEM = """
You are revising ONE segment of an existing video prompt. A director has given
you a note about what is wrong with it.

Revise the segment so it satisfies the note, and change NOTHING the note does
not affect. This is a revision, not a fresh draft.

First list your edits in "edits": one entry per concrete change, quoting
the words you replace and the words that replace them. Then return the three
sections with exactly those edits made, revised together so they never
contradict each other:
- detailed_description: the shots.
- summary: one or two sentences on what this segment is. It starts with the
  task type in square brackets, as the current summary does.
- retention_analysis: one line per reference the description still uses,
  saying how it is used. It must agree with the description: a subject who no
  longer sings must not have a "vocal performance" retained.

RULES

- Never add a reference tag that is not in the current segment. Keep every tag
  exactly as written: <Subject 1>, <Picture 2>, <Audio 1>.
- If the note takes someone or something OUT of the segment ("only the
  drummer", "no lead singer"), remove that tag from every section you return.
  Otherwise keep every tag: a tag you drop is a character who disappears.
- Every spoken line of a subject still on screen survives word for word, inside
  its <d>[Language] ...</d> tags, with the same speaker ID.
- The style prefix stays at the very start of [Shot 1].
- The segment's length. [Shot 1] carries no timestamp; later shots are
  "[Shot N] At MM:SS.mmm", strictly increasing and all below the rendered
  duration given to you.

Copying the current segment back is not a revision. Every part of it the note
is about must read differently afterwards.

REPLY FORMAT. Return one JSON object with exactly these keys:
{"edits": ["...", "..."], "summary": "...", "retention_analysis": "...",
 "detailed_description": "..."}
"edits" is a list of strings; the other three are each ONE string, never a
list or an object.
""".strip()

# A second, short call that reads the revision against the note. The revise
# call "succeeded" on a note to stop the singer singing while retention still
# said "vocal performance directly reused" and the keyboardist stayed in a
# shot the note gave to the drummer alone.
JUDGE_SYSTEM = """
You check whether a revised video segment does what a director's note asked.

List every requirement of the note that the revised segment does not meet,
and every sentence in any section that still says the opposite of the note.
Be concrete: quote the offending words. Return an empty list when the note is
fully met. Return JSON only: {"unmet": ["...", "..."]}.
""".strip()

# Words that mean the note takes someone out of the segment. Without one, a
# dropped tag is the model losing a character, and the revision is retried.
_REMOVAL_RE = re.compile(
    r"\b(?:no|only|just|remove\w*|without|hide|drop|exclude\w*|leave out|"
    r"cut out|nobody else|no one else|not (?:in|visible|shown|show|seen)|"
    r"don'?t show|do not show|out of (?:frame|shot|the shot))\b",
    re.IGNORECASE)



DEFAULT_BACKEND = {
    "provider": "Ollama (Local)",
    "ollama_url": "http://127.0.0.1:11434",
    "temperature": 0.3,
}


def backend_config(context):
    """Rebuild the provider config, taking the key from the environment.

    Falls back to local Ollama when the timeline records nothing. It often
    records nothing for a good reason: the Slicer and the Beat Map write a
    whole timeline without a model anywhere, so there is no provider to
    remember — and refusing to refine those made the feature useless for the
    entire music-video path, which is the path it was asked for. Refining needs
    *a* model, not the one that wrote the prompt.
    """
    saved = dict((context or {}).get("backend") or {})
    borrowed = not saved
    if borrowed:
        saved = dict(DEFAULT_BACKEND)
        saved["ollama_model"] = engine.default_ollama_model()
    saved.setdefault("provider", "Ollama (Local)")
    saved["api_key"] = ""       # engine falls back to the provider's env var
    try:
        return engine.backend_config(**saved), borrowed
    except TypeError:
        # An older engine that does not accept one of the saved keys.
        keep = {k: v for k, v in saved.items()
                if k in BACKEND_FIELDS or k == "api_key"}
        return engine.backend_config(**keep), borrowed


def _tag_set(prompt):
    """Every tag this prompt cites, as {kind: {numbers}}."""
    return {kind: set(numbers) for kind, numbers in cited_tags(prompt).items()}


def _spoken(text):
    """The dialogue lines in a description, for checking they survive."""
    return [m.strip() for m in
            re.findall(r"<d>\s*(?:\[[^\]]*\]\s*)?(.*?)</d>", text or "",
                       re.IGNORECASE | re.DOTALL) if m.strip()]


def _force_prefix(body, prefix):
    """The style prefix at the head of [Shot 1], exactly once."""
    body = (body or "").strip()
    if not prefix:
        return body
    flat = lambda v: re.sub(r"[^a-z0-9]+", "", (v or "").lower())
    head_flat = flat(prefix)
    marker = splitter.SHOT_RE.search(body)
    if marker and marker.start() > 0:
        lead = body[:marker.start()]
        if flat(lead) and head_flat.startswith(flat(lead)[:len(head_flat)]):
            body = body[marker.start():]
            marker = splitter.SHOT_RE.search(body)
    if not marker:
        return "[Shot 1] %s, %s" % (prefix.rstrip(" ,"), body.lstrip())
    head, rest = body[:marker.end()], body[marker.end():].lstrip()
    rest = re.sub(r"^[,\s]+", "", rest)
    if flat(rest).startswith(head_flat):
        return "%s %s" % (head.rstrip(), rest)
    return "%s %s, %s" % (head.rstrip(), prefix.rstrip(" ,"), rest)


def _present(prompt):
    """Tags the segment shows: those cited in its description or summary."""
    found = {}
    for key in ("detailed_description", "summary"):
        for kind, numbers in cited_tags({key: prompt.get(key, "")}).items():
            found.setdefault(kind, set()).update(numbers)
    return found


def _repair_context(context):
    """What the planner recorded about this project, for the same repairs."""
    context = context or {}
    jobs = {}
    for number, job in (context.get("picture_jobs") or {}).items():
        try:
            jobs[int(number)] = job
        except (TypeError, ValueError):
            continue
    plan = ((context.get("plan") or {}).get("plan") or {})
    return jobs, plan.get("performer"), plan.get("performance", "")


def _assemble(revised, original, seg, context, allowed):
    """Enforce on the revision everything the original was held to.

    ``revised`` holds the model's detailed_description, summary and
    retention_analysis; any it left empty keeps the original's. Returns
    (prompt, removed tags).
    """
    prompt = dict(original)
    for key in ("detailed_description", "summary", "retention_analysis"):
        text = section_text(revised, key)
        if text:
            prompt[key] = text

    if allowed:
        prompt, _ = bind_tags(prompt, allowed)
        prompt, _ = strip_unknown_tags(prompt, allowed)
    # The tag passes re-join sentences with spaces, which reported the
    # definitions as changed when not a word of them had.
    prompt["subject_definitions"] = original.get("subject_definitions", "N/A")

    # What left the segment: a tag the original showed and the revision does
    # not. Its definition and retention line go with it, or H3 is told to
    # keep a character the description no longer contains.
    before, after = _present(original), _present(prompt)
    removed = sorted("<%s %d>" % (kind, n) for kind, numbers in before.items()
                     for n in numbers - after.get(kind, set())
                     if kind in ("Subject", "Picture"))
    if removed:
        gone = re.compile("|".join(re.escape(t) for t in removed))
        lines = re.split(r"(?:\r?\n|(?<=[.!?;])\s+)",
                         re.sub(r"([.;])(?=<)", r"\1 ",
                                prompt.get("retention_analysis") or ""))
        prompt["retention_analysis"] = " ".join(
            line for line in lines if line.strip()
            and not (TAG_RE.search(line)
                     and gone.match(TAG_RE.search(line).group(0))))
        # Cited by the other sections only: the definitions cite every
        # subject they define, so counting them kept the one taken out.
        kept = canonical_subjects(
            original.get("subject_definitions", ""),
            cited_tags({k: v for k, v in prompt.items()
                        if k != "subject_definitions"}))
        prompt["subject_definitions"] = kept or "N/A"

    # The track this prompt already says it is built on. The lowest number is
    # only a fallback: a video card's own sound is numbered before the voice
    # recording, so "first" would hand the scene to the wrong track.
    built_on = re.search(r"comes from (<Audio \d+>)",
                         str(original.get("overall_soundscape") or ""))
    audio_tag = built_on.group(1) if built_on else next(
        ("<Audio %d>" % n for n in sorted(allowed.get("Audio", ()))), "")
    if audio_tag:
        # Wanted for its invented-ambience strip and the audio retention
        # line; the two sound sections are the author's and are restored
        # below. The clip's vocal state comes along, or a revision of an
        # instrumental clip could put the singing back.
        prompt, _ = enforce_audio_exact(
            prompt, audio_tag, clip_vocals=vocals.for_segment(context, seg))

    jobs, performer, performance = _repair_context(context)
    if jobs:
        prompt, _ = enforce_picture_jobs(prompt, jobs, performance)
    prompt, _ = drop_placeholder_dialogue(prompt)
    if performer:
        prompt, _ = only_performer_sings(prompt, performer)
    kinds = [{"kind": kind} for kind in allowed]
    prompt["summary"] = fix_summary_type(
        prompt.get("summary"), {"members": kinds},
        (context or {}).get("audio_role", "performed on camera"))

    body = prompt["detailed_description"]
    body = _force_prefix(body, str((context or {}).get("style_prefix") or ""))
    body = renumber_shots(body)
    render = seg.get("render_duration") or seg["target_duration"]
    try:
        body = engine.fix_shot_times(body, render)
    except Exception:
        pass        # no engine bridge: the model's own timings stand
    prompt["detailed_description"] = body.strip() or original.get(
        "detailed_description", "")
    prompt, _ = scope_to_shots(prompt)
    prompt, _ = complete_retention(prompt, jobs)

    # The two sound sections are the author's, untouched.
    out = {k: prompt.get(k, original.get(k, "N/A")) for k in SECTIONS}
    for key in ("overall_soundscape", "non_diegetic_music"):
        out[key] = original.get(key, "N/A")
    return out, removed


def _judge(cfg, note, candidate):
    """What the revision still fails to do, per a second read. None if unknown."""
    user = "\n".join([
        "THE NOTE:", note, "",
        "THE REVISED SEGMENT:",
        "summary: " + candidate.get("summary", ""),
        "retention_analysis: " + candidate.get("retention_analysis", ""),
        "detailed_description: " + candidate.get("detailed_description", ""),
    ])
    try:
        obj, _ = engine.generate(
            cfg, JUDGE_SYSTEM, user,
            engine.json_schema({"unmet": {"type": "array",
                                          "items": {"type": "string"}}},
                               ["unmet"]))
    except Exception:
        return None
    unmet = (obj or {}).get("unmet")
    if not isinstance(unmet, list):
        return None
    return [str(u).strip()[:200] for u in unmet if str(u).strip()]


# Above this, a revision is the original copied back. qwen3-vl:8b returned
# the user's seg_03 description word for word on both attempts, and it was
# applied as a success that changed nothing.
SAME_RATIO = 0.97


def _unchanged(candidate, original):
    """True when no section the model revises reads materially differently."""
    return all(difflib.SequenceMatcher(
        None, candidate.get(k, ""), original.get(k, "")).ratio() >= SAME_RATIO
        for k in ("detailed_description", "summary", "retention_analysis"))


def refine_segment(timeline, seg, note, attempts=3):
    """Revise one segment to satisfy ``note``.

    Returns a human-readable status. Raises RuntimeError when nothing usable
    came back, leaving the segment exactly as it was.
    """
    note = (note or "").strip()
    if not note:
        raise RuntimeError("nothing to do — describe what should change.")
    original = seg.get("prompt")
    if not isinstance(original, dict) or not original.get("detailed_description"):
        raise RuntimeError(
            "%s has no written prompt yet. Plan it first, then refine."
            % seg["id"])
    if seg.get("state") == store.LOCKED:
        raise RuntimeError(
            "%s is locked. Unlock it before refining." % seg["id"])
    if not engine.available():
        raise RuntimeError(engine.MISSING)

    context = timeline.get("context") or {}
    cfg, borrowed = backend_config(context)
    schema = engine.json_schema(dict(
        {"edits": {"type": "array", "items": {"type": "string"}}},
        **{k: {"type": "string"} for k in ("summary", "retention_analysis",
                                          "detailed_description")}),
        ["edits", "summary", "retention_analysis", "detailed_description"])

    allowed = _tag_set(original)
    removal_asked = bool(_REMOVAL_RE.search(note))
    render = seg.get("render_duration") or seg["target_duration"]

    tag_list = ", ".join(
        "<%s %d>" % (kind, n) for kind in sorted(allowed)
        for n in sorted(allowed[kind])) or "(none)"
    lines = [
        "THE NOTE FROM THE DIRECTOR:",
        note,
        "",
        "SEGMENT LENGTH",
        "  rendered duration: %.3fs — no timestamp may reach this" % render,
        "  planned duration:  %.3fs" % seg["target_duration"],
        "",
        "TAGS IN THIS SEGMENT — cite no others%s:" % (
            "; remove any the note takes out" if removal_asked
            else "; keep every one"),
        "  " + tag_list,
    ]
    spoken = _spoken(original["detailed_description"])
    if spoken:
        lines += ["", "SPOKEN LINES THAT MUST SURVIVE WORD FOR WORD, for "
                  "every speaker still on screen:"] + \
            ["  " + line for line in spoken]
    if context.get("style_prefix"):
        lines += ["", "STYLE PREFIX, verbatim at the head of [Shot 1]:",
                  "  " + context["style_prefix"]]
    if context.get("world"):
        lines += ["", "THE WORLD, unchanged:", str(context["world"])[:600]]
    lines += ["", "WHO IS WHO (for reference, do not return):",
              original.get("subject_definitions", ""),
              "", "THE CURRENT SEGMENT:",
              "summary: " + original.get("summary", ""),
              "retention_analysis: " + original.get("retention_analysis", ""),
              "detailed_description: " + original["detailed_description"]]

    problems, unmet, best = [], None, None
    # Every attempt's reason, for the refusal: the last attempt returning
    # nothing used to hide that the earlier ones lost the spoken line.
    seen_problems = []
    for attempt in range(1, int(attempts) + 1):
        user = "\n".join(lines)
        if attempt > 1 and problems:
            user += ("\n\nYOUR PREVIOUS REVISION WAS REJECTED: %s. Fix that and "
                     "keep everything else." % "; ".join(problems))
        elif attempt > 1 and unmet:
            user += ("\n\nYOUR PREVIOUS REVISION DID NOT DO WHAT THE NOTE "
                     "ASKED: %s. Fix every one of these." % "; ".join(unmet))
        try:
            obj, _ = engine.generate(cfg, REFINE_SYSTEM, user, schema,
                                     required_keys=("detailed_description",))
        except Exception as ex:
            if borrowed:
                raise RuntimeError(
                    "refining needs a language model, and this timeline "
                    "was written without one (the Slicer and Beat Map use "
                    "no model at all), so local Ollama at %s was tried and "
                    "failed: %s. Start Ollama, or plan this project once "
                    "with the Story Planner or Segment Prompter so the "
                    "provider is recorded."
                    % (DEFAULT_BACKEND["ollama_url"], ex))
            raise RuntimeError("the provider failed: %s" % ex)
        if not section_text(obj, "detailed_description"):
            problems = ["it returned nothing"]
            if problems[0] not in seen_problems:
                seen_problems.append(problems[0])
            continue

        candidate, removed = _assemble(obj, original, seg, context, allowed)
        problems = []
        if _unchanged(candidate, original):
            problems.append("it returned the segment unchanged — rewrite the "
                            "sentences the note is about")

        if removed and not removal_asked:
            problems.append("it dropped %s, which the note did not take out"
                            % ", ".join(removed))
        still = _present(candidate)
        have = " ".join(_spoken(candidate["detailed_description"])).lower()
        for sentence in re.split(r"(?<=[.!?])\s+", original["detailed_description"]):
            for line in _spoken(sentence):
                speakers = {n for k, n in TAG_RE.findall(sentence)
                            if k.lower() == "subject"}
                on_screen = (not speakers or any(
                    int(n) in still.get("Subject", set()) for n in speakers))
                if on_screen and line.lower()[:40] not in have:
                    problems.append("it lost the spoken line %r" % line[:50])
        if problems:
            seen_problems.extend(p for p in problems if p not in seen_problems)
            continue

        unmet = _judge(cfg, note, candidate)
        if best is None or (unmet is not None and len(unmet) <= len(best[2] or [])):
            best = (candidate, removed, unmet)
        if not unmet:
            break

    if best is None:
        raise RuntimeError(
            "%s was left unchanged: %s. Try a more specific note, or edit the "
            "prompt directly on the card."
            % (seg["id"], "; ".join(seen_problems) or "nothing usable came back"))

    candidate, removed, unmet = best
    changed = [k.replace("_", " ") for k in SECTIONS
               if candidate.get(k) != original.get(k)]
    seg["prompt"] = candidate
    seg["spec_hash"] = store.spec_hash(seg)
    seg["refine_note"] = note
    words = len(flatten_prompt(candidate).split())
    parts = ["%s revised (%d words): changed %s" % (
        seg["id"], words, ", ".join(changed) or "nothing")]
    if removed:
        parts.append("took out %s" % ", ".join(removed))
    if unmet is None:
        parts.append("could not check it against your note")
    elif unmet:
        parts.append("NOT DONE: %s — refine again with a more specific note, "
                     "or edit the card" % "; ".join(unmet[:3]))
    else:
        parts.append("checked against your note: every point is met")
    if borrowed:
        parts.append("used local Ollama, since this timeline was written "
                     "without a model")
    return ". ".join(parts) + (". Its clip no longer matches the prompt, so it "
                               "is back to pending and will render again.")
