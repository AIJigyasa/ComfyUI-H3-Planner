"""Shot-level pacing: the arithmetic, then the real planner node.

The stub models here misbehave the ways real ones do: too few shots, the wrong
total, equal lengths, shots merged into one string, a line written into the
wrong shot, a made-up line, the older "segments" shape.

    python tests/test_shots.py
"""

import os
import random
import re
import sys
import tempfile
import types

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.modules["folder_paths"] = None      # never the user's real output folder
WORK = tempfile.mkdtemp(prefix="h3planner_shots_")
os.environ["USERPROFILE"] = os.environ["HOME"] = WORK

from h3_planner import engine, ladder, nodes_plan, nodes_story, shots, store  # noqa: E402
from h3_planner import paths, story_modes  # noqa: E402

if not os.path.abspath(paths.output_root()).startswith(os.path.abspath(WORK)):
    sys.exit("FAIL tests would write into %s" % paths.output_root())

FAILED = []


def ok(label, condition, detail=""):
    if condition:
        print("  ok   %s" % label)
    else:
        FAILED.append(label)
        print("  FAIL %s  %s" % (label, detail))


def check(label, got, want):
    ok(label, got == want, "got %r want %r" % (got, want))


engine.available = lambda: True
engine.backend_config = lambda **kw: types.SimpleNamespace(**kw)
engine.json_schema = lambda p, r: {"properties": p, "required": r}
engine.full_ref_system = lambda: "GUIDE"
engine.clean = lambda v: "" if v is None else str(v).strip()
engine.dedupe_subjects = lambda t: t
engine.fix_shot_times = lambda t, d: t
engine.normalize_labels = lambda t, d=0.0: t
engine.render_full_ref = lambda o, d=0.0: "\n\n".join(
    "%s:\n%s" % (k, o.get(k, "N/A")) for k in nodes_story.SECTIONS)

RUNGS = [s for _, s in ladder.rungs(24.0, 10.0) if s >= 5.0]


def shot(seconds, action="a", line="", who="", scene=1):
    return {"seconds": seconds, "action": action, "dialogue": line,
            "speaker": who, "scene": scene, "ends_with": "end of " + action}


def packed(rows, total, min_shot=1.5, rungs=RUNGS, by_speaker=True):
    clean, _ = shots.clean_rows(rows, min_shot, max(rungs))
    return shots.pack(clean, total, rungs, min_shot, by_speaker)


def reachable(rows, total, floor):
    """Brute force: does ANY packing of these shots land on the total?"""
    sums = [{0}] + [set() for _ in rows]
    frames = [round(r * 24) for r in RUNGS]
    for end in range(1, len(rows) + 1):
        for start in range(max(0, end - shots.MAX_SHOTS_PER_CLIP), end):
            group = rows[start:end]
            if len({r["speaker"] for r in group
                    if r["dialogue"] and r["speaker"]}) > 1:
                continue
            for f in frames:
                if f / 24.0 >= len(group) * floor - 1e-6 or len(group) == 1:
                    sums[end] |= {x + f for x in sums[start]
                                  if x + f <= (total + 1) * 24}
    return any(abs(x / 24.0 - total) <= tol - 1e-6 for x in sums[-1])


print("\npacking shots into clips")
random.seed(4)
tol = (sorted(RUNGS)[1] - sorted(RUNGS)[0]) / 2 + 1e-6
bad = []
for trial in range(400):
    total = random.choice([10, 15, 20, 30, 45, 60, 90])
    floor = random.choice([1.0, 1.5, 2.0, 3.0])
    low, high = shots.guide(total, RUNGS, floor, (2.0, 4.5))
    n = random.randint(low, high)
    rows = [shot(random.uniform(0.3, 9), "act%d" % i,
                 "some words here now" if random.random() < .4 else "",
                 random.choice(["", "<Subject 1>", "<Subject 2>"]),
                 random.randint(1, 3)) for i in range(n)]
    clips, lengths, notes = packed(rows, total, floor)
    kept = [s["action"] for c in clips for s in c["shots"]]
    lost = [r["action"] for r in rows if r["action"] not in kept]
    # Some plans cannot make the total: three 3s shots in 10s is one 9.417s
    # clip or 11.75s in two. Only a total that some packing reaches counts.
    if abs(sum(lengths) - total) > tol and reachable(
            [s for c in clips for s in c["shots"]], total, floor):
        bad.append(("total", total, sum(lengths), floor))
    if any(l not in RUNGS for l in lengths):
        bad.append(("ladder", lengths))
    if kept != [r["action"] for r in rows if r["action"] in kept]:
        bad.append(("order", kept))
    if lost and not all('"%s"' % x in " ".join(notes) for x in lost):
        bad.append(("silent drop", lost, notes))
    for c, length in zip(clips, lengths):
        if len({s["speaker"] for s in c["shots"]
                if s["dialogue"] and s["speaker"]}) > 1:
            bad.append(("two voices in a clip", c))
        seg = dict(c, target_duration=round(length, 3))
        shots.settle(seg, floor)
        if abs(sum(s["seconds"] for s in seg["shots"]) - length) > 0.01:
            bad.append(("shots do not fill the clip", seg["shots"], length))
        if any(s["seconds"] < floor - 0.05 for s in seg["shots"]):
            bad.append(("shorter than min_shot", floor, seg["shots"]))
ok("400 random plans: right total, real clip lengths, order kept, one voice a "
   "clip, no shot under the minimum, nothing dropped silently", not bad,
   str(bad[:3]))

clips, lengths, _ = packed([shot(1.5, "x"), shot(2, "y"), shot(4, "z"),
                            shot(2.5, "w"), shot(5, "v")], 15.0)
ok("a 15s ad of five shots becomes two clips, not five",
   len(clips) == 2 and abs(sum(lengths) - 15) <= tol, str(lengths))
seg = dict(clips[0], target_duration=lengths[0])
shots.settle(seg, 1.5)
got = [s["seconds"] for s in seg["shots"]]
ok("quick shots stay quicker than held ones", got == sorted(got), str(got))

seg = {"target_duration": 8.0, "dialogue": "", "shots": [
    shot(1.5), shot(1.5, "talk", " ".join(["word"] * 10)), shot(5)]}
seg["dialogue"] = seg["shots"][1]["dialogue"]
shots.settle(seg, 1.5)
ok("a 1.5s shot carrying ten words is given time to say them",
   seg["shots"][1]["seconds"] >= 4.2, str([s["seconds"] for s in seg["shots"]]))

seg = {"target_duration": 8.0, "speaker": "<Subject 1>",
       "dialogue": "Short now. Really short.", "shots": [
           shot(3, "a", "The very long first line it had"),
           shot(2, "b"), shot(3, "c", "and the long second one")]}
shots.settle(seg, 1.5)
check("a line shortened by the repair replaces what its shots said",
      [s["dialogue"] for s in seg["shots"]], ["Short now.", "", "Really short."])

seg = {"target_duration": 8.0, "dialogue": "", "opens_from": "him at the door",
       "shots": [shot(3, "a"), shot(5, "b")]}
shots.settle(seg, 1.5, hold=1.76)
check("a chained clip opens on a hold", seg["shots"][0]["start"], 0.0)
ok("and the first new shot starts after it",
   abs(seg["shots"][1]["start"] - 1.76) < .01 and len(seg["shots"]) == 3,
   str(seg["shots"]))

short = [r for r in RUNGS if 5 <= r <= 7]
ad = [shot(2.5, "balcony"), shot(2, "cold cup"), shot(2, "ring glows"),
      shot(3, "first sip"), shot(3, "she smiles", "Garam chai. Bas.", "S"),
      shot(2.5, "cup on the railing")]
got, sizes, said = shots.pack(shots.clean_rows(ad, 1.5, max(short))[0],
                              15, short, 1.5)
ok("a 15s ad in 5-7s clips keeps its six shots and its line, not two shots",
   [s["action"] for c in got for s in c["shots"]] == [r["action"] for r in ad]
   and any(s["dialogue"] for c in got for s in c["shots"])
   and abs(sum(sizes) - 15.5) < 0.01 and not any("did not fit" in n
                                                  for n in said),
   "%s %s" % (sizes, said))
lost = []
for total in range(8, 61):
    many = [shot(2, "beat %d" % i) for i in range(max(2, total // 3))]
    got, sizes, _ = shots.pack(shots.clean_rows(many, 1.5, max(short))[0],
                               total, short, 1.5)
    if sum(len(c["shots"]) for c in got) != len(many):
        lost.append((total, len(many), [len(c["shots"]) for c in got]))
ok("no runtime from 8s to 60s loses shots that have room", not lost, str(lost))

print("\nreading what the writer returned")
seg = {"shots": [dict(shot(2, "plan A"), start=0.0),
                 dict(shot(2, "plan B"), start=2.0),
                 dict(shot(2, "plan C"), start=4.0)]}
for name, obj, want in (
        ("one string per shot", {"shots": ["a one", "b two", "c three"]},
         ["a one", "b two", "c three"]),
        ("markers it was told not to write",
         {"shots": ["[Shot 1] a", "[Shot 2] At 00:01.000, b", "Shot 3: c"]},
         ["a", "b", "c"]),
        ("all shots in one string",
         {"shots": ["[Shot 1] a [Shot 2] At 0:03 000 b [Shot 3] c"]},
         ["a", "b", "c"]),
        ("the older single description",
         {"detailed_description": "[Shot 1] a [Shot 2] At 00:02.000, b [Shot 3] c"},
         ["a", "b", "c"]),
        ("too many", {"shots": ["a", "b", "c", "d"]}, ["a", "b", "c d"]),
        ("too few", {"shots": ["a"]}, ["a", "", ""]),
        ("the same shot three times", {"shots": ["a", "A.", "a"]}, ["a", "", ""]),
        ("objects instead of strings",
         {"shots": [{"text": "a"}, {"text": "b"}, None]}, ["a", "b", ""]),
        ("nothing", None, ["", "", ""])):
    check(name, shots.read_texts(obj, 3), want)
check("a missing shot is filled from the plan, at its own time",
      shots.compose({"shots": ["wide", "close"]}, seg),
      "[Shot 1] wide. [Shot 2] At 00:02.000, close. [Shot 3] At 00:04.000, plan C.")

# --------------------------------------------------------------------------
check("a tag the writer left open is closed, and a good one is untouched",
      shots.compose({"shots": ["by <Subject 1, red", "<Subject 12> and",
                               "on <Picture 3"]}, seg),
      "[Shot 1] by <Subject 1>, red. [Shot 2] At 00:02.000, <Subject 12> and. "
      "[Shot 3] At 00:04.000, on <Picture 3>.")
check("a clip whose shots cite the cast is not reported as untagged",
      nodes_story.H3PlannerStoryPlanner._untagged(
          [{"id": "x", "ends_with": "on the lid",
            "shots": [shot(2, "<Subject 1> runs")]}], {"Subject": {1}}), [])

print("\nthe planner node, end to end")
CAST = {"members": [
    {"tag": "<Subject 1>", "kind": "Subject", "slot": 1, "key": "host",
     "role": "character", "note": "", "file": ""}],
    "size": 1, "has_audio": False, "audio_tag": "",
    "counts": {"Subject": 1, "Picture": 0, "Video": 0, "Audio": 0}}
LINE = "Your morning just got better."
LOG = {}


def director(reply):
    def generate(cfg, system, user, schema, required_keys=(), min_words=0,
                 images=None):
        if "You are the director" in system:
            LOG["beats"] = LOG.get("beats", 0) + 1
            LOG["director"] = (system, user)
            return reply(LOG["beats"]), "stub"
        if "edit video scripts" in system:
            return {"lines": [], "voices": [
                {"subject": "<Subject 1>", "voice": "warm"}]}, "stub"
        LOG["prose"] = LOG.get("prose", 0) + 1
        LOG["writer"] = (system, user)
        out = []
        for block in user.split("--- SEGMENT ")[1:]:
            planned = re.findall(r"  SHOT \d+, [\d.]+ seconds\. (.*)", block)
            texts = ["%s, seen by <Subject 1> under window light, call %d"
                     % (a, LOG["prose"]) for a in planned]
            # The line goes in the wrong shot, with one nobody planned.
            # Style phrase on every shot, though it is told code adds it.
            texts = ["Cinematic 35mm, warm grade. " + t for t in texts]
            texts[-1] += (' <Subject 1> (S1) says, <d>[English] I made this '
                          'up.</d>')
            if LOG.get("merge") and block.count("SHOT ") > 1 \
                    and user.count("--- SEGMENT ") > 1:
                texts = [" ".join(texts)]       # merged when windowed
            if LOG.get("stubborn"):
                texts = texts[:1]
            out.append({"shots": texts})
        return {"segments": out}, "stub"
    return generate


def beats(rows, key="shots"):
    return {"style_prefix": "Cinematic 35mm, warm grade",
            "world": "A sunlit kitchen in the morning.",
            "subject_definitions": "<Subject 1> a woman in a green shirt.",
            "voices": [{"subject": "<Subject 1>", "voice": "warm, quick"}],
            key: rows}


def row(seconds, action, line="", scene=1):
    # opens_from: the framing of some other shot, as qwen3-vl really wrote it.
    return dict(shot(seconds, action, line, "<Subject 1>" if line else "",
                     scene), scene_name="kitchen",
                opens_from="Over-the-shoulder shot")


ROWS = [row(1.5, "macro on the kettle steaming"),
        row(2.0, "a hand lifts the cup"),
        row(4.0, "<Subject 1> turns to the lens", LINE),
        row(2.5, "wide on the bright room"),
        row(5.0, "the cup lands on the counter")]


def project(name):
    return nodes_plan.H3PlannerProject().build(
        name, 24.0, "9:16", "draft", 0.3, 1.2, 32, 4242, 17, 5, 5, "up",
        10.0, 6.0, 10)[0]


def plan(name, reply, total=15.0, min_shot=1.5, chain=False, reuse=False,
         dialogue=story_modes.NATIVE, **flags):
    LOG.clear()
    LOG.update(flags)
    engine.generate = director(reply)
    return nodes_story.H3PlannerStoryPlanner().plan(
        project(name), "A morning coffee ad.", total, 5.0, 10.0,
        "cinematic ad", dialogue, chain_first_frames=chain, cast=CAST,
        reuse_existing=reuse, min_shot_seconds=min_shot)


def marks(seg):
    body = seg["prompt"]["detailed_description"]
    return [int(a) * 60 + float(b) for a, b in
            re.findall(r"\[Shot \d+\] At (\d\d):(\d\d\.\d{3}),", body)]


def pinned(tl):
    return all(len(shots.blocks(s["prompt"]["detailed_description"]))
               == len(s["shots"])
               and all(abs(a - x["start"]) < .002
                       for a, x in zip(marks(s), s["shots"][1:]))
               for s in tl["segments"])


tl, sheet, report = plan("basic", lambda n: beats(ROWS))
segs = tl["segments"]
total = sum(s["target_duration"] for s in segs)
ok("five planned shots reach the prompts as five shots in two clips",
   len(segs) == 2 and sum(len(s["shots"]) for s in segs) == 5, report)
ok("the video is the 15 seconds asked for", abs(total - 15) <= tol, str(total))
ok("every cut in the prompt is at its planned time", pinned(tl),
   str([(marks(s), s["shots"]) for s in segs]))
said = [(s["id"], b) for s in segs
        for b in shots.blocks(s["prompt"]["detailed_description"]) if "<d>" in b]
ok("the line is spoken once, in the shot it was planned for",
   len(said) == 1 and LINE in said[0][1] and "turns to the lens" in said[0][1],
   str(said))
ok("the line nobody planned is gone",
   "made this up" not in str([s["prompt"] for s in segs]))
ok("no clip is told to open on the framing it just cut away from",
   not any("The shot opens on" in s["prompt"]["detailed_description"]
           for s in segs[1:]))
ok("nor on the director's note about some other framing",
   not any("Over-the-shoulder" in str(s["prompt"]) for s in segs[1:]))
ok("the style phrase is in each clip once, not in every shot",
   all(s["prompt"]["detailed_description"].count("Cinematic 35mm") == 1
       and ". ." not in s["prompt"]["detailed_description"] for s in segs),
   segs[1]["prompt"]["detailed_description"])
ok("each clip still starts with the style prefix",
   all("[Shot 1] Cinematic 35mm, warm grade" in
       s["prompt"]["detailed_description"] for s in segs))
check("two model calls, as before", (LOG["beats"], LOG["prose"]), (1, 1))
ok("the report states the pace", "5 shots, " in report, report[:900])
ok("the beat sheet lists the shots", "shot 1  at  0.00s" in sheet, sheet)
ok("the director is not told to plan segments",
   "egment" not in LOG["director"][0] + LOG["director"][1],
   str(re.findall(r".{30}egment.{30}", "".join(LOG["director"]))[:3]))
ok("the writer is not told it may choose the cuts",
   "SHOT BUDGET" not in LOG["writer"][0]
   and "INTERNAL CUTS" not in LOG["writer"][0])
authored = nodes_plan.H3PlannerTimeline.AUTHORED_FIELDS
ok("the shots survive the H3 Timeline node", "shots" in authored
   and store.normalize_segment({"shots": segs[0]["shots"]}, 0, {})["shots"]
   == segs[0]["shots"])

again = plan("basic", lambda n: beats(ROWS), reuse=True)
ok("queueing again with nothing changed calls no model", "beats" not in LOG)
plan("basic", lambda n: beats(ROWS), reuse=True, min_shot=2.0)
ok("changing min_shot_seconds replans", LOG.get("beats") == 1)

tl, _, report = plan("few", lambda n: beats(ROWS[:1] if n == 1 else ROWS))
ok("a one-shot plan for 15 seconds is asked for again",
   LOG["beats"] == 2 and sum(len(s["shots"]) for s in tl["segments"]) == 5,
   str(LOG["beats"]))
tl, _, report = plan("worse", lambda n: beats(ROWS[:3] if n == 1 else []))
ok("a second try that is worse does not replace the first",
   sum(len(s["shots"]) for s in tl["segments"]) == 3, report)

tl, _, report = plan("old_shape", lambda n: beats(ROWS, "segments"))
ok("a reply in the old segments shape is still read as shots",
   sum(len(s["shots"]) for s in tl["segments"]) == 5)

tl, _, report = plan("merged", lambda n: beats(ROWS), merge=True)
ok("shots run together in a batch are asked for clip by clip",
   LOG["prose"] == 3 and pinned(tl)
   and "left out" not in report, "%s %s" % (LOG["prose"], report))
tl, _, report = plan("stubborn", lambda n: beats(ROWS), stubborn=True)
ok("a writer that never writes them: the cuts hold and the report says so",
   pinned(tl) and "left out" in report, report)

many = [row(1.5, "beat %d" % i) for i in range(30)]
tl, _, report = plan("many", lambda n: beats(many))
kept = sum(len(s["shots"]) for s in tl["segments"])
names = [int(x["action"].split()[1]) for s in tl["segments"]
         for x in s["shots"]]
ok("thirty shots in 15 seconds: what fits is kept, the rest are named",
   8 <= kept <= 10 and "%d shot(s) did not fit" % (30 - kept) in report
   and all('"beat %d"' % i in report for i in range(30) if i not in names),
   "%d %s" % (kept, report))
ok("and the kept ones span the story, not just its two ends",
   names[0] == 0 and names[-1] == 29
   and max(b - a for a, b in zip(names, names[1:])) <= 8, str(names))

tl, _, report = plan("chain", lambda n: beats(ROWS), chain=True)
second = tl["segments"][1]
ok("a chained clip holds, then cuts at the planned times",
   second["link"] == "continue" and second["shots"][0].get("hold")
   and pinned(tl) and not second["shots"][0]["dialogue"], str(second["shots"]))

tl, _, report = plan("silent", lambda n: beats(ROWS), dialogue=story_modes.NONE)
ok("picture only: no line anywhere",
   "<d>" not in str([s["prompt"] for s in tl["segments"]])
   and not any(x["dialogue"] for s in tl["segments"] for x in s["shots"]))

tl, _, report = plan("off", lambda n: beats(
    [row(8.0, "one"), row(7.0, "two")], "segments"), min_shot=0.0)
ok("0 plans whole clips, as before",
   not any(s["shots"] for s in tl["segments"])
   and "not planned" in report and "SEGMENTS. Each segment" in LOG["director"][0])

names = nodes_story.H3PlannerStoryPlanner.INPUT_TYPES()
flat = list(names["required"]) + list(names["optional"])
check("the new inputs are last, so a saved workflow's values keep their boxes",
      flat[-2:], ["min_shot_seconds", "planner"])

print("")
if FAILED:
    print("%d FAILED" % len(FAILED))
    sys.exit(1)
print("all passed")
