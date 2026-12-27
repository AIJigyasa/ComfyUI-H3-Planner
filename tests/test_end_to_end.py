"""Run the nodes' real entry points, with the model and disk stubbed.

The unit tests exercise helper functions directly, which is exactly why two
NameErrors reached ComfyUI: the helpers were correct and the code that calls
them was not. `python -m py_compile` cannot catch an undefined name inside a
function body, so this file calls every node's FUNCTION for real.

    python tests/test_end_to_end.py
"""

import json
import os
import re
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

WORK = tempfile.mkdtemp(prefix="h3planner_e2e_")
os.environ["USERPROFILE"] = os.environ["HOME"] = WORK

from h3_planner import engine, nodes_plan, nodes_prompt, nodes_run, store  # noqa: E402
from h3_planner import vocals as vocals_mod  # noqa: E402

try:
    from comfy_execution.graph import ExecutionBlocker
except Exception:            # standalone: stand in for ComfyUI's blocker
    class ExecutionBlocker:
        def __init__(self, x=None):
            self.x = x
    nodes_run.ExecutionBlocker = ExecutionBlocker

FAILED = []

from h3_planner import paths as _paths  # noqa: E402
if not os.path.abspath(_paths.output_root()).startswith(os.path.abspath(WORK)):
    # Stop before anything is written, rather than report it afterwards.
    sys.exit("FAIL tests would write into %s — the user's real output folder, "
             "not the throwaway %s" % (_paths.output_root(), WORK))


def check(label, got, want):
    if got == want:
        print("  ok   %s" % label)
    else:
        FAILED.append(label)
        print("  FAIL %s\n       got  %r\n       want %r" % (label, got, want))


def ok(label, condition, detail=""):
    check(label + (("  " + detail) if detail and not condition else ""),
          bool(condition), True)


# -- stub the prompt engine so no model is needed ---------------------------

CALLS = {"n": 0, "systems": []}


def fake_generate(cfg, system, user, schema, required_keys=(), min_words=0,
                  images=None):
    CALLS["n"] += 1
    CALLS["systems"].append(system)
    i = CALLS["n"]
    return ({
        "subject_definitions": "<Subject 1> is the presenter, from <Picture 1>.",
        "summary": "[reference generation] Segment %d of the film." % i,
        # deliberately dirty: an invented tag, a file name, invented ambience
        "retention_analysis": (
            "<Subject 1>: fully_preserved. "
            "<Video 1> (cut structure): weak_reference - pacing. "
            "<Audio 1> (my_track_02): reference - guides the performance."),
        "detailed_description": (
            "<Subject 1> (S1) says, <d>[English] This city never asked me "
            "for permission.</d> "
            "[Shot %d] a %s shot, the camera %s toward <Subject 1>. "
            "Background noise includes distant traffic and chatter."
            % (i + 3, ["wide", "close", "low-angle", "tracking"][i % 4],
               ["pushes in", "tilts up", "tracks left", "arcs right"][i % 4])),
        "overall_soundscape": "Ambient room tone with layered percussion.",
        "non_diegetic_music": "<Audio 1> (my_track_02) drives the rhythm.",
    }, "stub")


_real_generate = engine.generate      # for the retry test
engine.available = lambda: True
engine.backend_config = lambda **kw: types.SimpleNamespace(**kw)
engine.json_schema = lambda p, r: {}
engine.full_ref_system = lambda: "GUIDE"
engine.generate = fake_generate
engine.clean = lambda v: "" if v is None else str(v).strip()
engine.dedupe_subjects = lambda t: t
engine.fix_shot_times = lambda t, d: t
engine.normalize_labels = lambda t, d=0.0: t
engine.render_full_ref = lambda o, d=0.0: "\n\n".join(
    "%s:\n%s" % (k, o.get(k, "N/A")) for k in nodes_prompt.SECTIONS)

TREATMENT = (
    "detailed_description:\n"
    "[Shot 1] cinematic, wide on the presenter at the counter.\n"
    "[Shot 2] At 00:05.000 the camera cuts to the product in her hands.\n"
    "[Shot 3] At 00:10.000 the shot cuts to the logo on the wall.\n")

CAST = {
    "members": [
        {"tag": "<Subject 1>", "kind": "Subject", "slot": 1, "key": "presenter",
         "role": "character", "note": "", "file": "presenter_01.png"},
        {"tag": "<Audio 1>", "kind": "Audio", "slot": 0, "key": "vo",
         "role": "audio", "note": "", "file": "my_track_02.mp3"},
    ],
    "size": 1, "has_audio": True, "audio_tag": "<Audio 1>",
    "counts": {"Subject": 1, "Picture": 0, "Video": 0, "Audio": 1},
}


def project(name, render_pass="draft"):
    return nodes_plan.H3PlannerProject().build(
        name, 24.0, "9:16", render_pass, 0.3, 1.2, 32, 4242, 17, 5, 5, "up",
        6.0, 6.0, 10)[0]


# --------------------------------------------------------------------------
print("\nH3 Project")
proj = project("e2e")
ok("returns a project dict", isinstance(proj, dict))
check("both passes share an aspect",
      round(proj["width"] / proj["height"], 6),
      round(nodes_plan.resolution.pass_sizes(0.3, 1.2, "9:16", 32)[1][0]
            / nodes_plan.resolution.pass_sizes(0.3, 1.2, "9:16", 32)[1][1], 6))

print("\nH3 Segment Prompter — every format, with a cast that has audio")
for fmt in nodes_prompt.FORMATS:
    CALLS["n"] = 0
    CALLS["systems"] = []
    shutil.rmtree(os.path.join(WORK, "h3_planner_output"), ignore_errors=True)
    proj = project("e2e_" + fmt.replace(" ", "_"))
    timeline, report = nodes_prompt.H3PlannerSegmentPrompter().write(
        proj, TREATMENT, 15.0, 10.0, 1, fmt, "performed on camera",
        "Ollama (Local)",
        "http://127.0.0.1:11434", "qwen3-vl:8b", 0.25, True, 0, cast=CAST)
    body = " ".join(
        " ".join(s["prompt"].values()) for s in timeline["segments"])
    problems = []
    if len(timeline["segments"]) != 3:
        problems.append("%d segments" % len(timeline["segments"]))
    if "<Video" in body:
        problems.append("invented video tag survived")
    if "my_track_02" in body or "presenter_01" in body:
        problems.append("file name survived")
    if "Background noise" in body or "layered percussion" in body:
        problems.append("invented ambience survived")
    if "fully_copy" not in body:
        problems.append("audio retention not enforced")
    if "[Shot 1]" not in body:
        problems.append("shots not renumbered")
    if fmt != "auto" and nodes_prompt.FORMAT_GUIDANCE[fmt].strip() \
            not in CALLS["systems"][0]:
        problems.append("format guidance not sent")
    if nodes_prompt.AUDIO_EXACT not in CALLS["systems"][0]:
        problems.append("audio rules not sent")
    ok("%-13s writes 3 clean segments" % fmt, not problems,
       "-> " + "; ".join(problems))

print("\nH3 Segment Prompter — no cast at all")
shutil.rmtree(os.path.join(WORK, "h3_planner_output"), ignore_errors=True)
CALLS["n"] = 0
CALLS["systems"] = []
proj = project("e2e_nocast")
timeline, report = nodes_prompt.H3PlannerSegmentPrompter().write(
    proj, TREATMENT, 15.0, 10.0, 1, "auto", "background only",
    "Ollama (Local)",
    "http://127.0.0.1:11434", "qwen3-vl:8b", 0.25, True, 0)
ok("runs with cast=None", len(timeline["segments"]) == 3)
ok("no audio rules without an audio asset",
   nodes_prompt.AUDIO_EXACT not in CALLS["systems"][0])
ok("nothing is stripped without a cast",
   "<Video 1>" in " ".join(timeline["segments"][0]["prompt"].values()))

print("\nH3 Segment Prompter — from an idea, no treatment")
shutil.rmtree(os.path.join(WORK, "h3_planner_output"), ignore_errors=True)
proj = project("e2e_idea")
timeline, report = nodes_prompt.H3PlannerSegmentPrompter().write(
    proj, "", 20.0, 5.0, 1, "product", "background only",
    "Ollama (Local)",
    "http://127.0.0.1:11434", "qwen3-vl:8b", 0.25, True, 0, cast=CAST,
    idea="a countertop blender in a bright kitchen")
ok("plans even beats from an idea", len(timeline["segments"]) == 4)
ok("every beat gets a prompt",
   all(s["prompt"] for s in timeline["segments"]))

print("\nH3 Timeline")
shutil.rmtree(os.path.join(WORK, "h3_planner_output"), ignore_errors=True)
proj = project("e2e_run")
timeline, _ = nodes_prompt.H3PlannerSegmentPrompter().write(
    proj, TREATMENT, 15.0, 10.0, 1, "auto", "background only",
    "Ollama (Local)",
    "http://127.0.0.1:11434", "qwen3-vl:8b", 0.25, True, 0, cast=CAST)
result = nodes_plan.H3PlannerTimeline().build(
    proj, "inline", '{"segments":[]}', "merge", True, timeline=timeline,
    cast=CAST)
stored = result["result"][0]
ok("the timeline node accepts an upstream timeline", len(stored["segments"]) == 3)
ok("and hands the cards their JSON back",
   bool(result["ui"]["h3_timeline"][0]["authored"]))
check("it hands out a segment count to wire into the stitcher",
      result["result"][2], len(stored["segments"]))
check("one value per declared output", len(result["result"]),
      len(nodes_plan.H3PlannerTimeline.RETURN_TYPES))

# A blocked run finishes in 0.05s with no error and no output. From the canvas
# that is indistinguishable from nothing happening, so the reason has to reach
# the node itself.
print("\nnothing left to render says so, on the node")
finished = store.load(proj["timeline_path"])
for _seg in finished["segments"]:
    _seg["clips"] = {"draft": {"file": "x.mp4"}}
    _seg["state"] = "draft"
store.save(proj["timeline_path"], finished)

idle = nodes_plan.H3PlannerTimeline().build(
    proj, "saved", "{}", "merge", True, cast=CAST, unique_id="7",
    prompt={"9": {"class_type": "H3PlannerShotOutputs",
                  "inputs": {"shot": ["7", 3]}}})
msg = idle["ui"]["h3_timeline"][0]["render"]
ok("a blocked run still returns a message", bool(msg))
ok("it counts what is done", "3 done of 3" in msg, "-> %r" % msg)
ok("and says what to do next", "render_pass" in msg, "-> %r" % msg)
ok("while blocking only `shot`, so the Stitcher still runs",
   isinstance(idle["result"][3], nodes_run.ExecutionBlocker)
   and idle["result"][2] == 3)

print("\nH3 Timeline dispatches: one `shot` wire, H3 Shot Outputs unpacks it")
tproj = project("e2e_timeline_dispatch")
ttl, _ = nodes_prompt.H3PlannerSegmentPrompter().write(
    tproj, TREATMENT, 15.0, 10.0, 1, "auto", "background only",
    "Ollama (Local)", "http://127.0.0.1:11434", "qwen3-vl:8b", 0.25, True, 0,
    cast=CAST)
TL_ID = "7"
# What ComfyUI sends as the hidden PROMPT: something takes slot 3, `shot`.
WIRED = {TL_ID: {"class_type": "H3PlannerTimeline", "inputs": {}},
         "9": {"class_type": "H3PlannerShotOutputs",
               "inputs": {"shot": [TL_ID, 3], "prompt_format": "full_reference_6"}}}
UNWIRED = {TL_ID: {"class_type": "H3PlannerTimeline", "inputs": {}},
           "4": {"class_type": "H3PlannerStitch",
                 "inputs": {"timeline": [TL_ID, 0], "min_clips": [TL_ID, 2]}}}


def timeline_run(render="next pending", segment=1, range_from=1, range_to=0,
                 graph=WIRED, force=False):
    return nodes_plan.H3PlannerTimeline().build(
        tproj, "inline", '{"segments":[]}', "merge", True, timeline=ttl,
        cast=CAST, render=render, segment=segment, range_from=range_from,
        range_to=range_to, force_rerender=force, prompt=graph, unique_id=TL_ID)


def states():
    return [s.get("state") for s in store.load(tproj["timeline_path"])["segments"]]


# A planning workflow has no sampler. Claiming there marked a segment running
# on every queue with nothing to render it.
quiet = timeline_run(graph=UNWIRED)
ok("with `shot` unconnected nothing is claimed",
   "running" not in states(), str(states()))
ok("and the report says why", "`shot` is not connected" in quiet["result"][1])
ok("while the other outputs still flow",
   quiet["result"][2] == 3 and quiet["result"][0]["segments"])

run1 = timeline_run()
shot1 = run1["result"][3]
ok("wired, the timeline claims the next pending segment",
   isinstance(shot1, dict) and shot1["segment_id"] == ttl["segments"][0]["id"],
   repr(shot1)[:120])
check("and marks it running, so the next queue skips it",
      states()[0], "running")
ok("the render report is on the node",
   "segment  %s" % shot1["segment_id"] in run1["ui"]["h3_timeline"][0]["render"])
vals = nodes_run.H3PlannerShotOutputs().unpack(shot1, "full_reference_6")
check("H3 Shot Outputs gives the nine values the sampler reads",
      len(vals), len(nodes_run.H3PlannerShotOutputs.RETURN_TYPES))
ok("a real prompt", "<Subject 1>" in vals[0], vals[0][:80])
check("the frame count the timeline snapped", vals[1], shot1["render_frames"])
ok("which is a legal one", vals[1] % 17 == 5, vals[1])
check("the project's size", (vals[2], vals[3]), (tproj["width"], tproj["height"]))
check("the segment's seeds", (vals[5], vals[6]),
      (shot1["seed"], shot1["refine_seed"]))
ok("no first frame on a cut", vals[7] is None)
# One card: ▶ on card 3. Renders it even with a clip — a new take.
one = timeline_run(render="one segment", segment=3)["result"][3]
check("'one segment' renders exactly that card", one["segment_id"],
      ttl["segments"][2]["id"])
check("and auto-advance's scope is just that card", one["scope"],
      [ttl["segments"][2]["id"]])

rng = timeline_run(render="range", range_from=2, range_to=3)["result"][3]
check("a range's scope is the cards in it", rng["scope"],
      [s["id"] for s in ttl["segments"][1:3]])

# Auto-advance stops at the end of the selection. It used to count the whole
# timeline, so a range of 2..3 carried straight on into 4.
adv = nodes_run.H3PlannerVaultWrite()
tl_now = store.load(tproj["timeline_path"])
for _s in tl_now["segments"][:1]:
    _s["clips"] = {"draft": {"file": "x.mp4"}}
    _s["state"] = "draft"
# The rest really are waiting: a selection check that passes only because the
# others were still marked running proves nothing.
for _s in tl_now["segments"][1:]:
    _s["state"] = "pending"
    _s["clips"] = {}
ok("a finished one-card selection stops auto-advance, though others wait",
   "selected segment(s) are done" in adv._auto_advance(
       tl_now, "draft", None, 24, scope=[tl_now["segments"][0]["id"]]))
ok("a selection with work left keeps going",
   "unavailable" in adv._auto_advance(
       tl_now, "draft", None, 24, scope=[s["id"] for s in tl_now["segments"]]))
ok("with no scope it still means the whole timeline",
   "unavailable" in adv._auto_advance(tl_now, "draft", None, 24))

# Nothing left: only `shot` is blocked, so the Stitcher still gets its inputs.
done_tl = store.load(tproj["timeline_path"])
for _s in done_tl["segments"]:
    _s["clips"] = {"draft": {"file": "x.mp4"}}
    _s["state"] = "draft"
store.save(tproj["timeline_path"], done_tl)
idle_tl = timeline_run()
ok("nothing left blocks `shot`",
   isinstance(idle_tl["result"][3], nodes_run.ExecutionBlocker))
ok("and only `shot`",
   not any(isinstance(v, nodes_run.ExecutionBlocker)
           for v in idle_tl["result"][:3]))
ok("the node says what is done and what to do",
   "3 done of 3" in idle_tl["ui"]["h3_timeline"][0]["render"]
   and "render_pass" in idle_tl["result"][1], idle_tl["result"][1][-300:])

print("\nH3 Pass Gate — which branch runs")
try:
    from comfy_execution.graph import ExecutionBlocker
except Exception:                                      # standalone
    class ExecutionBlocker:                            # noqa: D401
        def __init__(self, x=None):
            self.x = x
    nodes_run.ExecutionBlocker = ExecutionBlocker


def blocked(value):
    return isinstance(value, nodes_run.ExecutionBlocker)


LATENT = {"samples": "stub"}
for mode, want_draft, want_final in (("draft", True, False),
                                     ("final", False, True),
                                     ("one_go", True, True)):
    proj = project("e2e_gate_" + mode, mode)
    shot = {"segment_id": "seg_01", "pass": proj["render_pass"],
            "pass_mode": proj["pass_mode"], "take": 0}
    d_lat, d_shot, f_lat, f_shot, info = nodes_run.H3PlannerPassGate().gate(
        shot, LATENT)
    problems = []
    if blocked(d_lat) == want_draft:
        problems.append("draft latent")
    if blocked(d_shot) == want_draft:
        problems.append("draft shot")
    if blocked(f_lat) == want_final:
        problems.append("final latent")
    if blocked(f_shot) == want_final:
        problems.append("final shot")
    if want_draft and d_shot["pass"] != "draft":
        problems.append("draft pass not stamped")
    if want_final and f_shot["pass"] != "final":
        problems.append("final pass not stamped")
    ok("%-7s draft=%-5s final=%-5s" % (mode, want_draft, want_final),
       not problems, "-> " + ", ".join(problems))

check("draft mode claims the draft pass", project("e2e_p1", "draft")["render_pass"], "draft")
check("final mode claims the final pass", project("e2e_p2", "final")["render_pass"], "final")
check("one_go claims the final pass too",
      project("e2e_p3", "one_go")["render_pass"], "final")

print("\nbase resolution never changes with the pass")
sizes = {m: (project("e2e_r_" + m, m)["width"], project("e2e_r_" + m, m)["height"])
         for m in ("draft", "final", "one_go")}
check("every mode samples at the same base size",
      len(set(sizes.values())), 1)
check("and that base is the draft size", sizes["final"], (416, 736))
check("the upscale target is the final size",
      round(project("e2e_r2", "final")["upscale_megapixels"], 3),
      round(832 * 1472 / 1e6, 3))

print("\nboth passes land in the vault in one_go")
_tl = {"segments": [{"id": "a", "duration": 3.0, "prompt": "x", "clips": {},
                     "state": "pending", "spec_hash": "h", "index": 0,
                     "target_duration": 3.0}]}
_path = os.path.join(WORK, "one_go.json")
_tl = store.normalize_timeline(
    {"segments": [{"id": "a", "duration": 3.0, "prompt": "x"}]},
    project("e2e_onego", "one_go"))
store.save(_path, _tl)
store.claim(_path, "a", "final")
store.complete(_path, "a", "draft", {"file": "a_draft.mp4"})
store.complete(_path, "a", "final", {"file": "a_final.mp4"})
_seg = store.find(store.load(_path), "a")
check("both clips are stored", sorted(_seg["clips"]), ["draft", "final"])
check("the final is what stitches", _seg["chosen"], "final")
# and the order the two branches finish in must not matter
store.complete(_path, "a", "draft", {"file": "a_draft2.mp4"})
check("a late draft does not steal chosen",
      store.find(store.load(_path), "a")["chosen"], "final")

print("\nIS_CHANGED must never repeat")
# float("nan") is the usual way to force a re-run; on this ComfyUI build the
# dispatcher was served from cache anyway and the same segment was re-rendered
# forever. A token that cannot compare equal is the fix.
seen = {nodes_plan.H3PlannerTimeline.IS_CHANGED() for _ in range(500)}
check("500 calls give 500 distinct tokens", len(seen), 500)
ok("none of them is a float NaN", all(isinstance(v, str) for v in seen))
ok("every stateful node uses it",
   all(n.IS_CHANGED() != n.IS_CHANGED() for n in (
       nodes_run.H3PlannerVaultWrite,
       nodes_run.H3PlannerStitch, nodes_plan.H3PlannerTimeline)))

print("\nauto-advance cannot loop on one segment")
vw = nodes_run.H3PlannerVaultWrite()
tl_loop = {"segments": [{"id": "seg_02", "state": "draft", "clips": {},
                         "target_duration": 3.0}]}
key = ("/x.json", "seg_02", "draft", 0)
first = vw._auto_advance(tl_loop, "draft", None, 24, key=key)
second = vw._auto_advance(tl_loop, "draft", None, 24, key=key)
ok("the first advance is allowed", "STOPPED" not in first)
ok("a repeat of the same segment is refused", "STOPPED" in second)
ok("and it names the segment", "seg_02" in second)
ok("a different segment still advances",
   "STOPPED" not in vw._auto_advance(
       tl_loop, "draft", None, 24, key=("/x.json", "seg_03", "draft", 0)))

print("\nauto-advance queues a prompt that renders the NEXT segment")
# Every auto-queued run stored the segment just rendered a second time, and
# the loop guard stopped the queue. ComfyUI had written each node's IS_CHANGED
# token into the running prompt ("is_changed"), auto-advance queued it as it
# was, and ComfyUI trusted the stale token, so the dispatching node was
# served from cache. Shaped like the user's real queued prompt.
running_prompt = {
    "83": {"class_type": "H3PlannerTimeline", "inputs": {"render": "next pending"},
           "is_changed": ["1789640029.013642-64"]},
    "68": {"class_type": "H3PlannerVaultWrite", "inputs": {"auto_advance": True},
           "is_changed": ["1789640029.025698-66"]},
    "139": {"class_type": "KSampler", "inputs": {"seed": 5},
            "is_changed": [61899516975794]},
    "8": {"class_type": "VAEDecode", "inputs": {"samples": ["216", 0]}},
}
posted = []


class _FakeQueue:
    def get_current_queue(self):
        return [], []


class _FakeResponse:
    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def read(self):
        return b"{}"


fake_server = types.ModuleType("server")
fake_server.PromptServer = types.SimpleNamespace(
    instance=types.SimpleNamespace(prompt_queue=_FakeQueue(), port=8188))
_real_server = sys.modules.get("server")
_real_urlopen = nodes_run.urllib.request.urlopen
sys.modules["server"] = fake_server
nodes_run.urllib.request.urlopen = (
    lambda req, timeout=None: posted.append(json.loads(req.data)) or _FakeResponse())
try:
    said = nodes_run.H3PlannerVaultWrite()._auto_advance(
        tl_loop, "draft", running_prompt, 24, key=("/y.json", "seg_02", "draft", 0))
finally:
    nodes_run.urllib.request.urlopen = _real_urlopen
    if _real_server is None:
        sys.modules.pop("server", None)
    else:
        sys.modules["server"] = _real_server
ok("the next run is queued", "queued the next segment" in said and len(posted) == 1,
   said)
ok("with no stale IS_CHANGED token on any node, so the dispatcher runs again",
   not any("is_changed" in n for n in posted[0]["prompt"].values()),
   str(posted)[:300])
check("and nothing else about the graph changes",
      posted[0]["prompt"],
      {k: {kk: vv for kk, vv in v.items() if kk != "is_changed"}
       for k, v in running_prompt.items()})
ok("the running prompt itself is left as ComfyUI wrote it",
   running_prompt["83"]["is_changed"] == ["1789640029.013642-64"])

print("\nthe deleted nodes are gone, and nothing leans on them")
import glob  # noqa: E402
import re as _re  # noqa: E402
import h3_planner as _pack  # noqa: E402
check("the menu holds exactly these twelve",
      sorted(k[len("H3Planner"):] for k in _pack.NODE_CLASS_MAPPINGS),
      ["BeatMap", "CastBoard", "PassGate", "Project", "SegmentPrompter",
       "SegmentSlicer", "ShotOutputs", "Stitch", "StoryPlanner", "Timeline",
       "TrackSlice", "VaultWrite"])
_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_dead = _re.compile(
    r"Narration (Script|Map|Mix)|Explainer Prompter|Dialogue Length|"
    r"Motion Story|Viral Script|Segment References|Shot Dispatcher|H3Planner("
    r"Narration\w+|ExplainerPrompter|DialogueLength|MotionStory|ViralScript|"
    r"SegmentReferences|Dispatcher)")
check("no tooltip, message, example or doc sends the user to a deleted node",
      [os.path.basename(f) for pat in ("h3_planner/*.py", "js/*.js",
                                       "examples/*", "README.md")
       for f in glob.glob(os.path.join(_root, pat)) if os.path.isfile(f)
       and _dead.search(open(f, encoding="utf-8").read())], [])
_ex = json.load(open(os.path.join(_root, "examples", "workflow_render.json"),
                     encoding="utf-8"))
_bad = []
for _id, _n in _ex.items():
    for _name, _v in _n["inputs"].items():
        if isinstance(_v, list) and len(_v) == 2 and _v[0] in _ex:
            _c = _pack.NODE_CLASS_MAPPINGS.get(_ex[_v[0]]["class_type"])
            if _c is None or not hasattr(_c, "RETURN_NAMES"):
                continue
            _out = _c.RETURN_NAMES[_v[1]]
            _want = {"noise_seed": ("seed", "refine_seed"), "length": ("length",),
                     "width": ("width",), "height": ("height",),
                     "shot": ("shot", "draft_shot", "final_shot")}.get(_name)
            if _want and _out not in _want:
                _bad.append((_id, _name, _out))
check("the example render workflow feeds each input the matching value", _bad, [])

print("\nH3 Stitch Timeline — nothing rendered yet")
res = nodes_run.H3PlannerStitch().stitch(
    proj, stored, "chosen", True, "h3planner", 2, False)
ok("waits instead of raising", res["result"][0] == "")
ok("and says what it is waiting for", "waiting" in res["result"][3])

# The node grew a VIDEO output so the finished render can be wired to Save
# Video. While it is still waiting there is no video, and handing a None to
# a Save Video node would throw on every early queue of the render graph.
check("every output slot is filled", len(res["result"]),
      len(nodes_run.H3PlannerStitch.RETURN_TYPES))
check("the last one is the video", nodes_run.H3PlannerStitch.RETURN_TYPES[-1],
      "VIDEO")
ok("and that branch is blocked rather than fed a None",
   res["result"][-1] is None or type(res["result"][-1]).__name__
   == "ExecutionBlocker",
   repr(res["result"][-1]))

# min_clips = 0 means "every segment", so the node can sit in the render
# graph and stitch itself once the last card is done, with no number to keep
# in step with the timeline by hand.
whole = nodes_run.H3PlannerStitch().stitch(
    proj, stored, "chosen", True, "h3planner", 0, False)
ok("min_clips 0 waits for the whole timeline",
   "need %d to stitch" % len(stored["segments"]) in whole["result"][3],
   whole["result"][3].splitlines()[0])
ok("which is more than the default of 2", len(stored["segments"]) > 2,
   str(len(stored["segments"])))

# ...and the count to wire into it comes off the Timeline node.
# Outputs bind by slot in a saved workflow, so the old three keep theirs and
# `shot` is appended after them.
check("the timeline reports its segment count, in the slot saved workflows use",
      nodes_plan.H3PlannerTimeline.RETURN_NAMES[:4],
      ("timeline", "report", "segment_count", "shot"))

# A stitcher asked for finals must not quietly join drafts. vault.resolve
# falls back to the other pass on purpose, so the wait has to count clips of
# the pass actually asked for, or the end of the draft pass produces a draft
# video the report calls final.
from h3_planner import vault as _vault
_drafted = {s["id"]: {"pass": "draft", "take": 0, "duration": 3.0,
                      "width": 544, "height": 960, "has_audio": True,
                      "file": "x.mp4"} for s in stored["segments"]}
_real_resolve, _real_abs, _real_thumb = (_vault.resolve, _vault.abs_path,
                                         _vault.thumb_path)
_vault.resolve = lambda project, seg, prefer: _drafted.get(seg["id"])
_vault.abs_path = lambda project, clip: "/nowhere/x.mp4"
_vault.thumb_path = lambda project, clip: None
try:
    fin = nodes_run.H3PlannerStitch().stitch(
        proj, stored, "final", True, "h3planner", 0, False)
    ok("a final stitch does not join drafts", fin["result"][0] == "",
       fin["result"][3].splitlines()[0])
    ok("and it says which pass it is short of",
       "have a final clip" in fin["result"][3],
       fin["result"][3].splitlines()[0])
    # The same clips satisfy a draft stitch, which then really joins them.
    _real_concat = nodes_run.media.concat_trimmed
    nodes_run.media.concat_trimmed = (
        lambda clips, out, fps, w, h, include_audio=True:
        open(out, "wb").write(b"0" * 2048))
    try:
        dr = nodes_run.H3PlannerStitch().stitch(
            proj, stored, "draft", True, "h3planner", 0, False)
    finally:
        nodes_run.media.concat_trimmed = _real_concat
    ok("while a draft stitch is satisfied by the same clips",
       dr["result"][0].endswith(".mp4"), dr["result"][3].splitlines()[0])
    ok("and a final-preferring run would have named the borrowed passes",
       "MIXED PASSES" not in dr["result"][3])
finally:
    _vault.resolve, _vault.abs_path = _real_resolve, _real_abs
    _vault.thumb_path = _real_thumb

# ...and when it does fall back, it says so instead of passing a draft off
# as a final. Rule: never drop or substitute input silently.
_mixed = {s["id"]: {"pass": "draft", "take": 0, "duration": 3.0,
                    "width": 544, "height": 960, "has_audio": True,
                    "file": "x.mp4"} for s in stored["segments"]}
_mixed[stored["segments"][0]["id"]] = dict(_mixed[stored["segments"][0]["id"]],
                                           **{"pass": "final"})
_vault.resolve = lambda project, seg, prefer: _mixed.get(seg["id"])
_vault.abs_path = lambda project, clip: "/nowhere/x.mp4"
_vault.thumb_path = lambda project, clip: None
_real_concat = nodes_run.media.concat_trimmed
nodes_run.media.concat_trimmed = (
    lambda clips, out, fps, w, h, include_audio=True:
    open(out, "wb").write(b"0" * 2048))
try:
    mix = nodes_run.H3PlannerStitch().stitch(
        proj, stored, "final", True, "h3planner", 1, False)
    ok("one final is enough to start a final stitch",
       mix["result"][0].endswith(".mp4"), mix["result"][3].splitlines()[0])
    ok("and the borrowed drafts are named in the report",
       "MIXED PASSES" in mix["result"][3] and "draft" in mix["result"][3])
finally:
    nodes_run.media.concat_trimmed = _real_concat
    _vault.resolve, _vault.abs_path = _real_resolve, _real_abs
    _vault.thumb_path = _real_thumb

print("")
print("H3 Story Planner - one brief, the whole timeline")
from h3_planner import nodes_story

STORY = {"n": 0, "beats": 0, "prose": 0, "batches": []}


def story_generate(cfg, system, user, schema, required_keys=(), min_words=0,
                   images=None):
    STORY["n"] += 1
    if "You are the director" in system:
        STORY["beats"] += 1
        return ({
            "style_prefix": "Cinematic 35mm anamorphic, warm grade",
            "world": "A rooftop in Delhi at golden hour.",
            "subject_definitions": "<Subject 1> a young man in a black jacket.",
            "segments": [
                {"seconds": 8.0, "scene": 1, "scene_name": "rooftop",
                 "action": "he crosses to the ledge",
                 "dialogue": "This city never asked me for permission.",
                 "opens_from": "by the door", "ends_with": "hands on the rail"},
                {"seconds": 8.0, "scene": 1, "scene_name": "rooftop",
                 "action": "he looks out", "opens_from": "ignored",
                 "ends_with": "turning back, sun behind him"},
                {"seconds": 8.0, "scene": 2, "scene_name": "stairwell",
                 "action": "he descends", "opens_from": "top of the stairs",
                 "ends_with": "pushing the door open"},
            ],
        }, "stub")
    STORY["prose"] += 1
    count = user.count("--- SEGMENT ")
    STORY["batches"].append(count)
    # Distinct per segment, and only the segment that was GIVEN a line carries
    # one. A stub that repeated segment 1's dialogue in every object is the
    # exact bleed the planner now detects and rewrites.
    beats = [
        ("<Subject 1> (S1) says, <d>[English] This city never asked me for "
         "permission.</d> [Shot 1] a wide shot, the camera pushes in toward "
         "<Subject 1> as he crosses the roof. Background noise includes "
         "distant traffic and chatter."),
        ("[Shot 1] a close shot, the camera tilts up the ledge to find "
         "<Subject 1> looking out over the rooftops, hands loose at his "
         "sides while the light drops behind the water tanks."),
        ("[Shot 1] a low-angle tracking shot following <Subject 1> down the "
         "stairwell, shoulder leading, the door swinging shut above him and "
         "the stripe of daylight narrowing to nothing."),
        ("[Shot 1] a handheld shot arcing right around <Subject 1> at the "
         "parapet, the skyline sliding behind his shoulder as he turns his "
         "head slowly to follow something out of frame."),
    ]
    out = []
    for i in range(count):
        obj, _ = fake_generate(cfg, system, user, schema)
        obj = dict(obj)
        obj["detailed_description"] = "".join(beats[i % len(beats)])
        out.append(obj)
    return ({"segments": out}, "stub")


engine.generate = story_generate
sp = project("story")
timeline, sheet, report = nodes_story.H3PlannerStoryPlanner().plan(
    sp, "A rapper crosses a Delhi rooftop at golden hour.", 24.0, 5.0, 10.0,
    "cinematic ad", "spoken lines", "performed on camera", 4, 8, False,
    "Ollama (Local)",
    "http://x", "m", 0.3,
    False, 0, cast=CAST)

ok("it returns a timeline", isinstance(timeline, dict))
check("three segments were planned", len(timeline["segments"]), 3)
check("the beat sheet was one call", STORY["beats"], 1)
check("and the prose was one more", STORY["prose"], 1)
check("all three written in a single batch", STORY["batches"], [3])
ok("that is 2 calls, not 1 per segment", STORY["n"] == 2, str(STORY["n"]))

check("scenes came through", [s["scene"] for s in timeline["segments"]],
      [1, 1, 2])
check("the handover was threaded", timeline["segments"][1]["opens_from"],
      "hands on the rail")
check("chaining stayed off by default",
      [s["link"] for s in timeline["segments"]], ["cut", "cut", "cut"])
ok("every segment got a full prompt",
   all(isinstance(s["prompt"], dict) and
       set(s["prompt"]) == set(nodes_prompt.SECTIONS)
       for s in timeline["segments"]))
ok("durations are on the ladder",
   all(abs(s["render_duration"] - s["target_duration"]) < 1e-6
       for s in timeline["segments"]),
   str([(s["target_duration"], s["render_duration"])
        for s in timeline["segments"]]))

flat = nodes_plan.flatten_prompt(timeline["segments"][0]["prompt"])
ok("the invented <Video 1> was stripped", "<Video 1>" not in flat, flat[:160])
ok("the file name was stripped", "my_track_02" not in flat)
# The old pair ("spoken lines" + "performed on camera") asked for a written
# script AND declared the voice track the whole soundtrack: the presenter then
# lip-synced words the recording never said. A written script now leaves the
# recording out, and says so.
ok("a written script does not also claim the recording",
   "<Audio 1>" not in flat and "used exactly as supplied" not in flat, flat[-300:])
ok("and the report says the audio is not used",
   "connected audio is NOT used" in report, report[:600])
ok("the style prefix is in the description",
   "Cinematic 35mm anamorphic" in timeline["segments"][0]["prompt"]
   ["detailed_description"])
ok("the cast wording is shared verbatim",
   len({s["prompt"]["subject_definitions"] for s in timeline["segments"]}) == 1)

ok("the beat sheet names the scenes", "SCENE 1" in sheet and "SCENE 2" in sheet)
ok("and shows the handover", "hands on the rail" in sheet)
ok("the report counts the calls", "2 model call(s)" in report, report[:200])
ok("the timeline was persisted",
   store.load(sp["timeline_path"]) is not None)

print("")
print("H3 Story Planner - a long piece is windowed")
STORY["beats"] = STORY["prose"] = STORY["n"] = 0
STORY["batches"] = []


def many_beats(cfg, system, user, schema, required_keys=(), min_words=0,
               images=None):
    if "You are the director" in system:
        STORY["beats"] += 1
        STORY["n"] += 1
        return ({"style_prefix": "P", "world": "W",
                 "subject_definitions": "<Subject 1> a man.",
                 "segments": [{"seconds": 8.0, "scene": 1 + i // 3,
                               "action": "beat %d" % i,
                               "ends_with": "state %d" % i}
                              for i in range(9)]}, "stub")
    return story_generate(cfg, system, user, schema)


engine.generate = many_beats
lp = project("story_long")
long_tl, _, long_report = nodes_story.H3PlannerStoryPlanner().plan(
    lp, "A longer piece.", 72.0, 5.0, 10.0, "short film",
    "none", "background only", 4, 8, True,
    "Ollama (Local)", "http://x", "m", 0.3, False, 0, cast=CAST)
check("nine segments", len(long_tl["segments"]), 9)
check("beats stayed one call", STORY["beats"], 1)
check("prose was windowed in fours", STORY["batches"], [4, 4, 1])
ok("that is 4 calls for 9 segments, not 9", STORY["n"] == 4,
   str((STORY["n"], STORY["prose"])))
ok("chaining was requested and applied inside scenes",
   any(s["link"] == "continue" for s in long_tl["segments"]),
   str([s["link"] for s in long_tl["segments"]]))
ok("but never across a scene change",
   all(not (s["link"] == "continue" and s["scene"] != p["scene"])
       for p, s in zip(long_tl["segments"], long_tl["segments"][1:])))

engine.generate = fake_generate


print("")
print("H3 Story Planner - the spoken script")
seg1 = timeline["segments"][0]
check("the planned line is kept on the segment", seg1["dialogue"],
      "This city never asked me for permission.")
body = seg1["prompt"]["detailed_description"]
ok("it reached the prompt as H3 dialogue", "<d>" in body, body[:120])
ok("with the language tag", "[English]" in body)
ok("and a speaker id", "(S1)" in body)
ok("the beat sheet prints the script", "says:" in sheet, sheet[:200])
ok("the report counts it", "dialogue" in report and "speak" in report)

# a line planned but dropped by the model must be reported, not swallowed
planner = nodes_story.H3PlannerStoryPlanner()
ok("a missing <d> is caught",
   not planner._dialogue_landed({"detailed_description": "she walks away."},
                                "Your morning, bottled."))
ok("a present one passes",
   planner._dialogue_landed(
       {"detailed_description": "<d>[English] Your morning, bottled.</d>"},
       "Your morning, bottled."))
ok("no line planned is never a failure",
   planner._dialogue_landed({"detailed_description": "she walks."}, ""))

# "none" must actually suppress the line even when the model writes one
ok("dialogue=none strips the planned line",
   all(not x.get("dialogue") for x in long_tl["segments"]),
   str([x.get("dialogue") for x in long_tl["segments"]][:3]))

print("")
print("H3 Story Planner - a second queue costs nothing")
STORY["n"] = STORY["beats"] = STORY["prose"] = 0
STORY["batches"] = []
engine.generate = story_generate
again_tl, again_sheet, again_report = nodes_story.H3PlannerStoryPlanner().plan(
    sp, "A rapper crosses a Delhi rooftop at golden hour.", 24.0, 5.0, 10.0,
    "cinematic ad", "spoken lines", "performed on camera", 4, 8, False,
    "Ollama (Local)", "http://x", "m", 0.3, True, 0, cast=CAST)
check("re-running made no model calls at all", STORY["n"], 0)
check("and returned the same segments", len(again_tl["segments"]), 3)
ok("every prompt is still there",
   all(isinstance(x["prompt"], dict) for x in again_tl["segments"]))
ok("the report says why it did nothing", "unchanged" in again_report,
   again_report[:90])
ok("the beat sheet still renders", "SCENE" in again_sheet)

# changing an input must plan again
STORY["n"] = 0
nodes_story.H3PlannerStoryPlanner().plan(
    sp, "A completely different brief about a kitchen.", 24.0, 5.0, 10.0,
    "cinematic ad", "spoken lines", "performed on camera", 4, 8, False,
    "Ollama (Local)", "http://x", "m", 0.3, True, 0, cast=CAST)
ok("a changed brief replans", STORY["n"] > 0, str(STORY["n"]))

# and reuse_existing off always replans
STORY["n"] = 0
nodes_story.H3PlannerStoryPlanner().plan(
    sp, "A completely different brief about a kitchen.", 24.0, 5.0, 10.0,
    "cinematic ad", "spoken lines", "performed on camera", 4, 8, False,
    "Ollama (Local)", "http://x", "m", 0.3, False, 0, cast=CAST)
ok("reuse_existing off forces a replan", STORY["n"] > 0, str(STORY["n"]))

print("")
print("H3 Story Planner - picking another model actually uses it")
KITCHEN = "A completely different brief about a kitchen."


def story_again(model, url="http://x", temperature=0.3, provider="Ollama (Local)",
                api_model="", p=None):
    STORY["n"] = 0
    return nodes_story.H3PlannerStoryPlanner().plan(
        p or sp, KITCHEN, 24.0, 5.0, 10.0, "cinematic ad", "spoken lines",
        "performed on camera", 4, 8, False, provider, url, model,
        temperature, True, 0, cast=CAST, api_model=api_model)


# Same model, reached differently: not a new writer, so nothing is spent.
story_again("m", url="http://127.0.0.1:11434", temperature=0.5)
check("a new URL or temperature alone does not replan", STORY["n"], 0)
# The symptom: fable chosen, "unchanged since the last plan", qwen3-vl's text.
_, _, sw_rep = story_again("qwen3.5-fable:9b")
ok("a different ollama_model replans", STORY["n"] > 0, str(STORY["n"]))
ok("and the report names both models",
   "Ollama (Local) | m" in sw_rep and "qwen3.5-fable:9b" in sw_rep, sw_rep[-300:])
story_again("qwen3.5-fable:9b")
check("the next queue with that model reuses its plan", STORY["n"], 0)
story_again("qwen3.5-fable:9b", provider="Google Gemini", api_model="gemini-2.5-flash")
ok("switching provider replans", STORY["n"] > 0, str(STORY["n"]))
story_again("some-other-local-model", provider="Google Gemini",
            api_model="gemini-2.5-flash")
check("ollama_model is ignored while the provider is an API", STORY["n"], 0)
# A timeline from before the backend was recorded has no writer to compare;
# replanning it on upgrade would throw away every clip rendered from it.
_old = store.load(sp["timeline_path"])
_old["context"].pop("backend", None)
store.save(sp["timeline_path"], _old)
story_again("yet-another-model", provider="Ollama (Local)")
check("a timeline with no recorded model is not replanned", STORY["n"], 0)

print("")
print("H3 Story Planner - a locked hand-written prompt is never touched")
lock_p = project("story_lock")
engine.generate = story_generate
lk1, _, _ = nodes_story.H3PlannerStoryPlanner().plan(
    lock_p, "the first brief", 24.0, 5.0, 10.0, "cinematic ad",
    "spoken lines", "background only", 4, 8, False,
    "Ollama (Local)", "http://x", "m", 0.3, True, 0, cast=CAST)

MINE = {k: "MY OWN HAND WRITTEN PROMPT" for k in nodes_prompt.SECTIONS}
saved = store.load(lock_p["timeline_path"])
saved["segments"][0]["prompt"] = dict(MINE)
saved["segments"][0]["state"] = store.LOCKED
store.save(lock_p["timeline_path"], saved)

# changing the brief must replan the rest and leave the locked one alone
STORY["n"] = 0
lk2, _, lock_rep = nodes_story.H3PlannerStoryPlanner().plan(
    lock_p, "a COMPLETELY different brief", 24.0, 5.0, 10.0, "cinematic ad",
    "spoken lines", "background only", 4, 8, False,
    "Ollama (Local)", "http://x", "m", 0.3, True, 0, cast=CAST)
first = lk2["segments"][0]
check("the locked segment stays locked", first["state"], store.LOCKED)
ok("and is not blanked", bool(first.get("prompt")), repr(first.get("prompt"))[:60])
check("it keeps the hand-written text", first["prompt"]["summary"],
      "MY OWN HAND WRITTEN PROMPT")
ok("while the others were replanned", STORY["n"] > 0, str(STORY["n"]))
ok("and they are not the hand-written text",
   lk2["segments"][1]["prompt"]["summary"] != "MY OWN HAND WRITTEN PROMPT")

# and re-queueing with nothing changed still costs no calls
STORY["n"] = 0
nodes_story.H3PlannerStoryPlanner().plan(
    lock_p, "a COMPLETELY different brief", 24.0, 5.0, 10.0, "cinematic ad",
    "spoken lines", "background only", 4, 8, False,
    "Ollama (Local)", "http://x", "m", 0.3, True, 0, cast=CAST)
check("a lock does not force a replan every queue", STORY["n"], 0)

# a new model replans the rest, and still leaves the lock alone
STORY["n"] = 0
lk3, _, _ = nodes_story.H3PlannerStoryPlanner().plan(
    lock_p, "a COMPLETELY different brief", 24.0, 5.0, 10.0, "cinematic ad",
    "spoken lines", "background only", 4, 8, False,
    "Ollama (Local)", "http://x", "a-new-model", 0.3, True, 0, cast=CAST)
ok("a model switch replans the unlocked segments", STORY["n"] > 0, str(STORY["n"]))
check("and the locked one keeps the hand-written text",
      lk3["segments"][0]["prompt"]["summary"], "MY OWN HAND WRITTEN PROMPT")

print("")
print("H3 Story Planner - nothing left to write is not a crash")
empty_p = project("story_all_locked")
engine.generate = story_generate
ep1, _, _ = nodes_story.H3PlannerStoryPlanner().plan(
    empty_p, "a brief to lock", 24.0, 5.0, 10.0, "cinematic ad",
    "none", "background only", 4, 8, False,
    "Ollama (Local)", "http://x", "m", 0.3, True, 0, cast=CAST)
locked_all = store.load(empty_p["timeline_path"])
for _s in locked_all["segments"]:
    _s["state"] = store.LOCKED
store.save(empty_p["timeline_path"], locked_all)

# reuse_existing OFF with every segment locked left `todo` empty, which made
# the window size zero and raised "range() arg 3 must not be zero".
try:
    ep2, _, ep_rep = nodes_story.H3PlannerStoryPlanner().plan(
        empty_p, "a brief to lock", 24.0, 5.0, 10.0, "cinematic ad",
        "none", "background only", 4, 8, False,
        "Ollama (Local)", "http://x", "m", 0.3, False, 0, cast=CAST)
    ok("every segment locked does not raise", True)
    ok("the timeline still comes back whole",
       all(x.get("prompt") for x in ep2["segments"]),
       str(len(ep2["segments"])))
    ok("and the report explains the no-op",
       "nothing needed writing" in ep_rep, ep_rep[:90])
except Exception as _ex:
    ok("every segment locked does not raise", False, repr(_ex))

# a window of zero from a wired input must not raise either
try:
    nodes_story.H3PlannerStoryPlanner().plan(
        project("story_zero_window"), "another brief", 24.0, 5.0, 10.0,
        "cinematic ad", "none", "background only", 0, 0, False,
        "Ollama (Local)", "http://x", "m", 0.3, False, 0, cast=CAST)
    ok("a zero window does not raise", True)
except Exception as _ex:
    ok("a zero window does not raise", False, repr(_ex))

print("")
print("H3 Story Planner - a short reply leaves no segment unwritten")
SHORT = {"n": 0, "sizes": []}


def stingy_generate(cfg, system, user, schema, required_keys=(), min_words=0,
                    images=None):
    """Returns ONE object however many segments were asked for."""
    if "You are the director" in system:
        return ({"style_prefix": "Cinematic 35mm", "world": "A beach.",
                 "subject_definitions": "<Subject 1> a woman.",
                 "segments": [{"seconds": 8.0, "scene": 1,
                               "action": "beat %d" % i,
                               "ends_with": "e%d" % i, "dialogue": ""}
                              for i in range(4)]}, "stub")
    SHORT["n"] += 1
    SHORT["sizes"].append(user.count("--- SEGMENT "))
    body = ("[Shot 1] a distinct beat %d, the light dropping behind her "
            "shoulder as she crosses the sand toward the water."
            % SHORT["n"])
    return ({"segments": [{k: ("".join(body)
                               if k == "detailed_description" else "x")
                           for k in nodes_prompt.SECTIONS}]}, "stub")


engine.generate = stingy_generate
short_tl, _, short_rep = nodes_story.H3PlannerStoryPlanner().plan(
    project("story_short"), "a perfume ad", 32.0, 5.0, 10.0, "cinematic ad",
    "none", "background only", 4, 8, False, "Ollama (Local)", "http://x",
    "m", 0.3, False, 0, cast=CAST)

check("four segments were planned", len(short_tl["segments"]), 4)
ok("every one ends up with a prompt",
   all(isinstance(x.get("prompt"), dict) for x in short_tl["segments"]),
   str([x["id"] for x in short_tl["segments"] if not x.get("prompt")]))
ok("the missing ones were written singly",
   SHORT["sizes"][0] == 4 and SHORT["sizes"][1:] == [1, 1, 1],
   str(SHORT["sizes"]))
ok("the report says the reply was short",
   "returned 1 of 4" in short_rep, short_rep[:100])
ok("and no segment is reported as unwritten",
   "NO prompt" not in short_rep)

# an impossible length window must say so instead of quietly using a fallback
engine.generate = story_generate
_, _, win_rep = nodes_story.H3PlannerStoryPlanner().plan(
    project("story_window"), "a brief", 15.0, 5.0, 5.0, "cinematic ad",
    "none", "background only", 4, 8, False, "Ollama (Local)", "http://x",
    "m", 0.3, False, 0, cast=CAST)
ok("an impossible clip-length window is reported",
   "no clip length exists" in win_rep, win_rep[:120])
ok("and it names the real lengths nearby",
   "4.458s" in win_rep or "5.167s" in win_rep, win_rep[:200])


# --------------------------------------------------------------------------
print("")
print("H3 Story Planner - two voice samples, two people talking")

# Their real brief: a cafe two-hander where <Audio 1> is the MALE voice and
# the male character is <Subject 2>, so pairing the tags in order is wrong.
DUO = {
    "members": [
        {"tag": "<Subject 1>", "kind": "Subject", "slot": 1, "key": "she",
         "role": "character", "note": "", "file": "she_01.png"},
        {"tag": "<Subject 2>", "kind": "Subject", "slot": 2, "key": "he",
         "role": "character", "note": "", "file": "he_01.png"},
        {"tag": "<Audio 1>", "kind": "Audio", "slot": 0, "key": "male_vo",
         "role": "audio", "note": "male voice", "file": "male_01.mp3"},
        {"tag": "<Audio 2>", "kind": "Audio", "slot": 0, "key": "female_vo",
         "role": "audio", "note": "female voice", "file": "female_01.mp3"},
    ],
    "size": 2, "has_audio": True, "audio_tag": "<Audio 1>",
    "counts": {"Subject": 2, "Picture": 0, "Video": 0, "Audio": 2},
}

VOICE = {"beats_system": "", "prose_system": "", "beats_user": ""}


def voice_generate(cfg, system, user, schema, required_keys=(), min_words=0,
                   images=None):
    if "You are the director" in system:
        VOICE["beats_system"] = system
        VOICE["beats_user"] = user
        return ({
            "style_prefix": "Cinematic 35mm, warm daylight grade",
            "world": "A corner cafe in late afternoon light.",
            "subject_definitions": "<Subject 1> platinum ponytails. "
                                   "<Subject 2> dark hair, mustache.",
            # Misbehaving the way a real reply does: one pair names a subject
            # that does not exist, and one segment names a speaker nobody
            # cast. Neither may reach the prompt.
            "voices": [{"audio": "<Audio 1>", "subject": "<Subject 2>"},
                       {"audio": "<Audio 2>", "subject": "<Subject 7>"}],
            "segments": [
                {"seconds": 5.875, "scene": 1, "scene_name": "cafe",
                 "action": "she comes through the door",
                 "dialogue": "You're late.", "speaker": "<Subject 1>",
                 "opens_from": "street", "ends_with": "at the counter"},
                {"seconds": 5.875, "scene": 1, "scene_name": "cafe",
                 "action": "he looks up from the table",
                 "dialogue": "The bus never came.", "speaker": "<Subject 2>",
                 "opens_from": "at the counter", "ends_with": "he stands"},
                {"seconds": 5.875, "scene": 1, "scene_name": "cafe",
                 "action": "she sets the cup down",
                 "dialogue": "It never does.", "speaker": "<Subject 9>",
                 "opens_from": "he stands", "ends_with": "both seated"},
            ],
        }, "stub")

    VOICE["prose_system"] = system
    count = user.count("--- SEGMENT ")
    out = []
    for i in range(count):
        obj, _ = fake_generate(cfg, system, user, schema)
        obj = dict(obj)
        obj["detailed_description"] = (
            "[Shot 1] Cinematic 35mm, warm daylight grade, <Subject 1> (S1) "
            "pushes the door open and says, <d>[English] You're late.</d> "
            "her mouth matching the words.")
        # The two failures this feature exists to stop, written in by hand:
        # a soundscape that forbids generated speech, and fully_copy.
        obj["overall_soundscape"] = (
            "All audio in this segment comes from <Audio 1> and is used "
            "exactly as supplied. No additional sound is present.")
        obj["non_diegetic_music"] = "N/A - the audio is supplied by <Audio 1>."
        obj["retention_analysis"] = (
            "<Subject 1>: fully_preserved. <Audio 1>: fully_copy, all shots.")
        out.append(obj)
    return ({"segments": out}, "stub")


engine.generate = voice_generate
vp = project("story_voices")
v_timeline, v_sheet, v_report = nodes_story.H3PlannerStoryPlanner().plan(
    vp, "A cafe two-hander. Use <audio 1> for the male and <audio 2> for the "
        "female character.", 18.0, 5.0, 6.0,
    "cinematic ad", "spoken lines", nodes_story.VOICE_SAMPLE, 4, 8, False,
    "Ollama (Local)", "http://x", "m", 0.3, False, 0, cast=DUO)

seg = v_timeline["segments"][0]
sound = seg["prompt"]["overall_soundscape"]
ok("the copy-the-track soundscape is gone",
   "used exactly as supplied" not in sound and "No additional sound" not in sound,
   sound[:80])
ok("and it says the dialogue is spoken on camera",
   "spoken on camera" in sound, sound[:80])
ok("both voices are named in it",
   "<Audio 1>" in sound and "<Audio 2>" in sound, sound[-120:])
ok("the music section no longer defers to the track",
   seg["prompt"]["non_diegetic_music"].startswith("N/A - there is no scored"),
   seg["prompt"]["non_diegetic_music"])

ret = seg["prompt"]["retention_analysis"]
ok("fully_copy is replaced by reference", "fully_copy" not in ret, ret)
ok("every audio tag gets a retention line, not just the first",
   "<Audio 1>: reference" in ret and "<Audio 2>: reference" in ret, ret)
ok("the subject definitions still survive", "fully_preserved" in ret, ret)

# The casting the director chose, checked against the cast that exists.
ok("the brief's casting is honoured over pairing in order",
   "<Audio 1> supplies the voice of <Subject 2>" in VOICE["prose_system"],
   VOICE["prose_system"][:200])
ok("a pair naming a subject that does not exist is repaired",
   "<Subject 7>" not in VOICE["prose_system"]
   and "<Audio 2> supplies the voice of <Subject 1>" in VOICE["prose_system"])
ok("the two speakers get different ids",
   "<Subject 2>, who speaks as (S2)" in VOICE["prose_system"]
   and "<Subject 1>, who speaks as (S1)" in VOICE["prose_system"],
   VOICE["prose_system"][:260])

ok("the director is told the audio is a voice sample, not a soundtrack",
   "VOICE SAMPLES" in VOICE["beats_system"]
   and "used exactly as given" not in VOICE["beats_system"])
ok("and the beat sheet is briefed as a conversation",
   "THIS IS A CONVERSATION" in VOICE["beats_user"], VOICE["beats_user"][:80])
ok("the silence rules for a voice-over ad are not applied to it",
   "The final segment is silent" not in VOICE["beats_user"])

check("who speaks is carried on the segment",
      [s.get("speaker") for s in v_timeline["segments"]],
      ["<Subject 1>", "<Subject 2>", ""])
ok("a speaker nobody cast is dropped rather than trusted",
   "<Subject 9>" not in str(v_timeline["segments"]))
ok("the report shows the casting and the line count",
   "<Audio 1> = <Subject 2> (S2)" in v_report, [
       l for l in v_report.splitlines() if l.startswith("voices")])

# and the same planner on the same cast with the old role is untouched
labelled = nodes_story.H3PlannerStoryPlanner._speaker_label(
    {"speaker": "<Subject 2>"},
    nodes_story.cast_voices(DUO, [{"audio": "<Audio 1>",
                                   "subject": "<Subject 2>"}]))
check("the prose call names the right speaker for a line", labelled,
      "<Subject 2> (S2)")
check("a line with no speaker falls back to the first cast voice",
      nodes_story.H3PlannerStoryPlanner._speaker_label(
          {}, nodes_story.cast_voices(DUO)), "<Subject 1> (S1)")

idle = nodes_story.H3PlannerStoryPlanner._voices_used(
    [{"speaker": "<Subject 1>"}, {"speaker": "<Subject 1>"}],
    nodes_story.cast_voices(DUO))
ok("a cast voice that never speaks is reported", len(idle) == 1
   and "<Subject 2>" in idle[0], str(idle))
check("and nothing is reported when both speak",
      nodes_story.H3PlannerStoryPlanner._voices_used(
          [{"speaker": "<Subject 1>"}, {"speaker": "<Subject 2>"}],
          nodes_story.cast_voices(DUO)), [])


# --------------------------------------------------------------------------
print("")
print("H3 Timeline - a refined prompt survives the planner re-running")
import json
# The user's exact loop: a planner wired into the Timeline, a segment
# rendered, the card refined, the graph queued again. The planner handed back
# its original prompt, the refine was overwritten, and the same shot rendered
# again. Adversarial the way the real pipeline is: the planner also saves its
# own prompts over the timeline on disk BEFORE the Timeline node runs.
TL = nodes_plan.H3PlannerTimeline()
kp = project("keep_edits")


def planned(p2="[Shot 1] a wide of the cafe as she walks in."):
    return {"name": kp["name"], "context": {},
            "segments": [
                {"id": "seg_01", "target_duration": 5.0,
                 "prompt": "[Shot 1] he looks up from the table."},
                {"id": "seg_02", "target_duration": 5.0, "prompt": p2}]}


def queue(upstream, widget):
    store.save(kp["timeline_path"], store.merge(
        store.load(kp["timeline_path"]),
        store.normalize_timeline(upstream, kp)))           # the planner's save
    out = TL.build(kp, "inline", widget, "merge", True, timeline=upstream)
    return out, out["ui"]["h3_timeline"][0]["authored"]


first, widget = queue(planned(), "{}")
doc = json.loads(widget)
ok("the planner's delivery is recorded on each card",
   all(s.get("planned_prompt_hash") for s in doc["segments"]))

# seg_02 renders
disk = store.load(kp["timeline_path"])
s2 = store.find(disk, "seg_02")
s2["clips"] = {"draft": {"file": "old.mp4", "pass": "draft", "take": 0}}
s2["state"] = "draft"
store.save(kp["timeline_path"], disk)

# refine seg_02: what the route does on disk, and what the card does in the
# widget
REFINED = "[Shot 1] a LOW ANGLE of her walking away from camera."
disk = store.load(kp["timeline_path"])
s2 = store.find(disk, "seg_02")
s2["prompt"] = REFINED
s2["refine_note"] = "make it a low angle, she walks away"
s2["spec_hash"] = store.spec_hash(s2)
s2["clips"] = {}
s2["state"] = store.PENDING
store.save(kp["timeline_path"], disk)
for s in doc["segments"]:
    if s["id"] == "seg_02":
        s["prompt"] = REFINED
        s["refine_note"] = "make it a low angle, she walks away"
widget = json.dumps(doc)

second, widget = queue(planned(), widget)
live = store.load(kp["timeline_path"])
check("the refined prompt stays on the timeline",
      store.find(live, "seg_02")["prompt"], REFINED)
check("and in the card strip's JSON",
      [s["prompt"] for s in json.loads(widget)["segments"]
       if s["id"] == "seg_02"][0], REFINED)
ok("the segment renders again rather than reusing the old clip",
   store.find(live, "seg_02")["state"] == store.PENDING
   and not store.find(live, "seg_02").get("clips"))
ok("the report says the edit was kept",
   "kept your edited prompt on seg_02" in second["result"][1],
   second["result"][1][:160])
check("an untouched segment still takes the planner's prompt",
      store.find(live, "seg_01")["prompt"], "[Shot 1] he looks up from the table.")

third, widget = queue(planned(), widget)
check("it is still there on the queue after that",
      store.find(store.load(kp["timeline_path"]), "seg_02")["prompt"], REFINED)

# the planner genuinely re-writes seg_02: its new prompt wins, loudly
NEW = "[Shot 1] a new plan: she sits down opposite him."
fourth, widget = queue(planned(NEW), widget)
back = store.find(store.load(kp["timeline_path"]), "seg_02")
check("a real re-plan of that segment replaces the edit", back["prompt"], NEW)
ok("and the report names the lost edit",
   "REPLACED your edited prompt on seg_02" in fourth["result"][1])
check("the stale refine note goes with it", back.get("refine_note"), "")

# a hand edit on the card, no refine note, is kept the same way
doc = json.loads(widget)
for s in doc["segments"]:
    if s["id"] == "seg_01":
        s["prompt"] = "[Shot 1] HAND EDIT: he stands to greet her."
fifth, widget = queue(planned(NEW), json.dumps(doc))
check("a hand edit on the card is kept too",
      store.find(store.load(kp["timeline_path"]), "seg_01")["prompt"],
      "[Shot 1] HAND EDIT: he stands to greet her.")

# a card from before the planned prompt was recorded
old = {"name": kp["name"], "segments": [
    {"id": "seg_01", "prompt": "[Shot 1] REFINED EARLIER.",
     "refine_note": "earlier note"},
    {"id": "seg_02", "prompt": "[Shot 1] stale copy, never refined."}]}
sixth, _ = queue(planned(NEW), json.dumps(old))
after = store.load(kp["timeline_path"])
check("an older card that was refined keeps its refine",
      store.find(after, "seg_01")["prompt"], "[Shot 1] REFINED EARLIER.")
check("an older card that was never refined takes the planner's prompt",
      store.find(after, "seg_02")["prompt"], NEW)

# a card strip that belongs to another project leaks nothing across
foreign = {"name": "some_other_project", "segments": [
    {"id": "seg_02", "prompt": "[Shot 1] FROM ANOTHER PROJECT.",
     "refine_note": "x"}]}
seventh, _ = queue(planned(NEW), json.dumps(foreign))
check("edits from another project's card strip are ignored",
      store.find(store.load(kp["timeline_path"]), "seg_02")["prompt"], NEW)

# --------------------------------------------------------------------------
print("")
print("H3 Segment Prompter - an idea is planned once, and every segment is complete")
# The user's run: an 86-second music video from an idea alone, a stage picture
# and a character sheet. Each segment was written blind and on its own: the
# looks were invented, <Subject 1> was the singer in some segments and the
# guitarist in others, only segment 1's definitions reached the rest, and six
# summaries came out "N/A". The stub misbehaves the way that run did.
IDEA = ("<Picture 1> is the main anchor image where the band is performing, "
        "use <Picture 2> as character sheets of band characters. <Audio 1> is "
        "the audio. first 28 seconds have only instrumental (no lip sync). "
        "then the lyrics comes. the main lead singer is singing this and "
        "others are playing their instruments. dont use <Picture 2> in the "
        "video.")
BAND = {
    "members": [
        {"tag": "<Picture 1>", "kind": "Picture", "slot": 1, "number": 1,
         "key": "main_stage", "role": "composition", "note": "",
         "file": "main_stage.png"},
        {"tag": "<Picture 2>", "kind": "Picture", "slot": 2, "number": 2,
         "key": "character sheet", "role": "character", "note": "",
         "file": "sheet_0916.png"},
        {"tag": "<Audio 1>", "kind": "Audio", "slot": 0, "number": 1,
         "key": "wired_audio_1", "role": "audio", "note": "", "file": ""},
    ],
    "size": 2, "has_audio": True, "audio_tag": "<Audio 1>",
    "counts": {"Subject": 0, "Picture": 2, "Video": 0, "Audio": 1},
}
PLAN_CAST = [
    {"tag": "<Subject 1>", "who": "lead singer", "from": "<Picture 2>",
     "looks": "long dark messy hair. A scar on the left cheek. Black jacket "
              "with chains"},
    {"tag": "Subject 2", "who": "guitarist", "from": "<Picture 2>",
     "looks": "short dark hair, black sleeveless top, red guitar"},
    {"tag": "<Subject 3>", "who": "drummer", "from": "<Picture 9>",
     "looks": "shaved head, tattooed arms"},
    {"tag": "<Subject 4>", "who": "bassist", "from": "<Picture 2>",
     "looks": "long braids, leather vest"},
]
IP = {"plan_calls": [], "seg_calls": [], "plan_mode": "short_then_full",
      "sections": [], "shots": 2}


def plan_reply(count):
    return {
        "cast": PLAN_CAST,
        "segments": [{"index": n + 1,
                      "action": "PLANNED ACTION %d: the camera finds the band "
                                "from a new angle." % (n + 1),
                      "featured": ["<Subject %d>" % (n % 4 + 1), "<Subject 8>"],
                      "vocals": "instrumental" if n < 3 else "sung"}
                     for n in range(count)],
        "performance": "sings",
        "performer": "",                 # left empty, as qwen did
        "vocal_sections": IP["sections"],
    }


def idea_generate(cfg, system, user, schema, required_keys=(), min_words=0,
                  images=None):
    if system == nodes_prompt.PLAN_SYSTEM:
        IP["plan_calls"].append({"user": user, "images": list(images or []),
                                 "max": cfg.max_output_tokens})
        if IP["plan_mode"] == "raise":
            raise RuntimeError("connection refused")
        if IP["plan_mode"] == "short_then_full" and len(IP["plan_calls"]) == 1:
            return plan_reply(7), "stub"            # 7 of the 11 asked for
        return plan_reply(11), "stub"
    IP["seg_calls"].append({"user": user, "images": list(images or []),
                            "system": system,
                            "keys": sorted((schema or {}).get("properties", {}))
                            if isinstance(schema, dict) else []})
    n = len(IP["seg_calls"])
    if "LEFT summary" in user:                      # the section retry
        return ({"summary": ""} if n % 2 else
                {"summary": "[reference generation] The band plays on, "
                            "call %d." % n}), "stub"
    return {
        # its own, different wording, and only for one subject
        # ... citing the character sheet first, as the real model did
        "subject_definitions": "<Subject 1> is a man with short hair and a "
                               "leather jacket, from <Picture 2>.",
        # the whole summary names subjects this segment does not define;
        # every third call leaves it empty
        "summary": "" if n % 3 == 0 else (
            "%s The band <Subject 1>, <Subject 2>, <Subject 3> and "
            "<Subject 4> perform, call %d."
            % ("[video continuation]" if n % 4 == 1 else
               "[reference generation]", n)),
        "retention_analysis": "<Subject 1> (appears in [Shot 1], [Shot 7]): "
                              "fully_preserved - identity.<Picture 2> ([Shot "
                              "1] first frame): fully_preserved - composition "
                              "anchor for the stage.",
        "detailed_description": (
            "[Shot 1] <Subject 3> hits the drums hard under a red light, "
            "call %d. The scene opens on <Picture 2>, a wide of the main "
            "stage. [Shot 2] At 00:03.000, <Subject 7> waves at the camera "
            "while <Subject 2> plays a riff. <Subject 1> from <Picture 2> "
            "raps into the mic, his mouth matching the words. <Subject 2> "
            "(S2) turns and says, <d>'[lyrics]'</d>, head banging. <Subject 1> "
            "(S1) roars <d>[English] Burn it all down</d>. <Subject 3> pounds "
            "the kit, mouth matching the words as he sings. %s %s"
            % (n, " ".join("[Shot %d] At 00:0%d.500, a cut to the crowd."
                           % (k, k) for k in range(3, IP["shots"] + 1)),
               " ".join("Beat %d.%d: the %s camera %s past %s." % (
                n, k, ["handheld", "crane", "dolly", "static", "whip"][(n + k) % 5],
                ["drifts", "pushes", "arcs", "tilts", "tracks"][(n * k) % 5],
                ["the amps", "the kit", "the crowd", "the lights"][(n + 2 * k) % 4])
                for k in range(14)))),
        "overall_soundscape": "Crowd noise.",
        "non_diegetic_music": "<Audio 1> drives it.",
    }, "stub"


engine.generate = idea_generate
_real_image_b64 = engine.image_b64
engine.image_b64 = lambda path: "IMG:" + os.path.basename(path)


def idea_project(name):
    return nodes_plan.H3PlannerProject().build(
        name, 24.0, "16:9", "draft", 0.6, 1.2, 32, 12345, 17, 5, 5, "up",
        10.0, 6.0, 10)[0]


def run_idea(proj, reuse=False):
    return nodes_prompt.H3PlannerSegmentPrompter().write(
        proj, "", 86.0, 8.0, 2, "music video", "performed on camera",
        "Ollama (Local)", "http://127.0.0.1:11434", "qwen3-vl:8b", 0.25,
        reuse, 371069875, cast=BAND, idea=IDEA, max_output_tokens=3072)


ip = idea_project("idea_plan")
tl, rep = run_idea(ip)
segs = tl["segments"]
check("the 86-second idea is 11 segments", len(segs), 11)

check("the plan is asked for twice when it comes back short",
      len(IP["plan_calls"]), 2)
ok("and the retry says why", "7 segment(s), 11 were asked for"
   in IP["plan_calls"][1]["user"])
check("the planner sees both pictures", IP["plan_calls"][0]["images"],
      ["IMG:main_stage.png", "IMG:sheet_0916.png"])
ok("so does every segment writer",
   all(c["images"] == ["IMG:main_stage.png", "IMG:sheet_0916.png"]
       for c in IP["seg_calls"]))
ok("the plan gets room for its long reply",
   IP["plan_calls"][0]["max"] >= 4096)
ok("the planner is told each picture's job",
   "<Picture 2> (character sheet) = IDENTITY reference"
   in IP["plan_calls"][0]["user"])

canon = tl["context"]["subject_definitions"]
check("the plan's cast becomes the shared wording, one line per subject",
      len(nodes_prompt.subject_lines(canon)), 4)
ok("with the looks read from the picture, full stops and all",
   "<Subject 1> is lead singer, from <Picture 2>: long dark messy hair; A scar"
   " on the left cheek; Black jacket with chains." in canon, canon[:200])
ok("a picture the cast does not have is not credited",
   "<Picture 9>" not in canon and "<Subject 3> is drummer:" in canon)
ok("and the report says so",
   "<Subject 3> was said to come from <Picture 9>" in rep)
ok("the plan is kept on the timeline for the next queue",
   tl["context"]["plan"]["plan"]["beats"][10]["action"].startswith(
       "PLANNED ACTION 11"))
ok("a featured subject the plan never defined is dropped",
   all(8 not in b["featured"] for b in tl["context"]["plan"]["plan"]["beats"]))
ok("the backend is saved for refine at last", tl["context"].get("backend"))

third = [c["user"] for c in IP["seg_calls"]
         if "SEGMENT 3 OF 11" in c["user"]][0]
ok("segment 3 is told where it sits in the track",
   "15.64s to 23.45s of the whole 86.00s video" in third, third[:300])
ok("and what the plan says happens in it",
   "PLANNED ACTION 3:" in third and "PLANNED ACTION 2:" in third
   and "PLANNED ACTION 4:" in third)
ok("and who is on screen", "<Subject 3> (drummer)" in third)
ok("and which verb the performer takes, and who that is",
   "<Subject 1> (lead singer) sings" in third
   and "Nobody else's mouth moves to the words" in third)
ok("the singer is found from the cast when the plan leaves performer empty",
   tl["context"]["plan"]["plan"]["performer"] == 1)
ok("and the soundscape names the singer, not 'the subject on screen'",
   all("performed on camera by <Subject 1>" in s["prompt"]["overall_soundscape"]
       for s in segs if "performed on camera" in s["prompt"]["overall_soundscape"]))
ok("a spoken line with no words in it is removed",
   all("[lyrics]" not in json.dumps(s["prompt"]) for s in segs))
ok("the guitarist it was given to does not keep a speaker id",
   all("<Subject 2> (S2)" not in s["prompt"]["detailed_description"] for s in segs))
# The song holds the words and the idea quotes none, so a lyric in the prompt
# is one the model made up; it contradicts what is heard.
ok("a lyric the model made up is removed: the song holds the words",
   all("Burn it all down" not in s["prompt"]["detailed_description"]
       for s in segs))
ok("the singer still performs, only the made-up words go",
   all("<Subject 1> roars" in s["prompt"]["detailed_description"]
       for s in segs[4:]),
   segs[4]["prompt"]["detailed_description"][:400])
ok("only the performer sings: the drummer's singing is taken away",
   all("<Subject 3> pounds the kit." in s["prompt"]["detailed_description"]
       for s in segs))
ok("a sentence left with nothing but someone else's singing is dropped, "
   "not replaced with stock band wording",
   all("keeps playing" not in s["prompt"]["detailed_description"]
       and "<Subject 2> (S2)" not in s["prompt"]["detailed_description"]
       for s in segs))
check("a summary claims no keyframe task without a frame picture",
      nodes_prompt.fix_summary_type("[keyframe completion] The band plays.",
                                    BAND, "performed on camera"),
      "[reference generation + audio reuse] The band plays.")
ok("a summary never claims a video task with no video connected",
   all("[video continuation]" not in s["prompt"]["summary"] for s in segs)
   and all(s["prompt"]["summary"].startswith("[") for s in segs))
ok("glued retention lines are separated",
   all(".<" not in s["prompt"]["retention_analysis"] for s in segs))
ok("and the cast numbers are fixed", "never swap them" in third)

problems = []
for s in segs:
    p = s["prompt"]
    defined = set(nodes_prompt.defining_lines(p["subject_definitions"]))
    cited = nodes_prompt.cited_numbers(p, "Subject")
    if cited - defined:
        problems.append("%s cites %s undefined" % (s["id"], sorted(cited - defined)))
    for n in cited:
        line = nodes_prompt.defining_lines(canon).get(n)
        if line and line not in p["subject_definitions"]:
            problems.append("%s: <Subject %d> not in the shared wording" % (s["id"], n))
    if "short hair and a leather jacket" in p["subject_definitions"]:
        problems.append("%s kept its own invented looks" % s["id"])
    for key in ("summary", "retention_analysis", "detailed_description"):
        if p[key].strip() in ("", "N/A"):
            problems.append("%s: %s is empty" % (s["id"], key))
    for n in cited:
        if "<Subject %d>" % n not in p["retention_analysis"]:
            problems.append("%s: no retention for <Subject %d>" % (s["id"], n))
    if "<Subject 7>" in json.dumps(p):
        problems.append("%s: the undefined subject survived" % s["id"])
ok("every segment defines every subject it cites, in the shared words, with "
   "a summary and a retention line for each", not problems,
   "; ".join(problems[:6]))
ok("a sentence naming an undefined subject keeps its action",
   all("someone waves at the camera" in s["prompt"]["detailed_description"]
       for s in segs))
ok("a retention line only claims shots the subject is really in",
   all("<Subject 4>: fully_preserved" in s["prompt"]["retention_analysis"]
       for s in segs if "<Subject 4>" in s["prompt"]["summary"]
       and "<Subject 4>" not in s["prompt"]["detailed_description"]))
ok("a summary naming someone no shot shows is not kept as it was",
   all("<Subject 4> perform" not in s["prompt"]["summary"] for s in segs)
   and all(s["prompt"]["summary"].strip() not in ("", "N/A") for s in segs))
ok("the undefined subject was asked about before being renamed",
   any("CITED <Subject 7>, WHICH NOTHING DEFINES" in c["user"]
       for c in IP["seg_calls"]))
ok("an empty summary is asked for again",
   any("LEFT summary EMPTY" in c["user"] for c in IP["seg_calls"]))
ok("and written in code when the retry is empty too",
   any(s["prompt"]["summary"].startswith(
       "[reference generation + audio reuse] The target video shows this:")
       for s in segs), [s["prompt"]["summary"][:60] for s in segs])
ok("the report lists the repairs", "REPAIRED" in rep and "summary empty" in rep)
ok("the report shows the plan and the pictures",
   "plan          one plan for the whole video, made for this run: 11 of 11"
   in rep and "shown to the model: <Picture 1>, <Picture 2>" in rep, rep[:600])

# reuse_existing: nothing is asked again, nothing changes
before = json.dumps([s["prompt"] for s in segs], sort_keys=True)
store.save(ip["timeline_path"], tl)
IP["plan_calls"], IP["seg_calls"] = [], []
tl2, rep2 = run_idea(ip, reuse=True)
check("with reuse_existing on, the plan is not asked for again",
      len(IP["plan_calls"]), 0)
check("and no segment is rewritten", len(IP["seg_calls"]), 0)
check("so the prompts are exactly the same",
      json.dumps([s["prompt"] for s in tl2["segments"]], sort_keys=True), before)
ok("the report says the plan was reused", "reused from the saved timeline" in rep2)

# Picking another model in the menu must actually use it, plan and prose.
IP["plan_calls"], IP["seg_calls"] = [], []
tl_sw, rep_sw = nodes_prompt.H3PlannerSegmentPrompter().write(
    ip, "", 86.0, 8.0, 2, "music video", "performed on camera",
    "Ollama (Local)", "http://127.0.0.1:11434", "qwen3.5-fable:9b", 0.25,
    True, 371069875, cast=BAND, idea=IDEA, max_output_tokens=3072)
ok("a different ollama_model asks for a new plan", len(IP["plan_calls"]) > 0)
check("and rewrites every segment", len(IP["seg_calls"]) >= 11, True)
ok("the report says the model changed",
   "model         changed from Ollama (Local) | qwen3-vl:8b to "
   "Ollama (Local) | qwen3.5-fable:9b" in rep_sw, rep_sw[:400])
store.save(ip["timeline_path"], tl_sw)
IP["plan_calls"], IP["seg_calls"] = [], []
_, rep_same = nodes_prompt.H3PlannerSegmentPrompter().write(
    ip, "", 86.0, 8.0, 2, "music video", "performed on camera",
    "Ollama (Local)", "http://127.0.0.1:11434", "qwen3.5-fable:9b", 0.25,
    True, 371069875, cast=BAND, idea=IDEA, max_output_tokens=3072)
check("the same model next queue reuses everything",
      (len(IP["plan_calls"]), len(IP["seg_calls"])), (0, 0))
ok("and the report names it", "model         Ollama (Local) | qwen3.5-fable:9b"
   in rep_same, rep_same[:300])

# a treatment is unaffected by all of this
IP["plan_calls"], IP["seg_calls"] = [], []
nodes_prompt.H3PlannerSegmentPrompter().write(
    idea_project("idea_plan_treatment"), TREATMENT, 15.0, 10.0, 1, "auto",
    "background only", "Ollama (Local)", "http://127.0.0.1:11434",
    "qwen3-vl:8b", 0.25, False, 0, cast=CAST)
check("a treatment makes no plan call", len(IP["plan_calls"]), 0)
ok("and sends no pictures", all(not c["images"] for c in IP["seg_calls"]))

# the plan call failing does not stop the node
IP["plan_mode"] = "raise"
IP["plan_calls"], IP["seg_calls"] = [], []
tl3, rep3 = run_idea(idea_project("idea_plan_down"))
ok("a failed plan still writes every segment",
   all(s["prompt"] for s in tl3["segments"]))
ok("and says loudly that it had no plan",
   "plan          FAILED — the plan request failed: connection refused" in rep3)
IP["plan_mode"] = "short_then_full"

# --------------------------------------------------------------------------
print("")
print("H3 Segment Prompter - the idea's timing, shot count and picture jobs hold")
# Same run. The idea said the first 28 seconds are instrumental, and three
# clips inside them sang. It said the character sheet is not to be used in the
# video, and seven clips opened on it. shots_per_segment was 2, and one clip
# had 25 shots.
first = segs[0]["prompt"]
ok("a character sheet is never the opening frame",
   all("opens on <Picture 2>" not in s["prompt"]["detailed_description"]
       for s in segs))
ok("the place it was used for becomes the stage picture",
   "opens on <Picture 1>, a wide of the main stage"
   in first["detailed_description"], first["detailed_description"][:300])
ok("a subject named 'from' the sheet keeps only its tag",
   all("from <Picture 2>" not in s["prompt"]["detailed_description"]
       for s in segs))
ok("the sheet is still credited where it belongs, in the definitions",
   all("<Picture 2>" in s["prompt"]["subject_definitions"] for s in segs))
ok("its retention line says identity only, never first frame",
   all("<Picture 2>: reference - the appearance of the subjects taken from it "
       "only" in s["prompt"]["retention_analysis"]
       and "first frame" not in s["prompt"]["retention_analysis"]
       for s in segs))
ok("the stage picture is in every segment",
   all("<Picture 1>" in s["prompt"]["detailed_description"] for s in segs))
ok("and retained as the setting",
   all("<Picture 1>" in s["prompt"]["retention_analysis"] for s in segs))


def performed(body):
    """The description minus the instrumental cue, which says nobody sings."""
    return vocals_mod.ANY_CUE_RE.sub("", body)


sung = [s for s in segs
        if "sings into the mic" in s["prompt"]["detailed_description"]]
ok("a metal singer sings: 'raps' is not left in",
   all("raps" not in performed(s["prompt"]["detailed_description"])
       for s in segs) and sung)
ok("the picture jobs reach the writer",
   all("PICTURE JOBS" in c["system"] for c in IP["seg_calls"]))

check("shots_per_segment caps each clip at 2 shots",
      [len(re.findall(r"\[Shot \d+\]", s["prompt"]["detailed_description"]))
       for s in segs], [2] * 11)
ok("and the writer is told so",
   all("at most 2 shot(s)" in c["user"] for c in IP["seg_calls"]
       if "SEGMENT" in c["user"] and "LEFT" not in c["user"]))
ok("retention points at no shot the clip does not have",
   all("[Shot 7]" not in s["prompt"]["retention_analysis"] for s in segs))
check("a long budget is still bounded by the clip's length",
      nodes_prompt.shot_budget(10, 7.818), 5)
check("and never below one shot", nodes_prompt.shot_budget(0, 1.0), 1)

# the model writes eight shots into a two-shot clip
IP["shots"] = 8
IP["plan_calls"], IP["seg_calls"] = [], []
tl5, rep5 = run_idea(idea_project("idea_many_shots"))
body5 = tl5["segments"][0]["prompt"]["detailed_description"]
check("eight shots written, two kept",
      len(re.findall(r"\[Shot \d+\]", body5)), 2)
ok("the folded shots keep their action", body5.count("a cut to the crowd") == 6,
   body5[:400])
ok("and the report names it", "6 extra shot(s) folded into shot 2" in rep5)
IP["shots"] = 2

# the plan did not place the vocals itself: its per-segment states are used
check("with no vocal times, the plan's segment states become the timeline",
      tl["context"].get("vocal_timeline"),
      [{"start": 0.0, "end": 23.454, "kind": "instrumental"},
       {"start": 23.454, "end": 85.998, "kind": "vocals"}])

# the plan places them: first 28 seconds instrumental, as the idea says
IP["sections"] = [{"start": 0, "end": 28, "kind": "instrumental"}]
IP["plan_calls"], IP["seg_calls"] = [], []
tl6, rep6 = run_idea(idea_project("idea_vocals"))
check("the idea's 28 instrumental seconds become the vocal timeline",
      tl6["context"]["vocal_timeline"],
      [{"start": 0.0, "end": 28.0, "kind": "instrumental"},
       {"start": 28.0, "end": 85.998, "kind": "vocals"}])
by_seg = {}
for c in IP["seg_calls"]:
    m = re.search(r"SEGMENT (\d+) OF 11", c["user"])
    if m and "LEFT" not in c["user"]:
        by_seg[int(m.group(1))] = c
instrumental = nodes_prompt.INSTRUMENTAL_GUIDANCE.strip()
check("clips 1-3 are written as instrumental, 4 on are not",
      [instrumental in by_seg[n]["system"] for n in range(1, 12)],
      [True, True, True] + [False] * 8)
ok("clip 4 is told exactly where the singing starts inside it",
   "sung only from 4.545s to 7.818s" in by_seg[4]["user"],
   [l for l in by_seg[4]["user"].splitlines() if "sung" in l])
ok("nobody sings in the instrumental clips",
   all(not re.search(r"\b(sings|raps|singing|mouth matching)\b",
                     performed(s["prompt"]["detailed_description"]))
       for s in tl6["segments"][:3]))
ok("the singer still sings once the vocals start",
   all("sings into the mic" in s["prompt"]["detailed_description"]
       for s in tl6["segments"][4:]))
ok("the report shows the timeline and where it came from",
   "vocals        from your idea (the idea's own times): 00:00.000-00:28.000 "
   "instrumental, 00:28.000-01:25.998 vocals — 7 sung, 3 instrumental, "
   "1 mixed clip(s)" in rep6, [l for l in rep6.splitlines() if "vocals" in l])

# an idea that says nothing about the song gets no timeline, whatever the
# model claims
IDEA_SAVED = IDEA
IDEA = "a gritty metal band on <Picture 1>, faces from <Picture 2>."
IP["plan_calls"], IP["seg_calls"] = [], []
tl7, rep7 = run_idea(idea_project("idea_no_timing"))
check("no timing in the idea, no vocal timeline",
      tl7["context"].get("vocal_timeline"), None)
ok("so every clip follows audio_role, as before",
   all(instrumental not in c["system"] for c in IP["seg_calls"]))
IDEA = IDEA_SAVED
IP["sections"] = []
# --------------------------------------------------------------------------
print("")
print("H3 Segment Prompter - the picture and subject numbers reach H3 unchanged")
# The prompt engine renumbers every tag by first appearance, and its dedupe
# renumbers definitions from 1. subject_definitions named the character sheet,
# <Picture 2>, first, so in every prompt the sheet became <Picture 1> and the
# stage <Picture 2>: the text described the two wired images the wrong way
# round. The stub below renumbers exactly as the real engine does.
_LABEL = re.compile(r"<\s*(Subject|Picture|Video|Audio)\s*(\d+)\s*>")


def renumbering_normalize(text, duration=0.0):
    order = {}
    for kind, n in _LABEL.findall(text):
        seen = order.setdefault(kind, [])
        if n not in seen:
            seen.append(n)
    return _LABEL.sub(lambda m: "<%s %d>" % (
        m.group(1), order[m.group(1)].index(m.group(2)) + 1), text)


def renumbering_dedupe(text):
    parts = [p.strip() for p in re.split(r"(?=<Subject\s*\d+>\s*(?:=|is\s))", text)
             if p.strip().startswith("<Subject")]
    if not parts:
        return text
    return "\n".join("<Subject %d>%s" % (i + 1, re.sub(r"^<Subject\s*\d+>", "", p))
                     for i, p in enumerate(parts))


def renumbering_render(obj, duration=0.0):
    obj = dict(obj)
    obj["subject_definitions"] = renumbering_dedupe(
        obj.get("subject_definitions") or "")
    return renumbering_normalize("\n\n".join(
        "%s:\n%s" % (k, obj.get(k) or "N/A") for k in nodes_prompt.SECTIONS))


_saved = (engine.render_full_ref, engine.normalize_labels, engine.dedupe_subjects)
engine.render_full_ref = renumbering_render
engine.normalize_labels = renumbering_normalize
engine.dedupe_subjects = renumbering_dedupe
IP["plan_calls"], IP["seg_calls"] = [], []
tl8, _ = run_idea(idea_project("idea_numbers"))
engine.render_full_ref, engine.normalize_labels, engine.dedupe_subjects = _saved

canon8 = nodes_prompt.defining_lines(tl8["context"]["subject_definitions"])
wrong = []
for s in tl8["segments"]:
    p = s["prompt"]
    if "Staged in the setting of <Picture 1>" not in p["detailed_description"] \
            and "<Picture 1>" not in p["detailed_description"]:
        wrong.append("%s lost the stage picture" % s["id"])
    if "<Picture 2>, a wide" in p["detailed_description"]:
        wrong.append("%s put the sheet back in the frame" % s["id"])
    for n, line in nodes_prompt.defining_lines(p["subject_definitions"]).items():
        if line != canon8.get(n):
            wrong.append("%s: <Subject %d> is defined as %r" % (s["id"], n, line[:50]))
ok("every prompt cites the stage as <Picture 1> and the sheet as <Picture 2>, "
   "and every subject keeps its number", not wrong, "; ".join(wrong[:4]))

seg_subset = {"subject_definitions": canon8[4] + "\n" + canon8[2],
              "summary": "[reference generation] x",
              "retention_analysis": "<Subject 2>: fully_preserved.",
              "detailed_description": "[Shot 1] <Subject 2> and <Subject 4> play.",
              "overall_soundscape": "x", "non_diegetic_music": "y"}
engine.render_full_ref = renumbering_render
engine.normalize_labels = renumbering_normalize
kept = nodes_prompt.render_keeping_labels(seg_subset, 8.0)
engine.render_full_ref, engine.normalize_labels, engine.dedupe_subjects = _saved
check("a segment defining only subjects 4 and 2 still defines 4 and 2",
      sorted(nodes_prompt.defining_lines(kept["subject_definitions"])), [2, 4])
check("and its description still cites 2 and 4",
      re.findall(r"<Subject \d>", kept["detailed_description"]),
      ["<Subject 2>", "<Subject 4>"])

# --------------------------------------------------------------------------
print("")
print("H3 Segment Prompter - replies shaped the way the Gemini API shapes them")
# The user's "My ad_new" through Gemini. Told only "reply in JSON", it
# returned lists for definitions and retention (stored as Python syntax),
# named the plan's keys its own way (so the plan failed and every segment
# was written blind), restated the style prefix above [Shot 1], and each
# segment invented its own script: three of nine said "Finally".
AD_IDEA = ("A 50-second talk to camera. <Picture 1> man at his desk <Picture 2> "
           "swivels to the lens and presents three membership tiers, "
           "<Picture 3>, <Picture 4>, <Picture 5>.")
AD_CAST = {
    "members": [{"tag": "<Picture %d>" % n, "kind": "Picture", "slot": n,
                 "number": n, "key": k, "role": r, "note": "",
                 "file": "%s.png" % k}
                for n, k, r in ((1, "man", "character"), (2, "desk", "environment"),
                                (3, "curios", "product"), (4, "builder", "product"),
                                (5, "creator", "product"))]
    + [{"tag": "<Audio 1>", "kind": "Audio", "slot": 0, "number": 1,
        "key": "voice", "role": "audio", "note": "", "file": ""}],
    "size": 5, "has_audio": True, "audio_tag": "<Audio 1>",
    "counts": {"Subject": 0, "Picture": 5, "Video": 0, "Audio": 1},
}
SCRIPT = ["Hi, I'm Ashish, and this is Prayog.",
          "Membership has three tiers.",
          "Curios is for people who love to explore.",
          "Builder is for people who actually build.",
          "Creator is for people ready to share their work.",
          "Every tier gets every free workflow.",
          "Builders get early access to videos.",
          "Creators get my full archive.",
          "Pick yours at the link below."]
G = {"seg": 0}


def gemini_generate(cfg, system, user, schema, required_keys=(), min_words=0,
                    images=None):
    if system == nodes_prompt.PLAN_SYSTEM:
        return {   # its own key names, lists where strings were asked for
            "subjects": [{"subject": "Subject 1", "role": "presenter",
                          "picture": "<Picture 1>",
                          "appearance": ["glasses", "mustache", "cream shirt"]}],
            "beats": [{"segment": n + 1,
                       "description": "The presenter, tier %d." % (n + 1),
                       "on_screen": ["<Subject 1>"], "dialogue": SCRIPT[n]}
                      for n in range(9)],
            "performance": "speaks", "speaker": "<Subject 1>",
        }, "stub"
    G["seg"] += 1
    n = G["seg"]
    return {
        "subject_definitions": ["<Subject 1> is the presenter from <Picture 1>.",
                                "<Picture 2> is the desk."],
        "summary": "[reference generation] Segment %d of the talk." % n,
        "retention_analysis": ["<Subject 1> (appears in [Shot 1]): "
                               "fully_preserved - identity.",
                               "<Picture 2> (appears in [Shot 1]): "
                               "fully_preserved - the desk."],
        "detailed_description": (
            "Ghibli studio style, illustration. [Shot 1] Ghibli studio style, "
            "illustration, <Subject 1> sits at <Picture 2> and says, "
            "<d>\"Finally, our top tier, call %d.\"</d> He smiles. He adds, "
            "<d>\"And one more thing, call %d.\"</d> %s"
            % (n, n, " ".join("Detail %d.%d under %s light." % (
                n, k, ["warm", "soft", "golden", "cool"][(n + k) % 4])
                for k in range(12)))),
        "overall_soundscape": "Room tone.",
        "non_diegetic_music": ["none"],
    }, "stub"


# The idea quotes the script, so the plan lays it out and each segment must
# speak its own line.
SCRIPTED_IDEA = AD_IDEA + " He says: " + " ".join('"%s"' % l for l in SCRIPT)
engine.generate = gemini_generate
tlg, repg = nodes_prompt.H3PlannerSegmentPrompter().write(
    idea_project("gemini_shape"), "", 50.0, 6.0, 1, "cinematic ad",
    "performed on camera", "Google Gemini", "", "", 0.25, False, 1,
    cast=AD_CAST, idea=SCRIPTED_IDEA,
    style_prefix_override="Ghibli studio style, illustration")

# The same ad with no script in the idea: the voice track holds every word,
# so the plan writes no lines and none the model invents may stay. qwen3-vl
# filled this gap with lines of its own, prices included.
G["seg"] = 0
tlv, repv = nodes_prompt.H3PlannerSegmentPrompter().write(
    idea_project("gemini_voice"), "", 50.0, 6.0, 1, "cinematic ad",
    "performed on camera", "Google Gemini", "", "", 0.25, False, 1,
    cast=AD_CAST, idea=AD_IDEA,
    style_prefix_override="Ghibli studio style, illustration")
engine.generate = idea_generate
vp = tlv["context"]["plan"]["plan"]
check("with a voice track and no script in the idea, the plan writes no lines",
      [b["line"] for b in vp["beats"]], [""] * 9)
check("and says where the words come from", vp.get("script"), "audio")
ok("no segment keeps a line the model made up",
   all("<d>" not in s["prompt"]["detailed_description"]
       and "Finally" not in s["prompt"]["detailed_description"]
       for s in tlv["segments"]),
   tlv["segments"][0]["prompt"]["detailed_description"][:300])
ok("the presenter still speaks, to the recording",
   all("mouth matching the recording" in s["prompt"]["detailed_description"]
       for s in tlv["segments"]))
ok("and the report says the made-up lines were removed",
   "made up removed: the voice track holds the words" in repv)
check("the prefix appears once even when repeated inside [Shot 1]",
      nodes_prompt.H3PlannerSegmentPrompter._force_prefix(
          "[Shot 1] Ghibli studio style, illustration, , Ghibli studio style, "
          "illustration. The scene opens.", "Ghibli studio style, illustration"),
      "[Shot 1] Ghibli studio style, illustration, The scene opens.")
check("and when a timestamp on [Shot 1] hides the model's own copy",
      nodes_prompt.H3PlannerSegmentPrompter._force_prefix(
          "[Shot 1] At 00:00.000, Ghibli studio style, illustration, a wide. "
          "[Shot 2] At 00:03.000, close.", "Ghibli studio style, illustration"),
      "[Shot 1] Ghibli studio style, illustration, a wide. [Shot 2] At "
      "00:03.000, close.")

# qwen3-vl on the same advert, as it actually came back: the room picture
# made "<Subject 2> desk", no performer tag for a "presenter", every summary
# "[reference generation]" alone and no description naming <Audio 1>. H3 then
# made up its own speech over the presenter.
Q = {"seg": 0}


def qwen_generate(cfg, system, user, schema, required_keys=(), min_words=0,
                  images=None):
    if system == nodes_prompt.PLAN_SYSTEM:
        return {
            "cast": [{"tag": "<Subject 1>", "who": "presenter",
                      "from": "<Picture 1>", "looks": "man with glasses"},
                     {"tag": "<Subject 2>", "who": "desk", "from": "<Picture 2>",
                      "looks": "computer desk with two monitors"},
                     {"tag": "<Subject 3>", "who": "product",
                      "from": "<Picture 3>", "looks": "stack of books"}],
            "segments": [{"index": n + 1, "action": "He presents tier %d." % n,
                          "featured": ["<Subject 1>", "<Subject 2>"]
                          + (["<Subject 3>"] if n % 2 else []),
                          "vocals": "", "line": ""} for n in range(9)],
            "performance": "speaks", "performer": "",
        }, "stub"
    Q["seg"] += 1
    n = Q["seg"]
    # One segment already names the voice track, so it must not be doubled.
    voice = " His mouth moves with <Audio 1>." if n == 2 else ""
    return {
        "subject_definitions": "<Subject 1> is presenter, from <Picture 1>.",
        "summary": "[reference generation] Segment %d of the announcement." % n,
        "retention_analysis": "<Subject 1> (appears in [Shot 1]): "
                              "fully_preserved - identity.",
        "detailed_description": (
            "The target video is in a warm 2D style. [Shot 1] <Subject 1> sits "
            "calmly and speaks about tier %d, eyes on the lens.%s %s"
            % (n, voice, " ".join("Detail %d.%d in %s light." % (
                n, k, ["warm", "soft", "golden"][(n + k) % 3])
                for k in range(10)))),
        "overall_soundscape": "Room tone.",
        "non_diegetic_music": "none",
    }, "stub"


engine.generate = qwen_generate
tlq, repq = nodes_prompt.H3PlannerSegmentPrompter().write(
    idea_project("qwen_myad"), "", 50.0, 6.0, 1, "cinematic ad",
    "performed on camera", "Ollama (Local)", "http://x", "qwen3-vl:8b", 0.25,
    False, 1, cast=AD_CAST, idea=AD_IDEA)
engine.generate = idea_generate
qp = tlq["context"]["plan"]["plan"]
check("the room picture is not made a subject: it stays <Picture 2>",
      [r["picture"] for r in qp["cast"]], [1, 3])
ok("and the report says why",
   "the frame picture: it stays <Picture 2>" in repq, repq[repq.find("plan "):][:500])
ok("the shared cast wording has no desk subject",
   "<Subject 2>" not in tlq["context"]["subject_definitions"],
   tlq["context"]["subject_definitions"])
check("a presenter with no performer tag is still the one who speaks",
      qp["performer"], 1)
ok("every summary marks the voice track as reused",
   all(s["prompt"]["summary"].startswith("[reference generation + audio reuse]")
       for s in tlq["segments"]),
   str([s["prompt"]["summary"][:45] for s in tlq["segments"]][:3]))
ok("every description says whose words the voice track holds",
   all("<Subject 1> speaks the words of <Audio 1>" in s["prompt"]["detailed_description"]
       or "<Audio 1>" in s["prompt"]["detailed_description"]
       for s in tlq["segments"]),
   tlq["segments"][0]["prompt"]["detailed_description"][-200:])
check("a description that already names the voice track is not given it twice",
      tlq["segments"][1]["prompt"]["detailed_description"].count("<Audio 1>"), 1)
ok("the soundscape names the presenter, not 'the subject on screen'",
   all("<Subject 1>" in s["prompt"]["overall_soundscape"] for s in tlq["segments"]),
   tlq["segments"][0]["prompt"]["overall_soundscape"])
check("a valid task type still gets the audio type the cast needs",
      nodes_prompt.fix_summary_type("[reference generation] x", AD_CAST,
                                    "performed on camera"),
      "[reference generation + audio reuse] x")
check("a video type with no video goes, the audio type stays",
      nodes_prompt.fix_summary_type("[video continuation + audio reuse] x",
                                    AD_CAST, "performed on camera"),
      "[reference generation + audio reuse] x")
check("and no audio type is claimed without an audio asset",
      nodes_prompt.fix_summary_type(
          "[reference generation + audio reuse] x",
          {"members": [m for m in AD_CAST["members"] if m["kind"] != "Audio"]},
          "performed on camera"),
      "[reference generation] x")

# What the real qwen3-vl run on this advert still got wrong, in its own words.
CANON3 = ("<Subject 1> is presenter, from <Picture 1>: man.\n"
          "<Subject 3> is card, from <Picture 3>: $1 card.\n"
          "<Subject 4> is card, from <Picture 4>: $6 card.")
role_bound, _n = nodes_prompt.bind_role_mentions(
    {"detailed_description": "[Shot 1] The presenter stands facing the camera, "
                             "mouth moving to match <Audio 1>. The presenter "
                             "smiles. To his right, the card floats.",
     "summary": "The presenter speaks about the first tier."}, CANON3)
ok("a segment written as 'the presenter' still cites <Subject 1>",
   role_bound["detailed_description"].startswith("[Shot 1] <Subject 1> stands"),
   role_bound["detailed_description"])
ok("once, and a role three subjects share is left as words",
   role_bound["detailed_description"].count("<Subject") == 1
   and "the card floats" in role_bound["detailed_description"])
quoted, _q = nodes_prompt.drop_spoken_lines(
    {"summary": "x", "detailed_description":
     '[Shot 1] <Subject 1> (S1) speaks calmly: "This is for curious minds..." '
     'and smiles. <Subject 1> (S1) nods.'})
ok("a made-up line in plain quotes goes, like one in <d>",
   "curious minds" not in quoted["detailed_description"]
   and "speaks calmly, matching the recording" in quoted["detailed_description"],
   quoted["detailed_description"])
# The three ways the real run still slipped a made-up line in, word for word.
for _said in ('He speaks softly, mouth moving naturally with each word: '
              '"Welcome to our community..." The camera holds.',
              'The camera frames him as he delivers the line: "Welcome to our '
              'community..." Light falls.',
              'He turns while speaking, his mouth moving precisely with the '
              'words: "This tier is for people who actually build, not just '
              'watch." The card glows.'):
    _out = nodes_prompt.drop_spoken_lines(
        {"summary": "x", "detailed_description": _said})[0]["detailed_description"]
    ok("no made-up line survives: %s" % _said[:45],
       '"' not in _out and "matching the recording." in _out, _out)
check("a quote that is on-screen text is kept",
      nodes_prompt.drop_spoken_lines(
          {"summary": "x", "detailed_description":
           'The card reads "CURIOS/JIGYASU" in black letters.'})[0]
      ["detailed_description"],
      'The card reads "CURIOS/JIGYASU" in black letters.')
ok("and no speaker ID is left on words the track holds",
   "(S1)" not in quoted["detailed_description"], quoted["detailed_description"])
check("a second task label cuts off the second summary",
      nodes_prompt.fix_summary_type(
          "[reference generation + audio reuse] Three tiers using floating "
          "cards, and. [video continuation] The presenter continues speaking.",
          AD_CAST, "performed on camera"),
      "[reference generation + audio reuse] Three tiers using floating cards.")
for _stamp in ("At 0.000,", "At 00:00.000,", "0.000"):
    check("the prefix does not land inside '[Shot 1] %s'" % _stamp,
          nodes_prompt.H3PlannerSegmentPrompter._force_prefix(
              "[Shot 1] %s <Subject 1> turns." % _stamp,
              "Ghibli studio style, illustration"),
          "[Shot 1] Ghibli studio style, illustration, <Subject 1> turns.")
check("a number that is not a timestamp stays",
      nodes_prompt.H3PlannerSegmentPrompter._force_prefix(
          "[Shot 1] 3 cards float.", "Ghibli studio style, illustration"),
      "[Shot 1] Ghibli studio style, illustration, 3 cards float.")
check("one retention line per voice track",
      nodes_prompt.one_line_per_audio(
          "<Subject 1> (appears in [Shot 1]): fully_preserved - mouth matching "
          "<Audio 1> words. <Audio 1>: fully_copy, all shots. <Audio 1> (entire "
          "duration): fully_copy - copied verbatim."),
      "<Subject 1> (appears in [Shot 1]): fully_preserved - mouth matching "
      "<Audio 1> words. <Audio 1>: fully_copy, all shots.")

gp = tlg["context"].get("plan", {}).get("plan", {})
ok("the plan is read even with Gemini's own key names",
   len(gp.get("cast") or []) == 1 and all(gp.get("beats") or [None]),
   repg[repg.find("plan "):][:300])
check("every segment has its line from the script, in order",
      [b["line"] for b in gp.get("beats") or []], SCRIPT)
ok("the plan's speaker is the presenter", gp.get("performer") == 1)
problems = []
for i, s in enumerate(tlg["segments"]):
    p = s["prompt"]
    flat = json.dumps(p)
    if "['" in flat or "[\\\"" in flat:
        problems.append("%s: a list stored as text" % s["id"])
    if p["detailed_description"].count("Ghibli studio style, illustration") != 1:
        problems.append("%s: prefix count %d" % (
            s["id"], p["detailed_description"].count("Ghibli studio style")))
    said = re.findall(r"<d>(.*?)</d>", p["detailed_description"])
    if len(said) != 1 or SCRIPT[i] not in said[0]:
        problems.append("%s: spoke %r" % (s["id"], said))
    if not p["subject_definitions"].startswith(
            "<Subject 1> is presenter, from <Picture 1>: glasses, mustache, "
            "cream shirt."):
        problems.append("%s: definitions %r" % (s["id"], p["subject_definitions"][:60]))
ok("no list reaches a prompt, the prefix appears once, and each segment "
   "speaks exactly its planned line", not problems, "; ".join(problems[:4]))
ok("nobody says 'Finally' out of turn",
   not any("Finally" in s["prompt"]["detailed_description"]
           for s in tlg["segments"]))
ok("the model was told the reply format", "REPLY FORMAT" in nodes_prompt.SEGMENT_SYSTEM
   and "REPLY FORMAT" in nodes_prompt.PLAN_SYSTEM)
ok("and the report says the line was put in",
   "the planned line was put in" in repg)
check("a list reply becomes lines, not Python",
      nodes_prompt.as_text(["a", ["b", "c"], {"<Subject 1>": "the man"}], "\n"),
      "a\nb\nc\n<Subject 1> the man")

# --------------------------------------------------------------------------
print("")
print("a busy or rate-limited cloud API is waited for, not given up on")
# The user's Gemini key is on the free tier: 20 requests, then 429 "retry in
# 47s", and the model also answered 503 "high demand". The provider gave up
# at once: the plan failed and four of nine segments came back empty.
BUSY_503 = ('Google Gemini HTTP 503: {"error": {"code": 503, "message": "This '
            'model is currently experiencing high demand.", "status": '
            '"UNAVAILABLE"}}')
BUSY_429 = ('Google Gemini HTTP 429 (rate limited or out of quota): {"error": '
            '{"code": 429, "message": "You exceeded your current quota. '
            'Please retry in 47.56s.", "status": "RESOURCE_EXHAUSTED", '
            '"details": [{"quotaId": "GenerateRequestsPerMinutePerProject"}]}}')
DAILY_429 = ('Google Gemini HTTP 429: {"error": {"code": 429, "message": "Quota '
             'exceeded.", "status": "RESOURCE_EXHAUSTED", "details": '
             '[{"quotaId": "GenerateRequestsPerDayPerProjectPerModel-FreeTier"}]}}')


class FlakyProvider:
    def __init__(self, errors):
        self.errors, self.calls = list(errors), 0

    def _generate_with_provider(self, *args, **kwargs):
        self.calls += 1
        if self.errors:
            raise RuntimeError(self.errors.pop(0))
        return {"summary": "ok"}, "stub"


_real_require = engine.require
waits = []
try:
    flaky = FlakyProvider([BUSY_503, BUSY_429])
    engine.require = lambda: flaky
    got, _ = _real_generate(None, "s", "u", {}, sleep=waits.append)
    check("a 503 and a 429 are waited out, and the third try answers",
          (got, flaky.calls), ({"summary": "ok"}, 3))
    check("the 429's own 'retry in 47.56s' decides the wait",
          [round(w) for w in waits], [15, 49])

    flaky, waits[:] = FlakyProvider([DAILY_429, BUSY_503]), []
    engine.require = lambda: flaky
    try:
        _real_generate(None, "s", "u", {}, sleep=waits.append)
        ok("a used-up daily quota stops at once", False)
    except RuntimeError as ex:
        ok("a used-up daily quota stops at once, with no waiting",
           not waits and flaky.calls == 1 and "daily quota" in str(ex), str(ex))
        ok("and says what to do, in one line, without the JSON",
           "{" not in str(ex) and "Ollama" in str(ex), str(ex))

    flaky, waits[:] = FlakyProvider([BUSY_503] * 9), []
    engine.require = lambda: flaky
    try:
        _real_generate(None, "s", "u", {}, sleep=waits.append)
        ok("a provider busy every time gives up in the end", False)
    except RuntimeError as ex:
        ok("a provider busy every time gives up after four tries, saying so",
           flaky.calls == 4 and "still busy after 4 tries" in str(ex), str(ex))

    flaky = FlakyProvider(["Google Gemini HTTP 400: bad request"])
    engine.require = lambda: flaky
    try:
        _real_generate(None, "s", "u", {}, sleep=waits.append)
    except RuntimeError as ex:
        ok("any other error is not retried", flaky.calls == 1, str(ex))
finally:
    engine.require = _real_require

print("")
print("H3 Story Planner - every dialogue mode does what it says")
from h3_planner import story_modes  # noqa: E402

# The real board: a person, the room they are in (FRAME), a card, a voice.
SM_CAST = {
    "members": [{"tag": "<Picture %d>" % n, "kind": "Picture", "slot": n,
                 "number": n, "key": k, "role": r, "note": "",
                 "file": "%s.png" % k}
                for n, k, r in ((1, "man", "character"),
                                (2, "room", "environment"),
                                (3, "card", "product"))]
    + [{"tag": "<Audio 1>", "kind": "Audio", "slot": 0, "number": 1,
        "key": "voice", "role": "audio", "note": "", "file": ""}],
    "size": 3, "has_audio": True, "audio_tag": "<Audio 1>",
    "counts": {"Subject": 0, "Picture": 3, "Video": 0, "Audio": 1},
}
SM = {"director": [], "writer": [], "user": []}


def sm_generate(cfg, system, user, schema, required_keys=(), min_words=0,
                images=None):
    """A director and a writer that misbehave the way real models did."""
    if "You are the director" in system:
        SM["director"].append(system)
        SM["user"].append(user)
        return ({
            "style_prefix": "Warm 2D illustration",
            "world": "A home studio in the morning.",
            # the room made a cast member: qwen3-vl's "<Subject 2> desk"
            "subject_definitions": ("<Subject 1> is the presenter, from "
                                    "<Picture 1>: glasses, mustache.\n"
                                    "<Subject 2> is the desk, from <Picture 2>: "
                                    "two monitors.\n<Subject 3> is the card, "
                                    "from <Picture 3>: yellow, $1."),
            "segments": [{"seconds": 5.0, "scene": 1,
                          "action": "<Subject 1> at <Subject 2> turns %d" % i,
                          "opens_from": "", "ends_with": "state %d" % i,
                          # lines written whatever the mode asked
                          "dialogue": ["Hi, I'm Ashish.", "Three tiers today.",
                                       "Pick yours below."][i],
                          "speaker": "<Subject 1>"} for i in range(3)],
            "performer": "",
            "voices": [{"subject": "<Subject 1>",
                        "voice": "a warm male voice, mid-30s, Indian English"}],
        }, "stub")
    SM["writer"].append(system)
    count = user.count("--- SEGMENT ")
    out = []
    for i in range(count):
        out.append({
            "subject_definitions": "<Subject 1> is a man.",
            "summary": "[reference generation] part %d" % i,
            "retention_analysis": "<Subject 1>: fully_preserved - id.",
            "detailed_description": (
                '[Shot 1] <Subject 1> (S1) sits at the desk and says, '
                '<d>[English] Something I made up %d.</d> He smiles and '
                'speaks calmly: "Another invented line." The camera holds '
                'on <Subject 3>, which reads "CURIOS $1".' % i),
            "overall_soundscape": "Upbeat music and chatter.",
            "non_diegetic_music": "A generated synth score.",
        })
    return {"segments": out}, "stub"


def sm_run(mode, fmt="cinematic ad", style="", cast=SM_CAST, name=None,
           idea="A presenter at his desk introduces a membership card."):
    SM["director"][:], SM["writer"][:], SM["user"][:] = [], [], []
    engine.generate = sm_generate
    try:
        return nodes_story.H3PlannerStoryPlanner().plan(
            project(name or "sm_" + re.sub(r"[^a-z]+", "_", mode.lower())[:24]),
            idea, 15.0, 5.0, 5.2, fmt, mode, cast=cast,
            style_direction=style, reuse_existing=False)
    finally:
        engine.generate = fake_generate


def texts(tl, key="detailed_description"):
    return [s["prompt"][key] for s in tl["segments"]]


def said(tl):
    return sum(t.count("<d>") for t in texts(tl))


# picture only: nothing spoken survives, however much the models wrote
tl, _, rep = sm_run(story_modes.NONE)
check("picture only: no <d> line survives", said(tl), 0)
ok("and no invented quote either",
   not any("Another invented line" in t for t in texts(tl)), texts(tl)[0])
ok("on-screen text in quotes is kept", all('"CURIOS $1"' in t for t in texts(tl)),
   texts(tl)[0])
ok("no speaker ID is left", not any("(S1)" in t for t in texts(tl)))
ok("no line stays on the segments", not any(s["dialogue"] for s in tl["segments"]))
ok("the unused recording is left out and named",
   not any("<Audio 1>" in json.dumps(s["prompt"]) for s in tl["segments"])
   and "connected audio is NOT used" in rep, rep[:400])

# characters speak, H3 generates the voices
tl, _, rep = sm_run(story_modes.NATIVE)
check("native: every planned line is spoken", said(tl) >= 3, True)
ok("with the planned words, not the writer's own",
   "Hi, I'm Ashish." in texts(tl)[0] or "Hi, I" in texts(tl)[0], texts(tl)[0])
voice = "a warm male voice, mid-30s, Indian English"
ok("the voice is described identically in every segment",
   all(voice in s for s in texts(tl, "overall_soundscape")),
   texts(tl, "overall_soundscape")[0])
ok("no score is generated clip by clip",
   all(t.startswith("N/A") for t in texts(tl, "non_diegetic_music")))
ok("the summary claims no audio task",
   all(t.startswith("[reference generation]") for t in texts(tl, "summary")),
   texts(tl, "summary")[0][:60])
ok("the writer is told the voices", voice in SM["writer"][0])

# an off-camera narrator
tl, _, rep = sm_run(story_modes.NARRATOR)
ok("narrator: lines are the narrator's, off camera",
   all("The narrator, off camera, (S1)" in t or "narrator" in t.lower()
       for t in texts(tl)), texts(tl)[0][:300])
check("every segment's speaker is the narrator",
      {s["speaker"] for s in tl["segments"]}, {"narrator"})

# the script in the voice of the audio ref
tl, _, rep = sm_run(story_modes.CLONE)
ok("voice clone: the summary says audio reference",
   all("audio reference" in t for t in texts(tl, "summary")))
ok("and the recording is a timbre, not the soundtrack",
   all("<Audio 1>: reference" in t for t in texts(tl, "retention_analysis")),
   texts(tl, "retention_analysis")[0])

# a recording lip-synced on camera
tl, _, rep = sm_run(story_modes.LIPSYNC)
check("lip-sync: no written line survives", said(tl), 0)
ok("no invented quote", not any("Another invented line" in t for t in texts(tl)))
ok("the presenter is found as the performer",
   {s["speaker"] for s in tl["segments"]} == {"<Subject 1>"},
   str([s["speaker"] for s in tl["segments"]]))
ok("every description ties his mouth to the recording",
   all("<Audio 1>" in t for t in texts(tl)), texts(tl)[0][-200:])
ok("the summary says audio reuse",
   all("audio reuse" in t for t in texts(tl, "summary")))
ok("the soundscape names him", all("<Subject 1>" in t
                                   for t in texts(tl, "overall_soundscape")))
ok("the director was told to write no dialogue",
   "Write NO dialogue" in SM["director"][0])

# a recording as voice-over, and as a music bed
for _mode in (story_modes.VOICEOVER, story_modes.MUSIC):
    tl, _, rep = sm_run(_mode)
    ok("%s: nothing written survives" % _mode, said(tl) == 0
       and not any("Another invented line" in t for t in texts(tl)))
    ok("%s: nobody lip-syncs it" % _mode,
       not any("mouth matching" in t for t in texts(tl)), texts(tl)[0])
    ok("%s: the recording is the soundtrack" % _mode,
       all("<Audio 1>" in t for t in texts(tl, "overall_soundscape")))

# a recording mode with no recording stops, naming the fix
_no_audio = dict(SM_CAST, members=[m for m in SM_CAST["members"]
                                   if m["kind"] != "Audio"])
try:
    sm_run(story_modes.LIPSYNC, cast=_no_audio, name="sm_no_audio")
    ok("a recording mode without audio refuses", False)
except ValueError as _ex:
    ok("a recording mode without audio refuses, naming the fix",
       "needs an audio reference" in str(_ex), str(_ex))

# the frame picture is the place, never a cast member
tl, sheet_f, rep = sm_run(story_modes.NATIVE, name="sm_frame")
ok("the room is not a subject",
   "<Subject 2>" not in tl["context"]["subject_definitions"],
   tl["context"]["subject_definitions"])
ok("beats that cited it now cite the picture",
   "<Subject 2>" not in sheet_f and sheet_f.count("<Picture 2>") >= 3, sheet_f)
ok("every description is staged in it",
   all("<Picture 2>" in t for t in texts(tl)), texts(tl)[0][:200])
ok("the report says so", "is the FRAME picture" in rep)
ok("the card keeps its number", "<Subject 3>" in tl["context"]["subject_definitions"])

# format and style change what both calls are told
tl, _, rep = sm_run(story_modes.NATIVE, fmt="UGC - creator talking to camera",
                    style="Shot in Mumbai, humid morning light.", name="sm_ugc")
_ugc = story_modes.FORMATS["UGC - creator talking to camera"]
ok("UGC: the director gets the UGC rules", _ugc.director in SM["director"][0])
ok("UGC: the writer gets the phone-camera style", _ugc.writer in SM["writer"][0])
ok("the style direction reaches both",
   "humid morning light" in SM["director"][0]
   and "humid morning light" in SM["writer"][0])
ok("UGC is not given the commercial's silent middle",
   "At least one segment in the middle says nothing" not in SM["user"][0])
tl, _, rep = sm_run(story_modes.NATIVE, fmt="cinematic ad", name="sm_ad")
ok("a cinematic ad is", "At least one segment in the middle says nothing"
   in SM["user"][0])
try:
    sm_run(story_modes.NATIVE, fmt=story_modes.CUSTOM, name="sm_custom")
    ok("custom with no style refuses", False)
except ValueError as _ex:
    ok("custom with no style direction refuses", "style_direction" in str(_ex))

# lines the brief quotes must be spoken
tl, _, rep = sm_run(story_modes.NATIVE, name="sm_quotes",
                    idea='He says "Welcome to the Prayog membership family" '
                         'and shows the card.')
ok("a quoted line no segment speaks is a failure in the report",
   "quotes 1 line(s) that no segment speaks" in rep, rep[-400:])

print("")
print("H3 Story Planner - what the real qwen3-vl run got wrong, repaired")
check("'At 0:03 000' is read as a timestamp",
      nodes_story.normalize_stamps("[Shot 2] At 0:03 000 he turns."),
      "[Shot 2] At 00:03.000, he turns.")
check("and 'At 0:08' too", nodes_story.normalize_stamps("[Shot 3] At 0:08 close."),
      "[Shot 3] At 00:08.000, close.")
_wf = nodes_story.world_fields(
    "Location: home office, green curtains. Time of day: late morning. "
    "Lighting: soft window light.")
check("a world written as one paragraph is split into its fields",
      (_wf.get("location"), _wf.get("time of day"), _wf.get("lighting")),
      ("home office, green curtains", "late morning", "soft window light"))
ok("the writer is asked for the description only",
   "YOU WRITE ONE SECTION: detailed_description" in nodes_story.PROSE_SYSTEM)

LONG = ("First up is Curios, just one dollar a month for people who love "
        "exploring ideas and workflows and learning new things every week.")
RP = {"calls": []}


def long_generate(cfg, system, user, schema, required_keys=(), min_words=0,
                  images=None):
    if system.startswith("You edit video scripts"):
        RP["calls"].append(user)
        return ({"lines": [
            {"id": "seg_01", "line": "Curios: one dollar, for the curious."},
            # still too long: must be refused, not taken on trust
            {"id": "seg_02", "line": LONG}],
            "voices": [{"subject": "<Subject 1>",
                        "voice": "an upbeat male voice, early 30s, Indian English"}]},
            "stub")
    obj, tag = sm_generate(cfg, system, user, schema, required_keys, min_words,
                           images)
    if "You are the director" in system:
        obj = dict(obj, voices=[])
        for _seg in obj["segments"][:2]:
            _seg["dialogue"] = LONG
    return obj, tag


SM["director"][:], SM["writer"][:] = [], []
engine.generate = long_generate
try:
    rtl, _, rrep = nodes_story.H3PlannerStoryPlanner().plan(
        project("sm_repair"), "A presenter introduces a card.", 15.0, 5.0, 5.2,
        "UGC - creator talking to camera", story_modes.NATIVE, cast=SM_CAST,
        reuse_existing=False)
finally:
    engine.generate = fake_generate
check("a line too long goes back for repair, and once more, stricter, when the "
      "reply is still too long", len(RP["calls"]), 2)
ok("the second try names only the line still too long, and says so",
   "seg_02 (limit" in RP["calls"][1] and "seg_01 (limit" not in RP["calls"][1]
   and "STILL TOO LONG" in RP["calls"][1], RP["calls"][1][:300])
ok("the call lists the long lines with their word limits",
   "seg_01 (limit 12 words" in RP["calls"][0], RP["calls"][0][:300])
check("a repaired line that fits is used",
      rtl["segments"][0]["dialogue"], "Curios: one dollar, for the curious.")
check("one still too long is refused and left as planned",
      rtl["segments"][1]["dialogue"], LONG)
ok("and the report still flags it",
   "seg_02: %d words" % len(LONG.split()) in rrep, rrep[rrep.find("NOTES"):][:500])
ok("the voice the director never gave is described",
   "an upbeat male voice, early 30s" in rtl["segments"][0]["prompt"]
   ["overall_soundscape"], rtl["segments"][0]["prompt"]["overall_soundscape"])

# The second real run: an ending that repeats its opening cut every later
# shot, the spoken line with them; and the cast was named only in words.
_same = "holding the card in his left hand, camera at eye level"
_body = ("[Shot 1] <Subject 1> sits %s, smiling. [Shot 2] He turns the card to "
         "the lens and taps the price. [Shot 3] He leans back, grinning." % _same)
check("an ending that only repeats the opening does not cut the shots",
      nodes_story.overran(_body, _same, opens_from=_same), 0)
ok("an ending that is really new still does",
   nodes_story.overran(_body, "leans back grinning, card lowered into his lap",
                       opens_from=_same) == 0
   or nodes_story.overran(
       "[Shot 1] he leans back grinning, card lowered into his lap. "
       "[Shot 2] he stands and leaves the room.",
       "leans back grinning, card lowered into his lap", opens_from=_same) == 1)
_names = nodes_story.cast_names(
    "<Subject 1> the creator from <Picture 1>, male.\n"
    "<Subject 4> the Studio card from <Picture 4>, yellow.\n"
    "<Subject 5> the Builder/Prayog card from <Picture 5>, yellow.")
check("the director's cast lines give each member a name",
      _names["<Subject 4>"], ["Studio card", ("Studio", False)])
check("'studio' in the style prefix is not the Studio card",
      nodes_story.bind_cast_names("Ghibli studio style, illustration.", _names,
                                  whole=True),
      "Ghibli studio style, illustration.")
check("a cut on the clip's last frame is respaced",
      nodes_story.clamp_stamps("[Shot 1] a. [Shot 2] At 00:05.875, b.", 5.875),
      "[Shot 1] a. [Shot 2] At 00:02.938, b.")
check("a beat naming the cast in words gets its tags",
      nodes_story.bind_cast_names(
          "Creator holding Studio card, flips to the Builder/Prayog tier.",
          _names, whole=True),
      "<Subject 1> holding <Subject 4>, flips to <Subject 5>.")
check("but a word inside a spoken line stays a word",
      nodes_story.bind_cast_names(
          "He holds the Studio card. <d>[English] Studio is for pros.</d>",
          _names),
      "He holds <Subject 4>. <d>[English] Studio is for pros.</d>")
check("a line in a shot that was cut is put back",
      story_modes.enforce_script({"detailed_description": "[Shot 1] He waves."},
                                 "Join now.", "<Subject 1> (S1)")[0]
      ["detailed_description"],
      "[Shot 1] He waves. <Subject 1> (S1) says, <d>[English] Join now.</d>")

# The fifth real run: a cast written as labelled lists, a card retained as if
# it had a face, and "as they say, <d>" leaving "as they say,." behind.
_joined = nodes_story.join_definition_lines(
    "<Subject 1> the creator from <Picture 1>.\nBuild: lean.\nFace: glasses.\n"
    "<Subject 4> the Studio tier card from <Picture 4>.\nLabel: \"STUDIO\".")
check("a cast written as a labelled list becomes one line per subject",
      _joined, "<Subject 1> the creator from <Picture 1>; lean; "
      "glasses.\n<Subject 4> the Studio tier card from <Picture 4>; label: "
      "\"STUDIO\".")
# ...and written as one paragraph, which is what the lip-sync run returned,
# checked through the same passes the planner runs after it.
_para = nodes_prompt.dedupe_definitions(nodes_story.join_definition_lines(
    "<Subject 1> the man from <Picture 1>. Build: medium. Face: glasses. "
    "<Subject 2> the desk from <Picture 2>. Build: wooden desk."))
check("a cast written as one paragraph also ends one line per subject",
      nodes_prompt.canonical_subjects(_para, {"Subject": {1}}),
      "<Subject 1> the man from <Picture 1>; medium; glasses.")
_ret = nodes_story.object_retention(
    {"retention_analysis": "<Subject 1> (appears in [Shot 1]): fully_preserved - "
     "identity, face, hair, build and clothing exactly as defined. <Subject 4> "
     "(appears in [Shot 1]): fully_preserved - identity, face, hair, build and "
     "clothing exactly as defined."}, nodes_story.cast_names(_joined))
ok("a card keeps its design, not a face",
   "<Subject 4> (appears in [Shot 1]): fully_preserved - design, shape, colours "
   "and printed text" in _ret["retention_analysis"]
   and "<Subject 1> (appears in [Shot 1]): fully_preserved - identity, face"
   in _ret["retention_analysis"], _ret["retention_analysis"])
check("'as they say, <d>' leaves nothing dangling",
      story_modes.enforce_script(
          {"detailed_description": "[Shot 1] He flips the card, mouth forming "
           "words as they say, <d>[English] made up.</d> Camera holds."},
          "Studio is for pros.", "<Subject 1> (S1)")[0]["detailed_description"],
      "[Shot 1] He flips the card, mouth forming words. <Subject 1> (S1) says, "
      "<d>[English] Studio is for pros.</d> Camera holds.")

# The lip-sync run: a chair swivelled round in under a second, and a clock
# time left in the prose.
check("a shot too short to read is respaced",
      nodes_story.clamp_stamps("[Shot 1] a. [Shot 2] At 00:00.980, b.", 5.167),
      "[Shot 1] a. [Shot 2] At 00:02.583, b.")
check("but not when the clip has no room for longer shots",
      nodes_story.clamp_stamps("[Shot 1] a. [Shot 2] At 00:01.000, b. [Shot 3] "
                               "At 00:02.000, c.", 3.0),
      "[Shot 1] a. [Shot 2] At 00:01.000, b. [Shot 3] At 00:02.000, c.")
ok("a desk is retained as an object",
   "design, shape" in nodes_story.object_retention(
       {"retention_analysis": "<Subject 2> (appears in [Shot 1]): "
        "fully_preserved - identity, face, hair, build and clothing exactly as "
        "defined."}, {"<Subject 2>": ["desk"]})["retention_analysis"])

engine.image_b64 = _real_image_b64

engine.generate = fake_generate
shutil.rmtree(WORK, ignore_errors=True)
print("\n%s" % ("FAILED: " + ", ".join(FAILED) if FAILED else "all checks passed"))
sys.exit(1 if FAILED else 0)
