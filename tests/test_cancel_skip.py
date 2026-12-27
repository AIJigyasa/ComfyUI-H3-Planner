"""Cancel, stuck clips and the skip switches."""
import contextvars, json, os, socket, sys, tempfile, threading, time, types
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
failed = 0


def ok(name, passed, detail=""):
    global failed
    failed += not passed
    print("  %s %s%s" % ("ok  " if passed else "FAIL", name,
                         "" if passed else "  " + str(detail)))


# A stand-in ComfyUI: a cancel flag, a running list, a current node.
class Cancelled(BaseException):
    pass


flag, running, said = [False], [], []
here = contextvars.ContextVar("here", default=None)


def throw():
    if flag[0]:
        flag[0] = False
        raise Cancelled()


mm = types.ModuleType("comfy.model_management")
mm.throw_exception_if_processing_interrupted = throw
comfy = types.ModuleType("comfy")
comfy.model_management = mm
utils = types.ModuleType("comfy_execution.utils")
utils.get_executing_context = here.get
graph = types.ModuleType("comfy_execution.graph")


class Blocker:
    def __init__(self, message):
        self.message = message


graph.ExecutionBlocker = Blocker
server = types.ModuleType("server")
server.PromptServer = types.SimpleNamespace(instance=types.SimpleNamespace(
    send_sync=lambda event, data: said.append(data["text"]),
    prompt_queue=types.SimpleNamespace(get_current_queue=lambda: (
        [(0, p, {}, {}, []) for p in running], []))))
sys.modules.update({"comfy": comfy, "comfy.model_management": mm,
                    "comfy_execution": types.ModuleType("comfy_execution"),
                    "comfy_execution.utils": utils,
                    "comfy_execution.graph": graph, "server": server})

from h3_planner import (engine, live, nodes_plan, nodes_run, nodes_story,
                        paths, store)

tmp = tempfile.mkdtemp()
paths.output_root = lambda *a, **k: tmp


def begin(prompt):
    running[:] = [prompt] if prompt else []
    here.set(types.SimpleNamespace(prompt_id=prompt, node_id="7")
             if prompt else None)


def press_cancel(after):
    threading.Timer(after, lambda: flag.__setitem__(0, True)).start()


def timed(fn):
    start, hit = time.monotonic(), None
    try:
        fn()
    except BaseException as ex:
        hit = ex
    return hit, time.monotonic() - start


print("\ncancel")
begin("p0")
calls = []


def silent_model(*a, **k):          # accepts the request and never answers
    calls.append(1)
    with urllib.request.urlopen(url, timeout=60) as r:
        return r.read()


listener = socket.socket()
listener.bind(("127.0.0.1", 0))
listener.listen(4)
url = "http://127.0.0.1:%d/" % listener.getsockname()[1]
hung_up = threading.Event()


def quiet_server():
    conn, _ = listener.accept()
    conn.recv(65536)
    try:
        while conn.recv(65536):
            pass
    except OSError:
        pass
    hung_up.set()


threading.Thread(target=quiet_server, daemon=True).start()
fake = types.SimpleNamespace(_generate_with_provider=silent_model)
engine.require = lambda: fake
cfg = types.SimpleNamespace(provider="Ollama (Local)")
press_cancel(0.6)
hit, spent = timed(lambda: engine.generate(cfg, "s", "u", {}))
ok("Cancel ends a model call that never answers, within a second or so",
   isinstance(hit, Cancelled) and spent < 2, (hit, spent))
ok("and the model's connection is closed, so Ollama frees the GPU",
   hung_up.wait(4))
ok("a cancelled call is not retried", len(calls) == 1, calls)
ok("the node says what it is waiting for",
   any("waiting for Ollama (Local)" in t for t in said), said)


def busy(*a, **k):
    calls.append(1)
    raise RuntimeError("Google Gemini HTTP 503: high demand")


fake._generate_with_provider = busy
calls.clear(); said.clear()
press_cancel(0.6)
hit, spent = timed(lambda: engine.generate(
    types.SimpleNamespace(provider="Google Gemini"), "s", "u", {}))
ok("Cancel ends the wait between tries of a busy Gemini",
   isinstance(hit, Cancelled) and spent < 2 and len(calls) == 1, (hit, spent))
ok("and the wait was visible: which try, and how long",
   any("Google Gemini is busy, try 2 of 4 in" in t for t in said), said)
fake._generate_with_provider = lambda *a, **k: ({"a": 1}, "")
ok("an answer still comes back",
   engine.generate(cfg, "s", "u", {}) == ({"a": 1}, ""))


def broken(*a, **k):
    raise ValueError("bad key")


fake._generate_with_provider = broken
hit, _ = timed(lambda: engine.generate(cfg, "s", "u", {}))
ok("a real error is still that error", isinstance(hit, ValueError), hit)

print("\nstuck clips")
begin(None)
P = nodes_plan.H3PlannerProject().build(
    "stuck", 24.0, "9:16", "draft", 0.3, 1.2, 32, 1, 17, 5, 5, "up", 10.0,
    6.0, 10)[0]
TL = P["timeline_path"]


def cards(*prompts):
    return json.dumps({"name": "stuck", "segments": [
        {"id": "seg_%02d" % (i + 1), "duration": 5, "prompt": p}
        for i, p in enumerate(prompts)]})


GRAPH = {"9": {"inputs": {"shot": ["7", 3]}}}


def queue(prompt, source="inline", change="merge", doc=None, **k):
    begin(prompt)
    r = nodes_plan.H3PlannerTimeline().build(
        P, source, doc or cards("a", "b", "c"), change, False, prompt=GRAPH,
        unique_id="7", **k)
    return r["result"] if isinstance(r, dict) else r


def held(r):
    return r[3]["segment_id"] if isinstance(r[3], dict) else None


def finish(seg_id):
    store.complete(TL, seg_id, "draft", {"file": seg_id + ".mp4"})


def states():
    return [(s["state"], bool(s["clips"])) for s in store.load(TL)["segments"]]


r = queue("p1")
d, _ = nodes_run.claim_shot(P, r[0], "next_pending", 1, 1, 0, False)
ok("two nodes claiming in one run hold the same clip, not two",
   held(r) == d["segment_id"] == "seg_01"
   and [s for s, _ in states()].count("running") == 1, states())
ok("a clip that is rendering is not taken away",
   store.load_live(TL)["segments"][0]["state"] == "running")
begin(None)                                  # cancelled: the run is gone
ok("the cards show a cancelled clip as pending at once",
   store.load_live(TL)["segments"][0]["state"] == "pending", states())
queue("p2"); begin(None)
ok("queueing right after a cancel renders that same clip again",
   held(queue("p3")) == "seg_01", states())
finish("seg_01")
d, _ = nodes_run.claim_shot(P, r[0], "next_pending", 1, 1, 0, False)
ok("a second claim after the save does not claim the next clip",
   d["segment_id"] == "seg_01" and states()[1][0] == "pending", states())
ok("the next run moves on", held(queue("p4")) == "seg_02")
t = store.load(TL)
t["segments"][1]["claimed_by"].update(session="before", pid=0)
store.save(TL, t)
ok("a clip held by a ComfyUI that was closed is freed too",
   store.load_live(TL)["segments"][1]["state"] == "pending", states())
queue("p5")
t = store.load(TL)
t["segments"][1]["claimed_by"]["session"] = "another window"
store.save(TL, t); begin(None)
ok("a clip held by another ComfyUI that is still open is left alone",
   store.load_live(TL)["segments"][1]["state"] == "running", states())
store.release(TL, "seg_02")

print("\nfinished clips")
ok("saved + replace keeps the finished clip and renders the next",
   held(queue("p6", "saved", "replace")) == "seg_02"
   and states()[0] == ("draft", True), states())
begin(None)
ok("replace with the same cards keeps it too",
   held(queue("p7", "inline", "replace")) == "seg_02"
   and states()[0] == ("draft", True), states())
begin(None)
r = queue("p8", "inline", "replace", cards("a", "NEW", "c"))
ok("replace with a new plan starts over, and names the clip it drops",
   held(r) == "seg_01" and "clips of seg_01 are no longer used" in r[1], r[1])
finish("seg_01")

print("\nskipping")
V = nodes_run.H3PlannerVaultWrite()
r = queue("p9", doc=cards("a", "NEW", "c"))
out = V.write(r[3], "frames", False, True, 24, save_clip=False)
ok("save_clip off: nothing stored, the clip is given back, images pass on",
   out["result"][2] == "frames" and states()[1] == ("pending", False)
   and "save_clip is off" in out["result"][0], states())
out = nodes_run.H3PlannerStitch().stitch(
    P, r[0], "chosen", True, "x", 0, False, join_clips=False)
ok("join_clips off: no video, and what follows is not run",
   isinstance(out["result"][4], Blocker) and "off" in out["result"][3], out)


def never(*a, **k):
    raise AssertionError("the model was called")


engine.generate = never
story = nodes_story.H3PlannerStoryPlanner()
base = ("", 15.0, 5.0, 7.0, "cinematic ad",
        "written - characters speak (H3 voices)")
begin(None)
engine.available = lambda: False      # no prompt pack, no key, no idea text
tl, sheet, note = story.plan(P, *base, planner="use saved plan")
ok("use saved plan: hands on the plan on disk with no AI call",
   [s["prompt"] for s in tl["segments"]] == ["a", "NEW", "c"]
   and "no AI call" in note, note)
begin("p10")
r = nodes_plan.H3PlannerTimeline().build(
    P, "inline", cards("a", "NEW", "c"), "merge", False, timeline=tl,
    prompt=GRAPH, unique_id="7")
r = r["result"] if isinstance(r, dict) else r
ok("and rendering goes on from the first unfinished clip",
   held(r) == "seg_02" and states()[0] == ("draft", True), states())
begin(None)
tl, _, note = story.plan(P, *base, planner="off")
ok("off: the Timeline uses the cards it has",
   tl is None and held(queue("p11", timeline=tl, doc=cards("a", "NEW", "c")))
   == "seg_02", note)
begin(None)
empty = nodes_plan.H3PlannerProject().build(
    "nothing yet", 24.0, "9:16", "draft", 0.3, 1.2, 32, 1, 17, 5, 5, "up",
    10.0, 6.0, 10)[0]
hit, _ = timed(lambda: story.plan(empty, *base, planner="use saved plan"))
ok("use saved plan without one says what to do",
   isinstance(hit, ValueError) and "'nothing yet' has no plan yet" in str(hit),
   hit)
for cls, last in ((nodes_story.H3PlannerStoryPlanner, "planner"),
                  (nodes_run.H3PlannerVaultWrite, "save_clip"),
                  (nodes_run.H3PlannerStitch, "join_clips")):
    ok("%s is last, so saved workflows keep their values" % last,
       list(cls.INPUT_TYPES()["optional"])[-1] == last)

print("\n%s" % ("%d FAILED" % failed if failed else "all passed"))
sys.exit(bool(failed))
