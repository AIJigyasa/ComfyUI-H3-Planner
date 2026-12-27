"""What ComfyUI is doing right now: cancel, live status, and who holds a clip.

ComfyUI only looks at the Cancel button between nodes. A planner blocks inside
one node for minutes, waiting on a model's reply, so Cancel did nothing until
the reply came, or until request_timeout (15 minutes by default) ran out.

Outside a queued run (tests, the Refine button) there is no run to cancel, and
everything here falls through to a plain call.
"""

import contextvars
import http.client
import os
import socket
import sys
import threading
import time
import uuid

SESSION = uuid.uuid4().hex      # this ComfyUI process, told apart from the last
POLL = 0.2

_step = {}


def context():
    """(prompt_id, node_id) of the node being executed, or (None, None)."""
    try:
        from comfy_execution.utils import get_executing_context
        ctx = get_executing_context()
    except Exception:
        return None, None
    return (ctx.prompt_id, ctx.node_id) if ctx else (None, None)


def check():
    """Raise ComfyUI's own cancel exception if Cancel was pressed.

    It is a BaseException, so no `except Exception` on the way out can mistake
    it for a failed model call and retry.
    """
    if context()[0] is None:
        return
    import comfy.model_management as mm
    mm.throw_exception_if_processing_interrupted()


# --------------------------------------------------------------------------
# status text over the node
# --------------------------------------------------------------------------

def say(text):
    _, node = context()
    if node is None:
        return
    try:
        from server import PromptServer
        PromptServer.instance.send_sync(
            "h3planner.status", {"node": str(node), "text": str(text)})
    except Exception:
        pass        # a missing status line must never fail a render


def step(text):
    """Name the stage; waiting messages are prefixed with it."""
    _step.clear()
    _step[context()] = text
    say(text)


def _prefixed(text):
    label = _step.get(context())
    return "%s: %s" % (label, text) if label else text


# --------------------------------------------------------------------------
# waiting that Cancel can end
# --------------------------------------------------------------------------

def wait(seconds, text="", sleep=time.sleep):
    if context()[0] is None:
        sleep(seconds)
        return
    end, shown = time.monotonic() + seconds, None
    while True:
        check()
        left = end - time.monotonic()
        if left <= 0:
            return
        if text and int(left) != shown:
            shown = int(left)
            say(_prefixed("%s in %ds" % (text, shown + 1)))
        time.sleep(min(POLL, left))


def _sockets(thread):
    """The network sockets a thread is blocked on, read off its stack."""
    frame = sys._current_frames().get(thread.ident)
    while frame is not None:
        for value in list(frame.f_locals.values()):
            if isinstance(value, http.client.HTTPConnection):
                if value.sock is not None:
                    yield value.sock
            elif isinstance(value, http.client.HTTPResponse):
                raw = getattr(getattr(value, "fp", None), "raw", None)
                sock = getattr(raw, "_sock", None)
                if sock is not None:
                    yield sock
        frame = frame.f_back


def _hang_up(thread, limit=900.0):
    """Close the abandoned call's connection.

    Ollama stops generating when its client goes away. Left connected it would
    hold the GPU for a reply nobody reads. Repeated until the thread ends,
    because the provider code may answer a dropped connection by trying again.
    """
    end = time.monotonic() + limit
    while thread.is_alive() and time.monotonic() < end:
        try:
            for sock in _sockets(thread):
                try:
                    sock.shutdown(socket.SHUT_RDWR)
                except OSError:
                    pass
        except Exception:
            pass
        thread.join(0.25)


def call(fn, text=""):
    """fn(), but Cancel is noticed while it blocks."""
    if context()[0] is None:
        return fn()
    check()
    box = {}

    def work():
        try:
            box["value"] = fn()
        except BaseException as ex:
            box["error"] = ex

    ctx = contextvars.copy_context()
    thread = threading.Thread(target=ctx.run, args=(work,), daemon=True,
                              name="h3planner-call")
    started, shown = time.monotonic(), None
    thread.start()
    try:
        while thread.is_alive():
            thread.join(POLL)
            check()
            spent = int(time.monotonic() - started)
            if text and spent != shown:
                shown = spent
                say(_prefixed("%s, %ds" % (text, spent)))
    except BaseException:
        threading.Thread(target=_hang_up, args=(thread,), daemon=True).start()
        print("[H3Planner] cancelled while %s" % (text or "waiting"))
        raise
    if "error" in box:
        raise box["error"]
    return box.get("value")


# --------------------------------------------------------------------------
# who holds a clip
# --------------------------------------------------------------------------

def _started(pid):
    """When that process started, 0 if it is gone, None if we cannot tell."""
    try:
        import psutil
    except Exception:
        return None
    try:
        return psutil.Process(int(pid)).create_time()
    except psutil.NoSuchProcess:
        return 0
    except Exception:
        return None


def owner():
    """Stamp for a claim, so a run that died can be told from one rendering."""
    prompt_id, _ = context()
    if prompt_id is None:
        return None
    pid = os.getpid()
    return {"session": SESSION, "prompt": prompt_id, "pid": pid,
            "started": _started(pid)}


def running_prompts():
    """Ids of the runs executing now, or None if the server cannot say."""
    try:
        from server import PromptServer
        running, _ = PromptServer.instance.prompt_queue.get_current_queue()
        return {str(item[1]) for item in running}
    except Exception:
        return None


def is_dead(claim):
    """True only when the run holding this claim has certainly ended."""
    if not isinstance(claim, dict) or not claim.get("prompt"):
        return False        # an old or manual claim: left to the stale sweep
    if claim.get("session") == SESSION:
        running = running_prompts()
        return running is not None and str(claim["prompt"]) not in running
    # Another ComfyUI process. Dead if that process is gone, or if its number
    # now belongs to a program that started at another time.
    now = _started(claim.get("pid") or 0)
    if now is None:
        return False
    then = claim.get("started")
    return now == 0 or (bool(then) and abs(now - float(then)) > 2.0)
