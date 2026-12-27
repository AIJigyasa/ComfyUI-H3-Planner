"""Shot-level pacing for the Story Planner.

A CLIP is one H3 render. A SHOT is one camera view inside it, from one cut to
the next. The planner used to choose clips and leave the cuts inside them to
whoever wrote the prompt, so nobody planned the rhythm of the piece: a
"fast social ad" came back as three seven-second takes.

Here the director plans shots, each with its own length, and this module does
everything a model cannot be trusted with: it makes the shots add up to the
runtime, packs them into clips the card can render, and pins every cut to its
planned time. No model is called from this file.
"""

import math
import re

# More cuts than this in one render and H3 starts skipping or blending them.
MAX_SHOTS_PER_CLIP = 6
# Comfortable speech, and the breath around a line.
WORDS_PER_SECOND = 2.5
BREATH = 0.3

# What one new clip and one location change inside a clip cost when packing,
# in the same unit as a squared second of stretch.
CLIP_COST = 1.0
SCENE_COST = 1.5

HEAD_RE = re.compile(
    r"\[\s*Shot\s+(\d+)\s*\](?:\s*,?\s*(?:At\s*)?\d{1,2}:\d{1,2}"
    r"(?:[.:,]\d{1,3}|\s\d{3}\b)?\s*,?)?", re.IGNORECASE)
_OPEN_TAG_RE = re.compile(
    r"(<\s*(?:Subject|Picture|Video|Audio)\s+\d+)(?=\s*[^\d\s>]|\s*$)",
    re.IGNORECASE)
_LEAD_RE = re.compile(
    r"^\s*(?:[-*\u2022]\s*)?(?:shot\s*\d+\s*(?:\([^)]*\))?\s*[:.\-\u2013]\s*)?"
    r"(?:at\s+\d{1,2}:\d{1,2}(?:[.:,]\d{1,3}|\s\d{3}\b)?\s*,?\s*)?", re.IGNORECASE)


def _text(value):
    if value is None:
        return ""
    if isinstance(value, (list, tuple)):
        return " ".join(_text(v) for v in value).strip()
    if isinstance(value, dict):
        return max((_text(v) for v in value.values()), key=len, default="")
    return str(value).strip()


# --------------------------------------------------------------------------
# reading the director's reply
# --------------------------------------------------------------------------

def read_rows(beats):
    """The shot rows in a director's reply, whatever shape it chose.

    Asked for "shots", a model sometimes answers with the older "segments", or
    nests shots inside segments. All three are a list of shots.
    """
    rows = beats.get("shots")
    if not isinstance(rows, list) or not rows:
        rows = beats.get("segments")
    out = []
    for row in rows if isinstance(rows, list) else []:
        if not isinstance(row, dict):
            continue
        inner = row.get("shots")
        if isinstance(inner, list) and any(isinstance(x, dict) for x in inner):
            for x in inner:
                if isinstance(x, dict):
                    merged = {k: row[k] for k in ("scene", "scene_name")
                              if k in row}
                    merged.update(x)
                    out.append(merged)
        else:
            out.append(row)
    return out


def clean_rows(rows, min_shot, longest):
    """Rows with every field the right type. Returns (rows, notes)."""
    out, empty, scene, scene_name = [], 0, 1, ""
    for row in rows:
        action, line = _text(row.get("action")), _text(row.get("dialogue"))
        if not action and not line:
            empty += 1
            continue
        try:
            seconds = float(str(row.get("seconds")).lower().rstrip("s "))
            if not math.isfinite(seconds) or seconds <= 0:
                raise ValueError
        except ValueError:
            seconds = 3.0
        try:
            number = int(float(row.get("scene")))
        except (TypeError, ValueError):
            number = scene
        name = _text(row.get("scene_name"))
        if number != scene:
            scene, scene_name = number, name
        scene_name = name or scene_name
        out.append({
            "seconds": min(max(seconds, min_shot), longest),
            "asked": seconds, "scene": scene, "scene_name": scene_name,
            "action": action, "opens_from": _text(row.get("opens_from")),
            "ends_with": _text(row.get("ends_with")), "dialogue": line,
            "speaker": _text(row.get("speaker")),
        })
    notes = []
    if empty:
        notes.append("%d shot(s) came back with no action and no line and "
                     "were left out" % empty)
    return out, notes


# --------------------------------------------------------------------------
# arithmetic
# --------------------------------------------------------------------------

def spoken_seconds(line):
    words = len((line or "").split())
    return words / WORDS_PER_SECOND + BREATH if words else 0.0


def share_out(length, wanted, floors, hard, fps=24.0):
    """Split ``length`` seconds between shots in proportion to ``wanted``.

    No shot goes under its floor (long enough to say its line). When the floors
    do not all fit, they fall back to ``hard``, the user's shortest shot.
    Cuts land on whole frames, and the parts add up to ``length`` exactly.
    """
    n = len(wanted)
    if n == 0:
        return []
    low = list(floors)
    if sum(low) > length + 1e-6:
        low = list(hard)
    if sum(low) >= length - 1e-6:
        scale = length / sum(low)
        parts = [x * scale for x in low]
    else:
        lo, hi = 0.0, length / min(max(w, 0.01) for w in wanted) + 1.0
        for _ in range(60):
            mid = (lo + hi) / 2.0
            if sum(max(f, w * mid) for f, w in zip(low, wanted)) > length:
                hi = mid
            else:
                lo = mid
        parts = [max(f, w * lo) for f, w in zip(low, wanted)]
    edges, clock = [0.0], 0.0
    for part in parts[:-1]:
        clock += part
        edges.append(round(clock * fps) / fps)
    edges.append(length)
    return [b - a for a, b in zip(edges, edges[1:])]


def _tolerance(rungs):
    order = sorted(rungs)
    return (order[1] - order[0]) / 2.0 if len(order) > 1 else 0.05


def most_clips(total, rungs):
    return max(1, int(math.floor((total + _tolerance(rungs)) / min(rungs))))


def most_shots(total, rungs, min_shot):
    """The most shots the runtime can hold, by length and by clip."""
    by_length = int(math.floor(total / min_shot + 1e-6))
    return max(1, min(by_length, MAX_SHOTS_PER_CLIP * most_clips(total, rungs)))


def guide(total, rungs, min_shot, pace, reply_tokens=8192):
    """(fewest, most) shots to ask the director for."""
    slow, fast = max(pace), max(min(pace), min_shot)
    cap = most_shots(total, rungs, min_shot)
    # About 130 tokens a shot. A plan longer than the reply limit is cut off
    # mid-JSON and nothing of it survives.
    cap = min(cap, max(4, int(reply_tokens) // 130 - 6))
    fewest = max(int(math.ceil(total / max(rungs) - 1e-6)),
                 int(round(total / slow)), 1)
    most = max(fewest, min(cap, int(round(total / fast))))
    return min(fewest, most), most


def _partition(shots, rungs, min_shot, by_speaker, clip_cost):
    """The cheapest way to cut a run of shots into clips. [(from, to, rung)]"""
    longest, n = max(rungs), len(shots)
    best = [0.0] + [math.inf] * n
    back = [None] * (n + 1)
    for end in range(1, n + 1):
        speakers, desired, changes = set(), 0.0, 0
        for start in range(end - 1, max(-1, end - 1 - MAX_SHOTS_PER_CLIP), -1):
            shot = shots[start]
            desired += shot["fit"]
            if start < end - 1 and shots[start + 1]["scene"] != shot["scene"]:
                changes += 1
            if shot["dialogue"] and shot["speaker"]:
                speakers.add(shot["speaker"])
            # One clip, one voice: the prompt binds a line to one face, and
            # two speakers in a clip came out of the same mouth.
            if by_speaker and len(speakers) > 1:
                break
            count = end - start
            room = [r for r in rungs if r >= count * min_shot - 1e-6]
            if not room:
                if count > 1:
                    break
                room = [longest]
            rung = min(room, key=lambda r: (abs(r - desired), r))
            cost = (best[start] + clip_cost + SCENE_COST * changes
                    + (rung - desired) ** 2)
            if cost < best[end] - 1e-9:
                best[end], back[end] = cost, (start, rung)
    out, end = [], n
    while end > 0:
        start, rung = back[end]
        out.append((start, end, rung))
        end = start
    return out[::-1]


def _close_gap(clips, total, rungs, min_shot):
    """Nudge clip lengths one rung at a time until they add up."""
    order = sorted(rungs)
    lengths = [rung for _, _, rung in clips]
    least = [(b - a) * min_shot for a, b, _ in clips]
    for _ in range(len(lengths) * len(order)):
        gap = abs(sum(lengths) - total)
        if gap <= _tolerance(rungs):
            break
        choice = None
        for i, value in enumerate(lengths):
            at = order.index(value)
            for j in (at - 1, at + 1):
                if not 0 <= j < len(order):
                    continue
                if order[j] < value and order[j] < least[i] - 1e-6:
                    continue
                left = abs(sum(lengths) - value + order[j] - total)
                if left < gap - 1e-9 and (choice is None or left < choice[0]):
                    choice = (left, i, order[j])
        if choice is None:
            break
        lengths[choice[1]] = choice[2]
    return lengths


def _exact(shots, total, rungs, min_shot, by_speaker):
    """The packing that lands on the runtime, found by trying every sum.

    Slower than _partition, so only used on short videos it missed: "1 + 2
    shots, 5.167s + 5.167s" is 10 seconds, and no clip price finds it.
    """
    limit = total + _tolerance(rungs) + 1e-6
    best = [{0: (0.0, None)}] + [{} for _ in shots]
    for end in range(1, len(shots) + 1):
        speakers, desired = set(), 0.0
        for start in range(end - 1, max(-1, end - 1 - MAX_SHOTS_PER_CLIP), -1):
            shot = shots[start]
            desired += shot["fit"]
            if shot["dialogue"] and shot["speaker"]:
                speakers.add(shot["speaker"])
            if by_speaker and len(speakers) > 1:
                break
            for rung in rungs:
                if end - start > 1 and rung < (end - start) * min_shot - 1e-6:
                    continue
                price = CLIP_COST + (rung - desired) ** 2
                for at, (cost, _) in best[start].items():
                    new = round(at + rung, 4)
                    if new > limit:
                        continue
                    if cost + price < best[end].get(new, (math.inf,))[0]:
                        best[end][new] = (cost + price, (start, at, rung))
    hits = [(cost, at) for at, (cost, _) in best[-1].items()
            if abs(at - total) <= limit - total]
    if not hits:
        return None
    out, end, at = [], len(shots), min(hits)[1]
    while end > 0:
        start, before, rung = best[end][at][1]
        out.append((start, end, rung))
        end, at = start, before
    return out[::-1]


def _choose_drops(shots, count):
    """Which shots go when there are too many: silent ones first, spread
    evenly over the piece rather than cut out of one stretch of it. The
    opening and the ending always stay."""
    middle = (list(range(1, len(shots) - 1)) if len(shots) > 2
              else [len(shots) - 1])
    out = []
    for group in ([i for i in middle if not shots[i]["dialogue"]],
                  [i for i in middle if shots[i]["dialogue"]]):
        take = min(count - len(out), len(group))
        out += [group[int((k + 0.5) * len(group) / take)] for k in range(take)]
    return out


def pack(shots, total, rungs, min_shot, by_speaker=True):
    """Shots into clips. Returns (clip rows, clip lengths, notes)."""
    shots, notes, dropped = list(shots), [], []
    total = float(total)
    order = {id(s): i for i, s in enumerate(shots)}

    def drop(count):
        gone = set(_choose_drops(shots, count))
        dropped.extend(shots[i] for i in gone)
        shots[:] = [s for i, s in enumerate(shots) if i not in gone]

    surplus = len(shots) - most_shots(total, rungs, min_shot)
    if surplus > 0:
        drop(surplus)

    planned = sum(s["seconds"] for s in shots)
    if planned and abs(planned - total) / total > 0.2:
        notes.append(
            "the plan's shots added up to %.1fs, so they were %s to fill "
            "%.1fs. The rhythm is kept, the lengths are not."
            % (planned, "stretched" if planned < total else "tightened", total))

    # Some runtimes no number of clips can make: clips of 5.167-6.583s give
    # 13.167s or 15.5s, never 15. Dropping shots cannot fix that, and trying
    # to took a six-shot 15s ad down to two shots and lost its only line.
    unreachable = min(max(0.0, k * min(rungs) - total, total - k * max(rungs))
                      for k in range(1, max(len(shots), 1) + 1))
    allowed = unreachable + _tolerance(rungs) + 1e-6

    while True:
        floors = [max(min_shot, min(spoken_seconds(s["dialogue"]), max(rungs)))
                  for s in shots]
        for shot, part in zip(shots, share_out(
                total, [s["seconds"] for s in shots], floors,
                [min_shot] * len(shots))):
            shot["fit"] = part
        # The packing that reads best first. If it cannot make the runtime
        # (two 9.4s clips are not 20 seconds), lean towards more clips, then
        # towards fewer, and keep whichever lands closest.
        clips, lengths, miss = None, None, math.inf
        for clip_cost in (CLIP_COST, 0.0, -4.0, -12.0, -40.0, 10.0):
            trial = _partition(shots, rungs, min_shot, by_speaker, clip_cost)
            sizes = _close_gap(trial, total, rungs, min_shot)
            off = abs(sum(sizes) - total)
            if off < miss - 1e-9:
                clips, lengths, miss = trial, sizes, off
            if miss <= _tolerance(rungs) + 1e-6:
                break
        if miss > _tolerance(rungs) + 1e-6 and total <= 120:
            found = _exact(shots, total, rungs, min_shot, by_speaker)
            if found:
                clips, lengths = found, [rung for _, _, rung in found]
        # Every change of speaker starts a clip, and a clip has a shortest
        # length, so a quick-fire exchange can outrun the runtime.
        if (sum(lengths) - total > allowed
                and len(clips) > 1 and len(shots) > 1):
            drop(1)
            continue
        break

    if dropped:
        dropped.sort(key=lambda s: order[id(s)])
        notes.append(
            "%d shot(s) did not fit in %.1fs and were left out: %s. Raise "
            "total_seconds, or lower min_shot_seconds or min_segment_seconds, "
            "to keep them."
            % (len(dropped), total, "; ".join(
                '"%s"' % (s["action"] or s["dialogue"])[:60] for s in dropped)))
    return ([_clip_row(shots[a:b]) for a, b, _ in clips], lengths, notes)


def _clip_row(group):
    """One clip row in the shape the rest of the planner already reads."""
    said = [s["speaker"] for s in group if s["dialogue"] and s["speaker"]]
    seen = said or [s["speaker"] for s in group if s["speaker"]]
    return {
        "scene": group[0]["scene"], "scene_name": group[0]["scene_name"],
        "action": " Then ".join(s["action"].rstrip(". ") + "."
                                for s in group if s["action"]),
        "opens_from": group[0]["opens_from"],
        "ends_with": group[-1]["ends_with"],
        "dialogue": " ".join(s["dialogue"] for s in group if s["dialogue"]),
        "speaker": max(seen, key=seen.count) if seen else "",
        "shots": [{k: s[k] for k in ("seconds", "scene", "scene_name",
                                     "action", "dialogue", "speaker")}
                  for s in group],
    }


# --------------------------------------------------------------------------
# after the script is settled
# --------------------------------------------------------------------------

def _split_line(line, weights):
    """A clip's line dealt out over its speaking shots, at sentence ends when
    there are enough of them, otherwise by word count."""
    n = len(weights)
    if n <= 1:
        return [line] * n
    pieces = [p for p in re.split(r"(?<=[.!?\u2026])\s+", line.strip()) if p]
    if len(pieces) < n:
        pieces = line.split()
    if len(pieces) < n:
        return [line] + [""] * (n - 1)
    out, at, share = [], 0, float(sum(weights))
    words = [len(p.split()) for p in pieces]
    spent, target = 0, 0.0
    for i, weight in enumerate(weights):
        target += sum(words) * weight / share
        stop = at + 1
        spent += words[at]
        while (stop < len(pieces) - (n - i - 1)
               and (i == n - 1 or spent + words[stop] / 2.0 <= target)):
            spent += words[stop]
            stop += 1
        out.append(" ".join(pieces[at:stop]))
        at = stop
    return out


def settle(seg, min_shot, performer="", hold=0.0, fps=24.0):
    """Give a segment's shots their final lines, speakers, lengths and starts.

    Runs after the script repair and the casting, which work on whole clips
    and may have shortened, moved or removed the line these shots carried.
    """
    shots = [dict(s) for s in seg.get("shots") or []]
    if not shots:
        return
    line = (seg.get("dialogue") or "").strip()
    if performer:
        # A recording: the shots differ in whether the speaker's mouth is seen.
        on = [s for s in shots if s["speaker"] == performer]
        for s in shots:
            s["dialogue"] = ""
            s["speaker"] = performer if seg.get("speaker") and s in on else ""
        if seg.get("speaker") and not on:
            named = [s for s in shots if performer in s["action"]] or shots[:1]
            for s in named:
                s["speaker"] = performer
    else:
        if " ".join(s["dialogue"] for s in shots if s["dialogue"]) != line:
            talking = [s for s in shots if s["dialogue"]] or shots[:1]
            weights = [max(1, len(s["dialogue"].split())) for s in talking]
            for s in shots:
                s["dialogue"] = ""
            if line:
                for s, part in zip(talking, _split_line(line, weights)):
                    s["dialogue"] = part
        for s in shots:
            s["speaker"] = (seg.get("speaker") or "") if s["dialogue"] else ""

    length = float(seg["target_duration"])
    if hold:
        shots.insert(0, {
            "seconds": hold, "scene": shots[0]["scene"],
            "scene_name": shots[0].get("scene_name", ""), "dialogue": "",
            "speaker": "", "hold": True,
            "action": "hold on the state the previous clip ended in: %s"
                      % (seg.get("opens_from") or "the same framing")})
    body = shots[1:] if hold else shots
    parts = share_out(
        length - hold, [s["seconds"] for s in body],
        [max(min_shot, spoken_seconds(s["dialogue"])) for s in body],
        [min_shot] * len(body), fps)
    clock = 0.0
    for s, part in zip(shots, ([hold] if hold else []) + parts):
        s["start"], s["seconds"] = round(clock, 3), round(part, 3)
        clock += part
    seg["shots"] = shots


# --------------------------------------------------------------------------
# the written shots
# --------------------------------------------------------------------------

def _flat(text):
    return re.sub(r"[^a-z0-9]+", " ", text.lower()).strip()


def read_texts(obj, count):
    """The writer's text for each planned shot; "" where it wrote none.

    It is asked for one string per shot and may return them all in one string,
    too many, too few, the same one twice, or the older single description.
    """
    obj = obj if isinstance(obj, dict) else {}
    raw = obj.get("shots")
    if isinstance(raw, (str, dict)):
        raw = [raw]
    if not isinstance(raw, list) or not raw:
        raw = [obj.get("detailed_description")]
    raw = [_text(x) for x in raw]

    def pieces(text):
        heads = list(HEAD_RE.finditer(text))
        edges = [0] + [h.start() for h in heads] + [len(text)]
        parts = [HEAD_RE.sub("", text[a:b]) for a, b in zip(edges, edges[1:])]
        return [p for p in (_LEAD_RE.sub("", x, count=1).strip() for x in parts)
                if p]

    if len(raw) == count:
        texts = [" ".join(pieces(x)) for x in raw]
    else:
        texts = [p for x in raw for p in pieces(x)]
    if len(texts) > count:
        texts = texts[:count - 1] + [" ".join(texts[count - 1:])]
    texts += [""] * (count - len(texts))
    seen = set()
    for i, text in enumerate(texts):
        key = _flat(text)
        if key and key in seen:
            texts[i] = ""
        seen.add(key)
    return texts


def missing(obj, seg):
    return sum(1 for t in read_texts(obj, len(seg["shots"])) if not t)


def clock(seconds):
    return "%02d:%06.3f" % (int(seconds // 60), seconds % 60)


def head(index, start):
    return ("[Shot 1]" if index == 0
            else "[Shot %d] At %s," % (index + 1, clock(start)))


def compose(obj, seg, prefix=""):
    """The segment's description, one [Shot N] per planned shot, in order.

    The style prefix is taken off every shot: it belongs once, at the head of
    the clip, where the planner puts it. qwen3-vl opened all eight shots of a
    20s ad with it.
    """
    lead = re.compile(r"^\s*%s[\s.,;:]*" % re.escape(prefix.strip(" .,")),
                      re.IGNORECASE) if prefix.strip(" .,") else None
    out = []
    for i, (shot, text) in enumerate(zip(
            seg["shots"], read_texts(obj, len(seg["shots"])))):
        if lead:
            text = lead.sub("", text, count=1)
            text = text[:1].upper() + text[1:]
        text = text or shot["action"].rstrip(". ")
        # "held by <Subject 1, matte red": unclosed, the tag binds nothing.
        text = _OPEN_TAG_RE.sub(r"\1>", text)
        if not re.search(r"(?:[.!?\"\u201d]|</d>)$", text):
            text += "."
        out.append("%s %s" % (head(i, shot["start"]), text))
    return " ".join(out)


def blocks(body):
    """[text of each shot, header included], or [] when there are none."""
    heads = list(HEAD_RE.finditer(body or ""))
    edges = [h.start() for h in heads] + [len(body or "")]
    return [body[a:b].strip() for a, b in zip(edges, edges[1:])]


def script(body, seg, enforce):
    """Each shot's own line in that shot, and no other words anywhere.

    ``enforce(text, line)`` is the planner's single-line enforcement. Returns
    None when the shots no longer match the plan, so the caller can fall back.
    """
    parts = blocks(body)
    if len(parts) != len(seg["shots"]):
        return None
    out = []
    for part, shot in zip(parts, seg["shots"]):
        text = enforce(part, shot["dialogue"])
        if len(HEAD_RE.sub("", text).split()) < 3:
            # The shot was nothing but a made-up line.
            mark = HEAD_RE.search(part).group(0)
            text = "%s %s." % (mark, shot["action"].rstrip(". "))
        out.append(text)
    return " ".join(out)


def pin(body, seg):
    """Every cut at exactly its planned time, or None if a shot is missing."""
    heads = list(HEAD_RE.finditer(body or ""))
    if len(heads) != len(seg["shots"]):
        return None
    out, cursor = [], 0
    for i, (m, shot) in enumerate(zip(heads, seg["shots"])):
        out += [body[cursor:m.start()], head(i, shot["start"]), " "]
        cursor = m.end()
    out.append(body[cursor:])
    return re.sub(r"[ \t]{2,}", " ", "".join(out)).strip()
