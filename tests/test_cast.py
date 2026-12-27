"""Cast Board audio and video, decoded for real by ffmpeg.

Stubbed decoders cannot show a sound that outlasts its picture or a 30 fps
clip played as if it were 24, so every check here measures decoded output.
"""
import json
import os
import shutil
import subprocess
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.modules["folder_paths"] = None

import numpy as np
from h3_planner import media, nodes_cast, paths, refine, routes, story_modes

bad = 0


def check(what, got, want=True):
    global bad
    ok = got == want
    bad += not ok
    print("%s %s%s" % ("ok  " if ok else "FAIL", what,
                       "" if ok else "  got %r, wanted %r" % (got, want)))


def near(a, b, slack=0.08):
    return abs(a - b) <= slack


tmp = tempfile.mkdtemp(prefix="h3planner_media_")
paths.cast_dir = lambda create=True: tmp


def make(name, *args):
    subprocess.run([media.ffmpeg_bin(), "-y", "-loglevel", "error", *args,
                    os.path.join(tmp, name)], check=True, timeout=120)


def tone(hz, seconds):
    return ["-f", "lavfi", "-i", "sine=frequency=%d:duration=%s" % (hz, seconds)]


def picture(fps, seconds):
    return ["-f", "lavfi", "-i", "testsrc=size=128x96:rate=%d:duration=%s"
            % (fps, seconds)]


def seconds(audio):
    return audio["waveform"].shape[-1] / float(audio["sample_rate"])


def pitch(audio):
    wave = audio["waveform"][0, 0].numpy()
    spectrum = np.abs(np.fft.rfft(wave * np.hanning(len(wave))))
    return spectrum.argmax() * audio["sample_rate"] / float(len(wave))


def board(entries, **wired):
    out = nodes_cast.H3PlannerCastBoard().build(
        json.dumps({"entries": entries}), **wired)
    return dict(zip(nodes_cast.OUTPUT_NAMES, out))


try:
    make("voice.wav", *tone(440, 8))
    make("voice.m4a", *tone(440, 8))
    make("clip30.mp4", *picture(30, 6), *tone(660, 6), "-shortest",
         "-pix_fmt", "yuv420p")
    make("silent.mp4", *picture(24, 3), "-pix_fmt", "yuv420p")
    make("long.mp4", *picture(10, 40), *tone(660, 40), "-shortest",
         "-pix_fmt", "yuv420p")

    print("output order")
    names = nodes_cast.OUTPUT_NAMES
    for n in range(1, 5):
        check("video_audio_%d is right under video_%d" % (n, n),
              names[names.index("video_%d" % n) + 1], "video_audio_%d" % n)

    print("\nspeed")
    out = board([{"key": "v", "role": "audio", "file": "voice.wav",
                  "start": 1, "end": 6, "speed": 1.25}])
    check("5s at 1.25x is 4s", near(seconds(out["audio_1"]), 4.0))
    check("and the voice keeps its pitch", near(pitch(out["audio_1"]), 440, 6))
    check("the report says so", "at 1.25x speed" in out["report"])
    check("the planner hears 4s, not 5s",
          near(story_modes.audio_seconds(out["cast"]), 4.0))
    plain = board([{"key": "v", "role": "audio", "file": "voice.wav"}])
    check("a card left at 1x adds nothing to the cast",
          "speed" in plain["cast"]["members"][0], False)
    check("an m4a is measured as well",
          near(story_modes.audio_seconds(board([
              {"key": "v", "role": "audio", "file": "voice.m4a"}])["cast"]), 8.0))
    for wrong in (9, 0.1, "fast"):
        out = board([{"key": "v", "role": "audio", "file": "voice.wav",
                      "speed": wrong}])
        check("speed %r is refused out loud" % wrong,
              "playing at 1x" in out["report"]
              and near(seconds(out["audio_1"]), 8.0))

    print("\nvideo and its sound")
    out = board([{"key": "c", "role": "video", "file": "clip30.mp4"}])
    check("a 30 fps clip comes out as 24 frames a second",
          near(len(out["video_1"]) / 24.0, 6.0))
    check("sound is off until asked for", out["video_audio_1"], None)
    check("and takes no tag", [m["tag"] for m in out["cast"]["members"]],
          ["<Video 1>"])

    cards = [{"key": "voice", "role": "audio", "file": "voice.wav"},
             {"key": "mute", "role": "video", "file": "silent.mp4"},
             {"key": "c", "role": "video", "file": "clip30.mp4", "start": 1,
              "end": 5, "speed": 2, "sound": True}]
    out = board(cards)
    check("the second video's sound is on video_audio_2, not 1",
          (out["video_audio_1"] is None, out["video_audio_2"] is None),
          (True, False))
    check("picture and sound end together",
          near(len(out["video_2"]) / 24.0, 2.0)
          and near(seconds(out["video_audio_2"]), 2.0))
    tags = {m["key"]: m["tag"] for m in out["cast"]["members"]}
    # comfy_extras/nodes_minimax_h3.py appends each soundtrack before any
    # ref_audio, and the tokenizer numbers them in that order.
    check("tags follow the sampler: video sound first",
          (tags["c_sound"], tags["voice"]), ("<Audio 1>", "<Audio 2>"))
    check("the voice card is still the main recording",
          out["cast"]["audio_tag"], "<Audio 2>")
    check("and is the one that gets measured",
          near(story_modes.audio_seconds(out["cast"]), 8.0))
    check("counts agree", out["cast"]["counts"]["Audio"], 2)

    out = board([{"key": "c", "role": "video", "file": "long.mp4",
                  "speed": 1.5, "sound": True}])
    check("the 15s cap lands on both picture and sound",
          near(len(out["video_1"]) / 24.0, 15.0, 0.15)
          and near(seconds(out["video_audio_1"]), 15.0, 0.15))
    check("and on the measured length",
          near(story_modes.audio_seconds(out["cast"]), 15.0, 0.15))

    out = board([{"key": "m", "role": "video", "file": "silent.mp4",
                  "sound": True}])
    check("a silent video with sound on is reported, not tagged",
          "video_audio_1 is empty" in out["report"]
          and [m["tag"] for m in out["cast"]["members"]] == ["<Video 1>"])
    check("and its picture still goes out", out["video_1"] is not None)

    out = board([dict(cards[2])], ref_audios={"ref_audio_0": "TRACK"},
                ref_videos={"ref_video_0": "FRAMES"})
    check("a wired track is numbered after the video sound",
          {m["key"]: m["tag"] for m in out["cast"]["members"]}["wired_audio_1"],
          "<Audio 2>")
    check("a wired video leaves its sound row empty",
          (out["video_2"], out["video_audio_2"]), ("FRAMES", None))

    print("\nthe card's waveform")
    info = routes._media_info(os.path.join(tmp, "clip30.mp4"))
    check("length and sound are read", near(info["duration"], 6.0)
          and info["has_audio"])
    check("waveform is drawn from 0 to 1",
          len(info["peaks"]) == 300 and max(info["peaks"]) == 1.0)
    info = routes._media_info(os.path.join(tmp, "silent.mp4"))
    check("a silent video says it has no sound",
          (info["has_audio"], info["peaks"]), (False, []))

    print("\nrevising a prompt with two audio tags")
    original = {
        "summary": "[audio reuse] <Audio 1> and <Audio 2>.",
        "detailed_description": "[Shot 1] A man talks over <Audio 1>.",
        "retention_analysis": "<Audio 2>: fully_copy, all shots.",
        "overall_soundscape": "All audio in this segment comes from <Audio 2> "
                              "and is used exactly as supplied.",
        "music_style": "N/A", "subject_definitions": "N/A"}
    got, _ = refine._assemble(dict(original), original,
                              {"id": "seg_01", "target_duration": 5.0}, {},
                              refine._tag_set(original))
    check("the reviser stays on the recording, not the video's sound",
          "<Audio 2>: fully_copy" in json.dumps(got)
          and "<Audio 1>: fully_copy" not in json.dumps(got))
finally:
    shutil.rmtree(tmp, ignore_errors=True)

sys.exit(1 if bad else 0)
