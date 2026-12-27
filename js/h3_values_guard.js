import { app } from "../../scripts/app.js";

/*
 * Every H3 Planner node: a saved value that cannot belong in its box is
 * reset to the default when the workflow loads, and the user is told.
 *
 * ComfyUI saves widget values by POSITION. When a node gains, loses or
 * reorders an input, an old workflow pours its values into the wrong boxes:
 * the Story Planner came back with format = 20, seed = "http://127.0.0.1:11434"
 * and control_after_generate = "qwen3-vl:8b", and the H3 Timeline with
 * render = "" — the card strip's own empty slot, which the render controls
 * were added after. Saving the workflow then kept the jumble for good.
 *
 * What can be told for certain is checked: a combo value must be one of its
 * options, a number must be a number inside its range, a toggle a boolean, a
 * text box a string. A wrong value of the right type cannot be detected, so
 * when a node has several impossible values its short text fields are also
 * checked for values that plainly belong elsewhere (a bare number, a URL).
 * Long text the user wrote (an idea, a prompt, the timeline JSON) is kept.
 *
 * A Story Planner saved before its inputs were reordered is re-mapped by
 * name instead, so nothing is lost.
 */

const SCRAMBLED_AT = 3;

// The Story Planner's inputs before the format/dialogue rework, in saved order.
const OLD_STORY = ["idea", "total_seconds", "min_segment_seconds",
  "max_segment_seconds", "format", "dialogue", "audio_role", "window",
  "single_call_max", "chain_first_frames", "provider", "ollama_url",
  "ollama_model", "temperature", "reuse_existing", "seed",
  "control_after_generate", "style_prefix_override", "api_key", "api_model",
  "max_output_tokens", "num_ctx", "keep_alive", "request_timeout"];
const OLD_FORMATS = ["auto", "short film", "cinematic ad", "ugc", "product",
  "explainer", "music video"];
const OLD_ROLES = ["performed on camera", "voice-over (off camera)",
  "background only", "voice sample (clone the timbre)"];
const FORMAT_MAP = {
  "auto": "general video", "short film": "short film / story",
  "cinematic ad": "cinematic ad", "ugc": "UGC - creator talking to camera",
  "product": "product showcase", "explainer": "explainer / talking head",
  "music video": "general video",
};

function oldStoryDialogue(dialogue, role) {
  if (role === "voice sample (clone the timbre)") return "written - in the voice of the audio ref";
  if (dialogue === "none") {
    if (role === "performed on camera") return "recording - lip-synced on camera";
    if (role === "voice-over (off camera)") return "recording - voice-over (off camera)";
    return "none - picture only";
  }
  return "written - characters speak (H3 voices)";
}

function specOf(nodeData, name) {
  const inp = nodeData?.input || {};
  return (inp.required && inp.required[name]) || (inp.optional && inp.optional[name]) || null;
}

function defaultFor(widget, spec) {
  if (widget.name === "control_after_generate") return "fixed";
  if (!spec) return undefined;
  const [type, opts] = spec;
  if (opts && "default" in opts) return opts.default;
  if (Array.isArray(type)) return type[0];
  if (Array.isArray(opts?.options)) return opts.options[0];
  if (type === "BOOLEAN") return false;
  if (type === "INT" || type === "FLOAT") return opts?.min ?? 0;
  if (type === "STRING") return "";
  return undefined;
}

function comboValues(widget, spec) {
  if (Array.isArray(widget.options?.values)) return widget.options.values;
  if (spec && Array.isArray(spec[0])) return spec[0];
  if (spec && Array.isArray(spec[1]?.options)) return spec[1].options;
  return null;
}

function isValid(widget, spec) {
  const v = widget.value;
  if (widget.type === "combo") {
    const values = comboValues(widget, spec);
    return !values || values.includes(v);
  }
  if (widget.type === "number" || widget.type === "slider") {
    if (typeof v !== "number" || !Number.isFinite(v)) return false;
    const o = spec?.[1] || {};
    if (typeof o.min === "number" && v < o.min - 1e-9) return false;
    if (typeof o.max === "number" && v > o.max + 1e-9) return false;
    return true;
  }
  if (widget.type === "toggle") return typeof v === "boolean";
  if (widget.type === "text" || widget.type === "customtext") return typeof v === "string";
  return true;
}

// A short text box holding something that obviously belongs in another one.
function looksMisplaced(widget, spec) {
  if (typeof widget.value !== "string" || !widget.value) return false;
  if (spec?.[1]?.multiline && widget.value.length > 24) return false;   // user's writing
  const v = widget.value.trim();
  if (/^-?\d+(\.\d+)?$/.test(v) || /^(true|false)$/i.test(v)) return true;
  if (/^https?:\/\//i.test(v) && !/url/i.test(widget.name)) return true;
  return false;
}

function setValue(node, widget, value) {
  widget.value = value;
  try { widget.callback?.(value, app.canvas, node); } catch (e) {}
}

function notify(node, fields, how) {
  const title = node.title || node.type;
  const detail = `${title}: ${how} — ${fields.join(", ")}. Check these before you queue.`;
  console.warn("[H3Planner] " + detail);
  try {
    app.extensionManager?.toast?.add({ severity: "warn", summary: "H3 Planner: saved values repaired",
                                       detail, life: 15000 });
  } catch (e) {}
}

function migrateOldStory(node, saved, nodeData) {
  if (!Array.isArray(saved) || saved.length < 23) return false;
  if (typeof saved[1] !== "number" || !OLD_FORMATS.includes(saved[4])
      || !OLD_ROLES.includes(saved[6])) return false;
  const old = {};
  OLD_STORY.forEach((name, i) => { old[name] = saved[i]; });
  for (const w of node.widgets || []) {
    if (w.type === "button" || w.serialize === false) continue;
    if (w.name === "format") setValue(node, w, FORMAT_MAP[old.format] || "cinematic ad");
    else if (w.name === "dialogue") setValue(node, w, oldStoryDialogue(old.dialogue, old.audio_role));
    else if (w.name in old && old[w.name] !== undefined) setValue(node, w, old[w.name]);
    else {
      // A box the old layout never had (style_direction) was filled by
      // position with a neighbour's value — the old temperature, "0.4".
      const d = defaultFor(w, specOf(nodeData, w.name));
      if (d !== undefined) setValue(node, w, d);
    }
  }
  return true;
}

function guard(node, nodeData, info) {
  const saved = info?.widgets_values;
  if (node.type === "H3PlannerStoryPlanner" && migrateOldStory(node, saved, nodeData)) {
    notify(node, ["format", "dialogue"], "saved by an older version; every value was moved to its new box and the old dialogue + audio_role became one dialogue mode");
  }
  const bad = [];
  for (const w of node.widgets || []) {
    if (w.type === "button" || w.serialize === false) continue;
    const spec = specOf(nodeData, w.name);
    if (!spec && w.name !== "control_after_generate") continue;
    if (!isValid(w, spec)) bad.push(w);
  }
  if (!bad.length) return;
  const fixed = [];
  for (const w of bad) {
    const d = defaultFor(w, specOf(nodeData, w.name));
    if (d === undefined) continue;
    setValue(node, w, d);
    fixed.push(w.name);
  }
  if (bad.length >= SCRAMBLED_AT) {
    // Values that shifted by position: the right-typed ones that plainly
    // belong elsewhere are part of the same jumble.
    for (const w of node.widgets || []) {
      if (fixed.includes(w.name) || w.serialize === false) continue;
      const spec = specOf(nodeData, w.name);
      if (spec && looksMisplaced(w, spec)) {
        setValue(node, w, defaultFor(w, spec));
        fixed.push(w.name);
      }
    }
  }
  if (fixed.length) {
    notify(node, fixed, bad.length >= SCRAMBLED_AT
      ? "values were in the wrong boxes (saved by an older version), reset to defaults"
      : "impossible values reset to defaults");
  }
  node.setDirtyCanvas?.(true, true);
}

app.registerExtension({
  name: "h3planner.values.guard",
  async beforeRegisterNodeDef(nodeType, nodeData) {
    if (!String(nodeData?.name || "").startsWith("H3Planner")) return;
    const onConfigure = nodeType.prototype.onConfigure;
    nodeType.prototype.onConfigure = function (info) {
      const r = onConfigure?.apply(this, arguments);
      try { guard(this, nodeData, info); } catch (e) {
        console.error("[H3Planner] value guard failed; values left as loaded", e);
      }
      return r;
    };
  },
});

// For the tests in tests/check_values_guard.mjs.
export const _test = { guard, isValid, looksMisplaced, migrateOldStory, oldStoryDialogue };
