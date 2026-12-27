import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";

/*
 * H3 Cast Board — drop references straight onto the node.
 *
 * Files upload to ComfyUI's input/h3_planner/ and the card list is stored in
 * the node's `cast_json` widget, so a saved workflow reopens with its cast
 * intact.
 *
 * Tags are derived, never typed. The H3 guide is explicit that a character or
 * product image is NOT automatically <Picture N> — that is reserved for a
 * concrete frame anchor — so the role decides the kind, and the kinds are
 * numbered independently.
 */

const ROLE_TAGS = {
  // Every image is a <Picture N>. Subjects are found inside pictures by the
  // prompt analysis, and one picture can hold several of them.
  character: "Picture", product: "Picture", style: "Picture",
  wardrobe: "Picture", environment: "Picture", prop: "Picture",
  first_frame: "Picture", last_frame: "Picture",
  keyframe: "Picture", composition: "Picture",
  video: "Video", audio: "Audio",
};
const ROLES = Object.keys(ROLE_TAGS);
const IMAGE_ROLES = ROLES.filter((r) => ["Subject", "Picture"].includes(ROLE_TAGS[r]));
// Mirrors MAX_IMAGE_SLOTS in nodes_cast.py. The card footer promises a
// card an image_N output, so the two have to agree or the promise lies.
const MAX_IMAGE_SLOTS = 8;
const MAX_AUDIO_SLOTS = 4;
const MAX_VIDEO_SLOTS = 4;
// The board's three sections, left to right.
const SECTIONS = [
  { kind: "image", title: "Images", limit: MAX_IMAGE_SLOTS,
    empty: "Drop images here" },
  { kind: "video", title: "Videos", limit: MAX_VIDEO_SLOTS,
    empty: "Drop videos here" },
  { kind: "audio", title: "Audio", limit: MAX_AUDIO_SLOTS,
    empty: "Drop audio here" },
];

const CSS = `
/* The board starts at the top of the node and the sockets keep their place:
   inputs beside the top strip, outputs down the right edge. The frame lets
   clicks through, so a socket in that margin is still the canvas's to handle.
   Stacked under 22 outputs, the board used to begin half way down the node. */
.dom-widget:has(> .h3c-wrap) { pointer-events:none !important; }
.h3c-wrap { --in:104px; --out:112px; --img:#64b5f6; --vid:#c792ea; --aud:#5fd3a5;
  position:relative; display:flex; flex-direction:column; gap:8px; height:100%;
  box-sizing:border-box; pointer-events:none; color-scheme:dark;
  font:11px/1.35 Inter,system-ui,sans-serif; color:#e4e4e4; }
.h3c-wrap.flat { --in:0px; --out:0px; }
.h3c-wrap > * { pointer-events:auto; }
.h3c-wrap [data-kind=image] { --k:var(--img); }
.h3c-wrap [data-kind=video] { --k:var(--vid); }
.h3c-wrap [data-kind=audio] { --k:var(--aud); }
.h3c-wrap svg { width:13px; height:13px; fill:none; stroke:currentColor;
  stroke-width:1.7; stroke-linecap:round; stroke-linejoin:round; display:block; }
.h3c-wrap button { font:inherit; color:inherit; cursor:pointer; margin:0; }
.h3c-wrap :focus-visible { outline:2px solid #8ab8e6; outline-offset:1px; }

/* top strip: what reaches the sampler, in the tags a prompt uses */
.h3c-top { margin:0 var(--out) 0 var(--in); height:var(--top,64px);
  flex:0 0 auto; display:flex; gap:8px; align-items:flex-start; }
.h3c-chips { flex:1 1 auto; min-width:0; max-height:100%; display:flex;
  flex-wrap:wrap; gap:4px; overflow-y:auto; scrollbar-width:thin; }
.h3c-chip { display:flex; align-items:center; gap:5px; max-width:190px;
  height:22px; padding:0 8px 0 7px; border:0; border-radius:11px;
  background:#1c1c1c; }
.h3c-chip:hover { background:#2c2c2c; }
.h3c-chip b { color:var(--k); font-weight:600; white-space:nowrap; }
.h3c-chip span { color:#a9a9a9; overflow:hidden; text-overflow:ellipsis;
  white-space:nowrap; }
.h3c-say { color:#9a9a9a; padding:3px 2px; }
.h3c-btn { background:#1c1c1c; border:0; border-radius:5px; padding:0 9px;
  height:22px; white-space:nowrap; flex:0 0 auto; }
.h3c-btn:hover { background:#333; }
.h3c-btn.on { background:#31526e; color:#fff; }

.h3c-body { margin-right:var(--out); flex:1 1 auto; min-height:0;
  container-type:size; position:relative; }
.h3c-cols { display:grid; gap:8px; height:100%; }
.h3c-col { display:flex; flex-direction:column; min-width:0; min-height:0;
  background:#1c1c1c; border-radius:8px; overflow:hidden; }
.h3c-head { display:flex; align-items:center; gap:7px; padding:7px 7px 5px 10px;
  flex:0 0 auto; }
.h3c-head svg { color:var(--k); }
.h3c-head b { font-size:12px; font-weight:600; }
.h3c-head span { color:#8d8d8d; font-variant-numeric:tabular-nums; }
.h3c-head span.over { color:#efb657; }
.h3c-icon { display:grid; place-items:center; width:22px; height:22px; padding:0;
  border:0; border-radius:5px; background:transparent; color:#b5b5b5 !important; }
.h3c-icon:hover { background:#3a3a3a; color:#fff !important; }
.h3c-head .h3c-icon { margin-left:auto; }
/* As tall as its cards, so the switched-off tray sits right under them and not
   at the far end of a tall node. */
.h3c-list { display:grid; gap:8px; padding:3px 8px 8px; flex:0 1 auto;
  min-height:0; align-content:start; overflow-y:auto; overflow-x:hidden;
  scrollbar-width:thin; scrollbar-color:#4a4a4a transparent; }
.h3c-list[data-kind=image] {
  grid-template-columns:repeat(auto-fill, minmax(min(var(--card,132px), 100%), 1fr)); }
.h3c-list[data-kind=video], .h3c-list[data-kind=audio] {
  grid-template-columns:repeat(auto-fill, minmax(min(210px, 100%), 1fr)); }
.h3c-none { grid-column:1/-1; color:#8d8d8d; padding:14px 4px; text-align:center; }

/* a section with nothing in it folds to a rail and gives its room away */
.h3c-rail { display:flex; flex-direction:column; align-items:center;
  justify-content:center; gap:7px; border:0; border-radius:8px; padding:8px 4px;
  background:#1c1c1c; color:#9a9a9a !important; min-width:0; }
.h3c-rail:hover { background:#272727; color:#ddd !important; }
.h3c-rail svg { width:20px; height:20px; color:var(--k); }

/* cards */
.h3c-card { position:relative; min-width:0; background:#2a2a2a; border-radius:7px;
  overflow:hidden; display:flex; flex-direction:column; }
.h3c-card[draggable="true"] { cursor:grab; }
.h3c-wrap .dragging { opacity:.35; }
.h3c-card::before { content:""; position:absolute; top:0; bottom:0; width:3px;
  background:#fff; display:none; z-index:3; }
.h3c-card.ins-before::before { display:block; left:0; }
.h3c-card.ins-after::before { display:block; right:0; }
/* contain, not cover: this is a reference the model is being handed, so seeing
   all of it matters more than a tidy rectangle. */
.h3c-pic { position:relative; background:#111; aspect-ratio:1/1; }
.h3c-card[data-kind=video] .h3c-pic { aspect-ratio:16/9; }
.h3c-pic img, .h3c-pic video { position:absolute; inset:0; width:100%;
  height:100%; object-fit:contain; }
.h3c-pic video { cursor:pointer; }
.h3c-badge { font-weight:600; color:#101010; background:var(--k);
  border-radius:4px; padding:1px 6px; white-space:nowrap; flex:0 0 auto; }
.h3c-badge.lost { background:#efb657; }
.h3c-pic .h3c-badge { position:absolute; left:6px; top:6px; }
.h3c-tools { display:flex; gap:1px; }
.h3c-pic .h3c-tools { position:absolute; right:5px; top:4px; border-radius:6px;
  background:#161616e0; opacity:0; transition:opacity .12s; }
.h3c-card:hover .h3c-tools, .h3c-card:focus-within .h3c-tools { opacity:1; }
.h3c-text { padding:5px 6px 6px; display:flex; flex-direction:column; gap:1px; }
/* Plain text until you touch it: three boxed fields per card was most of what
   the eye had to get past to see the picture. */
.h3c-in { width:100%; box-sizing:border-box; min-width:0; height:20px;
  padding:0 4px; border:0; border-radius:4px; background:transparent;
  color:#b9b9b9; font:inherit; text-overflow:ellipsis; }
.h3c-in:hover { background:#353535; }
.h3c-in:focus { background:#161616; color:#fff; }
.h3c-in::placeholder { color:#7d7d7d; }
.h3c-in.name { color:#f2f2f2; font-weight:600; }
.h3c-in option { background:#222; color:#ddd; }

/* audio and video controls */
.h3c-line { display:flex; align-items:center; gap:5px; min-width:0; }
.h3c-media { padding:6px 7px 7px; display:flex; flex-direction:column; gap:6px; }
.h3c-play { flex:0 0 auto; width:30px; height:30px; border:0; border-radius:50%;
  display:grid; place-items:center; background:var(--k); color:#101010 !important; }
.h3c-play:hover { filter:brightness(1.15); }
.h3c-play svg { fill:currentColor; stroke:none; width:14px; height:14px; }
.h3c-bin { position:relative; flex:1 1 auto; height:40px; background:#161616;
  border-radius:5px; touch-action:none; cursor:pointer; user-select:none;
  margin:0 5px; }
.h3c-bin canvas { position:absolute; inset:0; width:100%; height:100%; }
.h3c-shade { position:absolute; top:0; bottom:0; background:#1a1a1ac8; }
.h3c-grip { position:absolute; top:0; bottom:0; width:14px; margin-left:-7px;
  cursor:ew-resize; }
.h3c-grip::after { content:""; position:absolute; left:5px; top:0; bottom:0;
  width:4px; border-radius:2px; background:#f2f2f2; }
.h3c-now { position:absolute; top:0; bottom:0; width:1px; background:#fff;
  pointer-events:none; }
.h3c-line .h3c-in.num { background:#1c1c1c; width:52px; flex:0 1 52px;
  text-align:center; appearance:textfield; -moz-appearance:textfield; }
.h3c-in.num::-webkit-inner-spin-button { display:none; }
.h3c-len { margin-left:auto; color:#d2d2d2; white-space:nowrap;
  font-variant-numeric:tabular-nums; }
.h3c-dim { color:#8d8d8d; }
.h3c-line input[type=range] { flex:1 1 auto; min-width:0; height:14px; margin:0;
  accent-color:var(--k); }
.h3c-sound { display:flex; align-items:center; gap:6px; cursor:pointer; }
.h3c-sound input { margin:0; accent-color:var(--k); }
.h3c-warn { color:#efb657; }

/* switched off: still here, out of the way */
.h3c-off { flex:0 0 auto; max-height:38%; overflow-y:auto; padding:7px 8px 8px;
  border-top:1px solid #303030; display:flex; flex-wrap:wrap; gap:5px;
  align-items:center; scrollbar-width:thin; }
.h3c-off > span { flex:1 0 100%; color:#8d8d8d; }
.h3c-tile { position:relative; border:0; padding:0; border-radius:5px;
  background:#111; overflow:hidden; cursor:pointer; width:46px; height:46px; opacity:.6; }
.h3c-tile:hover, .h3c-tile:focus-visible { opacity:1; }
.h3c-tile img { width:100%; height:100%; object-fit:cover; display:block; }
.h3c-tile.word { width:auto; max-width:100%; height:26px; padding:0 9px;
  display:flex; align-items:center; gap:6px; }
.h3c-tile.word span { overflow:hidden; text-overflow:ellipsis; white-space:nowrap; }
.h3c-tile.word svg { color:var(--k); flex:0 0 auto; }

.h3c-over { position:absolute; inset:0; display:none; place-items:center;
  background:#14202bd9; border:2px dashed var(--img); border-radius:8px;
  font-size:14px; font-weight:600; pointer-events:none; z-index:5;
  text-align:center; box-sizing:border-box; }
.h3c-wrap.hot .h3c-over, .h3c-wrap.busy .h3c-over { display:grid; }
.h3c-json { width:100%; height:100%; box-sizing:border-box; resize:none; border:0;
  border-radius:8px; padding:10px; background:#161616; color:#ddd;
  font:11px/1.5 ui-monospace,Consolas,monospace; }
@container (max-width: 520px) {
  .h3c-cols { display:flex; flex-direction:column; overflow-y:auto; }
  .h3c-col { flex:0 0 auto; }
  .h3c-list { overflow:visible; }
  .h3c-off { max-height:none; }
  .h3c-rail { flex:0 0 40px; flex-direction:row; }
}
`;

// Drawn here rather than typed as symbols: the glyphs for these come out of
// whatever font the machine has, at whatever size it likes.
const ICONS = {
  image: '<rect x="2" y="2.5" width="12" height="11" rx="2"/><circle cx="6" cy="6.3" r="1.2"/><path d="m3 12 3.6-3.4 2.2 1.9L11 8l3 3"/>',
  video: '<rect x="1.5" y="3.5" width="9" height="9" rx="2"/><path d="m10.5 7 4-2.3v6.6l-4-2.3z"/>',
  audio: '<path d="M2 6.5v3M5 4v8M8 2v12M11 5v6M14 6.8v2.4"/>',
  add: '<path d="M8 3v10M3 8h10"/>',
  swap: '<path d="M2.5 6.5A5.7 5.7 0 0 1 13 5M13.5 2v3.2h-3.2M13.5 9.5A5.7 5.7 0 0 1 3 11M2.5 14v-3.2h3.2"/>',
  off: '<path d="M8 2v5.5M4.6 4.2a5.2 5.2 0 1 0 6.8 0"/>',
  bin: '<path d="M2.5 4.5h11M6 4.500V2.500h4v2M4 4.500l.6 9h6.800l.6-9"/>',
  play: '<path d="M4.500 2.500v11l9-5.500z"/>',
  pause: '<path d="M4 2.500h3v11H4zM9 2.500h3v11H9z"/>',
};

function icon(name) {
  const box = document.createElement("span");
  box.innerHTML = `<svg viewBox="0 0 16 16" aria-hidden="true">${ICONS[name]}</svg>`;
  return box.firstChild;
}

function el(tag, className, ...children) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  node.append(...children.filter((c) => c !== null && c !== undefined));
  return node;
}

function iconButton(name, title, onClick) {
  const b = button("", title, onClick);
  b.className = "h3c-icon";
  b.setAttribute("aria-label", title);
  b.append(icon(name));
  return b;
}

function ensureStyle() {
  if (document.getElementById("h3c-style")) return;
  const el = document.createElement("style");
  el.id = "h3c-style";
  el.textContent = CSS;
  document.head.appendChild(el);
}

function button(label, title, onClick) {
  const b = document.createElement("button");
  b.className = "h3c-btn";
  b.textContent = label;
  if (title) b.title = title;
  b.onclick = (e) => { e.stopPropagation(); onClick(e); };
  return b;
}

function viewUrl(file) {
  const q = new URLSearchParams({
    filename: file, subfolder: "h3_planner", type: "input",
  });
  return api.apiURL("/view?" + q.toString());
}

const DROP_TEXT = "Drop to add. Images, video and audio sort themselves.";
// The card being dragged. dataTransfer cannot be read during dragover, so the
// type is the only thing a dragover can check and this carries the index.
const CARD_TYPE = "application/x-h3c-card";

// Which card is in the air: { board, index, kind }. dragover cannot read
// dataTransfer, and a card only belongs in its own section of its own board.
let inHand = null;

const clamp = (v, lo, hi) => Math.max(lo, Math.min(hi, v));
const round3 = (v) => Math.round(v * 1000) / 1000;

// Length, sound and waveform from the server: the browser cannot say whether
// an mp4 has a sound track, and cannot open an mkv or avi at all.
const infoCache = new Map();
function mediaInfo(file) {
  if (!infoCache.has(file)) {
    const job = api.fetchApi("/h3planner/media_info?file=" + encodeURIComponent(file))
      .then(async (r) => {
        const data = await r.json();
        if (data.error) throw new Error(data.error);
        return data;
      });
    job.catch(() => infoCache.delete(file));
    infoCache.set(file, job);
  }
  return infoCache.get(file);
}

// A dragged card is not a file, whatever the browser says: dragging a picture
// attaches the picture itself as "Files", so letting go of a card in the wrong
// section uploaded it again as a new reference.
function hasFiles(e) {
  return !hasCard(e) && [...(e.dataTransfer?.types || [])].includes("Files");
}

function hasCard(e) {
  return [...(e.dataTransfer?.types || [])].includes(CARD_TYPE);
}

function kindOf(name) {
  const ext = (name.split(".").pop() || "").toLowerCase();
  if (["png", "jpg", "jpeg", "webp", "bmp", "gif"].includes(ext)) return "image";
  if (["mp4", "mov", "mkv", "webm", "avi", "m4v"].includes(ext)) return "video";
  if (["mp3", "wav", "flac", "m4a", "ogg", "aac"].includes(ext)) return "audio";
  return "other";
}

function defaultKey(file) {
  return (String(file).split(".")[0] || "ref").slice(0, 24);
}

function pickFiles(multiple, then, kind) {
  const input = document.createElement("input");
  input.type = "file";
  input.multiple = multiple;
  input.accept = kind ? `${kind}/*` : "image/*,video/*,audio/*";
  input.onchange = () => input.files?.length && then([...input.files]);
  input.click();
}

function roleForKind(kind) {
  if (kind === "video") return "video";
  if (kind === "audio") return "audio";
  return "character";
}

// The section a card lives in. The file decides, not the role: a role can be
// wrong in a hand-edited list, a file's type cannot.
function sectionOf(entry) {
  const kind = kindOf(entry.file || "");
  if (kind !== "other") return kind;
  return ["video", "audio"].includes(entry.role) ? entry.role : "image";
}

class CastBoard {
  constructor(node, widget) {
    this.node = node;
    this.widget = widget;
    this.showJson = false;
    this.doc = { entries: [] };

    this.root = document.createElement("div");
    this.root.className = "h3c-wrap";
    this.chips = el("div", "h3c-chips");
    this.acts = el("div", "h3c-line");
    this.top = el("div", "h3c-top", this.chips, this.acts);
    this.grid = el("div", "h3c-body");
    this.over = el("div", "h3c-over", DROP_TEXT);
    this.root.append(this.top, this.grid);
    this.root.addEventListener("wheel", (e) => this.onWheel(e), { passive: false });
    this.wirePan();

    this.wireDropTarget();
    this.read();
    this.render();
  }

  /* ---- persistence ---- */

  read() {
    try {
      const parsed = JSON.parse(this.widget?.value || "{}");
      this.doc = parsed && typeof parsed === "object" ? parsed : {};
      if (!Array.isArray(this.doc.entries)) this.doc.entries = [];
      this.parseError = null;
    } catch (e) {
      this.parseError = e.message;
      this.doc = { entries: [] };
    }
  }

  write() {
    if (!this.widget) return;
    this.widget.value = JSON.stringify(this.doc, null, 1);
    this.node.graph?.setDirtyCanvas(true, true);
    if (this.widget.callback) {
      try { this.widget.callback(this.widget.value); } catch (e) {}
    }
  }

  /* ---- tags ---- */

  // Numbered per kind, in card order — reorder the board and the tags follow.
  // A video whose sound is in use takes an <Audio N> ahead of every audio
  // card, because that is how the H3 sampler labels them. Mirrors
  // number_audio in nodes_cast.py.
  tagsFor() {
    const counters = { Subject: 0, Picture: 0, Video: 0, Audio: 0 };
    counters.Audio = this.soundCards().length;
    return this.doc.entries.map((entry) => {
      if (entry.disabled) return "";
      const kind = ROLE_TAGS[entry.role] || "Picture";
      counters[kind] += 1;
      return `<${kind} ${counters[kind]}>`;
    });
  }

  // Videos whose sound is wired out, in card order.
  soundCards() {
    return this.doc.entries
      .filter((e) => !e.disabled && sectionOf(e) === "video")
      .slice(0, MAX_VIDEO_SLOTS)
      .filter((e) => e.sound);
  }

  // 1-based place among the enabled cards of the same section.
  slotInSection(index) {
    const kind = sectionOf(this.doc.entries[index]);
    return this.doc.entries.slice(0, index + 1)
      .filter((e) => !e.disabled && sectionOf(e) === kind).length;
  }

  /* ---- uploads ---- */

  wireDropTarget() {
    // The whole board takes files. stopPropagation matters: ComfyUI's own
    // document-level drop handler would otherwise also get the file and try
    // to open it as a workflow, or add a Load Image node under the board.
    const stop = (e) => { e.preventDefault(); e.stopPropagation(); };
    let depth = 0;
    const hot = (on) => this.root.classList.toggle("hot", on);
    this.root.addEventListener("dragenter", (e) => {
      // Say yes on the way in, not only while hovering: a card flicked into
      // place is let go before the first dragover, and went nowhere.
      const spot = hasCard(e) && e.target.closest?.(".h3c-col");
      if (spot && this.accepts(e, spot.dataset.kind)) { stop(e); return; }
      if (!hasFiles(e)) return;
      stop(e); depth++; hot(true);
    });
    this.root.addEventListener("dragover", (e) => {
      if (!hasFiles(e)) return;
      stop(e);
      e.dataTransfer.dropEffect = "copy";
    });
    this.root.addEventListener("dragleave", (e) => {
      if (!hasFiles(e)) return;
      stop(e);
      depth = Math.max(0, depth - 1);
      if (!depth) hot(false);
    });
    this.root.addEventListener("drop", (e) => {
      if (hasCard(e)) stop(e);
      if (!hasFiles(e)) return;
      stop(e); depth = 0; hot(false);
      const files = [...(e.dataTransfer?.files || [])];
      if (files.length) this.upload(files);
    });
  }

  // One file to input/h3_planner/. Returns the route's reply, or throws with
  // the reason so the caller can name the file that failed.
  async uploadOne(file) {
    const body = new FormData();
    body.append("file", file, file.name);
    const resp = await api.fetchApi("/h3planner/upload", { method: "POST", body });
    const data = await resp.json();
    if (data.error) throw new Error(data.error);
    return data;
  }

  async upload(files) {
    this.over.textContent = `Adding ${files.length} file${files.length > 1 ? "s" : ""}…`;
    this.root.classList.add("busy");
    let added = 0, failed = [];
    for (const file of files) {
      try {
        const data = await this.uploadOne(file);
        this.doc.entries.push({
          key: defaultKey(data.file),
          role: roleForKind(data.kind),
          note: "",
          file: data.file,
        });
        added++;
      } catch (err) {
        failed.push(`${file.name}: ${err.message || err}`);
      }
    }
    this.over.textContent = DROP_TEXT;
    this.root.classList.remove("busy");
    if (added) this.write();
    this.render();
    if (failed.length) alert("Some references did not upload:\n" + failed.join("\n"));
  }

  /* ---- editing ---- */

  // Put card `from` before the card now at `to` (to = length means the end),
  // switched on or off. Tags renumber from card order, so this does too.
  place(from, to, on) {
    const n = this.doc.entries.length;
    if (!Number.isInteger(from) || from < 0 || from >= n) return;
    to = clamp(to, 0, n);
    const entry = this.doc.entries[from];
    const stays = to === from || to === from + 1;
    if (stays && !entry.disabled === on) return;
    if (on) delete entry.disabled; else entry.disabled = true;
    if (!stays) {
      this.doc.entries.splice(from, 1);
      this.doc.entries.splice(to > from ? to - 1 : to, 0, entry);
    }
    this.write();
    this.render();
  }

  // New file, same card: the tag, role and note stay, so every prompt that
  // says <Picture 2> still means this slot. Trim, speed and sound were chosen
  // for the old file and are dropped. A key that was only the old filename follows the
  // new one; a key the user typed is kept.
  replace(i) {
    const entry = this.doc.entries[i];
    if (!entry) return;
    pickFiles(false, async ([file]) => {
      try {
        const data = await this.uploadOne(file);
        const before = kindOf(entry.file || "");
        if (!entry.key || entry.key === defaultKey(entry.file || "")) {
          entry.key = defaultKey(data.file);
        }
        entry.file = data.file;
        delete entry.start;
        delete entry.end;
        delete entry.speed;
        // The new clip may have no sound at all, so this is asked again.
        delete entry.sound;
        // An image swapped for audio cannot keep "character"; render() would
        // pick the first legal role anyway, this just does it before saving.
        if (data.kind !== before) entry.role = roleForKind(data.kind);
        this.write();
        this.render();
      } catch (err) {
        alert(`${file.name} did not upload: ${err.message || err}`);
      }
    });
  }

  remove(i) {
    const e = this.doc.entries[i];
    if (!confirm(`Remove ${e.key || e.file} from the cast?\n\nThe uploaded file stays in input/h3_planner/.`))
      return;
    this.doc.entries.splice(i, 1);
    this.write();
    this.render();
  }

  /* ---- rendering ---- */

  render() {
    this.renderTop();
    this.renderBody();
  }

  /* What reaches the sampler, in order. Six cards that were switched off used
     to look much the same as the two that were on; this says it in one line,
     and a click copies the tag for a prompt. */
  renderTop() {
    const tags = this.tagsFor();
    const chips = [];
    const chip = (kind, tag, name) => {
      const words = tag.slice(1, -1);
      const label = el("b", "", words);
      const c = el("button", "h3c-chip", label, el("span", "", name));
      c.dataset.kind = kind;
      c.title = `${tag} is ${name}. Click to copy the tag.`;
      c.onclick = () => {
        navigator.clipboard?.writeText(tag);
        label.textContent = "Copied";
        setTimeout(() => { label.textContent = words; }, 900);
      };
      chips.push(c);
    };
    for (const kind of ["image", "video"]) {
      this.doc.entries.forEach((e, i) => {
        if (!e.disabled && sectionOf(e) === kind) chip(kind, tags[i], e.key || e.role);
      });
    }
    this.soundCards().forEach((e, n) =>
      chip("audio", `<Audio ${n + 1}>`, `sound of ${e.key || "video"}`));
    this.doc.entries.forEach((e, i) => {
      if (!e.disabled && sectionOf(e) === "audio") chip("audio", tags[i], e.key || e.role);
    });
    if (!chips.length) {
      chips.push(el("div", "h3c-say", this.doc.entries.length
        ? "Every reference is switched off. Click one to switch it on."
        : "Drop images, video or audio anywhere on the board."));
    }
    this.chips.replaceChildren(...chips);

    const copy = button("Copy all", "Copy every tag with its name and note, ready to paste into a prompt", () => {
      const lines = this.doc.entries.map((e, i) =>
        e.disabled ? null : `${tags[i]} = ${e.key} (${e.role})${e.note ? "; " + e.note : ""}`)
        .concat(this.soundCards().map((e, n) =>
          `<Audio ${n + 1}> = the sound of ${tags[this.doc.entries.indexOf(e)]}`))
        .filter(Boolean).join("\n");
      navigator.clipboard?.writeText(lines);
      copy.textContent = "Copied";
      setTimeout(() => { copy.textContent = "Copy all"; }, 900);
    });
    const json = button("JSON", "Show the card list as text", () => {
      this.showJson = !this.showJson;
      this.render();
    });
    json.classList.toggle("on", this.showJson);
    this.acts.replaceChildren(copy, json);
  }

  renderBody() {
    // A list that will not parse is shown as text: the text is the thing to fix.
    if (this.showJson || this.parseError) {
      const box = el("textarea", "h3c-json");
      box.value = this.widget?.value || "";
      box.spellcheck = false;
      box.onchange = () => {
        this.widget.value = box.value;
        this.read();
        this.render();
      };
      const bits = [box];
      if (this.parseError) {
        const warn = el("div", "h3c-warn",
          "The card list is not valid JSON: " + this.parseError);
        warn.style.cssText = "position:absolute;right:14px;top:10px";
        bits.push(warn);
      }
      this.grid.replaceChildren(...bits, this.over);
      return;
    }

    // A role that cannot belong to its file is corrected before anything is
    // numbered, or this pass would show tags the next one changes.
    for (const e of this.doc.entries) {
      const kind = sectionOf(e);
      const allowed = kind === "image" ? IMAGE_ROLES : [kind];
      if (!allowed.includes(e.role)) e.role = allowed[0];
    }

    const tags = this.tagsFor();
    const cols = el("div", "h3c-cols");
    const bare = !this.doc.entries.length;
    const widths = [];
    const lists = {};
    for (const section of SECTIONS) {
      const mine = this.doc.entries
        .map((entry, i) => ({ entry, i }))
        .filter(({ entry }) => sectionOf(entry) === section.kind);
      const browse = () => pickFiles(true, (files) => this.upload(files), section.kind);
      if (!mine.length) {
        const rail = el("button", "h3c-rail", icon(section.kind),
                        el("span", "", bare ? section.empty : section.title));
        rail.dataset.kind = section.kind;
        rail.title = `Add ${section.title.toLowerCase()}`;
        rail.onclick = browse;
        cols.append(rail);
        widths.push(bare ? "minmax(0,1fr)" : "72px");
        continue;
      }
      const on = mine.filter(({ entry }) => !entry.disabled);
      const off = mine.filter(({ entry }) => entry.disabled);
      widths.push(!on.length ? "minmax(0,.55fr)"
        : section.kind === "image" ? "minmax(0,1.6fr)" : "minmax(0,1fr)");
      const count = el("span", on.length > section.limit ? "over" : "",
                       `${on.length} of ${section.limit}`);
      count.title = `This node has ${section.limit} ${section.kind} outputs`;
      const head = el("div", "h3c-head", icon(section.kind),
        el("b", "", section.title), count,
        iconButton("add", `Add ${section.title.toLowerCase()}`, browse));
      const list = el("div", "h3c-list");
      list.dataset.kind = section.kind;
      // Few pictures, bigger pictures.
      list.style.setProperty("--card",
        on.length <= 2 ? "210px" : on.length <= 4 ? "168px" : "132px");
      for (const { entry, i } of on) {
        list.append(section.kind === "image"
          ? this.imageCard(entry, i, tags[i])
          : this.mediaCard(entry, i, tags[i], section.kind));
      }
      if (!on.length) {
        list.append(el("div", "h3c-none", "All switched off. Click one below to use it."));
      }
      const col = el("div", "h3c-col", head, list,
                     off.length ? this.offTray(off, section.kind) : null);
      col.dataset.kind = section.kind;
      this.wireListDrop(col, section.kind);
      cols.append(col);
      lists[section.kind] = list;
    }
    cols.style.gridTemplateColumns = widths.join(" ");
    this.grid.replaceChildren(cols, this.over);

    // A rebuild must not throw a list back to its top under the pointer.
    this.scrolls ??= {};
    for (const [kind, list] of Object.entries(lists)) {
      list.scrollTop = this.scrolls[kind] || 0;
      list.addEventListener("scroll", () => { this.scrolls[kind] = list.scrollTop; });
    }
  }

  /* ---- cards ---- */

  badge(index, tag, kind) {
    const slot = this.slotInSection(index);
    const limit = SECTIONS.find((x) => x.kind === kind).limit;
    const entry = this.doc.entries[index];
    if (slot > limit) {
      const b = el("span", "h3c-badge lost", "No output left");
      b.title = `This node has ${limit} ${kind} outputs. Switch another one off to use this.`;
      return b;
    }
    const b = el("span", "h3c-badge", tag.slice(1, -1));
    b.title = `Comes out of ${kind}_${slot}` +
      (kind === "video" && entry.sound ? ` and video_audio_${slot}` : "");
    return b;
  }

  tools(entry, i) {
    return el("div", "h3c-tools",
      iconButton("swap", "Replace the file. The tag, role and note stay.", () => this.replace(i)),
      iconButton("off", "Switch off. It stays on the board but not in the cast.", () => {
        entry.disabled = true;
        this.write();
        this.render();
      }),
      iconButton("bin", "Remove from the board", () => this.remove(i)));
  }

  nameField(entry) {
    const name = el("input", "h3c-in name");
    name.value = entry.key || "";
    name.placeholder = "name";
    name.title = entry.file || "";
    name.onchange = () => {
      entry.key = name.value.trim();
      this.write();
      this.renderTop();
    };
    return name;
  }

  noteField(entry) {
    const note = el("input", "h3c-in");
    note.value = entry.note || "";
    note.placeholder = "Add a note";
    note.title = entry.note || "Tell the planner something about this reference";
    note.onchange = () => { entry.note = note.value; this.write(); };
    return note;
  }

  imageCard(entry, i, tag) {
    const pic = el("div", "h3c-pic");
    if (entry.file) {
      const img = el("img");
      img.src = viewUrl(entry.file);
      img.loading = "lazy";
      img.alt = entry.key || entry.file;
      // The card is what moves. A draggable picture also carries its file,
      // which ComfyUI would open if the card were let go over the canvas.
      img.draggable = false;
      pic.append(img);
    }
    pic.append(this.badge(i, tag, "image"), this.tools(entry, i));

    const role = el("select", "h3c-in");
    for (const r of IMAGE_ROLES) {
      const o = el("option", "", r.replace("_", " "));
      o.value = r;
      role.append(o);
    }
    role.value = entry.role;
    role.title = "What this picture is for. Every image is tagged <Picture N>; " +
      "the people and objects inside it get <Subject N> from the prompt analysis.";
    role.onchange = () => { entry.role = role.value; this.write(); };

    const card = el("div", "h3c-card", pic,
      el("div", "h3c-text", this.nameField(entry), role, this.noteField(entry)));
    card.dataset.kind = "image";
    this.wireCardDrag(card, i);
    return card;
  }

  // Switched off: a thumbnail that comes back with a click, or lands in a
  // chosen place when dragged up among the cards.
  offTray(off, kind) {
    const tray = el("div", "h3c-off", el("span", "", `Switched off · ${off.length}`));
    tray.dataset.kind = kind;
    for (const { entry, i } of off) {
      // Not a <button>: browsers will not start a drag from one.
      const tile = el("div", "h3c-tile");
      tile.tabIndex = 0;
      tile.setAttribute("role", "button");
      tile.onkeydown = (e) => {
        if (e.key !== "Enter" && e.key !== " ") return;
        e.preventDefault(); e.stopPropagation();
        this.place(i, i, true);
      };
      const name = entry.key || entry.file || entry.role;
      if (kind === "image" && entry.file) {
        const img = el("img");
        img.src = viewUrl(entry.file);
        img.loading = "lazy";
        img.alt = name;
        img.draggable = false;
        tile.append(img);
      } else {
        tile.classList.add("word");
        tile.append(icon(kind), el("span", "", name));
      }
      tile.title = `${name}: click to switch on, or drag it among the cards`;
      tile.onclick = () => this.place(i, i, true);
      this.wireDrag(tile, i, kind);
      tray.append(tile);
    }
    tray.addEventListener("dragover", (e) => {
      if (!this.accepts(e, kind)) return;
      e.preventDefault(); e.stopPropagation();
      e.dataTransfer.dropEffect = "move";
    });
    tray.addEventListener("drop", (e) => {
      if (!this.accepts(e, kind)) return;
      e.preventDefault(); e.stopPropagation();
      this.place(inHand.index, inHand.index, false);
    });
    return tray;
  }

  /* ---- dragging ---- */

  // Anywhere in a section that is not a card: a card dropped there goes last.
  wireListDrop(list, kind) {
    list.addEventListener("dragover", (e) => {
      if (!this.accepts(e, kind)) return;
      e.preventDefault(); e.stopPropagation();
      e.dataTransfer.dropEffect = "move";
    });
    list.addEventListener("drop", (e) => {
      if (!this.accepts(e, kind)) return;
      e.preventDefault(); e.stopPropagation();
      this.place(inHand.index, this.doc.entries.length, true);
    });
  }

  accepts(e, kind) {
    return hasCard(e) && inHand?.board === this && inHand.kind === kind;
  }

  /* Draggable only while the pointer is down on a picture or blank space: a
     draggable ancestor stops text being selected in the name and note boxes,
     and a drag starting on a trim handle would carry the card off instead. */
  wireDrag(card, i, kind) {
    const interactive = "input, select, textarea, label, .h3c-bin, button";
    card.addEventListener("pointerdown", (e) => {
      const hit = e.target.closest(interactive);
      card.draggable = !hit || hit === card;
    });
    card.addEventListener("dragstart", (e) => {
      if (!card.draggable) return;
      e.stopPropagation();
      e.dataTransfer.setData(CARD_TYPE, String(i));
      e.dataTransfer.effectAllowed = "move";
      inHand = { board: this, index: i, kind };
      card.classList.add("dragging");
    });
    card.addEventListener("dragend", () => {
      inHand = null;
      card.draggable = false;
      card.classList.remove("dragging");
      for (const c of this.grid.querySelectorAll(".h3c-card")) {
        c.classList.remove("ins-before", "ins-after");
      }
    });
  }

  wireCardDrag(card, i) {
    const kind = sectionOf(this.doc.entries[i]);
    this.wireDrag(card, i, kind);
    const after = (e) => {
      const r = card.getBoundingClientRect();
      return e.clientX > r.left + r.width / 2;
    };
    card.addEventListener("dragover", (e) => {
      if (!this.accepts(e, kind)) return;
      e.preventDefault(); e.stopPropagation();
      e.dataTransfer.dropEffect = "move";
      const a = after(e);
      card.classList.toggle("ins-after", a);
      card.classList.toggle("ins-before", !a);
    });
    card.addEventListener("dragleave", () => {
      card.classList.remove("ins-before", "ins-after");
    });
    card.addEventListener("drop", (e) => {
      if (!this.accepts(e, kind)) return;
      e.preventDefault(); e.stopPropagation();
      this.place(inHand.index, after(e) ? i + 1 : i, true);
    });
  }

  /* ---- audio and video ---- */

  /* Player, waveform, trim handles and speed for one audio or video card.

     Stored on the entry as plain numbers and applied by ffmpeg when the node
     runs, so what the sampler gets is what plays here. start and end are
     seconds in the FILE; speed applies to what is between them. Blank means
     "from the start", "to the end" and 1x.

     Nothing in here calls render(): rebuilding the card would replace the
     player and stop the sound every time a handle moved. */
  mediaCard(entry, i, tag, kind) {
    const card = el("div", "h3c-card");
    card.dataset.kind = kind;
    const player = el(kind);
    player.preload = "metadata";
    if (entry.file) player.src = viewUrl(entry.file);

    let info = null;
    const total = () => info?.duration ||
      (isFinite(player.duration) ? player.duration : 0) || 0;
    const from = () => entry.start || 0;
    const to = () => Math.min(entry.end || Infinity, total() || Infinity);
    const speed = () => entry.speed || 1;

    const play = el("button", "h3c-play", icon("play"));
    const toggle = () => {
      if (player.paused) player.play().catch(() => {
        length.textContent = "this browser cannot play the file";
      });
      else player.pause();
    };
    play.onclick = toggle;
    const face = () => {
      play.replaceChildren(icon(player.paused ? "play" : "pause"));
      play.title = player.paused ? "Play the trimmed part" : "Pause";
      play.setAttribute("aria-label", play.title);
    };

    const bin = el("div", "h3c-bin");
    bin.title = "Drag the white handles to trim. Click to move the player.";
    const wave = el("canvas");
    const left = el("div", "h3c-shade"), right = el("div", "h3c-shade");
    left.style.left = "0"; right.style.right = "0";
    const now = el("div", "h3c-now");
    const gripIn = el("div", "h3c-grip"), gripOut = el("div", "h3c-grip");
    gripIn.title = "Start here"; gripOut.title = "End here";
    bin.append(wave, left, right, now, gripIn, gripOut);

    const box = (key, placeholder, title) => {
      const input = el("input", "h3c-in num");
      input.type = "number"; input.step = "0.01"; input.min = "0";
      input.placeholder = placeholder; input.title = title;
      input.onchange = () => { setPoint(key, parseFloat(input.value)); commit(); };
      return input;
    };
    const inBox = box("start", "start", "Start here, in seconds. Blank means the start of the file.");
    const outBox = box("end", "end", "End here, in seconds. Blank means the end of the file.");

    // A trim is never shorter than this, or the handles land on each other
    // and neither can be picked up again.
    const GAP = 0.1;
    const setPoint = (key, value) => {
      const len = total();
      if (key === "start") {
        const max = (isFinite(to()) ? to() : value + GAP) - GAP;
        value = round3(clamp(value || 0, 0, Math.max(0, max)));
        if (value > 0) entry.start = value; else delete entry.start;
      } else if (!isFinite(value) || value <= 0 || (len && value >= len - 0.005)) {
        delete entry.end;
      } else {
        entry.end = round3(Math.max(value, from() + GAP));
        if (len && entry.end >= len) delete entry.end;
      }
    };
    const commit = () => { this.write(); show(); };

    const slider = el("input");
    slider.type = "range"; slider.min = "0.5"; slider.max = "2"; slider.step = "0.05";
    slider.title = "Playback speed. Voices keep their normal pitch.";
    slider.setAttribute("aria-label", "Playback speed");
    slider.oninput = () => {
      const v = round3(parseFloat(slider.value));
      if (v === 1) delete entry.speed; else entry.speed = v;
      show();
    };
    slider.onchange = commit;
    const rate = el("span", "h3c-len");
    const reset = button("Reset", "Use the whole file at normal speed", () => {
      delete entry.start; delete entry.end; delete entry.speed;
      commit();
    });

    const length = el("span", "h3c-len");
    const warn = el("div", "h3c-warn");
    warn.hidden = true;

    const show = () => {
      const len = total();
      const a = len ? clamp(from() / len, 0, 1) * 100 : 0;
      const b = len ? clamp(to() / len, 0, 1) * 100 : 100;
      left.style.width = a + "%";
      right.style.width = (100 - b) + "%";
      gripIn.style.left = a + "%";
      gripOut.style.left = b + "%";
      inBox.value = entry.start ?? "";
      outBox.value = entry.end ?? "";
      slider.value = speed();
      rate.textContent = `${speed()}x`;
      reset.style.visibility =
        entry.start || entry.end || entry.speed ? "visible" : "hidden";
      player.defaultPlaybackRate = player.playbackRate = speed();
      if (!len) { length.textContent = "reading…"; return; }
      const kept = Math.max(0, to() - from());
      const plays = kept / speed();
      length.textContent = kept < len - 0.01 || speed() !== 1
        ? `${plays.toFixed(2)}s of ${len.toFixed(2)}s` : `${len.toFixed(2)}s`;
      length.title = speed() === 1 ? "How long it runs"
        : `${kept.toFixed(2)}s at ${speed()}x runs ${plays.toFixed(2)}s`;
      const cap = info?.max_video_seconds;
      const said = [];
      if (kind === "video" && cap && plays > cap + 0.01) {
        said.push(`Only the first ${cap}s reach the sampler. Trim to choose which.`);
      }
      if (from() >= len) said.push("The trim starts after the file ends.");
      warn.textContent = said.join(" ");
      warn.hidden = !said.length;
    };

    const draw = () => {
      const w = wave.width = 600, h = wave.height = 80;
      const g = wave.getContext("2d");
      g.clearRect(0, 0, w, h);
      const peaks = info?.peaks || [];
      if (!peaks.length) return;
      g.fillStyle = kind === "video" ? "#c792ea" : "#5fd3a5";
      const step = w / peaks.length;
      peaks.forEach((p, n) => {
        const tall = Math.max(2, p * (h - 10));
        g.fillRect(n * step, (h - tall) / 2, Math.max(1, step - 0.6), tall);
      });
    };

    // Positions come from the bar's on-screen rectangle, so they hold at any
    // canvas zoom.
    const secondsAt = (e) => {
      const r = bin.getBoundingClientRect();
      return clamp((e.clientX - r.left) / r.width, 0, 1) * total();
    };
    const drag = (part, move, done) => part.addEventListener("pointerdown", (e) => {
      if (e.button !== 0 || !total()) return;
      e.preventDefault(); e.stopPropagation();
      part.setPointerCapture(e.pointerId);
      move(e);
      const onMove = (ev) => move(ev);
      const onUp = () => {
        part.removeEventListener("pointermove", onMove);
        part.removeEventListener("pointerup", onUp);
        part.removeEventListener("pointercancel", onUp);
        done?.();
      };
      part.addEventListener("pointermove", onMove);
      part.addEventListener("pointerup", onUp);
      part.addEventListener("pointercancel", onUp);
    });
    drag(gripIn, (e) => {
      setPoint("start", secondsAt(e)); show(); player.currentTime = from();
    }, commit);
    drag(gripOut, (e) => { setPoint("end", secondsAt(e)); show(); }, commit);
    drag(bin, (e) => { player.currentTime = secondsAt(e); });

    // Play covers the trimmed part only, then rests at its start.
    player.addEventListener("play", () => {
      face();
      if (player.currentTime < from() - 0.02 || player.currentTime >= to() - 0.02) {
        player.currentTime = from();
      }
      const tick = () => {
        if (!player.isConnected) { player.pause(); return; }
        follow();
        if (!player.paused) requestAnimationFrame(tick);
      };
      requestAnimationFrame(tick);
    });
    const follow = () => {
      const len = total();
      // Checked here as well as on every frame: a page in the background
      // draws no frames, and the sound ran on past the end of the trim.
      if (!player.paused && player.currentTime >= to()) {
        player.pause();
        player.currentTime = from();
      }
      now.style.left = (len ? clamp(player.currentTime / len, 0, 1) * 100 : 0) + "%";
    };
    player.addEventListener("pause", face);
    player.addEventListener("seeked", follow);
    player.addEventListener("loadedmetadata", show);

    const panel = el("div", "h3c-media");
    if (kind === "video") {
      player.title = "Click to play, double-click for full screen";
      player.onclick = toggle;
      player.ondblclick = () => player.requestFullscreen?.();
      card.append(el("div", "h3c-pic", player, this.badge(i, tag, kind), this.tools(entry, i)));
      panel.append(this.nameField(entry));
    } else {
      player.style.display = "none";
      card.append(player);
      panel.append(el("div", "h3c-line", this.badge(i, tag, kind),
                      this.nameField(entry), this.tools(entry, i)));
    }
    panel.append(
      el("div", "h3c-line", play, bin),
      ...(kind === "video" ? [this.soundRow(entry)] : []),
      el("div", "h3c-line", inBox, el("span", "h3c-dim", "to"), outBox, length),
      el("div", "h3c-line", el("span", "h3c-dim", "Speed"), slider, rate, reset),
      warn, this.noteField(entry));
    card.append(panel);
    this.wireCardDrag(card, i);
    face();
    show();
    if (entry.file) {
      mediaInfo(entry.file).then((data) => {
        info = data;
        draw(); show();
      }).catch((err) => {
        if (!total()) {
          length.textContent = "cannot read this file";
          length.title = err.message;
        }
      });
    }
    return card;
  }

  /* A video's own sound. Off until asked for: turning it on adds an <Audio N>
     to the cast, which every prompt then has to account for. */
  soundRow(entry) {
    const tick = el("input");
    tick.type = "checkbox";
    tick.checked = !!entry.sound;
    const n = this.soundCards().indexOf(entry) + 1;
    const text = el("span", "", entry.sound && n ? `Use sound, as Audio ${n}` : "Use sound");
    const label = el("label", "h3c-sound", tick, text);
    label.title = "Sends this video's sound out of the video_audio output under " +
      "its video output. H3 numbers a video's sound before the audio cards, so " +
      "turning this on moves their Audio tags along by one.";
    tick.onchange = () => {
      if (tick.checked) entry.sound = true; else delete entry.sound;
      this.write();
      this.render();
    };
    // The server knows whether there is any sound; until it answers, allow it.
    mediaInfo(entry.file).then((info) => {
      if (info.has_audio) return;
      tick.disabled = true;
      text.textContent = "This video has no sound";
      if (entry.sound) { delete entry.sound; this.write(); this.render(); }
    }).catch(() => {});
    return label;
  }

  /* ---- fitting around the sockets ---- */

  /* The wheel belongs to the canvas unless a list here can really scroll.
     Otherwise zooming stops the moment the pointer crosses the board, and a
     board that fills the screen cannot be zoomed back out of. */
  // Middle mouse pans the canvas, as it does over any other node. The board
  // covers the canvas, so the drag has to be handed on. Caught on the way down,
  // before a card, slider or trim handle can take it.
  wirePan() {
    const pass = (type, mine, method) => this.root.addEventListener(type, (e) => {
      if (!mine(e) || !app.canvas) return;
      e.preventDefault();
      e.stopPropagation();
      app.canvas[method](e);
    }, true);
    pass("pointerdown", (e) => e.button === 1, "processMouseDown");
    pass("pointermove", (e) => (e.buttons & 4) === 4, "processMouseMove");
    pass("pointerup", (e) => e.button === 1, "processMouseUp");
    // Otherwise Windows browsers start their own autoscroll over a list.
    this.root.addEventListener("mousedown", (e) => {
      if (e.button === 1) e.preventDefault();
    }, true);
  }

  onWheel(e) {
    if (!e.ctrlKey && !e.metaKey) {
      for (let p = e.target; p && p !== this.root; p = p.parentElement) {
        if (p.scrollHeight <= p.clientHeight + 1) continue;
        if (!/auto|scroll/.test(getComputedStyle(p).overflowY)) continue;
        const room = e.deltaY > 0
          ? p.scrollTop + p.clientHeight < p.scrollHeight - 1 : p.scrollTop > 0;
        if (room) return;
      }
    }
    const target = app.canvas?.canvas;
    if (!target) return;
    e.preventDefault();
    e.stopPropagation();
    target.dispatchEvent(new WheelEvent("wheel", {
      deltaX: e.deltaX, deltaY: e.deltaY, deltaMode: e.deltaMode,
      clientX: e.clientX, clientY: e.clientY, ctrlKey: e.ctrlKey,
      shiftKey: e.shiftKey, altKey: e.altKey, metaKey: e.metaKey,
      bubbles: true, cancelable: true,
    }));
  }

  // The top strip is as tall as the input sockets beside it, which grow as
  // they are connected. Called on every layout, so it must stay cheap.
  fitSockets() {
    const flat = !!globalThis.LiteGraph?.vueNodesMode;
    // Each growing family also has a parent input ("ref_images" beside
    // "ref_images.ref_image_0") that is never drawn.
    const slots = (this.node.inputs || []).filter((s) => !s.widget);
    const rows = slots.filter(
      (s) => !slots.some((o) => o.name.startsWith(s.name + "."))).length;
    const top = flat ? 52 : clamp(rows * 20 + 2, 52, 400);
    if (flat === this.flat && top === this.topHeight) return;
    this.flat = flat;
    this.topHeight = top;
    this.root.classList.toggle("flat", flat);
    this.root.style.setProperty("--top", top + "px");
  }

  // The card list lives in this widget; the board is its editor.
  hideWidget() {
    if (!this.widget) return;
    this.widget.hidden = true;
    this.widget.computeSize = () => [0, -4];
    const box = this.widget.element || this.widget.inputEl;
    if (box) box.style.display = "none";
  }
}

/* Repoint the wires of a workflow saved before video_audio_N existed.

   Links are saved by output POSITION. Putting video_audio_1 under video_1
   moved video_2 to video_4 and report down, so an old file's report wire
   would have come back plugged into a video. The saved node still carries the
   names its positions had, and those say where each wire was meant to go.

   `names` is what the running server offers, so a page that is newer than the
   server leaves the file alone. Returns how many boards were changed. */
export function repointOutputs(graphData, names) {
  if (!names?.includes("video_audio_1")) return 0;
  let changed = 0;
  const graphs = [graphData, ...(graphData?.definitions?.subgraphs || [])];
  for (const graph of graphs) {
    for (const node of graph?.nodes || []) {
      if (node.type !== "H3PlannerCastBoard") continue;
      const old = (node.outputs || []).map((o) => o.name);
      if (!old.length || old.includes("video_audio_1")) continue;
      if (!old.every((n) => names.includes(n))) continue;
      const moved = old.map((n) => names.indexOf(n));
      for (const link of graph.links || []) {
        // Two shapes: an array in the main graph, an object in a subgraph.
        if (Array.isArray(link)) {
          if (link[1] === node.id) link[2] = moved[link[2]] ?? link[2];
        } else if (link?.origin_id === node.id) {
          link.origin_slot = moved[link.origin_slot] ?? link.origin_slot;
        }
      }
      const saved = node.outputs;
      node.outputs = names.map((name) => {
        const at = old.indexOf(name);
        if (at >= 0) return { ...saved[at], slot_index: names.indexOf(name) };
        return { name, type: "AUDIO", links: null };
      });
      changed++;
    }
  }
  return changed;
}

let outputNames = null;

app.registerExtension({
  name: "h3planner.castboard",

  async beforeConfigureGraph(graphData) {
    try {
      const n = repointOutputs(graphData, outputNames);
      if (n) console.log(`[H3Planner] ${n} Cast Board(s) moved to the new output order`);
    } catch (e) {
      console.error("[H3Planner] could not update the Cast Board's wires", e);
    }
  },

  async beforeRegisterNodeDef(nodeType, nodeData) {
    if (nodeData?.name !== "H3PlannerCastBoard") return;
    outputNames = nodeData.output_name || null;

    const onCreated = nodeType.prototype.onNodeCreated;
    nodeType.prototype.onNodeCreated = function () {
      const r = onCreated?.apply(this, arguments);
      ensureStyle();
      try {
        const widget = this.widgets?.find((w) => w.name === "cast_json");
        const board = new CastBoard(this, widget);
        this.h3cBoard = board;
        const dom = this.addDOMWidget("h3c_board", "div", board.root,
                                      { serialize: false, hideOnZoom: false, margin: 8 });
        // Beside the sockets instead of under them. 22 outputs stacked above
        // the board left most of the node empty.
        this.widgets_start_y = 0;
        const MIN_BODY = 320;
        // Saved as an empty value otherwise: frontend 1.59 ignores
        // options.serialize and reads widget.serialize.
        dom.serialize = false;
        if (typeof dom.computeLayoutSize === "function") {
          // The minimum only; the frontend hands the board whatever height
          // the node has left, growing and shrinking with it. The old
          // computeSize ("all the space below me") was also read as the
          // node's minimum, so the node could only ever grow.
          dom.computeLayoutSize = () => {
            board.fitSockets();
            return { minHeight: MIN_BODY, minWidth: 420 };
          };
        } else {
          dom.computeSize = (width) => [width, MIN_BODY];
        }
        // Tall enough for the last output socket.
        const minH = Math.max(MIN_BODY, (this.outputs?.length || 22) * 20 + 14);
        this.size = [Math.max(this.size[0], 960), Math.max(this.size[1], 560)];
        const onResize = this.onResize;
        this.onResize = function (size) {
          // The sections stack when there is little room, so a narrow node is a legitimate
          // shape rather than a broken one.
          size[0] = Math.max(size[0], 460);
          size[1] = Math.max(size[1], minH);
          onResize?.call(this, size);
        };
        board.hideWidget();
        board.fitSockets();
      } catch (e) {
        console.error("[H3Planner] cast board failed, JSON widget still works", e);
      }
      return r;
    };

    const onConfigure = nodeType.prototype.onConfigure;
    nodeType.prototype.onConfigure = function () {
      const r = onConfigure?.apply(this, arguments);
      setTimeout(() => {
        try { this.h3cBoard?.read(); this.h3cBoard?.render(); } catch (e) {}
      }, 60);
      return r;
    };
  },
});
