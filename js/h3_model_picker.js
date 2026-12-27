import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";

/*
 * Ollama model picker + provider-aware widgets for the Story Planner and the
 * Segment Prompter.
 *
 * ollama_model stays a plain STRING on purpose. The Prompt Creator made it a
 * dropdown, and ComfyUI validates a dropdown at queue time against a list
 * fetched from Ollama — with Ollama closed (running on Gemini) the saved model
 * is "not in list" and the queue fails. A text box never fails; the button
 * only helps fill it in.
 *
 * The button is APPENDED, never inserted: widget values are saved by
 * position, so a widget inserted mid-node would shift every value after it in
 * every workflow saved before this file existed.
 */

const NODES = new Set(["H3PlannerStoryPlanner", "H3PlannerSegmentPrompter"]);
const BUTTON = "refresh_ollama_models";
const IDLE = "Refresh Ollama models";

// Which widgets each provider actually reads. Everything else is hidden, not
// removed, so values survive switching back and saved workflows load intact.
const OLLAMA_ONLY = ["ollama_url", "ollama_model", "keep_alive", "num_ctx", BUTTON];
const API_ONLY = ["api_key", "api_model"];

function usesOllama(provider) { return String(provider || "").startsWith("Ollama"); }
function usesApi(provider) {
  const p = String(provider || "");
  return p && !p.startsWith("Ollama") && !p.startsWith("Built-in");
}

const findWidget = (node, name) => node.widgets?.find((w) => w.name === name);

function setHidden(widget, hidden) {
  if (!widget || !!widget.hidden === hidden) return false;
  if (!("_h3pSize" in widget)) widget._h3pSize = widget.computeSize;
  widget.hidden = hidden;
  // Older frontends ignore `hidden`; a zero-height row is what they draw.
  widget.computeSize = hidden ? () => [0, -4] : widget._h3pSize;
  if (widget.element) widget.element.style.display = hidden ? "none" : "";
  return true;
}

function applyProvider(node) {
  const provider = findWidget(node, "provider")?.value;
  let changed = false;
  for (const name of OLLAMA_ONLY) changed = setHidden(findWidget(node, name), !usesOllama(provider)) || changed;
  for (const name of API_ONLY) changed = setHidden(findWidget(node, name), !usesApi(provider)) || changed;
  if (changed) {
    const [, h] = node.computeSize();
    node.setSize([node.size[0], h]);
    node.setDirtyCanvas(true, true);
  }
}

/* ------------------------------------------------------------------ menu */

let lastPointer = { x: 200, y: 200 };
document.addEventListener("pointerdown", (e) => { lastPointer = { x: e.clientX, y: e.clientY }; }, true);

function closeMenu() { document.querySelector(".h3p-model-menu")?.remove(); }

function showMenu(names, current, onPick) {
  closeMenu();
  const menu = document.createElement("div");
  menu.className = "h3p-model-menu";
  Object.assign(menu.style, {
    position: "fixed", zIndex: 10000, minWidth: "220px", maxWidth: "520px",
    maxHeight: "60vh", overflowY: "auto", background: "#222", color: "#ddd",
    border: "1px solid #555", borderRadius: "6px", padding: "4px 0",
    font: "12px sans-serif", boxShadow: "0 4px 16px rgba(0,0,0,.5)",
  });
  for (const name of names) {
    const row = document.createElement("div");
    row.textContent = (name === current ? "✓ " : "  ") + name;
    Object.assign(row.style, { padding: "5px 12px", cursor: "pointer", whiteSpace: "nowrap",
                               overflow: "hidden", textOverflow: "ellipsis" });
    row.title = name;
    row.onmouseenter = () => (row.style.background = "#3a3a3a");
    row.onmouseleave = () => (row.style.background = "");
    row.onclick = (e) => { e.stopPropagation(); closeMenu(); onPick(name); };
    menu.append(row);
  }
  document.body.append(menu);
  // Keep it on screen.
  const r = menu.getBoundingClientRect();
  menu.style.left = Math.max(4, Math.min(lastPointer.x, innerWidth - r.width - 4)) + "px";
  menu.style.top = Math.max(4, Math.min(lastPointer.y, innerHeight - r.height - 4)) + "px";
  setTimeout(() => {
    const away = (e) => {
      if (menu.contains(e.target)) return;
      closeMenu();
      document.removeEventListener("pointerdown", away, true);
      document.removeEventListener("keydown", esc, true);
    };
    const esc = (e) => { if (e.key === "Escape") away({ target: document.body }); };
    document.addEventListener("pointerdown", away, true);
    document.addEventListener("keydown", esc, true);
  }, 0);
}

function setLabel(node, button, text) {
  button.label = text;
  node.setDirtyCanvas(true, true);
}

async function refreshModels(node, button) {
  const url = String(findWidget(node, "ollama_url")?.value || "");
  const model = findWidget(node, "ollama_model");
  setLabel(node, button, "Asking Ollama…");
  try {
    const resp = await api.fetchApi("/h3planner/ollama_models?url=" + encodeURIComponent(url));
    const data = await resp.json();
    const names = Array.isArray(data.models) ? data.models : [];
    if (!names.length) {
      setLabel(node, button, data.error ? "Ollama not reachable — retry" : "No Ollama models installed");
      if (data.error) console.warn("[H3Planner] " + data.error);
      return;
    }
    setLabel(node, button, `${IDLE} (${names.length} found)`);
    showMenu(names, String(model?.value || ""), (name) => {
      if (!model) return;
      model.value = name;
      model.callback?.(name);
      node.setDirtyCanvas(true, true);
    });
  } catch (e) {
    setLabel(node, button, "Ollama not reachable — retry");
    console.warn("[H3Planner] model refresh failed", e);
  }
}

/* ------------------------------------------------------------- extension */

app.registerExtension({
  name: "h3planner.model.picker",

  async beforeRegisterNodeDef(nodeType, nodeData) {
    if (!NODES.has(nodeData?.name)) return;

    const onCreated = nodeType.prototype.onNodeCreated;
    nodeType.prototype.onNodeCreated = function () {
      const r = onCreated?.apply(this, arguments);
      try {
        if (!findWidget(this, BUTTON)) {
          const button = this.addWidget("button", BUTTON, null, () => refreshModels(this, button));
          button.label = IDLE;
          // No `button.node = this`: frontend 1.52 widgets expose `node` as a
          // getter, and assigning it threw and aborted the provider hiding.
          button.serialize = false;
        }
        const provider = findWidget(this, "provider");
        if (provider) {
          const cb = provider.callback;
          provider.callback = (...args) => {
            const out = cb?.apply(provider, args);
            applyProvider(this);
            return out;
          };
        }
        applyProvider(this);
      } catch (e) {
        console.error("[H3Planner] model picker failed; the text box still works", e);
      }
      return r;
    };

    // A loaded workflow sets `provider` after creation, without the callback.
    const onConfigure = nodeType.prototype.onConfigure;
    nodeType.prototype.onConfigure = function () {
      const r = onConfigure?.apply(this, arguments);
      setTimeout(() => { try { applyProvider(this); } catch (e) {} }, 0);
      return r;
    };
  },
});
