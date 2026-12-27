import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";

/*
 * One line of live status above an H3 Planner node while it runs:
 * "Planning the shots: Google Gemini is busy, try 2 of 4 in 28s".
 *
 * A planner waiting on a busy API looked exactly like one that had hung. The
 * text is drawn on the canvas, not kept in a widget, so it cannot shift the
 * values a workflow saves by position.
 */

const live = new Map();   // node id -> text

function clear() {
  if (!live.size) return;
  live.clear();
  app.graph?.setDirtyCanvas?.(true, true);
}

function fit(ctx, text, width) {
  if (ctx.measureText(text).width <= width) return text;
  let cut = text;
  while (cut.length > 4 && ctx.measureText(cut + "…").width > width) cut = cut.slice(0, -1);
  return cut + "…";
}

function draw(node, ctx) {
  const text = live.get(String(node.id));
  if (!text) return;
  const title = window.LiteGraph?.NODE_TITLE_HEIGHT ?? 30;
  const top = -title - 26;
  ctx.save();
  ctx.font = "12px sans-serif";
  const shown = fit(ctx, text, Math.max(200, node.size[0] - 90));
  ctx.fillStyle = "#1d3a5c";
  ctx.beginPath();
  ctx.rect(0, top, ctx.measureText(shown).width + 16, 20);
  ctx.fill();
  ctx.fillStyle = "#dcecff";
  ctx.textBaseline = "middle";
  ctx.fillText(shown, 8, top + 10);
  ctx.restore();
}

app.registerExtension({
  name: "h3planner.live.status",
  async beforeRegisterNodeDef(nodeType, nodeData) {
    if (!String(nodeData?.name || "").startsWith("H3Planner")) return;
    const before = nodeType.prototype.onDrawForeground;
    nodeType.prototype.onDrawForeground = function (ctx) {
      const r = before?.apply(this, arguments);
      if (!this.flags?.collapsed) draw(this, ctx);
      return r;
    };
  },
  setup() {
    api.addEventListener("h3planner.status", (event) => {
      const { node, text } = event?.detail ?? {};
      if (node == null) return;
      live.clear();
      if (text) live.set(String(node), String(text));
      app.graph?.setDirtyCanvas?.(true, true);
    });
    // Another node started, or the run ended: the line is no longer true.
    api.addEventListener("executing", (event) => {
      const id = event?.detail;
      if (id == null || !live.has(String(id?.node ?? id))) clear();
    });
    for (const name of ["execution_success", "execution_error", "execution_interrupted"]) {
      api.addEventListener(name, clear);
    }
  },
});
