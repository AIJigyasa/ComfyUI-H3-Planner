import { repointOutputs } from "./board.mjs";
const range = (n, f) => Array.from({ length: n }, (_, i) => f(i + 1));
const OLD = ["cast", ...range(8, (i) => `image_${i}`), ...range(4, (i) => `audio_${i}`),
  ...range(4, (i) => `video_${i}`), "report"];
const NEW = ["cast", ...range(8, (i) => `image_${i}`), ...range(4, (i) => `audio_${i}`),
  ...range(4, (i) => [`video_${i}`, `video_audio_${i}`]).flat(), "report"];
let bad = 0;
const check = (what, got, want) => {
  const ok = JSON.stringify(got) === JSON.stringify(want);
  if (!ok) { bad++; console.log("FAIL", what, JSON.stringify(got), JSON.stringify(want)); }
};
const board = (id) => ({ id, type: "H3PlannerCastBoard", size: [800, 900],
  outputs: OLD.map((name, i) => ({ name, type: "X", links: [100 + i], slot_index: i })) });
const other = { id: 9, type: "Other", outputs: [{ name: "a" }] };
const make = () => ({
  nodes: [board(5), structuredClone(other)],
  // One wire off every output, plus one from an unrelated node.
  links: [...OLD.map((_, i) => [100 + i, 5, i, 9, i, "X"]), [500, 9, 14, 5, 0, "X"]],
  definitions: { subgraphs: [{ nodes: [board(-7)],
    links: OLD.map((_, i) => ({ id: 100 + i, origin_id: -7, origin_slot: i })) }] },
});
const g = make();
check("both boards are found, subgraph included", repointOutputs(g, NEW), 2);
OLD.forEach((name, i) => {
  check(`the ${name} wire still comes from ${name}`, NEW[g.links[i][2]], name);
  check(`and in a subgraph (${name})`, NEW[g.definitions.subgraphs[0].links[i].origin_slot], name);
  const out = g.nodes[0].outputs[NEW.indexOf(name)];
  check(`the ${name} output still lists its wire`, [out.name, out.links], [name, [100 + i]]);
});
check("another node's wires are untouched", g.links.at(-1)[2], 14);
check("video_audio_1 sits right under video_1",
  NEW.indexOf("video_audio_1") - NEW.indexOf("video_1"), 1);
const once = JSON.stringify(g);
check("a second load changes nothing", [repointOutputs(g, NEW), JSON.stringify(g) === once], [0, true]);
const h = make(), before = JSON.stringify(h);
check("an older server leaves the file alone",
  [repointOutputs(h, OLD), JSON.stringify(h) === before], [0, true]);
check("a graph with nothing in it is fine", repointOutputs({}, NEW), 0);
if (bad) process.exit(1);
console.log("cast board wires             keep their meaning");
