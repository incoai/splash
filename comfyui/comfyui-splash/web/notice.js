// Shows in ComfyUI's page what words.py has to say, once a run is over too: ComfyUI takes the
// texts under the nodes away with it. Of a loader in a subgraph also on the subgraph's node,
// and as its user opens that: ComfyUI shows a text in the graph that lies open alone.
import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";
import { translated } from "./words.js";

let languages = {};
export const known = api.fetchApi("/i18n").then(async (answer) => (languages = await answer.json()));
const by = (table) => (text) => translated(text, languages[app.extensionManager.setting.get("Comfy.Locale")]?.[table]);
export const local = by("splashWords");
export const localNote = by("splashNotes");

// By a workflow's id, and in it by the loader's: what it said last, the last to speak at the end. `past`: in a run before
// the one that goes on. That is so no more, unless ComfyUI has kept what the loader made, which is known once the run is over.
const kept = new Map();
let said = new Map(); // in the run that goes on, of whichever workflow

// The id of a node in a subgraph begins with that of the subgraph's node and a colon. By such an id the page finds a node
// if its graph lies open, and by one without a colon a node of any graph that does.
const put = (nodeId, lines) => {
  const text = lines.map(({ text }) => text).join("\n") || " ";
  if (nodeId.includes(":") || !app.canvas?.subgraph) api.dispatchCustomEvent("progress_text", { nodeId, text });
};
const around = (id) => [...id.matchAll(/:/g)].map(({ index }) => id.slice(0, index));
const show = () => {
  const lines = [...(kept.get(app.rootGraph?.id) ?? [])];
  const now = lines.filter(([, { past }]) => !past).reverse();
  const of = (is) => now.filter(([id]) => is(id)).map(([, line]) => line);
  for (const [id] of lines) put(id, of((other) => other === id));
  for (const graph of new Set(lines.flatMap(([id]) => around(id)))) {
    // A node shows two lines at once: first where ComfyUI computes, then who spoke last.
    const inside = of((id) => id.startsWith(`${graph}:`));
    put(graph, inside.sort((one, other) => other.slow - one.slow));
  }
};

api.addEventListener("execution_start", ({ detail: { workflow_id } }) => {
  said = kept.get(workflow_id) ?? new Map();
  kept.set(workflow_id, said);
  said.forEach((line) => (line.past = true));
  show();
});
api.addEventListener("executing", ({ detail }) => said.delete(detail));
api.addEventListener("splash.said", ({ detail: { nodeId, text } }) => {
  said.delete(nodeId);
  said.set(nodeId, { text: local(text), slow: text.startsWith("ComfyUI") });
  show();
});
for (const end of ["execution_success", "execution_error", "execution_interrupted"]) {
  api.addEventListener(end, () => {
    said.forEach((line) => (line.past = false));
    setTimeout(show, 200);
  });
}
app.registerExtension({
  name: "Splash.Said",
  setup: () => app.canvas.canvas.addEventListener("litegraph:set-graph", () => setTimeout(show)),
  afterLoadGraph: () => setTimeout(show),
});

api.addEventListener("splash.notice", ({ detail }) => {
  const text = `${local(detail.text)}${local(".")}`;
  app.extensionManager.toast.add({ severity: "warn", summary: "Splash", detail: text, life: 60000 });
});
