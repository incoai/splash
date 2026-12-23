// Splash's own workflows in ComfyUI's page: their order under Templates, where ComfyUI has them as the disk lists them,
// and what their notes and titles say, in the page's language.
import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";
import { known, localNote } from "./notice.js";

const ORDER = [
  "Z-Image-Turbo",
  "Qwen-Image-2.1-Turbo",
  "Ideogram-4.6",
  "MiniMax-H3-Image",
  "MiniMax-H3-Video",
  "MiniMax-H3-Video-Fast",
  "MiniMax-H3-Video-from-First-and-Last-Frame",
  "MiniMax-H3-Video-from-Pictures",
  "Qwen-Image-2.1-Turbo-Edit",
  "Ideogram-4.6-Edit",
];
const listed = api.getWorkflowTemplates;
api.getWorkflowTemplates = async () => {
  const templates = await listed.call(api);
  // By the folder of each plugin, and a user may have ours under any name. Those of others stay as they are.
  for (const names of Object.values(templates)) names.sort((one, other) => ORDER.indexOf(one) - ORDER.indexOf(other));
  return templates;
};

app.registerExtension({
  name: "Splash.Workflows",
  async beforeConfigureGraph({ nodes, extra, definitions }) {
    if (!extra?.splash) return; // marked by dev/tools/comfyui_workflows.py, a copy that its user has changed too
    await known;
    for (const node of [...nodes, ...(definitions?.subgraphs ?? []).flatMap((block) => block.nodes)]) {
      if (node.title) node.title = localNote(node.title);
      if (node.type === "MarkdownNote") node.widgets_values = [node.widgets_values[0].split("\n").map(localNote).join("\n")];
    }
  },
});
