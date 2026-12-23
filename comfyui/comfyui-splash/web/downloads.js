// Where Splash opened this ComfyUI: asks once whether it may download what a workflow names and is not here, and shows
// how far that is. downloads.py has the installer do it.
import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";
import { local } from "./notice.js";

const ROUTE = "/splash/download";
const COMMAND = "Download Missing Models with Splash";
const ASKED = "splash.asked"; // in this session: the workflows, each with what it lacked
const QUIET = 60000; // how long nothing may come before the card says so, in milliseconds
const size = (bytes) => (bytes < 1e9 ? `${Math.ceil(bytes / 1e6)} MB` : `${(bytes / 1e9).toFixed(1)} GB`);
const tell = (text) => app.extensionManager.toast.add({ severity: "info", summary: "Splash", detail: text.split("\n").map(local).join("\n"), life: 12000 });
const post = (route, body) => api.fetchApi(route, { method: "POST", body });

// The lists of the loaders that a run comes by, each with whether what it names is there. A name that comes in by a
// link, as from outside a subgraph, is another widget's: the loader's own is an old one.
const within = (graph) =>
  graph.nodes
    .filter(({ mode }) => mode !== 2 && mode !== 4) // muted, or passed by
    .flatMap((node) => [node, ...(node.subgraph ? within(node.subgraph) : [])]);
const linked = (node, widget) => {
  const input = node.getSlotFromWidget?.(widget);
  return Boolean(input) && node.isInputConnected(node.inputs.indexOf(input));
};
const loaders = () =>
  within(app.rootGraph).flatMap((node) =>
    (node.widgets ?? [])
      .filter((widget) => widget.type === "combo" && String(widget.value).endsWith(".safetensors") && !linked(node, widget))
      .map((widget) => {
        const { values } = widget.options;
        const listed = typeof values === "function" ? values(widget, node) : values;
        const files = Array.isArray(listed) ? listed : Object.keys(listed ?? {});
        return { node, widget, files, here: files.includes(widget.value) };
      }),
  );
const plain = (file) => file.split("/").at(-1); // without the user's own folder
// A model's name without what its weights are rounded to at the end, as words.py finds it.
const model = (file) => plain(file).replace(/([-_.](?:mx|nv)?(?:fp|int|bf|w)\d\w*)?\.\w+$/, "");
const instead = (missing) =>
  missing.flatMap(({ node, widget, files }) => {
    const other = files.find((file) => model(file) === model(widget.value));
    return other ? [`This Mac has ${plain(other)}, the same model in other weights. Choose it in “${node.title}” in place of ${plain(widget.value)}.`] : [];
  });
const names = (some) => [...new Set(some.map(({ widget }) => plain(widget.value)))].sort();

// Has each loader name its file as its list has it, in whatever folder of the user's: whether one did not.
const found = () => {
  let any = false;
  for (const { widget, files, here } of loaders()) {
    const file = files.find((each) => plain(each) === plain(widget.value));
    if (file && !here) (widget.value = file), (any = true);
  }
  return any;
};
const recount = () => app.refreshMissingModels({ reloadDefs: false });
const renew = async () => {
  await app.refreshComboInNodes();
  found();
  await recount();
};

const question = ({ title, bytes, room, licenses, accept, left }, others) => {
  const fits = bytes <= room;
  const said = [`This workflow needs files of ${title} that are not on this Mac.`];
  if (fits) said.push(`They take ${size(bytes)}, and ${size(room)} are free.`);
  else {
    said.push(`They take ${size(bytes)}, ${size(bytes - room)} more than is free.`);
    said.push(`Free some space, then choose “${COMMAND}” in ComfyUI’s menu, under Splash.`);
  }
  if (left.length) said.push(`Splash does not have ${left.join(", ")}. ComfyUI’s own list of missing models offers what it knows of that.`);
  said.push(...others);
  const of = (title) => (licenses.length > 1 ? `${title}: ` : "");
  const terms = licenses.map(({ title, notice, url }) => `${local(`${of(title)}${notice}.`)}\n${url}`);
  const gated = accept.map(({ title, page }) => `Hugging Face gives the files of ${title} only to those who have accepted the license on this page: ${page}`);
  const later = "If you have not yet, the small window that comes next can open that page.";
  return {
    title: local(fits ? "Download with Splash?" : "Not enough room for this workflow’s models"),
    message: said.map(local).join("\n"),
    hint: [...terms, ...gated.map(local), ...(accept.length && fits ? [local(later)] : [])].join("\n\n"),
    type: fits ? "default" : "info",
  };
};

// Why nothing came of it, by the kinds that install/hub.py tells apart (failure_kind), as the app words them. ComfyUI
// gets no token of the app's: other nodes' code runs in it too. The app downloads with its own.
const signIn =
  "Sign in on the Server page of the Splash app and download it there; once it is here, press “Try Again”. Or run “hf auth login” in a terminal, and press “Try Again”.";
const reason = ({ kind, needed, available }) => {
  switch (kind) {
    case "gated":
      return `First accept its license on the model’s page. ${signIn}`;
    case "auth":
      return `Hugging Face does not take the token of this Mac. ${signIn}`;
    case "disk":
      return needed === undefined
        ? "The disk is full. Free some space, then try again."
        : `It needs ${size(needed)} of disk space, ${size(needed - available)} more than is free. Free some space, then try again.`;
    case "offline":
      return "Splash couldn’t reach Hugging Face. Check the internet connection, then try again.";
    case "interrupted":
      return "The connection to Hugging Face dropped during the download. Check the internet connection, then try again.";
    case "not_found":
      return "Hugging Face does not have this model any more. Look for an update of Splash.";
    default:
      return "Something went wrong. ComfyUI’s log says what.";
  }
};

// Asks once for a workflow, and again if its user wants it to. Where a file that is here would do for each that is not,
// as int8 weights for the bf16 ones of ComfyUI's own first workflow, it says so and asks only if its user wants it to.
const open = () => app.extensionManager.workflow?.activeWorkflow?.path;
const ask = async (again) => {
  if (found()) await recount();
  const all = loaders();
  const missing = all.filter(({ here }) => !here);
  if (!missing.length) return again && tell("Every model that this workflow names is on this Mac.");
  if (state?.state === "running") return again && tell("Splash downloads something already.");
  const workflow = open();
  const wanted = JSON.stringify({ missing: names(missing), here: names(all.filter(({ here }) => here)) });
  const asked = JSON.parse(sessionStorage.getItem(ASKED) ?? "[]");
  if (!again && asked.includes(`${workflow} ${wanted}`)) return;
  const once = () => sessionStorage.setItem(ASKED, JSON.stringify([...asked, `${workflow} ${wanted}`]));
  const others = instead(missing);
  if (!again && others.length === missing.length) return once(), tell(others.join("\n"));
  const terms = await (await post(`${ROUTE}/wanting`, wanted)).json();
  if (open() !== workflow) return; // another one lies there by now, which is asked about by itself
  if (!terms) return again && tell(others.join("\n") || "There is nothing for Splash to download for this workflow.");
  if (terms.failure) return again && tell(reason(terms.failure));
  if (!terms.bytes) return renew(); // downloaded since ComfyUI started
  once();
  if (await app.extensionManager.dialog.confirm(question(terms, others))) await post(ROUTE, wanted);
};
// As the page starts it opens the workflows of the last time before the one it is to show.
let settled;
const soon = () => {
  clearTimeout(settled);
  settled = setTimeout(ask, 1000);
};

const make = (tag, parent, more = {}) => parent.appendChild(Object.assign(document.createElement(tag), more));
const card = make("section", document.body, { id: "splash-download", hidden: true, ariaLabel: "Splash" });
const head = make("header", card);
const title = make("strong", head, { id: "splash-download-title", role: "status" });
const fold = make("button", head);
const body = make("div", card);
const text = make("p", body);
const bar = make("progress", body);
bar.setAttribute("aria-labelledby", title.id);
const buttons = make("footer", body);
// It lies in the canvas' lower left corner, which the page names as an anchor, and so moves with the page's panels.
make("style", document.head, {
  textContent: `
    #splash-download { position: fixed; left: 16px; bottom: 16px; z-index: 1000; box-sizing: border-box;
      left: calc(anchor(--graph-canvas-panel left, 8px) + 8px); bottom: calc(anchor(--graph-canvas-panel bottom, 8px) + 8px);
      width: 330px; max-width: calc(100vw - 32px); padding: 12px 14px;
      border: 1px solid var(--border-color); border-radius: 8px;
      background: var(--comfy-menu-bg); color: var(--fg-color); font: 13px/1.45 system-ui, sans-serif; }
    #splash-download[hidden], #splash-download [hidden] { display: none; }
    #splash-download:has(div[hidden]) { width: auto; }
    #splash-download header { display: flex; justify-content: space-between; align-items: start; gap: 8px; }
    #splash-download div { display: grid; gap: 8px; margin-top: 8px; }
    #splash-download p { margin: 0; overflow-wrap: anywhere; color: var(--descrip-text); }
    #splash-download progress { width: 100%; height: 6px; border-radius: 3px; overflow: hidden; appearance: none;
      background: var(--comfy-input-bg); }
    #splash-download progress::-webkit-progress-bar { background: var(--comfy-input-bg); }
    #splash-download progress::-webkit-progress-value { background: var(--primary-background); }
    #splash-download progress::-moz-progress-bar { background: var(--primary-background); }
    #splash-download footer { display: flex; justify-content: flex-end; gap: 8px; }
    #splash-download :is(button, a) { padding: 4px 10px; border: 0; border-radius: 6px; cursor: pointer; font: inherit;
      text-decoration: none; background: var(--comfy-input-bg); color: var(--input-text); }
    #splash-download header button { padding: 0 6px; background: none; }`,
});

let state, quiet;
const folded = (is) => {
  body.hidden = is;
  Object.assign(fold, { textContent: is ? "▴" : "▾", ariaExpanded: String(!is), ariaLabel: local(is ? "Show More" : "Show Less") });
};
fold.onclick = () => folded(!body.hidden);
folded(false);

const close = () => (card.hidden = true);
const again = () => post(ROUTE, state.names);
const stop = () => api.fetchApi(ROUTE, { method: "DELETE" });
const does = {
  running: [["Stop", stop]],
  ready: [["Close", close]],
  stopped: [["Close", close], ["Go On", again]],
  failed: [["Close", close], ["Try Again", again]],
};
const says = {
  running: ({ title, done, total }) => [title ? `Downloading ${title}` : "Asking Hugging Face", total ? `${size(done)} of ${size(total)}` : ""],
  ready: ({ title, left }) =>
    left.length ? [`${title} is on this Mac`, `The workflow that asked for it also needs ${left.join(", ")}, which Splash does not have.`] : ["Ready", `${title} can be used now.`],
  stopped: () => ["Stopped", "The files that are whole stay on this Mac; the one that was halfway starts again."],
  failed: ({ title, failure }) => [title ? `${title} did not download` : "The model did not download", reason(failure)],
};
const show = (now) => {
  const before = state;
  state = now;
  clearTimeout(quiet);
  if (!now) return close();
  const [heading, words] = says[now.state](now).map(local);
  // What did not change is left alone: a button that is being pressed, and what a screen reader has read out.
  if (title.textContent !== heading) title.textContent = heading;
  text.textContent = words;
  if (now.state === "running") {
    Object.assign(bar, { max: now.total || 1, value: now.done });
    quiet = setTimeout(() => (text.textContent = local("Nothing has come for a minute. Splash waits for Hugging Face.")), QUIET);
  }
  if (now.state === before?.state) return;
  bar.hidden = now.state !== "running";
  const held = buttons.contains(document.activeElement);
  buttons.replaceChildren();
  const page = now.failure?.page;
  if (page) make("a", buttons, { textContent: local("Open Model Page"), href: page, target: "_blank", rel: "noreferrer" });
  for (const [name, onclick] of does[now.state]) make("button", buttons, { textContent: local(name), onclick });
  if (held) buttons.lastElementChild.focus(); // the keyboard goes on where it was
  folded(false);
  card.hidden = false;
  if (now.state === "ready") renew();
};

// Shows how the download is that runs, or how one ended that this page has shown running: an older one is told already.
// None is known to a ComfyUI that was started since.
const look = async () => {
  const answer = await api.fetchApi(ROUTE);
  const now = answer.ok ? await answer.json() : null;
  if (now?.state === "running" || state?.state === "running") show(now);
  return answer.ok;
};
// Without Splash's launcher nobody answers there, and ComfyUI has its own way alone.
if (await look()) {
  api.addEventListener("splash.download", ({ detail }) => show(detail));
  api.addEventListener("reconnected", look);
  app.registerExtension({
    name: "Splash.Downloads",
    commands: [{ id: "Splash.Download", label: COMMAND, icon: "pi pi-download", function: () => ask(true) }],
    menuCommands: [{ path: ["Splash"], commands: ["Splash.Download"] }],
    afterLoadGraph: soon,
  });
}
