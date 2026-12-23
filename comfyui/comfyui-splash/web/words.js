// What words.py says, in the language of ComfyUI's page: `splashWords` in locales/LANGUAGE/main.json
// has the English as patterns, and what stands for each; `splashNotes` that of the notes and titles in Splash's
// workflows. What a pattern leaves open is put into that language in its turn, several lines of an engine's too, and
// what there is no pattern for stays English.
export const translated = (text, words = []) => {
  for (const [pattern, said] of words) {
    const found = text.match(new RegExp(`^${pattern}$`, "s"));
    if (found) return said.replace(/\$(\d)/g, (_, part) => translated(found[part], words));
  }
  return text;
};
