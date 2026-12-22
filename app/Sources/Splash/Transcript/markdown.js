// The model's Markdown as the transcript draws it, with the runtime's markdown-it, highlight.js and
// the web chat's link rules (markdown-links.js), which the app adds to the page before its scripts:
// no raw HTML, its line breaks kept, and a bare web address a link, as one written is, by the same
// rules.
'use strict';

const markdown = (() => {
  const escape = text => text.replace(/[&<>"']/g, character => `&#${character.charCodeAt(0)};`);
  // A copy button's symbols, which turn into a check (page.css).
  const copyGlyphs = '<span class="glyph copy"></span><span class="glyph check"></span>';
  const bullets = ['•', '◦', '▪'];

  // None without the link rules too: markdown-it alone draws images, which load by themselves.
  const parser = window.markdownit && window.markdownLinks
    ? configured(window.markdownit({html: false, breaks: true, linkify: true}).use(window.markdownLinks)) : null;

  // What highlight.js made of each closed code block, by its language and code, and the HTML of
  // each text drawn whole, by the text, the latest of each up to its bound: a reply that streams
  // draws its earlier code again on every frame, and a conversation opened again draws its replies
  // again, which then take what was made before.
  const highlights = bounded(400);
  const drawn = bounded(400);

  function bounded(size) {
    const entries = new Map();
    return {
      get(key) {
        const value = entries.get(key);
        if (value !== undefined) {
          entries.delete(key);
          entries.set(key, value);
        }
        return value;
      },
      set(key, value) {
        entries.delete(key);
        entries.set(key, value);
        if (entries.size > size) entries.delete(entries.keys().next().value);
      },
    };
  }

  // Chinese, Japanese and Korean text, and its punctuation, the full-width forms among it.
  const cjk = /[\u2E80-\u303F\u3040-\u30FF\u3400-\u4DBF\u4E00-\u9FFF\uAC00-\uD7AF\uF900-\uFAFF\uFE30-\uFE4F\uFF00-\uFFEF]/;

  // Emphasis beside Chinese, Japanese and Korean text. CommonMark lets asterisks whose inner side
  // is punctuation open or close only where their outer side is a space or punctuation, which
  // text written without spaces has neither of: by that rule alone "允许**指定数量（N）**的线程"
  // keeps its asterisks (a mutex explained in Chinese). An outer side that is such a character
  // counts as the space it would be in a language that writes them. Asterisks alone: an
  // underscore inside a word marks nothing in any language.
  function emphasisBesideCJK(parser) {
    const State = parser.inline.State;
    const scan = State.prototype.scanDelims;
    State.prototype.scanDelims = function (start, canSplitWord) {
      const found = scan.call(this, start, canSplitWord);
      if (this.src.charCodeAt(start) !== 0x2A) return found;
      const before = start > 0 ? this.src[start - 1] : ' ';
      const after = start + found.length < this.posMax ? this.src[start + found.length] : ' ';
      const space = character => /\s/.test(character);
      if (!found.can_open && !space(after) && cjk.test(before)) found.can_open = true;
      if (!found.can_close && !space(before) && cjk.test(after)) found.can_close = true;
      return found;
    };
  }

  // Math as the model wrote it, \( \), \[ \] or $$ $$ around it: the page draws no formulas, and
  // Markdown takes their backslashes for escapes and their * and _ for emphasis, which breaks
  // them. Each is its text whole, its marks with it, in code's type; a line that starts with one
  // is a block of it to the line that ends it, or, while that has not come, to the end of its
  // paragraph, so that a formula that streams draws as one from its first line. A single $ is
  // left alone, as prices take it, and so is a $$ with another $ beside it, as a tier of price
  // writes it ($$$).
  const mathMarks = [['$$', '$$'], ['\\[', '\\]'], ['\\(', '\\)']];

  // Whether `src` holds `mark` at `at` as a mark: a $$ with no $ beside it, or another mark.
  const markAt = (src, at, mark) =>
    src.startsWith(mark, at) && !(mark === '$$' && (src[at - 1] === '$' || src[at + 2] === '$'));

  function math(parser) {
    parser.inline.ruler.before('escape', 'math', (state, silent) => {
      const marks = mathMarks.find(([open]) => markAt(state.src, state.pos, open));
      if (!marks) return false;
      const [open, close] = marks;
      const from = state.pos + open.length;
      // An open mark after the text's last close mark has none. Where that is, kept on the text's
      // inline state, makes a paragraph of open marks that never close cost one search, not one
      // through the rest of it from each.
      const last = state.mathLast ??= {};
      last[close] ??= state.src.lastIndexOf(close);
      if (from > last[close]) return false;
      const end = state.src.indexOf(close, from);
      if (end <= from || end + close.length > state.posMax) return false;
      if (!markAt(state.src, end, close)) return false;
      if (!silent) state.push('math_inline', 'code', 0).content = state.src.slice(state.pos, end + close.length);
      state.pos = end + close.length;
      return true;
    });
    parser.block.ruler.before('fence', 'math', (state, start, end, silent) => {
      if (state.sCount[start] - state.blkIndent >= 4) return false;
      const first = state.src.slice(state.bMarks[start] + state.tShift[start], state.eMarks[start]);
      const marks = mathMarks.slice(0, 2).find(([open]) => markAt(first, 0, open));
      if (!marks) return false;
      const [open, close] = marks;
      const rest = first.slice(open.length).trimEnd();
      let closed = rest.endsWith(close);
      // A formula that ends within its first line, before more of it, is the line's.
      if (!closed && rest.includes(close)) return false;
      if (silent) return true;
      let line = start;
      while (!closed && ++line < end) {
        const from = state.bMarks[line] + state.tShift[line], to = state.eMarks[line];
        // An empty line ends it unclosed, as no formula holds one: a line of prose that only
        // starts with its mark, as "$$ is the shell's process ID", takes its paragraph, not the
        // rest of the answer.
        if (from >= to || state.sCount[line] < state.blkIndent) break;
        closed = state.src.slice(from, to).trimEnd().endsWith(close);
      }
      state.line = closed ? line + 1 : line;
      const token = state.push('math_block', 'pre', 0);
      token.content = state.getLines(start, state.line, state.blkIndent, false);
      token.map = [start, state.line];
      token.block = true;
      return true;
    }, {alt: ['paragraph', 'reference', 'blockquote', 'list']});
    parser.renderer.rules.math_inline = (tokens, index) => `<code class="math">${escape(tokens[index].content)}</code>`;
    parser.renderer.rules.math_block = (tokens, index) => `<pre class="math">${escape(tokens[index].content)}</pre>\n`;
  }

  function configured(parser) {
    emphasisBesideCJK(parser);
    math(parser);
    parser.core.ruler.push('splash', state => {
      let cell = false;
      for (const token of state.tokens) {
        // A list item's text is a paragraph, in a tight list or a loose one.
        if (token.type === 'paragraph_open' || token.type === 'paragraph_close') token.hidden = false;
        if (token.type === 'th_open' || token.type === 'td_open') cell = true;
        if (token.type === 'th_close' || token.type === 'td_close') cell = false;
        if (cell && token.type === 'inline') token.children = lineBreaks(token.children, state);
      }
    });
    const rules = parser.renderer.rules;
    // A fence that streams still shows its code as it is until it closes, and is highlighted once.
    rules.fence = (tokens, index, options, env) =>
      code(tokens[index].content, parser.utils.unescapeAll(tokens[index].info).trim().split(/\s+/)[0], env.live && unclosed(tokens, index));
    rules.code_block = (tokens, index) => code(tokens[index].content, '');
    // Markers in a column of their own, as wide as the widest, so that the items' text lines up;
    // numbered from the list's start, bullets by how deep the list is.
    rules.bullet_list_open = (tokens, index, options, env) => {
      env.lists.push({ordered: false});
      return '<ul>';
    };
    rules.ordered_list_open = (tokens, index, options, env) => {
      env.lists.push({ordered: true, next: Number(tokens[index].attrGet('start') ?? 1)});
      return '<ol>';
    };
    rules.bullet_list_close = rules.ordered_list_close = (tokens, index, options, env) =>
      env.lists.pop().ordered ? '</ol>' : '</ul>';
    rules.list_item_open = (tokens, index, options, env) => {
      const list = env.lists.at(-1);
      const marker = list.ordered ? `${list.next++}.` : bullets[(env.lists.length - 1) % bullets.length];
      return `<li><span class="marker">${marker}</span><div class="item">`;
    };
    rules.list_item_close = () => '</div></li>';
    // A table scrolls sideways when it is wider than the reply; its cells wrap at a width of their
    // own and line up at their start, or where their column's marks say, `--:` at the end and `:-:`
    // in the middle, by a class: the page's policy refuses markdown-it's style attribute.
    rules.table_open = (tokens, index, options, env, self) => '<div class="table">' + self.renderToken(tokens, index, options);
    rules.table_close = (tokens, index, options, env, self) => self.renderToken(tokens, index, options) + '</div>';
    for (const cell of ['th', 'td']) {
      rules[`${cell}_open`] = (tokens, index, options, env, self) => {
        const aligned = /text-align:(right|center)/.exec(tokens[index].attrGet('style') ?? '');
        tokens[index].attrs = aligned ? [['class', `align-${aligned[1]}`]] : null;
        return self.renderToken(tokens, index, options) + '<div>';
      };
      rules[`${cell}_close`] = (tokens, index, options, env, self) => '</div>' + self.renderToken(tokens, index, options);
    }
    return parser;
  }

  // A table cell's <br>s as line breaks, as GitHub shows them.
  function lineBreaks(children, state) {
    return children.flatMap(token => token.type !== 'text' ? [token] : token.content.split(/<br\s*\/?>/i).flatMap((part, index) => [
      ...(index > 0 ? [new state.Token('hardbreak', 'br', 0)] : []),
      Object.assign(new state.Token('text', '', 0), {content: part}),
    ]));
  }

  // Code, outlined, under its language and Copy; highlighted when highlight.js knows the language,
  // but while it streams, `open`.
  function code(source, language, open) {
    const text = source.replace(/\n$/, '');
    return `<figure class="code"><figcaption><span>${escape(language)}</span>` +
      `<button type="button" class="hover copy-code" title="${page.text('copy')}" aria-label="${page.text('copyCode')}">${copyGlyphs}</button></figcaption>` +
      `<pre><code>${open ? escape(text) : highlighted(text, language)}</code></pre></figure>`;
  }

  function highlighted(text, language) {
    if (!language || !window.hljs?.getLanguage(language)) return escape(text);
    const key = `${language}\n${text}`;
    let html = highlights.get(key);
    if (html === undefined) {
      html = window.hljs.highlight(text, {language, ignoreIllegals: true}).value;
      highlights.set(key, html);
    }
    return html;
  }

  // Whether the text ends in the fence `tokens[index]` with no closing line: only the ends of what
  // holds it follow, and its lines but the first are all its code, whose last has no line break
  // where the text ends mid-line.
  function unclosed(tokens, index) {
    const {content, map} = tokens[index];
    return tokens.slice(index + 1).every(token => token.nesting === -1) &&
      map[1] - map[0] === 1 + (content.match(/\n|[^\n]$/g) ?? []).length;
  }

  // The HTML of `tokens`, which end the text that streams where `live`.
  const rendered = (tokens, live) => parser.renderer.render(tokens, parser.options, {lists: [], live});

  // Never nothing: the text as it came, should Markdown be missing or fail.
  const plain = text => `<p>${escape(text)}</p>`;

  function render(text) {
    try {
      return rendered(parser.parse(text, {}), false);
    } catch {
      return plain(text);
    }
  }

  // Whether what comes before the block that starts at `line` draws alone as it does in the whole:
  // after a blank line, at the column's start, and no list item, as a list goes on past a blank
  // line; a line that might still become an item, "1" or "-", counts as one.
  const apart = (lines, line) => line > 0 && lines[line - 1][0].trim() === '' &&
    /^\S/.test(lines[line][0]) && !/^([-+*]|\d{1,9}[.)]?)(\s|$)/.test(lines[line][0]);

  // Where a table begins at the end of the paragraph from line `start` to `end`, else `end`: at a
  // line that starts with a bar, alone or with as much of the line under it, the one of dashes, as
  // has come.
  function tableStart(lines, [start, end]) {
    const bars = line => line >= start && /^ {0,3}\|/.test(lines[line][0]);
    if (bars(end - 2) && /^ {0,3}[|:\- ]+\s*$/.test(lines[end - 1][0])) return end - 2;
    return bars(end - 1) ? end - 1 : end;
  }

  // What `text` draws while it streams, in two parts, and where the second starts: at the last block
  // at the top level that stands `apart`, before which all is finished. A table that only begins at
  // the end is left out: a paragraph to the parser, it would draw as text, then again as the table.
  // A line of bars that never becomes a table draws as the reply ends.
  function split(text) {
    try {
      const env = {};
      const tokens = parser.parse(text, env);
      // The lines as the text breaks them, which the parser numbers alike, and an empty one after them.
      const lines = [...text.matchAll(/[^\r\n]*(?:\r\n?|\n|$)/g)];
      const at = Math.max(0, tokens.findLastIndex(token => token.level === 0 && token.map && apart(lines, token.map[0])));
      const cut = at > 0 ? lines[tokens[at].map[0]].index : 0;
      const last = tokens.at(-3);
      if (last?.type === 'paragraph_open' && last.level === 0) {
        const table = tableStart(lines, last.map);
        // The paragraph's three tokens.
        if (table < last.map[1]) tokens.splice(-3, 3, ...parser.parse(lines.slice(last.map[0], table).join(''), env));
      }
      return {cut, finished: rendered(tokens.slice(0, at), false), rest: rendered(tokens.slice(at), true)};
    } catch {
      return {cut: 0, finished: '', rest: plain(text)};
    }
  }

  // Draws `text` into `container` as Markdown. Whole, it changes only the nodes that differ from
  // what the container shows, so that a reply drawn again keeps its selection and its place. While
  // it streams, `live`, what it has finished (`split`) stays as it was drawn, and only the rest is
  // drawn again: each frame draws the end of a reply, never all of it.
  function draw(container, text, live = false) {
    container.wanted = undefined;
    const last = container.markdown;
    if (last?.text === text && last.live === live) return;
    if (!live) {
      let html = drawn.get(text);
      if (html === undefined) {
        html = render(text);
        drawn.set(text, html);
      }
      replace(container, 0, nodes(html));
      container.markdown = {text, live, frozen: '', count: 0};
      return;
    }
    const kept = last?.live && text.startsWith(last.frozen) ? last : {frozen: '', count: 0};
    const {cut, finished, rest} = split(text.slice(kept.frozen.length));
    const done = nodes(finished);
    replace(container, kept.count, [...done, ...nodes(rest)]);
    container.markdown = {text, live, frozen: text.slice(0, kept.frozen.length + cut), count: kept.count + done.length};
  }

  // Draws `text` as `draw` does, whole, but later where it has not been drawn before, as the
  // replies of a conversation that opens that are above its first screen: in slices of a few
  // milliseconds after the page has shown, the latest asked first.
  const later = (() => {
    const waiting = [];
    function work() {
      const until = performance.now() + 8;
      while (waiting.length > 0 && performance.now() < until) {
        const container = waiting.pop();
        if (container.isConnected && container.wanted !== undefined) draw(container, container.wanted);
      }
      if (waiting.length > 0) setTimeout(work);
    }
    return (container, text) => {
      if (drawn.get(text) !== undefined) return draw(container, text);
      container.wanted = text;
      waiting.push(container);
      if (waiting.length === 1) setTimeout(work);
    };
  })();

  // The blocks of `html`, without the line breaks between them.
  function nodes(html) {
    const template = document.createElement('template');
    template.innerHTML = html;
    return [...template.content.children];
  }

  // `fresh` in place of the nodes of `parent` from `from` on, each node that is there already
  // changed only where it differs: a code block that streams keeps its button, under the
  // pointer or not, and its text node, which only grows.
  function replace(parent, from, fresh) {
    const old = parent.childNodes;
    fresh.forEach((node, index) => {
      const there = old[from + index];
      if (there) morph(there, node);
      else parent.append(node);
    });
    while (old.length > from + fresh.length) parent.lastChild.remove();
  }

  function morph(node, fresh) {
    if (node.nodeType !== fresh.nodeType || node.nodeName !== fresh.nodeName) return node.replaceWith(fresh);
    if (node.nodeType !== Node.ELEMENT_NODE) {
      if (node.data !== fresh.data) node.data = fresh.data;
      return;
    }
    // A copy button's check, which shows for its time once clicked (page.copy), is none of what
    // the text draws: it stays as the block streams on.
    const copied = node.classList.contains('copied');
    for (const {name} of [...node.attributes]) if (!fresh.hasAttribute(name)) node.removeAttribute(name);
    for (const {name, value} of fresh.attributes) if (node.getAttribute(name) !== value) node.setAttribute(name, value);
    if (copied) node.classList.add('copied');
    replace(node, 0, [...fresh.childNodes]);
  }

  return {draw, later, copyGlyphs};
})();
