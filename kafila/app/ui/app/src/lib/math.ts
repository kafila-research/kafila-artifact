/**
 * Puts a reply's mathematics in the one form the renderer reads.
 *
 * Models write inline maths as `$\Delta x$`, `\(\Delta x\)` or, for display,
 * `\[ … \]`. The renderer reads `$$ … $$` only: single dollars are off so that
 * prices like "$5 or $10" stay text. In the first alpha, a reply explaining
 * the uncertainty principle showed `$\Delta x$` and `$\hbar$` raw through its
 * prose and a table, while its one `$$` formula rendered.
 *
 * So inline and display delimiters become double dollars, and a single-dollar
 * span becomes one only where it looks like maths: something between the
 * dollars that is not a price, with no space just inside either dollar. Code,
 * fenced or inline, is left exactly as written.
 */
export function normalizeMath(markdown: string): string {
  if (!/[$\\]/.test(markdown)) return markdown;
  return splitCode(markdown)
    .map(([text, code]) => (code ? text : rewrite(text)))
    .join("");
}

// A span between single dollars that reads as maths rather than money: it
// does not start with a digit or a space, and it does not end with a space.
const inlineDollars = /(?<![$\\\w])\$(?![\s$\d])([^$\n]*?[^\s$\\])\$(?![$\d])/g;

function rewrite(text: string): string {
  return text
    .replace(/\\\[([\s\S]+?)\\\]/g, (_, body: string) => `\n$$\n${body.trim()}\n$$\n`)
    .replace(/\\\(([\s\S]+?)\\\)/g, (_, body: string) => `$$${body.trim()}$$`)
    .replace(inlineDollars, (whole, body: string) =>
      looksLikeMath(body) ? `$$${body}$$` : whole,
    );
}

// A command, a sub- or superscript, an operator, or a short symbol on its
// own: $\hbar$, $x^2$, $a = b$, $x$, $\Delta p$.
function looksLikeMath(body: string): boolean {
  return /\\[a-zA-Z]+|[_^=<>+*/|]|^[a-zA-Z]{1,3}$|^[a-zA-Z]\s*\(/.test(body);
}

// splitCode cuts markdown into runs of prose and code, in order, so code can
// be left alone: fenced blocks, then inline spans within what is left.
function splitCode(markdown: string): [string, boolean][] {
  const out: [string, boolean][] = [];
  const fences = /^( {0,3})(`{3,}|~{3,})[^\n]*\n[\s\S]*?(?:^\1\2[ \t]*$|$(?![\s\S]))/gm;
  let at = 0;
  for (const m of markdown.matchAll(fences)) {
    out.push(...splitInline(markdown.slice(at, m.index)));
    out.push([m[0], true]);
    at = m.index! + m[0].length;
  }
  out.push(...splitInline(markdown.slice(at)));
  return out;
}

function splitInline(text: string): [string, boolean][] {
  const out: [string, boolean][] = [];
  let at = 0;
  for (const m of text.matchAll(/(`+)[^`]*?\1/g)) {
    out.push([text.slice(at, m.index), false]);
    out.push([m[0], true]);
    at = m.index! + m[0].length;
  }
  out.push([text.slice(at), false]);
  return out;
}
