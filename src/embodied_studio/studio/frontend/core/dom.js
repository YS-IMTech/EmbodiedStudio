import { ui } from "./i18n.js";

const $ = (id) => document.getElementById(id);

function node(tag, text, className) {
  const n = document.createElement(tag);
  if (text !== undefined) n.textContent = text;
  if (className) n.className = className;
  return n;
}

function notice(error) {
  $("notice").textContent = error ? error.message || error : "";
}

function choice(select, value, label) {
  const option = node("option", label);
  option.value = value;
  select.append(option);
}

function uiNode(tag,text,cls) { return node(tag,ui(text),cls); }

// Models write Markdown. Its paragraphs, lists, headings, code and bold become elements; the text never becomes HTML.
const MARKDOWN_ITEM = /^ {0,3}(?:[-*+]|(\d{1,9})[.)]) +(.*)$/;
const MARKDOWN_FENCE = /^ {0,3}(?:```|~~~)/;
const MARKDOWN_HEADING = /^ {0,3}#{1,6} +(.*?)[ #]*$/;
const MARKDOWN_INLINE = /(`[^`\n]+`|\*\*[^*\n]+\*\*)/;

function markdownBlocks(text) {
  const blocks = [];
  let open = null;
  for (const line of String(text ?? "").replace(/\r\n?/g, "\n").split("\n")) {
    if (open?.type === "pre") {
      if (MARKDOWN_FENCE.test(line)) open = null;
      else open.lines.push(line);
      continue;
    }
    const item = line.match(MARKDOWN_ITEM), heading = line.match(MARKDOWN_HEADING);
    if (MARKDOWN_FENCE.test(line)) blocks.push(open = {type: "pre", lines: []});
    else if (!line.trim()) open = null;
    else if (item) {
      const type = item[1] ? "ol" : "ul";
      if (open?.type !== type) blocks.push(open = {type, start: Number(item[1] || 1), items: []});
      open.items.push([item[2]]);
    } else if (open?.items && /^\s/.test(line)) open.items.at(-1).push(line.trim());
    else if (heading) blocks.push(open = {type: "h", lines: [heading[1]]});
    else {
      if (open?.type !== "p") blocks.push(open = {type: "p", lines: []});
      open.lines.push(line.trim());
    }
  }
  return blocks;
}

function markdownInline(parent, lines) {
  if (lines.length === 1 && !MARKDOWN_INLINE.test(lines[0])) {
    parent.textContent = lines[0];
    return;
  }
  lines.forEach((line, index) => {
    if (index) parent.append(node("br"));
    line.split(MARKDOWN_INLINE).forEach((part, piece) => {
      if (piece % 2 === 0) { if (part) parent.append(part); }
      else parent.append(part[0] === "`" ? node("code", part.slice(1, -1)) : node("strong", part.slice(2, -2)));
    });
  });
}

function markdown(text, tag = "div") {
  const box = node(tag, undefined, "markdown");
  const blocks = markdownBlocks(text);
  // One paragraph stays inline, so it can fill a list item, a summary or one line of a panel.
  if (blocks.length === 1 && blocks[0].type === "p") {
    markdownInline(box, blocks[0].lines);
    return box;
  }
  for (const block of blocks) {
    if (block.type === "pre") box.append(node("pre", block.lines.join("\n")));
    else if (block.items) {
      const list = node(block.type);
      if (block.start > 1) list.start = block.start;
      for (const lines of block.items) {
        const item = node("li");
        markdownInline(item, lines);
        list.append(item);
      }
      box.append(list);
    } else {
      const paragraph = node("p"), target = block.type === "h" ? node("strong") : paragraph;
      markdownInline(target, block.lines);
      if (target !== paragraph) paragraph.append(target);
      box.append(paragraph);
    }
  }
  return box;
}

export { $, choice, markdown, node, notice, uiNode };
