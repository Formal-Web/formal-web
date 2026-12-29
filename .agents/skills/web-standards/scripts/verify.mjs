import { readdir, readFile } from "node:fs/promises";
import { execFileSync } from "node:child_process";
import { join, relative } from "node:path";
import { getDoc } from "./cache.mjs";
import { findParentSectionEl, findRenderableContainer } from "./render.mjs";

const DOC_ANCHOR_PATTERN = /^\s*\/\/\/\s*<((?:https?):\/\/[^>\s]+)>/;
const STEP_PATTERN = /^\s*\/\/\s*Step\s+([0-9]+(?:\.[0-9]+)*)(?:\s*\(([^)]+)\))?:\s*(.*)$/;
// A step comment quoting a step of another algorithm names that algorithm
// with its anchor URL: `// Step 3 of <https://…#anchor>: …`.
const FOREIGN_STEP_PATTERN =
  /^\s*\/\/\s*Step\s+([0-9]+(?:\.[0-9]+)*)(?:\s*\(([^)]+)\))?\s+of\s+<((?:https?):\/\/[^>\s]+)>:\s*(.*)$/;
const COMMENT_PATTERN = /^\s*\/\/\s?(.*)$/;
const DECLARATION_PATTERN =
  /^\s*(?:pub(?:\s*\([^)]*\))?\s+)?(?:default\s+)?(?:const\s+)?(?:async\s+)?(?:unsafe\s+)?(fn|struct|enum|trait|impl|union|type|const|static)\b/;
// A struct or enum field, matched only while a spec anchor is pending: the
// anchor then belongs to the field, not to the next declaration below it.
const FIELD_PATTERN = /^\s*(?:pub(?:\s*\([^)]*\))?\s+)?([a-zA-Z_][a-zA-Z0-9_]*)\s*:\s*[^:]/;
// A definition that states how the item behaves, rather than declaring a term:
// a getter/setter/method steps sentence, a "To <algorithm>" prose algorithm,
// or an attribute described by what it must return.
const PROSE_BEHAVIOR_PATTERN =
  /(?:getter|setter|method) steps are|\bmust return\b|\bmust reflect\b|\bon getting\b|\bon setting\b|\bwhen invoked\b|^to\s/i;
const STEP_COMMENT_PATTERN =
  /^Step\s+[0-9]+(?:\.[0-9]+)*(?:\s*\([^)]+\))?(?:\s+of\s+<[^>]+>)?:/;

const SKIP_DIRECTORIES = new Set([
  "target",
  "vendor",
  ".git",
  "node_modules",
  ".pi",
  ".agents",
]);

/** Every Rust or TLA+ source file under a path (a directory or a single file). */
async function collectSourceFiles(path) {
  const entries = await readdir(path, { withFileTypes: true }).catch(() => null);
  if (entries === null) {
    return path.endsWith(".rs") || path.endsWith(".tla") ? [path] : [];
  }

  const files = [];
  for (const entry of entries) {
    if (entry.isDirectory()) {
      if (SKIP_DIRECTORIES.has(entry.name)) continue;
      files.push(...(await collectSourceFiles(join(path, entry.name))));
    } else if (
      entry.isFile() &&
      (entry.name.endsWith(".rs") || entry.name.endsWith(".tla"))
    ) {
      files.push(join(path, entry.name));
    }
  }
  return files;
}

const TLA_DECLARATION_PATTERN =
  /^([A-Za-z_][A-Za-z0-9_]*)\s*(?:\([^)]*\))?\s*==/;
const SPEC_URL_PATTERN = /<?(https?:\/\/[^\s<>]+)>?/g;
const TLA_STEP_PATTERN =
  /^\s*(?:Step|step)\s+([0-9]+(?:\.[0-9]+)*)\s*[:,]\s*(.*)$/;
const TLA_FOREIGN_STEP_PATTERN =
  /^\s*(?:Step|step)\s+([0-9]+(?:\.[0-9]+)*)\s+of\s+<?(https?:\/\/[^>\s]+)>?\s*:\s*(.*)$/;

/** Strip trailing punctuation from a URL found in prose. */
function trimSpecUrl(url) {
  return url.replace(/[.,;:]+$/, "").replace(/\)+$/, "");
}

/**
 * Split a TLA+ file into its `\*` line comments and `(* ... *)` block
 * comments, keyed by zero-based line index. A comment segment is only record
 * text outside string literals.
 */
function tlaCommentsByLine(lines) {
  const comments = lines.map(() => []);
  let inBlock = false;

  for (let index = 0; index < lines.length; index += 1) {
    const line = lines[index];
    let position = 0;
    let lineComment = false;

    while (position < line.length) {
      if (inBlock) {
        const end = line.indexOf("*)", position);
        if (end === -1) {
          comments[index].push(line.slice(position));
          position = line.length;
        } else {
          comments[index].push(line.slice(position, end));
          inBlock = false;
          // A `\*` line comment can follow the closing `*)` on the same line.
          const rest = line.slice(end + 2);
          if (rest.trimStart().startsWith("\\*")) {
            const commentStart = line.indexOf("\\*", end + 2);
            comments[index].push(line.slice(commentStart + 2));
            lineComment = true;
          }
          position = end + 2;
          if (lineComment) break;
        }
        continue;
      }

      const character = line[position];
      if (character === '"') {
        position += 1;
        while (position < line.length && line[position] !== '"') {
          position += line[position] === "\\" ? 2 : 1;
        }
        position += 1;
        continue;
      }
      if (character === "\\" && line[position + 1] === "*") {
        comments[index].push(line.slice(position + 2));
        break;
      }
      if (character === "(" && line[position + 1] === "*") {
        position += 2;
        inBlock = true;
        continue;
      }
      position += 1;
    }
  }

  return comments;
}

/** The spec URLs with anchors in one comment line, with their column offsets. */
function tlaCommentAnchors(comment) {
  const anchors = [];
  SPEC_URL_PATTERN.lastIndex = 0;
  let match;
  while ((match = SPEC_URL_PATTERN.exec(comment)) !== null) {
    const rawUrl = trimSpecUrl(match[1]);
    const fragmentIndex = rawUrl.lastIndexOf("#");
    if (fragmentIndex === -1 || fragmentIndex === rawUrl.length - 1) continue;
    anchors.push({
      url: rawUrl.slice(0, fragmentIndex),
      anchor: rawUrl.slice(fragmentIndex + 1),
      start: match.index,
      end: match.index + match[0].length,
    });
  }
  return anchors;
}

/** The text of a TLA+ step comment continued over comment-only lines. */
function collectTlaStepText(lines, startIndex, firstLine) {
  const parts = [firstLine.trim()];
  let index = startIndex + 1;
  for (; index < lines.length; index += 1) {
    const line = lines[index];
    if (line.trim() === "") break;
    const trimmedStart = line.trimStart();
    if (!trimmedStart.startsWith("\\*")) break;
    const comment = trimmedStart.slice(2).trim();
    if (TLA_STEP_PATTERN.test(comment)) break;
    if (comment.startsWith("Discrepancy:") || comment.startsWith("Note:")) break;
    if (comment !== "") parts.push(comment);
  }
  return { text: parts.join(" "), lastIndex: index - 1 };
}

/**
 * Parse a TLA+ module's comment blocks into spec anchor records and their
 * step comments.  TLA+ comments quote fragments of spec steps rather than the
 * whole step, so the caller compares them with the fragment rule.
 */
function parseTlaAnchors(file, source) {
  const lines = source.split("\n");
  const comments = tlaCommentsByLine(lines);
  const records = [];
  const recordsByLine = new Map();

  for (let index = 0; index < lines.length; index += 1) {
    for (const comment of comments[index]) {
      for (const anchor of tlaCommentAnchors(comment)) {
        const record = {
          file,
          line: index + 1,
          kind: "tla",
          anchor: anchor.anchor,
          url: anchor.url,
          steps: [],
          endLine: index + 1,
          bodyCommentBlocks: [],
        };
        records.push(record);
        recordsByLine.set(`${index}:${anchor.start}`, record);
      }
    }
  }

  // Each operator definition owns the contiguous comment block immediately
  // above it and its body, up to the next definition.
  const declarationLines = [];
  for (let index = 0; index < lines.length; index += 1) {
    if (TLA_DECLARATION_PATTERN.test(lines[index])) {
      declarationLines.push(index);
    }
  }
  const declarations = declarationLines.map((declarationLine) => {
    let preambleStart = declarationLine;
    while (
      preambleStart > 0 &&
      lines[preambleStart - 1].trimStart().startsWith("\\*")
    ) {
      preambleStart -= 1;
    }
    return { declarationLine, preambleStart };
  });

  for (let declarationIndex = 0; declarationIndex < declarations.length; declarationIndex += 1) {
    const { declarationLine, preambleStart } = declarations[declarationIndex];
    const nextDeclaration =
      declarations[declarationIndex + 1]?.preambleStart ?? lines.length;

    const declarationAnchors = [];
    for (let index = preambleStart; index < declarationLine; index += 1) {
      for (const comment of comments[index]) {
        for (const anchor of tlaCommentAnchors(comment)) {
          const record = recordsByLine.get(`${index}:${anchor.start}`);
          if (
            record &&
            !declarationAnchors.some(
              (existing) =>
                existing.url === record.url &&
                existing.anchor === record.anchor
            )
          ) {
            declarationAnchors.push(record);
          }
        }
      }
    }
    const primaryRecord = declarationAnchors[0] ?? null;
    const declarationCandidates = declarationAnchors.map((record) => ({
      url: record.url,
      anchor: record.anchor,
    }));

    for (let index = preambleStart; index < nextDeclaration; index += 1) {
      for (const comment of comments[index]) {
        const anchors = tlaCommentAnchors(comment);
        for (const anchor of anchors) {
          const record = recordsByLine.get(`${index}:${anchor.start}`);
          if (!record) continue;
          const afterUrl = comment.slice(anchor.end);
          const attached = /\b[Ss]tep\s+([0-9]+(?:\.[0-9]+)*)\s*[:,]\s*/i.exec(
            afterUrl
          );
          if (attached) {
            const collected = collectTlaStepText(
              lines,
              index,
              afterUrl.slice(attached.index + attached[0].length)
            );
            record.steps.push({
              line: index + 1,
              number: attached[1],
              text: collected.text,
              anchors: [{ url: record.url, anchor: record.anchor }],
            });
          }
        }

        const foreignMatch = TLA_FOREIGN_STEP_PATTERN.exec(comment);
        if (foreignMatch && primaryRecord) {
          const rawUrl = trimSpecUrl(foreignMatch[2]);
          const fragmentIndex = rawUrl.lastIndexOf("#");
          if (fragmentIndex > 0 && fragmentIndex < rawUrl.length - 1) {
            const collected = collectTlaStepText(lines, index, foreignMatch[3]);
            primaryRecord.steps.push({
              line: index + 1,
              number: foreignMatch[1],
              text: collected.text,
              anchors: [
                {
                  url: rawUrl.slice(0, fragmentIndex),
                  anchor: rawUrl.slice(fragmentIndex + 1),
                },
              ],
            });
          }
          continue;
        }

        const stepMatch = TLA_STEP_PATTERN.exec(comment);
        if (stepMatch && primaryRecord) {
          const collected = collectTlaStepText(lines, index, stepMatch[2]);
          primaryRecord.steps.push({
            line: index + 1,
            number: stepMatch[1],
            text: collected.text,
            anchors: declarationCandidates,
          });
        }
      }
    }
  }

  return { records, foreignSteps: [] };
}

/** The first quoted fragment of a TLA+ step comment. */
function extractFirstQuotedText(comment) {
  const trimmed = comment.trim();
  if (!trimmed.startsWith('"')) return null;
  const end = trimmed.indexOf('"', 1);
  return end === -1 ? trimmed.slice(1) : trimmed.slice(1, end);
}

/** Compare a TLA+ step comment's quoted fragment with the rendered step. */
function compareTlaStepAgainstAnchor($, anchor, step) {
  const stepMap = collectStepsForAnchor($, anchor);
  if (stepMap.size === 0) return null;
  const variants = stepMap.get(step.number) ?? [];
  const descendants = [];
  for (const [number, values] of stepMap) {
    if (number.startsWith(`${step.number}.`)) descendants.push(...values);
  }
  if (variants.length === 0 && descendants.length === 0) {
    return { message: `step ${step.number} not found in the spec algorithm` };
  }
  const quoted = extractFirstQuotedText(step.text);
  if (quoted === null) return null;
  const allRendered = [...variants, ...descendants];
  // A TLA+ comment may abbreviate a long quote with an ellipsis; each quoted
  // piece must still appear in one of the step's rendered variants.
  const quotedPieces = quoted.split(/(?:\.\.\.|…)/).filter(
    (piece) => normalize(piece).length > 0
  );
  const pieceAppears = (piece) => {
    const normalizedQuoted = normalize(piece);
    const squashedQuoted = squash(piece);
    return allRendered.some((rendered) => {
      const normalizedRendered = normalize(rendered);
      const squashedRendered = squash(rendered);
      if (!normalizedQuoted) return true;
      if (
        normalizedRendered.includes(normalizedQuoted) ||
        squashedRendered.includes(squashedQuoted)
      ) {
        return true;
      }
      return (
        (normalizedRendered.length >= 12 &&
          normalizedQuoted.includes(normalizedRendered)) ||
        (squashedRendered.length >= 12 &&
          squashedQuoted.includes(squashedRendered))
      );
    });
  };
  const found = quotedPieces.every(pieceAppears);
  if (!found) {
    return {
      message: `step ${step.number} quoted text not found in the spec`,
      expected: allRendered[0],
      actual: step.text,
    };
  }
  return null;
}

/** Compare a TLA+ step against every anchor its declaration links to. */
async function compareTlaStep(record, step, documents, options) {
  const candidates = step.anchors ?? [
    { url: record.url, anchor: record.anchor },
  ];
  let firstIssue = null;
  for (const candidate of candidates) {
    const $ = await loadDocument(candidate.url, documents, options);
    if ($ === null) continue;
    const issue = compareTlaStepAgainstAnchor($, candidate.anchor, step);
    if (issue === null) return null;
    if (
      firstIssue === null ||
      (firstIssue.message.includes("not found") &&
        !issue.message.includes("not found"))
    ) {
      firstIssue = issue;
    }
  }
  return (
    firstIssue ?? {
      message: `step ${step.number} not found in the spec algorithm`,
    }
  );
}

/**
 * Parse a Rust file into anchor declarations with their step comments, plus the
 * step comments that quote another algorithm's steps.
 */
function parseAnchors(file, source) {
  const lines = source.split("\n");
  const records = [];
  const foreignSteps = [];
  let pendingAnchor = null;
  let currentRecord = null;

  for (let index = 0; index < lines.length; index += 1) {
    const line = lines[index];

    const anchorMatch = DOC_ANCHOR_PATTERN.exec(line);
    if (anchorMatch) {
      pendingAnchor = { url: anchorMatch[1], line: index + 1 };
      continue;
    }

    const declarationMatch = DECLARATION_PATTERN.exec(line);
    if (declarationMatch) {
      currentRecord = pendingAnchor
        ? anchorRecord(file, pendingAnchor, declarationMatch[1], index, lines)
        : null;
      if (currentRecord) records.push(currentRecord);
      pendingAnchor = null;
      continue;
    }

    const fieldMatch = pendingAnchor ? FIELD_PATTERN.exec(line) : null;
    if (fieldMatch) {
      const record = anchorRecord(file, pendingAnchor, "field", index, lines);
      if (record) records.push(record);
      pendingAnchor = null;
      currentRecord = null;
      continue;
    }

    const foreignStepMatch = FOREIGN_STEP_PATTERN.exec(line);
    if (foreignStepMatch) {
      const collected = collectStepText(lines, index, foreignStepMatch[4]);
      foreignSteps.push({
        file,
        line: index + 1,
        url: foreignStepMatch[3],
        number: foreignStepMatch[1],
        timeline: normalizeTimeline(foreignStepMatch[2]),
        text: collected.text,
      });
      index = collected.lastIndex;
      continue;
    }

    const stepMatch = STEP_PATTERN.exec(line);
    if (stepMatch && currentRecord) {
      const collected = collectStepText(lines, index, stepMatch[3]);
      currentRecord.steps.push({
        line: index + 1,
        number: stepMatch[1],
        timeline: normalizeTimeline(stepMatch[2]),
        text: collected.text,
      });
      index = collected.lastIndex;
    }
  }

  return { records, foreignSteps };
}

/** Build the record for the declaration a spec anchor doc comment precedes. */
function anchorRecord(file, pendingAnchor, kind, declarationIndex, lines) {
  const fragmentIndex = pendingAnchor.url.lastIndexOf("#");
  if (fragmentIndex === -1 || fragmentIndex === pendingAnchor.url.length - 1) {
    return null;
  }
  const bodyLines = kind === "field" ? [lines[declarationIndex]] : collectBodyLines(lines, declarationIndex);
  return {
    file,
    line: pendingAnchor.line,
    kind,
    anchor: pendingAnchor.url.slice(fragmentIndex + 1),
    url: pendingAnchor.url.slice(0, fragmentIndex),
    steps: [],
    endLine: declarationIndex + bodyLines.length,
    bodyCommentBlocks: collectBodyCommentBlocks(bodyLines),
  };
}

/**
 * Collect the comment lines inside a declaration body, grouped into runs of
 * consecutive comment lines.
 */
function collectBodyCommentBlocks(bodyLines) {
  const blocks = [];
  let run = [];
  const flush = () => {
    if (run.length) blocks.push(run);
    run = [];
  };

  for (const line of bodyLines) {
    const commentMatch = COMMENT_PATTERN.exec(line);
    if (!commentMatch) {
      flush();
      continue;
    }
    const comment = commentMatch[1].trim();
    // Step, Note and TODO lines are annotations of their own, not the
    // definition's wording.
    if (
      STEP_COMMENT_PATTERN.test(comment) ||
      comment.startsWith("Note:") ||
      comment.startsWith("TODO")
    ) {
      flush();
      continue;
    }
    run.push(comment);
  }
  flush();
  return blocks;
}

/** The lines of a declaration's body, from the declaration to its closing brace. */
function collectBodyLines(lines, declarationIndex) {
  const body = [];
  let depth = 0;
  let opened = false;

  for (let index = declarationIndex; index < lines.length; index += 1) {
    const line = lines[index];
    body.push(line);
    const code = codeWithoutStringsAndComments(line);
    for (const character of code) {
      if (character === "{") {
        depth += 1;
        opened = true;
      } else if (character === "}") {
        depth -= 1;
      }
    }
    if (opened && depth <= 0) break;
    if (!opened && code.trim().endsWith(";")) break;
  }
  return body;
}

/** Drop comments, string literals, raw strings and char literals from a line. */
function codeWithoutStringsAndComments(line) {
  let code = "";
  let index = 0;
  while (index < line.length) {
    const character = line[index];

    if (character === "/" && line[index + 1] === "/") break;

    const rawString = /^(?:br?|r)(#*)"/.exec(line.slice(index));
    if (rawString) {
      const terminator = `"${rawString[1]}`;
      const end = line.indexOf(terminator, index + rawString[0].length);
      if (end === -1) break;
      index = end + terminator.length;
      continue;
    }

    if (character === '"') {
      index += 1;
      while (index < line.length && line[index] !== '"') {
        index += line[index] === "\\" ? 2 : 1;
      }
      index += 1;
      continue;
    }

    if (character === "'") {
      // A char literal has its closing quote one character away; otherwise the
      // apostrophe opens a lifetime.
      if (line[index + 2] === "'") {
        index += 3;
        continue;
      }
      if (line[index + 1] === "\\" && line[index + 3] === "'") {
        index += 4;
        continue;
      }
    }

    code += character;
    index += 1;
  }
  return code;
}

function collectStepText(lines, startIndex, firstLine) {
  const parts = [firstLine.trim()];
  let index = startIndex + 1;
  for (; index < lines.length; index += 1) {
    const line = lines[index];
    if (line.trim() === "") break;
    if (STEP_PATTERN.test(line)) break;
    if (FOREIGN_STEP_PATTERN.test(line)) break;
    const commentMatch = COMMENT_PATTERN.exec(line);
    if (!commentMatch) break;
    const comment = commentMatch[1].trim();
    if (comment.startsWith("Note:") || comment.startsWith("TODO")) break;
    parts.push(comment);
  }
  return { text: parts.join(" "), lastIndex: index - 1 };
}

function normalize(value) {
  const unquoted = value.replace(/^["'“”]+|["'“”]+$/g, "");
  return unquoted
    .toLowerCase()
    .replace(/[^a-z0-9]+/g, " ")
    .trim();
}

function extractQuotedText(comment) {
  const trimmed = comment.trim();
  // Only treat the comment as quoted when it starts with a quote; an unquoted
  // comment may still contain quoted literals such as "InvalidStateError".
  if (trimmed.startsWith('"')) {
    const lastQuote = trimmed.lastIndexOf('"');
    if (lastQuote > 0) {
      return trimmed.slice(1, lastQuote);
    }
  }
  const dashIndex = trimmed.search(/\s+[—-]\s+/);
  return dashIndex === -1 ? trimmed : trimmed.slice(0, dashIndex);
}

function firstWords(value, count) {
  return normalize(value).split(" ").slice(0, count).join(" ");
}

function squash(value) {
  return value.toLowerCase().replace(/[^a-z0-9]/g, "");
}

function stepTextMatches(comment, renderedStep) {
  const quoted = extractQuotedText(comment);
  const normalizedComment = normalize(quoted);
  const normalizedStep = normalize(renderedStep);
  if (!normalizedComment) return true;
  if (normalizedStep.startsWith(normalizedComment)) return true;
  if (normalizedComment.startsWith(normalizedStep)) return true;
  // Superscripts lose their caret when HTML is rendered to text (2^32
  // becomes 232), so compare again with all separators removed.
  const squashedStep = squash(renderedStep);
  const squashedComment = squash(quoted);
  if (
    squashedStep.startsWith(squashedComment) ||
    squashedComment.startsWith(squashedStep)
  ) {
    return true;
  }
  return firstWords(quoted, 6) === firstWords(renderedStep, 6);
}

/** Normalize a timeline label ("device", "Device timeline") to "device timeline". */
function normalizeTimeline(value) {
  if (!value) return null;
  const timeline = value.trim().toLowerCase().replace(/\s+/g, " ");
  if (!timeline) return null;
  return timeline.endsWith(" timeline") ? timeline : `${timeline} timeline`;
}

function addStepText(map, number, text, timeline) {
  const keys = [number];
  if (timeline) keys.push(`${timeline}|${number}`);
  for (const key of keys) {
    const variants = map.get(key);
    if (variants === undefined) {
      map.set(key, [text]);
    } else if (!variants.includes(text)) {
      variants.push(text);
    }
  }
}

function collectAlgorithmSteps($, $orderedList, parentNumber, map, timeline = null) {
  $orderedList.children("li").each((index, listItem) => {
    const $listItem = $(listItem);
    const fullNumber = parentNumber
      ? `${parentNumber}.${index + 1}`
      : `${index + 1}`;

    const $clone = $listItem.clone();
    $clone.find("ol").remove();
    $clone.find("dl").remove();
    $clone.find("div.dfn-panel").remove();
    addStepText(map, fullNumber, $clone.text().trim(), timeline);

    // Some generated specs (bikeshed) keep nested numbering as literal text
    // in separate paragraphs of the same list item, e.g. "2.1 Run ...".
    $listItem.find("p").each((_paragraphIndex, paragraph) => {
      const paragraphText = $(paragraph).text().trim();
      const embedded = /^(\d+(?:\.\d+)+)\.?\s+([\s\S]*)$/.exec(paragraphText);
      if (embedded) {
        addStepText(map, embedded[1], embedded[2], timeline);
      }
    });

    const $nestedList = $listItem
      .find("ol")
      .filter((_, nested) => $(nested).parent().closest("ol").is($orderedList));
    if ($nestedList.length) {
      // A nested <div data-timeline> block switches the timeline of its
      // steps while keeping their full dotted number (WebGPU's "Issue the
      // following steps on contentTimeline" branches).
      const $nestedTimeline = $nestedList.closest("div[data-timeline]");
      const nestedTimeline = $nestedTimeline.length
        ? normalizeTimeline($nestedTimeline.attr("data-timeline"))
        : timeline;
      collectAlgorithmSteps($, $nestedList, fullNumber, map, nestedTimeline);
    }
  });
}

function collectFromAlgorithmContainer($, $algorithm, map) {
  const tag = ($algorithm.prop("tagName") || "").toLowerCase();
  if (tag === "ol") {
    collectAlgorithmSteps($, $algorithm, "", map);
    return;
  }
  // WebGPU splits an algorithm's steps across timeline blocks, each with its
  // own <ol> whose numbering restarts at 1.  Key those steps by their
  // timeline so a `// Step N (Device timeline):` comment checks the right
  // list, and keep the plain key for unqualified comments.
  const $timelineBlocks = $algorithm.children("div[data-timeline]");
  if ($timelineBlocks.length) {
    $timelineBlocks.each((_index, block) => {
      const $block = $(block);
      const timeline = normalizeTimeline($block.attr("data-timeline"));
      $block.children("ol").each((_listIndex, list) => {
        collectAlgorithmSteps($, $(list), "", map, timeline);
      });
    });
    return;
  }
  const ownTimeline = normalizeTimeline($algorithm.attr("data-timeline"));
  const $orderedList = $algorithm.children("ol").first();
  if ($orderedList.length) {
    collectAlgorithmSteps($, $orderedList, "", map, ownTimeline);
  }
}

function collectFromSection($, $heading, level, map) {
  let element = $heading.next();
  while (element.length) {
    const tag = (element.prop("tagName") || "").toLowerCase();
    if (tag && /^h[1-6]$/.test(tag) && parseInt(tag[1]) <= level) break;
    if (tag === "div" && element.attr("data-algorithm") !== undefined) {
      collectFromAlgorithmContainer($, element, map);
    } else if (tag === "ol" && element.attr("class") === "algorithm") {
      collectFromAlgorithmContainer($, element, map);
    } else if (tag === "ol") {
      // bikeshed-style specs use a plain <ol> after "must run these steps".
      const previousText = element.prev().text().trim();
      if (/run (?:these|the following) steps/i.test(previousText)) {
        collectAlgorithmSteps($, element, "", map);
      }
    }
    element = element.next();
  }
}

function collectStepsForAnchor($, anchor) {
  const map = new Map();
  const $element = $(`[id="${anchor}"]`).first();
  if (!$element.length) return map;

  const tagName = ($element.prop("tagName") || "").toLowerCase();

  if (tagName === "div" && $element.attr("data-algorithm") !== undefined) {
    collectFromAlgorithmContainer($, $element, map);
    return map;
  }
  if (tagName === "ol" && $element.attr("class") === "algorithm") {
    collectFromAlgorithmContainer($, $element, map);
    return map;
  }

  const enclosing = findRenderableContainer($, $element);
  if (enclosing?.type === "algorithm") {
    collectFromAlgorithmContainer($, enclosing.container, map);
    // A getter and a setter (an attribute's define and get, a method's
    // overloads) are separate algorithm containers that share one dfn: the
    // following container whose prose links back to this anchor holds the
    // other one's steps.
    const $container =
      $(enclosing.container).closest("div[data-algorithm]").length > 0
        ? $(enclosing.container).closest("div[data-algorithm]")
        : $(enclosing.container);
    let $next = $container.nextAll("div[data-algorithm]").first();
    while (
        $next.length &&
        $next
          .children("p")
          .first()
          .find(`a[href="#${anchor}"]`).length > 0
      ) {
      collectFromAlgorithmContainer($, $next, map);
      $next = $next.nextAll("div[data-algorithm]").first();
    }
    return map;
  }

  if (/^h[1-6]$/.test(tagName)) {
    collectFromSection($, $element, parseInt(tagName[1]), map);
    return map;
  }

  // A dfn nested inside an algorithm's own list: the algorithm is that
  // list, not whatever the enclosing section happens to contain.
  const $enclosingList = $element.closest("ol");
  if ($enclosingList.length) {
    let $rootList = $enclosingList;
    while ($rootList.parent().closest("ol").length) {
      $rootList = $rootList.parent().closest("ol");
    }
    collectAlgorithmSteps($, $rootList, "", map);
    return map;
  }

  // Bikeshed definition-list layout (WebGPU): the method's <dfn> sits in the
  // <dt> and its algorithm container in the sibling <dd>.
  const $definitionItem = $element.closest("dt, dd");
  if ($definitionItem.length) {
    const $definition =
      ($definitionItem.prop("tagName") || "").toLowerCase() === "dt"
        ? $definitionItem.next("dd")
        : $definitionItem;
    const $algorithm = $definition.find("div[data-algorithm]").first();
    if ($algorithm.length) {
      collectFromAlgorithmContainer($, $algorithm, map);
      return map;
    }
  }

  // A dfn defined in prose (an IDL attribute or method, a concept): its
  // steps are the list inside the same definition item, or the list that
  // follows the paragraph defining it.  Never fall back to the whole section:
  // that compares the comment against an unrelated algorithm that happens to
  // appear later in the section.
  const $item = $element.closest("dd, dt");
  const $block = $item.length ? $item : $element.closest("p");
  if ($block.length) {
    const $list = $block.find("ol").first();
    if ($list.length) {
      collectAlgorithmSteps($, $list, "", map);
      return map;
    }
    const $followingList = $block.nextAll("ol").first();
    if ($followingList.length) {
      collectAlgorithmSteps($, $followingList, "", map);
    }
    // The definition's paragraph sits in an algorithm container; a sibling
    // container whose prose links back to the same anchor is the other half of
    // a getter/setter pair.
    const $blockAlgorithm = $block.closest("div[data-algorithm]");
    if ($blockAlgorithm.length) {
      let $next = $blockAlgorithm.nextAll("div[data-algorithm]").first();
      while (
        $next.length &&
        $next
          .children("p")
          .first()
          .find(`a[href="#${anchor}"]`).length > 0
      ) {
        collectFromAlgorithmContainer($, $next, map);
        $next = $next.nextAll("div[data-algorithm]").first();
      }
    }
    return map;
  }

  const parentSection = findParentSectionEl($, $element);
  if (parentSection) {
    const $heading = $(`[id="${parentSection.id}"]`).first();
    if ($heading.length) {
      const headingTag = ($heading.prop("tagName") || "").toLowerCase();
      collectFromSection($, $heading, parseInt(headingTag[1]), map);
    }
  }
  return map;
}

/**
 * The prose definition an anchor names, when the spec defines it with a
 * behavior sentence instead of numbered steps.
 */
function proseDefinitionForRecord($, record) {
  if (record.kind !== "fn" || record.steps.length > 0) return null;
  const $element = $(`[id="${record.anchor}"]`).first();
  const $block = definitionBlockFor($, $element);
  if (!$block) return null;
  const prose = definitionProse($, $block);
  if (!prose || !PROSE_BEHAVIOR_PATTERN.test(prose)) return null;
  if (hasNumberedSteps($, $block, prose)) return null;
  const linked = linkedDefinitionProse($, $block, record.anchor);
  // The anchor names an attribute whose setter is a numbered algorithm: the
  // getter (prose) and setter (steps) share one anchor, so the code may be
  // either half and only the setter's step comments say which.
  if (linked.some((definition) => definition.hasSteps)) return null;
  const candidates = [prose, ...linked.map((definition) => definition.prose)].filter(
    (candidate) => PROSE_BEHAVIOR_PATTERN.test(candidate)
  );
  return { definition: prose, candidates };
}

/** The block whose prose defines an anchor. */
function definitionBlockFor($, $element) {
  const $item = $element.closest("dd, dt");
  let $block = $item.length ? $item : $element.closest("p");
  if (!$block.length) {
    // A prose algorithm can sit directly in its algorithm container with no
    // wrapping <p> (WebGPU's "To listen for timeline event ...").
    const $algorithm = $element.closest("div[data-algorithm]");
    if ($algorithm.length) $block = $algorithm;
  }
  if (!$block.length) return null;
  if (($block.prop("tagName") || "").toLowerCase() === "dt") {
    const $definition = $block.next("dd");
    if ($definition.length) $block = $definition;
  }
  return $block;
}

/** The defining prose of a block, without any nested step list or dfn panel. */
function definitionProse($, $block) {
  const $clone = $block.clone();
  $clone.find("ol, dl, div.dfn-panel").remove();
  return $clone
    .text()
    .replace(/\s+/g, " ")
    .trim();
}

/** Whether the definition introduces a numbered step list rather than prose. */
function hasNumberedSteps($, $block, prose) {
  if ($block.find("ol").length) return true;
  return (
    $block.nextAll("ol").length > 0 &&
    /(?:following|these) steps|steps are as follows|steps are:|steps:|:\s*$/i.test(prose)
  );
}

/** The header prose of sibling algorithm containers defining the same anchor. */
function linkedDefinitionProse($, $block, anchor) {
  const definitions = [];
  const $container = $block.closest("div[data-algorithm]");
  if (!$container.length) return definitions;
  // A getter and a setter share one anchor, and another interface's getter for
  // the same member name can sit between the two, so look a few containers
  // ahead and take the ones that link back to this anchor.
  let $next = $container.nextAll("div[data-algorithm]").first();
  let scanned = 0;
  while ($next.length && scanned < 4) {
    const $header = $next.children("p").first();
    if ($header.find(`a[href="#${anchor}"]`).length) {
      const headerProse = definitionProse($, $header);
      if (headerProse) {
        definitions.push({
          prose: headerProse,
          hasSteps: $next.children("ol").length > 0,
        });
      }
    }
    $next = $next.nextAll("div[data-algorithm]").first();
    scanned += 1;
  }
  return definitions;
}

/** Whether a body comment quotes the definition's wording. */
function proseTextMatches(comment, prose) {
  const normalizedComment = normalize(comment);
  if (normalizedComment.length < 12) return false;
  const normalizedProse = normalize(prose);
  if (normalizedProse.startsWith(normalizedComment)) return true;
  if (normalizedComment.startsWith(normalizedProse)) return true;
  return firstWords(comment, 6) === firstWords(prose, 6);
}

/** Every suffix of every consecutive comment run, so a lead-in line does not hide the quote. */
function commentSuffixes(blocks) {
  return blocks.flatMap((block) =>
    block.map((_line, index) => block.slice(index).join(" "))
  );
}

/**
 * The lines `git diff <base>` adds or changes in each file, keyed by the file
 * path.  A `null` value marks a file git does not track, so every line of it
 * counts as changed.
 */
function collectChangedLines(files, base) {
  const changed = new Map();
  for (const file of files) {
    let output;
    try {
      output = execFileSync("git", ["diff", "-U0", "--no-color", base, "--", file], {
        encoding: "utf-8",
        stdio: ["ignore", "pipe", "ignore"],
      });
    } catch {
      // Not a git checkout: every line counts as changed.
      changed.set(file, null);
      continue;
    }

    if (output.trim() === "") {
      changed.set(file, isTrackedByGit(file) ? new Set() : null);
      continue;
    }

    const lines = new Set();
    for (const match of output.matchAll(/^@@ -\d+(?:,\d+)? \+(\d+)(?:,(\d+))? @@/gm)) {
      const start = Number(match[1]);
      const count = match[2] === undefined ? 1 : Number(match[2]);
      for (let line = start; line < start + count; line += 1) lines.add(line);
    }
    changed.set(file, lines);
  }
  return changed;
}

function isTrackedByGit(file) {
  try {
    execFileSync("git", ["ls-files", "--error-unmatch", "--", file], {
      stdio: ["ignore", "ignore", "ignore"],
    });
    return true;
  } catch {
    return false;
  }
}

function recordChanged(changedLines, record) {
  if (changedLines === null) return true;
  for (let line = record.line; line <= record.endLine; line += 1) {
    if (changedLines.has(line)) return true;
  }
  return false;
}

async function loadDocument(url, documents, options) {
  let $ = documents.get(url);
  if ($ !== undefined) return $;
  try {
    $ = await getDoc(url, options);
  } catch {
    $ = null;
  }
  documents.set(url, $);
  return $;
}

/** Compare one step comment with the algorithm step the spec renders. */
function compareStep($, anchor, step) {
  const stepMap = collectStepsForAnchor($, anchor);
  // An anchor defined in prose (an IDL attribute or method, a concept) has
  // no numbered algorithm, so only the anchor itself is checked.
  if (stepMap.size === 0) return null;
  const timeline = normalizeTimeline(step.timeline);
  const variants = stepMap.get(timeline ? `${timeline}|${step.number}` : step.number);
  if (variants === undefined) {
    return {
      message: timeline
        ? `step ${step.number} not found in the ${timeline} steps`
        : `step ${step.number} not found in the spec algorithm`,
    };
  }
  if (!variants.some((rendered) => stepTextMatches(step.text, rendered))) {
    return {
      message: `step ${step.number} text does not match the spec`,
      expected: variants[0],
      actual: step.text,
    };
  }
  return null;
}

export async function verifyPaths(paths, options = {}) {
  const files = [];
  for (const path of paths) {
    files.push(...(await collectSourceFiles(path)));
  }

  const records = [];
  const foreignSteps = [];
  for (const file of files) {
    const source = await readFile(file, "utf-8");
    const parsed = file.endsWith(".tla")
      ? parseTlaAnchors(file, source)
      : parseAnchors(file, source);
    records.push(...parsed.records);
    foreignSteps.push(...parsed.foreignSteps);
  }

  const issues = [];
  const documents = new Map();
  let checkedAnchors = 0;
  let checkedSteps = 0;
  let checkedProse = 0;
  const changedLines = options.changed
    ? collectChangedLines(files, options.base ?? "HEAD")
    : undefined;

  const inScope = (changed, issueLine, record) => {
    if (changedLines === undefined) return true;
    if (issueLine !== undefined) {
      return changed === null || changed.has(issueLine);
    }
    return recordChanged(changed, record);
  };

  for (const record of records) {
    const changed = changedLines?.get(record.file) ?? new Set();
    let $ = documents.get(record.url);
    if ($ === undefined) {
      try {
        $ = await getDoc(record.url, options);
      } catch (error) {
        const message = error instanceof Error ? error.message : String(error);
        issues.push({
          file: record.file,
          line: record.line,
          anchor: record.anchor,
          message: `could not fetch ${record.url}: ${message}`,
        });
        $ = null;
      }
      documents.set(record.url, $);
    }

    if ($ === null) continue;

    const $element = $(`[id="${record.anchor}"]`).first();
    if (!$element.length) {
      if (inScope(changed, undefined, record)) {
        issues.push({
          file: record.file,
          line: record.line,
          anchor: record.anchor,
          message: `anchor not found in ${record.url}`,
        });
      }
      continue;
    }

    checkedAnchors += 1;
    const prose = proseDefinitionForRecord($, record);
    if (prose !== null) {
      checkedProse += 1;
      const quoted = commentSuffixes(record.bodyCommentBlocks).some((comment) =>
        prose.candidates.some((candidate) => proseTextMatches(comment, candidate))
      );
      if (!quoted && inScope(changed, undefined, record)) {
        issues.push({
          file: record.file,
          line: record.line,
          anchor: record.anchor,
          message: "prose definition's wording is not quoted in the body",
          expected: prose.definition,
          actual: "(no matching // comment)",
        });
      }
    }
    for (const step of record.steps) {
      checkedSteps += 1;
      const issue =
        record.kind === "tla"
          ? await compareTlaStep(record, step, documents, options)
          : compareStep($, record.anchor, step);
      if (issue && inScope(changed, step.line, record)) {
        issues.push({ file: record.file, line: step.line, anchor: record.anchor, ...issue });
      }
    }
  }


  for (const step of foreignSteps) {
    const changed = changedLines?.get(step.file) ?? new Set();
    if (!inScope(changed, step.line)) continue;
    const fragmentIndex = step.url.lastIndexOf("#");
    if (fragmentIndex === -1 || fragmentIndex === step.url.length - 1) {
      issues.push({
        file: step.file,
        line: step.line,
        anchor: step.url,
        message: "step comment's spec URL has no anchor",
      });
      continue;
    }
    const url = step.url.slice(0, fragmentIndex);
    const anchor = step.url.slice(fragmentIndex + 1);
    const $ = await loadDocument(url, documents, options);
    if ($ === null) {
      issues.push({
        file: step.file,
        line: step.line,
        anchor,
        message: `could not fetch ${url}`,
      });
      continue;
    }
    if (!$(`[id="${anchor}"]`).first().length) {
      issues.push({
        file: step.file,
        line: step.line,
        anchor,
        message: `anchor not found in ${url}`,
      });
      continue;
    }
    checkedSteps += 1;
    const issue = compareStep($, anchor, step);
    if (issue) {
      issues.push({ file: step.file, line: step.line, anchor, ...issue });
    }
  }

  return { checkedAnchors, checkedSteps, checkedProse, issues };
}

export function formatVerifyReport(report, root) {
  const lines = [];
  for (const issue of report.issues) {
    lines.push(
      `${relative(root, issue.file)}:${issue.line} ${issue.anchor}: ${issue.message}`
    );
    if (issue.expected !== undefined && issue.actual !== undefined) {
      lines.push(`  spec: ${issue.expected}`);
      lines.push(`  code: ${issue.actual}`);
    }
  }
  lines.push(
    `\nChecked ${report.checkedAnchors} anchors, ${report.checkedSteps} step comments ` +
      `and ${report.checkedProse} prose definitions: ` +
      `${report.issues.length} issue${report.issues.length === 1 ? "" : "s"}.`
  );
  return lines.join("\n");
}
