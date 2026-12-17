#!/usr/bin/env python3
"""Compare every numeric token in summary.tex against SUMMARY_2PAGE.md.

Fails loud (non-zero exit) if any number differs, moves, is added, or is dropped.
"""

from __future__ import annotations

import difflib
import re
import sys
from pathlib import Path

NUM_RE = re.compile(r"[+-]?\d+(?:,\d{3})*(?:\.\d+)?")


def extract_md_numbers(md_text: str) -> list[str]:
    # Keep figure captions, drop image file paths in ![caption](path)
    text = re.sub(r"!\[([^\]]*)\]\([^)]*\)", r"\1", md_text)
    # Drop markdown table alignment separator lines
    lines = [
        ln for ln in text.splitlines()
        if not re.match(r"^\s*\|[\s:\-|]+\|\s*$", ln)
    ]
    cleaned = "\n".join(lines)
    return NUM_RE.findall(cleaned)


def strip_braced_arg(text: str, pos: int) -> tuple[str, int]:
    """Read a balanced {...} group starting at pos (pointing at '{')."""
    assert text[pos] == "{", f"Expected '{{' at {pos}"
    depth = 0
    start = pos + 1
    i = pos
    while i < len(text):
        ch = text[i]
        if ch == "\\" and i + 1 < len(text):
            i += 2
            continue
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return text[start:i], i + 1
        i += 1
    raise ValueError(f"Unbalanced '{{' starting at {pos}")


def strip_command_with_args(text: str, cmd: str, drop_args: int, keep_last: bool = False) -> str:
    """Remove \\cmd[opt]{a1}{a2}... optionally keeping the final braced argument."""
    pattern = re.compile(r"\\" + re.escape(cmd) + r"(?![A-Za-z])")
    out: list[str] = []
    pos = 0
    while True:
        m = pattern.search(text, pos)
        if not m:
            out.append(text[pos:])
            break
        out.append(text[pos:m.start()])
        i = m.end()
        # Skip optional [...] argument if present
        while i < len(text) and text[i] in " \t":
            i += 1
        if i < len(text) and text[i] == "[":
            depth = 0
            while i < len(text):
                if text[i] == "[":
                    depth += 1
                elif text[i] == "]":
                    depth -= 1
                    if depth == 0:
                        i += 1
                        break
                i += 1
        args: list[str] = []
        for _ in range(drop_args):
            while i < len(text) and text[i] in " \t":
                i += 1
            if i < len(text) and text[i] == "{":
                arg_val, i = strip_braced_arg(text, i)
                args.append(arg_val)
        if keep_last and args:
            out.append(args[-1])
        pos = i
    return "".join(out)


def extract_tex_numbers(tex_text: str) -> list[str]:
    m_start = re.search(r"\\begin\{document\}", tex_text)
    m_end = re.search(r"\\end\{document\}", tex_text)
    if not m_start or not m_end:
        raise ValueError("summary.tex missing \\begin{document} or \\end{document}")
    body = tex_text[m_start.end():m_end.start()]

    # Remove LaTeX line comments (unescaped %)
    body = re.sub(r"(?<!\\)%[^\n]*", "", body)

    # First pass: resolve caption counters and labels (Figure 1..N, Table 1..M)
    counters = {"figure": 0, "table": 0}
    labels: dict[str, str] = {}

    def replace_caption(match: re.Match[str]) -> str:
        kind = match.group(1)
        if kind not in counters:
            raise ValueError(f"Unexpected captionof kind: {kind}")
        counters[kind] += 1
        num_str = str(counters[kind])
        # Look ahead for optional \label{...} right after caption argument
        return f"__CAPTION_NUM_{kind}_{num_str}__ "

    # Walk captions with balanced braces to find associated \label{...}
    out_parts: list[str] = []
    pos = 0
    cap_re = re.compile(r"\\captionof\{(figure|table)\}\{")
    while True:
        m = cap_re.search(body, pos)
        if not m:
            out_parts.append(body[pos:])
            break
        out_parts.append(body[pos:m.start()])
        kind = m.group(1)
        counters[kind] += 1
        num_str = str(counters[kind])
        cap_content, next_pos = strip_braced_arg(body, m.end() - 1)
        # Check for immediate \label{...}
        lbl_m = re.match(r"\s*\\label\{([^}]+)\}", body[next_pos:])
        if lbl_m:
            labels[lbl_m.group(1)] = num_str
            next_pos += lbl_m.end()
        out_parts.append(f"{num_str} {cap_content}")
        pos = next_pos
    body = "".join(out_parts)

    # Resolve \ref{...} to its recorded counter (fail loud if unknown)
    def resolve_ref(m: re.Match[str]) -> str:
        key = m.group(1)
        if key not in labels:
            raise ValueError(f"Unresolved \\ref{{{key}}} in summary.tex (known: {sorted(labels)})")
        return labels[key]

    body = re.sub(r"\\ref\{([^}]+)\}", resolve_ref, body)

    # Strip pure layout commands (and their layout arguments)
    body = re.sub(r"\\begin\{multicols\}\{\d+\}", "", body)
    body = re.sub(r"\\end\{multicols\}", "", body)
    body = re.sub(r"\\begin\{tabular[*x]?\}(?:\[[^\]]*\])?(?:\{[^}]*\})?(?:\{[^}]*\})?", "", body)
    body = re.sub(r"\\end\{tabular[*x]?\}", "", body)
    body = re.sub(r"\\begin\{(?:minipage|SummaryFigure|SummaryTable|center)\}(?:\[[^\]]*\])?(?:\{[^}]*\})?", "", body)
    body = re.sub(r"\\end\{(?:minipage|SummaryFigure|SummaryTable|center)\}", "", body)
    body = re.sub(r"\\hrule\s+height\s+[0-9.]+(?:pt|mm|cm|in|em|ex)", "", body)
    body = re.sub(r"@\{\\extracolsep\{\\fill\}\}[^{}\n]*", "", body)
    body = re.sub(r"@\{\\hspace\{[^}]*\}\}", "", body)

    for cmd, nargs in [
        ("includegraphics", 1),
        ("label", 1),
        ("vspace", 1),
        ("hspace", 1),
        ("needspace", 1),
        ("fontsize", 2),
        ("renewcommand", 2),
        ("setlength", 2),
        ("color", 1),
        ("rowcolor", 1),
        ("PrintSelectedReferences", 1),
    ]:
        body = strip_command_with_args(body, cmd, nargs, keep_last=False)

    # Commands whose last braced argument holds document text
    body = strip_command_with_args(body, "multicolumn", 3, keep_last=True)
    body = strip_command_with_args(body, "fcolorbox", 3, keep_last=True)

    # Remove remaining LaTeX command names (keep their braced text content)
    body = re.sub(r"\\[A-Za-z]+\*?", " ", body)
    # Remove math delimiters and braces
    body = body.replace("$", "").replace("{", "").replace("}", "")
    return NUM_RE.findall(body)


def main() -> int:
    if len(sys.argv) != 3:
        print("Usage: check_numbers.py <SUMMARY_2PAGE.md> <summary.tex>", file=sys.stderr)
        return 2

    md_path = Path(sys.argv[1])
    tex_path = Path(sys.argv[2])
    md_nums = extract_md_numbers(md_path.read_text(encoding="utf-8"))
    tex_nums = extract_tex_numbers(tex_path.read_text(encoding="utf-8"))

    if md_nums == tex_nums:
        print(f"checked {len(md_nums)} numbers in {md_path.name} vs {len(tex_nums)} in {tex_path.name}: 0 differences")
        return 0

    sm = difflib.SequenceMatcher(None, md_nums, tex_nums)
    diffs = 0
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag == "equal":
            continue
        diffs += max(i2 - i1, j2 - j1)
        print(f"DIFF [{tag}] md[{i1}:{i2}]={md_nums[i1:i2]} vs tex[{j1}:{j2}]={tex_nums[j1:j2]}", file=sys.stderr)
    print(f"FAILED: {diffs} differences (md={len(md_nums)}, tex={len(tex_nums)})", file=sys.stderr)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
