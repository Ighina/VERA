#!/usr/bin/env python3
"""
Static checks on the manuscript, for when no LaTeX toolchain is at hand.

Catches the failures that would otherwise only surface at build time, or worse,
not at all:

- a ``\\Vera*`` macro used in the paper but not defined in ``numbers.tex``
  (undefined control sequence -> the build dies);
- a citation key with no entry in ``references.bib`` (silent ``[?]``);
- Markdown left in the LaTeX (``**bold**`` renders as literal asterisks);
- numeric placeholder citations such as ``[1, 2]`` left from drafting;
- ``\\ref`` to a label that does not exist;
- how many quantities are still ``\\VeraTBD``.

    python tools/check_paper.py NeurIPS_Paper_Source
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

MACRO_DEF = re.compile(r"\\providecommand\{\\(\w+)\}\{(.*)\}")
MACRO_USE = re.compile(r"\\(Vera\w+)")
CITE = re.compile(r"\\cite[tp]?\*?\{([^}]+)\}")
BIB_KEY = re.compile(r"@\w+\{([^,]+),")
LABEL = re.compile(r"\\label\{([^}]+)\}")
REF = re.compile(r"\\(?:page)?ref\{([^}]+)\}")
NUMERIC_CITE = re.compile(r"(?<![\w\\])\[\d+(?:\s*,\s*\d+)*\]")
MARKDOWN = re.compile(r"\*\*[^*]+\*\*|(?<![\w`])`[^`]+`(?![\w`])")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source_dir", nargs="?", default="NeurIPS_Paper_Source")
    parser.add_argument("--main", default="main.tex")
    parser.add_argument("--numbers", default="numbers.tex")
    parser.add_argument("--bib", default="references.bib")
    args = parser.parse_args()

    root = Path(args.source_dir)
    main_tex = (root / args.main).read_text(encoding="utf-8")
    numbers = (root / args.numbers)
    bib = (root / args.bib)

    problems: list[str] = []
    notes: list[str] = []

    defined: dict[str, str] = {}
    if numbers.is_file():
        for name, value in MACRO_DEF.findall(numbers.read_text(encoding="utf-8")):
            defined[name] = value
    else:
        problems.append(f"{numbers} does not exist — run tools/paper_numbers.py")

    used = set(MACRO_USE.findall(main_tex)) - {"VeraTBD"}
    undefined = sorted(used - set(defined))
    if undefined:
        problems.append(
            "macros used but not defined (undefined control sequence): "
            + ", ".join("\\" + m for m in undefined)
        )
    tbd = sorted(n for n, v in defined.items() if "VeraTBD" in v and n in used)
    if tbd:
        notes.append(f"{len(tbd)} quantity/quantities still TBD: " + ", ".join("\\" + m for m in tbd))
    unused = sorted(set(defined) - used)
    if unused:
        notes.append(f"{len(unused)} generated macro(s) unused in the paper")

    if bib.is_file():
        keys = set(BIB_KEY.findall(bib.read_text(encoding="utf-8")))
        cited = {k.strip() for group in CITE.findall(main_tex) for k in group.split(",")}
        missing = sorted(cited - keys)
        if missing:
            problems.append("citation keys with no bib entry: " + ", ".join(missing))
        uncited = sorted(keys - cited)
        if uncited:
            notes.append(f"{len(uncited)} bib entrie(s) never cited: " + ", ".join(uncited))

    labels = set(LABEL.findall(main_tex))
    dangling = sorted(set(REF.findall(main_tex)) - labels)
    if dangling:
        problems.append("\\ref to undefined label(s): " + ", ".join(dangling))

    for line_no, line in enumerate(main_tex.splitlines(), 1):
        if line.lstrip().startswith("%"):
            continue
        for match in MARKDOWN.finditer(line):
            problems.append(f"line {line_no}: Markdown in LaTeX: {match.group(0)[:40]}")
        for match in NUMERIC_CITE.finditer(line):
            problems.append(f"line {line_no}: placeholder citation {match.group(0)}")

    for note in notes:
        print(f"note:    {note}")
    for problem in problems:
        print(f"PROBLEM: {problem}")
    print(
        f"\n{len(problems)} problem(s), {len(notes)} note(s); "
        f"{len(used)} macro(s) used, {len(defined)} defined."
    )
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
