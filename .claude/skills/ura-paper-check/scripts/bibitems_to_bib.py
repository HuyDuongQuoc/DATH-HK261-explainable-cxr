"""
Convert the IEEE-style \\bibitem list of a .tex file into a minimal BibTeX file, so the
read-only citation tools (audit_bibtex.py, verify_metadata.py, check_updates.py) can
check it. The manuscript is never modified.

    python bibitems_to_bib.py docs/tex/paper/main.tex --out reports/refs.bib

Parsed fields (heuristic, for IEEE display strings):
    author   text before the opening ``  ("\\emph{et al.}" -> "and others")
    title    text between `` and ''
    journal / booktitle   first \\emph{...} after the title ("in \\emph{Proc." -> inproceedings)
    volume, number, pages ("pp. a--b" or "Art. no. x"), year, doi
Fields that cannot be parsed are left out, so the audit reports them as missing.
"""

import argparse
import re
from pathlib import Path

BIBITEM = re.compile(r"\\bibitem(?:\[[^\]]*\])?\{([^}]+)\}(.*?)(?=\\bibitem|\\end\{thebibliography\})", re.S)


def _braced(text, start):
    """Content of the {...} group that opens at text[start] == '{'."""
    depth = 0
    for i in range(start, len(text)):
        if text[i] == "{":
            depth += 1
        elif text[i] == "}":
            depth -= 1
            if depth == 0:
                return text[start + 1:i], i + 1
    return text[start + 1:], len(text)


def _authors(raw):
    raw = raw.strip().rstrip(",").strip()
    others = bool(re.search(r"\\emph\{\s*et al\.?\s*\}|\bet al\.", raw))
    raw = re.sub(r"\\emph\{\s*et al\.?\s*\}|\bet al\.", "", raw).strip().rstrip(",").strip()
    parts = [p.strip() for p in re.split(r",\s*and\s+|\s+and\s+|,", raw) if p.strip()]
    if others:
        parts.append("others")
    return " and ".join(parts)


def parse_bibitem(key, body):
    body = " ".join(body.split())
    entry = {"ID": key.strip()}
    open_q = body.find("``")
    close_q = body.find("''", open_q + 2) if open_q >= 0 else -1
    if open_q >= 0:
        entry["author"] = _authors(body[:open_q])
    rest = body
    if open_q >= 0 and close_q > open_q:
        entry["title"] = body[open_q + 2:close_q].strip().rstrip(",").strip()
        rest = body[close_q + 2:]
    emph = rest.find("\\emph{")
    kind = "article"
    if emph >= 0:
        container, _ = _braced(rest, emph + len("\\emph"))
        before = rest[:emph]
        if re.search(r"\bin\s*$", before.strip() + " ") or container.lstrip().startswith("Proc"):
            kind = "inproceedings"
            entry["booktitle"] = container
        else:
            entry["journal"] = container
    if re.search(r"\barXiv\b", rest) and emph < 0:
        kind = "misc"
    for field, pattern in (("volume", r"\bvol\.\s*([\w-]+)"), ("number", r"(?<!Art\. )\bno\.\s*(\w+)"),
                           ("pages", r"\bpp\.\s*([\w]+\s*-{1,2}\s*[\w]+)")):
        match = re.search(pattern, rest)
        if match:
            entry[field] = match.group(1).replace(" ", "")
    article = re.search(r"Art\.\s*no\.\s*([\w.-]+?)(?:,|$)", rest)
    if article:
        entry["pages"] = article.group(1)
    years = re.findall(r"\b(19\d{2}|20\d{2})\b", rest)
    if years:
        entry["year"] = years[-1]
    doi = re.search(r"doi:\s*(10\.\S+?)\.?\s*$", rest)
    if doi:
        entry["doi"] = doi.group(1).replace("\\_", "_")
    entry["ENTRYTYPE"] = kind
    return entry


def to_bibtex(entries):
    lines = []
    for e in entries:
        fields = [f"  {k} = {{{v}}}" for k, v in e.items() if k not in ("ID", "ENTRYTYPE")]
        lines.append(f"@{e['ENTRYTYPE']}{{{e['ID']},\n" + ",\n".join(fields) + "\n}\n")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("tex", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    text = args.tex.read_text(encoding="utf-8")
    entries = [parse_bibitem(k, b) for k, b in BIBITEM.findall(text)]
    if not entries:
        raise SystemExit("No \\bibitem entries found")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(to_bibtex(entries), encoding="utf-8")
    print(f"Wrote {len(entries)} entries to {args.out}")


if __name__ == "__main__":
    main()
