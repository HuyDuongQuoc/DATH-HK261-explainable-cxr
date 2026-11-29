"""
Read-only manuscript checklist for SR-HCMUT-URA-2026 (docs/URA-Conf26-Guidelines.md).

    python paper_lint.py docs/tex/paper/main.tex --out reports/lint.md

Reports findings with line numbers, each tagged with the URA review code it serves.
Nothing is edited; every finding is a candidate for human review, not an automatic fix.

Checks
    [G5] citation keys: cited but not in the bibliography, listed but never cited,
         bibliography order differs from first-citation order (IEEE numbering),
         clusters of more than three keys in one place
    [G4] acronyms used without a "(ACR)" definition, or used before it
    [G6] manual bold (\\textbf, \\bfseries) in body text; captions longer than 15 words;
         figures/tables labelled but never referenced; \\ref to unknown labels;
         LaTeX warnings in the log (undefined refs, overfull boxes)
    [E1/E5] mentions of seeds, confidence intervals, tests and p-values (presence only)
    [E2-E4] strong or absolute wording that needs evidence ("prove", "always", "significant"...)
    [format] abstract word count, page count from the .log, number of references
"""

import argparse
import re
from collections import Counter, OrderedDict
from pathlib import Path

STRONG_WORDS = (
    r"prove[sd]?", r"proof", r"demonstrate[sd]?", r"clearly", r"always", r"never", r"guarantee[sd]?",
    r"significant(?:ly)?", r"substantial(?:ly)?", r"dramatic(?:ally)?", r"remarkabl[ey]", r"superior",
    r"state-of-the-art", r"outperform(?:s|ed)?", r"robust(?:ly)?", r"confirm(?:s|ed)?", r"establish(?:es|ed)?",
    r"causes?", r"because",
)
STAT_WORDS = (
    r"seeds?", r"confidence interval", r"\bCI\b", r"bootstrap", r"p\s*[<=>]", r"p-value", r"t-test",
    r"permutation", r"sign-flip", r"mean\s*(?:\$\\pm\$|±|\\pm)", r"standard deviation", r"\bsd\b",
)
# Acronyms that need no definition in this venue.
KNOWN_ACRONYMS = {
    "IEEE", "ACM", "URA", "HCMUT", "CNN", "GPU", "CPU", "RAM", "VRAM", "PDF", "PNG", "ID", "RGB", "AI",
    "MIT", "US", "UK", "II", "III", "IV", "VI", "VII", "RQ", "AMP", "API", "CSV", "JPEG", "DOI",
}
ACRONYM = re.compile(r"(?<![\\\w-])([A-Z][A-Z0-9]{1,}(?:-[A-Z0-9]+)*)(?![\w])")


def strip_comments(line):
    return re.sub(r"(?<!\\)%.*", "", line)


def body_lines(text):
    """(line number, text without comments) for the document body, bibliography excluded."""
    lines = text.splitlines()
    begin = next((i for i, l in enumerate(lines) if "\\begin{document}" in l), 0)
    end = next((i for i, l in enumerate(lines) if "\\begin{thebibliography}" in l), len(lines))
    out, in_math = [], False
    for i in range(begin, end):
        line = strip_comments(lines[i])
        if re.search(r"\\begin\{(equation|align|gather|multline|eqnarray)\*?\}", line):
            in_math = True
        out.append((i + 1, "" if in_math else line))
        if re.search(r"\\end\{(equation|align|gather|multline|eqnarray)\*?\}", line):
            in_math = False
    return out


def plain_words(latex):
    text = re.sub(r"\$[^$]*\$", " x ", latex)
    text = re.sub(r"\\(?:cite|ref|label|eqref)\{[^}]*\}", " ", text)
    text = re.sub(r"\\[a-zA-Z]+\*?(\[[^\]]*\])?", " ", text)
    text = re.sub(r"[{}~]", " ", text)
    return [w for w in re.split(r"\s+", text) if re.search(r"[A-Za-z0-9]", w)]


def braced_after(text, start):
    depth, out = 0, []
    for ch in text[start:]:
        if ch == "{":
            depth += 1
            if depth == 1:
                continue
        elif ch == "}":
            depth -= 1
            if depth == 0:
                break
        out.append(ch)
    return "".join(out)


def check(tex_path, log_path=None):
    text = tex_path.read_text(encoding="utf-8")
    body = body_lines(text)
    body_text = "\n".join(l for _, l in body)
    findings = []

    def add(code, line, message):
        findings.append((code, line, message))

    # ---------------- citations [G5]
    bibitems = re.findall(r"\\bibitem(?:\[[^\]]*\])?\{([^}]+)\}", text)
    first_cited = OrderedDict()
    for number, line in body:
        for group in re.findall(r"\\cite[a-z]*\*?(?:\[[^\]]*\])?\{([^}]+)\}", line):
            keys = [k.strip() for k in group.split(",") if k.strip()]
            for key in keys:
                first_cited.setdefault(key, number)
        # adjacent \cite commands count as one cluster
        for cluster in re.findall(r"(?:\\cite\{[^}]+\}[\s,~]*)+", line):
            n = sum(len(g.split(",")) for g in re.findall(r"\\cite\{([^}]+)\}", cluster))
            if n > 3:
                add("G5", number, f"Citation cluster with {n} keys (suite rule: at most 3 per place): {cluster.strip()}")
    for key, line in first_cited.items():
        if key not in bibitems:
            add("G5", line, f"\\cite{{{key}}} has no \\bibitem")
    for key in bibitems:
        if key not in first_cited:
            add("G5", None, f"\\bibitem{{{key}}} is never cited")
    cited_order = [k for k in first_cited if k in bibitems]
    bib_order = [k for k in bibitems if k in first_cited]
    if cited_order != bib_order:
        moved = [k for k, b in zip(cited_order, bib_order) if k != b]
        add("G5", None, "Bibliography order differs from first-citation order (thebibliography numbers by list "
                        f"order). First mismatch: cited '{cited_order[len(cited_order) - len(moved)] if moved else ''}' "
                        f"vs listed '{bib_order[len(bib_order) - len(moved)] if moved else ''}'. "
                        "Expected order: " + ", ".join(cited_order))

    # ---------------- acronyms [G4]
    definitions = {}
    for number, line in body:
        for acr in re.findall(r"\(([A-Z][A-Za-z0-9-]*[A-Z0-9][A-Za-z0-9-]*)s?\)", line):
            definitions.setdefault(acr, number)
    first_use = {}
    for number, line in body:
        clean = re.sub(r"\$[^$]*\$|\\(?:cite|ref|label|includegraphics|eqref|url)(\[[^\]]*\])?\{[^}]*\}", " ", line)
        clean = re.sub(r"\\[a-zA-Z]+", " ", clean)
        for acr in ACRONYM.findall(clean):
            first_use.setdefault(acr, number)
    for acr, line in sorted(first_use.items(), key=lambda kv: kv[1]):
        if acr in KNOWN_ACRONYMS or re.fullmatch(r"[IVX]+|\d+[A-Z]?|[A-Z]\d+", acr):
            continue
        if acr not in definitions:
            add("G4", line, f"Acronym '{acr}' is never defined as '(…) ({acr})'; check it is standard for the readers")
        elif definitions[acr] > line:
            add("G4", line, f"Acronym '{acr}' used at line {line} before its definition at line {definitions[acr]}")

    # ---------------- formatting [G6]
    for number, line in body:
        if re.search(r"\\textbf\{|\\bfseries|\\bf\b", line):
            add("style", number, "Manual bold (optional ieee-paper-writing style rule; not a URA criterion)")
    labels = {}
    for number, line in body:
        for label in re.findall(r"\\label\{([^}]+)\}", line):
            labels[label] = number
    refs = Counter(re.findall(r"\\(?:ref|eqref|autoref|cref|Cref)\{([^}]+)\}", body_text))
    for label, line in labels.items():
        if label.split(":")[0] in ("fig", "tab") and refs[label] == 0:
            add("G6", line, f"{label} is never referenced in the text")
    for label in refs:
        if label not in labels:
            add("G6", None, f"\\ref{{{label}}} points to an unknown label")
    for match in re.finditer(r"\\caption(?:\[[^\]]*\])?\{", text):
        caption = braced_after(text, match.end() - 1)
        words = plain_words(caption)
        line = text.count("\n", 0, match.start()) + 1
        if len(words) > 15:
            add("style", line, f"Caption has {len(words)} words (optional style rule: at most 15; IEEE allows longer)")

    # ---------------- statistics and wording [E1/E5, E2-E4]
    stats = Counter()
    for _, line in body:
        for pattern in STAT_WORDS:
            stats[pattern] += len(re.findall(pattern, line, flags=re.I))
    for number, line in body:
        for pattern in STRONG_WORDS:
            for m in re.finditer(rf"\b{pattern}\b", line, flags=re.I):
                context = line[max(0, m.start() - 60): m.end() + 60].strip()
                add("E2-E4", number, f"'{m.group(0)}' — check the evidence supports this strength: …{context}…")

    # ---------------- format facts
    facts = {"references": len(bibitems), "cited_keys": len(first_cited)}
    abstract = re.search(r"\\begin\{abstract\}(.*?)\\end\{abstract\}", text, re.S)
    if abstract:
        facts["abstract_words"] = len(plain_words(abstract.group(1)))
        facts["abstract_numbers"] = len(re.findall(r"\d+(?:\.\d+)?", re.sub(r"\\[a-zA-Z]+", "", abstract.group(1))))
    log = log_path or tex_path.with_suffix(".log")
    if log.is_file():
        log_text = log.read_text(encoding="utf-8", errors="replace")
        pages = re.search(r"Output written on .*?\((\d+) pages?", log_text)
        if pages:
            facts["pages_in_last_build"] = int(pages.group(1))
        for pattern, label in ((r"LaTeX Warning: Reference `([^']+)'", "undefined reference"),
                               (r"LaTeX Warning: Citation `([^']+)'", "undefined citation")):
            for key in sorted(set(re.findall(pattern, log_text))):
                add("G6", None, f"Log: {label} '{key}'")
        overfull = re.findall(r"Overfull \\hbox \(([\d.]+)pt too wide\)[^\n]*lines? (\d+)", log_text)
        for width, line in overfull:
            if float(width) > 1:
                add("G6", int(line), f"Overfull hbox, {width}pt too wide (last build)")
        facts["log_mtime_newer_than_tex"] = log.stat().st_mtime >= tex_path.stat().st_mtime
    return findings, facts, stats


def to_markdown(tex, findings, facts, stats):
    order = ["G5", "G4", "G6", "E2-E4", "style"]
    lines = [f"# URA paper check — `{tex}`", "",
             "Read-only, heuristic checks. Each item is a candidate for human review. "
             "URA criteria (docs/URA-Conf26-Guidelines.md) take precedence over the ieee-paper-writing defaults.", "",
             "## Facts", ""]
    lines += [f"- {k}: {v}" for k, v in facts.items()]
    lines += ["", "## Statistics vocabulary present [E1/E5]", "",
              "Counts only; whether seeds, CIs and tests are adequate needs reading.", ""]
    lines += [f"- `{k}`: {v}" for k, v in stats.items()]
    for code in order:
        items = [f for f in findings if f[0] == code]
        lines += ["", f"## {code} ({len(items)})", ""]
        lines += [f"- {'L' + str(line) if line else '—'}: {msg}" for _, line, msg in
                  sorted(items, key=lambda f: (f[1] or 0))] or ["- none"]
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("tex", type=Path)
    parser.add_argument("--log", type=Path, default=None)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    findings, facts, stats = check(args.tex, args.log)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(to_markdown(args.tex, findings, facts, stats), encoding="utf-8")
    counts = Counter(f[0] for f in findings)
    print(f"{len(findings)} findings {dict(counts)}; facts {facts}; report: {args.out}")


if __name__ == "__main__":
    main()
