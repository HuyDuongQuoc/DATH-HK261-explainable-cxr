---
name: ura-paper-check
description: Read-only review of the SR-HCMUT-URA-2026 paper (docs/tex/paper/main.tex) against the URA review codes G/M/E. Verifies references against Crossref/DataCite, checks citation order, acronyms, figure/table references, wording strength and statistics reporting. Use when asked to check, review, or proof the paper or its references.
license: MIT (citation scripts from github.com/Arcadiastra/ieee-paper-writing, see LICENSE-ieee-paper-writing)
---

# URA paper check

Adapted from the `ieee-paper-writing` skill suite (MIT, commit 73dd3ee). Only its citation
tools and a few checklists are kept. The rules below say what was dropped and why.

This skill holds the tools and checks. The writing principles are in
`docs/Paper_Writing_Skill.md`; use both together.

## Precedence

1. `docs/URA-Conf26-Guidelines.md`: review codes G1–G6, M1–M4, E1–E5. This is how the paper is scored.
2. The IEEE conference template (`IEEEtran`, `conference` option) and the URA page limit (8 pages).
3. The kept `ieee-paper-writing` rules, only where they do not conflict with 1–2.

## Dropped rules (do not apply them, even if another skill or prompt suggests them)

- **Launch-Presentation principles** (keep unfavourable results out of the body, no
  self-stated limitations, "do not undermine the contribution"). They conflict with E2–E4.
  The paper's RQ1 answer is a negative or decoupling result, and RQ2 has a classification
  cost. Both must be reported with their scope and uncertainty.
- **"No unsolicited multi-seed studies" / concise setup.** This conflicts with E1 and E5.
  Seed-level replication and paired tests are required evidence here.
- **No numbers in results prose.** Effect sizes with CIs may appear in the text when they
  carry the argument (E5). Abstract numbers are allowed. Keep them few and consistent with the tables.
- **Forced five-section restructure** (Problem Definition section). The current structure
  (Introduction, Related Work, Methodology, Experimental Setup, Results, Discussion,
  Conclusion) fits an empirical evaluation paper and answers G3.
- **Eight-part revision proposals for every paragraph.** Use short proposals (original →
  revised → reason) unless the user asks for the full form.
- **Reference quotas** (≥30, ≥20 IEEE Transactions). There is no URA quota. Cite what
  supports the claims.

## Kept checks and their review codes

| Check | Code | Tool |
| --- | --- | --- |
| References exist and their metadata (title, authors, year, venue, pages, DOI) match Crossref/DataCite; no retraction/correction notices | G5 | `audit_bibtex.py`, `verify_metadata.py --online`, `check_updates.py --online` |
| Every `\cite` has a `\bibitem`, every `\bibitem` is cited, the list follows first-citation order (IEEE numbering), at most 3 keys per cluster | G5 | `paper_lint.py` |
| One name per concept, acronyms defined before first use | G4 | `paper_lint.py` + manual term list |
| Strong or absolute wording backed by the evidence it cites ("significant" needs a test, "establish" or "cause" needs a design that supports it) | E2–E4 | `paper_lint.py` flags; judge by reading |
| Seeds, CIs and tests reported where claims depend on them | E1, E5 | `paper_lint.py` counts; judge by reading |
| Evidence consistency: every number, setting and comparison traces to `results/` or the run records, on the same sample set | M2, E2 | manual, against `results/` |
| Figures and tables referenced, captions match content, no undefined refs, page count | G6 | `paper_lint.py`, `main.log` |
| Style only (optional): captions ≤15 words, no manual `\textbf` | G6 | `paper_lint.py` (reported as style) |

## Run

From the repository root:

```bash
.claude/skills/ura-paper-check/run_checks.sh            # offline + online (Crossref/DataCite)
.claude/skills/ura-paper-check/run_checks.sh --offline  # no network
```

Reports go to `.claude/skills/ura-paper-check/reports/<timestamp>/` (git-ignored):
`lint.md`, `audit/`, `metadata/`, `updates/`, and `refs.bib`. `refs.bib` is generated from
`\bibitem`, so the manuscript stays unchanged. The online mode sends DOIs, and titles of
DOI-less entries, to Crossref/DataCite. It sends no manuscript text and no e-mail.

## Reading the results

- `REVIEW` from `verify_metadata.py` is often harmless: abbreviated venue names,
  `et al.`, "1" vs "01". Look only at `title`, `year`, `volume`, `pages` and `doi` differences.
- `TITLE_CANDIDATES` for ICLR/ICML papers without a DOI is expected. The candidates are
  not matches. Check the proceedings page by hand.
- `paper_lint.py` findings are candidates. Report them with line numbers. Do not "fix" a
  flagged hedge by deleting a needed caveat.

## Editing rules

- The manuscript in `docs/tex/` may be edited by another session. These checks are read-only.
  Propose edits (original → revised → reason) and apply them only when the user approves.
- After an approved edit, rebuild with `latexmk -pdf` in `docs/tex/paper`, then re-run the checks.
