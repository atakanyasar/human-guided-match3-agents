# CMPE 492 midterm report

English LaTeX report following the chapter order of the supplied `report-v2.pdf`.

Edit `studentname`, `studentnumber`, and `advisorname` near the beginning of
`report.tex`. The project title is also a single macro.

Build from the repository root with either:

```sh
tectonic docs/midterm/report.tex --outdir output/pdf
```

or from this directory with a standard TeX installation:

```sh
pdflatex report.tex
pdflatex report.tex
```

The bibliography is included directly; BibTeX is unnecessary. TikZ diagrams are
editable in the same source. Upload `report.tex` to Overleaf as `main.tex` to
edit and compile online (select pdfLaTeX).

Current deliverable: `output/pdf/report.pdf`.

## Evidence and scope

- Prepared against the working tree on 14 November 2026, including uncommitted
  planning-agent and UI work. No game code or existing recordings were changed.
- `python3 scripts/check.py`: all 41 tests passed during report preparation.
- No win rates or human-level performance results are claimed.
- Single-grid records and evolutionary optimization are identified as planned.
- The rationale metadata issue is disclosed as pending, not described as fixed.
- Sources: docs/research/advisor-update-2026-11-09.md, implementation and agent API guide;
  primary publications for EoH, FunSearch and Code as Policies.
- This follows the supplied chapter structure, but is not a certified exact
  reproduction of any university LaTeX class or submission formatting rules.

Final PDF: 17 pages. Rendered pages were visually reviewed; no overfull boxes
or undefined references remain in the final build log.

The temporary Overleaf ZIP and rendering previews were removed during cleanup.
Upload `report.tex` directly as `main.tex` to Overleaf; the source is standalone.
The PDF describes the midterm checkpoint: compact storage and the rationale fix
were implemented subsequently, so its status descriptions are historical.
