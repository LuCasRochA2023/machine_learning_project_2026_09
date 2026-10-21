# Handout (Homework_Group31.pdf)

LaTeX source of the 2-page handout. Figure 1 (pipeline) is drawn in `figures/fig_pipeline.tex`;
Figure 2 (algorithm comparison) is generated from the pipeline results.

## Rebuild

From the repository root, after the pipeline has written `reports/models.md`:

```bash
uv run python scripts/handout_figures.py   # writes report/figures/fig_models.tex
cd report && latexmk -pdf main.tex          # writes report/main.pdf (2 pages)
```

Needs a LaTeX distribution with latexmk (MiKTeX or TeX Live); missing packages
(newtx, pgfplots, koma-script) install on first build. All numbers in the text must match the notebook.

## Files

| File | Content |
|---|---|
| `main.tex` | layout, title, order of sections |
| `sections/00_task.tex` … `05_prediction.tex` | one file per section |
| `figures/fig_pipeline.tex` | Figure 1, pipeline diagram (TikZ) |
| `figures/fig_models.tex` | Figure 2, generated; do not edit by hand |
| `refs.bib` | references |
