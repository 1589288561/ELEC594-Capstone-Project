# Final report (LaTeX, IEEE conference format)

    pdflatex main.tex
    pdflatex main.tex          (second run resolves the figure, table and section numbers)

Needs a standard TeX installation with IEEEtran (included in TeX Live and on Overleaf),
TikZ, booktabs, multirow, cite and xurl. The figures are vector PDFs made by
make_figures.py (python3 with matplotlib); the two block diagrams are TikZ in main.tex.

Files: main.tex, IEEEtran.cls (V1.8b), fig_pruning.pdf, fig_units.pdf, fig_results.pdf, make_figures.py;
main.pdf is the compiled report.
