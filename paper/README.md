# Paper

Poker Tells Do Not Transfer Across Sessions: A Preregistered Test of
MediaPipe and DINOv2 Features on Broadcast Video. main.pdf is the build
published on Zenodo.

## Build

    uv run pokertell paper-numbers                 # from the repo root; writes paper/numbers.tex
    uv run python paper/figures/make_figures.py    # figures from results/paper_numbers.json
    pdflatex main && bibtex main && pdflatex main && pdflatex main

Every number in main.tex is a macro from numbers.tex; none is typed by
hand. demo_frame.jpg is the one broadcast frame reproduced in the paper.
make_arxiv.sh builds an arXiv tarball in dist/ (untracked).
