# Vector Atlas

`index.html` is a self-contained reader: no web fonts, external scripts, API keys or runtime dependencies. Open it directly or publish using GitHub Pages → **Deploy from a branch → main → /docs**.

To edit: the in-depth text is in `handbooks/linear-algebra-reference.md`, the guided text and mixed exercises in `linear-algebra-notes.md`. The template, CSS, JS and builder live in `tools/atlas/`. Rebuild from the repository root with `python -m pip install markdown-it-py latex2mathml` and `python tools/atlas/build.py`; commit `docs/index.html` alongside the source edits.
