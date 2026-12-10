LNCS REPORT SOURCE - WORKING DRAFT

Build on Overleaf:
1. Create a project from the official Springer LNCS template:
   https://www.overleaf.com/latex/templates/springer-lecture-notes-in-computer-science/kzwwpvhwnvfj
2. Upload main.tex, references.bib, and the sections/ folder from this package.
3. Keep the template's official llncs.cls and splncs04.bst unchanged.
4. Select main.tex as the main document and pdfLaTeX as compiler.
5. Recompile; Overleaf/latexmk runs BibTeX as needed.

Local build if a TeX distribution and official class/style are installed:
  pdflatex main
  bibtex main
  pdflatex main
  pdflatex main

Do not substitute article class or change margins/font sizes.
The official template could not be downloaded in the current environment;
llncs.cls and splncs04.bst are NOT bundled. No TeX compiler is installed here,
so no compiled PDF is claimed.

Status:
- English prose drafted for the assignment's required sections.
- Preliminary results copied from the supplied artifacts, not invented.
- Full-data 80/10/10 protocol described as planned/unexecuted.
- Proposed method, novelty comparison and ablation experiments are PENDING.
- Replace author/institute placeholders and all Draft items before submission.
- Verify full author lists and final citation metadata; current 'and others'
  entries intentionally avoid guessing full author lists.
- Figures are not yet included; add ground-truth/prediction overlays and an
  architecture diagram after final method design.
- No closed API should supply project task predictions.

Evidence: Result_new.ipynb and rdd_research_artifacts.zip.
The original notebooks/ZIP remain unchanged.
