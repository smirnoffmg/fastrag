# Defence slides: numbers come from the latest evaluation run in ../../reports.
# The dev set is not in the repository: pass it, e.g. make DEV=/path/to/dev.jsonl
REPORTS ?= ../../reports

fastrag.pdf: fastrag.tex beamerthememipt.sty numbers.tex containers.pdf
	latexmk -xelatex -interaction=nonstopmode -halt-on-error fastrag.tex

numbers.tex: numbers.py $(REPORTS)/answers.json $(REPORTS)/retrieval.json $(REPORTS)/errors.jsonl $(DEV)
	@test -n "$(DEV)" || { echo "DEV is not set: make DEV=/path/to/dev.jsonl" >&2; exit 2; }
	python3 -I numbers.py $(REPORTS) $(DEV) $@

containers.pdf: ../c4/containers.svg
	rsvg-convert -f pdf -o $@ $<

clean:
	latexmk -C fastrag.tex
	rm -f numbers.tex containers.pdf

.PHONY: clean
