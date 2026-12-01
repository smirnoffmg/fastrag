# Defence slides: numbers come from the latest evaluation run in ../../reports.
REPORTS ?= ../../reports
DEV ?= $(REPORTS)/dev-sample.jsonl

fastrag.pdf: fastrag.tex beamerthememipt.sty numbers.tex containers.pdf
	latexmk -xelatex -interaction=nonstopmode -halt-on-error fastrag.tex

numbers.tex: numbers.py $(REPORTS)/answers.json $(REPORTS)/retrieval.json $(REPORTS)/errors.jsonl $(DEV)
	python3 -I numbers.py $(REPORTS) $(DEV) $@

containers.pdf: ../c4/containers.svg
	rsvg-convert -f pdf -o $@ $<

clean:
	latexmk -C fastrag.tex
	rm -f numbers.tex containers.pdf

.PHONY: clean
