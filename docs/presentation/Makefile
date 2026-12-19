# Defence slides: numbers come from the latest evaluation run in ../../reports.
# The dev set is not in the repository: pass it, e.g. make DEV=/path/to/dev.jsonl
REPORTS ?= ../../reports

CHARTS = chart-retrieval.pdf chart-answers.pdf chart-gate.pdf chart-errors.pdf chart-tradeoff.pdf

fastrag.pdf: fastrag.tex body.tex backup.tex beamerthememipt.sty $(CHARTS)
	latexmk -xelatex -interaction=nonstopmode -halt-on-error fastrag.tex

numbers.tex: numbers.py $(REPORTS)/answers.json $(REPORTS)/retrieval.json $(REPORTS)/errors.jsonl $(DEV)
	@test -n "$(DEV)" || { echo "DEV is not set: make DEV=/path/to/dev.jsonl" >&2; exit 2; }
	python3 -I numbers.py $(REPORTS) $(DEV) $@

$(CHARTS) &: charts.py $(REPORTS)/answers.json $(REPORTS)/retrieval.json $(REPORTS)/errors.jsonl $(REPORTS)/compare.json $(REPORTS)/gate.md
	uv run --no-project --with matplotlib python -I charts.py $(REPORTS) .

containers.pdf: ../c4/containers.svg
	rsvg-convert -f pdf -o $@ $<

clean:
	latexmk -C fastrag.tex
	rm -f numbers.tex containers.pdf $(CHARTS)

.PHONY: clean
