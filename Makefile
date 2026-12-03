.PHONY: setup test list bench-synth bench-real bench-truth
setup:        ; uv sync --extra dev
test:         ; uv run pytest -q
list:         ; uv run squiggle list
bench-synth:  ; uv run squiggle bench synth
bench-real:   ; uv run squiggle bench real
bench-truth:  ; uv run squiggle bench truth
