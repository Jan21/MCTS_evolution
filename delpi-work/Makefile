# delpi-work entry points. Run from this directory with the venv active
# (ml purge; ml Python/3.11.5-GCCcore-13.2.0; source .../venv/bin/activate).
ROOT := /scratch/project/open-37-42/petrhyner/MCTS_evolution
RD := $(ROOT)/supervised_valuenet/rust_datagen
DATAGEN := $(RD)/target/release/datagen
THREADS ?= 8
SMOKE_SPLIT := train=0-49,val=50-54,test=55-59

.PHONY: engine engine-test smoke smoke-simple smoke-multi verify-% stats-% render-% clean-smoke

engine:
	cd $(RD) && cargo build --release -j 8

engine-test:
	cd $(RD) && cargo test --release -j 8 --test delpi_simple

smoke: smoke-simple smoke-multi

smoke-simple:
	$(DATAGEN) delpi-simple --out-dir data/smoke_simple --seed 0 --tier simple \
	    --split $(SMOKE_SPLIT) --per-board 8 --threads $(THREADS) --exhaustive
	$(MAKE) verify-smoke_simple stats-smoke_simple render-smoke_simple

smoke-multi:
	$(DATAGEN) delpi-simple --out-dir data/smoke_multi --seed 0 --tier multi \
	    --split $(SMOKE_SPLIT) --per-board 8 --threads $(THREADS)
	$(MAKE) verify-smoke_multi stats-smoke_multi render-smoke_multi

verify-%:
	python pyref/verify_delpi.py --data-dir data/$* --workers $(THREADS) | tee results/verify_$*.json

stats-%:
	python pyref/stats_delpi.py --data-dir data/$* --tag $*

render-%:
	python pyref/render_delpi.py --data-dir data/$* --tag $* --n 6

clean-smoke:
	rm -rf data/smoke_simple data/smoke_multi
