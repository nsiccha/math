.DEFAULT_GOAL := all
MATH := $(abspath $(dir $(lastword $(MAKEFILE_LIST)))/../..)/
PYTHON ?= python3

include $(MATH)make/standalone

.PHONY: all
all: bench bench_push

models.hpp: gen_models.py
	$(PYTHON) $< > $@.tmp
	mv $@.tmp $@

bench bench_push: %: %.cpp models.hpp $(MATH_LIBS)
	$(LINK.cpp) $< $(LDLIBS) $(OUTPUT_OPTION)
