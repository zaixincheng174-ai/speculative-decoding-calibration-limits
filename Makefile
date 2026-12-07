CXX ?= c++
CXXFLAGS ?= -O3 -std=c++17 -shared -fPIC
PYTHON ?= python3

.PHONY: all build verify-exact tables figures clean

all: build verify-exact tables figures

build: exp_suite/liblayercake.so exp_suite/libvalidated.so

exp_suite/liblayercake.so: exp_suite/layercake_solver.cpp
	$(CXX) $(CXXFLAGS) $< -o $@

exp_suite/libvalidated.so: exp_suite/validated_kernel.cpp
	$(CXX) $(CXXFLAGS) $< -o $@

verify-exact: build
	mkdir -p results/stage3/logs
	"$(PYTHON)" exp_suite/rational_2048.py
	"$(PYTHON)" exp_suite/s3_certificate_checks.py

tables:
	"$(PYTHON)" scripts/reproduce_tables.py

figures:
	"$(PYTHON)" scripts/generate_figures.py --out-dir figures_out

clean:
	rm -f exp_suite/liblayercake.so exp_suite/libvalidated.so
	rm -rf figures_out
