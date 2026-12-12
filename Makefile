# The research repository, github.com/natsu0529/mac-alpha-zero: the oracle for the tests.
RESEARCH ?= ../mac-alpha-zero
ORACLE = uv run --project $(abspath $(RESEARCH)) python

MLX_VERSION = 0.32.4

.PHONY: mlx build test fixtures dist format clean

# MLX's C++ library and headers come with its Python wheel. Not needed when
# $(RESEARCH)/.venv exists.
mlx:
	uv venv --python 3.13 .venv
	uv pip install --python .venv/bin/python mlx==$(MLX_VERSION)

build:
	cmake -S . -B build -G Ninja -DMAZ_RESEARCH_DIR=$(abspath $(RESEARCH))
	cmake --build build

test: build
	ctest --test-dir build --output-on-failure

# Regenerate fixtures/ from the research repository (the oracle).
fixtures:
	cd oracle && for f in export_*.py; do $(ORACLE) $$f || exit 1; done

# dist/mlx-alpha-zero-<version>-macos-arm64.tar.gz: maz with the MLX library next to it.
dist: build
	scripts/package.sh

format:
	clang-format -i $$(find src tests -name '*.cpp' -o -name '*.h')

clean:
	rm -rf build build-* dist
