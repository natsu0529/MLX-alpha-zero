RESEARCH ?= ../mac-alpha-zero
ORACLE = uv run --project $(RESEARCH) python

.PHONY: build test fixtures format clean

build:
	cmake -S . -B build -G Ninja
	cmake --build build

test: build
	ctest --test-dir build --output-on-failure

# Regenerate fixtures/ from the research repository (the oracle).
fixtures:
	cd oracle && for f in export_*.py; do $(ORACLE) $$f || exit 1; done

format:
	clang-format -i $$(find src tests -name '*.cpp' -o -name '*.h')

clean:
	rm -rf build build-*
