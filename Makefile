# Copyright © 2025 Charité Universitätsmedizin Berlin. This software is licensed under the terms of the European Union Public Licence (EUPL) version 1.2 or later.

IMAGE_NAME=tvbo
IMAGE_TAG=latest
IMAGE_FULL=$(IMAGE_NAME):$(IMAGE_TAG)
TARBALL_PATH=/Users/leonmartin_bih/projects/TVB-O/tvbo-container/tvbo.tar.gz

.PHONY: help build save run docs-test docs-pytest docs-pytest-all docs-test-all docs-preview docs-preview-guide docs-render docs-render-guide docs-render-api docs-render-datamodel docs-clean docs-publish docs-publish-changed release print-version print-tag check-tag gen-linkml gen-openminds gen-owl gen-shacl gen-studies gen-abox gen-merged gen-neuroml gen-all all check-runtime-onto readme

help: ## Show this help
	@echo "TVBO Makefile"
	@echo "============="
	@echo ""
	@echo "Docker:"
	@echo "  make build              Build Docker image"
	@echo "  make save               Save Docker image to tarball"
	@echo "  make run                Run Docker container (Jupyter mode)"
	@echo ""
	@echo "Schema Generation:"
	@echo "  make gen-linkml         Generate Python datamodel from LinkML schema"
	@echo "  make gen-openminds      Generate openMINDS schemas from LinkML"
	@echo "  make gen-owl            Generate OWL ontology (tvb-o-struct.owl) from LinkML"
	@echo "  make gen-shacl          Generate SHACL shapes (tvb-o.shacl.ttl) from LinkML"
	@echo "  make gen-all            Run all schema generators"
	@echo ""
	@echo "Documentation:"
	@echo "  make docs-preview       Preview docs (pre-render once, then live reload)"
	@echo "  make docs-render        Full Quarto render"
	@echo "  make docs-clean         Remove generated docs (api/, datamodel/, _site/)"
	@echo "  make docs-publish       Publish docs to GitHub Pages (full render)"
	@echo "  make docs-publish-changed Render only changed .qmd files, then publish"
	@echo "  make docs-gen-datamodel Generate LinkML datamodel documentation"
	@echo ""
	@echo "Documentation Testing:"
	@echo "  make docs-test          Test all .qmd files, slow ones included"
	@echo "  make docs-pytest        Run doc tests with pytest (fail-fast)"
	@echo "  make docs-pytest-all    Run all doc tests with pytest (no early exit)"
	@echo "  make docs-test-all      Full test pipeline (jupyter → test → quarto)"
	@echo "  make docs-test-to-debug Test and move fixed notebooks from to_debug/"
	@echo ""
	@echo "README:"
	@echo "  make readme             Run docs/0-SimulationStudyLifecycle/study.yaml and render README.md from it"
	@echo ""
	@echo "Release:"
	@echo "  make release [BUMP=patch|minor|major | VERSION=x.y.z[a|b|rcN]] [DRYRUN=1]"
	@echo "                          Preview, confirm + publish a GitHub release; with neither, the version in tvbo/__init__.py"
	@echo "                          A pre-release (1.0.0rc1) is tagged v1.0.0-rc.1 and published as a GitHub pre-release"
	@echo "  make print-tag          The release tag of tvbo/__init__.py's version"
	@echo ""
	@echo "Shortcuts:"
	@echo "  make all                Build + save Docker image"

all: build save

readme: ## README.md and its assets, rendered from the lifecycle study's document after running it
	python -c 'from tvbo import SimulationStudy; SimulationStudy.from_file("docs/0-SimulationStudyLifecycle/study.yaml").run().report("gfm", outputfile="README.md")'

# LinkML schema generation
SCHEMA_PATH = schema/tvbo_datamodel.yaml
DATAMODEL_DIR = tvbo/datamodel
OPENMINDS_DIR = schema/openMINDS_tvbo

gen-linkml:
	@echo "Generating Python datamodel from LinkML schema..."
	@# Single source of truth shared with the hatch build hook: hatch_build.py
	@# generates + strips the nondeterministic header, so from-source (`make`) and
	@# build-time (wheel/sdist/editable) codegen produce byte-identical output.
	@python hatch_build.py
	@echo "✓ LinkML datamodel generated in $(DATAMODEL_DIR)/"

gen-openminds:
	@echo "Generating openMINDS schemas from LinkML source..."
	@python $(OPENMINDS_DIR)/generate_openminds.py
	@echo "✓ openMINDS schemas generated in $(OPENMINDS_DIR)/schemas/"

OWL_OUT = ontology/tvb-o-struct.owl
SHACL_OUT = ontology/tvb-o.shacl.ttl
ABOX_OUT = ontology/tvb-o-data.ttl
BIOLOGY_OUT = ontology/tvb-o-biology.ttl
AXIOMS_TTL = ontology/tvb-o-axioms.ttl
BIFURCATION_TTL = ontology/tvb-o-bifurcation.ttl
COUPLING_TTL = ontology/tvb-o-coupling.ttl
NEUROML_TTL = ontology/tvb-o-neuroml.ttl
NEUROML_MAPPINGS = ontology/tvb-o-neuroml-mappings.ttl
NEUROML_CONTRACTS = tvbo/data/ontology/neuroml_contracts.json
UNITS_TTL = ontology/tvb-o-units.ttl
CLINICAL_TTL = ontology/tvb-o-clinical.ttl
HEADER_TTL = ontology/tvbo-header.ttl
# The ontology files gen-merged merges; MODULES_TTL keeps what their headers say, which the merge drops, and goes first because ROBOT turns the first input's statements about itself into header annotations.
MODULES = $(OWL_OUT) $(AXIOMS_TTL) $(BIFURCATION_TTL) $(COUPLING_TTL) $(NEUROML_TTL) $(NEUROML_MAPPINGS) $(UNITS_TTL) $(ABOX_OUT) $(BIOLOGY_OUT) $(CLINICAL_TTL)
MODULES_TTL = ontology/tvb-o-modules.ttl
MERGED_OUT = ontology/tvbo.owl
# ROBOT writes here and the merge replaces MERGED_OUT only once ROBOT reported no error; `.owl` because ROBOT reads the output syntax from the extension.
MERGED_PARTIAL = ontology/tvbo.partial.owl
# Packaged copy of the generated ontology that the runtime loads (tvbo/ontology/owl.py), shipped in the wheel via MANIFEST.in.
RUNTIME_GEN = tvbo/data/ontology/tvbo.owl
# Deprecated class-based ontology — preserved as a parity reference, no longer loaded.
RUNTIME_ONTO = tvbo/data/ontology/tvb-o.owl
# Widoco writes into the rendered site, as docs-deploy.yml does, so run it after `quarto render`.
WIDOCO_OUT = docs/_site/ontology/spec
ROBOT ?= robot
# The release the merged ontology belongs to, so its version IRI names a package anyone can install rather than the day someone ran make; `cut -s` so a line that is not `__version__ = "..."` yields nothing and gen-merged's guard fires instead of stamping the raw line into the IRI.
PKG_VERSION := $(shell grep -m1 '^__version__' tvbo/__init__.py | cut -s -d'"' -f2)
# The release tag spells `PKG_VERSION` in semver (`1.0.0rc1` → `v1.0.0-rc.1`): docker's semver tag and the docs image read the tag, PyPI normalises it back to `PKG_VERSION`, and a `-` marks a pre-release everywhere.
PKG_TAG := v$(shell echo '$(PKG_VERSION)' | sed -E 's/(a|b|rc)([0-9]+)$$/-\1.\2/')
# The merged ontology's dcterms:modified: the date of the commit it is built from, so rebuilding one commit reproduces it.
ONTOLOGY_DATE := $(shell git log -1 --format=%cs)
WIDOCO_IMAGE ?= ghcr.io/dgarijo/widoco:v1.4.26

gen-owl:
	@echo "Generating OWL ontology from LinkML schema..."
	@mkdir -p ontology
	@generated=$$(mktemp) && gen-owl $(SCHEMA_PATH) > $$generated && python scripts/ontology/postprocess_struct_owl.py --schema $(SCHEMA_PATH) --input $$generated --owl $(OWL_OUT); status=$$?; rm -f $$generated; exit $$status
	@echo "✓ OWL ontology written to $(OWL_OUT)"

gen-shacl:
	@echo "Generating SHACL shapes from LinkML schema..."
	@mkdir -p ontology
	@gen-shacl $(SCHEMA_PATH) > $(SHACL_OUT)
	@# sh:ignoredProperties denotes a set, and LinkML emits it in Python set order.
	@python scripts/ontology/canonical_ttl.py $(SHACL_OUT) --sort-list sh:ignoredProperties
	@echo "✓ SHACL shapes written to $(SHACL_OUT)"

gen-studies:
	@echo "Converting bibliographies into per-study YAML files..."
	@python scripts/ontology/bib_to_studies.py
	@echo "✓ studies/ regenerated from bibtex"

gen-abox: gen-studies
	@echo "Generating A-box from YAML database..."
	@mkdir -p ontology
	@python scripts/ontology/gen_abox.py -o $(ABOX_OUT) --bio-output $(BIOLOGY_OUT)
	@echo "✓ A-box written to $(ABOX_OUT) (+ biology grounding to $(BIOLOGY_OUT))"

# Ingest the NeuroML2 core LEMS ComponentTypes into a mergeable ontology module
# plus the accumulated contract index the NeuroML adapter loads. Needs the
# neuroml extra (jNeuroML jar + pylems); the committed outputs are consumed by
# gen-merged without regenerating, so a merge does not require the jar.
gen-neuroml:
	@echo "Ingesting NeuroML-core ComponentTypes into the ontology..."
	@mkdir -p ontology
	@python scripts/ontology/gen_neuroml.py -o $(NEUROML_TTL) --contracts $(NEUROML_CONTRACTS)
	@echo "✓ NeuroML module written to $(NEUROML_TTL) (+ contract index $(NEUROML_CONTRACTS))"

crosswalk:
	@echo "Refreshing crosswalk + boundary-matrix from schema/api/odoo..."
	@python scripts/ontology/backfill_crosswalk.py
	@echo "✓ {crosswalk,boundary-matrix}.md updated in $${TVBO_CROSSWALK_DIR:-dev/OntologicalRestructuring}"

# Vendor the QUDT records for every UnitEnum value. Needs network access, so it is
# not part of gen-all; CI checks freshness instead of regenerating.
gen-units:
	@python scripts/ontology/gen_units.py

gen-all: gen-linkml gen-openminds gen-owl gen-shacl gen-abox gen-neuroml gen-merged
	@echo "✓ All schemas generated"

gen-merged: gen-owl gen-abox
	@test -n "$(PKG_VERSION)" || { echo "PKG_VERSION is empty: could not read __version__ from tvbo/__init__.py, and an unversioned ontology IRI is worse than no build." >&2; exit 1; }
	@test -n "$(ONTOLOGY_DATE)" || { echo "ONTOLOGY_DATE is empty: git could not date HEAD, and an empty xsd:date in dcterms:modified is worse than no build." >&2; exit 1; }
	@echo "Merging T-box (struct + axioms) and A-box into a single distributable OWL file (version $(PKG_VERSION))..."
	@mkdir -p ontology
	@python scripts/ontology/gen_modules.py $(MODULES) -o $(MODULES_TTL)
	@log=$$($(ROBOT) merge \
		$(addprefix --input ,$(MODULES_TTL) $(MODULES)) \
		query --update ontology/clinical-postmerge.ru --update ontology/is-defined-by.ru \
		annotate \
		--prefix "pav: http://purl.org/pav/" \
		--prefix "dcterms: http://purl.org/dc/terms/" \
		--remove-annotations \
		--annotation-file $(HEADER_TTL) \
		--ontology-iri "https://w3id.org/tvbo/tvbo.owl" \
		--version-iri "https://w3id.org/tvbo/$(PKG_VERSION)/tvbo.owl" \
		--annotation owl:versionInfo "$(PKG_VERSION)" \
		--annotation pav:version "$(PKG_VERSION)" \
		--typed-annotation dcterms:modified "$(ONTOLOGY_DATE)" xsd:date \
		reason --reasoner ELK --axiom-generators "SubClass ClassAssertion" --exclude-owl-thing true \
		--output $(MERGED_PARTIAL) 2>&1); status=$$?; printf '%s\n' "$$log"; \
	if [ $$status -ne 0 ] || printf '%s\n' "$$log" | grep -q ' ERROR '; then rm -f $(MERGED_PARTIAL); echo "ROBOT reported an error, so the merged ontology does not say what its modules say." >&2; exit 1; fi; \
	report=$$(mktemp); if ! $(ROBOT) validate-profile --profile DL --input $(MERGED_PARTIAL) --output $$report > /dev/null 2>&1; then head -21 $$report >&2; rm -f $$report $(MERGED_PARTIAL); echo "The merged ontology is not in OWL 2 DL: above are the first of the violations ROBOT's validate-profile found." >&2; exit 1; fi; \
	if ! $(ROBOT) report --input $(MERGED_PARTIAL) --fail-on ERROR --format tsv --output $$report > /dev/null 2>&1; then grep '^ERROR' $$report >&2; rm -f $$report $(MERGED_PARTIAL); echo "ROBOT's report found the errors above, such as a label two terms share or a term with two labels or none." >&2; exit 1; fi; rm -f $$report; \
	mv $(MERGED_PARTIAL) $(MERGED_OUT)
	@cp $(MERGED_OUT) $(RUNTIME_GEN)
	@echo "✓ Merged ontology written to $(MERGED_OUT) and packaged to $(RUNTIME_GEN)"

# Replace the clinical layer of the ontology artifact tvbo/ontology/owl.py loads with the current clinical sources.
gen-runtime-onto:
	@echo "Replacing the clinical layer of the runtime ontology artifact ($(RUNTIME_ONTO))..."
	@$(ROBOT) query --input $(RUNTIME_ONTO) --update ontology/clinical-premerge.ru \
		merge \
		--input $(CLINICAL_TTL) \
		query --update ontology/clinical-postmerge.ru \
		--output $(RUNTIME_ONTO)
	@echo "✓ Runtime ontology updated: $(RUNTIME_ONTO)"

# Fail if the runtime ontology the platform KG loads ($(RUNTIME_ONTO)) is older
# than its sources — gen-runtime-onto only re-layers the clinical addon, so a
# struct/axioms/abox edit otherwise never reaches the deployed KG unnoticed.
# Suitable as a CI gate next to the existing "regenerated == committed" checks.
check-runtime-onto:
	@python3 scripts/ontology/check_runtime_onto_fresh.py

gen-widoco: gen-merged
	@echo "Generating Widoco HTML documentation (W3C-style spec + WebVOWL) via Docker..."
	@if ! command -v docker >/dev/null 2>&1; then \
		echo "ERROR: docker not found on PATH. Install Docker or run via CI."; \
		exit 1; \
	fi
	@rm -rf $(WIDOCO_OUT)
	@mkdir -p $(WIDOCO_OUT)
	@docker run --rm --platform linux/amd64 \
		-v "$(PWD)/ontology:/usr/local/widoco/in:ro" \
		-v "$(PWD)/$(WIDOCO_OUT):/usr/local/widoco/out" \
		$(WIDOCO_IMAGE) \
		-ontFile in/tvbo.owl \
		-outFolder out \
		-rewriteAll \
		-webVowl \
		-includeAnnotationProperties \
		-ignoreIndividuals \
		-getOntologyMetadata \
		-uniteSections \
		-lang en
	@mv $(WIDOCO_OUT)/doc/* $(WIDOCO_OUT)/ && rmdir $(WIDOCO_OUT)/doc
	@python scripts/ontology/widoco_term_links.py $(WIDOCO_OUT)/index-en.html
	@cp $(MERGED_OUT) $(WIDOCO_OUT)/tvbo.owl
	@cp $(AXIOMS_TTL) $(WIDOCO_OUT)/tvb-o-axioms.ttl
	@cp $(SHACL_OUT) $(WIDOCO_OUT)/tvb-o.shacl.ttl
	@echo "✓ Widoco docs written to $(WIDOCO_OUT)/ (published at /ontology/spec/)"

build:
	DOCKER_BUILDKIT=1 docker build --secret id=gitlab_token,env=GITLAB_TOKEN -t $(IMAGE_FULL) .

save:
	docker save $(IMAGE_FULL) | gzip > $(TARBALL_PATH)

run:
	docker run -it --rm -e MODE=jupyter -p 8888:8888 $(IMAGE_FULL)

DOCS_TEST_JOBS ?= 4
# Docs live in one module, so the default loadscope would pin them all to one worker.
DOCS_PYTEST = pytest tests/test_docs.py -v --tb=short -n $(DOCS_TEST_JOBS) --dist=load

# Every doc, slow ones included; tests/test_docs.py owns discovery and kernel pinning.
docs-test:
	@echo "Testing all .qmd files in docs/ ($(DOCS_TEST_JOBS) parallel jobs)..."
	$(DOCS_PYTEST) --run-slow

# Pytest-based docs testing (for CI/CD)
# Requires: pip install pytest-xdist
docs-pytest:
	@echo "Running documentation tests with pytest ($(DOCS_TEST_JOBS) workers)..."
	$(DOCS_PYTEST) -x

docs-pytest-all:
	@echo "Running all documentation tests ($(DOCS_TEST_JOBS) workers, no early exit)..."
	$(DOCS_PYTEST)

docs-test-all: docs-test
	@echo "Full test pipeline completed!"

docs-gen-datamodel:
	@echo "Generating LinkML datamodel documentation..."
	@cd docs && python scripts/generate_datamodel_docs.py
	@echo "✓ DataModel documentation generated in docs/datamodel/"

# The docs declare `jupyter: python3`, and that kernelspec's argv is a bare `python`, so PATH decides which interpreter executes the notebooks — on a machine with several project virtualenvs that is silently the wrong one, and the pages then fail against a stale released tvbo. These targets pin the kernel to this checkout's interpreter, the same way tests/test_docs.py does. QUARTO_PYTHON does not cover this; the kernelspec does.
DOCS_VENV := $(CURDIR)/.venv/bin/python
DOCS_KERNEL_DIR := $(CURDIR)/.docs-kernel

$(DOCS_KERNEL_DIR)/kernels/python3/kernel.json:
	@mkdir -p $(DOCS_KERNEL_DIR)/kernels/python3
	@printf '{\n "argv": ["$(DOCS_VENV)", "-m", "ipykernel_launcher", "-f", "{connection_file}"],\n "display_name": "Python 3 (tvbo)",\n "language": "python"\n}\n' > $@
	@echo "✓ docs kernel pinned to $(DOCS_VENV)"

docs-kernel: $(DOCS_KERNEL_DIR)/kernels/python3/kernel.json

# The page-level rules the formatter cannot reach: hard-wrapped prose, the page-style budget, and every documented `tvbo` command resolved against the installed CLI.
DOCS_PYTHON = $(if $(wildcard .venv/bin/python),.venv/bin/python,python3)
DOCS_PAGES = $(shell find docs -name '*.qmd' -o -name '*.md' | grep -vE '/(_site|_freeze|_build|\.quarto|_archive|\.jupyter_cache|_output|api|datamodel)/')

docs-lint:
	@python3 ~/.claude/tools/slopfmt.py $(DOCS_PAGES) docs/scripts/*.py docs/filters/*.lua docs/_static/*.yml
	@$(DOCS_PYTHON) docs/scripts/check_pages.py --quiet $(DOCS_PAGES)
	@$(DOCS_PYTHON) docs/scripts/check_cli_examples.py --quiet $(DOCS_PAGES)
	@cd docs && $(abspath $(DOCS_PYTHON)) scripts/check_render_coverage.py
	@cd docs && $(abspath $(DOCS_PYTHON)) scripts/check_citations.py
	@cd docs && $(abspath $(DOCS_PYTHON)) scripts/check_native_pages.py

docs-unwrap:
	@$(DOCS_PYTHON) docs/scripts/unwrap_prose.py $(DOCS_PAGES)

# Not part of docs-lint or CI: it needs the network, and a third-party site being down is not a build failure.
docs-links:
	@$(DOCS_PYTHON) docs/scripts/check_links.py

docs-clean:
	@echo "Cleaning generated docs..."
	rm -rf docs/api/ docs/datamodel/ docs/_site/ docs/.quarto/
	rm -f docs/api/.struct_stamp
	@echo "✓ Cleaned: api/, datamodel/, _site/, .quarto/, api/.struct_stamp"

docs-preview: docs-kernel
	@echo "Starting Quarto preview (pre-render runs once, then skipped)..."
	@cd docs && JUPYTER_PATH=$(DOCS_KERNEL_DIR) quarto render --no-serve 2>&1 | tail -1
	@cd docs && JUPYTER_PATH=$(DOCS_KERNEL_DIR) TVBO_SKIP_PRERENDER=1 quarto preview

docs-render: docs-kernel
	@echo "Full Quarto render..."
	@cd docs && JUPYTER_PATH=$(DOCS_KERNEL_DIR) quarto render

# The three parts of the site render independently. The guide is the authoring loop and skips both generated references; the references are subtrees, so Quarto narrows them by path and the profile only tells the pre-render what to build.
docs-render-guide: docs-kernel
	@cd docs && JUPYTER_PATH=$(DOCS_KERNEL_DIR) QUARTO_PROFILE=guide quarto render

docs-render-api: docs-kernel
	@cd docs && JUPYTER_PATH=$(DOCS_KERNEL_DIR) QUARTO_PROFILE=api quarto render api

docs-render-datamodel: docs-kernel
	@cd docs && JUPYTER_PATH=$(DOCS_KERNEL_DIR) QUARTO_PROFILE=datamodel quarto render datamodel

docs-preview-guide: docs-kernel
	@cd docs && JUPYTER_PATH=$(DOCS_KERNEL_DIR) QUARTO_PROFILE=guide quarto render --no-serve 2>&1 | tail -1
	@cd docs && JUPYTER_PATH=$(DOCS_KERNEL_DIR) QUARTO_PROFILE=guide TVBO_SKIP_PRERENDER=1 quarto preview

docs-publish: docs-render
	@echo "Publishing docs to GitHub Pages..."
	@cd docs && quarto publish gh-pages --no-render --no-prompt

docs-publish-changed:
	@echo "Detecting locally modified .qmd/.md files..."
	@changed=$$(  \
		{  \
			git diff --name-only HEAD 2>/dev/null;  \
			git diff --name-only --cached 2>/dev/null;  \
		} | sort -u | grep '^docs/.*\.\(qmd\|md\)$$'  \
		  | grep -v '^docs/_' | grep -v '__pycache__'  \
	); \
	if [ -z "$$changed" ]; then  \
		echo "No locally modified .qmd/.md files — skipping render.";  \
	else  \
		echo "Rendering $$(echo "$$changed" | wc -l | tr -d ' ') changed file(s):";  \
		echo "$$changed" | sed 's/^/  /';  \
		while IFS= read -r f; do  \
			relpath="$${f#docs/}";  \
			echo "→ quarto render $$relpath";  \
			(cd docs && quarto render "$$relpath") || true;  \
		done <<< "$$changed";  \
	fi
	@echo "Publishing to GitHub Pages..."
	@cd docs && quarto publish gh-pages --no-render --no-prompt

docs-test-to-debug:
	@echo "Testing debugged files in docs/to_debug..."
	@echo "========================================"
	@passed=0; failed=0; \
	find ./docs/to_debug -name '*.ipynb' -type f | while read notebook; do \
		echo ""; \
		echo "Testing: $$notebook"; \
		if MPLBACKEND=Agg jupyter nbconvert --execute --to notebook --inplace "$$notebook" > /dev/null 2>&1; then \
			echo "✓ PASSED - leaving it in to_debug for you to file"; \
			passed=$$((passed + 1)); \
		else \
			echo "✗ STILL FAILING - Keeping in to_debug"; \
			failed=$$((failed + 1)); \
		fi; \
	done; \
	echo ""; \
	echo "========================================"; \
	echo "Debug Test Summary:"; \
	echo "  Now passing: $$passed"; \
	echo "  Still Failing: $$failed"; \
	echo "========================================"


# The one reader of `__version__`, so the wheel, the ontology IRI and the release tag cannot disagree about what is shipping.
print-version:
	@echo "$(PKG_VERSION)"

print-tag:
	@echo "$(PKG_TAG)"

# Every tag-triggered publish runs this first, so a tag spelled any other way publishes nothing.
check-tag:
	@test "$(TAG)" = "$(PKG_TAG)" || { echo "release tag '$(TAG)' is not '$(PKG_TAG)', the tag of tvbo/__init__.py's version $(PKG_VERSION)"; exit 1; }

# Cut a release through scripts/release.sh, which previews what ships, refuses a non-forward version and asks before committing, pushing and tagging; `make help` lists the forms.

release:
	@VERSION="$(VERSION)" BUMP="$(BUMP)" CONFIRM="$(CONFIRM)" DRYRUN="$(DRYRUN)" bash scripts/release.sh

