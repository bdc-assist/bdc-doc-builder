# 0001: Adopting the bdc-assist image standard

Dec 1, 2026. Step 4 (jobs) of `bdc-assist/ci` `STANDARD.md`. Packaging and CI, plus lockfile-only security upgrades; no application code changed.

| Choice | Why |
| --- | --- |
| Default `CMD` is `python -m r_doc_builder.ingest --help`; the deployment sets the real command. | Spec: a job image's default prints the CLI help. |
| `HOME=/tmp`, `REPOS_DIR=/tmp/repos/`, `PREPROC_DATA_DIR=/tmp/data/` in the image. | Read-only root: clones, `.pkl` files and library caches (yt-dlp, …) need a writable place; in a Job `/tmp` is an `emptyDir`. |
| CI runs the four offline self-checks (`test_ingest`, `test_pipeline`, `test_contextualize`, `test_markdown`). | `test_fixture_cli.py` and `test_e2e.py` need a `bdc-doc-mcp` checkout next to this repo. |
| `git` is **not** installed in the image. | Listed as a batch job contract gap with options; the spec's step 4 fixes nothing on that list without approval. |
| Lockfile upgrades: `certifi` → 2026.11.20, `pypdf` 6.18.1 → 6.21.4, `soupsieve` 2.9.2 → 4.1.4, `urllib3` 2.7.0 → 2.8.0. | Trivy: `certifi` had a fixable CRITICAL (GHSA-6q48-6c7w-9gw2) that fails the image build; the others had fixable HIGHs. `pypdf` held to the newest 6.x (7.x would change PDF parsing); `soupsieve` needs 4.x for one fix, and both CSS selectors in `sources.py` still match under it. |
| Ruff findings ignored per file, not fixed. | They predate CI (ruff 0.17 defaults); fixing them changes code. |
| `.gitignore` whitelists `.dockerignore` and `.github`. | Its `/.*` rule would otherwise keep both out of git. |
| Package name stays `r-doc-builder`. | Renaming is a step 6 question in the spec. |
