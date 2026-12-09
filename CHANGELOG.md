# Changelog

All notable changes to FLEXI-Haz will be documented in this file.

The format follows the principles of Keep a Changelog. Version numbers follow semantic versioning where practical.

## [Unreleased]

### Documentation revisions

- **Method name written "FLEXI-Haz" everywhere in prose** (one changelog line; comments and docstrings in
  four scripts under `experiments/setting1/`).
  - Why: match the spelling of the method and the paper. Technical identifiers (`flexihaz`, class names,
    `FLEXIHAZ_SOURCE_DIR`) are unchanged.
  - Check: `git grep` finds no other prose spelling.
  - Results change: no (comments and text only).
- **PyPI page revised** (`README_PYPI.md`).
  - Why: present FLEXI-Haz rather than the comparator, and describe both model formulations accurately.
  - What: new two-model introduction; CPU heading renamed; inputs of the quick start defined,
    `theta_summary()` moved next to `fit()`, comments about `model_type="zhong"` removed; note on `Z=None`;
    the Zhong et al. text taken out of the quick start and replaced by a short "Optional: Zhong et al. (2022)
    Comparator" section linking to the full description on GitHub (plus one sentence under "Documentation and
    links"); paper link added first; survival-curve intervals labelled as research code
    not included in the pip release; new "Credits" section.
  - Check: the page rendered with `readme_renderer`.
  - Results change: no (text only).
- **GitHub front page revised** (`README.md`).
  - Why: keep it in step with the PyPI page.
  - What: same two-model introduction, quick-start edits and "Credits" section as the PyPI page; the Zhong
    et al. subsection moved out of the quick start into its own section "Optional: Zhong et al. (2022)
    Comparator" (full text and example kept, after "Package interface"); last "Main features" bullet
    replaced; current paper title under "References".
  - Check: read through; the quick start no longer mentions Zhong.
  - Results change: no (text only).
- **API reference: scope of θ inference stated** (`docs/API.md`), after the two model definitions.
  - Why: no θ is estimated without `Z`, so there is nothing to give intervals for.
  - Check: `theta_summary()` raises `InputValidationError` when the model was fitted without `Z`.
  - Results change: no (text only).
- **`CITATION.cff`: `version` 0.1.0 → 0.2.0, `date-released` 2026-09-09 → 2026-12-05.**
  - Why: the file still described the release before this one.
  - Check: `version` equals `flexihaz.__version__`.
  - Results change: no (metadata only).

### Release preparation (since 0717ae1)

Every change made while preparing the PyPI release, relative to upstream commit `0717ae1`.
Each entry says what changed, why, which test proves it, and whether results change.

#### Added (tests)

- **Golden regression test** (`tests/test_golden.py`, `tests/_golden_cases.py`, `tests/make_golden.py`,
  `tests/data/golden_data.npz`, `tests/data/golden_v0_1.json`).
  - Why: lock the package's numerical output on the unmodified code before any fix, so later changes
    cannot move results silently.
  - How: refits three small cases on a stored 200-subject dataset and compares with outputs recorded on
    `0717ae1`. The cases are FLEXI-Haz with Z, FLEXI-Haz without Z, and `model_type="zhong"`. The compared
    outputs are θ̂, SE, 95% CI, the Cox warm-start θ, and survival or hazard on a 3×5 grid.
  - Tolerances are the same on every machine: θ̂ ±0.01, SE ±5%, CI ±0.02, survival ±0.01, hazard ±2%.
  - The data files are small test fixtures and are not part of the installed package.
  - Adds about 10 s to `pytest`.
  - Results change: no (tests only).

#### Added (continuous integration)

- **GitHub Actions workflow** (`.github/workflows/ci.yml`, new).
  - Why: the test suite had only been run on one machine (arm64 Linux, Python 3.11), while the
    classifiers claim Python 3.10–3.13. CI runs it on fresh machines for every supported version.
  - Triggers: pushes to `main` and `release/**` branches, pull requests into `main`, and a manual
    "Run workflow" button (`workflow_dispatch`). Permissions are read-only (`contents: read`).
  - `test` job: Ubuntu x86_64 runners, one per Python version (3.10, 3.11, 3.12, 3.13; all four run
    even if one fails), 30-minute timeout. Installs the CPU build of PyTorch from
    `https://download.pytorch.org/whl/cpu` first, so that `pip install -e ".[dev]"` does not download
    the CUDA build; prints the Python, platform, CPU and library versions; runs `pytest`. No pip
    caching, so every run installs what a new user would get from pip that day.
  - `build` job (Python 3.12, 15-minute timeout): builds the sdist and wheel with `python -m build`,
    runs `twine check --strict` (warnings fail the job), then installs CPU PyTorch and the built
    wheel with its `[test]` extra into a new, empty virtual environment, checks that `flexihaz` is
    imported from `site-packages` (the wheel, not `src/`), and runs the full test suite against it.
    - Why: the `test` job uses an editable install with `[dev]`, so it cannot see a module missing
      from the wheel, a dependency missing from `pyproject.toml`, or a wrong `[test]` extra.
      `pandas` and `lifelines` are imported only inside `fit()`, and `optuna` only inside
      `tune_flexihaz`, so an import check alone would miss them; the tests exercise both.
    - No README rendering step: `twine check` does not render Markdown (twine 7.0.0,
      `twine/commands/check.py`: `"text/markdown": None`), and a Markdown render cannot fail, so
      such a step would always pass. The PyPI page is checked by eye before a release instead.
  - Verified locally before the first push (arm64 WSL, Python 3.11, torch 2.15.0+cpu, numpy 2.4.6):
    the `build` job's steps run by hand in a throwaway virtual environment. The build succeeds,
    `twine check --strict` passes for both files, the wheel with `[test]` installs into the empty
    environment, `flexihaz` is imported from its `site-packages` (also when run from the repository
    root), and `pytest tests` against the installed wheel gives 78 passed (the 10 known Optuna
    warnings). `actionlint` reports no problems in `ci.yml`.
  - Verified on GitHub (private repository `galzw/flexi_private`, run 46252564887, commit `3aeb106`,
    2026-11-29; whole run 1 min 33 s): all five jobs pass on `ubuntu-latest` x86_64 runners (2-CPU
    AMD EPYC). All four `test` jobs give 78 passed, including the golden test, so its tolerances hold
    on x86_64:
    - Python 3.10.22: torch 2.14.1+cpu, numpy 2.2.6, scipy 1.15.3, scikit-learn 1.7.2, lifelines 0.30.0;
    - Python 3.11.18: torch 2.15.0+cpu, numpy 2.4.6, scipy 1.17.1, scikit-learn 1.9.1, lifelines 0.30.3;
    - Python 3.12.16 and 3.13.18: torch 2.15.0+cpu, numpy 2.5.5, scipy 1.18.1, scikit-learn 1.9.1,
      lifelines 0.30.3.

    The `build` job builds both files, `twine check --strict` passes, the wheel is imported from the
    clean environment's `site-packages`, and its tests give 78 passed. The only warnings are the
    known Optuna "step already reported" ones, already present on `0717ae1`: 10 on Python
    3.10–3.11, 11 on 3.12–3.13 (the number of colliding steps depends on how many epochs each fold
    trains).
  - Results change: no (CI only; no package code or test changed).

#### Changed (repository and packaging)

- **Untracked build and OS junk:** `src/.DS_Store` and `src/flexihaz/.DS_Store` (deleted) and
  `src/flexihaz.egg-info/` (generated by setuptools on every install or build).
  - Added `*.egg-info/` and `/build/` to `.gitignore`. `**/.DS_Store` was already ignored, but that
    does not apply to files that were already tracked.
  - Why: generated files in git go stale and showed as modified after every install.
  - setuptools still writes a freshly generated egg-info into the sdist, by design.
  - Results change: no.
- **Added `MANIFEST.in`** so the sdist includes the golden test's helper module, generator script and
  data. setuptools only includes `tests/test*.py` by default.
  - Why: without it, running the tests from the sdist failed with an import error.
  - Verified: the unpacked sdist runs the full suite (78 passed). The wheel is unchanged (31,557 bytes).
  - Results change: no.
- **License metadata in the PEP 639 format** (`pyproject.toml`): `license = { file = "LICENSE" }`
  became `license = "MIT"` (an SPDX identifier) plus `license-files = ["LICENSE"]`; the classifier
  `License :: OSI Approved :: MIT License` was removed; the build requirement was raised from
  `setuptools>=68` to `setuptools>=77`.
  - Why: setuptools deprecates the table form and the license classifier, and stops building
    projects that use them after 2027-02-18. Because `[build-system]` has no upper bound, the build
    would then break with no change on our side. setuptools 77 is the first version that supports
    the new fields, and it rejects a license classifier next to them.
  - The license is unchanged (MIT, same copyright holders). The wheel metadata now has
    `License-Expression: MIT` and `License-File: LICENSE` instead of the full license text in
    `License:`, and the LICENSE file is still shipped in the wheel and the sdist.
  - Verified: `python -m build` (setuptools 84.2.1) no longer prints the `project.license`
    deprecation warning; `twine check dist/*` passes for both files; `pytest` gives 78 passed (the
    10 known Optuna warnings). The wheel shrank from 31,557 to 30,919 bytes because the license
    text is no longer duplicated in `METADATA`.
  - Results change: no (metadata only).
- **Dependencies and extras** (`pyproject.toml`, `requirements.txt`, `requirements-dev.txt`,
  `src/flexihaz/tuning.py`):
  - `optuna` moved from the core dependencies to a new `[tune]` extra
    (`pip install "flexihaz[tune]"`). Only `tune_flexihaz` uses it, and it imports optuna inside the
    function, so `import flexihaz`, `fit()`, prediction and the theta inference do not need it.
  - `[test]` and `[dev]` now include `optuna`, so the two tuning tests run instead of being skipped
    (they use `pytest.importorskip("optuna")`). `[dev]` also gains `twine>=6.1`, the first twine
    version that reads Metadata 2.4 (`License-Expression`).
  - Removed the `experiments` extra (scikit-survival, tensorflow, matplotlib, jupyter): it installed
    large packages for code that is not shipped. Nothing is lost: scikit-survival is in
    `requirements-experiments.txt`, tensorflow and matplotlib are in
    `experiments/survival_ci/requirements.txt`, and no experiment uses jupyter.
  - `requirements.txt` keeps `optuna` on purpose: it is the file for working in the repository
    (experiments, tuning), and now states that it equals `pip install -e ".[tune]"`. Its package list
    is unchanged, so `requirements-experiments.txt` still provides optuna for Setting 2's
    `tune_zhong_optuna.py`. `requirements-dev.txt` gains `twine>=6.1`, matching `[dev]`.
  - The `ImportError` raised by `tune_flexihaz` without optuna now says
    `pip install "flexihaz[tune]"` (message text only), and the `tune_flexihaz` section of
    `docs/API.md` says it needs the `[tune]` extra.
  - Why: a plain `pip install flexihaz` should install only what the estimator needs.
  - Verified: the wheel metadata lists the six core packages unconditionally and optuna only under
    `extra == "tune"`, `"test"` and `"dev"`, with no `experiments` extra; `twine check` passes;
    with optuna blocked, `import flexihaz` works and `tune_flexihaz` raises the new message;
    `pytest` gives 78 passed with no skips (10 known Optuna warnings).
  - Results change: no. Installing from the `requirements*.txt` files gives the same packages as
    before, plus twine for development.
- **Project URLs** (`pyproject.toml` `[project.urls]`): `Repository` and `Documentation` pointed to
  `MatanBarTov/FLEXI-Haz`, which stopped on 11 Sep 2026 and lacks the later work. They now point to
  the canonical repository `AsafBanana/Flexi_Haz`, with `Homepage`, `Repository`,
  `Documentation` (`docs/API.md`), `Issues` and `Changelog`.
  - The `Issues` link returns 404 until Issues are enabled on the repository.
  - Not changed yet: a `Paper` link and `CITATION.cff` (`repository-code` still points to
    `MatanBarTov/FLEXI-Haz`). Both wait for the citation target. The `Paper` link was
    added on 2026-12-01 (see "Citation" below).
  - The `blob/main` links show the release files only once this release work is merged into `main`.
  - Verified: the wheel metadata lists the five `Project-URL` entries, none to `MatanBarTov`;
    `twine check` passes; the build shows no deprecation warning.
  - Results change: no (metadata only).
- **Version 0.2.0** (`src/flexihaz/__init__.py`, `README_PYPI.md`, `docs/API.md`): `__version__` is
  now `"0.2.0"` (was `"0.1.0"`), so the first PyPI release is 0.2.0. `README_PYPI.md` says "Version 0.2
  provides ..." and that survival-curve confidence intervals are planned for version 0.3 (two places);
  the example in `docs/API.md` shows `"0.2.0"`.
  - Why: decided 2026-12-01. The `[0.1.0] - 2026-09-09` entry below
    describes the code of 9 Sep 2026, which was never published; a new number keeps that entry
    accurate instead of reusing 0.1.0 for different code. PyPI never allows a version number to be
    reused.
  - Not changed yet: `CITATION.cff` `version` and `date-released`, set together at release.
  - Verified: the build gives `flexihaz-0.2.0` with `Version: 0.2.0` in the wheel metadata;
    `flexihaz.__version__` is `"0.2.0"`; `twine check --strict` passes; `pytest` gives 78 passed.
  - Results change: no (version text only).
- **Authors and maintainers** (`pyproject.toml`): `authors` is now Asaf Ben Arie, Gal Zwaygel,
  Matan Bar Tov, Malka Gorfine (was Matan Bar Tov, Asaf Ben Arie, Malka Gorfine), and a new
  `maintainers` list is Gal Zwaygel, Asaf Ben Arie, Matan Bar Tov, Malka Gorfine.
  - Why: agreed with the authors (2026-12-01). `CITATION.cff` follows the same list (see its
    entry below); `LICENSE` is unchanged.
  - Verified: the wheel metadata has `Author: Asaf Ben Arie, Gal Zwaygel, Matan Bar Tov, Malka Gorfine`
    and `Maintainer: Gal Zwaygel, Asaf Ben Arie, Matan Bar Tov, Malka Gorfine`; the build shows no
    warning; `twine check --strict` passes for both files.
  - Results change: no (metadata only).
- **`flexihaz.__version__` and top-level exceptions** (`src/flexihaz/__init__.py`,
  `pyproject.toml`, `docs/API.md`):
  - `flexihaz.__version__` added. It is the single source of the version: `pyproject.toml` now has
    `dynamic = ["version"]` and `[tool.setuptools.dynamic] version = { attr = "flexihaz.__version__" }`,
    so the number is written only in `__init__.py`. setuptools reads it as text, without importing
    the package. Reading it from the installed metadata instead was rejected, because it fails when
    the code runs from a source checkout without installing (`FLEXIHAZ_SOURCE_DIR` in the experiments).
  - `FlexiHazError`, `InputValidationError` and `NotFittedError` are now importable from `flexihaz`
    and listed in `__all__`. The old path `flexihaz.exceptions` still works.
  - `docs/API.md`: the exceptions section now lists all three (it omitted `FlexiHazError`), says what
    each means and where to import it from, and documents `__version__`.
  - Why: users can catch the package's errors without knowing its internal modules, and check
    which version they have.
  - Verified (manual, no new test): the build gives `flexihaz-0.1.0` with `Version: 0.1.0` in the
    wheel metadata; `flexihaz.__version__` equals `importlib.metadata.version("flexihaz")`;
    `flexihaz.InputValidationError` catches `FlexiHazardModel(batch_size=0)`,
    `flexihaz.NotFittedError` catches `predict_hazard` before `fit()`, and both are subclasses of
    `flexihaz.FlexiHazError`; `twine check` passes; `pytest` gives 78 passed (10 known Optuna
    warnings).
  - Results change: no (additions only).
- **PyPI project page** (`README_PYPI.md`, new): a separate README for PyPI, written for
  pip users. `README.md` (the GitHub front page) is unchanged.
  - Why: PyPI renders no `$`/`$$` math and cannot follow relative links, and the README's install
    and survival-CI sections are written for the repository, not for a pip user.
  - Intro: the README's text, with the formulas in plain Unicode, plus a scope paragraph
    (θ with SE and CI, point predictions; survival-curve CIs planned for version 0.3).
  - Installation: `pip install flexihaz`, Python >= 3.10 and the core dependencies; the `[tune]` extra
    for `tune_flexihaz`; a note on the CPU build of PyTorch on Linux; installing from source is a link
    to the repository's Installation section.
  - Quick start: the README's three examples (partially linear, fully nonparametric, Zhong), code
    unchanged. The fitted log-hazard is written without hats ("with θ and g replaced by their
    estimates"), because a combining hat renders beside the letter in many fonts; the Zhong formula is
    inline code.
  - Hyperparameter tuning: the README's `tune_flexihaz` example (code unchanged) as its own section,
    with a sentence on what it does and that it needs the `[tune]` extra.
  - Documentation and links: absolute GitHub links to the API reference (`docs/API.md`), the source
    code, the experiments, the survival-curve CI code (TensorFlow, in the repository; planned for the
    package in version 0.3) and the changelog. No Issues link while Issues are disabled. An
    Issues link was added on 2026-12-01 (see "Issues link" below).
  - License: names the MIT License and links to `LICENSE` on GitHub.
  - Not yet written: a Citation section, which waits for the citation target. Added on
    2026-12-01 (see "Citation" below).
  - `pyproject.toml`: `readme = "README_PYPI.md"` (was `README.md`), so the build puts the new file
    into the package metadata that PyPI shows.
  - Verified: `python -m build` (setuptools 84.2.1) succeeds; the wheel `METADATA` and the sdist
    `PKG-INFO` hold exactly the text of `README_PYPI.md` (`Description-Content-Type: text/markdown`);
    the sdist ships both `README_PYPI.md` and `README.md`; the description taken from the built wheel,
    rendered with `readme_renderer[md]` (comrak, as PyPI), has no `$` and no relative links (6 absolute
    GitHub links, all to files on `main`); `twine check` passes for both files; `pytest` gives 78
    passed (10 known Optuna warnings). The wheel shrank from 30,919 to 28,784 bytes (shorter
    description); its file list is unchanged.
  - Results change: no (documentation only).
- **Citation** (`README_PYPI.md`, `pyproject.toml`): a new "Citation" section on the PyPI page,
  between "Documentation and links" and "License", asks users to cite the paper: Ben Arie, A. and
  Gorfine, M. (2025), "FLEXI-Haz: Semiparametric Deep Survival Inference Beyond Proportional
  Hazards", arXiv:2512.10570, as a text reference and a BibTeX entry. `[project.urls]` gains
  `Paper = "https://arxiv.org/abs/2512.10570"`.
  - Why: agreed with the authors (2026-12-01): cite the arXiv paper, linking to its latest
    version; the paper is under journal review. The link has no version suffix, so it always opens
    the latest version (v3, 20 Oct 2026, at the time of writing). The year is that of the first
    posting (Dec 2025).
  - `README.md` (its citation placeholder) is not changed. `CITATION.cff`: see the next entry.
  - Verified: the build shows no warning; `twine check --strict` passes for both files; the wheel
    metadata has six `Project-URL` entries including `Paper`, and its description equals
    `README_PYPI.md`; rendered with `readme_renderer` (as PyPI), the section shows the reference as a
    quote with a clickable arXiv link and the BibTeX block, and the page has no `$`.
  - Results change: no (documentation and metadata only).
- **Issues link** (`README_PYPI.md`, "Documentation and links"): a new line
  "[Issues](https://github.com/AsafBanana/Flexi_Haz/issues): report bugs or ask questions.", after the
  source-code link.
  - Why: the authors agreed to take bug reports through GitHub Issues and to link them from PyPI
    (2026-12-01). The link returns 404 until Issues are turned on for the repository; check that it opens before
    any upload.
  - Results change: no (documentation only).
- **Paper-reproduction tag** (`experiments/experiments_README.md`, the four READMEs in
  `experiments/setting1/`, `setting2/`, `rotterdam/`, `survival_ci/`, and `README_PYPI.md`):
  the experiments README gains a "Reproducing the paper" section: the paper's results were produced
  with the code at the git tag `code-paper` (commit `0717ae1`, 12 Oct 2026), with the commands to
  clone the repository, check out the tag and install from it. Each experiment README points to
  that section in one line, and the PyPI page's "Experiments" link says which tagged version
  produced the paper's results.
  - Why: the experiment scripts call private package functions (`_fit_expanded` and others), so
    later package changes could break them; the tag keeps the paper's code reproducible whatever
    changes afterwards. Agreed with the authors (2026-12-01).
  - The tag was pushed to the canonical repository on 2026-12-01 (annotated, on `0717ae1`); the
    `tree/code-paper` links open.
  - Results change: no (documentation only; no experiment code changed).
- **`CITATION.cff` rewritten** (the file behind GitHub's "Cite this repository" button).
  - Software `authors`: Asaf Ben Arie, Gal Zwaygel, Matan Bar Tov, Malka Gorfine (was Matan Bar Tov,
    Asaf Ben Arie, Malka Gorfine), matching `pyproject.toml`. `repository-code` now points to
    `https://github.com/AsafBanana/Flexi_Haz` (was `MatanBarTov/FLEXI-Haz`).
  - The `references` entry for the paper became `preferred-citation`, so GitHub offers the paper
    rather than the software, as on the PyPI page. It has the paper's current title ("FLEXI-Haz:
    Semiparametric Deep Survival Inference Beyond Proportional Hazards"; the old one was "Flexible
    deep neural networks for partially linear survival data: Estimation and survival inference"),
    the same authors and year (2025), `journal: "arXiv preprint arXiv:2512.10570"` and the arXiv URL.
    `message` now asks users to cite that paper.
  - Fixed: the file was invalid. Its identifier `type: arxiv` is not allowed by the Citation File
    Format (only `doi`, `url`, `swh`, `other`); it is now `type: other` with value
    `arXiv:2512.10570`.
  - Why: same author list as `pyproject.toml`; citing the paper agreed with the authors
    (2026-12-01). `LICENSE` stays unchanged.
  - Not changed yet: `version` (0.1.0) and `date-released` (2026-09-09); both are set at release.
  - Verified: `cffconvert --validate` (cffconvert 2.0.0) reports the old file invalid and the new file
    valid against schema 1.2.0. `cffconvert` does not render `preferred-citation`, so the GitHub button
    itself is checked once the file is on the canonical repository.
  - Results change: no (citation metadata only).

#### Changed (documentation)

- **`theta_hat` scale note** (`docs/API.md`; `src/flexihaz/estimator.py`, class docstring only).
  - What: "Linear coefficient output" now says to use `theta_hat_original_scale`: with the default
    `standardize=True`, `theta_hat` is the coefficient of the standardized `Z` (equal with
    `standardize=False`). It also lists the other outputs, all on the original scale
    (`var_theta_hat`, `theta_ci_95`, `theta_summary()`, `restart_results_`). The class docstring
    gets the same note.
  - Why: the name suggests the estimate of θ, and API.md did not say which attribute is which.
    The names are unchanged; renaming is left to the authors.
  - Verified (probe, n = 300, SD of Z 9.75): `theta_hat` 0.318 vs `theta_hat_original_scale`
    0.0326 (= 0.318 / 9.75); SE, CI and `theta_summary()` on the original scale; identical with
    `standardize=False`. `pytest` gives 78 passed (10 known Optuna warnings).
  - Results change: no (documentation only).

### Added

- `n_restarts` and `restart_selection` options for `FlexiHazardModel`: fit several networks and keep the one with the lowest validation loss or the efficient score closest to zero, with per-restart diagnostics in `restart_results_`.
- `--n-restarts` / `--restart-selection` options in the partially linear simulation runner.
- `theta_lr_multiplier` option for `FlexiHazardModel`: the linear (`theta`) branch is trained with `learning_rate * theta_lr_multiplier` in its own Adam parameter group, in every learning-rate phase.
- `model_type="zhong"` option for `FlexiHazardModel`: the proportional-hazards model of Zhong, Mueller and Wang (2022), `h(t | X, Z) = h0(t) exp{theta^T Z + g(X)}`, fitted with the same estimator. The network has no time input, training is full-batch on the Breslow partial likelihood, `theta` is refined by profiling the partial likelihood with `g` fixed, and the projection networks for the covariance and the efficient score are additive (`g_X(X) + g_T(t)`). Cumulative hazard and survival use the Breslow baseline. `max_epochs` / `patience` now default to `None`, resolving to `500` / `30` for the default model and `5000` / `35` for `model_type="zhong"`. New `ZhongPHNet`, `AdditiveProjectionNet`, `cox_partial_likelihood_loss`, and a `projection_net` argument for `estimate_theta_variance` / `crossfitted_score_residuals`.
- `--theta-lr-mult` and `--model-type {flexihaz,zhong}` options in the partially linear simulation runner.

### Added (unreleased, continued)

- `projection_batch_size` for `FlexiHazardModel`: minibatch of the residual projection networks (default `None` = `min(batch_size, 2048)`, the previous behaviour).
- `theta_init_subjects="all" | "train"` for `FlexiHazardModel`: whether the Cox warm start of `theta` uses all subjects or only the internal training subjects.

### Removed

- `num_workers`, `pin_memory` and `persistent_workers` constructor options: they had no effect (batches are produced by indexing in-memory tensors, not by a `DataLoader`).

### Fixed

- Learning-rate phases: the best validation loss is now carried from one phase into the next (`_fit_expanded(init_best_val=...)`), so a later, lower-rate phase only replaces the weights when it improves on the whole run's best so far. Previously each phase restarted early stopping from `+inf` and could end on worse weights than the previous phase had found.
- Early stopping ignores non-finite validation losses (and warns) instead of silently never improving.
- The exact `theta` refinement (`refine_theta`) now uses the training rows only; the internal validation subjects are used for early stopping and never enter the point estimate (the covariance was already computed on training subjects only).

### Changed

- The Cox warm start of `theta` (`theta_init="cox"`) is fitted jointly on `(X, Z)` instead of `Z` alone, so `theta` does not absorb the part of X's effect that leaks through the X-Z correlation.

### Planned

- Public package release.
- PyPI publication.
- Citation update when the accompanying paper becomes available.

## [0.1.0] - 2026-09-09

### Added

- Partially linear neural hazard model with a separate linear covariate component.
- Fully nonparametric neural hazard model.
- Administrative truncation and time-grid construction.
- Expanded interval-level full-likelihood training.
- Subject-level train/validation splitting.
- Three-phase learning-rate schedule and early stopping.
- Optional Cox initialization of the linear coefficient.
- Post-training coefficient refinement.
- Variance estimation and confidence intervals for the partially linear coefficient.
- Hazard, cumulative-hazard, and survival prediction.
- Optuna-based hyperparameter tuning.
- Simulation and Rotterdam breast-cancer reproducibility experiments.
- Package robustness and smoke tests.
