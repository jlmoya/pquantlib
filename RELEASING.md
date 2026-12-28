# Releasing `pquantlib`

How to publish the **`pquantlib`** package (sources in [`pquantlib/`](pquantlib/)) to PyPI.
The other workspace members (`pquantlib-contrib`, `pquantlib-helpers`, `pquantlib-samples`,
`pquantlib-showcase`) are **not** published by this process.

- **Versioning** tracks the ported C++ QuantLib release (currently `1.44.1`). The git tag is `v<version>`.
- **Publishing is automated** by [`.github/workflows/release.yml`](.github/workflows/release.yml) —
  GitHub Actions builds `python -m build pquantlib` → `pquantlib/dist/` and uploads to PyPI/TestPyPI
  via **OIDC Trusted Publishing** (no API tokens).

## One-time setup — Trusted Publishers

Configure a Trusted Publisher on each index so GitHub can publish without a stored token. This was done for
the release of `1.42.1`; it is needed again only for a new index or another repository.

**TestPyPI** — <https://test.pypi.org> → *the project → Publishing*:

| Field | Value |
|---|---|
| PyPI Project Name | `pquantlib` |
| Owner | `jlmoya` |
| Repository name | `pquantlib` |
| Workflow filename | `release.yml` |
| Environment name | `testpypi` |

**PyPI** — <https://pypi.org> → same form, but **Environment name = `pypi`**.

The GitHub environments `testpypi` / `pypi` are created automatically on first run. Add required
reviewers under *Settings → Environments* if you want a manual approval gate before a publish.

## Documentation for each version

Review the root and module READMEs, the [wiki](https://github.com/jlmoya/pquantlib/wiki), installation commands,
sample programs, showcase instructions, package description, migration guide and release notes.
Update affected references together. Preserve the versions in historical release records.

Run the examples with the candidate package. Compare the displayed values and charts with the
results. Check the rendered pages and links, including the wiki in its separate Git repository,
before publishing.

## Cutting a release

1. **Verify the version** in [`pquantlib/pyproject.toml`](pquantlib/pyproject.toml) (`version = "X.Y.Z"`)
   and sync the lockfile if needed. Select the exact
   qualified commit for the TestPyPI workflow and for the release tag. If the package changes,
   repeat verification before publishing. For a future version bump:
   ```bash
   uv lock
   git add pquantlib/pyproject.toml uv.lock
   git commit -s -m "release: pquantlib X.Y.Z"
   ```

2. **Dry-run on TestPyPI first** — GitHub → *Actions → release → Run workflow* → `target: testpypi`.
   Check the uploaded wheel against the workflow artifact. In a new environment, install
   dependencies from PyPI and the exact candidate from TestPyPI. Run outside the checkout.
   ```bash
   candidate=$(python3 -c 'import tomllib; print(tomllib.load(open("pquantlib/pyproject.toml", "rb"))["project"]["version"])')
   work=$(mktemp -d)
   uv venv --python 3.15.3 "$work/venv"
   uv pip install --python "$work/venv/bin/python" 'numpy>=2.1' 'scipy>=1.13'
   uv pip install --python "$work/venv/bin/python" --no-deps --index-url https://test.pypi.org/simple/ "pquantlib==$candidate"
   "$work/venv/bin/python" -I -c 'import pquantlib, sys, importlib.metadata as m; assert m.version("pquantlib") == sys.argv[1]' "$candidate"
   ```
   Repeat the instrument pricing check with that installation.
   Confirm <https://test.pypi.org/project/pquantlib/> renders the README, version, and license.

3. **Publish to PyPI** — tag and push:
   ```bash
   git tag -a vX.Y.Z -m "PQuantLib vX.Y.Z"
   git push origin vX.Y.Z          # the pushed v* tag triggers the publish-pypi job
   ```
   Confirm <https://pypi.org/project/pquantlib/>.

## Notes

- The workflow builds **only** the `pquantlib` package (`python -m build pquantlib`), not the workspace root.
- TestPyPI alone uses `skip-existing: true`. Verify the uploaded files because a repeat run
  can leave an earlier build in place. The PyPI job fails on a duplicate. A pushed tag must
  match the package version and triggers publication immediately.
- The wheel is pure-Python (`py3-none-any`), requires **Python ≥ 3.14**, and ships `py.typed` + the
  `BSD-3-Clause` license (`dist-info/licenses/LICENSE.TXT`).
- **Manual fallback** (no CI): `uv build --package pquantlib` then
  `uv publish --index testpypi pquantlib/dist/*` (or `twine upload`).
