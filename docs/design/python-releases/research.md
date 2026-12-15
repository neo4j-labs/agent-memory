# Python release workflow on main

**Reviewed 2026-12-14** against [main at 98d2e43f](https://github.com/neo4j-labs/agent-memory/tree/98d2e43f0e195d7a2d39a3abc50ba85d0621776a). [Return to the design](design.md).

## What happened

The [Python publisher](../../../.github/workflows/publish-python.yml) already listens for pushes of `python-v*`. It compares the suffix with both source versions, builds with uv, passes distributions to the PyPA action in the `pypi` environment, then asks GitHub to generate notes and attach the same files. Every recent build succeeded. Every PyPI job failed. Every GitHub Release job was skipped.

| Tag | Actions run (UTC) | PyPI upload (UTC) | GitHub Release at review |
| --- | --- | --- | --- |
| [python-v0.5.0](https://github.com/neo4j-labs/agent-memory/actions/runs/26691526563) | May 30 18:25 | [May 30 23:23](https://pypi.org/project/neo4j-agent-memory/0.5.0/#files) | Missing |
| [python-v0.6.0](https://github.com/neo4j-labs/agent-memory/actions/runs/34878758571) | Sep 14 18:06 | [Sep 14 18:04](https://pypi.org/project/neo4j-agent-memory/0.6.0/#files) | [Notes only](https://github.com/neo4j-labs/agent-memory/releases/tag/python-v0.6.0) |
| [python-v0.7.0](https://github.com/neo4j-labs/agent-memory/actions/runs/37683677902) | Oct 7 20:39 | [Oct 7 20:36](https://pypi.org/project/neo4j-agent-memory/0.7.0/#files) | [Notes only](https://github.com/neo4j-labs/agent-memory/releases/tag/python-v0.7.0) |
| [python-v0.8.0](https://github.com/neo4j-labs/agent-memory/actions/runs/40505656607) | Oct 27 12:40 | [Oct 22 18:53](https://pypi.org/project/neo4j-agent-memory/0.8.0/#files) | Missing |

Times come from Actions and [PyPI file metadata](https://pypi.org/pypi/neo4j-agent-memory/json). Each version has a wheel and source distribution. The three most recent uploads predate their tag workflows. A fresh upload of the same filenames would fail even after fixing publisher registration.

The [0.7.0 job](https://github.com/neo4j-labs/agent-memory/actions/runs/37683677902/job/113005990350) and [0.8.0 job](https://github.com/neo4j-labs/agent-memory/actions/runs/40505656607/job/122194280427) report `invalid-publisher`. [PyPI explains](https://docs.pypi.org/trusted-publishers/troubleshooting/) that a valid identity did not match a publisher at the time. The older failures have no verified cause. A project owner must check the [existing project's publisher settings](https://docs.pypi.org/trusted-publishers/adding-a-publisher/) for owner `neo4j-labs`, repository `agent-memory`, workflow filename `publish-python.yml` and environment `pypi`. The current PyPI account settings are unverified. The GitHub environment had no protection rules or branch/tag restrictions at review.

## What preparation involves

- [CONTRIBUTING.md](../../../CONTRIBUTING.md#publishing) asks maintainers to edit two versions, cut the changelog, wait for green CI on main and push a tag. The [version test](../../../tests/unit/test_version_consistency.py) compares source values. The [0.8.0 bump](https://github.com/neo4j-labs/agent-memory/commit/f5dfb798a5cea3ebdead6325d9a25e352d1d545a) also updated the root lockfile. The changelog has a 0.8.0 heading but lacks its footer link.
- [Python CI](../../../.github/workflows/ci-python.yml) tests 3.11–3.13, builds and imports a wheel. It is path-filtered on pushes and PRs to main. A tag, a changelog-only edit or a publisher-only edit does not itself ensure this CI ran. The publisher builds again without checking the tagged commit's CI result or membership in main.
- [pyproject.toml](../../../pyproject.toml) uses Hatchling and packages `README-pypi.md` as the description. The [tagged README](https://github.com/neo4j-labs/agent-memory/blob/python-v0.8.0/README-pypi.md) and [published 0.8.0 description](https://pypi.org/project/neo4j-agent-memory/0.8.0/) instruct readers to install 0.7.0. The [later pin update](https://github.com/neo4j-labs/agent-memory/commit/5ccaf1aacff2f29b25a68174f4a3a25839d48105) only helps future builds. Check packaged install instructions before uploading.
- The Google Cloud and AWS advisor backends install from PyPI. Their locks and the Google Docker requirements need the published package. Other examples can use local source. [Docs maintainers](../../../docs/MAINTAINING.md#release-verification) verify released claims separately. [Example pin tests](../../../tests/examples/test_manifest_pins.py) and [tutorial tests](../../../tests/docs/test_core_python_tutorials.py) constrain edits. A global version substitution would also rewrite historical references and unrelated dependencies.
- The [Makefile](../../../Makefile) offers independent local build and upload targets. Using both a production upload and a tag trigger for one version creates two attempts to publish.

## Options and trade-offs

| Option | Benefit | Cost here |
| --- | --- | --- |
| Keep the tag workflow and add release preparation | Preserves tag conventions and the existing Python CI and packaging stack. A maintainer picks the version. | Needs explicit handling of version files, changelog sections, and example pins. |
| [Release Please](https://github.com/googleapis/release-please) | Maintains a release PR, derives versions and changelogs from Conventional Commits and can create tags. | Mixed commit conventions and independently released packages require policy changes and component configuration. An automated tag push with the default token cannot start the current publisher. |
| [GitHub generated notes](https://docs.github.com/en/repositories/releasing-projects-on-github/automatically-generated-release-notes) | PR links and contributor attribution. The [API](https://docs.github.com/en/rest/releases/releases#generate-release-notes-content-for-a-release) supports a specific previous Python tag and a package-specific configuration file. | Categories filter by labels and authors. They lack path filters. The 0.7.0 notes lead with example and TypeScript dependencies. A global configuration also affects both npm workflows. |
| Render the reviewed [Python changelog](../../../CHANGELOG.md) | Preserves migration guidance and breaking changes. A short summary and a link to the full tagged section work even for long releases. | Entries need editorial review. The 0.7.0 section exceeded 600 lines. PR attribution requires a separate input. |
| [Towncrier](https://towncrier.readthedocs.io/en/stable/) | Per-change fragments reduce conflicts and produce grouped, user-facing notes. | Requires a new contribution convention and a transition for the existing Unreleased section. |

## Constraints on automation

- [GitHub event handling](https://docs.github.com/en/actions/how-tos/write-workflows/choose-when-workflows-run/trigger-a-workflow) suppresses downstream push workflows for tags created with the default workflow token. Use a human tag push, an explicit dispatch or a single coordinated run. Account for workflow approval on bot-authored PRs.
- [GitHub tag rules](https://docs.github.com/en/repositories/configuring-branches-and-merges-in-your-repository/managing-rulesets/available-rules-for-rulesets) can restrict tag creation, updates and deletion. [Environment rules](https://docs.github.com/en/actions/reference/workflows-and-actions/deployments-and-environments) independently limit deployable refs and can require review.
- [PyPA guidance](https://packaging.python.org/en/latest/guides/publishing-package-distribution-releases-using-github-actions-ci-cd-workflows/) and the [publish action](https://github.com/pypa/gh-action-pypi-publish) support an isolated upload job with Trusted Publishing and automatic attestations. Today both repository write and identity-token permissions apply across the workflow. Scope each permission to its consumer.
- [uv](https://docs.astral.sh/uv/guides/package/) supports version changes and isolated package testing. Exercise the exact wheel and source distribution outside the checkout. The [PyPI version API](https://docs.pypi.org/api/json/) exposes filenames and hashes for reconciliation. [GitHub CLI](https://cli.github.com/manual/gh_release_create) can require an existing tag and take a notes file and assets. These capabilities let a maintainer finish a GitHub release without uploading to PyPI again.
