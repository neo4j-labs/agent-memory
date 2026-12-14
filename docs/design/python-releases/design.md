# Python package releases

**Draft for discussion · 2026-12-14**

**Baseline** [main at 98d2e43f](https://github.com/neo4j-labs/agent-memory/tree/98d2e43f0e195d7a2d39a3abc50ba85d0621776a)

## Destination

A maintainer can release `neo4j-agent-memory` from a reviewed Python tag on main with matching PyPI distributions and a GitHub Release containing Python-specific notes.

## Scope

Cover release preparation, version consistency, release notes, tag validation, PyPI publishing, GitHub Release creation and recovery. Limit this design to the Python distribution on main. The two npm packages have independent release cycles. Leave their tags, workflows and notes alone. Site deployment and changes to the Python API are outside this work.

## Findings

The [release investigation](research.md) records the four recent runs, the published packages, relevant repository files and upstream guidance. Three findings shape the design.

1. Tag automation exists. All four builds succeeded and publishing failed before the GitHub Release job. PyPI rejected the publisher identity for the two most recent runs. All four versions are already available on PyPI.
2. Release preparation affects the contents of the package. The published 0.8.0 description directs readers to install 0.7.0. Some examples need the new version to exist on PyPI before their lockfiles can be updated.
3. The repository combines three packages. The previous GitHub Release can differ from the previous Python tag. A repository-wide PR list obscures changes Python users need to act on.

## Proposed workflow for review

1. A maintainer chooses the version. Prepare a reviewable change to the version declarations, lockfile, packaged README and Python changelog. Show a preview of the GitHub notes before publication.
2. Verify the exact tagged commit belongs to main and has passed Python CI. Confirm the tag, versions, package metadata and notes agree. A missing CI result needs an explicit path to run CI on that commit.
3. Build once for publication. Test the wheel and source distribution in clean environments. Hand the verified files to an isolated Trusted Publishing job. Confirm the published filenames and SHA-256 digests.
4. Create the GitHub Release on the existing tag with the reviewed notes and those same files. A failure here should be recoverable without another PyPI upload.
5. Update consumers that require the published version after it becomes available. Keep the production upload out of any retry of that work.

## Automation options for review

Today the tag starts automation. Maintainers still prepare the release, check CI, push the tag and update examples. The [0.8.0 pin update](https://github.com/neo4j-labs/agent-memory/commit/5ccaf1aacff2f29b25a68174f4a3a25839d48105) touched 95 files. The following division of work would let a maintainer choose a version and review two PRs.

| Stage | Scripts and Actions | Optional AI assistance | Maintainer |
| --- | --- | --- | --- |
| Prepare | Collect merged changes since the preceding reachable Python tag, including mixed-language PRs touching Python. Update version fields, root lock, packaged README and changelog links. Open or refresh one release PR. | Compare the diff, PRs and Unreleased section. Draft highlights, migration steps and missing entries. Cite a PR or commit per claim and flag uncertainty. | Choose version, check breaking changes, edit notes and approve. |
| Publish | Validate CI and metadata, test artifacts, upload, check hashes and create the GitHub Release using the exact reviewed notes. | None. | Push the tag unless automatic tagging is selected. |
| Follow up | After verifying PyPI, update known install pins and ranges, regenerate dependent locks and Docker requirements and run affected checks. Open one draft PR per version. | Compare the tagged API with the examples and docs. Propose targeted changes for outdated calls and prose, identifying the evidence for each. | Review the diff and unresolved items, then merge. |

### One workflow with two entry points

A [repository skill](https://learn.chatgpt.com/docs/build-skills) such as `$python-release prepare X.Y.Z` could run locally for an interactive preview, edits and retries. A maintainer could also start preparation from the Actions UI. Both should use the same version logic, evidence collection, notes template and checks. A local skill alone requires someone to invoke it. An Actions job can start the follow-up automatically after successful publication.

For hosted drafts, the [Codex GitHub Action](https://learn.chatgpt.com/docs/github-action) can return structured output using an OpenAI API key configured for the job. An alternative is [GitHub Agentic Workflows](https://docs.github.com/en/copilot/concepts/agent-capabilities/agent-powered-workflows-and-operations/about-github-agentic-workflows) with a supported provider and declared PR outputs. Confirm organization access and billing before selecting a provider.

Keep drafting separate from jobs with write or publishing permissions. Treat PR text as data. Validate proposed paths, citations and changes in a separate job before committing to a PR branch. Restrict edits to reviewed targets, protect historical references and avoid silently changing tests to fit a draft. Surface failed checks to reviewers. A rerun should preserve maintainer edits and avoid duplicate PRs. If AI is unavailable, keep the changelog-based preview, mechanical updates and a review checklist. A failed follow-up can be retried independently.

If merge triggers tagging, explicitly dispatch publication against the verified tag or coordinate it in the same run. [GitHub's event rules](https://docs.github.com/en/actions/how-tos/write-workflows/choose-when-workflows-run/trigger-a-workflow) suppress push triggers from the default workflow token. PRs opened with that token may also require a maintainer to approve CI.

## Open decisions

- Should AI drafting run through a local skill, in GitHub Actions, or both? Which provider can this organization use for hosted runs?
- Should a maintainer push the tag after a generated release PR, should merging that PR trigger publication, or should preparation stay manual?
- Should notes use curated highlights, a filtered list of Python PRs and contributors, or both?
- Is the authorized release action sufficient, or should a reviewer also approve the PyPI deployment?
- Should automation prepare a follow-up PR for examples and documentation? Should the design cover the missing GitHub Release for 0.8.0?

## Operational verification

A PyPI project owner needs to verify the current Trusted Publisher registration before rollout. The failed runs establish what happened at publication time. They cannot establish the current private project settings. Any test on TestPyPI would use a separate registration. No release, tag, upload or settings change is part of this design exercise.
