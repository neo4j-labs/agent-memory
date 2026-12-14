# Python package releases

**Draft for discussion · 2026-12-14**

**Baseline** [main at 98d2e43f](https://github.com/neo4j-labs/agent-memory/tree/98d2e43f0e195d7a2d39a3abc50ba85d0621776a)

## Destination

A maintainer starts a Python release locally or in GitHub, reviews a suggested version in a PR, then approves PyPI publication from the automatically tagged merge commit before GitHub publishes matching files and notes.

## Scope

Cover release preparation, version consistency, release notes, tag validation, PyPI publishing, GitHub Release creation and recovery. Limit this design to the Python distribution on main. The two npm packages have independent release cycles. Leave their tags, workflows and notes alone. Site deployment and changes to the Python API are outside this work.

## Findings

The [release investigation](research.md) records the four recent runs, the published packages, relevant repository files and upstream guidance. Three findings shape the design.

1. Tag automation exists. All four builds succeeded and publishing failed before the GitHub Release job. PyPI rejected the publisher identity for the two most recent runs. All four versions are already available on PyPI.
2. Release preparation affects the contents of the package. The published 0.8.0 description directs readers to install 0.7.0. Some examples need the new version to exist on PyPI before their lockfiles can be updated.
3. The repository combines three packages. The previous GitHub Release can differ from the previous Python tag. A repository-wide PR list obscures changes Python users need to act on.

## Agreed release workflow

1. **Start from either entry point.** Run `$python-release prepare` locally or choose **Run workflow** in GitHub Actions. Both collect the same evidence from main, apply the same checks and open or refresh one release PR. The local [repository skill](https://learn.chatgpt.com/docs/build-skills) supports interactive preparation. The Actions button makes the same process available without a local setup.
2. **Recommend a version and explain it.** Use the preceding reachable Python tag and describe which changes justify the proposed bump. For example, new public features could justify 0.9.0 over 0.8.1. This example reserves no version. The maintainer can accept the proposed version by merging or override it in the PR before merge. Reconcile the declarations, root lockfile, packaged README, changelog and preview after an override. Preserve edited prose and rerun checks. This leaves judgment about compatibility with the reviewer.
3. **Tag the merge automatically.** Merging the identified release PR into main creates `python-vX.Y.Z` at the exact merged commit. Ordinary merges do nothing. Verify that the tag resolves to that commit and require successful Python CI for that SHA before publication. A missing, pending or failed result blocks upload. Never substitute the latest main tip or a PR test commit.
4. **Approve publication in GitHub.** Build once for release, test both distributions in clean environments and show the version, tag, commit, checks, hashes and reviewed notes before approval. Configure the [GitHub pypi environment](https://docs.github.com/en/actions/reference/workflows-and-actions/deployments-and-environments) with the releasing maintainer as an eligible required reviewer. Ensure the maintainer who merged can approve this job. Only the isolated upload job enters this environment. Declining or withholding approval leaves the tag intact and the release unpublished. This gives the maintainer control over release timing without a manual tag push.
5. **Finish after upload.** Verify the PyPI filenames and SHA-256 digests, then create the GitHub Release on the existing tag using the reviewed notes and those same files. A failed GitHub step or consumer update must be recoverable independently of the PyPI upload.

## Automation options for review

Today the tag starts automation. Maintainers still prepare the release, check CI, push the tag and update examples. The [0.8.0 pin update](https://github.com/neo4j-labs/agent-memory/commit/5ccaf1aacff2f29b25a68174f4a3a25839d48105) touched 95 files. The proposed follow-up PR would give maintainers a separate opportunity to review these changes.

| Stage | Scripts and Actions | Optional AI assistance | Maintainer |
| --- | --- | --- | --- |
| Prepare | Collect merged changes since the preceding reachable Python tag, including mixed-language PRs touching Python. Update version fields, root lock, packaged README and changelog links. Open or refresh one release PR. | Compare the diff, PRs and Unreleased section. Draft highlights, migration steps and missing entries. Cite a PR or commit per claim and flag uncertainty. | Confirm or override the recommendation, review breaking changes and notes, then merge. |
| Publish | Validate CI and metadata, test artifacts, upload, check hashes and create the GitHub Release using the exact reviewed notes. | None. | Approve the PyPI job in GitHub. |
| Follow up | After verifying PyPI, update known install pins and ranges, regenerate dependent locks and Docker requirements and run affected checks. Open one draft PR per version. | Compare the tagged API with the examples and docs. Propose targeted changes for outdated calls and prose, identifying the evidence for each. | Review the diff and unresolved items, then merge. |

### AI drafting options

For hosted drafts, the [Codex GitHub Action](https://learn.chatgpt.com/docs/github-action) can return structured output using an OpenAI API key configured for the job. An alternative is [GitHub Agentic Workflows](https://docs.github.com/en/copilot/concepts/agent-capabilities/agent-powered-workflows-and-operations/about-github-agentic-workflows) with a supported provider and declared PR outputs. Confirm organization access and billing before selecting a provider.

Keep drafting separate from jobs with write or publishing permissions. Treat PR text as data. Validate proposed paths, citations and changes in a separate job before committing to a PR branch. Restrict edits to reviewed targets, protect historical references and avoid silently changing tests to fit a draft. Surface failed checks to reviewers. A rerun should preserve maintainer edits and avoid duplicate PRs. If AI is unavailable, keep the changelog-based preview, mechanical updates and a review checklist. A failed follow-up can be retried independently.

Use an explicit dispatch of the publisher on the verified tag after automatic tagging. [GitHub's event rules](https://docs.github.com/en/actions/how-tos/write-workflows/choose-when-workflows-run/trigger-a-workflow) suppress push triggers from the default workflow token. PRs opened with that token may also require a maintainer to approve CI.

## Open decisions

- Which AI provider should draft notes in Actions, and what happens if it is unavailable?
- Should notes use curated highlights, a filtered list of Python PRs and contributors, or both?
- Should automation prepare a follow-up PR for examples and documentation? Should the design cover the missing GitHub Release for 0.8.0?

## Operational verification

A PyPI project owner needs to verify the current Trusted Publisher registration before rollout. The failed runs establish what happened at publication time. They cannot establish the current private project settings. Any test on TestPyPI would use a separate registration. No release, tag, upload or settings change is part of this design exercise.
