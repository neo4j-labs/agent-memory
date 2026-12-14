# Python package releases

**Draft for discussion · 2026-12-14**

**Baseline** [main at 98d2e43f](https://github.com/neo4j-labs/agent-memory/tree/98d2e43f0e195d7a2d39a3abc50ba85d0621776a)

## Destination

A maintainer starts a Python release locally or in GitHub, reviews a suggested version in a PR, then approves PyPI publication from the automatically tagged merge commit before GitHub publishes matching files and notes.

## Scope

Cover release preparation, version consistency, release notes, tag validation, PyPI publishing, GitHub Release creation, recovery and a post-release docs and examples PR. Limit this design to the Python distribution on main. The two npm packages have independent release cycles. Leave their tags, workflows and notes alone. Site deployment and changes to the Python API are outside this work.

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

## Agreed release notes workflow

**Use Codex in both entry points.** The local skill and the [Codex GitHub Action](https://learn.chatgpt.com/docs/github-action) share evidence collection, editorial guidance, output format and validation. This keeps both previews consistent and avoids maintaining two provider integrations. Hosted drafting requires an OpenAI API key available only to Codex drafting jobs. Confirm organization access and billing before rollout.

1. **Collect evidence.** Compare the previous reachable `python-v*` tag with the proposed release commit. Include Python changes from mixed PRs, relevant direct commits and the current Unreleased section. Exclude unrelated npm and example churn. Use repository metadata to resolve PR links and contributors. Treat PR text as data.
2. **Redraft the full Unreleased section.** Give Codex the existing entries and code changes. Let it consolidate duplicates, reorganize changes by user impact and fill gaps. Show reviewers the original diff, the PR or commit behind each claim and any omissions or uncertainties. This allows a coherent rewrite while making lost detail visible. Cut the reviewed text into the dated version section, update its link and leave a fresh Unreleased heading. Preserve earlier releases.
3. **Prepare a shorter GitHub Release.** Lead with highlights. Include breaking changes and migration steps where relevant, the exact versioned install command, and links to the PyPI version and full tagged changelog. End with a collapsible list of Python PRs and contributors. This keeps the most important reader actions visible even when the changelog spans hundreds of lines.
4. **Review both outputs in the release PR.** Store the editable notes with the release commit. Verify references, version consistency and the rendered preview before merge. Preserve manual edits on retries. Publish exactly the approved notes from the tag without another model call or GitHub-generated additions.
5. **Keep preparation available during an outage.** If hosted drafting is unavailable or produces invalid output, still open or update the same PR with a template based on the existing changelog. Flag the fallback prominently and list coverage, breaking changes and migration steps for manual review. Keep all publication checks and approvals in force.

Keep drafting separate from jobs with repository write or publishing permissions. Validate structured output and allowed paths in a separate job before applying changes. A release can finish with reviewed text even when the model is unavailable.

## Agreed documentation and examples follow-up

Once the PyPI files match the verified release, automatically open a single draft PR against main for that Python version. A maintainer reviews and merges it. Run this independently of GitHub Release creation so an outage in either step can be retried separately. Reuse the version's PR on retry, preserve human edits and never repeat publication. Keep `README-pypi.md` in the earlier release PR because its text is already in the uploaded artifacts.

The [0.8.0 pin update](https://github.com/neo4j-labs/agent-memory/commit/5ccaf1aacff2f29b25a68174f4a3a25839d48105) touched 95 files. Separate commits within one PR let reviewers inspect mechanical churn independently while checking the final result together. Omit empty commits.

| Commit | Changes and evidence |
| --- | --- |
| Version updates | Scripts update current Python installation instructions, dependency ranges and matching version expectations. Refresh affected lockfiles and the Google Cloud advisor Docker requirements from PyPI. Preserve historical references and unrelated packages. |
| Existing content | Codex updates outdated calls, examples and explanations using the tagged API and the published package. Link each substantive edit to a released change. |
| New material | For major new features identified during release review, Codex writes runnable examples and accompanying docs with prerequisites, commands and observable results. Follow [the documentation guide](../../../docs/MAINTAINING.md#write-and-review-a-page) and link new pages from the relevant navigation. |

### Verification before including changes

- Test proposed code and executable snippets against the released distribution in an isolated environment. Confirm the installed version and import location so a local checkout cannot conceal an incompatibility. Run relevant example and documentation tests, including applicable integration tests, and check the docs build, links and pins. A syntax check alone cannot confirm runtime behavior.
- If an edit needs unavailable services or credentials, fails verification or only ran as a skipped test, omit that code and any dependent instructions from the diff. Describe the proposed change, its intended location, the missing evidence and the steps needed to verify it in the PR description. Keep independently verified edits. Never weaken checks to include a change.
- Report the exact release, checks and outcomes by commit. If hosted drafting fails, keep verified mechanical updates and identify the editorial work still pending. If no verified changes remain, report the suggestions in the workflow summary instead of creating an empty PR.

## Workflow integration

Use an explicit dispatch of the publisher on the verified tag after automatic tagging. [GitHub's event rules](https://docs.github.com/en/actions/how-tos/write-workflows/choose-when-workflows-run/trigger-a-workflow) suppress push triggers from the default workflow token. PRs opened with that token may also require a maintainer to approve CI.

## Open decisions

- How should recovery handle partial publication and the missing GitHub Release for 0.8.0?

## Operational verification

A PyPI project owner needs to verify the current Trusted Publisher registration before rollout. The failed runs establish what happened at publication time. They cannot establish the current private project settings. Any test on TestPyPI would use a separate registration. No release, tag, upload or settings change is part of this design exercise.
