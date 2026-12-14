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

## Open decisions

- Should a maintainer push the tag after a generated release PR, should merging that PR trigger publication, or should preparation stay manual?
- Should notes use curated highlights, a filtered list of Python PRs and contributors, or both?
- Is the authorized release action sufficient, or should a reviewer also approve the PyPI deployment?
- Should automation prepare a follow-up PR for examples and documentation? Should the design cover the missing GitHub Release for 0.8.0?

## Operational verification

A PyPI project owner needs to verify the current Trusted Publisher registration before rollout. The failed runs establish what happened at publication time. They cannot establish the current private project settings. Any test on TestPyPI would use a separate registration. No release, tag, upload or settings change is part of this design exercise.
