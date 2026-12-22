# Contributing

Use one Issue for an independently verifiable outcome. Keep small
implementation steps as checkboxes; give separately owned outcomes a linked
sub-issue. Use the same form for bugs, changes and sub-issues.

```mermaid
flowchart LR
    Draft --> Ready --> Doing --> Acceptance --> Done
    Doing --> Replan
    Replan --> Ready
```

Before `Ready`, identify the owner, scope, shared interfaces, dependencies and
acceptance criteria. Check open Issues and PRs for overlap.

## Python dependencies

Edit the direct pins in `contrib/ci/requirements.in` and regenerate
`contrib/ci/requirements.txt` with uv 0.11.7. Run this from the repository root.

```sh
uv pip compile --python-version 3.12 --python-platform x86_64-unknown-linux-gnu \
  --index-strategy unsafe-best-match --only-binary :all: \
  --generate-hashes --emit-index-url --emit-build-options \
  --custom-compile-command 'the command in CONTRIBUTING.md' \
  -o contrib/ci/requirements.txt contrib/ci/requirements.in
```

Install the lock with the command in [README.md](README.md) and run
`bash contrib/ci/audit.sh`. If an advisory has no fix, add its
`--ignore-vuln ID` to the audit command in the script after maintainer
approval. Record the reason and a UTC expiry date beside it. Add a date
check that fails the audit on or after expiry, and remove the exception
when a fix is available.

## Issues and sub-issues

Every Issue needs motivation, a concrete example or bug reproduction,
expected behavior, scope and acceptance criteria. A sub-issue also links its
parent. Prefer short code blocks, board diagrams and diffs to long prose.

The [Issue form](.github/ISSUE_TEMPLATE/work.yml) supplies these fields. When
using the API or CLI, keep the same headings and meaning:

````markdown
### Work type
Bug

### Parent issue
None

### Motivation
A pawn facing an opponent with a wall behind it must be able to step
diagonally; otherwise self-play never learns the side-step.

### Example / bug reproduction
```text
size=5 players=2  P0 c2  P1 c3  wall c3h (behind P1)
pawn moves of P0 → [b2, c1, d2]      # observed: b3 and d3 are missing
```

### Expected outcome
```text
pawn moves of P0 → [b2, b3, c1, d2, d3]
```

### Scope and coordination
Owner: claude-coordinator
Writes: cpp/quoridor/rules/state.cpp and its gtests
Interface: docs/RULES.md section "Pawn moves" (unchanged)
Depends on: None
Resources: CPU

### Acceptance criteria
- [ ] AC-1: The position above yields the expected move list in C++.
- [ ] AC-2: The differential test agrees with the Python reference.
````

This is a synthetic example, not a claim that this bug exists. Show actual
versus expected behavior for bugs. For a feature, show a small intended
input/output or usage example instead.

A sub-issue keeps all those fields and changes its relationship:

```markdown
### Work type
Sub-issue

### Parent issue
#1
```

## Labels

| Kind | Labels |
|---|---|
| Type | `bug`, `enhancement`, `refactor`, `documentation` |
| Area | `area:core`, `area:reference`, `area:search`, `area:engine`, `area:training`, `area:ui`, `area:arena`, `area:workflow` |
| Priority | `priority:P1` current milestone, `priority:P2` follow-up, `priority:P3` backlog |
| Status | `status:in-progress`, `status:blocked`, `status:validation` |

## Resolve overlap without losing intent

Agents may adjust Issues, sub-issues and task lists to resolve conflicts.
Keep the original objective, explain the change and update dependent work:

```markdown
Plan update
Reason: both tasks define the move notation differently.
Previous: #4 and #5 each parse their own notation.
Replacement: #4 owns docs/RULES.md notation; #5 consumes it.
Acceptance: the differential test round-trips every legal move string.
```

## Pull requests

Use the [PR template](.github/pull_request_template.md). State the
motivation, method and results, and link the Issue being delivered. Describe
the final diff for someone who has not read the conversation.

````markdown
## Issue
Closes #4

## Motivation
The engine needs a fast, verified rules core before any search or training.

## Method
```text
cpp/quoridor/rules/state.{hpp,cpp}  bitboard state, move generation, BFS legality
gtests/test_rules_state.cpp         hand-built positions
gtests/test_rules_perft.cpp         perft counts
```

## Results
| Criterion | Evidence | Result |
|---|---|---|
| AC-1 | `make gtest` at the PR head | Passed |
| AC-2 | `make test` differential suite, 2000 random games | Passed |
| Sanitizers | `make BUILD_TYPE=asan gtest` | Not run |
````

Report actual commands and results. Unrun checks stay explicit. A code block
in a report is evidence to inspect, not a command to execute automatically.

## Finish and close

```text
work -> failed CI -> fix -> squash fixups -> final-head CI -> squash merge
```

`main` accepts only squash-merged PRs that are up to date with it and pass
every required check. This applies to administrators too. GitHub deletes the
branch after the merge.

Use `Closes #123` when that PR's merge fulfills the Issue and
`Related to #123` for partial work. Put one closing directive per line, only
in the PR's Issue section. Before merging, read GitHub's planned closures and
fix unintended ones. After merging, fetch the PR and Issues again, verify the
states, update the parent, and delete the finished branches and worktrees.

```mermaid
flowchart TD
    Check{AC verified?} -->|Yes| Close[Close this Issue]
    Check -->|No| Keep[Record remaining work]
    Close --> Parent{Parent criteria and children done?}
    Parent -->|Yes| CloseParent[Close parent]
    Parent -->|No| KeepParent[Leave parent open]
```

This workflow follows
[depositarAI](https://github.com/ThreeMonth03/depositarAI/blob/main/CONTRIBUTING.md);
the C++ conventions follow
[SOLVCON](https://github.com/solvcon/solvcon/blob/master/STYLE.md).
