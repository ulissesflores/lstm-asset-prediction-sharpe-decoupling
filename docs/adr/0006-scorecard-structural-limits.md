# ADR 0006: OpenSSF Scorecard items that a single-author repository cannot raise honestly

- Status: accepted
- Date: 2026-12-22

## Context

Scorecard rewards practices that need more than one person or more than 90 days of history.

## Decision

Do everything that is under the repository's control in its files: actions pinned by full commit
SHA, `pip install --require-hashes`, read-only token by default, CodeQL by workflow,
Dependabot, `SECURITY.md` with a private reporting link and a timeline, signed commits, no
`pull_request_target`, no executables. On the hosting side, a branch ruleset without bypass is applied as
soon as the `main` branch exists (a ruleset in place earlier would refuse the branch's creation).
Accept, without workarounds, the items that are structural: Code-Review and Contributors (one
maintainer), Maintained (new repository), Fuzzing (not detected for property tests in Python) and
Branch-Protection above the tier that needs a second reviewer.

## Alternatives considered

- A second account or bot to approve pull requests: rejected, because it would simulate a review
  that did not happen.
- Leave the repository without a ruleset to avoid friction for a single author: rejected, because
  it removes a protection that does not depend on a second person.
- Skip Scorecard: rejected, because its findings are useful even where the score is capped.

## Consequences

The score reports what the practices earn: there is one maintainer, one account and no
approval workflow, and none is simulated.
