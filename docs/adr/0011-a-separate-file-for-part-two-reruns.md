# ADR 0011: Part II re-runs install a separate, patched requirements file; the seal is new

- Status: accepted
- Date: 2026-12-23

## Context

`part2/parte-ii/requirements-parte-ii.txt` is part of the hashed and timestamped record of Part II, so it cannot be edited.
Five of its pins (pillow, certifi, urllib3, werkzeug, setuptools) have public advisories, and `part2/README.md` told the
reader to install it. A blind reading of the README also found claims wider than the artifacts: a command without its
argument, Track 2 without the data it needs, historical bounds rounded inwards, a definition of ρ without its sample.

## Decision

- `part2/requirements-rerun.txt` holds the same pins with those five raised, as `requirements.lock` already does
  (ADR 0010). The documents point a new run to it and keep the old file as the record of the original run.
- The README statements are narrowed in the five languages, and the correction to page 36 of the article moves to a
  short note at the end.
- The package seal is regenerated, because the README, the documents and the new file are inside it. No result, table,
  figure, Part II record or article file changes.

## Consequences

The forecasts were not re-run with the patched versions; the file says so. The seal recorded for v1.0.0 stays in that tag.
