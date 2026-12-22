# ADR 0004: What the seal covers, and why the README does not print it

- Status: accepted
- Date: 2026-12-22

## Context

The seal covers every distributed file except itself, caches, the scratch directory of Track 2,
the paper and an explicit list of provider price files (`EXCLUDED_FILES` in `make_provenance.py`). The README is a distributed file, so it
cannot contain the chain hash of a seal that includes it. The demonstration recordings of the
README show the seal verifying and therefore display the chain hash.

## Decision

The README states how to verify and where the hash is (`output/hash-chain.md`), without printing
it. The recordings in `assets/demo/` are outside the seal and are recorded after the final seal.
The artwork in `assets/brand/` is inside the seal: it is drawn by code from the frozen tables,
with text as outlines and a fixed salt, so it does not depend on installed fonts.

## Alternatives considered

- Print the hash in the README and seal after: rejected, because any edit of the README would then
  invalidate the printed value.
- Put the recordings inside the seal: rejected, because they would have to be re-recorded with
  every seal, and the seal would depend on them.

## Consequences

The hash that identifies a version is read from `output/hash-chain.md` or from the release notes,
never from the README.
