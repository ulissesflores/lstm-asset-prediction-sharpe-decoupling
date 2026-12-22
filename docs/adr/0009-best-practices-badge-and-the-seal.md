<!--
SPDX-License-Identifier: CC-BY-4.0
SPDX-FileCopyrightText: 2026 Carlos Ulisses Flores (Codex Hash Ltda.)
-->

# 9. The Best Practices badge changes the seal, not the published version

- Status: accepted
- Date: 2026-12-22

## Context

The project is registered with the OpenSSF Best Practices service (https://www.bestpractices.dev/projects/18547),
whose badge belongs in the README. The README and `.bestpractices.json` are distributed files, so both are inside the
seal (ADR 0004), and adding the badge line to the five README files changes the chain hash. Version 1.0.0 is published,
with its own DOI and a signed `SHA256SUMS.txt`; the article does not print the chain hash.

## Decision

1. The badge line is added to the five README files and `.bestpractices.json` is completed so that it answers every
   criterion that can be answered from the repository, in one change on `main`.
2. The seal is rebuilt in that same change (`python make_provenance.py --build`) and `--verify` passes.
3. Tag `v1.0.0`, its attached `SHA256SUMS.txt` and the Zenodo record are not touched: they keep the chain hash of the
   published version. The hash that identifies the current `main` is the one in `output/hash-chain.md`.

## Alternatives considered

- Leave the badge out so that the seal stays equal to 1.0.0: rejected; the registration is public and a repository
  that links to nothing from its README hides its own audit trail.
- Move the README out of the seal: rejected; ADR 0004 keeps every distributed file inside it, and an exception would
  weaken what the seal promises.

## Consequences

`main` carries a newer seal than tag `v1.0.0`. A reader who checks out the tag verifies the tag's own seal; a reader of
`main` verifies the new one. A change to the frozen results or to the text of the article would still be a new version.
