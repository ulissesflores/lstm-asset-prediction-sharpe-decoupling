# ADR 0005: The article PDF enters the repository only with the DOI

- Status: accepted
- Date: 2026-12-22

## Context

A Zenodo deposit is permanent, and the article should cite the package's identifier, which exists
only after the first release.

## Decision

`docs/paper/` and every PDF and DOCX under `docs/` are ignored by git, and the tests do not read
them. The README cites the article by title and says it is not distributed in this version. The
article exists in Portuguese with an English abstract; no README links an edition that does not
exist.

## Consequences

The PDF and DOCX enter in the version that carries the DOI, together with the edition in each
language that exists by then; the tests that read the article, if any, skip when it is absent.
