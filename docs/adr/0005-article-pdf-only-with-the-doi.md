# ADR 0005: The article PDF enters the repository only with the DOI

- Status: accepted
- Date: 2026-12-22

## Context

A Zenodo deposit is permanent, and the article should cite the package's identifier, which this project
obtains from the release (Zenodo can also reserve a DOI for a manual deposit; the project
deposits through the GitHub release, which does not).

## Decision

`docs/paper/` and every PDF and DOCX under `docs/` are ignored by git, and the tests do not read
them. The README cites the article by title and says it is not distributed in this version. The
article exists in Portuguese with an English abstract; no README links an edition that does not
exist.

## Alternatives considered

- Publish the PDF now and replace it with the DOI version later: rejected, because the deposit
  that carries the first copy is permanent and cannot be replaced.
- Put a draft PDF in the repository and a note that it is provisional: rejected, because a copy
  without the identifier is the one that circulates.

## Consequences

The PDF and DOCX enter in the version that carries the DOI, together with the edition in each
language that exists by then; the tests that read the article, if any, skip when it is absent.
At that release, remove `docs/**/*.pdf`, `docs/**/*.docx` and `docs/paper/` from `.gitignore`, replace
`test_no_article_pdf_or_docx_before_the_doi` by a test that the PDF exists and its SHA-256 is in the seal, and
update the status line in the five READMEs.

## Outcome

The DOIs now exist. The PDF and DOCX of the Portuguese edition are in `docs/paper/` and carry the DOI of the article's own record
(10.5281/zenodo.25532922); the package cites its concept DOI (10.5281/zenodo.25532860). `docs/paper/` is no longer ignored, and the
hygiene test now checks that article files live only under `docs/paper/`.
