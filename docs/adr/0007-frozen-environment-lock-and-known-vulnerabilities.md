# ADR 0007: The frozen environment lock is a record, and it carries known vulnerabilities

- Status: accepted; superseded in part by ADR 0010 (version 1.0.1): the five vulnerable pins of the lock were raised
- Date: 2026-12-22

## Context

`requirements.lock` is the reconstructed inventory of the environment that produced the frozen results
(the environment was deleted before a freeze was saved; the header of the file says how the list was rebuilt)
(Track 2: TensorFlow, Keras and their dependencies). Auditing it against the public advisory
databases on 2026-12-22 (`pip-audit --no-deps --disable-pip`) reports 50 known vulnerabilities in
five packages (pillow, urllib3, certifi, werkzeug, setuptools). The CI requirements
(`.github/requirements/`) are separate files: the lint set audits clean; the Track 1 set reports one
vulnerability in pillow 13.0.0 (CVE-2026-137940) for which the advisory names 13.1.0 as the patched version; on 2026-12-22 PyPI still offers 13.0.0 as the latest release, so the pin cannot move yet.

## Decision

The lock is not edited: it describes the run that produced the results, and a patched version would
describe a run that did not happen. It is not what CI installs and not what a reader of Track 1
needs; the README and `REPRODUCIBILITY.md` say that Track 2 uses it and that its result can differ
in the last digits on other hardware. The CI requirements are kept on the newest releases the
resolver offers, with hashes; the pillow entry moves as soon as a fixed version exists, by recompiling the file. Nothing in the package opens a network service, parses an
untrusted image or runs untrusted input through the vulnerable packages: the code reads the frozen
files of the package and, in Track 2, the price files the reader downloads.

## Alternatives considered

- Bump the vulnerable packages in the lock: rejected; the lock would no longer be the environment
  of the frozen run, and Track 2 would be a different experiment.
- Drop the lock: rejected; without it the reader has no record of the versions that produced the
  numbers.
- Hide the finding: rejected; the scanner result is public and the reason is stated here.

## Consequences

An automated security score will list these findings against `requirements.lock`. They are known,
dated and explained here; they are a property of the frozen run, not of the code the package
ships, and they do not affect Track 1.
