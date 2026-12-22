## What changes, and why

<!-- Two or three lines. Link the issue if there is one. -->

## Checks

- [ ] `python -I make_provenance.py --verify`
- [ ] `python -I run_all.py`
- [ ] `ruff format --check . && ruff check .`
- [ ] I did not edit a frozen file (`part2/`, `scripts/pipeline.py`, the frozen `output/` tables), or this is a new version
- [ ] A number, a claim or a behaviour changed: the test that locks it changed too
- [ ] No secret, token, personal path or e-mail address in the diff

By contributing you agree that your contribution is licensed under the terms in `LICENSE` and `NOTICE`.
