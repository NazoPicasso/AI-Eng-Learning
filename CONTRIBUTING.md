# Contributing

Thanks for helping. Corrections and clearer explanations are the most useful contributions.

## Quick rules

- Every command in a lesson must run from the repository root.
- Every lesson with code needs tests in `tests/`.
- **Test files need unique names** across the repo, because pytest imports them by name. Use the pattern `test_pNN_lMM_topic.py`, for example `test_p00_l01_stats.py`.
- Paste real output into the Evidence section. Never invent it.
- Write in your own words. Link to sources, do not copy from them.

## Before you open a pull request

```bash
pip install -r requirements.txt
pytest docs -q
pip install -r requirements-docs.txt
mkdocs build --strict
```

## Adding a lesson

1. Copy `LESSON_TEMPLATE.md` into `docs/phases/<phase>/<NN-slug>/index.md`.
2. Add `code/` and `tests/` folders.
3. Update the places that list lessons (edit by hand):
   - `docs/phases/<phase>/index.md`: link the lesson and change its status to Written
   - `docs/index.md`: same change in the curriculum table, and the "N of 48 written" count
   - `README.md`: same change in the curriculum table, and the lessons-written badge
   - `mkdocs.yml`: add the lesson under its phase in `nav`. Quote titles that contain a colon.
   - `ROADMAP.md`: update the Written column for the phase
4. Add a row to `LEARNING.md`.
5. Run `pytest docs -q` and `mkdocs build --strict` before you push.
