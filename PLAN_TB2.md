# Plan — Tension Board 2 (TB2) support

Handoff plan to resume TB2 work in a new conversation.
- Branch: `tb2-support` (commits `5170fd2`, `42bdbe8`).
- **Do NOT push to remote until the user has seen the result in their browser.**

## Goal
Add the "Tension Board 2" 12×12 ft spray-wall layout as a new board (`tb2`).
Block generation must work. No grader training data yet.

## Board facts
- Version id `tb2`, route `/tb2`, image `frontend/static/tb2.png`.
- Grid: **33 columns × 35 rows**, cell-centered lattice.
- Panel 12 ft = 365.76 cm → dx = 365.76/33 ≈ **11.08 cm**, dy = 365.76/35 ≈ **10.45 cm**.
- Column names: A–Z (col 0–25), then AA–AG (col 26–32). Must match between Python and JS.
- Unlike the moonboard, not all grid cells necessarily contain a hold.
- Foot-only zone: rows 1–6 (below the 7th line), drawn orange `#FFA500`.
- Starting hands: rows 7–17 (`start_rows=(6,17)`), replacing the moonboard rows 1–6. **User-confirmed.**

## Done (commits 5170fd2 + 42bdbe8 on tb2-support)
- `moonboard/commons.py`: per-board `BOARDS` config (rows/cols/dx/dy + foot_rows/start_rows), version-aware distance/hold-name helpers, multi-letter column encode/decode.
- `moonboard/setter.py`: version-aware board/SIZE, configurable start-hold zone.
- `frontend/app.py`: `/tb2` route, `BOARD_OFFSETS`, graceful beta/grade guards for versions without dataset, passes foot_rows/start rows to template.
- `frontend/templates/base.html`: TB2 nav link; title "Gandalf Board Routesetter".
- `frontend/templates/index.html`: dynamic COLS/ROWS, multi-letter name parsing, per-board grid offsets, foot-only orange zone, start-hold detection.
- `dataset/tb2.csv`: header-only placeholder (`X,Y,hold,type,texture,orientation,can_match`).
- `frontend/static/tb2.png`: real PNG converted from the user's AVIF, cropped to the wall square.
- Tests: tb2 generation, AA5 round-trip, distances, /tb2 render, tb2 start-zone lock. **68 tests pass**.

## Environment / how to run
- Python: use `.venv/bin/python` (system python3.15 lacks scipy).
- Server: `.venv/bin/python -m flask --app frontend/app.py run --host 127.0.0.1 --port 5001 --debug` (was running on 5001).
- Tests: `.venv/bin/python -m pytest`.
- Prefix shell commands with `rtk`. Chat in French, code/comments in English.

## Hard constraints
- **Do NOT push until the user validates in the browser.**
- Fork rules: `main` stays synced with upstream (no upstream configured here); `dev` = personal; other branches = MR/WIP. This work lives on `tb2-support`.
- `frontend/static/12x12tb2spray.png` (original AVIF, misnamed .png) is intentionally left untracked.

## Rest of the plan (to do)
1. **Confirm assumptions — DONE (user-confirmed)**: foot color = orange `#FFA500`; foot zone = rows 1–6; starting hands = rows 7–17 (`start_rows=(6,17)`). Applied in commit `42bdbe8` + test `test_tb2_start_holds_in_confirmed_zone`.
2. **Hold dataset for tb2** (`dataset/tb2.csv`):
   - Fill with real hold positions/types from the spray layout (`X,Y,hold,type,texture,orientation,can_match`).
   - Needs extracting hold positions from `tb2.png` (staggered spray pattern) — an annotation task.
   - Once filled, the existing membership filter in the setter auto-respects empty cells.
3. **Grader / beta / similar-boulders for tb2**:
   - Currently graceful errors + hidden UI cards (no data/model).
   - Needs training data (item 2) + a trained grade model + beta/similar data.
4. **Foot-only color refinement**:
   - Currently the foot zone is a zone (all cells rows 1–6 orange). Once hold data exists, color only actual footholds.
5. **Grid alignment**:
   - Generated holds follow a clean 33×35 lattice; real spray holds are staggered. The overlay is a visual guide, not pixel-perfect. If pixel-perfect alignment is wanted, add per-row offsets or a hold-position map.
6. **More tests** as features grow.
7. **Merge / push**: after browser validation + review, merge `tb2-support` and push (currently blocked).

## Confirmed vs open
- **Confirmed**: foot color = orange; foot zone = rows 1–6; starting hands = rows 7–17.
- **Open**: Will you provide tb2 hold data (CSV), or should hold positions be extracted from the image?