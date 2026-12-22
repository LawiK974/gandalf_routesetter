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

## Done (this session, on tb2-support)
- `commons.in_start_zone(hold, version)`: board-aware start-zone check (moonboard rows 1-6, tb2 rows 7-17). Replaced the hardcoded moonboard `<=6`/`<6` thresholds in `frontend/app.py` (get_beta, predict_grade) and `moonboard/beta.py`. Test `test_in_start_zone_matches_board_config`.
- `setter.DOIGTS_CM = 11`: reach formula made explicit (`span - 2*DOIGTS_CM`), replaces the magic `22`. Board-independent; tb2 lattice (dx≈11.08, dy≈10.45) confirmed correct by user.
- Foothold generation `setter.get_feet(boulder, version)` → flat list of foot-only holds:
  - moonboard → `[]` (kickboard, no-op).
  - tb2 start feet: random 1-2 (`random.choice([1,2])`), foot zone (rows 1-6), column within ±3 of the start hand.
  - tb2 mid feet: for each hand hold after the start, `random.choice` among foot-only holds below it within `MID_FOOT_REACH = 40 cm`.
  - `/generate` returns `feet` (flat list, no start/mid split); error case returns `feet: []`. Tests `test_get_feet_moonboard_is_noop`, `test_get_feet_tb2_start_and_mid`. **77 tests pass.**
- `dataset/tb2.csv` filled with ~124 real holds (user, item 2).

## Environment / how to run
- Python: use `.venv/bin/python` (system python3.15 lacks scipy).
- Server: `.venv/bin/python -m flask --app frontend/app.py run --host 127.0.0.1 --port 5001 --debug` (was running on 5001).
- Tests: `.venv/bin/python -m pytest`.
- Prefix shell commands with `rtk`. Chat in French, code/comments in English.

## Hard constraints
- **Do NOT push until the user validates in the browser.**
- Fork rules: `main` stays synced with upstream (no upstream configured here); `dev` = personal; other branches = MR/WIP. This work lives on `tb2-support`.
- `frontend/static/12x12tb2spray.png` (original AVIF, misnamed .png) is now tracked and pushed (source asset; the app renders `tb2.png`).

## Rest of the plan (to do)
1. **tb2 hold dataset** (`dataset/tb2.csv`, in progress — user):
   - ~124 holds filled. Remaining: verify positions/types; ensure foot-only holds are tagged so feet generation has enough coverage (start zone + mid-wall); mark `can_match` for start pairs only if two-hand starts are ever wanted.
2. **Frontend — draw generated feet**: `/generate` now returns a flat `feet` list. Render them as available footholds (orange), distinct from the foot-zone shading. No start/mid split needed — just "available feet".
3. **Grader / similar-boulders for tb2** (beta explicitly OUT of scope per user):
   - Train a grade model + wire `feet` into grader/similar when tb2 is supported. Currently graceful errors + hidden UI cards (no data/model).
4. **P6 dead code in `setter.py`** (decision pending):
   - `previous = previous if start and ... else hold` is dead (recursion passes `hold`, never `previous`); `can_match`/`start` effectively unused → single-hand start only. Decide: remove (Option A) or implement two-hand start pairs (Option B, needs start-pair data).
   - `INSERT_DISTANCE = 20` defined but unused → remove, or use as min spacing between consecutive hand holds.
5. **Grid alignment** (optional): generated holds follow the 33×35 lattice; real spray holds are staggered. Pixel-perfect overlay would need per-row offsets / a hold-position map.
6. **Merge / push**: after browser validation + review, merge `tb2-support` and push (currently blocked — do NOT push until user validates in browser).

## Confirmed vs open
- **Confirmed**: foot color = orange; foot zone = rows 1-6; starting hands = rows 7-17; tb2 lattice (33×35, dx≈11.08/dy≈10.45) correct; beta support OUT of scope for tb2; feet shown as a flat "available feet" list (no start/mid split).
- **Open**: `MID_FOOT_REACH` value (currently 40 cm); P6 dead-code decision (remove vs two-hand start); whether to draw the generated feet in the frontend now.