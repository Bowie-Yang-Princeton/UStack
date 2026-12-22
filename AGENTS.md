# AGENTS.md — handoff for AI agents working on UStack

Read this first. It tells you what UStack is, how it is put together, the rules you must keep,
what is done, what is not, and what the lab still has to supply. Last updated 2026-12-20 (a twisted region set on the LUT image unticks the graphene outlines in the EBL canvas's Layers card; 2026-12-16: planned graphene metal follows the real bottom gate; a deleted chip shape is traced again from the layer's image when its border was not kept; Auto trace on graphene takes its monolayer piece, the colour tracer puts pieces mostly outside the photo last; 2026-12-14: the board etch's strip under the top-gate lead ends where it leaves the graphene — after etch only the device region; LUT image before the flakes, graphene located on it; a drawn polygon closes on its first point; several flakes drawn one after the other; Delete removes the chosen shape in the drawing windows; a flake drawn then deleted in Stage 2 goes back to its traced border; section descriptions behind an ⓘ next to the title; 2026-12-10: graphene auto design: only the longest Hall bar (longer layouts with less misalignment margin replace the shorter ones), progress ≤ 100 %; etch borders in Flake layout, Structure before / after etch, its bar tidied; shapes with holes drawn without cut lines; stranded flakes moved onto the chip; bond-pad switch moves the chip data, auto design off-gate message, copyable text, auto design window wraps; graphene twisted region from the LUT image; Draw bottom gate without images; MATTG bond-pad preset; 2026-12-09: graphene top hBN covers the top gate and its lead's exit, not all the graphene; metal gates parallel; graphene layer counts and the
cut pieces of one monolayer found in the lab's labelled photos — folds / thicker graphite left out of the borders and of the
twisted region —, hBN reach round the twisted region learned; 2026-12-08: Flake layout › Auto design for
graphene with metal gates, checked against the lab's MATTG2.pptx flake layouts; 2026-12-07: graphene with metal gates and a
1D Hall bar learned from the lab's MATTG batch 2 drawings: bottom gate, board etch, top gate, Hall-bar etch, contacts generated;
router joints without slivers; 2026-11-30: top-gate cover requirement
ignorable, ignore section fixed; 2026-11-25: Choose template, thickness checked
against the layer's own material, colour model refitted with the lab's NA, ignored rules dropped; 2026-11-24: thickness from colour,
stray-flake materials, bond-pad lead check, rules ignored per auto-design session, fingers bent round bubbles; v0.5:
Stage 2 rebuilt as a workflow of EBL steps on a saved bond-pad preset, finger-array pattern (Hall bars,
contact-gate comb, gate contacts, electrodes) fitted to the twisted region, multi-magnification
alignment and flake location (`registration`), merged GDS export, measure tool; v0.4:
Flake images tab, new flake tracer tuned on the lab's WSe2 data, lab-design analysis, Configure
problems window, device rename/delete, Stage 2 image viewer; v0.3: bent S/D, Mak two-column electrodes, presets, New device dialog, UI items; v0.2: Configure + bug
fixes; v0.1 first version, built by Claude for Yanxing Li, Uri Lab, Princeton).

## 1. What UStack is

A PyQt6 desktop app for a 2D-materials transport lab. A researcher designs a van der Waals
heterostructure device and its e-beam lithography (EBL) patterns:

- **Stage 1 (before fabrication):** layer stack (material + function per layer, drag to reorder),
  templates (4 built-in group structures + lab-saved), 3D preview + structured spec, validation
  against lab rules, list of flakes to find, flake layout on OM images (wand border detection,
  editable polygons, image move/rotate/opacity).
- **Stage 2 (before each EBL step), v0.5:** a bond-pad preset (saved chip pattern) and a list of
  EBL steps — Hall bars (the lab's finger array), contact gate, electrodes to the bond pads (with the
  top / bottom gate electrodes, since 2026-11-19) — each with its own card: images at 5x–100x, alignment to the bond pads, flakes
  located in the images, Generate (editable shapes on the EBL canvas), Check, Export GDS; plus Merge
  & Export (chosen steps + bond pads in one GDS). Since 2026-11-23 a device shows only its own EBL steps
  (`ebl_steps.py`, from its template); the v0.1–v0.4 "Classic Hall bar" UI (`ui/stage2_panel.py`) was removed
  (its core `stage2.py` stays: `assign_tips`, tests).

Patterns: the parameterised Hall bar (classic step) and the finger array (`fingers.py`).

## 2. Non-negotiable rules (from the user)

1. **Never invent lab values** — process limits, materials, GDS layer numbers, approved defaults.
   A value not supplied is `null` with status `missing`; code that needs it calls
   `LabConfig.require(...)` → `MissingValues` → the UI asks the user → `config.apply_answers`
   stores it as `approved` with attribution. Do not add "sensible defaults".
2. **Never change the user's design to pass validation**: no material substitution, no dropping a
   requested gate, no shrinking/growing a specified dimension. Validators *report*; generators place
   (position/angle only) or fail with a message. `Requirement` objects record explicit requests and
   are re-checked.
3. **Ask for crucial missing parameters** — through `MissingItem`s, all at once where possible
   (`stage2.required_values`).
4. Config lives in `config/materials.csv`, `config/rules.json`, `config/layers.json`, and (v0.3)
   `config/presets.json` — Configure's design relations (status `program` until the lab edits them)
   and the microscope field of view.
5. UI style follows the AFM data viewer (UAnalysis).
6. **Error messages say what is actually wrong** (user, 2026-11-22), in plain words a researcher can act on: which flake /
   pattern, what it must do, the sizes involved, and what would fix it — not the search's internal condition (e.g. not
   "cannot cover the twisted region by 2 µm" but "the top gate is 6.7 µm wide and the twisted region 8.9 µm across: it
   cannot cover it even with no margin; a ~13 µm wide flake is needed"). Say a repeated failure once (the binding case),
   not once per retry. **Name every lab value behind it by its id** (`stack.alignment_shift_um`, `cg.hbn_margin_um`,
   `layer:electrodes`, or set `Issue.rule` / an issue dict's `"rule"`): that is what gives the message its "Rule ›" link.

Values in `config/` were **seeded from the user's attached documents** (Fab Manual by Sihong;
"Design – Autocad DRC.docx") with status `pending` and the exact quote as `source`, by the user's
choice. Values the user stated in the request are `approved`. Paper values used by templates are
`literature` (rules) or `suggested` (template fields), never `value`.

User decisions recorded on 2026-11-16:
- Seed config from the docs as *pending* (approve in the Rules dialog).
- Electrode width/spacing: **0.8 µm is the design target** (warning below it, rules
  `ebl.electrode_*_target_um`), the DRC doc's **0.5 / 0.4 µm are the hard minimum** (error,
  `ebl.contact_width_min_um`, `ebl.contact_spacing_min_um`).
- AI step: deterministic Python core; optional Claude assistant drafts stacks from plain English;
  Python validation is always the authority.
- **Configure** (v0.2, user request): the researcher picks layers (materials, functions, order); the
  program generates every empty dimension (Hall bar, flake sizes, thicknesses, gate geometry) so
  the spec validates. It only writes empty or `auto` values, derives each number from lab rules /
  lab design values by documented relations (`autoconfig.py` docstring), and asks once for what
  only the lab (rules, design thicknesses) or the researcher (layer counts, twists, gate voltages)
  can give. Generated values carry source `auto` and a `note` with their derivation.

User decisions recorded on 2026-11-16 (v0.3):
- **Mak layout** (stated by the user): Ti/Pt is pre-patterned on the chip as **two columns** of
  parallel fingers with a long thin gap between them; the BG graphite lands in the gap and never
  touches them; the WSe2 is wider than the bottom hBN and reaches past it onto the finger tips.
  Template order: substrate, PT, BG, BBN, WSe2 ×2, TBN, TG, CAP, CG, SG; `hall_bar.sd_style =
  "bent"`; W = the gap between the columns.
- **Bent source/drain** (user): when a back-gate strip runs the whole device length, the S/D turn
  90° near the ends, S to +y and D to −y (`HallBar.sd_style`: auto | straight | bent; auto bends
  only when Stage 2 finds the BG under the ends).
- Configure's relations live in `config/presets.json`, editable in **Edit preset dimensions** and
  Rules › *Configure presets*; the Rules dialog is read-only until **Edit** (bottom left).
- 100x images are **143.28 × 95.13 µm** (whole image; `presets.microscope.fov_100x_*`, approved);
  other objectives scale as 100 / magnification. µm/px = field width / image width in px (so a
  half-resolution LUT works). `defaults.microscope.um_per_px` in rules.json is no longer used.
- Lead router: the finger-array electrodes are routed since 2026-11-20 (`router.py`); the classic step keeps straight leads.

User decisions / data (v0.4, 2026-11-16):
- **Flake images** (revised 2026-11-17): a right-hand tab between Stack and Pattern (the panel);
  View shows the image in its own window; Trace flake… opens the tracing in its own window
  (`TraceDialog`), so panel, image and trace are three windows. Upload does not trace; **Trace all**
  traces every flake with an image, whole-flake mode, no click, keeping hand-made borders. The 3D
  stack of the real borders is the Structure tab's view (layer ticks / Only selected act on it).
  Flake layout stays for placing the flakes on each other. The Stack tab only links to it.
- **No rule on the relative thickness of hBN layers** (user, 2026-11-17): `xu.top_hbn_thickest`
  was removed from rules.json, the seed, validation and the templates. Do not add one back.
- When Configure ends invalid, a window stays open with every error and the values behind it,
  editable there (`validation.issue_parameters`), plus the values still needed.
- Devices: right-click → Rename (folder moves, paths rewritten) / Delete (confirm; removes the
  library folder only).
- The lab's WSe2 batch-1 data is in `WSe2 device training/` (not ours to change): "Layer OM Image"
  (one image per flake, stacks 1/3/4), dated OM folders, and `tWSe2-1_KLayout_session` (Stack 1/3/4
  GDS + .lys image placements). The user's GDS layer meanings for these files: 1 landing square,
  3 markers, 4 bond pads + fan-out, 5 pre-patterned fingers ("hall bars", two columns), 6 contact
  gate, 7 electrodes (`lab_designs.WSE2_BATCH1_LAYERS`; NOT entered in config/layers.json — ask
  before using them as the app's output layers). The structure is Xu TMD without the top
  encapsulating hBN.

User decisions (v0.5, 2026-11-17):
- **Finger array**: finger width 0.8 µm, "2.2 µm apart", 4 µm between the columns (user). "Apart"
  is implemented as the centre-to-centre **pitch** (the lab's drawings: pitch 2.2–2.3, edge spacing
  1.4–1.5) — reported to the user; flip `fingers.pitch_um` if they meant the edge gap. The number of
  pairs = what fits on the twisted region (`fingers.fit_finger_array`). A user-set column gap per
  device is a later feature. Other finger / comb / electrode numbers are presets measured from the
  lab's drawings (status *pending*, source = the design report) or program choices (status
  *program*) — the lab approves them in Rules › presets.
- **Stage 2 workflow**: pick an EBL step → its own drawing card; upload images up to this point
  (several magnifications, at least one of 5x/10x/20x); align to the bond pads; locate the flakes
  traced in Flake images; choose the image shown on the canvas; Generate draws the pattern on the
  canvas, editable; Export GDS per step; a global Merge & Export with the bond pads. Steps
  implemented: Hall bars, contact gate, electrodes to the bond pads (top / bottom gate merged into it, 2026-11-19).
- **Bond pads are a saved preset** (`bondpads.py`): built in = layers 1/3/4 of the tWSe2-1 session's
  Stack GDS (`tools/make_bondpad_preset.py`); the lab can save others (`library/bondpads/`).
- Output GDS layers for the new purposes (`prepattern_contacts`, `contact_gates`, `electrodes`,
  `bg_contacts`, `tg_contacts`) stay *missing* in config/layers.json until the user answers; the
  export asks, offering the tWSe2 batch 1 numbers (5/6/7) as a suggestion only.
- Measure tool (ruler) on the EBL canvas, Flake layout, the trace window and every image window;
  double-click clears it. Pointer tool: click-drag pans the view (not on a point handle).
- Border points (any editable outline, `canvas.PolygonItem`): click selects a point, Shift/Ctrl-click
  adds, dragging a selected point moves all selected; Delete/Backspace deletes them (≥ 3 points
  kept), Esc / a plain click on nothing deselects, Ctrl/⌘+A selects all. Tools `addpoint` (click on
  the border line, within 8 screen px, adds a point there — hold to drag it) and `select` (box
  selection, Shift adds). The trace window has both plus a trash button. A redraw after an edit
  keeps the selection (`Canvas._keep_sel`).
- Cursor readouts have a fixed width (`widgets.coord_label`): a label resizing with its text made
  the Flake layout canvas re-centre on every mouse move (the image "shook").
- Every list (incl. the Stack tab's layer list) uses `widgets.clickable_rows`: hover darkens a row, selection darker,
  pointing hand; `_row_style` covers QTreeView and QListView.
- List check boxes (`widgets.CheckDelegate`) are a thin grey square with a tick; the native indicator
  is switched off in `_row_style` (it drew a dark frame).
- (2026-11-17, user) **Any canvas**: a plain click away from every outline deselects it (`Canvas` pointer release
  → `set_active_polygon(None)`, `polygonSelected("")`); clicking a line selects it on every canvas (drag-moving it only
  where `drag_outlines`). The trackpad twist turns the view opposite to the gesture value (`view_angle − value`; user:
  the first sign was the wrong way). Slider: positive = counter-clockwise.
- (2026-11-17, user) **One traced border everywhere**: reshaping a flake's border in Flake images / Flake layout reshapes
  its Stage 2 outline at every step (`MainWindow._sync_outlines` keeps a cache of the borders and calls
  `EBLFlowPanel.design_outline_changed` → `ebl_flow.follow_design_edit`, through the old design → chip similarity;
  planned layers move their plan centre so they stay put); reshaping it on the EBL canvas / Draw outline window
  reshapes the border (`ebl_flow.design_from_chip_edit`, then the other steps). Only outlines that are the border moved
  vertex for vertex follow (`FOLLOW_HOW`, same point count); drawn / wand-traced chip outlines are shapes of their own.
  Moving / turning a border whole (`is_rigid_move`) never moves it on the chip.
- (2026-11-17, user) **Flake layout** shows the traced borders only (no images, no wand / image move / opacity): click a
  line to select (selects the layer), drag to move (its image moves with it, placed), points as in the trace window,
  the round rotate handle (since 2026-11-21, replacing the "Turn the selected border" slider; `_layout_edited` sees a rigid
  turn and turns the image with it, or keeps a session value without an image), the same view controls as the EBL canvas (`_view_rotation_row`).
- (2026-11-17, user) **Tabs**: Structure and Flake layout go with any side tab; only EBL design ↔ Stage 2 are coupled
  (Flake images moves the centre to Structure only from EBL design).
- (2026-11-17, user; replaces "ticked steps share one exposure") **Stage 2 cards**: every ticked step (`Flow.selected`)
  has its own card (`EBLFlowPanel._build_card`): its own images, alignment, flakes, twisted region (Hall bars),
  Generate / Check / Export GDS — steps no longer share state. The ^ at a card's top right folds it
  (`toggle_card`, session only). The card whose button was used last is "in use" (`current`, `_activate` binds its
  widgets — `CARD_ATTRS` — to the panel's attributes); the EBL canvas shows its flakes and edits them; every shown
  step's pattern is drawn editable. Clicking a step name opens its card (others stay) and scrolls to it. A step opened
  the first time inherits the flakes of the latest earlier step (process order). One GDS of several steps: Merge &
  Export (`ebl_flow.export_steps` still writes several steps for scripts).
- (2026-11-17, user) **Finger shape**: the fan keeps the presets' angle (pitch `far_pitch` at `fingers.length_um`) all the
  way out, so fingers fitted longer to the bottom hBN fan out wider (`FingerArray.far_u`); the last `far_width` µm of
  each finger is a stub along v joined by a convex hull, so the ends are square and those of a column lie on one line
  (a slanted cut left acute tips that failed the 0.5 µm width minimum).
- (2026-11-17, user) **Layers card** on the EBL canvas (layers button, top right of its toolbar,
  `MainWindow.show_canvas_layers` → `ebl_flow_panel.CanvasLayersCard`, a popup): ticks for bond pads / markers /
  landing square / image, each flake outline and the twisted region of the step in use, each step's pattern and the
  check marks; unticked keys go in `EBLFlowPanel.hidden` (session) and are not drawn (`canvas_layers`).
- (2026-11-17, user) **The stack decides what is on the chip at a step**: every layer below the step's own layer
  (`present_layers`) is done. A flake only planned (or projected) at an earlier step but present now is inherited as
  `EXPECTED_HOW` ("needs locating", earlier position shown dashed, Locate looks for it); `ebl_flow.flake_state` gives
  the list text.
- (2026-11-17, user report: WSe2 ×2 and the middle hBN not found at the contact-gate step of Device 2026-11-16)
  **Flakes dropped since the previous step are found in what changed** (`registration.change_map` /
  `locate_new_outline`): the previous step's aligned image and this step's are resampled in the chip frame (≥ 20x
  pair at the same objective, else the finest of each), the earlier one mapped onto the later by an affine Lab colour
  fit refitted on the best 60 % (exposure / white balance differ), ΔE opened + closed with a 1.2 µm disk
  (`CHANGE_THIN_UM`: the written fingers vanish), then the usual chamfer matcher on that map. Used first for
  `ebl_flow.new_layers(spec, key, previous_imaged_step)`; falls back to the photograph. On the lab device: WSe2 0.58 /
  0.62, middle hBN 0.56 (raw photo: 0.39 / 0.49 / 0.43, wrong places); the WSe2 land ≤ 0.4 µm from the user's plan
  (`tests/test_registration.py::test_lab_wse2_and_middle_hbn_found_since_the_hall_bars_step`, skipped without the
  device in `library/`). `located[uid]["method"]` records it.
- (2026-11-17) **Stale plans**: `ebl_flow.settle_plans` (run by `Flow.of`) turns plans on layers already on the chip at
  that step (left by the old shared state) into `EXPECTED_HOW`; `apply_plan` ignores them; `flake_state` reports
  "needs locating" for any "planned" layer that is present.
- (2026-11-17, user) **Rotate handle** (PowerPoint-like) in the trace window and the Draw outline window
  (`Canvas.rotate_handles`): a round handle 26 screen px above the selected outline's box (`RotateHandle`, ignores
  transformations, re-placed on zoom / pan / view rotation / edits); drag = turn about the area centroid, Shift = 15°
  steps; commits once on release (`polygonEdited`); `Canvas.rotate_active(deg)` for code. Canvas mouse events route a
  press on it before anything else.
- (2026-11-17, user) **Draw outline › Import border**: any flake's border traced in Flake images (this flake first; at
  its own size, centred where the outline is / the plan / the view) or this flake's chip outline at another step.
  `QDialog QPushButton { min-width: 76px }` in the house style sheet overrides code-set widths — set `min-width`
  with a style sheet on the button itself.
- (2026-11-17, user) **Twisted region = overlap of the device layers, kept up to date**: `ebl_flow.refresh_twisted` (run on
  every `EBLFlowPanel._store`, for every step) sets it to the overlap of all device-layer outlines whenever each has one
  (`TWISTED_AUTO`, or `PLAN_HOW` while planned); drawn / edited / cleared (`TWISTED_MANUAL`; Clear sets "cleared") are
  left alone until From located flakes or a plan.
- (2026-11-17, user) **No projection of layers not yet on the chip**: Locate projects (`project_flakes(..., uids=
  present_layers)`) only layers below the step's own layer; `settle_plans` drops old projections of layers above it.
- (2026-11-17, user) Pop-up canvases (Draw outline, trace window) use the EBL canvas's trackpad logic
  (`trackpad_gestures`) and have a back-to-0° button next to the zoom buttons.
- (2026-11-17, user) **Reopening shows the EBL canvas as saved**: Save stores `Flow.ui` = {current step, folded cards,
  hidden layers, canvas view (centre, px/µm, rotation: `Canvas.view_state`), tab}; `load_from_spec` restores them and the
  view is applied (`set_view_state`) on the first redraw with the canvas on screen; `open_device` and switching to EBL
  design redraw the canvas (before, nothing redrew it after opening).
- (2026-11-17, user) **Hall-bar card**: "From located flakes" removed. `ebl_flow.adopt_identified` (every `_store`): a layer
  planned at a step and found on the chip at a later one (located / edited / placed / drawn / traced) takes that border
  at the earlier step too (`IDENTIFIED_LATER`, plan dropped), and that step's twisted region follows the actual overlap.
- (2026-11-17, user; revised after the user's own fix on Device 2026-11-16) **Contact gate**: "touching the Hall bar"
  = touching an *ungated* (source / drain) finger. The bus lies behind the teeth (as in the lab's drawings and the user's
  edit) and crosses only gated fingers. Without a `source_drain` layer the outer finger(s) of each column at opposite
  ends stay ungated and each bus leads away from them (`CG_LAYOUTS`: top-left / bottom-right first, as the lab's Stack 1,
  then reversed). `fit_contact_gate` copes as the user did by hand: for 1, 2, … (`CG_MAX_SKIP` = 3) ungated fingers per
  column (same number in both), each layout, each lead from `cg.bus_extension_um` down to one electrode width — first
  untrimmed, then with the bus cut to the hBN (`_trim`: opened by half a finger width, teeth whole, one piece, ≥ the
  hard width minimum, the electrode landing end whole) — so the comb is `cg.hbn_margin_um` (preset, asked) inside the hBN
  under it (`ebl_flow.hbn_under`). On the user's device (1 µm margin) it reproduces their design: 2 + 2 ungated, top lead
  to +u, bottom to −u, bottom bus corner trimmed (their own drawing is 0.6 µm inside). `FlowStep.comb` records the
  layout; the Electrodes step lands on the contact gate as it is (`fingers.cg_terminals`, also when drawn).
- (2026-11-17, user) **Check reads the pattern as it is** (generated, edited on the canvas or drawn): contact-gate rules
  use `fingers.gated_fingers` (≥ half of a finger's tip zone covered) — off the ungated fingers, S/D at opposite ends,
  off the channel (10 nm rounding tolerance), on its hBN. Editing a shape clears the old findings ("edited — Check again").
- (2026-11-17, user) **Draw contact gate… / Draw fingers… / …** (`ui/shape_window.ShapeDialog`, a button in each step
  card): the step's pattern over an aligned image, the other steps' patterns for reference; polygon tool adds a shape,
  pointer moves / reshapes, rotate handle, Delete shape, Check (`EBLFlowPanel.add_shape / set_shape / delete_shape`).
- (2026-11-17, user) **Check opens a rule list** (`ui/check_window.PatternCheckDialog` ← `ebl_flow.rule_report`): rule,
  required, found, status (met / violated / below target / value missing / not checked); missing values are typed in
  and saved to config/ (`apply_answers`, incl. `preset:` keys); rows with a place centre the canvas. Contact-gate rule
  violations are also errors in `check`. Export runs the checks without the window (`_run_check`).
- (2026-11-17, user) **Process order** is the user's: `Flow.order` (saved), drag a row in the step list or the ↑/↓
  buttons (`move_step`); numbering, inheritance, merge list and "previous images" follow it.
- (2026-11-17, user) **Image on canvas** is its own card after EBL Steps: any step's image at any magnification
  (`Flow.canvas_image` = [step, objective]; None = the finest image of the step in use, `FlowStep.show_image`).
  Another step's image is keyed `step:<step>/<obj>` on the canvas (Manual alignment has its own window since 2026-11-20).
- (2026-11-17, user) **Finger length** = as long as possible: each column (top / bottom) runs until every finger is
  `fingers.bbn_margin_um` inside the located bottom hBN (`fingers.fit_finger_lengths`, coarse 1 µm walk + bisection to
  0.05 µm; `FingerParams.length_top/length_bottom`, saved with the array, kept by the later steps). The margin is a
  preset with no value (status missing): Generate asks for it (`preset:` MissingItem key → `config.set_preset`).
  Without a located bottom hBN the fixed `fingers.length_um` is used. Width, pitch, straight part, fan unchanged.
- (2026-11-17, user) **Angles can be typed**: `widgets.AngleControl` (slider + number box, wraps to ±180) for the view
  rotation (EBL, Flake layout), Turn selected border and the plan rows. **Editable numbers look editable**: table
  cells that can be edited are drawn as text boxes (`widgets.boxed_cells` / `BoxedCellDelegate`; presets, Rules in Edit
  mode). Preset dimensions opens editable (no Edit button; Save / Close asks to save). The Rules dialog keeps Edit.
- (2026-11-17, user) **Trackpad**: a twist turns the view only after 3° in one gesture (`TWIST_START_DEG`); from then
  until the fingers lift (+0.35 s of momentum) two-finger scrolling does not move the view (as on an iPhone).
- (2026-11-18, user) **Contact-gate bus as close to the WSe2 as allowed**: the bus (and its lead) keeps
  `cg.bus_tmd_gap_um` (preset, missing → asked on Generate) from the TMD (all device-layer outlines at the step,
  `ebl_flow.tmd_outlines`, grown with `geometry.grown_round` — `sized` corners reach too far); each column's teeth are as
  short as that allows (`fingers.tooth_to_keepout`, ≥ `fingers.min_overlap_um`), so the columns differ; `cg.tooth_length_um`
  only without a located TMD. Teeth follow the finger (`_tooth_local` = finger ∩ band) also where it fans; there the side
  meeting the bus at an acute angle gets a fill `TOOTH_FILLET_UM` below the bus (the tooth grows by it so the fill keeps
  the gap). `FlowStep.comb["tooth"]` records the lengths. `gated_fingers` now tests the first `min_overlap` µm of each
  finger. Check row "Contact-gate bus off the TMD" (comb − fingers − channel, opened 10 nm; warning when closer). On
  Device 2026-11-16 (gap 0.5, margin 0.5): teeth top 7.19 / bottom 5.83 µm, every rule met.
- (2026-11-18, user) **GDS export with the flake outlines**: a tick box in every step card and the merge card ("Include the
  traced flake outlines", one shared choice, `Flow.ui["export_flakes"]`); `ebl_flow.flake_shapes` = each layer's outline at
  the latest chosen step, purpose `flake:<uid>`; its GDS layer is asked once (`layer:flake:<uid>`, suggested 100 + stack place since 2026-11-18) and kept
  in config/layers.json; a flake layer shared with another purpose is refused (`_check_flake_layers`).
- (2026-11-18, user) **Stretch / scale handles** (PowerPoint-like) on the selected outline in every canvas (EBL, Flake
  layout, trace window, Draw outline, Draw contact gate…: `Canvas.scale_handles`): eight squares (`ScaleHandle`) 10 px outside
  the outline's box as seen on screen (a border point under one wins the click; the stretch counts from where the handle was grabbed, no jump); a side handle stretches across / up–down as seen (with a turned view, along the
  screen axes), a corner both; Shift on a corner keeps the proportions, Alt / Option scales about the middle; one commit on
  release (`polygonEdited`, so the border change follows everywhere); `Canvas.scale_active(sx, sy)` for code. Placed
  together with the rotate handle (`place_rotate_handle` → `place_scale_handles`).
- (2026-11-18, user answers) **Finger "2.2 µm apart" = centre-to-centre pitch** (as implemented). **100x field of view =
  143.28 µm** (measured in the microscope; keep it, not the ~140.6 µm of the lab's KLayout alignments). **Suggested output
  layers** (`ebl_flow.suggested_layer`, offered in the layer dialog — the user confirms, nothing is written by itself):
  fingers 5/0, contact gate 6/0, electrodes 7/0 (the lab's tWSe2 batch 1), back-gate and top-gate contacts 7/0 with the
  electrodes (the lab's drawings put the BG contacts on 7); a metal top gate = the first layer no purpose uses (program
  suggestion); a flake outline = `FLAKE_LAYER_BASE` (100) + its place in the stack, moved past layers in use (program
  suggestion; flakes asked together get different numbers).
- (2026-11-18, user) **Library panel**: Templates has only **Edit template** (primary, bottom left, in line with New device; right-click a template:
  Edit / New device from it / Delete for lab templates). Devices has **New device** and **Delete** (the selected device,
  after confirming) at its bottom; Save device (the title bar has it), Open and Describe… are gone from the panel.
  **Edit template** (revised 2026-11-19, user: not in the Structure / Stack tabs) opens its own window
  (`ui/template_editor.TemplateEditorDialog`): name, description, structure rules, contacts, S/D style, the layers (the Stack
  tab's `StackPanel` on the template's copy through `_TemplateHost`; no flake-image button), 3D preview + validation summary.
  The open device is never touched. Save overwrites the template (revised 2026-11-21, user; `templates.update_template`, id
  kept, no name asked): a lab template's own file; a built-in's edit is written to `library/templates/<built-in id>.json`,
  which takes the built-in's place in `list_templates` (`TemplateInfo.overrides`, list label "· edited") and in
  `load_template(id)`; the shipped file (tools/make_builtin_templates.py) is never changed; **Save template** saves and
  closes the window (`save_and_close`, user 2026-11-22); right-click › **Restore built-in…**
  deletes the edit. (New device › Edit Template never changes the template.) Closing with changes asks to save. **New device** has three tabs: from a template, from scratch, **from
  description** (`dialogs.DescribePage`, the assistant; `AssistantDialog` is kept, unused, for later — the user's wish).

- (2026-11-19, user) **Top / bottom gate steps removed; their electrodes are part of "Electrodes to the bond pads"** (TMD-like
  samples: the gates are graphite flakes, so a gate step was only a contact, evaporated with the other electrodes at the end).
  `ebl_flow.ELECTRODE_GROUPS`: Hall bar electrodes (`el_fingers`), Contact gate electrodes (`el_cg`), Top gate electrodes
  (`el_tg`), Bottom gate electrodes (`el_bg`); a group shows only when the stack has its layer (`electrode_groups`: functions
  hall_bar_contacts / contact_gate / top_gate / bottom_gate). Electrodes card › Pattern: one sub-card per group with its own
  Generate + Clear (`generate(..., group=g)`, the other groups and their pad leads kept; `FlowStep.group_notes`), Generate all
  (primary; gates first), then one Check and one Export GDS. Every group goes on the one GDS layer `electrodes` (`GDS_PURPOSE`,
  `gds_shapes` — export, Merge, width / spacing checks). A gate electrode (`gate_contact` since 2026-11-20, then routed): a `electrodes.bg_contact_um`
  square on the gate where no insulating flake above it (on the chip at the electrodes step, located) covers it, ≥
  `electrodes.gate_contact_clearance_um` from conducting flakes above it, the fingers, the comb, the twisted region and the
  other electrodes, as close as allowed to the nearest free pad tip, + a straight electrode to it; one per gate. Blocked only
  by other groups' leads → `BlockedByElectrodes`; the panel asks, then draws the gate first and those groups after it.
  Check rows: each group drawn; gate electrode on the exposed gate / off the other conductors / flakes above not located;
  "Other electrodes off the exposed <gate>" (an electrode over uncovered graphite shorts to it). Saved flows: the old gate
  steps' images / alignment / outlines move to the electrodes step when it has none (`Flow.from_json`); old one-purpose
  electrode shapes become `el_fingers`. A metal top gate is no longer drawn in the finger-array workflow (classic step only).
- (2026-11-19 / 20, user) **Flake layout and Structure follow Stage 2 for what is fabricated**: `ebl_flow.on_chip_outlines` =
  each flake on the chip at the latest step (process order) where it is below the step's own layer and its outline is the
  flake there (how not in `NOT_ON_CHIP_HOW`: planned / projected / expected); `layout_frame` = Flake-layout → chip map
  (rotation ± reflection, scale 1) from the lowest such flake whose chip outline is its traced border moved (it keeps its
  Flake-layout place; else centroid shift; else origin); `layout_view` = those flakes in the Flake-layout frame. Flake
  layout draws them dashed and locked (not editable, no turn slider, status says why); the flakes still to come stay
  movable there. `structure_footprints` (Structure tab, `build_scene(..., chip=)`): the fixed flakes, the others where Flake
  layout has them (so moving one there moves it in 3D), the patterned metal from Stage 2 (`PATTERN_LAYERS`: fingers,
  contact gate, electrodes; not generated = nothing drawn) mapped into that frame and clipped to the flakes' box +
  `STRUCTURE_WINDOW` (display only), centred on the twisted region. Title "· with Stage 2" (tooltip lists the fixed flakes).
  (2026-11-20, user) **The traced border takes the chip shape**: `ebl_flow.sync_layout_from_chip` (every
  `EBLFlowPanel._store` and on load, `_sync_layout`) overwrites `Layer.outline` of each fabricated flake with its chip
  outline in the Flake-layout frame (so Flake images, Flake layout and the 3D stack show the shape found on the chip); the
  image follows the rigid part (`_follow_image`) and its trace is marked how = "chip" (in `flake_images.HAND_MADE`: Trace
  all keeps it); the layers are marked synced (`MainWindow.outline_synced`) so the change is not carried back onto the
  chip. **Flake layout ↔ plan linked** (when a fabricated flake sets an unmirrored frame, `_plan_frame`): a flake not on the
  chip yet moved / turned in Flake layout → its plan at every step = its border through the frame (`plan_from_layout`, from
  `MainWindow._sync_outlines` on a rigid move → `EBLFlowPanel.layout_moved`; a new plan starts there too); a plan dragged
  on the EBL canvas → the border moves (`layout_from_plan`, from `set_outline`); the plan slider then shows / sets the
  flake's angle on the chip (frame turn + the border's turn, `plan_angle`) and turns the border (`MainWindow.turn_border`),
  the plan following. Without a frame (nothing on the chip, or mirrored) plans keep their own turn and position as before.
- (2026-11-20, user) **EBL canvas › Layers › "Not On The Chip Yet"**: a tick per flake above the step's own layer with no
  outline at the step (`ebl_flow.not_yet_on_chip`: its Flake-layout border through the frame), off by default
  (`EBLFlowPanel.shown_plans`, saved in `Flow.ui["shown_plans"]`, `layer_shown`); drawn dashed, not editable.
- (2026-11-20, user) **Flake layout follows the Flake images ticks** (the 3D stack's hidden set: `Stack3DView.set_hidden` now
  emits `hiddenChanged` → `refresh_layout_canvas`) and has **Show metal parts** (`MainWindow.layout_metal`): the Stage 2
  fingers / contact gate / electrodes in the Flake-layout frame (`ebl_flow.layout_patterns`, also used by the Structure tab),
  not editable, hidden with their layer's tick.
- (2026-11-20, user) **Contact-gate bus led to the middle hBN's far corners** (`fingers.extend_buses`, after `apply_trim`):
  from each bus's outer end a bus-wide straight lead, slightly turned, toward the hBN corner in direction (lead side, ±v
  outward) — top and bottom columns at opposite corners (on Device 2026-11-16: top → top-right, bottom → bottom-left) —
  ending as close to the edge as `cg.hbn_margin_um` allows; it keeps off the TMD keep-out (gap already in it), `ebl.contact_
  spacing_min_um` from the ungated fingers and the other comb, and near the bus end never nearer the gap than the bus's inner
  edge (a turned square end would poke out). Candidates = vertices of the allowed region (margin + half the lead width
  inside the hBN) by distance along the corner direction; the corner, else the farthest point toward it that is clear.
  `FlowStep.comb["reach"]`; the note says where each lead ends and warns when one lies under a located top hBN.
  (2026-11-20, user: width as large as possible, narrower only where needed; smooth, no neck) The lead is a straight line
  whose **width varies along it**: every part is as wide as the room there allows, at most `cg.bus_width_um`, never below
  `ebl.contact_width_min_um` (the hard minimum) — it keeps the bus width wherever that fits, narrows only through a tight
  stretch and widens again after it. Room = distance transform of the free area (allowed − blocked + own comb, raster
  `LEAD_RASTER_UM` 0.02, sampled every `LEAD_SAMPLE_UM` 0.05 along the line, narrowest within ±`LEAD_SMOOTH_UM`), width
  changes limited to `TAPER_MAX_HALF_ANGLE_DEG` (15°) per side both ways, the profile simplified to straight runs lowered
  under the room (`_straight_runs`, `profile_path`); it leaves the bus at the bus width (no neck). Targets = vertices of the
  allowed area shrunk by half the minimum / middle / bus width + a ±80° fan about the corner direction; each ray is taken as
  far as it fits, and also stopped where its end starts narrowing into a corner (a wide end). Choice: the farthest; among
  ends within max(0.25, bus width − hard minimum) µm of it, the widest narrowest part, then widest on average. Exact check
  (`_segment_ok`, with spacing to its own comb), retried with a 0.02–0.1 µm pad; the lead is clipped exactly to the allowed
  area. `comb["lead_width"]` = narrowest part, `comb["end_width"]`. Below the design target → Check's "below target"
  warning. On Device 2026-11-16 (margin 0.5, gap 0.5): top to (38.3, 18.7), 1.6 µm until the hBN's thin tip (0.5 there);
  bottom to (−21.6, −11.0), 1.6 µm except 1.32 between the WSe2's left tail and the hBN edge.
- (2026-11-20, user) **Layers card**: Show all / **Hide all** / **Only image** (`CanvasLayersCard._set`). The step cards no
  longer offer "Use the images of '<step>'" (each step loads its own images; `copy_images` removed).
- (2026-11-20, user) **Locate reuses earlier steps' flakes**: `ebl_flow.reuse_earlier_locations` (run first by Locate) gives
  each flake on the chip at the step the outline of the latest earlier step (process order) where it was on the chip and
  found (`located_here`: an outline whose how is not planned / projected / expected; record copied, `inherited` = that
  step) — a flake buried by later ones may no longer be visible. Locate then looks only for the flakes still without a
  location (e.g. top hBN and top gate at the electrodes step). Kept: flakes drawn / edited / placed / traced by hand at this
  step. **Clear** at a step marks the flake `{"relocate": True}`: the next Locate looks for it in this step's images.
- (2026-11-20, user) **Electrode router** (`ustack/router.py`, used by every electrode Generate): no electrode crosses another
  or a gate flake. `ebl_flow._route_electrodes`: each group's terminals (`_group_terminals`: a finger's fixed part from the
  landing point along the finger + one electrode width out along it; a contact-gate bus end; a gate contact from
  `gate_contact`, counted as the disk any turn of it fits in while routing, then turned along its wire) → pad leads by the
  order-preserving `stage2.assign_tips` → `route_nets`: A* on a 0.5 µm grid (`ROUTE_RES_UM`), 8 directions, net by net;
  **hard** = other nets' wires and fixed parts, fingers, combs (one obstacle per piece), bond-pad leads, landing squares,
  markers, the *uncovered* part of every conducting flake on the chip (a short), each grown by its clearance + half the
  width + ¾ cell; **soft** (×`SOFT_PENALTY` 60) = conducting flakes under an insulating one (leakage) and the device
  (twisted region + device layers). A net's own items: owned by it (its pad lead, its gate) or hard ones touching its fixed
  part. Path pulled taut (`_taut`, `_drop_corners`: no hard cell, no more soft length) → straight pieces at any angle, round
  joints (`router.wire`). Blocked nets are routed first on a retry (rip-up, 3×); still blocked → not drawn, reported.
  Spacing: `ebl.electrode_spacing_target_um`, else the hard minimum (noted); gate flakes: `ebl.contact_to_graphite_gate_min_um`.
  A conducting flake counts when below the electrodes in the stack **or found at the electrodes step** (a top gate above
  LEADS in the template is still there when its electrodes are written; also in `gate_surroundings`).
  **Landing square** (user): every routed electrode enters, straight along the lead, a square of `electrodes.pad_landing_um`
  (preset, *missing* → asked on Generate, hint with the preset's lead width / spacing) centred on the end of its bond-pad
  lead (`gds_io.lead_ends` / `BondPads.pad_ends`: mid of the end edge, direction into the lead; same order as `pad_tips`).
  Check rows: "Electrodes do not cross each other", "Other electrodes off the covered <gate>" (warning), "Electrodes land on
  their bond-pad leads". Routes record `soft_crossing_um`. On Device 2026-11-16: 23 electrodes in ~2 s, spacing met, no
  crossing; the contact-gate leads start on their combs over the covered bottom gate, so they cross it briefly (warning).
- (2026-11-20, user) **Manual alignment** (white button, replaces Pick pairs / Fit pairs; `ui/align_window.AlignDialog`): its own
  window with the bond-pad pattern and one image of the step (combo; opacity slider). The image's frame is an editable outline
  with the rotate / scale handles: every edit is refitted to a similarity (`fit_similarity` of the image corners → the edited
  frame) and is the step's alignment at once. **Auto scale** (bottom; on for an image not aligned yet, off for an aligned one)
  keeps µm/px = field of view / width (`fit_similarity(..., scale=)`: only the turn and the shift fitted, one pair enough).
  Pick pairs / Fit pairs / Clear pairs work inside the window (green = image point, red = pattern point). "Image mirrored"
  follows the card's tick. The panel's old canvas pair-picking code (`start_pairs`, `fit_pairs`, `_picked`) is unused.
- (2026-11-20, user) **Bubbles, cracks and stray flakes** (`ustack/debris.py`; Electrodes card, after Locate flakes: **Find
  bubbles, cracks, flakes** (primary), **Draw / edit…** (`ui/debris_window.DebrisDialog`), Clear). `find_in_image`: CIELab at ≥
  `WORK_UM` µm/px; known = metal (bond pads, markers, earlier steps' patterns; grown max(`KNOWN_GROW_UM`, 8 px) — the pads' glow
  at 5x) + the stack (every flake on the chip at the step, `ebl_flow.debris_inputs`); off the stack: ΔE from the substrate
  (main colour, quadratic illumination fit) > max(`MIN_DE`, `SIGMA_K`·σ); on the stack (away from its outlines' edges): ΔE from
  the local median (`LOCAL_UM`); pieces ≥ `MIN_AREA_UM2`; region = inside the bond-pad leads' ends (hull). Features per piece
  (area, elongation, solidity, contrast, lightness sign, texture, edge sharpness, on stack, mean width, **sides** = colour
  difference across a thin piece: a fold has the same flake on both sides, a layer edge does not). **Classifier** = k-NN (k 5)
  over labelled examples: built in = `ustack/data/debris_examples.json`, 180 candidates from the lab's Stack 1 / 3 images before
  the electrodes (20x, 100x; 2026-11-02; placed by the KLayout session), labelled by eye on contact sheets
  (`tools/debris_training.py sheets|build`, labels `tools/debris_labels.json`, report `docs/debris_training.md`: leave-one-out
  83 %, rules alone 55 %; cracks are the weak class, 11 examples) + the lab's corrections (`library/training/debris.json`,
  written by the window: deleting a found one = "none", changing a kind or drawing one = that kind, features via `describe`);
  `rule_kind` where nothing labelled is near. Kinds flake / particle / bubble / crack; "none" dropped. Several images:
  `merge` (the finest image decides inside its frame). Stored in `FlowStep.debris` [{kind, polygon, score, how auto|drawn|edited,
  image, features}]; Find again keeps the hand-made ones (`set_debris`). EBL canvas: dashed by kind, Layers › "Bubbles,
  cracks, stray flakes".
- (2026-11-20, user) **Router keeps off them**: `_route_obstacles` adds each one with `ebl.defect_clearance_um` (the lab rule,
  *missing* → asked on Generate when there are any): stray flakes / bubbles / cracks hard but relaxable, particles soft.
  A lead with no way round (A* target unreachable) is relaxed first only near its ends (`RELAX_NEAR_UM` 25, only the part of
  the obstacle there: `_part_near`), the relaxed set grows, then every lead, then anywhere — a relaxed obstacle costs
  `RELAX_WEIGHT` (4) × a soft one. Pads whose landing square lies on one cost `PAD_ON_DEBRIS_COST` in `assign_tips`
  (`tip_cost`). The gate contact keeps off them (`gate_surroundings` keep). Check row "Electrodes off bubbles, cracks and stray
  flakes" (on = violated, within the clearance = warning). Router speed-ups: flat-array A* with an octile heuristic, a flood-fill
  reachability test before each search, both sweep orders round the device (the better kept), `SOFT_PENALTY` 12, 2 rip-up
  retries, finger exits reserved `EXIT_STUB` (2.5) electrode widths. On Device 2026-11-16 (clearance 1 µm, landing 10 µm —
  test values in a scratch config): 123 found, 23 electrodes routed in ~25 s; two crossings left, reported: a fold on the hBN
  across the bottom finger exits and a dark patch on the stack classified as a flake.
- (2026-11-20, user) **Error circles are clickable** (`canvas.IssueMarker`, `Canvas.markerClicked`, keys `step|issue|place`):
  `EBLFlowPanel.issue_popup` → `ui/issue_popup.IssuePopup` (a small pop-up at the cursor: the message, the place, the rule
  behind it) with **Close**, **Change rule…** (the value behind it in a MissingValuesDialog, saved to config/ as the user's,
  then Check again; disabled when no lab value is behind the error) and **Accept** (`ebl_flow.accept_issue`: the place goes
  into `FlowStep.accepted`; `check` → `_apply_accepted` takes accepted places out of the errors — an error with none left
  becomes severity "accepted": no red circle, export not stopped; a place moved more than `ACCEPT_TOL_UM` is checked again).
  Issues carry `rule` (a MissingItem key): `check_pattern` width / spacing, and rule-report rows via `_row(rule_id=)` /
  `ROW_RULES` (text → key).
- (2026-11-20, user) **Layers are never features**: `debris.layer_veto` (before the classifier): a long piece on the stack whose
  two sides differ (`sides` ≥ `STEP_EDGE_SIDES` 0.6, elongation ≥ 2.5) is a step edge between layers; a piece with ≥ `HUG_MAX`
  (0.6) of its area within `EDGE_HUG_UM` (2.5) of a located outline is that layer seen past its outline; a piece off the stack
  ≥ `UNLOCATED_LAYER_UM2` (100 µm²) touching it is a layer not located. `EDGE_BAND_UM` 1.5 (≥ 3 px). Find warns about layers on
  the chip at the step that are not located (they look like stray flakes). Masks are filled polygon by polygon (OpenCV
  `fillPoly` with several leaves their overlap empty — that also hit `router._Grid.crop_mask`). The training tool's sheet
  index keeps each candidate's place; `build` matches labels by place.
- (2026-11-20, user) **Every step card** has the Bubbles, cracks and stray flakes section (`DEBRIS_HINTS`). **Later steps
  replace earlier ones**: `FlowStep.debris_looked` (set by Find / editing; Clear unsets it), `ebl_flow.debris_source` /
  `debris_at` = the step's own list once it has looked, else the latest earlier step's (process order) — used by the router,
  the gate contact, the checks, the canvas; editing an inherited list copies it into the step first. Saved flows: a list
  present = looked.
- (2026-11-20, user) **Hall bars and contact gate keep off bubbles and cracks** (`AVOID_KINDS`; `defect_pieces` / `defect_region`
  grown by `ebl.defect_clearance_um`, asked when there are any): the finger array is fitted on the twisted region minus them —
  all at once, else one at a time (largest first) while as many finger pairs fit as without them; each column ends before
  one (`fit_finger_lengths(avoid=)`) when that still leaves `land_from_tip` + a finger width. The contact gate:
  `fit_contact_gate(avoid=)` — no part of the comb may touch them (trimmed bus too: `apply_trim(avoid=)`; the device keep-out
  still sets the teeth length), all at once, else one at a time; the bus leads keep off them (`extend_buses` keepout + avoid).
  Notes say which could not be avoided; Check rows "Fingers / Contact gate off bubbles and cracks" (warning).
- (2026-11-20, user) **Several rows in every list**: `widgets.clickable_rows` sets ExtendedSelection (Shift-click = a range,
  Ctrl / ⌘-click = one more; `PickTree` keeps Shift = toggle); the issue list too (tick boxes since 2026-11-20, below). Acting on several: layer list Delete /
  Duplicate (`StackPanel.selected_uids`), Devices › Delete (one question for all), Stage 2 flake list › Clear
  (`EBLFlowPanel._selected_flakes`); single-row actions (Draw outline, Edit template, …) use the current row.
- (2026-11-20, user: obvious cracks on Device 2026-11-16's bottom hBN were missed — found as candidates, then called "not a
  feature" by the k-NN, whose few long examples were mostly layer edges) **`debris.is_crack_shape`**: a piece on the stack,
  elongation ≥ `CRACK_ELONG` (2.5), both sides alike (`sides` ≤ `CRACK_SIDES` 0.3), mean width ≤ `CRACK_MAX_WIDTH_UM` (3) is a
  crack whatever the examples say (`classify`, after the layer vetoes).
- (2026-11-20, user) **Fingers need not be the same length**: `FingerParams.lengths` {"top:i": µm} (saved with the array, kept by
  the later steps), `length_at` / `straight_at`; `FingerArray.finger(column, i, length=)` builds one finger (`fingers()` = all).
  `fit_finger_lengths` fits each finger on its own (walk + bisection, single-finger geometry) inside the bottom hBN by the
  margin and off `avoid`; returns {"top", "bottom" (longest of each column), "fingers"}. The Hall-bar step stops each finger
  before a bubble / crack when that leaves `land_from_tip` + a finger width (notes name the fingers, `_finger_names`). The fan
  angle per finger does not depend on its length, so fingers of different lengths never meet. `length_top` / `length_bottom`
  = the longest of each column (display, keep-out reach). This replaces "the far ends of a column on one line" (2026-11-17).
  On Device 2026-11-16: top 18.3–25.2 µm, bottom 23.3–38.2 µm (most fingers stop before the folds on the bottom hBN).
- (2026-11-20, user) **Step card buttons**: Generate · Draw … · Check in one row (electrodes: Generate all · Draw electrodes… ·
  Check), then "Include the traced flake outlines" and Export GDS… below. The Bubbles section's button is "Find".
- (2026-11-20, user) **Tick box on every list row** (`widgets.SelectBoxDelegate` + `_BoxClicks`, set by `clickable_rows(boxes=True)`):
  a box at the left of the first column shows whether the row is chosen; clicking it adds / removes that row (any set);
  Shift / Ctrl-click as before. Not on lists whose ticks mean something else (step list = steps in use, Flake images =
  visibility) nor on New device's template list (one to start from): `boxes=False`.
- (2026-11-20, user) **Drawing windows** (Draw outline, Draw fingers / contact gate / electrodes, Bubbles › Draw / edit):
  `Canvas.box_select_outlines` — a pointer drag on nothing draws a box; every editable outline wholly inside is chosen
  (`Canvas.multi`, drawn heavier; Shift adds; `outlinesSelected`); dragging one of them moves all (`_group_move`, each commits);
  Delete / Delete shape / the Kind box act on all. `Canvas.allow_twist = False` there (two-finger scroll / pinch still move /
  zoom; the back-to-0° button is gone). The EBL canvas keeps drag-to-pan and the twist.
- (2026-11-20, user) **Patterns found written at the next step**: contact-gate card › "Locate the fingers", electrodes card ›
  "Locate the contact gate" (`ebl_flow.LOCATABLE`), "Use as designed" undoes. `registration.locate_pattern`: oriented chamfer
  match of the pattern's outline on colour edges (`_colour_edges`: per pixel the CIELab channel that changes most — metal on
  hBN can have the hBN's grey level), ±`PATTERN_SEARCH_UM` 3 µm, ±`PATTERN_MAX_TURN_DEG` 1°, coarse grid then refined;
  ≥ `PATTERN_MIN_INLIERS` (0.45) of the outline on an edge; images coarser than `PATTERN_MAX_UM_PX` (0.25: 5x / 10x) refused;
  mirrored images handled. `locate_written` (finest image holding the whole pattern) → `FlowStep.found_patterns[source]` =
  {dx, dy, angle, cx, cy, inliers, image}. `pattern_offset(flow, key, source)` = the latest step ≤ key that found it;
  `pattern_shapes` / `_array_of(flow, key)` / `move_points` give the pattern as written; used by the contact gate (comb on the
  fingers as found), the electrodes (finger landing points, comb terminals), gate contacts, the router's obstacles, the bubble
  finder's known metal, Check (`others`) and the canvas (dashed). Lab data: Stack 1 / 3 before the electrodes, 20x / 100x:
  fingers and contact gate within 0.05–0.35 µm of the lab's GDS (the same offset for both in one image: mostly the image's own
  alignment error, which the card's note says); on Device 2026-11-16 nothing is found — its saved finger design is not the
  pattern that was written (straight parts agree, the fan does not).
- (2026-11-20, user) "Locate the fingers / contact gate" is blue (primary). **Use as designed** is a choice kept at the step:
  `found_patterns[src] = {"as_designed": True}`; `pattern_offset` stops there and returns None, so from that step on the
  pattern is where it was designed — the bubble finder masks it there (`debris_inputs` → `pattern_shapes`), the next patterns
  are placed on it — whatever an earlier step found (that step keeps its own). The card says which holds.
- (2026-11-20, user: "Use all suggestions" did nothing in the GDS export's dialog) `dialogs.MissingFields.use_all` fills GDS
  layer fields (both numbers) too, besides numbers and yes / no; it is the only "use all" button (Configure's window has none).
- (2026-11-20, user) **Export GDS… / Merge & Export ask where** (`ui/save_gds.SaveGdsDialog`, `ask_gds_path`): the device's folder
  (`library/devices/<device>/stage2/<step>` — the default) or another folder (Browse…; remembered in QSettings "gds_dir"), and
  the file name; `export_step(s)(..., file_name=)`.
- (2026-11-20, user) **One lead at most over a stray flake** (`router.Obstacle.exclusive`, set for `ebl_flow.CONDUCTING_DEBRIS`
  = flake, particle — bubbles and cracks do not conduct): once a routed lead touches one, it is hard for every other lead
  (`claimed` in `route_nets`; bounding-box prefilter); a lead with no other way is rerouted (rip-up) or reported unrouted,
  never shorted. Check row "No two electrodes over the same stray flake". A lead's own fixed wire (`Net.stub`) is an obstacle
  to its own route beyond `SELF_CLEAR_UM` (2) + its width from where the route starts (no doubling back beside its own stub —
  the notch the spacing check flags). On Device 2026-11-16 (fingers ending before the cracks) Generate all takes ~45 s: the
  router needs its relax rounds there.
- (2026-11-20, user) **Contact-gate electrodes overlap the bus**: preset `electrodes.cg_overlap_um` = 3.7 µm (*pending*; measured in
  the lab's tWSe2-1 GDS: layer 7 on layer 6, Stack 1 2.95 / 4.52 / 7.48, Stack 3 1.57 µm). The electrode's fixed part runs
  that far back from the bus lead's end (`fingers.back_along`: of the directions within 60° of straight back, the one that stays
  inside the comb longest — the lead's own axis, turned or not; shortened where it ends).
- (2026-11-20, user: the finger electrodes overlapped the fingers too far and the gold landed on the top hBN) **Finger
  electrodes overlap a bit, off the flakes above**: `ebl_flow.finger_landings` → `fg.finger_terminals(arr, land=)`: each
  starts at max(`land_from_tip`, finger length − `electrodes.finger_overlap_um`) (preset 10.9 µm, *pending*: the lab's
  layer-7-on-5 overlap, median 12.17 / 9.69 µm in Stack 1 / 3), then further out until its metal (`router.wire`, flat end)
  lies `electrodes.flake_clearance_um` (preset, *missing* → asked on Generate) outside every flake above the fingers' layer on
  the chip at the electrodes step (`flakes_over_fingers`: top / middle hBN, the device layers, a graphite top gate — that one by
  at least `ebl.contact_to_graphite_gate_min_um`; `finger_keepout`); walk 0.5 µm + bisection to 0.05. No clear stretch →
  the last electrode width of the finger, noted. Insulating flakes above the fingers are soft router obstacles. Check row
  "Hall-bar electrodes off <flakes>" (on = violated → error, within the clearance = warning) and "Flakes above the fingers
  located". On Device 2026-11-16 (clearance 1 µm, test value): gold on the top hBN 22.5 → 0 µm², overlaps 3.8–10.9 µm.
- (2026-11-21, user) **New device › Edit Template**: from a template, "Edit Template" (bottom left, only on that tab) is the
  next step in the same window (`NewDeviceDialog.steps`: choose → `edit_page`): the chosen template's layers, structure
  rules, contacts and S/D style in `ui/template_editor.TemplateEditor` (the widget Library › Edit template's dialog now
  wraps; `text_fields=False` here — the device has its own name) on a copy; Back keeps the edit while the same template
  stays chosen; Create device makes the device from the edited copy; "Save as lab template…" also saves it (the template
  file is never changed by this step).
- (2026-11-21, user) **Flake layout › Auto design…** (`ustack/autolayout.py`, window `ui/auto_design_window.AutoDesignDialog`,
  button under the Flake layout canvas): places the traced flakes (turn + shift only, never mirrored or resized) so the rules
  hold and the Stage 2 patterns fit. Finger-array stacks with the fingers written on an hBN under the device (Xu); others
  get a ValueError (Mak pre-patterned: not yet). Inputs: finger pairs wanted (default = Stage 2 Hall bars' count; without
  one, what the bond pads take), the flakes it may move (on-chip flakes locked), keep the twist (device layers only
  shifted), thorough (wider beams). Lab values asked at once (`required_values`: `stack.alignment_shift_um` — added to
  every margin / clearance —, `fingers.bbn_margin_um`, `cg.hbn_margin_um`, `cg.bus_tmd_gap_um`, `electrodes.flake_
  clearance_um`, …). **Stages** (each fixes what the next must hold): device layers (first one = reference; the overlap
  must hold the pairs, most compact first: `_pairs` raster estimate — region turned, eroded by a pair strip, longest run —
  plus how far the device layers reach out along the fingers = contact-gate teeth; 1 µm shift grid pruned by one overlap
  correlation, refined 0.25 µm / 2°, exact `fit_finger_array` + `_teeth_reach`) → bottom hBN (must: twisted region +
  straight finger parts by `bbn_margin`; want: fingers at preset length, the device layers) then the real Hall-bar
  generator (`ef.generate(..., run_check=False)` on a scratch flow) → bottom gate (must: the channel; a free contact square
  outside the hBN, bare graphite beyond 2× that strongly penalised) → top gate (must: twisted region; never over a finger /
  contact-gate electrode landing, the BG contact or another gate's exposed graphite; crossing fingers discouraged; room for
  its contact) → middle hBN (must: the contact-gate teeth (`_teeth_estimate`, 1–3 ungated per column) + twisted region
  (+ TMD by `xu.middle_hbn_edge_margin_um` when it applies) by `cg.hbn_margin_um`; off the finger landings; mildly off the
  top gate) then the real contact-gate generator, kept only if its electrodes land off the top gate and the top gate's
  contact stays clear → top-gate hBN (must: twisted region + wherever the top gate crosses a conductor; off every landing
  and contact) → cap / other flakes (cover the twisted region, off the contacts). **Search per flake** (`search_flake`):
  FFT correlation with the turned flake as kernel (must-hold covered by the flake shrunk by its margin, want / avoid area,
  never-cover, exposure) — 10° on 0.5 µm (tolerant: up to `COARSE_SLACK` 8 % may stick out), ±5° / 1° on 0.25 µm around
  diverse coarse picks (≥ 15° or 5 µm apart), exact KLayout check; must / never targets rasterised ¾ px wider (thin teeth).
  **Backtracking**: a stage with no result sends the search back one stage, which keeps 4× the alternatives (each stage
  once). Finalists: `validate_stage1`, `finger_landings` (blocked fingers), both gate contacts → up to 3 `Candidate`s;
  preview in the window (fingers, comb, contact places); Apply = `apply_candidate` (borders + images, placed) and one undo
  step (`MainWindow.layout_auto_applied`). Order matters: middle hBN before the top gate failed far more often (the comb's
  leads end at the middle hBN's corners, where the top gate must pass). On the lab's Device 2026-11-16 flakes scrambled 6
  ways (10 pairs; test values in a scratch config): all six valid, 12–51 s. `fingers.tmd_keepout` is memoized (copy returned).
- (2026-11-22, user; replaces the 2026-11-21 half-plane penalty, too slow and not guaranteed) **Gates stick out on opposite
  sides** (auto design): ≥ `GATE_MIN_APART_DEG` (120°) apart, ideally 180°, each long side along its way, the bottom gate's
  along the channel's long side (the finger array's axis). `_aligned`: the gate turned so its long side (`_long_axis_deg`,
  smallest enclosing rectangle) lies along a direction, slid from the centre that way as far as its rules allow (near end
  at the far edge of what it must hold, stepping back `ALIGN_STEP_UM`), with small offsets across (`ALIGN_OFFSETS_UM`), both
  ends tried. Bottom gate: along ±u (twisted region held first, else only the channel); the turn-and-shift search only when
  neither fits. Top gate: opposite where the bottom gate sticks out (`_stick_dir`: middle of its part beyond the twisted region
  + clearance), then ±30°, ±60° (`GATE_TURNS_DEG`); else the search, noted ("do not stick out on opposite sides") and
  ranked lower (`State.gate_angle`, `Candidate.gate_angle` / `axis`). The device stage now tries last the overlaps the top
  gate cannot cover by the misalignment at any turn (`_tg_can_cover`; with the twist set the overlap can come out wider).
  On the lab's Device 2026-11-16 flakes scrambled 6 ways (10 pairs; shift 2 µm in the scratch config): all six valid,
  gates 176–178° apart, bottom gate exactly along the channel, 19–33 s.
- (2026-11-21, user) **Abort** (auto design window, red, shown while running): the window is free at once (the worker's
  signals are cut, its result dropped); the run stops within a moment — `ustack/cancel.py` (per-thread check set by
  `auto_design`, `poll()` in the search loops, `fingers._fit_at_angle` and `fit_contact_gate`).
- (2026-11-21, user) **Flake layout › Export to image…**: the canvas as shown (`viewport().grab()`, Retina resolution) as a JPG
  (quality 95); where / name in `save_gds.ask_save_path` (the GDS window made general: device folder by default or another
  folder, remembered under "image_dir"). `MainWindow.save_layout_image(path)` for code.
- (2026-11-21, user) **Auto design's planned metal**: Apply (`al.apply_candidate`) also keeps the candidate's fingers, contact
  gate and gate-contact squares (Flake-layout frame) in `spec.stage2["auto_design"]` (`ef.auto_plan`, `AUTO_PLAN_PATTERNS`:
  hall_bar_contacts ← fingers, contact_gate ← comb, leads ← zones) and closes the window; one undo step undoes both.
  `ef.layout_patterns(..., sources=)` gives per pattern layer Stage 2's shapes where that step has generated them (they replace
  the plan; frame = the fabricated flakes', else `_pattern_frame` from any Stage 2 outline incl. plans), else the plan
  (source "plan"). Flake layout › Show metal parts (ticked on Apply) draws the plan dashed; the Structure tab draws it
  (`structure_footprints` no longer needs a flake on the chip when a plan exists; title "· with the auto design"); the auto
  design window, opened again, shows the applied layout's metal and its summary. The plan does not follow flakes moved later.
- (2026-11-22, user) **Device layers take their twist**: they start as they lie in their pictures and each is turned by
  its `twist_deg` (Stack tab; relative to the device layer below, counter-clockwise; empty = 0): layer k's border turn =
  base + Σ twists up to k (`ef.device_twist_targets`; a border's turn = `ef.border_turn` = its image's `angle_deg`, else
  `spec.stage2["layout_turns"]`, kept with the device — replaces the session-only `_layout_turns`). `ef.apply_device_twist`
  turns borders and images about their middles (`ef.turn_layer`); layers on the chip (Stage 2) are skipped. The main window
  runs it on every `spec_changed` (`_sync_twist`; a typed twist turns the border in Flake layout, Flake images and the
  Structure tab) and when a device is opened / made (status says what turned). Turning one device layer by hand (rotate
  handle, plan slider → `turn_border`) is the anchor: the others turn with it, the twist kept. The auto design starts from
  the pictures: the lowest device layer at its picture's angle when it may move (else where it is), the others by their
  twists (on a copy); the poses it returns include that turn (`al.auto_design`), so Apply puts the borders exactly there.
- (2026-11-22, user) **Reference angle** (Flake images › Selected flake, every image; `image["ref_angle_deg"]`, default 0, a
  circled ? (`widgets.help_button`, `style` icon "help") explains it): the lattice direction measured from the image's long
  side (counter-clockwise as shown; e.g. by AFM). `ef.lattice_turn` = border turn + reference angle (mirrored: 180 − ref).
  The twist now acts on lattices: `device_twist_targets` / `apply_device_twist` turn each device layer so its lattice lies
  at its twist to the device layer below; any other traced flake given a twist (`ef.twist_layer_uids`, e.g. an hBN for a
  graphene–hBN moiré) is turned to its twist from the nearest device layer in the stack, and the auto design keeps its
  turn (`Values.locked`, searched with `angles=[0]`, never `_aligned`). Typing the angle resyncs (`set_image_param` →
  `spec_changed`).
- (2026-11-22, user: "my earlier description is incorrect") **Every finger gets a contact-gate tooth, source / drain too**
  (`ebl_flow.GATE_SOURCE_DRAIN = True` → `leave_sd = False` in the generator and the auto design, `autolayout._leave_sd`):
  the bus spans the whole column, no finger is left ungated to make the comb fit (it is shortened / reversed / trimmed,
  else an error "…, every finger gated"); Check row "Every finger gated (source / drain too)" (lists the ones missing)
  replaces "Contact gate off the ungated fingers", "Gated fingers" and "Source and drain fingers left ungated". This
  supersedes the 2026-11-17 entries on ungated outer fingers (`CG_LAYOUTS` skips, `CG_MAX_SKIP`); the old behaviour is kept
  behind `GATE_SOURCE_DRAIN = False`.
- (2026-11-22, user: test on Device 2026-11-21) **Auto design fixes**: with no pair count asked, the bond pads' count is an
  upper limit — when no overlap holds it, the most the device layers hold is used (noted); an explicit count that does not
  fit says how many do. After the device stage, `_cover_problems` checks that the top gate can cover the twisted region and
  the middle hBN can hold it (+ the TMD by the Xu margin) by their margins + misalignment at some turn (`_can_hold`, a
  must-only search); overlaps failing it are tried last (`State.blockers`), and when all fail the run stops at once with the
  reason. `_aligned` slides in 2 µm steps, then 0.5 µm. Device 2026-11-21 (lab config: shift 2 µm, Xu margin 1 µm): with its
  90° twist no layout exists — the WSe2 halves' union (~27 × 32 µm) needs a middle hBN ~33 × 38 µm, it is 30.8 µm wide (stops
  in 24 s, said); with a 3° test twist: 10 pairs (the most these halves hold; the bond pads take 22), gates 169–177° apart,
  every finger gated, 61 s. Device 2026-11-16 ×6 scrambles: all valid, 16–56 s.
- (2026-11-22, user: a top hBN covered a contact-gate bus lead entirely) **Landings stay free** (auto design): the top hBN
  and cap flakes may never cover a finger electrode's minimal landing (`_landing_min`: the finger's last
  `MIN_LANDING_WIDTHS` (2) electrode widths + clearance + misalignment) nor a contact-gate lead's landing (`_cg_zones`); the
  full overlap (`_landing_zones`) is only preferred (the generator slides a finger electrode out past the flakes above).
  The top gate keeps off those places by the graphite clearance + misalignment too (its hBN covers that much round any
  crossing). The contact gate's leads go where the top gate is not: `fingers.fit_contact_gate(away=)` orders the layouts by
  how much of the top gate (grown by `electrodes.cg_overlap_um` + `ebl.contact_to_graphite_gate_min_um`) lies where each
  lead goes (`_lead_side_cost`), adding both-leads-to-one-side layouts (`SAME_SIDE_LAYOUTS`); `ebl_flow._top_gate_keepaway`
  = the top gate on the chip at the step, else where Flake layout plans it (also in Stage 2's Generate; noted when both go
  one way). The middle hBN avoids the top gate's surroundings beyond the device (`MBN_NEAR_TG_COST`). `_evaluate` lists a
  covered contact-gate landing in `blocked`. `_stage_mbn` now returns its rejected placements so the reason is reported.
- (2026-11-22, user) **Auto design on a partly made sample / parts fixed by hand**: the window's "Metal kept as it is"
  (`al.made_patterns`): the Hall-bar fingers and the contact gate from Stage 2 (as found written; mapped through the frame
  the flakes on the chip set; ticked by default when a later step has images or found flakes = made) or, without them,
  from the auto design applied last (`spec.stage2["auto_design"]` now keeps `array` and `reach`). `auto_design(fixed=)`:
  kept fingers → `_device_on_array` (each movable device layer must hold every pair's tip strip, `_pair_strips`, so their
  overlap does; turned together with the twist kept, `ON_ARRAY_STEP_DEG` 5°, `ON_ARRAY_KEEP` 4 placements each combined,
  the combinations tried against the top gate / middle hBN (`_cover_problems`, smallest overlap and smallest union
  alternately, `ON_ARRAY_TESTS`)), the bottom hBN placed round the fingers, nothing generated; kept contact gate (only with
  its fingers) → the middle hBN and the device layers are kept too (`comb_holders`: it is written on them) and the middle
  hBN holds it. Flakes are fixed by unticking them (hint text, Fix all / Free all); flakes on the chip are always kept. The
  left column scrolls. `_cover_problems`' top-gate check also keeps off the finger landings. On Device 2026-11-16's
  Stage 2 data (scratch config): with shift 2 µm the run stops at once — the lab's own top gate and middle hBN on that chip
  do not meet the configured margins either (Xu 1 µm + shift); synthetic partly made sample: `test_auto_design_on_a_partly_made_sample`.
- (2026-11-22, user) **Every flake fixed → a preliminary design** (auto design, all unticked / on the chip): no "free at
  least one flake" error any more; nothing moves, the run gives the Hall-bar fingers, the contact gate and the gate-contact
  places on the flakes as they are (note "Every flake fixed: nothing moved …"). Rule problems of the fixed flakes never stop
  it: at the last misalignment level `_cover_problems` blockers are ignored (already in the notes) and `_later_stages(...,
  keep_failed=True)` keeps a stage's failed states as "Problem (fixed flakes): …" notes; no fingers → no contact gate
  (`_stage_mbn`). Only a device overlap holding no finger pair is refused. Electrodes are still routed by Stage 2's Generate.
  (Later, user: "as long as no Hall-bar / contact-gate rule is violated, a temporary design whatever the other errors")
  A pair count asked (or Stage 2's) that the fixed device layers cannot hold no longer stops it: as many as they hold, noted;
  the top-gate / middle-hBN cover problems are said once (at the margin used, not once per margin tried); `_later_stages`
  no longer crashes when every stage is widened (raises its message). Only Hall-bar / contact-gate failures limit the design:
  no finger pair on the device layers → refused; fingers that do not fit on the fixed bottom hBN → none, said; a contact gate
  that does not fit on the fixed middle hBN → none, said.
- (2026-11-22, user) Device 2026-11-21 with its twist changed to 4°: 10 pairs, gates 177° apart, both contact-gate leads
  away from the top gate, the top hBN off their ends, every finger gated, ~50 s.
- (2026-11-22, user) **Flakes kept on the bottom hBN if possible** (auto design; metal over a flake stepping down off it can
  break at the step edge): the bottom hBN first tries to hold the device layers whole (`T_all`), the middle hBN, top hBN
  and caps pay `STEP_EDGE_COST` (0.25 × AVOID_WEIGHT per µm²) for area off it (`_off_bbn`, out to `_reach_of` the flake);
  candidates are ranked by the non-gate area off it (`State.off_bbn`, after the gate sides) and each says what still
  steps off ("Off the bottom hBN …"). The gates are exempt: they must stick out (pulling the top gate back onto the hBN
  made it reach over the contact-gate leads' side — tried, removed). Device 2026-11-16 ×6: middle hBN ≤ 17 µm² off, top
  hBN on it; Device 2026-11-21: middle hBN 19 µm² (was 112–174).
- (2026-11-22, user: auto design too slow again) **Faster auto design** (same layouts): identical searches in a run are
  done once (`_MEMO`, keyed by flake + `Targets.key()`; `accept_key` names what an `accept` check depends on; cleared per
  run); the turns of a correlation scan run in parallel threads (`_pool`, numpy's FFT releases the GIL; `current_check`
  hands the Abort check to them); want and avoid share one inverse transform and the tolerant pass reuses its spectrum;
  `_exact_ok` caches the merged targets on the `Targets` (`_targets_cache`) and rejects by bounding box first. The aligned
  top gate offers its other offsets / ends when a later stage asks for more (`ALIGN_DISTINCT_UM`). Device 2026-11-21:
  61 → 27–31 s; Device 2026-11-16 ×6: 16–56 → 14–36 s. (OpenCV's DFT was not faster than numpy's here; scipy is not a
  dependency.)
- (2026-11-22, user) **Shift-click chooses several outlines** (every canvas, as in PowerPoint): Shift / Ctrl / ⌘-click on an
  outline's line adds it to `Canvas.multi` or takes it out (`outlinesSelected`); with several, `Canvas.selection()` is the
  group: the rotate handle turns all about their common area centroid, the stretch handles stretch the group's box,
  dragging one moves all (drag canvases), each outline committed (`_commit_all`, the group kept after the redraw);
  `rotate_active` / `scale_active` act on the group. Choosing another outline alone (`set_active_polygon` with a key not
  in the group) or a plain click on nothing drops the group.
- (2026-11-22, user: quality worse and ~2 min locally; the saved Device 2026-11-21 design had a contact-gate lead over bare
  back gate) **Auto design reworked** — causes found on that design: (a) a lead's end lay where the middle hBN reaches past
  the bottom hBN, over bottom-gate graphite with only the thin middle hBN between (gate leak); (b) the both-leads-one-side
  layouts ran the leads along the bottom gate; (c) the device stage's check let through overlaps whose middle hBN could
  hold the WSe2 but not the comb's teeth, so every later stage searched in vain (backtracking, time). Now:
  **the comb is fitted inside middle hBN ∩ bottom hBN** (`ebl_flow.bottom_hbn_under`, Stage 2 Generate and the auto design;
  Check row "Contact gate on the bottom hBN"); **leads opposite again** (the lab's layouts; `SAME_SIDE_LAYOUTS` no longer
  offered); the middle hBN avoids the bottom gate beyond the array (`MBN_OVER_BG_COST`, `_beyond_array`) and combs are
  scored by lead area over it (`LEAD_ON_BG_COST`); `_cover_problems` includes the teeth (`_teeth_estimate`); the device
  stage returns every distinct overlap and `_rank_device_states` picks those the top gate / middle hBN can hold;
  **misalignment fallback**: the device stage runs once, then the rest with the full `stack.alignment_shift_um`, else half,
  else none (noted on the candidates: "Misalignment margin … of the lab's …"); no pair count → one pass at the bond pads'
  count (else none), then the most compact overlap for the most pairs; the pair estimate is vectorised (`_runs_arrays`,
  reach only for runs holding the target) and tries 10° steps first (`PAIR_STEP_DEG`). The lab's own final design on these
  flakes (Device 2026-11-16) leaves 2 + 2 fingers ungated and its leads over the (hBN-covered) bottom gate 56 µm².
  Results (lab config, shift 2 µm): the saved 2026-11-21 flakes 20 s, 2026-11-16's flakes 21 s, six scrambles 15–28 s —
  all valid with the full margin, gates 176–179° apart, no comb over bare bottom gate, leads over the covered bottom gate
  0–39 µm². Auto-design tests 228 → ~120 s.
- (2026-11-22, user) **The last run's layouts are kept**: `apply_candidate(spec, cand, cands)` stores them
  (`Candidate.to_json`, `plan["candidates"]`, `plan["applied"]`); the window lists them again on opening (`saved_candidates`,
  "· applied"), any can be applied. Apply now puts each border at the candidate's outline itself (rigid fit from where it
  is, the image following), so layouts of one run can be applied one after another.
- (2026-11-22, user: hand-corrected layout in Device 2026-11-21 — bottom hBN shifted, middle hBN turned −6°, top hBN −19°)
  **Auto design learns from it**: the auto layout had only one contact-gate lead (the top bus had no room; the top hBN
  covered it), the middle hBN reaching off the bottom hBN's edge, and the top hBN's long side lined up with the middle
  hBN's (it was rewarded for covering the comb). Now: the bottom hBN wants room round the device for the middle / top hBN
  (`ROOM_WANT`, the twisted region grown by their half size, `_half_size`); the middle and top hBN are placed inside the
  bottom hBN by the misalignment first (`_inside_bbn` as hard), else with the step-edge cost; a middle hBN whose comb lacks
  a bus lead is rejected (every bus needs its lead and landing; `_evaluate` lists a missing one in `blocked`); the top hBN
  no longer wants the comb and avoids its bars beyond the array (`TBN_ON_LEADS_COST`), so they run out from under it.
  The misalignment fallback bounds each attempt's backtracking (1 widening at the full margin, 2 at half, unlimited at
  the last) so a margin that cannot work is left quickly. The user's own corrected layout meets the margins only without
  the misalignment (0 µm). Results (lab config): saved 2026-11-21 flakes, 2026-11-16 flakes and six scrambles — all 2/2
  leads, 53–62 µm² of bar exposed beyond the top hBN, middle and top hBN fully on the bottom hBN, top-hBN axis no longer
  following the middle hBN's, gates 175–180°, no comb over bare bottom gate; misalignment 1 µm (one 0 µm), 28–40 s (one 69 s).
- (2026-11-22, user) **Bond pads: multi-pattern files, a default, a device's own file**. `BondPads.region` (JSON "region"):
  only the shapes inside it are used (one pattern of a substrate with several). `bondpads.find_patterns(gds, landing)`: one
  site per small square on the landing layer, region = the smallest larger square around it (its frame), else half-way to
  the next site; `save_patterns(name, gds, layers, patterns)` writes one preset per pattern (GDS copied once,
  `library/bondpads/<name>/pattern_k.json`). The user's `library/bondpads/20261102Sihong6PatternSubstrate.gds` (6 patterns at
  (0, ±3500) and (±7000, ±3500) µm, each 96 pad shapes / 48 lead tips; layers taken as the lab's tWSe2 chip: 1 landing, 3
  markers, 4 pads — confirm) is saved as "Sihong 6-pattern substrate · pattern 1–6". Default preset:
  `library/bondpads/default.json` (`default_name`, `set_default`, `default_preset`); new devices start with it. A device's
  own bond pads: `save_for_device(device_dir, …)` copies the GDS into `<device>/bondpads/` with `bondpads.json`;
  `Flow.bondpads_file` (saved) points to it and `ebl_flow.bondpads_for` / the panel use it over the preset (paths follow a
  rename via `devices.rewrite_paths`). Stage 2 › Bond Pads: the presets ("· default", "(built in)") + "This device: …",
  **Upload bond pads…** (layers pre-guessed 1/3/4, the pattern chosen when the file has several, "Also save as a lab
  preset" / "… every pattern"; `save_bondpad_preset(path, answers)` for scripts), **Set as default**.
  (2026-11-22, later) Buttons: **Set as default** (blue, first) · Upload bond pads…, then **Download pattern…**
  (`bondpads.export_gds`: the chosen preset's shapes on their own layers — only its pattern's for a multi-pattern file —
  saved where `save_gds.ask_save_path` says, the device's folder by default; `download_bondpads(path)` for scripts). "Show
  on canvas" removed (the pads are always drawn). The built-in tWSe2 batch 1 chip (a copy in `ustack/data/bondpads/`, it
  never read the training folder) also has a lab copy, `library/bondpads/tWSe2_batch1_chip/`; a lab preset with a
  built-in's name takes its place in `list_presets`.
- (2026-11-22, user) **Search boxes on the long lists**: `widgets.search_box(view, placeholder)` / `filter_rows` (any cell or
  tooltip, case ignored; `box.apply()` after a refill) — Library › Templates (`tpl_search`), Preset dimensions, and the Rules
  window (one box filtering the tab shown: rules, GDS layers, materials, presets). Devices keeps its own filter.
- (2026-11-22, user) **Trace flake › Cut** (scissors tool, `Canvas` tool "cut" → `cutDrawn`): one image holding several
  flakes (e.g. both WSe2 halves of a tear-and-stack twisted device, uploaded on either WSe2 layer) — click a line across the
  traced border (double-click / Enter ends; ends inside the border are carried on through: `geometry.split_polygon`, a 2 nm
  gap); `CutDialog` gives each piece (coloured in the trace window, largest first) a layer: this flake, then same-material
  flakes nearest in the stack (`cut_targets`, default piece 1 → this flake, piece 2 → the other WSe2), or "Not used"; one
  piece per layer; replacing a border asks. `FlakeImagesPanel.distribute`: each target gets a copy of the image record as cut
  (same file, scale, turn, reference angle; `layer_images` shared) and its piece as border, how = "cut" (`trace["from"]` =
  the source; in `HAND_MADE`, so Trace all keeps it), re-centred on the design origin by the piece's area centroid unless
  the image was placed; then each moves / turns on its own (the twist turns the upper one). The trace window draws the other
  pieces cut from the same picture dashed, mapped into its image frame (`TraceDialog._siblings`).
- (2026-11-22, user) **Every error links to its rule**: `LabConfig.rule_refs(text, extra)` = the lab values a message is
  about (explicit keys — `Issue.rule`, an issue's `"rule"`, a check row's `rule_id` — plus every rule id / preset key /
  `layer:<purpose>` / `material:<id>` named in the text; `ref_key` resolves one). `RulesDialog.show_rule(key)` opens on it
  (tab, filter cleared, row selected and centred); `MainWindow.rules(key)`; `widgets.open_rule(parent, config, key)` (through
  the main window when there is one, so the device is checked again). Shown as "Rule › <id>" / "Preset › …" / "GDS layer ›
  …" links: `widgets.RuleLinks` (a row under a message: auto design window's state and detail — every text set on them,
  `_link_label` —, the red-circle pop-up, the Configure problems cards, the Check window's "Lab value" column),
  `widgets.RuleLinkDelegate` (a line under each error / warning / missing row of every `IssueList(config)`: Stage 1
  Validation, Stage 2 step cards, the classic step's DRC), and `widgets.warn_with_rules` (`MainWindow.warn(title, text,
  rules=())`: a button per rule in the warning box). Notes get no links.
- (2026-11-22, user: Device 2026-11-22_test_1 said "Graphite top gate cannot cover the twisted region by 2 µm … by 1 µm … by
  0 µm") **Auto design messages reworded**: `_tg_cover_reason` says which case holds — too small for the twisted region even
  with no margin (both sizes along their long sides, `_size` = smallest enclosing rectangle; "it is 6.7 µm wide and the
  twisted region is 8.9 µm across"; the width needed with the lab's full misalignment, `Values.full_shift`), covers it only
  with less than the misalignment margin, or covers it but not off the finger-electrode landings (by
  `ebl.contact_to_graphite_gate_min_um` + misalignment); "where it is fixed" for a fixed flake. The middle-hBN message says
  the same way what it must hold and both sizes. "No layout" gives the reason at the smallest margin tried, once, then the
  margins tried. On that device: its top gate is a 99 × 6.7 µm strip, every overlap of the WSe2 halves holding 8–9 pairs is
  ≥ 8.2 µm across.
- (2026-11-23, user) **A device's own EBL steps** (`ustack/ebl_steps.py`, Qt-free): `STEPS` = every kind — `metal_bottom_gate`,
  `hall_bars` (finger array), `contact_gate`, `stack_etch` (no layer of its own), `metal_top_gate`, `contacts` (graphene Hall-bar
  contacts), `split_gate`, `electrodes`; only `GENERATED` (hall_bars, contact_gate, electrodes) have a generator — the others
  have the same card (images, alignment, flakes, bubbles, Draw …, Check, Export GDS), Generate greyed out and `ef.generate`
  refuses with a message (patterns drawn by hand until the lab's graphene designs are learned). `DeviceSpec.ebl_steps` (saved;
  None = `default_steps`): built-in templates carry theirs (`tools/make_builtin_templates.py` sets it); `new_device_from` /
  `build_from_scratch` fill it. `default_steps`: one step per metal part at its place in the stack (a hall_bar_contacts metal
  below the device = finger array, above = `contacts`), the etch after the last flake for edge_1d / top_2d contacts (not with a
  finger array), electrodes last with fingers. Xu → hall_bars, contact_gate, electrodes; Xia graphene → stack_etch,
  metal_top_gate, contacts (+ metal_bottom_gate first with a metal BG: the user's example). `Flow.order` = the device's steps
  (`Flow.of` from `steps_of`; an old device without `ebl_steps` keeps its saved order); `Flow.store` writes `spec.ebl_steps`;
  `Flow.set_steps` (a dropped step keeps its data). `present_layers` for a step without its own layer = every layer but the
  later steps' metal (`later_functions`). `unassigned_metal`: metal parts no step writes — a warning in Stage 2 and the editor.
  Editing: `ui/ebl_steps_editor.EBLStepsEditor` (↑ ↓, drop, Add step after the selected one, From the stack) in the template
  editor (Library › Edit template and New device › Edit Template — both write the copy's `ebl_steps`) and Stage 2 › **Edit
  steps…** (`EBLStepsDialog`, `EBLFlowPanel.edit_steps(steps=None)`). New purposes: bottom_gate, hallbar_etch, top_gate,
  contacts, split_gates (GDS layers asked on export as before).
- (2026-11-23, user) **Structure › Export to image…** (`MainWindow.export_structure_image` / `save_structure_image`,
  `Stack3DView.render_image`): the 3D view as shown — turn, zoom, separation, only the layers shown — at 2× without the scale
  bar, axes, legend, hint or highlight, cropped round what was drawn (`_bounds`), JPG 95, the device's folder by default
  (`ask_save_path`, "image_dir"). `paintEvent` → `_paint(p, overlays)`.
- (2026-11-23, user) **Separate Parts** (Structure: combo "Separate Layers / Separate Parts" before the slider;
  `Stack3DView.set_separate`, gaps only where `Slab.part` changes): `scene3d.part_groups` — a metal part (`ebl_steps._metal_part`)
  and the top gate stick to the layer under them; the device layers stay together and join the metal part touching them (right
  below or above; both → a contact metal, then the one below; none → a part of their own — a metal farther away would carry the
  flakes between with it). Parts are runs of consecutive layers. Xu: S0 | BG | BBN+PT+TMD×2 | MBN+CG(+LEADS) | TBN+TG | CAP.
- (2026-11-21, user) **First Save asks the device's name** (`MainWindow._name_new_device`, when `spec_path` is None): a name
  already in the library is refused (asked again); files copied into the folder of the old name before (Flake images,
  Stage 2 images) move to the new folder and the spec's paths follow (`devices.rewrite_paths`, then the Stage 2 flow reloads).
  `save()` returns False when cancelled (closing then stays open).
- (2026-11-24, user) **Auto design: ignore rules for this session** (`auto_design_window`, "Ignore Rules In This Session"):
  a failed run (or a layout's rule errors) offers a tick per lab value it names (`LabConfig.rule_refs` ∩ `ignorable`: any
  numeric / yes-no rule; presets that are margins / clearances / gaps / misalignment / minimums — never a size) and "Run again
  ignoring them". The run uses `LabConfig.session_copy(ignored)`: a deep copy where an ignored rule applies nowhere and has
  no limit (a length — margin, clearance, misalignment — 0; another min 0, another max ∞, a bool off) and an ignored preset
  is 0; `save` / `save_presets` are no-ops on it (config/ and the Rules window never change). The set lives on the main
  window (`auto_design_ignored`) until UStack closes; every layout of such a run says which rules it ignored.
- (2026-11-24, user) **Thickness from colour** (`ustack/optics.py`, Qt-free numpy; `ustack/thickness.py`): thin-film
  transfer-matrix reflectance of air | flake | SiO2 | Si, averaged over the objective's light cone (NA; s + p), camera
  channels = positive Gaussian bands (`CAMERA_BANDS`; the CIE→sRGB matrix has negative lobes that blow the ratios up over
  the purple oxide), compared as **flake / substrate ratios per channel in linear RGB** (white balance cancels; the lab's
  images are balanced on the substrate, which looks grey), then the camera's own colour processing (`optics.Camera`:
  lightness gain, chroma gain, hue turn — fitted). Indices from the literature: SiO2 Malitson, Si Green 2008, hBN Lee 2019
  Sellmeier, graphite 2.6 + 1.3i (Blake 2007; 0.335 nm per layer). Fit = nearest predicted colour in CIELab (ΔE); hBN
  colours repeat (~140 nm), alternatives within `ALT_DE` are said; hBN thicker than `HBN_PRIOR_NM` (300) counts
  `PRIOR_DE` worse in the graphite-vs-hBN choice (a uniform gold piece is bulk graphite). **Thick graphite** (user: gold /
  black-ish, no number needed): a fit ≥ `THICK_GRAPHITE_NM` (60 nm, the bulk limit), a clipped bright yellowish glint, or a
  near-black grey piece. Neither fits within `BAD_DE` → "other". Presets (group *Optics (flake thickness)*):
  `optics.sio2_thickness_nm` 285 (approved, user; a substrate material's `sio2_thickness_nm` wins), `optics.na_<5|10|20|50|
  100>x` (missing → asked once by Check thickness; the objective is read from µm/px and the 100x field of view,
  `optics.objective_of`), `optics.camera_*` (pending: fitted by `tools/thickness_training.py` on the lab's 19 labelled colour
  groups of 'Layer OM Image' — NA 0.75, lightness 1.3, chroma 1.6, hue 2°, 19/19 right material, `docs/thickness_training.md`;
  no AFM thicknesses exist, so the numbers are the model's: gates 3–9 nm, bottom / middle hBN 2–12 nm, top hBN ~30 or ~160
  nm). **Flake images › Check thickness** (`FlakeImagesPanel.check_thickness`): `imaging.flake_colours` (interior split in
  ≤ 3 colour groups = terraces, substrate from the illumination fit under the flake) → each group identified; kept in
  `image["thickness"]`, shown in the card; "Use … as the layer's thickness" writes `thickness_nm` (+ `layer_count` for
  graphite) with source "measured". Limits: normal-to-NA cone only, sRGB tone curve assumed, flakes on flakes not modelled,
  WSe2 monolayers read as ~4-layer graphene (not modelled).
- (2026-11-30, user: Device 2026-11-22_test_1 — ignoring the misalignment did not help, the top gate is too small even with
  no margin) **Design requirements can be ignored too**: `config.DESIGN_REQUIREMENTS` (now `req:tg_covers_twisted`, "the top
  gate covers the whole twisted region" — not a lab value; only requirements whose loss gives a worse device, not one that
  shorts) are `ignorable`; `session_copy` lists them in `session_ignored`. The window offers them when a failure has the
  words (`autolayout.requirement_refs`, `TG_COVER_PHRASE`, used by `_tg_cover_reason`). Dropped (`_dropped(v, key)`):
  `_cover_problems` skips the top gate; `_stage_tg` has no must-hold area but wants the twisted region
  (`TG_COVER_WANT` = 2 × AVOID_WEIGHT, above the cost of lying over the fingers) and uses the turn-and-shift search, not
  the slide-out `_aligned`; each layout notes how much of the twisted region it covers. On that device (lab config): 2
  layouts, 8 pairs, top gate over 79–81 % of the twisted region, every rule met, 19 s. **Ignore section fixed**: its
  "Run again" button sat in a nested layout that the refresh did not empty (buttons piled up over the text) —
  `auto_design_window._clear_layout` empties nested layouts; `RuleLinks.set_keys` takes old links off the screen at once
  (`setParent(None)`; `deleteLater` alone left them drawn, overlapping).
- (2026-11-25, user) **New device › Start from a template**: the "Edit Template" button is gone; the primary button on that
  tab is **Choose template** (also a double-click on a template; `NewDeviceDialog._primary`), which opens the Edit Template
  step; there the primary button is Create device.
- (2026-11-25, user: Check thickness read Stack 1's bottom hBN as graphite) **Colour model refitted with the lab's NA**: the
  fit had the NA free (0.75) while the lab's 100x NA is 0.9 — at 0.9 thin hBN (~10 nm) and ~20 nm graphite swap. Now the
  objective's NA is the lab's and the light cone = NA × `optics.illumination_fill` (preset, pending, fitted 0.85: the
  illumination aperture is narrower than the objective's; `Camera.fill`, applied in `predicted_lab`); camera refitted
  (lightness 1.25, chroma 1.55, hue 2°), the wrong material must fit ≥ 4 ΔE worse in the fit (`MARGIN`); 19/19 right with
  both materials compared; Device 2026-11-16's flakes (the user's borders) all right. `tools/thickness_training.py` takes
  the NA from `optics.na_100x` (the training images are 100x). config/presets.json's camera entries were refreshed (still
  pending). **A traced flake is checked against its own material only** (user): `optics.identify(..., material=)` fits
  only that material's colours (a poor fit is said, the material kept; thick graphite only for graphite);
  `thickness.check_flake` raises for a material the model does not know (WSe2…), and the Check thickness button shows only
  on graphite / graphene / hBN layers. Stray flakes still compare both (`classify_rgb`).
- (2026-11-25, user question) **Ignoring a rule drops it**: `session_copy` sets an ignored rule's `applies_to = []`, so a rule
  that is a requirement is left out entirely (validation; the auto design's `Values.xu_margin` is None → the middle hBN need
  not hold the TMD; test `test_an_ignored_requirement_rule_is_dropped_completely`). Only a margin / clearance of a physical
  requirement (fingers on the bottom hBN, contact gate on its hBN, bus off the TMD, electrodes off the flakes above, gate
  contact off the hBN / conductors, top gate off the landings) becomes 0: those requirements are not lab rules — dropping
  them would make a device that shorts — so they stay. The window's hint says so.
- (2026-11-24, user) **Stray flakes: graphite / hBN / other** (`debris.find_in_image` keeps each off-stack piece's colour,
  `extra["colour"]` = median RGB, substrate under it, clipped share; `ebl_flow.label_materials` after Find, `thickness.
  classify_rgb`, no question asked — an NA not set counts as 0): `d["material"]`, `material_text`, `material_sure`. EBL canvas
  and Draw / edit…: graphite **red**, hBN **blue**, other flakes **green** (dashed; `ebl_flow_panel.DEBRIS_COLORS` /
  `debris_style`); bubbles purple, cracks brown, particles amber. The Kind box offers "Stray flake: graphite / hBN / other"
  (set by hand = `material_how` "hand", kept by later labelling, and saved as an example in `library/training/
  materials.json`, which `tools/thickness_training.py` adds to its fit with the NA of its objective). `ebl_flow.conducting(d)`:
  a particle or a flake that is not hBN — only those are "one lead at most" (router `exclusive`, Check row). On the lab's 5x
  bond-pad image the blue / teal pieces read hBN and the big gold ones graphite; teal pieces can be ~18 nm graphite or ~9 nm
  hBN (near-identical colour: said "uncertain"); mid-yellow pieces fit poorly at 5x (ΔE ~10) — the lab's corrections refit it.
- (2026-11-24, user) **Bond-pad leads** (electrodes card › "Bond-Pad Leads": Check leads (primary) · Fingers to connect…):
  `ebl_flow.check_leads` — the step's lowest-magnification aligned image (the 5x), region = hull of the pads layer ∩ the image
  frame, every piece off the known metal (pads, markers, landing, earlier patterns; masked `LEAD_MASK_PX` at `LEAD_WORK_UM`
  0.6 µm/px, ≥ `LEAD_MIN_AREA_UM2`) → kind flake + material, stored in `FlowStep.debris` with `zone: "leads"` (Find keeps them:
  `set_debris(..., zone=)`; the router ignores that zone); `FlowStep.leads` = {image, date, found, leads_seen, leads}.
  `lead_status` (on the fly, both zones): nets = the pads layer merged (a lead + its pad); a graphite flake within
  `LEAD_TOUCH_UM` (2.5) of two nets joins them (union-find) — every lead of a joined group is **unavailable**; an "other" /
  unsure-hBN flake doing so is a *possible* short (said, kept). Leads numbered from 1 in `pad_ends` order. Canvas: shorted
  leads red, possible orange. `_route_electrodes` never uses unavailable leads and raises "Not enough bond-pad leads: N
  electrodes need one each, but only M of the K leads are free (…). Connect fewer Hall-bar fingers…" when short; `leads_text`
  / `electrodes_needed` (fingers chosen + contact-gate bus ends + one per gate) say it in the card (warning banner) and Check
  leads alerts (offers the finger dialog). **Fingers to connect…** (`FingerChoiceDialog`, `FlowStep.use_fingers`, None = all):
  only those get Hall-bar electrodes. Check rows "Electrodes off bond-pad leads shorted by graphite", "Enough usable bond-pad
  leads".
- (2026-11-24, user) **Fingers bend round bubbles** (`fingers.fit_bends`, run by the Hall-bar Generate before the lengths are
  cut): per column, at every height t (`BEND_STEP_UM` 0.25 µm slabs) where the grown bubbles / cracks cross the fingers,
  `_pack_level` puts the centres in the free gaps (every split of the fingers inside an obstacle tried, neighbours pushed,
  least movement; widths and spacing × sec(max bend)); a second pass makes each finger pass on one side all the way; each
  finger's offset ramps at ≤ `fingers.max_bend_deg` (preset, program, 20°), is 0 up to `ebl_flow._straight_to` (twisted
  region, contact-gate teeth + bus, + 1 µm) and constant over the square end; crowding on the ramps is re-packed with the
  slopes there (`_spread`, isotonic regression). `FingerParams.bends` {"top:i": [[t, du], …]} (saved, FITTED);
  `FingerArray.finger` warps the drawn finger (`_warp`: densified, moved by the bend, width kept across the bent part), the
  centre line has every bend point (`point_at` / `finger_path` walk it). Spacing = `ebl.electrode_spacing_target_um`, else
  the hard minimum, else the design's own gap. A column that cannot pass stops before the obstacle as before (said); what
  still touches one after bending is cut by `fit_finger_lengths(avoid=)`. Tests: `tests/test_optics_leads_bends.py`.

- (2026-12-07, user) **Graphene with metal gates, 1D Hall bar etched out of the twisted region** (`ustack/gr_hallbar.py`,
  learned from the lab's MATTG batch 2 drawings in `Gr device training/MATTG Batch 2 100826/KLayout_4_devices_FIXED`, read
  only). Layer meanings as the user gave them (`lab_designs.MATTG_BATCH2_LAYERS`; the board etch, top gate and Hall-bar etch
  change places between files; the user's second "Stack 5" list is stack 6). **Layer 9** is the region the board etch keeps
  (= the hole of the board-etch exposure) in stacks 1, 4, 5; in stack 6 a small box at the top-gate lead's end, no electrode on
  the gate — reported, not used. The KLayout sessions call the Hall-bar etch "Contacts". Process (user): metal bottom gate →
  stack dropped → **board etch** (only a window kept) → **metal top gate** → **Hall-bar etch** (the top gate protects the
  channel) → **contacts** (1D edge contacts on the arm ends + gate electrodes + leads; GDS purpose `contacts`, 8/0 pending =
  the lab's layer 8). `ebl_steps`: new `board_etch` ("Board etch"), `stack_etch` renamed "Hall-bar etch", `GR_STEPS`,
  `gr_workflow(steps)` (a metal top gate before the Hall-bar etch, no finger array) and `generated(key, steps)` (the panel's
  Generate and `ef.generate` use it); `default_steps` puts board etch → metal top gate → Hall-bar etch → contacts when a metal
  top gate is written on the finished stack (xia_graphene's template changed to that, the DRC notes' order). New built-in
  template **`mattg_metal_gates`** (Ti/PdAu bottom gate and Ti/Au top gate from the Fab Manual, pending; three graphene layers,
  twists 1.22 / −2.44 only as suggestions from the image names — confirm the convention). **Design** (local frame u along the
  bottom gate): arms `gr.strip_width_um` at `gr.strip_pitch_um`, source (first, +v from the top gate's far edge) and drain
  (last, −v), probe arms across the gate with their contacted end (last `ebl.contact_overlap_um`) `ebl.device_etch_beyond_bg_um`
  from the gate in every direction (`_gate_span` over ± that distance: where the gate widens next to an arm the end goes farther),
  ends serrated (`gr.serration_*`); top gate inside the gate by `gr.tg_inside_bg_um`, the fit first keeps it ≥
  `gr.tg_width_target_um` (the lab's narrowest channel), then maximises arms, then fewer bubbles under it, then width; lead
  (`gr.tg_lead_width_um`, round joints) from the end that leaves the graphene sooner, 45° away from that end's source/drain arm,
  clear of the gate, on until `gr.tg_exit_clearance_um` (missing → asked) out of every graphene outline; kept window = Hall-bar
  square (arms + top gate + `gr.hb_square_margin_um`) shrunk by `gr.square_beyond_kept_um` + a strip
  `gr.kept_around_tg_lead_um` round the lead to that point (the lead never climbs a graphene edge); board etch = every flake on
  the chip and every stray flake (debris kind flake) grown by `ebl.etch_mask_overhang_um` − kept window; Hall-bar etch = square −
  arms; bottom gate = the lab's strip (`ustack/data/gr_bottom_gate.json`, identical in all four files) at the bond-pad site,
  its electrode on the wide end (`gr.bg_contact_overlap_um`). Everything inside the twisted region shrunk by
  `gr.twisted_margin_um` (missing → asked). Fit = raster (0.05 µm) longest run per phase with S/D + top-gate band from per-column
  runs, then sizes from the exact gate geometry and an exact containment check (an arm sticking out → that place blocked, refit).
  Bubbles / cracks: an arm bends round one (`_try_bend`, `fingers.max_bend_deg`, spacing target then `ebl.arm_spacing_min_um`),
  else its place is blocked. Arms at most: the step's "Arms at most" (`FlowStep.max_pairs`), else what the bond-pad leads take.
  The plan (`FlowStep.gr["layout"]`, `GrLayout`) is fitted at the first plan step generated and reused by the later ones
  (`gr_plan_owner`); the canvas draws it dashed (Layers › Hall-bar plan). **Contacts** (`_gr_contacts`, also for an
  `electrodes` step in this workflow): terminals from `gh.terminals` — a `gr.contact_width_um` box over the arm end, then a
  fixed **fan-out** (straight past the box, then spread away from the middle until neighbours are electrode width + spacing +
  1 µm apart; the angle capped so diagonal neighbours stay ≥ `ebl.contact_spacing_min_um`, the lab's own go to ~0.4) — the top
  gate's lead end (`gr.tg_contact_overlap_um`), the bottom gate's wide end; electrode width `gr.electrode_width_um` (the lab's
  near the device); routed by `_route_electrodes`. Router obstacles in this workflow: earlier metal steps (etch masks are not
  metal: `ETCH_PURPOSES`; the gates owned by their own net), every arm, the kept strip under the lead; graphene outlines are not
  obstacles (etched). Check rows (`_gr_rows`): Hall bar inside the twisted region, contacted ends off the gate, top gate inside
  the gate, arm spacing, top-gate width, lead out of the graphene, lead off the bare gate, board etch keeps the Hall bar /
  clears the flakes, top gate over the channel, Hall-bar etch keeps the arms / leaves no graphene, each contact on one arm end or
  gate only, every arm end contacted; etch masks skip the metal width / spacing rules. Presets (group *Graphene 1D Hall bar*):
  measured *pending* (`tools/learn_graphene_designs.py` → `docs/mattg_design_report.md`, with a reproduction table and
  `docs/training/mattg_generated_<stack>.jpg`), `gr.twisted_margin_um` / `gr.tg_exit_clearance_um` *missing*. On the lab's
  chips with the lab's Hall-bar square as the region: stacks 1, 5, 6 Check-clean, all electrodes routed; with the drawings' own
  ~1.0 µm contact-to-gate distance instead of the rule's 1.5: stack 5 11 arms / 3.2 µm channel (lab 10 / 3.38), stack 6 8 (lab 8).
  **Stage images** (`tools/mattg_registration.py` → `docs/mattg_registration.md`, overlays `docs/training/mattg_reg_*.jpg`):
  every stage aligns (markers, pads, the bottom gate); vs the lab's KLayout placements 100x 0.02–0.12 µm, 20x 0.19–0.30 µm. The
  2026-10-19 images already show the electrodes (the finished device). Stage 2's Generate for the other graphene templates
  (graphite gates, no metal top gate before the etch) is still by hand. (Flake layout › Auto design: see 2026-12-08.)
- (2026-12-07) **`router.wire` joints** are arc sectors from one piece's corner to the other's, edges tangent there
  (`_joint`): the 16-gon round each joint stuck out past the sides by a few nm and the width / spacing checks saw slivers.
- (2026-12-08, user: "train the auto design for graphene devices … regardless of how many layers … just maximize the twist
  angle" — read as *the twisted region*, the overlap of the device layers; the twist angles are the user's and kept)
  **Flake layout › Auto design for graphene with metal gates** (`ustack/autolayout_gr.py`; `autolayout.roles /
  required_values / auto_design / apply_candidate / saved_candidates` hand a stack to it when `autolayout_gr.applies`:
  `ebl_steps.gr_workflow` + a metal bottom gate; `made_patterns` is empty there). Stages: (1) **device layers** (any number;
  one = the flake) shifted only (twist kept; "Keep the twist" off also turns them) to maximise the overlap of the layers
  *each shrunk by `stack.alignment_shift_um`* (what is sure to be twisted): `overlap_search` — FFT overlap correlation on a
  0.25 µm raster, `SEEDS` distinct starts of the 2nd layer on the 1st, greedy for the rest, coordinate ascent (each layer
  against the overlap of all the others) until nothing moves, exact area by KLayout; (2) **drop on the bottom gate** (the
  stack's turn + shift relative to the gate, which is on the chip first: Stage 2's generated bottom gate, else the lab's
  strip at the bond-pad site): estimate = the twisted region turned in 5° steps (1° refine), eroded across by each gate
  stretch's width + 2 × (`ebl.device_etch_beyond_bg_um` + `ebl.contact_overlap_um` + `gr.twisted_margin_um`), longest run
  along the gate; the best `POSES_EXACT` (both ends) fitted by Stage 2's own `gr_hallbar.fit_hall_bar` + `plan_top_gate`;
  with a flake already on the chip the pose is Stage 2's (`_plan_frame`); (3) **hBN / other insulating flakes** hold the
  window the board etch keeps (`gr_hallbar.kept_region`) by the misalignment and want the graphene (`autolayout.search_flake`;
  a twist-set flake keeps its turn). A conducting non-device flake is refused (both gates are metal). Misalignment
  fallback full → half → 0 (noted). Ranked by the area after misalignment, then probe arms, then top-gate width; one layout
  per flake placement. `GrCandidate` (`pairs` = probe arms, `fingers` = arms, `comb` = top gate for the preview; `metal`:
  bottom_gate, top_gate, arms, kept, contacts in the Flake-layout frame; `chip_frame`; `layout` = the GrLayout). Apply
  keeps them in `spec.stage2["auto_design"]["gr"]`: `ef.auto_plan_polys` maps metal BG / TG / contacts layers
  (`GR_PLAN_PATTERNS`), `layout_patterns` / `structure_footprints` draw them (`GR_PATTERN_LAYERS`, replaced by Stage 2's
  metal bottom gate / top gate / contacts once generated), and `ef.auto_chip_frame` gives Stage 2 the drop place while no
  flake is on the chip (`_plan_frame`, `not_yet_on_chip`, `_pattern_frame`). Window: "Probe arms at most", its own text,
  the gate and the kept window drawn. **Learned / checked on the lab's layouts** (`Gr device training/2026-09-26/MATTG2.pptx`:
  per stack two hBN photos placed and turned, the three graphene pieces drawn at their stacked places;
  `lab_designs.read_layout_slides` / `picture_to_slide`, `tools/learn_graphene_layouts.py` → `docs/mattg_layout_report.md`,
  `docs/training/mattg_layout_stack<k>.jpg`): from a scrambled start UStack finds the lab's placement or slightly more —
  after 2 µm misalignment stack 4 161 vs the lab's 159 µm², stack 5 1075 vs 1027, stack 6 225 vs 220; 0.5–5 s; the lab's
  hBN reach 2.4–9.6 µm past its twisted region. Tests: `tests/test_autolayout_gr.py`. (Superseded 2026-12-09: the tool now
  builds the layouts from the labelled photos, monolayer only — see below.)
- (2026-12-09, user: the lab's flake photos cut out of the slides, labelled, in `Gr device training/Layer OM Image/Stack k/`
  — `… graphene 3 cut.png`, `… top hBN.png`, `… bottom hBN.png`; read only. "Some folded regions and some non monolayer regions
  on each graphene: the identify function must separate monolayer from higher layer numbers.") **Graphene layer counts and
  cut pieces** (`ustack/graphene_layers.py`, Qt-free): the photos are the slides' pictures at 1695 px (same photos, not
  turned); the graphene photo is ONE monolayer cut by two thin straight cuts into three pieces in a row, one per graphene
  layer. `layer_map(image, um_per_px, sio2, na)`: working copy at `WORK_UM` 0.17 µm/px; the bright halo varies more than a
  monolayer's contrast (~13 % green), so log linear RGB = polynomial (`POLY_DEG` 6) + one constant per region bounded by
  sharp steps (`EDGE_GRAD`; interiors eroded so a soft stretch of edge cannot join two regions), then refitted with one
  constant per layer class; contrast = 1 − I / illumination. The main green peak's layer count N = the one whose model
  contrast (`optics.ratio_table`) × `CAMERA_GAIN` (1.45; measured 1.44–1.51 on the three photos) is nearest; its colour must
  darken green most (`RED_GREEN`, `BLUE_GREEN`: else "not graphene" — the hBN photos are refused). Glare at the halo's
  centre lowers every contrast up to ~20 %, so the monolayer level is a smooth fit (`LOCAL_DEG` 2) and each pixel's count =
  contrast ÷ that level split half-way between the model's levels (1, 1.90, 2.71, 3.44 …): classes 0 (substrate, cuts),
  1–6, `THICK` 7+, `BETWEEN` −1 (weaker than a monolayer: tears, sub-resolution wrinkles, edges). `find_pieces`: parts ≥ 1
  layer split by the cuts, edge pixels within `ATTACH_UM` joined; the pieces within `CUT_GAP_UM` of the largest = the cut
  flake, ordered along it (`order_along`); each `Piece.border` = its monolayer part (largest, holes filled); `parts` = its
  folds (bilayer), thicker graphite, tears (≥ `TEAR_OPEN_UM` wide) with `inside` (within the border) — image px. Found: stack
  5's bilayer strip (54 µm²), stack 6's 3–7+ layer graphite along the pieces (~130–160 µm² per piece), stack 4's wrinkles by
  the lower cut. **Against the lab's outlines** (each fitted on its piece by a turn + shift, `tools/learn_graphene_layouts.py`
  → `docs/mattg_layout_report.md`, overlays `docs/training/mattg_layers_stack<k>.jpg`): IoU 0.87–0.98 for all nine pieces;
  90–99 % of each lab outline is monolayer; the lab leaves the thicker parts out (stack 6 ≤ 1 % inside, stack 5's strip
  16 %) — so **a graphene layer's border = its monolayer**. The lab drew one end piece unmoved, the middle one piece-spacing
  away, the far end two; which end is the top layer is not in the slides (outline numbering one way in stacks 5 / 6, the other
  in 4) — ask the lab. **App**: Flake images › **Find cut pieces…** (graphene layers, also in the trace window's tool bar:
  `FlakeImagesPanel.find_cut_pieces`) → `CutDialog(texts=, by_stack=True)`: pieces in order along the flake, piece 1 → the
  lowest layer of that material by default, **Reverse**; `distribute` (how "cut", kept by Trace all) + `trace["mode"] =
  "monolayer"`, `trace["parts"]`; the trace window draws the parts dashed (red folds / thicker, orange tears) and the panel
  lists them. **Trace all** on a graphene layer (`thickness.is_graphene`) uses the pieces (`_trace_graphene`: several → the
  same-material layers without a hand-made border / with no other image, in order; one → this layer's monolayer border).
  **Check thickness** on graphene counts layers inside the border (`thickness.check_graphene` → monolayer µm² and %, each
  kind; "Use 1 layers …" writes 0.335 nm / 1 layer). **Auto design**: `graphene_layers.not_monolayer(layer)` (inside parts,
  through the image record — they follow its twist turn) are holes in `autolayout_gr.overlap_search(..., holes=)`
  (`_Layer.usable`, `_overlap_sets`): the twisted region is monolayer only, the note says how much was left out.
  **hBN by role**: the lab's bottom hBN reaches 4.0–7.9 µm past its (monolayer) twisted region all round, the top hBN
  2.7–3.8 µm; the auto design's hBN now want rings round the twisted region (`HBN_ROOM_UM`: 1, 2, 3, 4, 6, 8 µm, weights
  3, 2, 1.5, 1, 1, 1) besides the graphene (`HBN_GRAPHENE_WANT` 0.5): UStack bottom 9.1–10.1 µm, top 2.0–6.0 µm. Layouts
  (monolayer, 2 µm misalignment): lab 137 / 999 / 209 µm², UStack from a scrambled start 138 / 1065 / 219 µm² (stacks 4 / 5 /
  6), probe arms lab layout 3 / 19 / 5, UStack 3 / 20 / 4 (area ranks first). Tests: `tests/test_graphene_layers.py`
  (synthetic photo: halo, three cut pieces, a fold inside, graphite attached, a tear; the panel; the auto design's holes; the
  lab's photos when present), `tests/test_autolayout_gr.py` (lab layouts from the photos).
- (2026-12-09, user) **Graphene top hBN need not encapsulate the graphene** (it is etched away round the Hall bar anyway):
  in the graphene auto design (`autolayout_gr._place_top`, run before the bottom hBN) an insulating flake between the graphene
  and the metal top gate (`GrRoles.under_tg`; `top` = every insulator above the graphene) must lie, by the misalignment, under
  the top gate's body and under the strip of its lead until the lead is `gr.tg_exit_clearance_um` out of the graphene
  (`gr_hallbar.tg_cover_region` = body + `lead_strip`) — the one place where no graphene sticks out from it, so the gate is
  wired out without touching graphene — and otherwise covers as much graphene as it can (want: Hall bar `TBN_HALLBAR_WANT` 2,
  twisted region 1, graphene 1). The lead leaves by the shorter end; when the top hBN cannot cover that way, by the other
  (`plan_top_gate(direction=)`, `_replan`); neither → an error with both sizes. The kept window (bottom hBN) follows the lead
  chosen. Score tie-break: Hall bar under the top hBN. Notes say how much of the Hall bar / graphene each top hBN covers. The
  bottom hBN keeps holding the kept window. **The two metal gates are parallel strips, the top one over the bottom one**
  (already so by construction — the Hall bar's frame is the bottom gate's); `autolayout_gr._parallel_gates` turns a breach into
  an error, and Stage 2's metal-top-gate Check has rows "Top gate parallel to the bottom gate, over it" (longest edges of top
  gate ∩ bottom gate vs the gate, ± 2°) and "Top gate on the top hBN wherever graphene is under it" (`_gr_top_gate_rows`,
  `autolayout_gr.top_hbn_uids`). Lab layouts (report): top hBN 2.2–4.5 µm past the twisted region (no longer a target).
- (2026-12-09, user) **Top-gate lead away from the bottom gate** (`gr_hallbar.plan_top_gate`, as the lab's MATTG drawings):
  from the body's end it leaves the gate at `gr.tg_lead_exit_deg` (67.5°, lab 50–78°) until its kept strip is clear of the
  gate by the spacing, then runs straight turned `gr.tg_lead_diverge_deg` (8.5°, lab 4–26°) away from it — never parallel;
  deepened in 0.5 µm steps while that run comes within the spacing of the gate (where it widens) — until it is out of the
  graphene; both presets *pending* (measured). `kept_end` is the local u where the kept strip ends (`_cut_at_u` interpolates
  on the slanted run); `tg_terminal` lands along the last stretch. **Graphene never on the metal bottom gate**: the bottom
  hBN (every insulator below the graphene) must also hold the graphene over the gate grown by the misalignment
  (`_finish`: `on_bg`), by the misalignment; failing only that → "… would touch the bottom gate" (`_bg_touch_text`); Stage
  2 Check row "Graphene off the bare bottom gate" (`autolayout_gr.bottom_hbn_uids`). **Bottom gate horizontal in Flake
  layout**: with every flake free the whole candidate is turned (`_level`: outlines, poses, metal, chip frame → a shift
  only; twist kept); with a flake fixed by hand only drops that keep it horizontal (`_place_on_gate(level_turns=True)`),
  and a note says what a free drop would give; flakes on the chip set the frame (not levelled, noted).
  `auto_design(level_gate=False)` rates a given layout with a free drop (the report tool's lab layouts).
- (2026-12-10, user) **Draw bottom gate… needs no image**: the Draw … window (`ui/shape_window`) always shows the bond-pad
  pattern (landing, pads, markers) and, with no aligned image, opens on the device site (image box "none"); the Metal
  bottom gate card (`ebl_flow_panel.BARE_CHIP_STEPS`) hides images / alignment / flakes / bubbles (built, hidden — the
  card attributes stay bound) and says it is written on the bare chip.
- (2026-12-10, user) **MATTG batch 2 chip** bond-pad preset (the graphene test devices): layers 1/3/4 of the lab's MATTG
  `stack_1.gds` (identical in 1/4/5/6; same pad frame as the tWSe2 chip, 236 markers against 201), built in
  (`ustack/data/bondpads/mattg_batch2.*`) and a lab copy (`library/bondpads/mattg_batch2_chip/`), written by
  `tools/make_bondpad_preset.py` (`PRESETS`). Graphene metal-gate devices start on it (`ebl_flow_panel.GR_CHIP`), others on
  the lab's default.
- (2026-12-10, user) **Graphene: the twisted region from the LUT image, no layer located** (`ustack/lut.py`,
  `ui/lut_window.LutDialog`; the graphene plan steps' cards › "Twisted Region From The LUT Image"): one LUT image per step,
  50x or 100x (`FlowStep.lut` = {path, objective, transform, how, stack}). Placed (`lut.place`) as the bright-field image
  of the same frame when their edge maps agree (`same_field_score` ≥ `SAME_FIELD_MIN` 0.35: the lab's LUT is that frame at
  half resolution — lab pairs 0.62–0.80, other frames ≤ 0.07), the similarity scaled by the width ratio; else chained onto
  the finest aligned image on edge maps (`registration.align_to_image`; a 100x LUT on the 50x: 0.03 µm from the colour
  chain); after Load and every Align. Against the lab's own placement of its LUT images (KLayout sessions, stacks 1 / 4 / 5):
  0.06 / 0.23 / 0.07 µm at the device. The window: the LUT contrast-stretched (`stretched`), Find = a click
  (`find_region`: flood fill on the smoothed main channel, neighbours within the Sensitivity in grey levels — light
  fall-off passes, a layer edge stops it), Shift-click adds a piece (the bottom gate shifts every shade over it, so the part
  over the gate is a click of its own; pieces joined across `JOIN_UM` 1 µm — the edge pixels belong to neither), the
  polygon tool draws it, points edit it, "From the plan" starts from Flake layout's / the auto design's twisted region
  through `_plan_frame`. `twisted_how` = "LUT image: found / drawn / edited / from the plan…" (`ef.LUT_HOW`, kept by
  `refresh_twisted`); Generate (`gr_fit`) fits the Hall bar on it. **On the lab's images the edges between graphene layers
  are faint**: tested against the lab's Hall-bar squares, a click runs past them or stops short — the window is built for
  correcting / drawing, Find is a helper. `lut.stack_outline` (main channel over Otsu, not metal — red / blue as strong)
  = every flake: the board etch clears it when the flakes are not located (`_generate_gr`, noted). Tests: `tests/test_lut.py`.
- (2026-12-10, user report on MATTG stack 4 test: after switching from the Sihong 6-pattern substrate (site (−7000, 3500)) to
  the MATTG chip (site (0, 0)) neither the bond pads nor the aligned image showed) **Switching bond-pad presets moves what is
  on the chip** (`ebl_flow.shift_chip`, called by `EBLFlowPanel._choose_bondpads` with new site − old site): image
  alignments (+ picked pairs), outlines, twisted regions, patterns, plans, bubbles, accepted errors, found patterns, the
  finger array's centre, routes, the contact gate's reach, the graphene layout frame / bottom-gate contact end, the LUT
  placement and stack, the auto design's chip frame and the saved view; the bond-pad lead check (other leads) and the step
  findings are dropped. The canvas no longer fits to shapes more than the site radius + 1 mm from the site (the image /
  site instead); `ebl_flow.chip_offset` says how far they lie. The device's saved data was repaired once (located hBN and
  projected graphene at board etch, their copies at the bottom gate, moved by (+7000, −3500); backup kept outside the repo).
  **Auto design (graphene)**: flakes on the chip far from the bottom gate (`autolayout_gr._check_on_chip_near_gate`, none
  within 50 µm of it) → one plain error naming them, where they lie and how far from the gate, and what to do (locate them
  again / move the gate) — before, the run tried every margin and said "the twisted region is 16 × 11 µm, needs 10 µm",
  once per margin; "No layout found" now gives the reason at the smallest margin and lists the margins tried.
  **Flakes left on another chip** (devices saved before the fix — the app still running the old code saved the stranded
  data back): `ebl_flow.stranded(flow, bp, presets)` finds outlines / twisted regions / patterns more than the site radius
  + 1 mm from the chosen chip's site and the preset whose site holds them; the Bond Pads card then shows a warning and
  **Move them onto this chip** (`EBLFlowPanel.move_stranded` → `ef.move_stranded`: only what lies far away moves, by that
  preset's site → this site; aligned images and the bottom gate written here stay).
- (2026-12-10, user: "make the Hall bar as long as possible … the short side is along the back gate … a very short top
  gate") **Graphene auto design: the longest Hall bar.** Found on MATTG stack 4 test: the limit is the lab's 2 µm
  misalignment margin, not the turn — each graphene piece shrunk by 2 µm, Graphene 3 is ~12 µm wide while a Hall bar needs
  10.25 µm across the gate (gate 5 µm + the arm ends 2.6 µm beyond each edge), so no turn or placement holds more than a
  ~10 µm strip (3 probe arms, top gate 8.2 µm); 1.5 µm → 6 arms (13.4 µm), 0.5 µm → 7, 0 → 8 (17 µm). Now:
  (1) `autolayout_gr.hallbar_search` (beside `overlap_search`, the best 2 in front of its placements): for every direction
  the gate may take in Flake layout (1° steps; the gate's way in the chip frame when flakes on the chip fix it; the gate
  angle when a hand-fixed flake keeps it horizontal) each movable layer's longest strip as high as the Hall bar must be
  across the gate (`_longest_strip`, per gate-stretch height from `_gate_segments`) — the layers shifted so the strips'
  middles coincide — one placement per direction ≥ `HB_APART_DEG` (20°) apart, `HB_KEEP` (9) at most (the longest can
  fail on the top hBN: with the graphene running along the gate the top-gate lead must go far to leave it), each then
  grown to the largest overlap that keeps the strip in every layer (`overlap_search(..., must=[strip], start=shifts)`:
  coordinate ascent only over positions whose mask holds ``must``); (2) candidates rank by probe arms (and the top gate ≥ the lab's narrowest channel) before the twisted
  area (`_finish` score); (3) **longer Hall bars with less margin** (`LONGER_MARGINS` = 0.75, 0.5, 0.25, 0 × the lab's):
  after the layouts at the margin used, a layout at a smaller margin is added when it has more probe arms than every one
  before it — first note "Longer Hall bar with less margin: N probe arms (top gate L µm long) instead of M with X µm of
  margin — only if the stack is aligned to within Y µm (… stack.alignment_shift_um …)", summary "misalignment margin Y µm
  (lab X)"; never in place of the lab's margin (`GrCandidate.full_shift`). Summaries give the top gate's length
  (`_tg_length`). The attempt per margin is `_run.attempt`. `geometry.sized(reg, 0)` returns `reg.dup()` (KLayout 0.30 has
  no `Region(Region)`: a 0 µm margin crashed the graphene auto design). MATTG stack 4 test (all flakes free): 24 s. The
  lab's layouts (report; lab config, 2 µm): probe arms lab / UStack 3 / 3, 18 / 20, 5 / 6 (stack 6: 203 µm² after
  misalignment vs the lab's 209 — arms first); `test_the_lab_layouts_are_matched_or_beaten` now asks for at least the lab's
  arms, and its area only at equal arms.
  (Later 2026-12-10, user: "remove our old design scheme, completely adopt the new one"; the window showed 3 layouts with
  3 arms at the lab's margin and 3 longer ones.) **Only the longest Hall bar**: `_run.attempt` places the device layers by
  `hallbar_search` (+ the area polish) only — the largest-overlap states are used only when nothing can move or the gate
  has no stretch ≥ 5 µm; where a smaller margin holds more probe arms, the returned list is those longer layouts only (one
  per margin, each longer than the last, each with its "Longer Hall bar with less margin … stack.alignment_shift_um" note);
  the lab-margin layouts come back only when no smaller margin gains arms. `auto_design(..., longer=False)` returns the
  lab-margin layouts (the report tool and `test_the_lab_layouts_are_matched_or_beaten`). **Progress ≤ 100 %**: it went
  16 → 166 % (the placement loop divided by `STATES_KEPT` while it ran over more states, and every margin restarted the
  fractions); now each margin tried is one slot of the bar (`bar` in `_run`; a fallback margin adds a slot), the fraction
  never goes back, stays ≤ 99 % until "Done." at 100 %; the window clamps to 0–100 too.
- (2026-12-10, user) **Etches in Flake layout and the Structure tab** (every device whose steps include `board_etch` /
  `stack_etch`, `ef.ETCH_STEPS` → purposes board_etch / hallbar_etch): `ef.etch_patterns(spec, flow, view, config)` = each
  etch's exposure in the Flake-layout frame, process order — Stage 2's shapes of that step (generated or drawn, through
  `_pattern_frame`), else the graphene auto design's plan (`_planned_etch`: the Hall-bar etch = `plan["gr"]["metal"]
  ["hallbar_etch"]`, kept by `autolayout_gr._finish` since this date — older plans rebuilt from `plan["gr"]["layout"]` with
  the config —; the board etch = the flakes on the chip at that step grown by `ebl.etch_mask_overhang_um` when set, minus
  `metal["kept"]`). Flake layout › **Show etch borders** (shown only with an etch step, on by default): each exposure shaded
  lightly, board etch orange, Hall-bar etch violet (`main_window.ETCH_COLORS`, program choice), dashed when planned, below the
  flakes' lines (z 98). Structure › **Before Etch / After Etch** (`MainWindow.etch_mode`, shown only with an etch step):
  `structure_footprints(..., etched=True, config=)` → `ef.etched_footprints`: each etch removes its exposure from every
  non-metal flake on the chip at that step (`present_layers`), except where metal written before it lies above the flake
  (the metal top gate keeps the channel); metal is never etched. The title's tooltip says "after Board etch (planned), …".
  Tests: `test_etch_borders_and_the_stack_after_etch`, `test_flake_layout_and_structure_offer_the_etch`.
- (2026-12-10, user) **Structure tab bar**: left to right Before / After Etch (shown with an etch step), Separate Layers /
  Parts, the separation slider (stretches 120–320 px), Export to image…; the device name and "Show all layers" are gone (a
  legend swatch hides / shows a layer). `MainWindow.title_label` is kept hidden: its text / tooltip still record what the
  3D view shows ("with Stage 2", "after Board etch …"). Test: `test_structure_bar_holds_etch_separation_slider_and_export`.
- (2026-12-10, user: stray horizontal lines across the arms' tips and out of the top-gate lead in Flake layout) **Shapes
  with holes drawn without cut lines**: `geometry.to_polys` stores a polygon with holes as one outline joined to each hole
  by a cut (KLayout's `resolved_holes`), and every canvas drew that cut. `canvas.cut_rings(points)`: a polygon whose vertices
  repeat is merged by KLayout back into hull + holes; `rings_path` draws them (odd-even fill). Used by
  `Canvas.add_overlay_polys` (Flake layout's etch borders and metal, the EBL canvas's overlays, every drawing window) and
  `PolygonItem.paint` (editable shapes, e.g. a generated Hall-bar etch mask): only the drawing changes — the points, the
  GDS and the editing keep the one outline. Test: `test_shapes_with_holes_are_drawn_without_cut_lines`.
- (2026-12-10, user) **Any message can be copied** (`ui/copytext.py`, installed by `app.make_app`): every wrapped label,
  banner and message-box text is selectable (drag, ⌘C, right-click › Copy); every list / tree / table copies its chosen
  rows with ⌘C (cells tab-separated) and has right-click › Copy / Copy all where it has no menu of its own. A wrapped
  label that must react to clicks sets the property `no_copy`.
- (2026-12-10, user) **Auto design window**: the left column starts at 520 px (≥ 340, stretches 2 : 3 with the canvas),
  captions 160 px; `RuleLinks` wraps its links (`widgets.FlowLayout`, minimum width = the widest link) — a long row of
  links had widened the scrolled column past the window so the messages were cut, not wrapped; the "Ignore …" tick boxes
  wrap their text (`_wrapped_check`, the box's text in its `caption` property).

- (2026-12-14, user: after etch, a thin bottom-hBN strip tens of µm long far from the stack) **The kept strip under the
  top-gate lead ends where it leaves the graphene**: `gr_hallbar.plan_top_gate` sets `kept_end` where the strip itself (lead
  width + 2 × `gr.kept_around_tg_lead_um`) has no graphene under it any more, + `gr.kept_around_tg_lead_um` (`_strip_out`);
  before, it ran on until the lead was `gr.tg_exit_clearance_um` (the lab's 20 µm) out of every graphene in a band that wide.
  The lead's own length is unchanged. Plans saved before: `ef._planned_kept` rebuilds the kept window from `plan["gr"]
  ["layout"]` with `gh.kept_end_for` and the graphene where it lies now. After etch (`etched_footprints`): the planned board
  etch also carries `keep` (its kept window) — the stack is clipped to it (+ metal written before, which protects) — and
  slivers narrower than 20 nm a boolean leaves along shared edges are dropped (`_solid`). MATTG stack 4 test / Device
  2026-12-10: bottom hBN after etch ends ~1.7 µm past the graphene (was 30 µm on along the lead).
- (2026-12-14, user) **LUT image before the flakes; graphene located on it**: a step card shows "LUT Image" (load / view /
  objective / Place again; on graphene metal-gate plan steps also "Twisted region on the LUT image…") right after the
  alignment, before Flakes On The Chip, on every step where a graphene layer (`thickness.is_graphene`) is on the chip
  (`EBLFlowPanel._needs_lut`; TMD devices never). Locate flakes finds graphene layers on the placed LUT image
  (`_locate_on_lut`: the stretched main channel, then the image as loaded, the better match; `located[uid]` = {"image":
  "lut", "method": "LUT image"}), placing the LUT first when loaded but not placed; without a LUT image they are not looked
  for in bright field and the warning asks for it. Draw outline offers "LUT" in its image box (contrast-stretched; the wand
  works on it) and opens on it for a graphene layer.
- (2026-12-14, user) **Drawing a polygon closes on its first point** (every canvas, draw tool; as in PowerPoint): with ≥ 3
  points, the cursor within `Canvas.SNAP_CLOSE_PX` (10 screen px) of the first point snaps onto it (a ring marks it) and a
  click there closes the outline; double-click / Enter still close.
- (2026-12-14, user) **Several flakes chosen → drawn one after the other**: Draw outline with several rows chosen opens on
  the lowest; the window's footer says "Layer i of n" with ‹ Previous layer / Next layer: <name> › (blue once this one has
  an outline; `OutlineDialog.set_flakes`, `queue`). **Delete / Backspace** in the drawing windows removes the chosen shape(s)
  when no point is selected (`Canvas.deletePressed` → Draw … `delete_shape`, Bubbles › Draw / edit… `delete_selected`, Draw
  outline `clear`); with points selected it deletes the points as before. Tests: `tests/test_draw_and_lut_locate.py`.

- (2026-12-14, user) **A flake drawn at a step, then deleted, goes back to its traced border**: `ef.sync_layout_from_chip`
  keeps, the first time a chip shape replaces a flake's traced border, the border and its image's place
  (`spec.stage2[ef.BEFORE_CHIP][uid]` = {outline, image: `IMAGE_PLACE_KEYS`}); when the flake has no outline on the chip at
  any step any more (Clear / Delete), the border and the image's place come back (Flake layout, Flake images, Structure; its
  plan follows the border as before) unless it was traced again by hand meanwhile. Borders replaced before 2026-12-14 have
  no record (they stay).
- (2026-12-14, user) **Section descriptions behind an ⓘ**: `widgets.fold_descriptions` (run by `modernize`) turns a wrapped
  label of role "hint" right under a section title (`cardTitle`) into a small ⓘ next to the title (`style.InfoIcon`: its
  text in a box while the mouse is on it — `style.InfoPopup` (2026-12-16, user: Qt's tooltip ran past the app's right border): wrapped, at most 320 px wide, moved left / above so it stays inside the window and the screen); a card whose body starts with such a label puts it in the card's ⓘ. `Card(title,
  hint)` shows the hint as that ⓘ (before: an invisible tooltip on the title). The labels are hidden, not deleted. Status
  lines (roles muted / faint) stay visible — write a static description with role "hint", a status with "muted" / "faint".
  The step card no longer repeats the step's blurb (it is the card's ⓘ).

- (2026-12-16, user: Device 2026-12-10 — the bottom gate at −32° to the planned top gate in Structure) **Planned graphene
  metal follows the real bottom gate**: the auto design planned with the gate level in Flake layout (`plan["gr"]
  ["chip_frame"]`); the bottom hBN was then located on the chip turned 32° against that plan, and the flakes on the chip set
  Flake layout's frame, so the real gate came out turned while the plan's top gate did not. `ef.plan_to_view`: plan metal
  (layout frame as planned) → chip through the plan's frame → layout through the current frame (`_gr_plan_frames`), so it
  lies on the real bottom gate as it would be written; used by `layout_patterns` (Flake layout's metal, Structure),
  `_planned_etch` / `_planned_kept` (chip ↔ layout by the current frame) and the Structure centring. A stack found turned
  against the plan leaves the plan's arms off the graphene: run the auto design again (the flakes on the chip stay fixed).
- (2026-12-16, user) **Deleted chip shapes, devices from before 2026-12-14**: a flake whose border is still the chip's
  (`trace["how"] == "chip"`), with no chip outline any more and no kept border, is traced again from its own image
  (`thickness.retrace_from_image`: graphene → its monolayer piece (`graphene_piece`: the piece its trace named, else its place
  among this material's layers, else the largest); else the recorded seed, else the best candidate; `image_to_design` =
  `canvas.image_transform` without Qt), in `ef.sync_layout_from_chip(spec, flow, config)`. `adopt_identified` also drops the
  copies (`IDENTIFIED_LATER`) whose source outline is gone. On Device 2026-12-10: Graphene 2 back to piece 2 of its photo
  (360 µm², was the 4-point drawn shape); Top hBN / Graphene 2's stale copies at the bottom-gate step dropped.
- (2026-12-16, user: Auto trace on Graphene 2 traced a piece of glue at the photo's edge) **Auto trace on a graphene layer**
  takes its monolayer piece of the image (`graphene_piece`; Next candidate = the next piece) — the colour tracer finds no
  monolayer at all (one candidate on that photo: the glue). `imaging.flake_candidates` puts a candidate widest where the field
  edge cuts it off (its seed — the distance-transform peak — on the edge: most of it lies outside the photo) after the
  others (`edge` key); a graphite strip running across the field is widest inside it and keeps its place (lab tracing
  benchmark unchanged).

- (2026-12-20, user) **Twisted region from the LUT → graphene outlines off the EBL canvas**: `EBLFlowPanel.set_twisted_from_lut`
  adds `flake:<uid>` of every graphene layer (`thickness.is_graphene`) to `hidden` (and drops them from `shown_plans`) when a
  region is set (found / drawn / edited / from the plan); clearing it ticks them again. Ticking one by hand in Layers shows it
  as before; saved with `Flow.ui["hidden"]`. Test: `tests/test_lut.py::test_graphene_hall_bar_from_the_lut_alone`.

## 3. Layout of the repository

```
UStack/
  AGENTS.md  README.md  requirements.txt  run_ustack.command  run_ustack.bat
  config/            materials.csv, rules.json, layers.json (lab configuration, see §5)
  docs/device_structures.md   research notes + citations for the 4 templates
  citations/citations.txt     every paper / lab document cited or checked (templates, optics, methods)
  library/           user data (USTACK_HOME overrides): templates/ (lab templates), devices/<name>/
                     spec.json, images/, stage2/<step>/{<step>.gds,<step>_spec.json,<step>_report.md}
  tools/make_builtin_templates.py   regenerates ustack/data/templates/*.json (edit templates HERE)
  tools/make_icons.py               draws ustack/assets/UStack_mark.png, UStack_icon_1024.png
  tools/trace_benchmark.py          tracer on the lab's flake images → docs/trace_benchmark.md (seeds: trace_benchmark_seeds.json)
  tools/learn_lab_designs.py        measures the lab's GDS designs → docs/wse2_design_report.md
  tools/make_bondpad_preset.py      writes the built-in bond-pad preset from the lab's session
  tools/registration_benchmark.py   alignment / flake location on the lab's session → docs/registration_benchmark.md
  tools/debris_training.py   contact sheets of candidates on the lab's images → labels (debris_labels.json) → data/debris_examples.json
  tools/thickness_training.py fits the camera response / NA of the colour model on the lab's flake images → docs/thickness_training.md
  tools/learn_graphene_designs.py measures the lab's MATTG batch 2 drawings → docs/mattg_design_report.md, ustack/data/gr_bottom_gate.json
  tools/mattg_registration.py aligns the MATTG stage images to their chips → docs/mattg_registration.md
  tools/learn_graphene_layouts.py the lab's labelled photos + MATTG2.pptx: layers identified, layouts vs the auto design → docs/mattg_layout_report.md
  docs/training/     overlays written by the two tools
  tests/             pytest; fixtures/make_fixtures.py builds a SYNTHETIC bond-pad GDS (not lab data)
  ustack/
    config.py        LabConfig, Rule, Material, GdsLayer, MissingItem/MissingValues, apply_answers
    model.py         DeviceSpec (schema ustack.device/1), Layer, Q (value+provenance), MetalPart,
                     HallBar params, Requirement, FUNCTIONS, CONTACT_SCHEMES, FAMILIES, PATTERN_FIELDS
    templates.py     list/load built-in + lab templates, new_device_from, save_as_template, build_from_scratch
    validation.py    validate_stage1 → Report[Issue]; apply_spec_answers; structured_summary
    flakes.py        flake_list (only from a valid report; design size + stacking shift on every side)
    autoconfig.py    configure(spec, config, apply) → ConfigureResult(changes, missing, report)
    geometry.py      KLayout Region helpers in µm (DBU 1 nm): booleans, sizing, DRC helpers
    hallbar.py       HallBar geometry (local frame → placed), Terminal, lead_path
    imaging.py       OpenCV: load_image, prepare_trace/trace_mask/detect_flake/flake_candidates/auto_trace,
                     segment_colors, marker squares, defect_candidates
    lab_designs.py   KLayout session reader (image px ↔ chip) and measurements of the lab's own GDS designs
    devices.py       rename / delete a saved device (folder + paths in its spec)
    bondpads.py      bond-pad presets (GDS + role → layer, device site, region, pad lead tips; multi-pattern files, the default,
                     a device's own file); data/bondpads/ built in
    fingers.py       finger array: FingerParams (presets), FingerArray (local u/v frame), fit_finger_array,
                     contact_gate_comb, gate_contacts, electrodes (+ finger_terminals), check_pattern
    router.py        electrode router: A* on a grid round hard / soft obstacles, taut straight pieces, round joints
    debris.py        bubbles / cracks / stray flakes in the aligned images (candidates, features, k-NN on labelled examples)
    optics.py        thin-film colour model of graphite / hBN on SiO2/Si (transfer matrix, NA cone, camera) → material + thickness
    thickness.py     Check thickness of a traced flake, stray-flake material, the lab's material corrections (uses optics + imaging)
    cancel.py        per-thread stop request (Abort) polled by the auto design and the finger generators
    autolayout.py    Flake layout › Auto design: staged placement of the traced flakes (FFT correlation search, beam + backtracking)
    lut.py           graphene LUT images: placed by the bright-field image of the same frame, the twisted region by a click, the stack outline
    graphene_layers.py graphene layer count per pixel (light corrected), the cut pieces of one monolayer, monolayer borders + folds
    autolayout_gr.py Auto design for graphene with metal gates: largest twisted region (any layer count), drop on the gate, hBN
    ebl_flow.py      Stage 2 workflow state (Flow/FlowStep in spec.stage2["flow"]), STEPS, present_layers,
                     twisted_region, design→chip projection of traced flakes, generate/check, export_step/export_merged
    registration.py  image ↔ chip alignment (low mag to the bond-pad GDS, chaining higher mags) and locating
                     traced flake outlines in an aligned image
    alignment.py     Similarity (px→chip µm, y flipped), fit_similarity (Umeyama), auto_align (RANSAC-like)
    gds_io.py        read_polygons (flattened), layers_in, lead_tips, write_gds (layers from config)
    stage2.py        (classic step's core, UI removed 2026-11-23) StepInputs, place_hall_bar, design_step, assign_tips (used by the router)
    ebl_steps.py     the EBL step kinds, a device's steps (DeviceSpec.ebl_steps), default_steps from the stack, metal parts without a step
    gr_hallbar.py    graphene with metal gates: the 1D Hall bar fit (arms, top gate, lead), kept window, etches, contact terminals
    scene3d.py       Qt-free 3D scene (footprints + log-scaled heights) for the preview
    assistant.py     Claude Messages API call (urllib) or offline keyword parser → Draft
    app.py, __main__.py   entry point (`python -m ustack`)
    data/templates/  built-in templates (generated JSON)
    assets/          app mark and icon
    ui/
      style.py       VENDORED from "AFM data viewer/afm_style.py" (house style; see §8)
      widgets.py     ComboChevron, modernize, row(), NumberField (empty = None), dialogs helpers, CheckDelegate (readable ticks on selected rows), PickTree (Shift/Ctrl-click toggles a row)
      main_window.py MainWindow (frameless), LibraryPanel (right-click rename/delete), Stage 1 flake-layout logic
      flake_images.py FlakeImagesPanel (side tab: upload, Trace all, layer visibility) + TraceDialog (trace window)
      configure_window.py ConfigureProblemsDialog (errors + editable values behind them, values still needed)
      viewer.py      ImageViewerDialog (one image, zoom/pan, scale bar)
      stack_panel.py layer list (drag reorder) + selected-layer form
      panels.py      PatternPanel (incl. Source / drain style), CheckPanel, IssueList
      ebl_flow_panel.py Stage 2 tab: bond-pad preset, step list, per-step card, merge & export
      outline_window.py OutlineDialog (Stage 2 › Draw outline: a flake's chip outline over an aligned image)
      align_window.py AlignDialog (Stage 2 › Manual alignment: frame handles, auto scale, pick / fit pairs)
      debris_window.py DebrisDialog (each step card › Draw / edit… bubbles, cracks, stray flakes; corrections → training examples)
      lut_window.py  LutDialog (graphene step cards › Twisted region on the LUT image…: find by click, draw, edit)
      copytext.py    app-wide: wrapped labels / message boxes selectable, ⌘C and right-click Copy on every list
      issue_popup.py IssuePopup (an error's red circle: Close / Change rule… / Accept)
      auto_design_window.py AutoDesignDialog (Flake layout › Auto design…: options, background run, candidates, Apply)
      save_gds.py    SaveGdsDialog / ask_save_path (Export GDS…, Export to image…: the device's folder or another, the file name)
      ebl_steps_editor.py EBLStepsEditor (template editor) / EBLStepsDialog (Stage 2 › Edit steps…)
      canvas.py      QGraphicsView canvas in µm (y up): ImageItem, PolygonItem (editable), tools
      stack3d.py     QPainter 3D stack view (drag = rotate at any elevation — from below the layers are drawn top → bottom with
                     their bottom faces, side faces culled by sign(cos el); right/middle drag or trackpad two-finger scroll = move
                     (`pan`), wheel / pinch = zoom; "Separate Layers" = gaps up to 1.5× the stack height in z only, x–y scale fixed; x–y scale bar in the bottom-right corner above the hint line; shapes of a layer painted far → near, layers never interpenetrate in height)
      dialogs.py     MissingValuesDialog, RulesDialog (Edit mode, presets tab), PresetsTable/PresetsDialog,
                     AssistantDialog, ConfigureDialog
      new_device.py  NewDeviceDialog: from a template (+ Edit Template step), built from scratch, or from a description
      template_editor.py TemplateEditor (widget: layers, rules, 3D preview) + TemplateEditorDialog (Library › Edit template)
```

Core modules (everything outside `ui/`) import without Qt; tests exercise them directly.

## 4. Data model essentials

- `DeviceSpec.layers` is **bottom → top**; layer 0 must be the substrate.
- Every number is a `Q(value, source, suggested, suggested_source, note)`. `source` ∈ user,
  template, literature, measured, auto, assistant, material. The program never overwrites a `user`
  value. `Q.suggest()` makes a placeholder-only value.
- Metals: `Layer.metal_parts` = list of `MetalPart(metal, thickness Q)` in deposition order; must
  match the material's `components` in materials.csv (e.g. `Au/Cr` → Cr; Au).
- `Layer.role` tags template-specific layers: `bottom_hbn`, `middle_hbn`, `top_hbn`, `tg_hbn`,
  `tmd`, `graphene`, `prepattern_contacts`. Family rules look layers up by role.
  `validation.assign_roles` fills missing roles from position (assistant drafts, Configure).
- Sources: `user` and `assistant` (numbers the model wrote from the request) are never changed by
  the program; `auto` values are Configure's and are recomputed by the next Configure.
- `Layer.outline` (µm, Stage 1 design frame) replaces nominal width×length in checks/3D.
  Stage 2 outlines are in **chip µm** in `StepInputs.outlines[uid]` (list of polygons).
- `Layer.image` = {path, um_per_px, angle_deg, x, y, opacity, visible, mirror}: px→µm is
  `X = s·R(θ)·[x·(±1), −y] + (x0, y0)` (see `ui/canvas.image_transform`).
- `spec.hall_bar.params` (HALL_BAR_FIELDS): W, L (first→last probe centre), n pairs, arm width,
  arm length, S/D extension. `spec.pattern_params` (PATTERN_FIELDS): top-gate / contact-gate /
  split-gate geometry, asked for when a step needs them.
- `spec.stage2.steps[]` records every exported step (inputs incl. transforms and outlines, as-built
  Hall bar, placement, routes, patterns, DRC). `spec.stage2.hall_bar_placement` lets the next step
  reuse the placement ("From the previous step").
- `MissingItem.key` namespaces: `rule:<id>`, `layer:<purpose>`, `default:<name>#<sub>`,
  `spec:<uid>.<field>`, `spec:<uid>.metal.<metal>`, `spec:hall_bar.<k>`, `spec:pattern.<k>`,
  `spec:gate.<uid>`, `trace:*` (an action, not a value).

## 5. Configuration files

`rules.json` → `rules{id: {value, unit, kind(min|max|bool|range|info), severity, status,
applies_to[tags], description, source{doc, section, quote}}}` and `defaults{}` (metal stacks from
the Fab Manual, microscope µm/px). Tags: `all`, `graphene`, `rhombohedral`, `tmd`, and family ids
(`config.FAMILY_TAGS`). A rule whose status is pending/literature still runs; its findings say so.
`layers.json` → purpose → {layer, datatype, name, status, source, reference_only}.
Known purposes: align_marks 3/0, board_etch 7/0, contacts 8/0 (pending, from the Fab Manual);
hallbar_etch, etch_windows, top_gate, bottom_gate, prepattern_contacts, contact_gates, split_gates,
ref_flakes, ref_defects (missing).

`defaults.design.thickness_nm` (per `material:function`) and `defaults.design.metal_nm` (per
`material:function:metal`) hold the lab's design thicknesses for Configure; they start empty and
fill as Configure asks. Metal stacks use the Fab Manual defaults (`metal.contacts_1d`,
`metal.top_gate`) first when the material matches.

Still **missing** (ask the lab, do not guess): `stack.alignment_shift_um` (stacking misalignment,
used by the flake list and Configure), `stack.substrate_breakdown_field_MV_per_cm`,
`ebl.defect_clearance_um`, `ebl.contact_overlap_um`, `ebl.etch_mask_overhang_um`,
`ebl.board_etch_keep_margin_um`, `ebl.etch_window_size_um` (defined, not used yet — windows are drawn
by hand), `xu.middle_hbn_max_thickness_nm`, `stack.hbn_breakdown_field_MV_per_cm` (optional),
and the missing GDS layers above. (The lab has since entered some of these in its own config/ —
read the file, not this list.)

## 6. Algorithms worth knowing

- **Validation** (`validation.validate_stage1`): structure (substrate, device layer, function vs
  material category), values (thickness / layer count / lateral size / metal thicknesses / twist /
  Hall bar), electrostatics (dielectric between every conducting gate and the device; encapsulation;
  SiO2 breakdown from the doped-Si gate limit; hBN field if gate limits given), family rules (Xu,
  Mak, graphene 1D-contact rules, Ju), requirements. Nominal sizes assume centred flakes; traced
  outlines are used when present.
- **Configure** (`autoconfig.configure`): roles → thicknesses (lab design values / Fab Manual
  defaults) → Hall bar (electrode targets, gate margin max(shift, spacing), clearances
  beyond-BG / contact-to-graphite, contact overlap) → flake sizes (device = Hall-bar footprint,
  graphite gate = probe span + margin, hBN covers all) → Stage 2 gate geometry → validate. Missing
  inputs come back as `MissingItem`s; validation's own missing physics choices are added. Every
  ratio / margin multiplier comes from `config.preset(...)`. S/D extension: straight, bent
  (leg + arm/2 + spacing) or, for `auto`, the larger of the two. Mak (pre-patterned + bent): channel
  = k_w·arm, BG = channel + 2g (+ extra under a TG), bottom hBN = BG + margin, gap W = bottom hBN +
  2·shift, device = (L + 2·S/D) × (W + 2·`pt_overlap_um`), electrode length = overlap + 2g.
- **Bent S/D** (`hallbar.HallBar.sd_style == "bent"`): legs of width `leg_w` (W; the arm width for
  pre-patterned electrodes) flush with the channel ends, S to +y and D to −y, `arm_l` long; the S/D
  terminals sit at the leg tips. `stage2.design_step` with style `auto` places the straight bar,
  and if a traced BG exists and the gated fraction is < 0.99 (or nothing fits) places a bent copy
  and keeps it when it gates more. The TG lead avoids the source leg; contact gates cover the legs
  (no end bands). The as-built style is stored with the placement for later steps.
- **Two-column electrodes** (validation): electrodes separated from the device by other layers are
  fine only with bent S/D, if the device is wider than each layer in between and every conducting
  layer in between fits the gap with spacing (`contact_not_touching`, `gate_in_gap`). Stage 2:
  electrodes laid before the BG must not touch it at all (`finger_bg`, `finger_bg_gap`).
- **Placement** (`stage2.place_hall_bar`): grid × angle search (3° steps, then refined) of the Hall
  bar body inside usable = device layers ∩ encapsulating hBN − (defects ⊕ clearance); for 1D
  contacts each terminal's contact box must lie ≥ `ebl.device_etch_beyond_bg_um` outside the BG.
  Score = (fraction of the probe span over BG∩TG, margin level). Manual and previous-step placements
  bypass the search.
- **Leads** (`stage2.route`): every terminal (Hall-bar ends, gates) leaves straight (≥ 2 lead
  widths), escapes the device keep-out, then goes straight to a pad tip; tips are assigned by an
  order-preserving DP around the device (no crossings in a radial fan-out). Gate leads go on the
  gate's own layer.
- **Metal top gate** (`stage2.design_step`): body = channel × `tg_length` only (graphene under
  metal survives the Hall-bar etch, so a gate over the arms would join them); its lead leaves through
  the widest gap between probe arms (`_tg_exit`, ≥ spacing to every arm and the S/D contact) and
  ends `tg_overhang` past the graphene. The Hall-bar etch mask follows the gate. Fails with a
  message if no gap is wide enough (dimensions are never changed).
- **Back gate**: any traced `bottom_gate` layer (graphite or a pre-patterned metal; the Trace card's
  "From GDS" copies a bond-pad GDS layer's shapes near the site as an outline) counts for placement,
  beyond-BG and gating checks; `channel_not_gated` warns when the probe span is not over it.
- **DRC** (`stage2.check_step`): KLayout width (projection metrics, ≥80° corners ignored, 2 nm grid
  tolerance) and space checks per metal layer (hard min = error, target = warning), metal overlaps
  and gaps between metal layers on the same stack level (this step against the as-built metal of earlier
  steps and the planned metal of later ones: `ref_contacts`, `ref_top_gate`, …), arm spacing, contact–graphite distance, terminals beyond BG, contacts touch
  graphene, defects, board etch keeps the graphene (and is larger), etch windows on top-hBN only,
  metal TG width / reaching beyond graphene / lead start off the graphene, Xu middle-hBN margin + contact gate
  never on TMD, fingers vs BG, Mak TG ⊂ BG, nothing written on alignment markers, unrouted leads.
- **Alignment** (`alignment.auto_align`): pairs of image squares × pairs of GDS squares with matching
  size ratio propose a similarity; best = most squares matched within side/3; refined on all
  matches. Needs the device site when every site has identical markers.
- **Flake tracer** (`imaging`, v0.4; tuned on the lab's 18 WSe2 batch-1 flake images, see
  `docs/trace_benchmark.md`): bilateral smoothing → CIELab (L 0–100) → substrate colour = main
  colour of the image *border*, refined by a quadratic fit (illumination fall-off removed). From the
  click (median 9×9): *whole flake* = farther than max(4σ, 0.35·contrast) from every background
  colour; *this colour* = closer to the click than half-way to every competing colour. The
  background set grows with the dominant colour of a ring around the region (a flake on a flake).
  Open r=2, a coarser open r=6 decides connectivity (cuts necks to neighbours), close r=2, holes
  filled, polygon at 0.12 % of the perimeter. `flake_candidates`/`auto_trace`: one seed per region
  of a k-means colour class, scored √area × centre weight, ×0.6 per field edge touched,
  ÷contrast for monolayers (`prefer='faint'`). `tolerance=` keeps the v0.3 flood-fill wand.
  Mean click stability 0.99 (v0.3: 0.79); auto pick right on 18/18 images. Weak spot: dark-field
  images where the edge is a soft gradient (worst click 0.8).
  **Tape residue** (v0.5, user report on Stack 1 top hBN: residue has thin-hBN colours): whole-flake
  mode, bright field only, `_drop_residue` — region minus the clicked colour (within half its
  contrast) → pieces (open r=3); a piece is dropped when its outer border is softer than
  `residue_sharp` (0.6) × the clicked colour's border (peak gradient / contrast) AND its interior is
  textured (gradient 75th pct > `residue_flat` 0.9 ΔE/px). Sharp-edged thick rims / wedges and
  uniform terraces are kept. On the 18 images only Stack 1 top hBN (residue hook + halo removed,
  IoU 0.988 with the old trace) and Stack 4 top hBN (IoU 0.997) change. `params={"residue": False}`
  switches it off.
- **Flake images**: Trace all / opening Trace flake… on an untraced flake → `imaging.auto_trace`
  (faint seed for thin graphene/TMD device layers; Trace all always whole-flake mode) → the image is shifted so the border's centroid is the design origin, unless the image
  was moved in Flake layout (`image["placed"]`). `image["trace"]` records how/mode/seed.

- **Finger array** (`fingers.fit_finger_array`): rasterise the twisted region in the array's local
  frame (step = pitch / an integer ≈ 0.05 µm), erode by the pair strip (finger width ×
  (gap + 2·min_overlap)), then for every angle (2°, refined 0.25°), pitch phase and gap position the
  longest run of consecutive valid positions = the pair count; ties → largest edge distance (then
  most central). Verified with KLayout booleans. Shapes are built in the local frame, merged, then
  rotated once (no grid slivers); the fan piece has square ends and a convex-hull joint.
- **Flow steps** (`ebl_flow.generate`): Hall bars = fit + fingers; contact gate = comb (one tooth per
  finger — every finger, source / drain too since 2026-11-22 — bus beyond the outer tooth); electrodes = one group at a time
  (`ELECTRODE_GROUPS`, see §2 2026-11-19): leads from the finger landing points (along the finger to its far end),
  from the comb bus ends (`stage2.assign_tips`, tips used by the other groups excluded), and `gate_contact` per gate;
  all routed together by `router.route_nets` (§2, 2026-11-20), each ending in its landing square.
- **Flakes in Stage 2**: located outlines keep the design outline's vertex order, so
  `ebl_flow.fit_design_to_chip` (Procrustes with optional reflection) maps the Flake-layout frame to
  the chip and `project_flakes` places the flakes not located (dashed). Steps inherit outlines from
  the previous step.
- **Chip → Flake layout** (v0.5, user request): flakes identified at a step (`ebl_flow.IDENTIFIED_HOW`: located, or
  that outline moved / edited with the traced border's vertex count) update the design frame —
  `ebl_flow.orientation_from_chip`: rigid fit (rotation ± reflection, scale 1) of each traced border onto its chip outline;
  reference = the lowest identified flake already placed in Flake layout (else the lowest identified); every other
  identified flake gets T_ref⁻¹ ∘ T_i applied to its outline and image (`_image_after`, image marked placed). Shapes and
  sizes are never changed; unidentified flakes keep their place relative to the reference. Needs ≥ 2 flakes. Runs after
  Locate (before `project_flakes`) and on `EBLFlowPanel.set_outline` with how in IDENTIFIED_HOW; record in
  `spec.stage2["orientation"]` {step, reference, layers{uid: turned_deg, moved_um, mirrored, changed}}; the 3D stack
  (Structure) and Flake layout redraw from the outlines. The spec's twist angles (user values) are not touched.
- **Planning the device layers** (v0.5, user request: Hall bars are written on the BG before the TMD
  halves are dropped): `FlowStep.plan` uid → {cx, cy, angle}; `ebl_flow.planned_outline` = the traced
  border (design frame) turned about its area centroid and moved to (cx, cy) — shape and size never
  changed; `default_plan` = bond-pad site (+ the design-frame centroid if the image was placed in
  Flake layout); `apply_plan` writes `outlines` (located how = "planned") and, while
  `twisted_how ∈ {"", PLAN_HOW}`, the twisted region = overlap. A planned outline dragged whole moves
  its plan (`translation_of`); reshaped, it leaves the plan. The planned twisted region is not
  editable on the canvas (it follows the layers). Panel: "Plan from flake images", list with a
  rotation slider per layer (`plan_sliders`), canvas `polygonSelected` ↔ row.
- **Canvas outlines** (`Canvas.drag_outlines`, on for the EBL canvas and the outline window): pointer
  press within 6 screen px of an editable outline's line selects it (handles appear) and drags it whole
  (`PolygonItem.begin_move/move_to/end_move`). **Draw outline** = `ui/outline_window.OutlineDialog`
  (an aligned step image in chip µm, the outline editable, wand on that image, "From the traced
  border"); edits go through `EBLFlowPanel.set_outline`.
- **EBL view** (`Canvas.trackpad_gestures`): wheel events with pixelDelta / a scroll phase pan (Ctrl =
  zoom), NativeGesture zoom / rotate; `set_view_rotation` (transform = rotate·scale(m, −m), centre
  kept), `rotationChanged` ↔ the "View rotation" slider + reset under the canvas. QPinchGesture is not
  grabbed: Qt also turns native twists into pinch gestures (double handling, seen in a test). Not
  tried on a real trackpad (offscreen tests with synthetic events).
- **Registration** (`registration.py`, built and benchmarked on the lab's session —
  `docs/registration_benchmark.md`): coarse-to-fine NCC template matching over angle × scale ×
  translation. Low magnification ↔ bond-pad GDS on gradients of a learned metal map vs. the rendered
  layers 3/0 + 4/0 (not layer 5: fingers under flakes break it); finer images chained onto the
  previous one (band-pass Lab) and re-fitted on the GDS. Error at the device vs. the lab's KLayout
  alignment: 5x 0.2 µm, 10x 0.4–0.5, 20x 0.07–0.85 (Stack 3's session matrix itself is 0.66 off a
  similarity), chained 100x 0.07–0.08 µm; ~19 s for four images. Flakes: oriented chamfer matching
  of the traced border (360°, mirror, ±4 % scale), robust to partial cover; score ≥ 0.45 and margin
  ≥ 0.10. In the panel 20x and finer images, within 150 µm of the site (finest first; a graphite
  strip longer than the 100x field is found at 20x); Locate first aligns images loaded since the last
  Align (user report: a 50x added to an aligned 5x was ignored), and with no ≥ 20x image aligned it
  falls back to the 5x / 10x images and says the outlines are coarse (Stack 1 top hBN: 5x 1.4 µm,
  10x 0.2 µm off the 100x result). Found on Stack 1/3: bottom/top hBN, back gate,
  top gate (not always); not found: middle hBN and WSe2 (faint, covered) — drawn by hand.
  `ebl_flow.project_flakes` carries other flakes only if they were placed in Flake layout
  (`image["placed"]`) and the located ones agree with it to `PROJECTION_MAX_RMS_UM` (3 µm).
- **DRC spacing** (`geometry.space_violations`) now uses projection metrics and ignores corners
  ≥ 80°, like the width check (a rotated comb's inner corners were false errors).

## 7. Testing

`python -m pytest -q tests` (see the count in the last run; `test_fingers_flow.py` = finger fit (count,
angle, no shrinking), DRC-clean shapes at any angle, bond-pad presets, design→chip projection, every
step generated → exported → merged GDS read back, the Stage 2 panel (generate, edit on the canvas,
flakes carried to the next step, classic step), the measure tool; `test_registration.py` = alignment and
flake location (synthetic + the lab's session); `test_tracing.py` = synthetic tracer cases + the
lab's 18 flake images (click stability, auto pick; skipped without `WSe2 device training/`);
`test_lab_designs.py` = GDS design analysis (synthetic + the lab's session); `test_devices_ui.py` =
rename/delete, issue parameters, Configure problems window, Flake images upload → 3D, Stage 2
viewer/trash; `test_configure.py` covers Configure on all four
templates, the twisted trilayer, user values kept, a configured device through Stage 2, the Mak
two-column electrodes, presets and the field of view; `test_stage2.py` the BG strip that bends the
S/D; `test_ui_smoke.py` New device / Save device / scale bar / Rules Edit / presets): config statuses and persistence, the 4 templates,
validation rules (Xu, breakdown, requirements, no substitution, no shrinking), flake list, assistant
parser, spec round-trip, Hall-bar geometry, marker detection + alignment on a synthetic image,
wand, full Stage 2 graphene run (generate → DRC clean → export → GDS layers read back), defect
detection, "does not fit" reporting, and an offscreen UI smoke test. Tests copy the **seed config**
`tests/fixtures/config_seed/` (the configuration as seeded, before the lab entered values; presets
come from `config.PRESET_DEFAULTS`) to a temp dir — never the live `config/`, which the lab edits.
When you add a rule to `config/rules.json`, add it (as seeded) to the seed too. Values tests enter
are marked `# TEST VALUE` and never reach the real config.

UI screenshots: set `QT_QPA_PLATFORM=offscreen`, build `MainWindow`, `window.grab().save(...)`.
Wait ~400 ms after switching tabs (they cross-fade).

## 8. Style (UAnalysis house style)

`ustack/ui/style.py` is a copy of `AFM data viewer/afm_style.py` with a few edits: module docstring,
ImportError text, `ASSET_DIR` (→ `ustack/assets`), settings key `("Uri Lab", "UStack")`, About text
/ menu label, the `USTACK_PANELS` env var, a `redo` icon (mirrored `undo`) and the `addPoint` / `selectPoints` / `arrowDown` / `help` / `scissors` icons in `_SVG`, `InfoIcon` (Card's hint as an ⓘ), and
`setup_application` installs its three app-wide event filters once per application (`app._ustack_filters`; every call
stacked three more — the full test suite slowed to hours and once crashed). To pick up a newer UAnalysis style, copy the file
over and re-apply these edits. Use its widgets (`Card`, `Panel(kind=…)`, `button(...)`,
`TabWidget`, `ComboBox`, `CheckBox`, `Slider`, `Banner`, `Pill`, `label(role=…)`) and call
`widgets.modernize(root)` after building a panel (frames fields, adds combo chevrons). One navy
accent, 3 px corners, 26 px control rows, title-case section titles, no shadows.

## 9. Known limitations / next steps

- **Graphene 1D Hall bar (2026-12-07)**: no graphene outlines exist for the lab's MATTG devices, so the fit is validated only
  against the lab's own Hall-bar squares (more arms fit there than the lab drew in stacks 1, 4). Arms have one width and a
  uniform pitch (bent only round bubbles); the lab's electrodes widen away from the device, UStack's keep one width; the
  board-etch check windows (the lab's small kept square marked "T") are not drawn; `stack.board_etch_keep_contains_device`
  (approved: keep the whole graphene) contradicts this process — Check reads it as "keeps the whole Hall bar" (ask the lab).
  The graphene auto design (2026-12-08) does not know where the lab actually dropped each stack on the gate (not in the
  slides) and does not yet use the twisted region's quality (bubbles in the stack) — only its size and (2026-12-09) whether it
  is monolayer. Layer counting (2026-12-09) is tuned on three 100x bright-field photos of graphene on 285 nm oxide
  (`CAMERA_GAIN`); other objectives / cameras / oxides are untested; a flake that fills the whole field has no substrate to
  fit the light on. Non-monolayer parts are used by the auto design only — Stage 2's twisted region (chip outlines) does not
  subtract them yet.

- **Finger array (v0.5)** reproduces the lab's design in its main lines (two columns, comb, gate
  contacts, electrodes) but simpler: one fan piece per finger ending in a short stub (the lab's fingers have one
  or two bends), every finger contacted (the lab leaves fingers the flake does not reach floating —
  here only fingers over the twisted region are drawn), one comb per column, leads are straight to
  the pad tips (they cross and bunch; DRC reports it). The measured presets are *pending*.
- The fit only looks at the twisted region; it does not prefer the back-gate direction (a warning
  says when the BG does not cover the channel).
- The configured 100x field of view (143.28 µm wide, approved by the user) is ~1.9 % larger than
  what the lab's own KLayout alignments give for 6000-px 100x images (0.02343 µm/px → 140.6 µm).
  Reported to the user; the user confirmed 143.28 µm (measured in the microscope, 2026-11-18).
- Only the Hall bar. Add a pattern type by: a geometry class like `hallbar.HallBar` (terminals,
  body), its params in `model`, a branch in `stage2.design_step`/`place_hall_bar`, its checks.
- Contact-gate and split-gate shapes are simple bands/regions. The Mak two-column electrodes are
  the Hall-bar probe arms plus the bent S/D legs (one finger per terminal); other finger counts or
  shapes need their own parameters.
- Finger-array electrodes are routed (`router.py`, 2026-11-20). The classic graphene step's leads (`stage2.route`) are
  still straight two-segment routes whose crossings / spacing are reported, not avoided.
- Classic step only: Stage 1 flake outlines are not carried into it (the v0.5 workflow projects them).
- Alignment-mark clearance rules ("leave clearance for 2 of 12", outer sets), local capacitance,
  stitching patches and scanning-probe rules from the DRC doc are not encoded.
- Etch windows are drawn by hand (`ebl.etch_window_size_um` unused).
- Undo / redo (v0.5): `MainWindow` keeps JSON snapshots of the whole spec (the Stage 2 flow lives in
  `spec.stage2`); `spec_changed` starts a 0 ms timer, so one operation = one step; Ctrl/⌘+Z,
  Ctrl+Y / Ctrl(⌘)+Shift+Z, buttons at the top right. Not undone: config/ edits (rules, presets,
  layers), files written (exports), the classic Stage 2 panel's own inputs. History resets when another
  device is opened or created. (Save writes `library/devices/<name>/spec.json`; right-click › Rename
  moves the folder.)
- Classic step only: 5x/20x/50x images are not aligned (the v0.5 workflow aligns every magnification).
- The Claude model id defaults to `claude-opus-5-5`; override with `USTACK_CLAUDE_MODEL`.

## 10. Open questions for the lab (ask the user)

0. (Answered 2026-11-18: pitch; 5/6/7 are the suggested output layers.) Still open: approve the measured finger /
   comb / electrode presets (Rules › presets, group *Finger array*).

1. The missing rule values and GDS layers in §5.
2. Confirm the Xu middle-hBN rule interpretation (middle hBN encloses the TMD with ≥ 1 µm margin).
3. Which bond-pad GDS layers hold the alignment markers and the leads to connect to (the app asks
   per file); marker size convention (`pos 10` / `pos 20` in the EBPG notes).
4. Mak layout: settled by the user (two electrode columns, BG in the gap; see §2). Open: whether
   the Configure presets for it (device overlap onto each electrode = 2 × spacing, electrode length
   = overlap + 2 × gate margin) match the lab's practice.
5. Whether Ti/Pd (Mak contact/split gates), Pt without adhesion (Xu) and Ti/PdAu should be added to
   / approved in `materials.csv`.
6. Whether "spacing between Hall bars ≥ 0.8 µm" means arm-to-arm spacing (as implemented) or
   spacing between separate Hall bars on one flake.
7. The lab-design measurements (`docs/wse2_design_report.md`): which become presets/rules for a
   finger-array pattern (layers 5/6/7: answered, suggested output layers).
8. (Answered 2026-11-18: 143.28 µm, measured.)
