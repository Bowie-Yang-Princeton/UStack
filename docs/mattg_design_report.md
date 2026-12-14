# MATTG batch 2 designs (graphene, metal gates, 1D Hall bar)

Measured by `tools/learn_graphene_designs.py` from the lab's four drawings in `Gr device training/MATTG Batch 2 100826/KLayout_4_devices_FIXED` (stack_1/4/5/6.gds), layer meanings as the user stated them on 2026-12-07. Local frame: u along the bottom gate, v across it. Every number is a measurement of the lab's drawing; the presets made from them are *pending* until the lab approves them (Rules › presets, group *Graphene 1D Hall bar*).

## Layers

| file | board etch | top gate | Hall-bar etch | electrodes | layer 9 |
|---|---|---|---|---|---|
| stack_1 | 7 | 5 | 6 | 8 | the kept region (= hole of the board etch) |
| stack_4 | 5 | 7 | 6 | 8 | the kept region (= hole of the board etch) |
| stack_5 | 5 | 6 | 7 | 8 | the kept region (= hole of the board etch) |
| stack_6 | 5 | 6 | 7 | 8 | 19.9 µm² box at the top-gate lead's end (14.1 µm² on the gate, no electrode) |

Layer 1 landing area, 2 bottom gate, 3 markers, 4 bond pads in all four. The bottom gate (layer 2) is identical in all four files: 170 µm long along x, 8 µm wide for u < 0.0 µm and 5 µm beyond; its electrode lands on the wide end (u = -120 µm).

## Per drawing

| | stack 1 | stack 4 | stack 5 | stack 6 |
|---|---|---|---|---|
| probe arms + S/D | 8 + 2 | 7 + 2 | 10 + 2 | 8 + 1 |
| arm width (µm) | 0.85 | 0.74 | 0.75 | 0.75 |
| pitch at the ends (µm) | 1.81 / 1.85 | 1.51 / 1.69 | 1.66 / 1.62 | 1.63 / 1.80 |
| arms bent | 8 | 7 | 5 | 5 |
| arm end past the gate (µm) | 3.59 / 4.39 | 2.29 / 2.17 | 2.06 / 2.77 | 2.00 / 1.78 |
| gate width at the device (µm) | 8 | 5 | 8 | 8 |
| top gate width (µm) | 5.90 | 3.62 | 3.38 | 2.63 |
| top gate inside the gate (µm) | 0.88 / 1.23 | 0.75 / 0.62 | 0.82 / 3.80 | 4.42 / 0.95 |
| top-gate lead | −u, 0.96 µm wide, 68 µm | −u, 2.56 µm wide, 62 µm | +u, 1.16 µm wide, 18 µm | +u, 1.22 µm wide, 28 µm |
| electrode on the top gate | 6.2 µm² | none | 1.5 µm² | none |
| electrode on an arm end | 1.19 µm wide, 0.98 µm along | 1.04 µm wide, 1.05 µm along | 1.06 µm wide, 1.12 µm along | 1.12 µm wide, 1.06 µm along |
| serration | 3 teeth, 0.29 µm apart, 0.22 µm deep | 3 teeth, 0.23 µm apart, 0.22 µm deep | 3 teeth, 0.26 µm apart, 0.18 µm deep | 2.5 teeth, 0.26 µm apart, 0.20 µm deep |
| Hall-bar square past the arms (µm) | top 2.0, bottom 2.6, left 1.6, right 3.6 | top 0.7, bottom 7.2, left 8.3, right 0.8 | top 0.5, bottom 1.9, left 1.7, right 5.0 | top 2.2, bottom 1.0, left 0.7, right 3.1 |
| square past the kept region (µm) | 0.47 | 0.00 | 0.43 | — |
| board etch | 27 pieces, 16216 µm², farthest 237 µm | 18 pieces, 10412 µm², farthest 275 µm | 7 pieces, 5060 µm², farthest 162 µm | 22 pieces, 3600 µm², farthest 249 µm |
| electrodes | 20, spacing near the device 0.41–4.69 µm | 17, spacing near the device 0.33–1.32 µm | 24, spacing near the device 0.46–5.57 µm | 18, spacing near the device 0.44–0.57 µm |

## Presets made from them (pending)

| preset | median | range | measured on |
|---|---|---|---|
| `gr.strip_width_um` | 0.757 | 0.62–0.93 | 33 probe arms of the four drawings |
| `gr.strip_pitch_um` | 1.757 | 0.84–3.51 | neighbouring probe arms, at their ends |
| `gr.serration_depth_um` | 0.221 | 0.00–0.31 | 65 serrated ends |
| `gr.serration_pitch_um` | 0.263 | 0.14–0.34 | teeth of one end |
| `gr.tg_inside_bg_um` | 0.85 | 0.62–0.95 | smaller inset of each drawing's top-gate band |
| `gr.tg_overhang_um` | 0.186 | 0.12–0.25 | top gate past the outer arm, at the end without the lead (stacks 5, 6; in stacks 1, 4 it stops before the bent outer arm) |
| `gr.tg_width_target_um` | 2.632 | 2.63–5.90 | the narrowest top gate (channel) of the four |
| `gr.tg_lead_width_um` | 1.188 | 0.96–2.56 | four leads |
| `gr.kept_around_tg_lead_um` | 1.667 | 0.85–1.80 | (kept strip − lead width) / 2, stacks 1, 4, 5 |
| `gr.hb_square_margin_um` | 0.724 | 0.47–1.62 | Hall-bar etch square past the arms, its closest side |
| `gr.square_beyond_kept_um` | 0.429 | 0.00–0.47 | Hall-bar square past the kept region (area / perimeter), stacks 1, 4, 5 |
| `gr.contact_width_um` | 1.09 | 1.04–1.19 | electrode width over the arm end |
| `gr.electrode_width_um` | 0.925 | 0.79–1.02 | electrode width 2 µm out from the arm ends, median per drawing |
| `gr.tg_contact_overlap_um` | 3.883 | 1.30–6.46 | electrode along the top-gate lead (stacks 1, 5; 4 and 6 have none) |
| `gr.bg_contact_overlap_um` | 9.842 | 9.27–11.70 | electrode along the bottom gate's wide end (stacks 1, 5, 6) |

## Against the lab's rules

* Electrode over the arm end: 1.055 µm along it (0.98–1.12) — `ebl.contact_overlap_um` (approved, 1.0 µm) agrees.
* Arm end past the bottom gate: 2.228 µm (1.31–4.56); with the 1.0 µm overlap the contacted end starts ~1.2 µm from the gate. `ebl.device_etch_beyond_bg_um` (pending, 1.5 µm, from the DRC notes for Liqiao's devices) asks 1.5 µm: UStack follows the rule (arm ends 2.5 µm past the gate) — confirm which the lab wants.
* `stack.board_etch_keep_contains_device` (approved: the board etch keeps the whole graphene layer) does not hold in these designs: the board etch keeps only a window inside the graphene; the Hall-bar etch then removes the rest of it inside the window. In this workflow Check reads it as "the kept region holds the whole Hall bar".
* Electrode spacing near the device goes down to ~0.33–0.46 µm (below `ebl.electrode_spacing_target_um` 0.8, above `ebl.contact_spacing_min_um` 0.4 in three of four).

## How UStack uses them

See `ustack/gr_hallbar.py` (docstring): bottom gate = this built-in shape at the bond-pad site; arms fitted on the twisted region over the gate (as many as fit, uniform pitch, bent round bubbles); top gate as wide as the region allows; lead out of the graphene; kept window; Hall-bar etch = square − arms; electrodes routed from the arm ends.

## Reproduced by UStack

Each chip generated step by step (bottom gate → board etch → top gate → Hall-bar etch → contacts) with the lab's own Hall-bar square as the twisted region (no graphene outlines exist; the lab drew its squares with margins, so more arms can fit than it used), on a temporary copy of the lab's configuration; values it does not hold are stand-ins for this report only: gr.twisted_margin_um = 0, gr.tg_exit_clearance_um = 1, electrodes.pad_landing_um = 10, ebl.etch_mask_overhang_um = 1, ebl.contact_overlap_um = 1, ebl.defect_clearance_um = 0.5 (where unset). Overlays: docs/training/mattg_generated_<stack>.jpg (lab's drawing thin, UStack's filled).

| stack | lab: arms / channel | UStack, rule 1.5 µm: arms / channel / electrodes routed / Check errors | UStack, 1.0 µm (the drawings' practice) |
|---|---|---|---|
| stack_1 | 8 / 5.90 µm | 13 / 3.80 µm / 30 of 30 / 0 | 13 / 3.80 µm / 30 of 30 / 0 |
| stack_4 | 7 / 3.62 µm | 13 / 3.20 µm / 28 of 30 / 3 | 13 / 3.20 µm / 28 of 30 / 3 |
| stack_5 | 10 / 3.38 µm | 6 / 6.20 µm / 16 of 16 / 0 | 11 / 3.20 µm / 26 of 26 / 0 |
| stack_6 | 8 / 2.63 µm | 8 / 6.20 µm / 20 of 20 / 0 | 8 / 6.20 µm / 20 of 20 / 0 |
