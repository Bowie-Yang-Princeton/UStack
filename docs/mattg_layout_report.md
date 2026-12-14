# MATTG batch 2: the lab's graphene layers and flake layouts, and UStack

Written by `tools/learn_graphene_layouts.py` from the lab's labelled flake photos (`Gr device training/Layer OM Image/Stack k/`: the cut monolayer graphene, the top hBN, the bottom hBN) and the lab's layouts of the same photos (`Gr device training/2026-09-26/MATTG2.pptx`: the photos placed and turned over each other, the three graphene pieces drawn at their stacked places). Scale = the 100x field of view (143.28 µm). Misalignment used: 2 µm (`stack.alignment_shift_um`).

## 1. The graphene layers found in the photos

`ustack/graphene_layers.py` counts the graphene layers of every pixel (light corrected over the field; contrast ÷ the monolayer's, split half-way between the thin-film model's levels), splits the cut monolayer into its pieces and gives each piece its **monolayer border** (folds, thicker graphite and tears left out). Each piece is compared with the outline the lab drew for it, fitted on it by a turn and a shift.

| stack | piece | monolayer (µm²) | not monolayer | IoU with the lab's outline | lab's outline on monolayer | of the 2+ layer parts inside the lab's outline |
|---|---|---|---|---|---|---|
| 4 | 3 (lab's outline 1) | 451 | tear / wrinkle 5 µm² | 0.87 | 90 % | — |
| 4 | 2 (lab's outline 2) | 365 | tear / wrinkle 7 µm² | 0.96 | 98 % | — |
| 4 | 1 (lab's outline 3) | 799 | tear / wrinkle 24 µm² | 0.95 | 95 % | — |
| 5 | 1 (lab's outline 1) | 2464 | tear / wrinkle 2 µm², bilayer (fold) 1 µm², 4 layers 1 µm² | 0.97 | 98 % | 23 % |
| 5 | 2 (lab's outline 2) | 1397 | none | 0.98 | 99 % | — |
| 5 | 3 (lab's outline 3) | 2104 | bilayer (fold) 54 µm², tear / wrinkle 4 µm², 3 layers 4 µm² | 0.95 | 98 % | 16 % |
| 6 | 1 (lab's outline 1) | 496 | 3 layers 148 µm², bilayer (fold) 26 µm², tear / wrinkle 3 µm² | 0.93 | 93 % | 1 % |
| 6 | 2 (lab's outline 2) | 687 | 7+ layers (graphite) 137 µm², 3 layers 54 µm², 6 layers 32 µm², bilayer (fold) 7 µm², tear / wrinkle 4 µm² | 0.94 | 97 % | 1 % |
| 6 | 3 (lab's outline 3) | 511 | 6 layers 25 µm², 7+ layers (graphite) 15 µm² | 0.92 | 95 % | 0 % |

Overlays: `docs/training/mattg_layers_stack<k>.jpg` — the graphene photo with each piece's monolayer border (green, numbered along the flake), its bilayer folds / thicker graphite (red) and tears (orange), and the lab's outline moved back onto its piece (magenta).

## 2. The layouts

The lab's layout rebuilt from the images: each piece's monolayer border (and its non-monolayer parts) placed where the lab drew it; the hBN photos traced and placed as on the slide, each by its label. **Twisted region** = overlap of the monolayer of all three pieces; *after misalignment* = the overlap of the pieces each shrunk by the misalignment — what the auto design maximises. **UStack** starts from the pieces as they lie in the photo, moved 45–60 µm apart, both hBN turned and moved, and keeps the twist (shift only).

| stack | lab: twisted region (after misalignment) | UStack (after misalignment) | probe arms: lab layout / UStack | bottom hBN past the twisted region: lab / UStack (µm) | top hBN past it: lab / UStack (µm) | time |
|---|---|---|---|---|---|---|
| 4 | 260 µm² (137) | 259 µm² (138) | 3 / 3 | 4.0 / 5.4 | 2.7 / -1.0 | 20.2 s |
| 5 | 1283 µm² (999) | 1352 µm² (1065) | 19 / 20 | 7.9 / 9.5 | 3.8 / 2.9 | 110.9 s |
| 6 | 350 µm² (209) | 339 µm² (203) | 5 / 6 | 7.8 / 9.5 | 3.3 / -1.0 | 30.8 s |

Overlays: `docs/training/mattg_layout_stack<k>.jpg` — left the lab's layout (graphene pieces thin grey, the monolayer twisted region filled green, bottom hBN blue, top hBN magenta), right UStack's (with the bottom gate orange, the top gate light blue, the arms black and the window the board etch keeps green).

## Findings

- **The lab's graphene outlines are the monolayer of each cut piece.** UStack's pieces match them (IoU column); 90–99 % of each lab outline lies on monolayer and the lab leaves the folds and thicker graphite out (stack 6's 3–7+ layer graphite along the pieces' side: ≤ 1 % inside the lab's outlines; stack 5's 54 µm² bilayer strip: 16 %).
- **Order along the flake:** in every stack the lab drew one end piece where it was cut, the middle piece one piece-spacing away and the far end two — the pieces were picked up one after another along the flake. The slides do not say which end is the top layer (the lab's outline numbering runs one way in stacks 5 and 6, the other in stack 4); UStack gives piece 1 to the lowest graphene layer by default and Find cut pieces › Reverse turns it round.
- **Twisted region:** counted on monolayer only, the lab's layouts are close to the largest overlap the pieces allow; UStack from a scrambled start puts the longest Hall bar first (user, 2026-12-10): at least the lab's probe arms (stack 6: 6 against 5, for slightly less twisted region after misalignment), and at equal arms the lab's twisted region or slightly more (the twist kept); layouts with a smaller misalignment margin and more arms are offered after them, labelled.
- **hBN (by role, from the labelled photos):** the lab's bottom hBN reaches 4.0–7.9 µm past the twisted region all round, its top hBN 2.7–3.8 µm. The bottom hBN holds the window the board etch keeps and every graphene part over the metal bottom gate (user, 2026-12-09: the graphene never touches the gate), and wants rings round the twisted region (`autolayout_gr.HBN_ROOM_UM`, the near ones most): UStack's reaches the lab's except stack 5 (7.0 vs 7.9 µm — the graphene along the gate pulls it there). The lab's layouts are rated with a free drop on the gate (`level_gate=False`); UStack's own are turned whole so the gate is horizontal in Flake layout. The top hBN (user, 2026-12-09) need not encapsulate the graphene: it lies under the whole top gate and under its lead until the lead is out of the graphene (`gr_hallbar.tg_cover_region`, by the misalignment) and otherwise covers as much graphene as it can (the Hall bar most) — so its reach past the twisted region is not a target any more.
