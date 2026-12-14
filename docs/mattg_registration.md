# MATTG batch 2: stage images aligned to the chip

Written by `tools/mattg_registration.py`. Every magnification of a stage is placed with `registration.align_images` on the stack's GDS (markers 3/0, bond pads 4/0, the pre-patterned bottom gate 2/0; scale from the 100x field of view, 143.28 µm). Error = distance at the device between UStack's placement and the lab's own (KLayout session) where it has one.

| stage | stack | images placed | 100x placed by | 100x score | error at the device vs the lab (µm) | time |
|---|---|---|---|---|---|---|
| 1 dropped on the bottom gate (2026-09-28) | 1 | 5x, 10x, 20x, 50x, 100x | chain+gds | 0.44 | 20x 0.21, 100x 0.03 | 25 s |
| 1 dropped on the bottom gate (2026-09-28) | 4 | 5x, 10x, 20x, 50x, 100x | chain | 0.92 | 20x 0.19, 100x 0.12 | 28 s |
| 1 dropped on the bottom gate (2026-09-28) | 5 | 5x, 10x, 20x, 50x, 100x | chain+gds | 0.66 | 20x 0.26, 100x 0.02 | 26 s |
| 1 dropped on the bottom gate (2026-09-28) | 6 | 5x, 10x, 20x, 50x, 100x | chain+gds | 0.64 | 20x 0.30, 100x 0.04 | 30 s |
| 2 after the board etch (2026-10-06) | 1 | 5x, 10x, 20x, 50x, 100x | chain+gds | 0.53 | no lab placement | 28 s |
| 2 after the board etch (2026-10-06) | 4 | 5x, 10x, 20x, 50x, 100x | chain+gds | 0.66 | no lab placement | 31 s |
| 2 after the board etch (2026-10-06) | 5 | 5x, 10x, 20x, 50x, 100x | chain+gds | 0.69 | no lab placement | 35 s |
| 2 after the board etch (2026-10-06) | 6 | 5x, 10x, 20x, 50x, 100x | chain+gds | 0.68 | no lab placement | 35 s |
| 3 after the top gate (2026-10-12) | 1 | 100x | gds | 0.48 | no lab placement | 9 s |
| 3 after the top gate (2026-10-12) | 4 | 5x, 50x, 100x | chain+gds | 0.63 | no lab placement | 19 s |
| 3 after the top gate (2026-10-12) | 5 | 5x, 50x, 100x | chain+gds | 0.68 | no lab placement | 20 s |
| 3 after the top gate (2026-10-12) | 6 | 50x, 100x | chain+gds | 0.64 | no lab placement | 12 s |
| 4 finished: Hall-bar etch and contacts (2026-10-19) | 1 | 5x, 50x, 100x | chain+gds | 0.30 | no lab placement | 18 s |
| 4 finished: Hall-bar etch and contacts (2026-10-19) | 4 | 5x, 50x, 100x | chain+gds | 0.31 | no lab placement | 18 s |
| 4 finished: Hall-bar etch and contacts (2026-10-19) | 6 | 5x, 50x, 100x | chain+gds | 0.33 | no lab placement | 18 s |

Overlays (the lab's patterns of every step on the aligned finest image, by stage): `docs/training/mattg_reg_stack<k>_<stage>.jpg` — bottom gate orange, board etch green, top gate blue, Hall-bar etch magenta, electrodes yellow.
