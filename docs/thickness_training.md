# Thickness from colour: fit on the lab's flake images

Written by `tools/thickness_training.py` (user, 2026-11-24). Model: `ustack/optics.py` (thin-film interference,
285 nm SiO2 on Si, the objective's light cone, a colour camera), fitted on 19 labelled colour groups of the lab's
bright-field flake images ('WSe2 device training/Layer OM Image'; materials from the file names; no measured thicknesses).

The images are 100x; the lab's NA for it (`optics.na_100x`) is 0.9. Fitted: illumination fill
**0.85** (effective NA 0.765), camera lightness gain **1.25**, chroma gain **1.55**, hue turn
**2°** (presets `optics.illumination_fill`, `optics.camera_*`, status *pending*). Right material (both
materials compared, as for stray flakes): **19 / 19** (objective 45.2). "Margin" = how much worse the wrong
material fits (ΔE; ≥ 3 = sure). A traced flake of a stack layer is compared with its own material only (Check thickness,
2026-11-25).

| image | label | share | flake RGB | substrate RGB | best graphite | best hBN | margin | result | right |
|---|---|---|---|---|---|---|---|---|---|
| Stack 1/Stack 1 Bottom hBN.png | hbn | 1.00 | (72, 134, 191) | (125, 134, 139) | 16.1 nm, ΔE 4.3 | 10 nm, ΔE 0.8 | +3.5 | hBN ~10 nm | yes |
| Stack 1/Stack 1 Middle hBN.png | hbn | 0.77 | (97, 138, 179) | (135, 143, 137) | 15.7 nm, ΔE 3.7 | 8 nm, ΔE 0.5 | +3.2 | hBN ~8 nm | yes |
| Stack 1/Stack 1 Middle hBN.png | hbn | 0.23 | (107, 136, 166) | (135, 143, 137) | 16.4 nm, ΔE 8.3 | 6 nm, ΔE 2.0 | +6.2 | hBN ~6 nm | yes |
| Stack 1/Stack 1 Top hBN.png | hbn | 1.00 | (8, 222, 210) | (135, 144, 140) | 34.8 nm, ΔE 14.9 | 161 nm, ΔE 4.2 | +10.7 | hBN ~161 nm | yes |
| Stack 1/Stack 1 graphite back gate.png | graphite | 0.62 | (88, 76, 152) | (130, 138, 138) | 8.7 nm, ΔE 1.8 | 8 nm, ΔE 32.6 | +30.9 | graphite, ~26 layers (~9 nm) | yes |
| Stack 1/Stack 1 graphite back gate.png | graphite | 0.29 | (66, 70, 143) | (130, 138, 138) | 9.0 nm, ΔE 4.6 | 8 nm, ΔE 32.4 | +27.8 | graphite, ~27 layers (~9 nm) | yes |
| Stack 1/Stack 1 graphite top gate.png | graphite | 0.66 | (108, 70, 133) | (134, 140, 131) | 4.7 nm, ΔE 1.6 | 6 nm, ΔE 36.9 | +35.3 | graphite, ~14 layers (~5 nm) | yes |
| Stack 1/Stack 1 graphite top gate.png | graphite | 0.34 | (95, 59, 126) | (134, 140, 131) | 5.4 nm, ΔE 2.6 | 6 nm, ΔE 40.8 | +38.3 | graphite, ~16 layers (~5 nm) | yes |
| Stack 1/WSe2 Stack 1 cutted.png | wse2 | 1.00 | (110, 111, 138) | (131, 139, 139) | 1.3 nm, ΔE 5.2 | 4 nm, ΔE 8.9 | — | 4-layer graphene (~1.3 nm) | — |
| Stack 3/Stack 3 Middle hBN.png | hbn | 0.77 | (111, 138, 167) | (134, 143, 139) | 16.8 nm, ΔE 9.8 | 5 nm, ΔE 2.3 | +7.5 | hBN ~5 nm | yes |
| Stack 3/Stack 3 Middle hBN.png | hbn | 0.23 | (96, 134, 172) | (134, 143, 139) | 16.1 nm, ΔE 4.7 | 7 nm, ΔE 2.3 | +2.4 | hBN ~7 nm (graphite, ~48 layers (~16 nm) fits almost as well) — uncertain | yes |
| Stack 3/Stack 3 Top hBN.png | hbn | 0.99 | (14, 227, 219) | (133, 143, 140) | 34.8 nm, ΔE 15.3 | 161 nm, ΔE 2.5 | +12.7 | hBN ~161 nm; the colour also fits 32 nm | yes |
| Stack 3/Stack 3 graphite back gate.png | graphite | 1.00 | (99, 66, 140) | (136, 142, 139) | 5.4 nm, ΔE 0.8 | 7 nm, ΔE 38.6 | +37.8 | graphite, ~16 layers (~5 nm) | yes |
| Stack 3/Stack 3 graphite top gate.png | graphite | 1.00 | (105, 70, 137) | (137, 143, 134) | 5.0 nm, ΔE 0.9 | 6 nm, ΔE 38.2 | +37.2 | graphite, ~15 layers (~5 nm) | yes |
| Stack 3/WSe2 Stack 3 uncutted.png | wse2 | 1.00 | (115, 116, 142) | (134, 144, 141) | 1.3 nm, ΔE 5.1 | 4 nm, ΔE 9.2 | — | 4-layer graphene (~1.3 nm) | — |
| Stack 4/Stack 4 Middle hBN.png | hbn | 0.71 | (123, 141, 159) | (132, 142, 139) | 0.7 nm, ΔE 9.4 | 2 nm, ΔE 2.2 | +7.2 | hBN ~2 nm | yes |
| Stack 4/Stack 4 Middle hBN.png | hbn | 0.29 | (110, 130, 150) | (132, 142, 139) | 0.7 nm, ΔE 9.6 | 3 nm, ΔE 3.2 | +6.4 | hBN ~3 nm | yes |
| Stack 4/Stack 4 Top hBN.png | hbn | 0.99 | (32, 231, 228) | (136, 143, 136) | 32.2 nm, ΔE 17.1 | 29 nm, ΔE 4.8 | +12.3 | hBN ~29 nm; the colour also fits 160 nm | yes |
| Stack 4/Stack 4 graphite back gate.png | graphite | 1.00 | (115, 83, 132) | (134, 141, 139) | 3.0 nm, ΔE 1.2 | 6 nm, ΔE 26.7 | +25.6 | 9-layer graphene (~3.0 nm) | yes |
| Stack 4/Stack 4 graphite top gate.png | graphite | 0.78 | (105, 70, 137) | (136, 142, 133) | 5.0 nm, ΔE 1.1 | 6 nm, ΔE 38.0 | +36.9 | graphite, ~15 layers (~5 nm) | yes |
| Stack 4/Stack 4 graphite top gate.png | graphite | 0.22 | (93, 59, 133) | (136, 142, 133) | 6.0 nm, ΔE 3.0 | 7 nm, ΔE 43.3 | +40.3 | graphite, ~18 layers (~6 nm) | yes |
| Stack 4/WSe2 Stack 3 uncutted but naturally split.png | wse2 | 1.00 | (98, 92, 116) | (116, 119, 115) | 1.7 nm, ΔE 4.8 | 4 nm, ΔE 9.8 | — | 5-layer graphene (~1.7 nm) | — |

WSe2 rows are not labels for this model (neither graphite nor hBN): they show how near a TMD comes to each.

Limits: no thickness in this set was measured (AFM), so the thicknesses are the model's; the hBN colours repeat about
every 140 nm (the alternatives are listed); flakes on other flakes are not modelled.
