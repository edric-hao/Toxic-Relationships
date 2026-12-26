| task | split | n | positives | % positive | mean length |
|---|---|---|---|---|---|
| pft | train | 524 | 256 | 48.9 | 338 |
| pft | val | 102 | 56 | 54.9 | 309 |
| pft | test | 99 | 50 | 50.5 | 306 |
| virulence | train | 1382 | 691 | 50.0 | 411 |
| virulence | val | 272 | 140 | 51.5 | 381 |
| virulence | test | 274 | 141 | 51.5 | 415 |
| peptide_tox | train | 5748 | 1636 | 28.5 | 32 |
| peptide_tox | val | 639 | 182 | 28.5 | 31 |
| peptide_tox | test | 1126 | 320 | 28.4 | 32 |
| signal_peptide (D4, rebuilt) | train | 1269 | 583 | 45.9 | 397 |
| signal_peptide (D4, rebuilt) | val | 272 | 125 | 46.0 | 426 |
| signal_peptide (D4, rebuilt) | test | 271 | 124 | 45.8 | 397 |
| c_sp_masked (C1, rebuilt) | train | 1229 | 564 | 45.9 | 372 |
| c_sp_masked (C1, rebuilt) | val | 262 | 120 | 45.8 | 366 |
| c_sp_masked (C1, rebuilt) | test | 262 | 120 | 45.8 | 377 |

C1 mean length is lower than D4 because the first 40 residues are removed. The other controls (C2 to C5) and the homology-aware D3 are unchanged; their sizes are in data/provenance/controls_report.json.
