# D5 construction: claims checked against the raw tables (novel.csv, folded.csv, stress_test)
* novel.csv: 2200 ProteinMPNN designs, each with `toxin_hit` and `max_identity_d1`.
  - toxin hit: 2000 / 2200 = 90.9 %  -> "91 %"
  - max identity to a D1 sequence >= 0.30: 2186 / 2200 = 99.4 %  -> "99 %"   (>= 0.25: 99.8 %)
  - strict filter (no toxin hit AND identity < 0.25): 0 designs; with < 0.30: 0 designs  -> "removed every design"
* folded.csv: 132 folded designs: toxin hit 120 (90.9 %), identity >= 0.30: 119 (90.2 %).
* The 92 shipped designs (data/splits/dataset5/stress_test.csv) are all in folded.csv:
  - toxin hit 82 / 92 = 89.1 %  -> "89 %"
  - identity to closest D1 sequence: min 0.250, median 0.368, max 0.434  -> "median 0.37, range 0.25 to 0.43"
  - identity >= 0.30: 89 / 92
* build_report.json holds the thresholds (BLAST e-value 1e-3, pLDDT >= 70, TM >= 0.5, 12 folded per parent, 10 parents, 92 designs).
  The novelty filter was disabled (`no_novelty_filter: true`).
* blast/d1.tsv and blast/toxin.tsv are the raw BLAST hit tables behind identity and toxin_hit.
