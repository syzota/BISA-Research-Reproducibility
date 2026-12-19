# BISA research reproducibility package

Companion materials for *Evaluating and Adapting Heterogeneous Pretrained Classification Pipelines for Local Waste Bank Images*.

## Scope
240 local images, 208 shared-category images, 59 recorded physical groups (51 shared), and 2,160 HTTP measurements. This archive supports reproduction of statistical analysis and lightweight adaptation from saved features; it does not reproduce image acquisition or full backend inference without original photographs, checkpoints and service code. Physical-group identity is not exhaustively verified.

## Reproduce
Use Python 3.12 in a virtual environment. Install `pip install -r requirements.txt`. From the repository root:

```sh
python BISA_Consistency_Final/check.py
python BISA_Reviewer_Audit/paired.py
python BISA_FinalIdentity/run.py
python BISA_FinalIdentity/repeat.py
```

The first command verifies saved metrics and recalculates HTTP confidence intervals. The last two refit local logistic heads from archived feature arrays and overwrite derived outputs. Exact floating-point results may vary by dependency version; dependencies are not a fully pinned original environment. The primary fold assignment uses deterministic class-wise group balancing; repeated partitions use seeds 42–61. Prediction codes 0–4 correspond to cardboard, glass, metal, paper, plastic; 5 denotes Outside_5. Indonesian reference labels are Kardus, Kaca, Logam, Kertas, Plastik, Residu. `runs(1).csv` retains original labels, not reconciled labels. The sensitivity folder contains historical baseline scoring, not primary estimates. Use the physical-group HTTP interval in BISA_Consistency_Final, not nominal-object intervals.

## Access and rights
Original local photographs are not included; request access from the corresponding author subject to permission and privacy review. Third-party photographs and model weights are not redistributed. See PROVENANCE.md. No blanket open-source or data license is asserted pending author approval. Before public release, obtain coauthor/data-owner approval, review feature-sharing rights, and confirm journal anonymity requirements. This is a release candidate, not a published repository.
