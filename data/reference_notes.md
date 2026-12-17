# Reference predictions

TargetP 2.0 non-plant and DeepLoc 2.0 high-throughput. Run date 2026-12-06.

Primary pool: non-mTP. Rank each pool separately.

Whole HPA benchmark: 1,717 proteins, 196 positives.

Whole eligible pool with DeepLoc scores: 1717 proteins, 196 positives.

Focused non-mTP pool with valid calls and DeepLoc scores: 1635 proteins, 128 positives.

Missing TargetP calls: 0. Missing DeepLoc scores: 0.

Recompute counts if your eligible pool changes. No missing prediction is a negative. HPA was the independent benchmark in the DeepLoc 2.0 paper. Overlap with other training or pretraining data has not been ruled out.

DTU web servers, short output. All 1,717 sequences were submitted in full with original ENSP identifiers. DeepLoc used the Fast option. The default call comes from the reported Localizations field. Preserve the returned score and use a fixed tie rule. No individual HPA labels were sent. All returned IDs match the supplied FASTA and input hashes. This does not verify internal tool preprocessing or resolve uncertain isoforms.
