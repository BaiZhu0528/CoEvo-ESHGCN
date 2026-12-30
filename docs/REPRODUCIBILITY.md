# Reproducibility notes

One final model workflow is provided. Joint training and student refinement
are stages of the same method. The matched HGCN reference remains available
through the same CLI.

The model, layers, data code, baseline engine and joint-training engine are
unchanged. Model definitions, checkpoint format, training hyperparameters,
masked loss, validation-only selection, three student sample seeds, fixed
ensemble coefficient and metric calculations are preserved.

New runs retain their own validation-selected ratio. For exact archived
reproduction, pass `--mode locked` during student refinement, and
`--mode locked --reference-dir <authorized-city-reference-folder>` during
evaluation. The latter requires the original private `protocol.json` and
`val_summary.csv` for that city; validation is checked before the test split
is evaluated. The private reference files, datasets, weights, predictions
and logs are not distributed with this source tree.

`python run.py self-check` checks the CPU training and metric primitives,
not a full GPU/data reproduction. See README.md for environment, data,
commands and attribution.
