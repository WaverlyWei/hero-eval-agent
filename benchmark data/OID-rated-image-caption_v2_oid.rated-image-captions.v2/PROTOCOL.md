# Evaluation Notes

## Glossary

- **silver labels** — the plentiful operational labels (crowd / vendor / model), of varying reliability.
- **gold labels** — the scarce, trusted reference labels.

## What we understand about this evaluation

- **What we want to estimate:** the rate of "1"
- **Silver labels:** multiple labelers, reliability varies
- **Gold labels:** the trusted reference — but scarce
- **Main estimation concern:** both — bias and precision
- **Item features / covariates:** yes, we have features
- **Historical rounds:** yes, historical rounds exist

## Dataset facts

- items: 7150 · with a silver label: 7150 · with a gold label: 7150
- silver values: MODEL_0, MODEL_2, MODEL_3, MODEL_1 · gold values: 1, 0.375, 0.5, 0.625, 0.75, 0.875, 0.25, 0.125
- current silver–gold agreement (where both exist): 0/7150 (0%)