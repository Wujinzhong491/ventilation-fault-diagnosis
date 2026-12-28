# Mine ventilation network fault diagnosis

Version 2.0.2

## Reproduce the results

Use Python 3.10. Keep all six files together. The scripts read `study_data.zip` automatically and remove the temporary copies when they exit. Run the following commands in the repository directory.

```bash
python -m pip install numpy==2.2.6 pandas==2.3.3 scipy==1.15.3 scikit-learn==1.6.1 torch==2.5.1 optuna==4.8.0 joblib==1.5.3 openpyxl==3.1.5
python analysis.py verify
python analysis.py summarize
```

Verification checks the data, partitions, predictions and four fixed CNNs. The summary command writes tables to `Recalculated/`. Neither command trains models.

## Data and scripts

`data.xlsx` contains 10,000 simulated observations. Columns A and B give the fault branch and resistance change (N·s²/m⁸). E1–E10 give branch airflow (m³/s). The corrected workbook matches the stored experiment inputs after preprocessing. Run `python analysis.py prepare` to reproduce the six arrays.

The paths below refer to files inside `study_data.zip`. Use `inputs/sample_index.csv` to match Excel rows to `global_index`. The fixed reference uses the original stratified 80/10/10 split with seed 42. The grouped experiments use `inputs/grouped_partitions.csv` and, where applicable, `inputs/inner_folds.csv`. Model settings are in `inputs/selected_configurations.csv`.

| Results | Records in `results/` | Command |
|---|---|---|
| Fig. 4 | `main_ablation_predictions.csv`, main rows | `python experiments.py main` |
| Table 4 and Figs. 5–6 | `fixed_predictions.csv`, `fixed_reference_confusion_matrices.csv` | `python analysis.py fixed` |
| Table 5 and Fig. 7 | `ablation_partition_metrics.csv`, `ablation_search_effort.csv`, `pareto_candidates.csv` | `python experiments.py ablation` |
| Figs. 8–9 and Table 6 | `robustness_partition_metrics.csv`, `robustness_complexity_latency.csv` | `python experiments.py robustness` followed by `python experiments.py baselines` |
| Table 7 | `input_order_partition_metrics.csv` | `python analysis.py ordering` after baselines |
| Earlier grouped search | `search_validation_partition_metrics.csv` | `python experiments.py search-validation` |

`models.py` contains the preprocessing and model definitions. The fixed command uses saved weights. The other commands in the table train models and write separate results directories. The original training runs used PyTorch 2.5.1 with CUDA 12.1.

The nine-model comparison draws candidates from the earlier grouped search on the same database. The selected configurations and their origins are recorded in `inputs/selection_records.csv` and `inputs/candidate_origins.csv`. Some current test rows occurred in earlier training or validation subsets. See `results/historical_overlap.csv` for counts by split. SVM scores use the predicted class from `predict`, which can differ from the class with the highest calibrated probability.
