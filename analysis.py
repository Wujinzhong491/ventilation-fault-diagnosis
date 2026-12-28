from __future__ import annotations

import itertools as _itertools
import sys as _sys
from pathlib import Path as _Path
from types import ModuleType as _ModuleType

_module_ids = _itertools.count()

import models as _models
import experiments as _experiments

def build_input_order_experiment():
    module = _ModuleType('ventilation_' + __name__ + '_' + str(next(_module_ids)))
    module.__file__ = __file__
    module.print = print
    _sys.modules[module.__name__] = module
    import hashlib
    module.hashlib = hashlib
    import importlib.util
    module.importlib = importlib
    import itertools
    module.itertools = itertools
    import json
    module.json = json
    import math
    module.math = math
    import shutil
    module.shutil = shutil
    import sys
    module.sys = sys
    import time
    module.time = time
    import zipfile
    module.zipfile = zipfile
    from pathlib import Path
    module.Path = Path
    from typing import Any, Dict, List, Mapping, Sequence, Tuple
    module.Any = Any
    module.Dict = Dict
    module.List = List
    module.Mapping = Mapping
    module.Sequence = Sequence
    module.Tuple = Tuple
    import numpy as np
    module.np = np
    import pandas as pd
    module.pd = pd
    import torch
    module.torch = torch
    from scipy.stats import t as student_t
    module.student_t = student_t
    from scipy.stats import ttest_rel
    module.ttest_rel = ttest_rel
    module.SCRIPT_DIR = module.Path(module.__file__).resolve().parent
    module.BASE14_SCRIPT = module.SCRIPT_DIR / 'experiments.py'
    module.FAST_13H_ROOT = module.SCRIPT_DIR / 'results_archived_parameter_refinement_13H_fast' / 'formal_v1'
    module.BASE14_ROOT = module.SCRIPT_DIR / 'results_final_same_split_baselines_14' / 'formal_v1'
    module.OUTPUT_ROOT = module.SCRIPT_DIR / 'results_input_order_sensitivity_15' / 'formal_v1'
    module.RUNS: module.List[module.Tuple[int, int]] = [(3636, 392), (3737, 402), (3838, 412), (3939, 422), (4040, 432)]
    module.ORDERINGS: module.Dict[str, module.List[int]] = {'Original': [0, 1, 2, 3, 4, 5, 6, 7, 8, 9], 'Reversed': [9, 8, 7, 6, 5, 4, 3, 2, 1, 0], 'FixedRandom2026': [1, 9, 0, 6, 8, 3, 5, 2, 7, 4]}
    module.METRICS = ['accuracy', 'macro_precision', 'macro_recall', 'macro_f1', 'macro_auc_ovr', 'micro_auc_ovr', 'loss']
    module.COMPOSITE_CONDITIONS = ['GaussianNoise_1pct', 'GaussianNoise_3pct', 'GaussianNoise_5pct', 'SensorBias_1pct', 'SensorBias_3pct', 'SensorBias_5pct', 'OneSensorMissing_mean']
    module.AUC_NUMERIC_TOLERANCE = 1e-12
    module.base14 = _experiments.build_baseline_experiment()
    module.engine = module.base14.engine
    module.repeated = module.base14.repeated
    module.four_stage = module.base14.four_stage

    def json_default(value: module.Any) -> module.Any:
        if isinstance(value, module.Path):
            return str(value)
        if isinstance(value, module.np.ndarray):
            return value.tolist()
        if isinstance(value, (module.np.integer,)):
            return int(value)
        if isinstance(value, (module.np.floating,)):
            return float(value)
        raise TypeError(f'Cannot serialize {type(value)!r}')
    module.json_default = json_default

    def save_json(path: module.Path, payload: module.Any) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(path.suffix + '.tmp')
        with temporary.open('w', encoding='utf-8') as handle:
            module.json.dump(payload, handle, ensure_ascii=False, indent=2, default=module.json_default)
        temporary.replace(path)
    module.save_json = save_json

    def load_json(path: module.Path) -> module.Any:
        with path.open('r', encoding='utf-8') as handle:
            return module.json.load(handle)
    module.load_json = load_json

    def write_csv(frame: module.pd.DataFrame, path: module.Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        frame.to_csv(path, index=False, encoding='utf-8-sig')
    module.write_csv = write_csv

    def sha256_file(path: module.Path) -> str:
        digest = module.hashlib.sha256()
        with path.open('rb') as handle:
            for chunk in iter(lambda : handle.read(1024 * 1024), b''):
                digest.update(chunk)
        return digest.hexdigest()
    module.sha256_file = sha256_file

    def validate_permutations() -> None:
        expected = list(range(10))
        for (name, order) in module.ORDERINGS.items():
            if sorted(order) != expected:
                raise RuntimeError(f'Invalid permutation {name}: {order}')
    module.validate_permutations = validate_permutations

    def validate_or_create_contract() -> None:
        module.validate_permutations()
        required = [module.BASE14_SCRIPT, module.FAST_13H_ROOT / 'all_confirmation_test_metrics.csv', module.BASE14_ROOT / 'per_split_primary_robust_composite.csv', module.BASE14_ROOT / 'result_gate.csv']
        for (split_seed, train_seed) in module.RUNS:
            historical = module.FAST_13H_ROOT / f'split_{split_seed}_train_{train_seed}'
            required.extend([historical / 'archive_selection_locked_before_test.csv', historical / 'split_protocol' / 'split_indices.csv'])
        missing = [str(path) for path in required if not path.exists()]
        if missing:
            raise FileNotFoundError('Complete experiments 13H-fast and 14 first. Missing:\n' + '\n'.join(missing))
        module.OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
        contract = {'experiment': '15 minimal final-CNN input-order sensitivity', 'runs': [{'split_seed': split_seed, 'train_search_seed': train_seed} for (split_seed, train_seed) in module.RUNS], 'model': 'NSGAII-BO-CNN', 'orderings': module.ORDERINGS, 'configuration_selection': 'reuse the per-split final configuration locked by 13H-fast', 'original_checkpoint': 'reuse locked 13H-fast checkpoint', 'alternative_checkpoint_training': 'retrain the same configuration and budget; validation-only checkpoint selection', 'hyperparameter_search': 'none', 'test_selection_role': 'none', 'all_five_splits_retained': True, 'permutation_scope': 'identical permutation for train, validation, clean test, and every disturbed test realization', 'disturbance_fairness': 'generate each disturbance once in original feature space, then apply the ordering permutation', 'primary_endpoint': 'equal-weight mean of three noise levels, three bias levels, and mean one-sensor-missing performance', 'confidence_interval': 'two-sided Student-t 95%, df=4', 'base14_sha256': module.sha256_file(module.BASE14_SCRIPT)}
        path = module.OUTPUT_ROOT / 'ordering_contract.json'
        if path.exists() and module.load_json(path) != contract:
            raise RuntimeError('The experiment-15 contract changed. Use a new output folder.')
        if not path.exists():
            module.save_json(path, contract)
    module.validate_or_create_contract = validate_or_create_contract

    def permute_x(x: module.np.ndarray, permutation: module.Sequence[int]) -> module.np.ndarray:
        order = module.np.asarray(permutation, dtype=module.np.int64)
        if x.ndim == 3:
            return module.np.asarray(x[:, order, :], dtype=module.np.float32).copy()
        if x.ndim == 2:
            return module.np.asarray(x[:, order], dtype=module.np.float32).copy()
        raise ValueError(f'Unexpected input shape: {x.shape}')
    module.permute_x = permute_x

    def permute_arrays(arrays: module.Mapping[str, module.np.ndarray], permutation: module.Sequence[int]) -> module.Dict[str, module.np.ndarray]:
        result: module.Dict[str, module.np.ndarray] = {}
        for split in ('train', 'val', 'test'):
            result[f'{split}_x'] = module.permute_x(arrays[f'{split}_x'], permutation)
            result[f'{split}_y'] = module.np.asarray(arrays[f'{split}_y'], dtype=module.np.int64).copy()
        return result
    module.permute_arrays = permute_arrays

    def permute_validation_conditions(conditions: module.Sequence[module.Tuple[str, module.np.ndarray]], permutation: module.Sequence[int]) -> module.List[module.Tuple[str, module.np.ndarray]]:
        return [(name, module.permute_x(x, permutation)) for (name, x) in conditions]
    module.permute_validation_conditions = permute_validation_conditions

    def permute_test_conditions(conditions: module.Sequence[module.Tuple[str, float, int, int, module.np.ndarray]], permutation: module.Sequence[int]) -> module.List[module.Tuple[str, float, int, int, module.np.ndarray]]:
        return [(condition, level, repetition, feature_index, module.permute_x(x, permutation)) for (condition, level, repetition, feature_index, x) in conditions]
    module.permute_test_conditions = permute_test_conditions

    def locked_final_candidate(historical_seed_dir: module.Path) -> module.Dict[str, module.Any]:
        stages = module.base14.archived_stage_rows(historical_seed_dir)
        final = stages[stages['stage_model'] == 'NSGAII_BO_CNN']
        if len(final) != 1:
            raise RuntimeError('Expected exactly one locked NSGAII-BO-CNN row')
        return module.base14.archived_cnn_candidate(historical_seed_dir, final.iloc[0].to_dict())
    module.locked_final_candidate = locked_final_candidate

    def normalize_condition_name(condition: str, level: float) -> str:
        if condition == 'Clean':
            return 'Clean'
        if condition.startswith('GaussianNoise_'):
            return condition
        if condition.startswith('SensorBias_'):
            return condition
        if condition == 'GaussianNoise':
            return f'GaussianNoise_{int(round(100 * float(level)))}pct'
        if condition == 'SensorBias':
            return f'SensorBias_{int(round(100 * float(level)))}pct'
        if condition == 'OneSensorMissing':
            return 'OneSensorMissing'
        raise RuntimeError(f'Unexpected condition: {condition}, level={level}')
    module.normalize_condition_name = normalize_condition_name

    def checked_metrics(prediction: module.Mapping[str, module.Any]) -> module.Dict[str, float]:
        metrics = {'loss': float(prediction['loss']), **module.four_stage.full_metrics(prediction['y_true'], prediction['y_pred'], prediction['probabilities'])}
        for name in ('macro_auc_ovr', 'micro_auc_ovr'):
            value = float(metrics[name])
            if value < -module.AUC_NUMERIC_TOLERANCE or value > 1.0 + module.AUC_NUMERIC_TOLERANCE:
                raise RuntimeError(f'Materially invalid {name}: {value!r}')
            metrics[name] = float(module.np.clip(value, 0.0, 1.0))
        return {name: float(metrics[name]) for name in module.METRICS}
    module.checked_metrics = checked_metrics

    def run_one_split(complete: module.Mapping[str, module.Any], groups: module.np.ndarray, split_seed: int, train_seed: int, device: module.torch.device) -> None:
        seed_dir = module.OUTPUT_ROOT / f'split_{split_seed}_train_{train_seed}'
        historical_seed_dir = module.FAST_13H_ROOT / f'split_{split_seed}_train_{train_seed}'
        completion_path = seed_dir / 'split_complete.json'
        if completion_path.exists():
            module.print(f'split {split_seed}/{train_seed}: complete; skipping')
            return
        seed_dir.mkdir(parents=True, exist_ok=True)
        (arrays, _) = module.repeated.prepare_one_split(complete, groups, split_seed, train_seed, seed_dir)
        identity = module.base14.verify_split_identity(seed_dir, historical_seed_dir)
        (learned_validation, _) = module.engine.soup.learned_missing_arrays(arrays, split_seed)
        original_validation_conditions = module.engine.soup.validation_conditions_with_learned_missing(arrays, split_seed, learned_validation)
        original_test_conditions = module.base14.test_conditions(arrays, split_seed)
        base_candidate = module.locked_final_candidate(historical_seed_dir)
        all_rows: module.List[module.Dict[str, module.Any]] = []
        selected_rows: module.List[module.Dict[str, module.Any]] = []
        for (order_index, (ordering, permutation)) in enumerate(module.ORDERINGS.items(), start=1):
            module.print(f'  [{order_index}/{len(module.ORDERINGS)}] {ordering}')
            ordered_arrays = module.permute_arrays(arrays, permutation)
            ordered_validation = module.permute_validation_conditions(original_validation_conditions, permutation)
            ordered_test = module.permute_test_conditions(original_test_conditions, permutation)
            if ordering == 'Original':
                selected = dict(base_candidate)
                training_role = 'reused locked 13H-fast checkpoint'
            else:
                selected = module.engine.train_final_configuration(dict(base_candidate), ordered_arrays, ordered_validation, split_seed, train_seed, device, seed_dir / 'fixed_configuration_training' / ordering)
                training_role = 'same fixed configuration retrained; validation-only checkpoint selection'
            selected_rows.append({'split_seed': split_seed, 'train_search_seed': train_seed, 'ordering': ordering, 'permutation_zero_based': ' '.join(map(str, permutation)), 'permutation_one_based': ' '.join((str(value + 1) for value in permutation)), 'signature': selected['signature'], 'checkpoint_path': selected['checkpoint_path'], 'training_role': training_role, 'outer_test_used_for_selection': False, 'config_json': module.json.dumps(selected['config'], ensure_ascii=False, sort_keys=True)})
            model = module.engine.load_final_model(selected, device)
            for (condition, level, repetition, feature_index, x) in ordered_test:
                prediction = module.engine.evaluate_array(model, x, ordered_arrays['test_y'], int(selected['config']['batch_size']), train_seed, device)
                row: module.Dict[str, module.Any] = {'split_seed': split_seed, 'train_search_seed': train_seed, 'model': 'NSGAII_BO_CNN', 'ordering': ordering, 'condition': module.normalize_condition_name(condition, level), 'level': level, 'repetition': repetition, 'feature_index_zero_based': feature_index, 'outer_test_used_for_selection': False}
                row.update(module.checked_metrics(prediction))
                all_rows.append(row)
            del model
            if module.torch.cuda.is_available():
                module.torch.cuda.empty_cache()
        raw = module.pd.DataFrame(all_rows)
        module.write_csv(raw, seed_dir / 'all_order_condition_metrics.csv')
        module.write_csv(module.pd.DataFrame(selected_rows), seed_dir / 'fixed_configuration_records.csv')
        module.save_json(completion_path, {'split_seed': split_seed, 'train_search_seed': train_seed, 'rows': int(len(raw)), 'expected_rows': int(len(module.ORDERINGS) * 71), 'same_split_identity_passed': bool(identity['identity_passed']), 'orderings': list(module.ORDERINGS), 'hyperparameter_search': 'none', 'outer_test_used_for_selection': False, 'completed_at_local_time': module.time.strftime('%Y-%m-%d %H:%M:%S')})
    module.run_one_split = run_one_split

    def collect_split_file(filename: str) -> module.pd.DataFrame:
        frames: module.List[module.pd.DataFrame] = []
        for (split_seed, train_seed) in module.RUNS:
            path = module.OUTPUT_ROOT / f'split_{split_seed}_train_{train_seed}' / filename
            if not path.exists():
                raise FileNotFoundError(f'Incomplete split output: {path}')
            frames.append(module.pd.read_csv(path))
        return module.pd.concat(frames, ignore_index=True)
    module.collect_split_file = collect_split_file

    def build_per_split_conditions(raw: module.pd.DataFrame) -> module.pd.DataFrame:
        rows: module.List[module.Dict[str, module.Any]] = []
        ordinary = raw[raw['condition'] != 'OneSensorMissing']
        for (keys, group) in ordinary.groupby(['split_seed', 'train_search_seed', 'ordering', 'condition'], sort=False):
            (split_seed, train_seed, ordering, condition) = keys
            row: module.Dict[str, module.Any] = {'split_seed': int(split_seed), 'train_search_seed': int(train_seed), 'ordering': ordering, 'condition': condition}
            for metric in module.METRICS:
                row[metric] = float(group[metric].astype(float).mean())
            rows.append(row)
        missing = raw[raw['condition'] == 'OneSensorMissing']
        for (keys, group) in missing.groupby(['split_seed', 'train_search_seed', 'ordering'], sort=False):
            (split_seed, train_seed, ordering) = keys
            row = {'split_seed': int(split_seed), 'train_search_seed': int(train_seed), 'ordering': ordering, 'condition': 'OneSensorMissing_mean'}
            for metric in module.METRICS:
                row[metric] = float(group[metric].astype(float).mean())
            rows.append(row)
        return module.pd.DataFrame(rows)
    module.build_per_split_conditions = build_per_split_conditions

    def composite_scores(per_condition: module.pd.DataFrame) -> module.pd.DataFrame:
        selected = per_condition[per_condition['condition'].isin(module.COMPOSITE_CONDITIONS)]
        rows: module.List[module.Dict[str, module.Any]] = []
        for (keys, group) in selected.groupby(['split_seed', 'train_search_seed', 'ordering'], sort=False):
            (split_seed, train_seed, ordering) = keys
            if set(group['condition']) != set(module.COMPOSITE_CONDITIONS):
                raise RuntimeError(f'Incomplete composite for {ordering}, split {split_seed}')
            rows.append({'split_seed': int(split_seed), 'train_search_seed': int(train_seed), 'ordering': ordering, 'robust_composite_accuracy': float(group['accuracy'].mean()), 'robust_composite_macro_f1': float(group['macro_f1'].mean()), 'n_equal_weight_conditions': int(len(group))})
        return module.pd.DataFrame(rows)
    module.composite_scores = composite_scores

    def mean_sd_t(values: module.Sequence[float]) -> module.Dict[str, float]:
        array = module.np.asarray(values, dtype=float)
        n = len(array)
        mean = float(module.np.mean(array))
        if n < 2:
            return {'n': n, 'mean': mean, 'sd': float('nan'), 'ci95_low': float('nan'), 'ci95_high': float('nan')}
        sd = float(module.np.std(array, ddof=1))
        half = float(module.student_t.ppf(0.975, n - 1) * sd / module.math.sqrt(n))
        return {'n': n, 'mean': mean, 'sd': sd, 'ci95_low': mean - half, 'ci95_high': mean + half}
    module.mean_sd_t = mean_sd_t

    def paper_summary(scores: module.pd.DataFrame) -> module.pd.DataFrame:
        rows: module.List[module.Dict[str, module.Any]] = []
        for ordering in module.ORDERINGS:
            group = scores[scores['ordering'] == ordering]
            row: module.Dict[str, module.Any] = {'model': 'NSGAII-BO-CNN', 'ordering': ordering, 'permutation_one_based': ' '.join((str(value + 1) for value in module.ORDERINGS[ordering]))}
            for metric in ('robust_composite_accuracy', 'robust_composite_macro_f1'):
                summary = module.mean_sd_t(group[metric].to_numpy(dtype=float))
                row['n_splits'] = summary['n']
                row[f'{metric}_mean'] = summary['mean']
                row[f'{metric}_sd'] = summary['sd']
                row[f'{metric}_ci95_low'] = summary['ci95_low']
                row[f'{metric}_ci95_high'] = summary['ci95_high']
            row['accuracy_mean_sd_percent'] = f"{100 * row['robust_composite_accuracy_mean']:.3f} ± {100 * row['robust_composite_accuracy_sd']:.3f}"
            row['accuracy_ci95_percent'] = f"[{100 * row['robust_composite_accuracy_ci95_low']:.3f}, {100 * row['robust_composite_accuracy_ci95_high']:.3f}]"
            rows.append(row)
        return module.pd.DataFrame(rows)
    module.paper_summary = paper_summary

    def exact_sign_flip_pvalue(differences: module.np.ndarray) -> float:
        differences = module.np.asarray(differences, dtype=float)
        observed = abs(float(module.np.mean(differences)))
        extreme = 0
        for signs_tuple in module.itertools.product((-1.0, 1.0), repeat=len(differences)):
            signs = module.np.asarray(signs_tuple, dtype=float)
            if abs(float(module.np.mean(signs * differences))) >= observed - 1e-15:
                extreme += 1
        return float(extreme / 2 ** len(differences))
    module.exact_sign_flip_pvalue = exact_sign_flip_pvalue

    def holm_adjust(values: module.Sequence[float]) -> module.np.ndarray:
        p = module.np.asarray(values, dtype=float)
        order = module.np.argsort(p)
        adjusted = module.np.empty(len(p), dtype=float)
        running = 0.0
        for (rank, index) in enumerate(order):
            running = max(running, (len(p) - rank) * p[index])
            adjusted[index] = min(1.0, running)
        return adjusted
    module.holm_adjust = holm_adjust

    def paired_tests(scores: module.pd.DataFrame) -> module.pd.DataFrame:
        rows: module.List[module.Dict[str, module.Any]] = []
        for metric in ('robust_composite_accuracy', 'robust_composite_macro_f1'):
            pivot = scores.pivot_table(index=['split_seed', 'train_search_seed'], columns='ordering', values=metric, aggfunc='first')
            for alternative in ('Reversed', 'FixedRandom2026'):
                paired = pivot[['Original', alternative]].dropna()
                original = paired['Original'].to_numpy(dtype=float)
                comparison = paired[alternative].to_numpy(dtype=float)
                difference = original - comparison
                if module.np.allclose(difference, 0.0):
                    (t_statistic, t_p) = (0.0, 1.0)
                elif len(difference) > 1 and module.np.std(difference, ddof=1) > 0:
                    (statistic, p_value) = module.ttest_rel(original, comparison)
                    (t_statistic, t_p) = (float(statistic), float(p_value))
                else:
                    t_statistic = float('inf') if module.np.mean(difference) > 0 else float('-inf')
                    t_p = 0.0
                rows.append({'metric': metric, 'ordering_a': 'Original', 'ordering_b': alternative, 'n_paired_splits': int(len(difference)), 'ordering_a_mean': float(module.np.mean(original)), 'ordering_b_mean': float(module.np.mean(comparison)), 'mean_difference_a_minus_b': float(module.np.mean(difference)), 'wins_a': int(module.np.sum(difference > 1e-12)), 'ties': int(module.np.sum(module.np.abs(difference) <= 1e-12)), 'wins_b': int(module.np.sum(difference < -1e-12)), 'paired_t_statistic': t_statistic, 'paired_t_p_raw': t_p, 'exact_sign_flip_p_raw': module.exact_sign_flip_pvalue(difference)})
        frame = module.pd.DataFrame(rows)
        frame['paired_t_p_holm'] = module.holm_adjust(frame['paired_t_p_raw'])
        frame['exact_sign_flip_p_holm'] = module.holm_adjust(frame['exact_sign_flip_p_raw'])
        return frame
    module.paired_tests = paired_tests

    def result_gate(raw: module.pd.DataFrame, scores: module.pd.DataFrame) -> module.pd.DataFrame:
        rows: module.List[module.Dict[str, module.Any]] = []

        def add(name: str, passed: bool, observed: module.Any, criterion: str) -> None:
            rows.append({'gate': name, 'passed': bool(passed), 'observed': observed, 'criterion': criterion})
        expected_rows = len(module.RUNS) * len(module.ORDERINGS) * 71
        add('all_condition_rows_present', len(raw) == expected_rows, len(raw), f'exactly {expected_rows} rows')
        add('no_missing_metrics', not raw[module.METRICS].isna().any().any(), int(raw[module.METRICS].isna().sum().sum()), 'zero missing metric values')
        counts = scores.groupby('ordering')['split_seed'].nunique().to_dict()
        add('all_orderings_have_five_splits', set(counts) == set(module.ORDERINGS) and all((value == len(module.RUNS) for value in counts.values())), counts, 'each fixed ordering has all five splits')
        auc = raw[['macro_auc_ovr', 'micro_auc_ovr']].to_numpy(dtype=float)
        add('auc_in_valid_range', bool(module.np.all((auc >= 0.0) & (auc <= 1.0))), f'min={module.np.min(auc):.12f}, max={module.np.max(auc):.12f}', 'all AUC values within [0,1]')
        add('test_not_used_for_selection', not raw['outer_test_used_for_selection'].astype(bool).any(), bool(raw['outer_test_used_for_selection'].astype(bool).any()), 'False for every row')
        reference = module.pd.read_csv(module.BASE14_ROOT / 'per_split_primary_robust_composite.csv')
        reference = reference[reference['model'] == 'NSGAII_BO_CNN'][['split_seed', 'train_search_seed', 'robust_accuracy_mean']]
        original = scores[scores['ordering'] == 'Original'][['split_seed', 'train_search_seed', 'robust_composite_accuracy']]
        merged = original.merge(reference, on=['split_seed', 'train_search_seed'], how='inner', validate='one_to_one')
        max_error = float(module.np.max(module.np.abs(merged['robust_composite_accuracy'].to_numpy(dtype=float) - merged['robust_accuracy_mean'].to_numpy(dtype=float))))
        add('original_reproduces_experiment14', len(merged) == len(module.RUNS) and max_error <= 1e-10, f'matched_splits={len(merged)}, max_abs_error={max_error:.3e}', 'all five splits and maximum absolute error <= 1e-10')
        all_passed = bool(all((row['passed'] for row in rows)))
        add('ALL_PROTOCOL_GATES', all_passed, all_passed, 'every protocol gate above is True')
        return module.pd.DataFrame(rows)
    module.result_gate = result_gate

    def refresh_outputs() -> None:
        raw = module.collect_split_file('all_order_condition_metrics.csv')
        records = module.collect_split_file('fixed_configuration_records.csv')
        module.write_csv(raw, module.OUTPUT_ROOT / 'all_order_condition_metrics.csv')
        module.write_csv(records, module.OUTPUT_ROOT / 'fixed_configuration_records.csv')
        per_condition = module.build_per_split_conditions(raw)
        module.write_csv(per_condition, module.OUTPUT_ROOT / 'per_split_order_condition_metrics.csv')
        scores = module.composite_scores(per_condition)
        module.write_csv(scores, module.OUTPUT_ROOT / 'per_split_order_robust_composite.csv')
        module.write_csv(module.paper_summary(scores), module.OUTPUT_ROOT / 'paper_table_input_order_student_t_ci.csv')
        module.write_csv(module.paired_tests(scores), module.OUTPUT_ROOT / 'paired_tests_input_order.csv')
        module.write_csv(module.result_gate(raw, scores), module.OUTPUT_ROOT / 'result_gate.csv')
    module.refresh_outputs = refresh_outputs


    def main() -> None:
        module.validate_or_create_contract()
        device = module.torch.device('cuda' if module.torch.cuda.is_available() else 'cpu')
        module.print(f'Device: {device}')
        module.print(f'Output: {module.OUTPUT_ROOT}')
        module.print('No baseline model will be retrained.')
        complete = module.repeated.load_stored_complete_dataset()
        groups = module.repeated.exact_feature_groups(complete['x_stored'])
        for (index, (split_seed, train_seed)) in enumerate(module.RUNS, start=1):
            module.print(f'\n========== Split {index}/{len(module.RUNS)}: split={split_seed}, train={train_seed} ==========')
            module.base14.seed_everything(train_seed)
            module.run_one_split(complete, groups, split_seed, train_seed, device)
        module.refresh_outputs()
        gate = module.pd.read_csv(module.OUTPUT_ROOT / 'result_gate.csv')
        passed = gate.loc[gate['gate'] == 'ALL_PROTOCOL_GATES', 'passed'].iloc[0]
        module.print('\nInput-order sensitivity experiment completed.')
        module.print(f'Protocol gates passed: {passed}')
    module.main = main
    return module

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import t as student_t
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score


LABELS = [f"E{i}" for i in range(2, 10)]
CONDITIONS = [f"GaussianNoise_{i}pct" for i in [1, 3, 5]] + [f"SensorBias_{i}pct" for i in [1, 3, 5]] + ["OneSensorMissing_mean"]
MODEL_NAMES = {"Basic_CNN":"Basic CNN","Tuned_CNN":"Tuned-CNN","BO_CNN":"BO-CNN","NSGAII_BO_CNN":"NSGA-II-BO-CNN","NestedCV_KNN":"KNN","Tuned_SVM":"SVM","Random_Forest":"Random Forest","Hist_Gradient_Boosting":"HistGradientBoosting","DNN":"DNN","Random_Search_CNN":"Random search","TPE_BO_CNN":"BO","NSGAII_CNN":"NSGA-II","TPE_NSGAII_CNN":"BO–NSGA-II"}


def export_csv(frame, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False, encoding="utf-8-sig", lineterminator="\n")


def summarize(frame, by, metrics):
    rows = []
    for key, part in frame.groupby(by, sort=False):
        if not isinstance(key, tuple):
            key = (key,)
        result = dict(zip(by, key))
        for metric in metrics:
            values = part[metric].to_numpy(float)
            n = len(values)
            mean = float(values.mean())
            sd = float(values.std(ddof=1)) if n > 1 else np.nan
            half = float(student_t.ppf(.975, n-1) * sd / np.sqrt(n)) if n > 1 else np.nan
            result.update({metric+"_n":n, metric+"_mean":mean, metric+"_sd":sd, metric+"_ci95_low":mean-half, metric+"_ci95_high":mean+half})
        rows.append(result)
    return pd.DataFrame(rows)


def prediction_metrics(frame, by):
    rows = []
    for key, part in frame.groupby(by, sort=False):
        if not isinstance(key, tuple):
            key = (key,)
        truth, prediction = part.y_true, part.y_pred
        result = dict(zip(by, key))
        result.update({"n_samples":len(part),"accuracy":accuracy_score(truth,prediction),"macro_f1":f1_score(truth,prediction,labels=range(8),average="macro",zero_division=0),"macro_precision":precision_score(truth,prediction,labels=range(8),average="macro",zero_division=0),"macro_recall":recall_score(truth,prediction,labels=range(8),average="macro",zero_division=0)})
        rows.append(result)
    return pd.DataFrame(rows)


def paired_intervals(frame, model_column, reference, target, metrics):
    rows = []
    for metric in metrics:
        values = frame.pivot(index="train_search_seed",columns=model_column,values=metric)
        delta = values[target].to_numpy(float)-values[reference].to_numpy(float)
        n = len(delta)
        sd = float(delta.std(ddof=1))
        mean = float(delta.mean())
        half = float(student_t.ppf(.975,n-1)*sd/np.sqrt(n))
        rows.append({"target":target,"reference":reference,"metric":metric,"n_pairs":n,"mean_difference":mean,"difference_sd":sd,"ci95_low":mean-half,"ci95_high":mean+half,"wins":int((delta>0).sum())})
    return pd.DataFrame(rows)


def fixed_reference_metrics(root, output):
    data = pd.read_csv(_models.study_data(root) / "results/fixed_reference_confusion_matrices.csv")
    rows, scores = [], []
    for name, part in data.groupby("model",sort=False):
        matrix = part.pivot(index="true_class",columns="predicted_class",values="count").reindex(index=LABELS,columns=LABELS).to_numpy(np.int64)
        tp = np.diag(matrix)
        fp, fn = matrix.sum(axis=0)-tp, matrix.sum(axis=1)-tp
        precision = np.divide(tp,tp+fp,out=np.zeros(8,float),where=(tp+fp)>0)
        recall = np.divide(tp,tp+fn,out=np.zeros(8,float),where=(tp+fn)>0)
        f1 = np.divide(2*tp,2*tp+fp+fn,out=np.zeros(8,float),where=(2*tp+fp+fn)>0)
        rows.append({"model":name,"n_samples":int(matrix.sum()),"correct":int(tp.sum()),"errors":int(matrix.sum()-tp.sum()),"accuracy":float(tp.sum()/matrix.sum()),"macro_f1":float(f1.mean())})
        for i,label in enumerate(LABELS):
            scores.append({"model":name,"fault_class":label,"precision":precision[i],"recall":recall[i],"f1":f1[i]})
    export_csv(pd.DataFrame(rows),output / "fixed_reference_metrics.csv")
    export_csv(pd.DataFrame(scores),output / "figure_6_classwise_f1.csv")


def main_and_ablation(root, output):
    predictions = pd.read_csv(_models.study_data(root) / "results/main_ablation_predictions.csv")
    metrics = prediction_metrics(predictions,["experiment","split_seed","train_search_seed","model"])
    main = metrics[metrics.experiment.eq("main")]
    export_csv(summarize(main,["model"],["accuracy","macro_f1"]),output / "figure_4_main_summary.csv")
    export_csv(paired_intervals(main,"model","BO_CNN","NSGAII_BO_CNN",["accuracy","macro_f1"]),output / "main_paired_intervals.csv")
    ablation = metrics[metrics.experiment.eq("ablation") & ~metrics.model.eq("Basic_CNN_Reference")]
    summary = summarize(ablation,["model"],["accuracy","macro_f1"])
    source = pd.read_csv(_models.study_data(root) / "results/ablation_partition_metrics.csv")
    parameters = source[source.split.eq("test") & ~source.method.eq("Basic_CNN_Reference")].groupby("method",sort=False).parameter_count.mean().rename("mean_parameter_count")
    effort = pd.read_csv(_models.study_data(root) / "results/ablation_search_effort.csv").groupby("method",sort=False).agg(distinct_configurations=("unique_trained_configurations","mean"),candidate_fitting_seconds_mean=("sum_candidate_training_seconds","mean"),candidate_fitting_seconds_sd=("sum_candidate_training_seconds","std"))
    summary = summary.merge(parameters,left_on="model",right_index=True).merge(effort,left_on="model",right_index=True)
    export_csv(summary,output / "table_5_search_ablation.csv")


def robustness_tables(root, output):
    data = pd.read_csv(_models.study_data(root) / "results/robustness_partition_metrics.csv")
    composite = data[data.condition.isin(CONDITIONS)].groupby(["split_seed","train_search_seed","model"],sort=False)[["accuracy","macro_f1"]].mean().reset_index()
    summary = summarize(composite,["model"],["accuracy","macro_f1"])
    latency = pd.read_csv(_models.study_data(root) / "results/robustness_complexity_latency.csv")
    timing = latency.groupby("model",sort=False).agg(inference_ms_mean=("latency_mean_ms","mean"),inference_ms_sd=("latency_mean_ms","std"))
    summary = summary.merge(timing,left_on="model",right_index=True)
    export_csv(summary,output / "table_6_robustness_comparison.csv")
    export_csv(summarize(data,["model","condition"],["accuracy","macro_f1"]),output / "figure_9_condition_summary.csv")
    orders = pd.read_csv(_models.study_data(root) / "results/input_order_partition_metrics.csv")
    combined = orders[orders.condition.isin(CONDITIONS)].groupby(["split_seed","train_search_seed","ordering"],sort=False)[["accuracy","macro_f1"]].mean().reset_index()
    export_csv(summarize(combined,["ordering"],["accuracy","macro_f1"]),output / "table_7_input_order.csv")


def analyze(root, output):
    fixed_reference_metrics(root,output)
    main_and_ablation(root,output)
    robustness_tables(root,output)



def require(condition, message):
    if not condition:
        raise ValueError(message)


def prepare_arrays(root, output):
    from sklearn.model_selection import train_test_split
    import openpyxl
    book = openpyxl.load_workbook(root / "data.xlsx", read_only=True, data_only=True)
    try:
        header, *rows = book.active.values
    finally:
        book.close()
    require(list(header[2:]) == [f"E{i}" for i in range(1,11)], "Airflow columns")
    x = np.array([r[2:] for r in rows], dtype=np.float32)
    y = np.array([int(r[0][1:])-2 for r in rows], dtype=np.int64)
    require(x.shape == (10000,10) and np.isfinite(x).all(), "Airflow matrix")
    require(np.array_equal(np.bincount(y), [1250]*8), "Class balance")
    train, held = train_test_split(np.arange(len(y)), test_size=.2, random_state=42, stratify=y)
    test, val = train_test_split(held, test_size=.5, random_state=42, stratify=y[held])
    z = (x-x[train].mean(axis=0))/x[train].std(axis=0)
    lo, hi = z[train].min(axis=0), z[train].max(axis=0)
    stored = np.clip((z-lo)/(hi-lo),0,1)
    arrays = _models.study_data(root) / "inputs/source_arrays"
    meta = json.loads((arrays / "normalization_info.json").read_text(encoding="utf-8"))
    for key, values in (("feature_min",lo),("feature_max",hi)):
        require(np.array_equal(values, np.array(meta[key], dtype=np.float32).ravel()), key)
    index = pd.read_csv(_models.study_data(root) / "inputs/sample_index.csv").sort_values("global_index")
    ids = np.concatenate((train,val,test))
    require(np.array_equal(index.excel_row,ids+2), "Excel row mapping")
    require(np.array_equal(index.label_id,y[ids]), "Row labels")
    require(np.array_equal(index.global_index,np.arange(len(y))), "Global index")
    expected_ids = []
    if output is not None:
        output.mkdir(parents=True,exist_ok=True)
    for name, idx in (("train",train),("validation",val),("test",test)):
        expected_ids.extend(f"{name}_{i:05d}" for i in range(len(idx)))
        for suffix, value in (("images",stored[idx,:,None]),("labels",y[idx])):
            filename = f"{name}_{suffix}.npy"
            target = np.load(arrays / filename, allow_pickle=False)
            require(np.array_equal(value,target) and value.dtype==target.dtype, filename)
            if output is not None:
                np.save(output / filename,value,allow_pickle=False)
    if output is not None:
        (output / "normalization_info.json").write_text(json.dumps(meta,indent=2)+"\n",encoding="utf-8")
    require(index.source_sample_id.tolist()==expected_ids, "Source IDs")
    require(index.fixed_role.tolist()==[s.split("_")[0] for s in expected_ids], "Fixed roles")
    groups = _models.build_grouped_data().exact_feature_groups(stored[ids,:,None])
    require(np.array_equal(index.exact_feature_group,groups) and len(np.unique(groups))==8756,"Group labels")
    print("Checked 100,000 airflow values, 10,000 labels and 8,756 airflow groups.")
    return index


def verify_partitions(root, index):
    parts = pd.read_csv(_models.study_data(root) / "inputs/grouped_partitions.csv")
    inner = pd.read_csv(_models.study_data(root) / "inputs/inner_folds.csv")
    settings = pd.read_csv(_models.study_data(root) / "inputs/selected_configurations.csv")
    require(len(settings)==119 and not settings.duplicated(["experiment","split_seed","model"]).any(),"Configuration keys")
    for value in settings.config_json:
        require(isinstance(json.loads(value),dict),"Configuration JSON")
    require(len(parts)==200000 and parts.groupby("experiment").split_seed.nunique().to_dict()==dict(main=5,ablation=5,robustness=5,search_validation=5),"Partition counts")
    parts = parts.merge(index[["global_index","exact_feature_group"]],on="global_index",validate="many_to_one")
    splitter = _models.build_grouped_data()
    split_cache = {}
    for (name,seed), part in parts.groupby(["experiment","split_seed"]):
        part = part.sort_values("global_index")
        require(np.array_equal(part.global_index,index.global_index),f"{name} {seed} coverage")
        require(part.groupby("exact_feature_group").role.nunique().max()==1,f"{name} {seed} group overlap")
        if seed not in split_cache:
            split_cache[seed] = splitter.create_grouped_811_split(index.label_id.to_numpy(),index.exact_feature_group.to_numpy(),int(seed))
        t,v,e,folds = split_cache[seed]
        require(np.array_equal(folds,part.fold),f"{seed} folds")
        for role,ids in [("train",t),("validation",v),("test",e)]:
            require(np.array_equal(ids,part.loc[part.role==role,"global_index"]),f"{seed} {role} membership")
        if name in ("robustness","search_validation"):
            sub = inner[(inner.experiment==name)&(inner.split_seed==seed)].sort_values("global_index")
            require(np.array_equal(sub.global_index,t),f"{seed} inner training pool")
            for col in ("cnn_fold","knn_fold"):
                require(sub.groupby(index.exact_feature_group.to_numpy()[t])[col].nunique().max()==1,f"{seed} {col}")
    for file in ("main_ablation_predictions","robustness_predictions"):
        df = pd.read_csv(_models.study_data(root) / "results" / (file+".csv"))
        if "experiment" not in df:
            df["experiment"] = "robustness"
        require(np.array_equal(df.y_true,index.label_id.to_numpy()[df.global_index]),file+" labels")
        require(np.array_equal(df.source_sample_id,index.source_sample_id.to_numpy()[df.global_index]),file+" IDs")
        prob = df[["p_"+l for l in LABELS]].to_numpy()
        require(np.isfinite(prob).all() and np.allclose(prob.sum(axis=1),1,atol=1e-6),file+" probability sums")
        require(np.all((df.model=="Tuned_SVM") | (df.y_pred==prob.argmax(axis=1))),file+" class predictions")
        if file=="robustness_predictions":
            keys = ["model","split_seed"]
            ref = pd.read_csv(_models.study_data(root) / "results/robustness_partition_metrics.csv")
            ref = ref[ref.condition=="Clean"]
            actual = prediction_metrics(df,keys)
            merged = actual.merge(ref,on=keys,validate="one_to_one")
            require(len(merged)==45,"Clean runs")
            for metric in ("accuracy","macro_f1","macro_precision","macro_recall"):
                require(np.allclose(merged[metric+"_x"],merged[metric+"_y"],rtol=0,atol=1e-12),"Clean "+metric)
        for (name,seed,model), run in df.groupby(["experiment","split_seed","model"]):
            test = parts[(parts.experiment==name)&(parts.split_seed==seed)&(parts.role=="test")]
            require(np.array_equal(np.sort(run.global_index),np.sort(test.global_index)),f"{seed} {model} test set")
    print("Checked the 20 grouped partitions, nested training pools and prediction IDs.")
    return parts


def fixed_inference(root,output):
    import torch
    from sklearn.metrics import confusion_matrix
    folder = _models.study_data(root) / "inputs"
    x = torch.from_numpy(np.load(folder / "source_arrays/test_images.npy",allow_pickle=False)).transpose(1,2)
    y = np.load(folder / "source_arrays/test_labels.npy",allow_pickle=False)
    settings = pd.read_csv(folder / "selected_configurations.csv")
    expected = pd.read_csv(_models.study_data(root) / "results/fixed_reference_confusion_matrices.csv")
    net = _models.build_single_cnn()
    rows = []
    with np.load(folder / "fixed_weights.npz",allow_pickle=False) as data, torch.inference_mode():
        for row in settings[settings.experiment=="fixed_reference"].itertuples():
            model = net.CommonCNN(json.loads(row.config_json))
            model.load_state_dict({k:torch.from_numpy(data[row.model+"__"+k]) for k in model.state_dict()})
            model.eval()
            pred = model(x).argmax(1).numpy()
            cm = confusion_matrix(y,pred,labels=range(8))
            target = expected[expected.model==row.model].pivot(index="true_class",columns="predicted_class",values="count")
            require(np.array_equal(cm,target.loc[LABELS,LABELS].to_numpy()),row.model+" confusion matrix")
            rows.append(pd.DataFrame(dict(model=row.model,global_index=np.arange(9000,10000),y_true=y,y_pred=pred)))
    if output is not None:
        export_csv(pd.concat(rows),output / "fixed_predictions.csv")
    print("All four reference confusion matrices match the saved weights.")


def validation_summary(root,output):
    data = pd.read_csv(_models.study_data(root) / "results/search_validation_partition_metrics.csv")
    fields = ["split_seed","train_search_seed","model"]
    part = data[data.condition.isin(CONDITIONS)]
    require(len(part)==175 and part.groupby(fields).condition.nunique().min()==7,"Seven robust conditions")
    scores = part.groupby(fields,sort=False)[["accuracy","macro_f1"]].mean().reset_index()
    ref = pd.read_csv(_models.study_data(root) / "results/search_validation_composite.csv")
    combined = scores.merge(ref,on=fields,validate="one_to_one")
    require(len(combined)==25,"Search validation coverage")
    for metric in ("accuracy","macro_f1"):
        require(np.allclose(combined[metric],combined["robust_"+metric+"_mean"],rtol=0,atol=1e-12),metric)
    export_csv(summarize(scores,["model"],["accuracy","macro_f1"]),output/"search_validation_summary.csv")


def historical_overlap(root,parts,output):
    selections = pd.read_csv(_models.study_data(root) / "inputs/selection_records.csv")
    origins = pd.read_csv(_models.study_data(root) / "inputs/candidate_origins.csv")
    archive = pd.read_csv(_models.study_data(root) / "inputs/archived_validation_configurations.csv")
    chosen = selections[(selections.experiment=="robustness")&(selections.model=="NSGAII_BO_CNN")]
    rows = []
    for r in chosen.itertuples():
        group = origins[origins.split_seed==r.split_seed]
        require(len(group)==20 and group.signature.nunique()==20,"Candidate count")
        for candidate in group.itertuples():
            prior = archive[(archive.split_seed==candidate.archive_origin_split_seed)&(archive.signature==candidate.signature)]
            require(len(prior)==1 and json.loads(prior.iloc[0].config_json)==json.loads(candidate.config_json),"Candidate origin")
        historical = int(group.loc[group.signature==r.selected_signature,"archive_origin_split_seed"].item())
        current = set(parts.loc[(parts.split_seed==r.split_seed)&(parts.role=="test"),"global_index"])
        earlier = parts[parts.split_seed==historical]
        record = dict(split_seed=r.split_seed,origin_seed=historical,test_size=len(current))
        for role in ("train","validation","test"):
            record["in_origin_"+role] = len(current & set(earlier.loc[earlier.role==role,"global_index"]))
        rows.append(record)
    require(len(rows)==5,"Selected model coverage")
    tab = pd.DataFrame(rows)
    if output is not None:
        export_csv(tab,output/"historical_overlap.csv")
    print(tab.to_string(index=False))

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("command",nargs="?",default="summarize",choices=["summarize","ordering","verify","prepare","fixed"])
    parser.add_argument("--root",type=Path,default=Path(__file__).resolve().parent)
    parser.add_argument("--output",type=Path)
    args = parser.parse_args()
    root = args.root.resolve()
    output = (args.output or root/"Recalculated").resolve()
    if args.command=="ordering":
        build_input_order_experiment().main()
    elif args.command=="prepare":
        prepare_arrays(root,output/"source_arrays")
    elif args.command=="fixed":
        fixed_inference(root,output)
        fixed_reference_metrics(root,output)
    elif args.command=="verify":
        idx = prepare_arrays(root,None)
        print("Checking grouped memberships against the saved splits...")
        parts = verify_partitions(root,idx)
        fixed_inference(root,None)
        historical_overlap(root,parts,None)
        import tempfile
        with tempfile.TemporaryDirectory() as folder:
            tmp = Path(folder)
            analyze(root,tmp)
            validation_summary(root,tmp)
            for f in tmp.glob("*.csv"):
                ref = pd.read_csv(_models.study_data(root) / "results"/f.name)
                got = pd.read_csv(f)
                pd.testing.assert_frame_equal(got,ref,check_dtype=False,atol=1e-10,rtol=1e-10)
        print("Verification complete.")
    else:
        analyze(root,output)
        validation_summary(root,output)
        historical_overlap(root,pd.read_csv(_models.study_data(root) / "inputs/grouped_partitions.csv"),output)
        print(output)


if __name__=="__main__":
    main()
