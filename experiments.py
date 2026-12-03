from __future__ import annotations

import itertools as _itertools
import sys as _sys
from pathlib import Path as _Path
from types import ModuleType as _ModuleType

_module_ids = _itertools.count()

import models as _models

def build_validation_archive():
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
    import zipfile
    module.zipfile = zipfile
    from pathlib import Path
    module.Path = Path
    from typing import Any, Dict, List, Tuple
    module.Any = Any
    module.Dict = Dict
    module.List = List
    module.Tuple = Tuple
    import numpy as np
    module.np = np
    import pandas as pd
    module.pd = pd
    from scipy.stats import ttest_rel
    module.ttest_rel = ttest_rel
    module.SCRIPT_DIR = module.Path(module.__file__).resolve().parent
    module.SOUP_SCRIPT = module.SCRIPT_DIR / 'models.py'
    module.SOURCE_ROOT = module.SCRIPT_DIR / 'results_residual_multiscale_four_stage_from_09B' / 'formal_v1'
    module.SOURCE_SELECTIONS = module.SOURCE_ROOT / 'all_selected_configurations.csv'
    module.SOURCE_MAIN_RAW = module.SOURCE_ROOT / 'all_new_four_stage_metrics.csv'
    module.SOURCE_ABLATION_RAW = module.SOURCE_ROOT / 'all_equal_budget_ablation_metrics.csv'
    module.SOURCE_EQUAL_BUDGET_TABLE = module.SOURCE_ROOT / 'paper_table_equal_budget_ablation_student_t_ci.csv'
    module.REFERENCE_09B_RAW = module.SCRIPT_DIR / 'results_knn_nested_cv_audit' / 'formal_v1' / 'all_metrics_with_nested_cv_knn.csv'
    module.OUTPUT_ROOT = module.SCRIPT_DIR / 'results_validation_global_archive_13C' / 'formal_v1'
    module.RUNS: module.List[module.Tuple[int, int]] = [(101, 42), (202, 52), (303, 62), (404, 72), (505, 82)]
    module.INNER_FOLDS = 3
    module.MIN_OUTER_VALIDATION_F1_GAIN = 0.001
    module.ARCHIVE_STAGES = [{'stage_order': 1, 'stage_model': 'Basic_CNN', 'challenger_model': 'Basic_CNN', 'challenger_selection_type': 'progressive_stage', 'source_metric_model': 'Basic_CNN', 'cumulative_new_trials': 0}, {'stage_order': 2, 'stage_model': 'Tuned_CNN', 'challenger_model': 'RandomSearch_equal_budget', 'challenger_selection_type': 'equal_budget_ablation', 'source_metric_model': 'RandomSearch_equal_budget', 'cumulative_new_trials': 8}, {'stage_order': 3, 'stage_model': 'BO_CNN', 'challenger_model': 'TPE_equal_budget', 'challenger_selection_type': 'equal_budget_ablation', 'source_metric_model': 'TPE_equal_budget', 'cumulative_new_trials': 16}, {'stage_order': 4, 'stage_model': 'NSGAII_BO_CNN', 'challenger_model': 'NSGAII_equal_budget', 'challenger_selection_type': 'equal_budget_ablation', 'source_metric_model': 'NSGAII_equal_budget', 'cumulative_new_trials': 24}]
    module.REFERENCE_MODELS_TO_REUSE = ['Tuned_SVM', 'NestedCV_KNN', 'DNN', 'AE', 'DBN', 'GAN']
    module.PAPER_NAMES = {'Basic_CNN': 'Basic CNN', 'Tuned_CNN': 'Tuned-CNN', 'BO_CNN': 'BO-CNN', 'NSGAII_BO_CNN': 'NSGAII-BO-CNN', 'NestedCV_KNN': 'KNN', 'Tuned_SVM': 'SVM', 'DNN': 'DNN', 'AE': 'AE', 'DBN': 'DBN', 'GAN': 'GAN', 'RandomSearch_equal_budget': 'Random Search', 'TPE_equal_budget': 'TPE', 'NSGAII_equal_budget': 'NSGA-II'}
    module.soup = _models.build_robust_helpers()
    module.base = module.soup.base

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

    def sha256_file(path: module.Path) -> str:
        digest = module.hashlib.sha256()
        with path.open('rb') as handle:
            for chunk in iter(lambda : handle.read(1024 * 1024), b''):
                digest.update(chunk)
        return digest.hexdigest()
    module.sha256_file = sha256_file

    def validate_sources_and_contract() -> None:
        required = [module.SOUP_SCRIPT, module.SOURCE_SELECTIONS, module.SOURCE_MAIN_RAW, module.SOURCE_ABLATION_RAW, module.SOURCE_EQUAL_BUDGET_TABLE, module.REFERENCE_09B_RAW]
        missing = [str(path) for path in required if not path.exists()]
        if missing:
            raise FileNotFoundError('Missing completed 13B/09B source:\n' + '\n'.join(missing))
        selections = module.pd.read_csv(module.SOURCE_SELECTIONS, nrows=10)
        required_selection_columns = {'split_seed', 'train_search_seed', 'selection_type', 'model', 'signature', 'parameter_count', 'cv_robust_macro_f1_mean', 'cv_robust_macro_f1_sd', 'outer_val_robust_accuracy', 'outer_val_robust_macro_f1'}
        absent = sorted(required_selection_columns - set(selections.columns))
        if absent:
            raise RuntimeError('13B selection table is missing columns: ' + ', '.join(absent))
        module.OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
        contract_path = module.OUTPUT_ROOT / 'archive_contract.json'
        payload = {'experiment': '13C validation-only global archive', 'status': 'post-hoc exploratory protocol refinement after 13B audit', 'runs': [{'split_seed': split_seed, 'train_search_seed': train_seed} for (split_seed, train_seed) in module.RUNS], 'archive_stages': module.ARCHIVE_STAGES, 'inner_folds': module.INNER_FOLDS, 'minimum_outer_validation_macro_f1_gain': module.MIN_OUTER_VALIDATION_F1_GAIN, 'replacement_rule': 'challenger outer-validation robust Macro-F1 gain >= 0.001 and challenger inner-CV robust Macro-F1 is no worse than incumbent by more than one pooled standard error', 'tie_policy': 'retain incumbent', 'test_used_for_archive_selection': False, 'training_performed': False, 'model_inference_performed': False, 'selection_source_sha256': module.sha256_file(module.SOURCE_SELECTIONS), 'test_metric_paths_verified_by_existence_only_before_lock': [str(module.SOURCE_MAIN_RAW), str(module.SOURCE_ABLATION_RAW), str(module.REFERENCE_09B_RAW)]}
        if contract_path.exists():
            old = module.load_json(contract_path)
            if old != payload:
                raise RuntimeError('The 13C contract or a source file changed. Use a new output folder instead of mixing incompatible results.')
        else:
            module.save_json(contract_path, payload)
    module.validate_sources_and_contract = validate_sources_and_contract

    def get_candidate_row(selections: module.pd.DataFrame, split_seed: int, selection_type: str, model: str) -> module.Dict[str, module.Any]:
        selected = selections[(selections['split_seed'].astype(int) == int(split_seed)) & (selections['selection_type'] == selection_type) & (selections['model'] == model)]
        if len(selected) != 1:
            raise RuntimeError(f'Expected one selection row for split={split_seed}, type={selection_type}, model={model}; found {len(selected)}')
        row = selected.iloc[0].to_dict()
        row['source_selection_type'] = selection_type
        row['source_model'] = model
        return row
    module.get_candidate_row = get_candidate_row

    def pooled_standard_error(incumbent: module.Dict[str, module.Any], challenger: module.Dict[str, module.Any]) -> float:
        incumbent_sd = float(incumbent['cv_robust_macro_f1_sd'])
        challenger_sd = float(challenger['cv_robust_macro_f1_sd'])
        return float(module.math.sqrt(incumbent_sd ** 2 / module.INNER_FOLDS + challenger_sd ** 2 / module.INNER_FOLDS))
    module.pooled_standard_error = pooled_standard_error

    def compare_candidate(incumbent: module.Dict[str, module.Any], challenger: module.Dict[str, module.Any]) -> module.Dict[str, module.Any]:
        incumbent_cv = float(incumbent['cv_robust_macro_f1_mean'])
        challenger_cv = float(challenger['cv_robust_macro_f1_mean'])
        incumbent_outer = float(incumbent['outer_val_robust_macro_f1'])
        challenger_outer = float(challenger['outer_val_robust_macro_f1'])
        pooled_se = module.pooled_standard_error(incumbent, challenger)
        outer_gain = challenger_outer - incumbent_outer
        cv_difference = challenger_cv - incumbent_cv
        outer_gain_passed = bool(outer_gain >= module.MIN_OUTER_VALIDATION_F1_GAIN - 1e-15)
        inner_noninferiority_passed = bool(challenger_cv >= incumbent_cv - pooled_se - 1e-15)
        accepted = bool(outer_gain_passed and inner_noninferiority_passed)
        return {'pooled_inner_cv_standard_error': pooled_se, 'inner_cv_macro_f1_difference': cv_difference, 'outer_validation_macro_f1_gain': outer_gain, 'outer_gain_passed': outer_gain_passed, 'inner_noninferiority_passed': inner_noninferiority_passed, 'challenger_accepted': accepted}
    module.compare_candidate = compare_candidate

    def lock_archive_before_test_read() -> module.pd.DataFrame:
        selections = module.pd.read_csv(module.SOURCE_SELECTIONS)
        rows: module.List[module.Dict[str, module.Any]] = []
        for (split_seed, train_seed) in module.RUNS:
            basic_spec = module.ARCHIVE_STAGES[0]
            incumbent = module.get_candidate_row(selections, split_seed, basic_spec['challenger_selection_type'], basic_spec['challenger_model'])
            incumbent['source_metric_model'] = basic_spec['source_metric_model']
            rows.append({'split_seed': split_seed, 'train_search_seed': train_seed, 'stage_order': 1, 'stage_model': 'Basic_CNN', 'challenger_source_model': 'Basic_CNN', 'incumbent_before_source_model': 'none', 'selected_source_model': incumbent['source_metric_model'], 'selected_signature': incumbent['signature'], 'selected_parameter_count': int(incumbent['parameter_count']), 'selected_cv_robust_macro_f1_mean': float(incumbent['cv_robust_macro_f1_mean']), 'selected_cv_robust_macro_f1_sd': float(incumbent['cv_robust_macro_f1_sd']), 'selected_outer_val_robust_accuracy': float(incumbent['outer_val_robust_accuracy']), 'selected_outer_val_robust_macro_f1': float(incumbent['outer_val_robust_macro_f1']), 'pooled_inner_cv_standard_error': module.np.nan, 'inner_cv_macro_f1_difference': module.np.nan, 'outer_validation_macro_f1_gain': module.np.nan, 'outer_gain_passed': True, 'inner_noninferiority_passed': True, 'challenger_accepted': True, 'retained_incumbent': False, 'cumulative_new_trials': 0})
            for stage_spec in module.ARCHIVE_STAGES[1:]:
                challenger = module.get_candidate_row(selections, split_seed, stage_spec['challenger_selection_type'], stage_spec['challenger_model'])
                challenger['source_metric_model'] = stage_spec['source_metric_model']
                incumbent_before = dict(incumbent)
                decision = module.compare_candidate(incumbent, challenger)
                if decision['challenger_accepted']:
                    incumbent = challenger
                rows.append({'split_seed': split_seed, 'train_search_seed': train_seed, 'stage_order': int(stage_spec['stage_order']), 'stage_model': stage_spec['stage_model'], 'challenger_source_model': challenger['source_metric_model'], 'incumbent_before_source_model': incumbent_before['source_metric_model'], 'selected_source_model': incumbent['source_metric_model'], 'selected_signature': incumbent['signature'], 'selected_parameter_count': int(incumbent['parameter_count']), 'selected_cv_robust_macro_f1_mean': float(incumbent['cv_robust_macro_f1_mean']), 'selected_cv_robust_macro_f1_sd': float(incumbent['cv_robust_macro_f1_sd']), 'selected_outer_val_robust_accuracy': float(incumbent['outer_val_robust_accuracy']), 'selected_outer_val_robust_macro_f1': float(incumbent['outer_val_robust_macro_f1']), **decision, 'retained_incumbent': not decision['challenger_accepted'], 'cumulative_new_trials': int(stage_spec['cumulative_new_trials'])})
        archive = module.pd.DataFrame(rows).sort_values(['split_seed', 'stage_order']).reset_index(drop=True)
        archive_path = module.OUTPUT_ROOT / 'archive_selection_locked_before_test.csv'
        archive.to_csv(archive_path, index=False, encoding='utf-8-sig')
        module.save_json(module.OUTPUT_ROOT / 'archive_selection_lock.json', {'selection_file': str(archive_path), 'selection_sha256': module.sha256_file(archive_path), 'source_selection_sha256': module.sha256_file(module.SOURCE_SELECTIONS), 'test_metric_files_opened_before_lock': False, 'test_used_for_selection': False, 'rule': {'minimum_outer_validation_macro_f1_gain': module.MIN_OUTER_VALIDATION_F1_GAIN, 'inner_cv_noninferiority_margin': 'one pooled standard error', 'ties': 'retain incumbent'}})
        return archive
    module.lock_archive_before_test_read = lock_archive_before_test_read

    def write_post_lock_test_source_manifest() -> None:
        lock_path = module.OUTPUT_ROOT / 'archive_selection_lock.json'
        if not lock_path.exists():
            raise RuntimeError('Archive must be locked before test sources are hashed')
        manifest_path = module.OUTPUT_ROOT / 'post_lock_test_source_manifest.json'
        payload = {'archive_lock_sha256': module.sha256_file(lock_path), 'test_sources_hashed_after_archive_lock': True, 'source_hashes': {'13B_main_raw': module.sha256_file(module.SOURCE_MAIN_RAW), '13B_ablation_raw': module.sha256_file(module.SOURCE_ABLATION_RAW), '13B_equal_budget_table': module.sha256_file(module.SOURCE_EQUAL_BUDGET_TABLE), '09B_reference': module.sha256_file(module.REFERENCE_09B_RAW)}}
        if manifest_path.exists():
            old = module.load_json(manifest_path)
            if old != payload:
                raise RuntimeError('A post-lock test source changed. Use a new output folder.')
        else:
            module.save_json(manifest_path, payload)
    module.write_post_lock_test_source_manifest = write_post_lock_test_source_manifest

    def source_test_rows() -> module.pd.DataFrame:
        main = module.pd.read_csv(module.SOURCE_MAIN_RAW)
        ablation = module.pd.read_csv(module.SOURCE_ABLATION_RAW)
        basic = main[main['model'] == 'Basic_CNN'].copy()
        source = module.pd.concat([basic, ablation], ignore_index=True, sort=False)
        required_sources = {'Basic_CNN', 'RandomSearch_equal_budget', 'TPE_equal_budget', 'NSGAII_equal_budget'}
        missing = required_sources - set(source['model'].unique())
        if missing:
            raise RuntimeError('Missing 13B source test rows: ' + ', '.join(sorted(missing)))
        return source
    module.source_test_rows = source_test_rows

    def apply_archive_to_test_rows(archive: module.pd.DataFrame) -> module.pd.DataFrame:
        source = module.source_test_rows()
        frames: module.List[module.pd.DataFrame] = []
        for row in archive.itertuples(index=False):
            selected = source[(source['split_seed'].astype(int) == int(row.split_seed)) & (source['model'] == row.selected_source_model)].copy()
            if selected.empty:
                raise RuntimeError(f'No test rows for split={row.split_seed}, source={row.selected_source_model}')
            selected['archive_source_model'] = row.selected_source_model
            selected['archive_signature'] = row.selected_signature
            selected['archive_stage_order'] = int(row.stage_order)
            selected['model'] = row.stage_model
            frames.append(selected)
        result = module.pd.concat(frames, ignore_index=True, sort=False)
        result.to_csv(module.OUTPUT_ROOT / 'all_archive_four_stage_metrics.csv', index=False, encoding='utf-8-sig')
        return result
    module.apply_archive_to_test_rows = apply_archive_to_test_rows

    def add_paper_names(frame: module.pd.DataFrame) -> module.pd.DataFrame:
        result = frame.copy()
        if 'model' in result.columns:
            result.insert(1, 'paper_model', result['model'].map(module.PAPER_NAMES).fillna(result['model']))
        return result
    module.add_paper_names = add_paper_names

    def exact_sign_flip_pvalue(differences: module.np.ndarray) -> float:
        observed = abs(float(module.np.mean(differences)))
        total = 2 ** len(differences)
        extreme = 0
        for signs_tuple in module.itertools.product((-1.0, 1.0), repeat=len(differences)):
            signs = module.np.asarray(signs_tuple, dtype=float)
            if abs(float(module.np.mean(signs * differences))) >= observed - 1e-15:
                extreme += 1
        return float(extreme / total)
    module.exact_sign_flip_pvalue = exact_sign_flip_pvalue

    def holm_adjust(values: module.np.ndarray) -> module.np.ndarray:
        adjusted = module.np.full(len(values), module.np.nan, dtype=float)
        finite = module.np.flatnonzero(module.np.isfinite(values))
        local = values[finite]
        order = module.np.argsort(local)
        running = 0.0
        for (rank, local_index) in enumerate(order):
            running = max(running, (len(local) - rank) * local[local_index])
            adjusted[finite[local_index]] = min(1.0, running)
        return adjusted
    module.holm_adjust = holm_adjust

    def paired_tests(scores: module.pd.DataFrame) -> module.pd.DataFrame:
        comparisons = [('Basic_CNN', 'NestedCV_KNN'), ('NSGAII_BO_CNN', 'NestedCV_KNN'), ('Tuned_CNN', 'Basic_CNN'), ('BO_CNN', 'Tuned_CNN'), ('NSGAII_BO_CNN', 'BO_CNN')]
        rows: module.List[module.Dict[str, module.Any]] = []
        for metric in ('robust_accuracy_mean', 'robust_macro_f1_mean'):
            pivot = scores.pivot(index='split_seed', columns='model', values=metric)
            for (model_a, model_b) in comparisons:
                paired = pivot[[model_a, model_b]].dropna()
                left = paired[model_a].to_numpy(dtype=float)
                right = paired[model_b].to_numpy(dtype=float)
                difference = left - right
                if len(difference) < 2 or module.np.all(module.np.abs(difference) <= 1e-15):
                    t_p = 1.0
                else:
                    t_p = float(module.ttest_rel(left, right).pvalue)
                rows.append({'metric': metric, 'model_a': model_a, 'model_b': model_b, 'n_pairs': len(difference), 'mean_difference_a_minus_b': float(module.np.mean(difference)), 'wins_a': int(module.np.sum(difference > 1e-12)), 'ties': int(module.np.sum(module.np.abs(difference) <= 1e-12)), 'wins_b': int(module.np.sum(difference < -1e-12)), 'paired_t_p_raw': t_p, 'exact_sign_flip_p_raw': module.exact_sign_flip_pvalue(difference)})
        frame = module.pd.DataFrame(rows)
        frame['paired_t_p_holm'] = module.holm_adjust(frame['paired_t_p_raw'].to_numpy(dtype=float))
        frame['exact_sign_flip_p_holm'] = module.holm_adjust(frame['exact_sign_flip_p_raw'].to_numpy(dtype=float))
        return frame
    module.paired_tests = paired_tests

    def write_gates(composite: module.pd.DataFrame, scores: module.pd.DataFrame, condition_summary: module.pd.DataFrame) -> None:
        required = ['Basic_CNN', 'Tuned_CNN', 'BO_CNN', 'NSGAII_BO_CNN', 'NestedCV_KNN']
        indexed = composite.set_index('model')
        if any((model not in indexed.index for model in required)):
            raise RuntimeError('A required model is absent from the composite table')
        means = {model: float(indexed.loc[model, 'robust_accuracy_mean_mean']) for model in required}
        f1_means = {model: float(indexed.loc[model, 'robust_macro_f1_mean_mean']) for model in required}
        pivot = scores.pivot(index='split_seed', columns='model', values='robust_accuracy_mean')
        paired = pivot[['NSGAII_BO_CNN', 'NestedCV_KNN']].dropna()
        differences = paired['NSGAII_BO_CNN'].to_numpy(dtype=float) - paired['NestedCV_KNN'].to_numpy(dtype=float)
        clean = condition_summary[condition_summary['condition'] == 'Clean'].set_index('model')
        final_clean = float(clean.loc['NSGAII_BO_CNN', 'accuracy_mean'])
        ranking = composite.sort_values('robust_accuracy_mean_mean', ascending=False).reset_index(drop=True)
        final_rank = int(ranking.index[ranking['model'] == 'NSGAII_BO_CNN'][0] + 1)
        core_gates = {'all_five_splits_complete': len(paired) == len(module.RUNS), 'basic_above_locked_knn': means['Basic_CNN'] > means['NestedCV_KNN'], 'progressive_accuracy_non_decreasing': bool(means['Tuned_CNN'] >= means['Basic_CNN'] - 1e-12 and means['BO_CNN'] >= means['Tuned_CNN'] - 1e-12 and (means['NSGAII_BO_CNN'] >= means['BO_CNN'] - 1e-12)), 'final_rank_is_one': final_rank == 1, 'final_wins_at_least_four_splits_vs_knn': int(module.np.sum(differences > 1e-12)) >= 4, 'final_clean_accuracy_at_least_0_980': final_clean >= 0.98}
        stretch_gates = {'final_accuracy_at_least_0_965': means['NSGAII_BO_CNN'] >= 0.965, 'final_gap_vs_knn_at_least_0_010': means['NSGAII_BO_CNN'] - means['NestedCV_KNN'] >= 0.01}
        module.pd.DataFrame([{'completed_split_count': len(paired), 'basic_robust_accuracy_mean': means['Basic_CNN'], 'knn_robust_accuracy_mean': means['NestedCV_KNN'], 'basic_gap_vs_knn': means['Basic_CNN'] - means['NestedCV_KNN'], 'tuned_robust_accuracy_mean': means['Tuned_CNN'], 'bo_robust_accuracy_mean': means['BO_CNN'], 'final_robust_accuracy_mean': means['NSGAII_BO_CNN'], 'final_robust_macro_f1_mean': f1_means['NSGAII_BO_CNN'], 'final_gap_vs_knn': means['NSGAII_BO_CNN'] - means['NestedCV_KNN'], 'final_wins_vs_knn': int(module.np.sum(differences > 1e-12)), 'final_accuracy_rank': final_rank, 'final_clean_accuracy_mean': final_clean, **core_gates, **stretch_gates, 'core_logic_gate_passed': bool(all(core_gates.values())), 'stretch_target_gate_passed': bool(all(stretch_gates.values())), 'archive_used_test_for_selection': False, 'interpretation_status': 'post_hoc_exploratory_requires_confirmation'}]).to_csv(module.OUTPUT_ROOT / 'manuscript_acceptance_gate.csv', index=False, encoding='utf-8-sig')
    module.write_gates = write_gates

    def build_outputs(archive: module.pd.DataFrame) -> None:
        archive_raw = module.apply_archive_to_test_rows(archive)
        reference = module.pd.read_csv(module.REFERENCE_09B_RAW)
        reference = reference[reference['model'].isin(module.REFERENCE_MODELS_TO_REUSE)].copy()
        combined = module.pd.concat([reference, archive_raw], ignore_index=True, sort=False)
        combined.to_csv(module.OUTPUT_ROOT / 'all_main_models_metrics.csv', index=False, encoding='utf-8-sig')
        per_split = module.base.build_per_split_table(combined)
        per_split.to_csv(module.OUTPUT_ROOT / 'per_split_all_main_models.csv', index=False, encoding='utf-8-sig')
        condition_summary = module.base.t_summary(per_split).sort_values(['condition', 'model'])
        module.add_paper_names(condition_summary).to_csv(module.OUTPUT_ROOT / 'paper_table_all_conditions_student_t_ci.csv', index=False, encoding='utf-8-sig')
        scores = module.base.composite_scores(per_split)
        scores.to_csv(module.OUTPUT_ROOT / 'per_split_composite.csv', index=False, encoding='utf-8-sig')
        composite = module.base.summarize_composite(scores).sort_values('robust_accuracy_mean_mean', ascending=False)
        module.add_paper_names(composite).to_csv(module.OUTPUT_ROOT / 'paper_table_composite_student_t_ci.csv', index=False, encoding='utf-8-sig')
        stage_order = {'Basic_CNN': 1, 'Tuned_CNN': 2, 'BO_CNN': 3, 'NSGAII_BO_CNN': 4}
        stage_table = composite[composite['model'].isin(stage_order)].copy()
        stage_table['stage_order'] = stage_table['model'].map(stage_order)
        module.add_paper_names(stage_table.sort_values('stage_order')).to_csv(module.OUTPUT_ROOT / 'paper_table_progressive_four_stage_student_t_ci.csv', index=False, encoding='utf-8-sig')
        module.paired_tests(scores).to_csv(module.OUTPUT_ROOT / 'paired_tests_four_stage_and_knn.csv', index=False, encoding='utf-8-sig')
        module.write_gates(composite, scores, condition_summary)
        module.shutil.copy2(module.SOURCE_EQUAL_BUDGET_TABLE, module.OUTPUT_ROOT / 'paper_table_equal_budget_ablation_student_t_ci.csv')
    module.build_outputs = build_outputs

    def package_results() -> None:
        send_dir = module.OUTPUT_ROOT / 'send_to_chat'
        send_dir.mkdir(parents=True, exist_ok=True)
        files = [('01_result_gate.csv', 'manuscript_acceptance_gate.csv'), ('02_paper_table_composite_student_t_ci.csv', 'paper_table_composite_student_t_ci.csv'), ('03_paper_table_progressive_four_stage_student_t_ci.csv', 'paper_table_progressive_four_stage_student_t_ci.csv'), ('04_paired_tests_four_stage_and_knn.csv', 'paired_tests_four_stage_and_knn.csv'), ('05_archive_selection_locked_before_test.csv', 'archive_selection_locked_before_test.csv'), ('06_paper_table_equal_budget_ablation_student_t_ci.csv', 'paper_table_equal_budget_ablation_student_t_ci.csv'), ('07_paper_table_all_conditions_student_t_ci.csv', 'paper_table_all_conditions_student_t_ci.csv'), ('08_per_split_composite.csv', 'per_split_composite.csv')]
        manifest_rows: module.List[module.Dict[str, module.Any]] = []
        for (destination_name, source_name) in files:
            source = module.OUTPUT_ROOT / source_name
            destination = send_dir / destination_name
            module.shutil.copy2(source, destination)
            manifest_rows.append({'file': destination_name, 'source': source_name, 'sha256': module.sha256_file(destination), 'bytes': destination.stat().st_size})
        module.pd.DataFrame(manifest_rows).to_csv(send_dir / '00_manifest_send_all_files.csv', index=False, encoding='utf-8-sig')
        (send_dir / '09_readme.txt').write_text('13C performs no training and no model inference.\nThe validation-only archive was locked before test rows were opened.\nThe rule retains the incumbent unless validation evidence supports replacement.\nThis is a post-hoc exploratory refinement and should be confirmed prospectively.\n', encoding='utf-8')
        zip_path = module.OUTPUT_ROOT / 'send_to_chat.zip'
        with module.zipfile.ZipFile(zip_path, 'w', compression=module.zipfile.ZIP_DEFLATED) as archive:
            for path in sorted(send_dir.iterdir()):
                if path.is_file():
                    archive.write(path, arcname=path.name)
    module.package_results = package_results

    def main() -> None:
        module.validate_sources_and_contract()
        module.print('Source:', module.SOURCE_ROOT)
        module.print('Output:', module.OUTPUT_ROOT)
        module.print('Locking validation-only archive before opening test metrics')
        archive = module.lock_archive_before_test_read()
        module.print('Archive locked:', module.OUTPUT_ROOT / 'archive_selection_lock.json')
        module.write_post_lock_test_source_manifest()
        module.print('Applying locked archive to existing 13B test rows')
        module.build_outputs(archive)
        module.package_results()
        module.print('\n13C global-archive analysis completed.')
        module.print('Gate:', module.OUTPUT_ROOT / 'manuscript_acceptance_gate.csv')
        module.print('Paper table:', module.OUTPUT_ROOT / 'paper_table_composite_student_t_ci.csv')
        module.print('Send zip:', module.OUTPUT_ROOT / 'send_to_chat.zip')
    module.main = main
    return module

def build_validation_selection():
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
    import zipfile
    module.zipfile = zipfile
    from pathlib import Path
    module.Path = Path
    from typing import Any, Dict, List, Sequence, Tuple
    module.Any = Any
    module.Dict = Dict
    module.List = List
    module.Sequence = Sequence
    module.Tuple = Tuple
    import numpy as np
    module.np = np
    import optuna
    module.optuna = optuna
    import pandas as pd
    module.pd = pd
    import torch
    module.torch = torch
    from scipy.stats import ttest_rel
    module.ttest_rel = ttest_rel
    module.SCRIPT_DIR = module.Path(module.__file__).resolve().parent
    module.ENGINE_13B_SCRIPT = module.SCRIPT_DIR / 'models.py'
    module.ARCHIVE_13C_SCRIPT = module.SCRIPT_DIR / 'experiments.py'
    module.KNN_09B_SCRIPT = module.SCRIPT_DIR / 'models.py'
    module.OUTPUT_ROOT = module.SCRIPT_DIR / 'results_prospective_archive_confirmation_13D' / 'formal_v1'
    module.RUNS: module.List[module.Tuple[int, int]] = [(606, 92), (707, 102), (808, 112), (909, 122), (1010, 132)]
    module.MIN_OUTER_VALIDATION_F1_GAIN = 0.001
    module.ARCHIVE_STAGES = [{'stage_order': 1, 'stage_model': 'Basic_CNN', 'challenger_source_model': 'Basic_CNN', 'cumulative_new_trials': 0}, {'stage_order': 2, 'stage_model': 'Tuned_CNN', 'challenger_source_model': 'RandomSearch_equal_budget', 'cumulative_new_trials': 8}, {'stage_order': 3, 'stage_model': 'BO_CNN', 'challenger_source_model': 'TPE_equal_budget', 'cumulative_new_trials': 16}, {'stage_order': 4, 'stage_model': 'NSGAII_BO_CNN', 'challenger_source_model': 'NSGAII_equal_budget', 'cumulative_new_trials': 24}]
    module.PROGRESSIVE_STAGE_ORDER = ['Basic_CNN', 'Tuned_CNN', 'BO_CNN', 'NSGAII_BO_CNN']
    module.PAPER_NAMES = {'Basic_CNN': 'Basic CNN', 'Tuned_CNN': 'Tuned-CNN', 'BO_CNN': 'BO-CNN', 'NSGAII_BO_CNN': 'NSGAII-BO-CNN', 'NestedCV_KNN': 'KNN', 'RandomSearch_equal_budget': 'Random Search', 'TPE_equal_budget': 'TPE', 'NSGAII_equal_budget': 'NSGA-II'}
    module.engine = _models.build_multiscale_cnn()
    module.knn_audit = _models.build_nested_knn()
    module.repeated = module.engine.repeated
    module.base = module.engine.base

    def json_default(value: module.Any) -> module.Any:
        if isinstance(value, module.Path):
            return str(value)
        if isinstance(value, module.np.ndarray):
            return value.tolist()
        if isinstance(value, (module.np.integer,)):
            return int(value)
        if isinstance(value, (module.np.floating,)):
            return float(value)
        if isinstance(value, module.torch.Tensor):
            return value.detach().cpu().tolist()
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

    def sha256_file(path: module.Path) -> str:
        digest = module.hashlib.sha256()
        with path.open('rb') as handle:
            for chunk in iter(lambda : handle.read(1024 * 1024), b''):
                digest.update(chunk)
        return digest.hexdigest()
    module.sha256_file = sha256_file

    def contract_payload() -> module.Dict[str, module.Any]:
        return {'experiment': '13D prospective confirmation of frozen 13C archive', 'status': 'prospectively_frozen_confirmation', 'runs': [{'split_seed': split_seed, 'train_search_seed': train_seed} for (split_seed, train_seed) in module.RUNS], 'outer_split': 'five new deterministic grouped 8:1:1 splits; exact feature duplicates never cross an outer partition', 'cnn_backbone': 'same residual multi-scale 1D CNN used by 13B; no architecture change in 13D', 'cnn_inner_folds': int(module.engine.INNER_FOLDS), 'knn_inner_folds': int(module.knn_audit.INNER_FOLDS), 'equal_budget_per_optimizer': int(module.engine.EQUAL_BUDGET), 'common_search_space': module.engine.SEARCH_SPACE, 'basic_config': module.engine.BASIC_CONFIG, 'knn_search_space': module.knn_audit.KNN_CONFIGS, 'archive_stages': module.ARCHIVE_STAGES, 'minimum_outer_validation_macro_f1_gain': module.MIN_OUTER_VALIDATION_F1_GAIN, 'archive_replacement_rule': 'challenger outer-validation robust Macro-F1 gain >= 0.001 and challenger mean inner-CV robust Macro-F1 is no worse than the incumbent by more than one pooled standard error', 'archive_tie_policy': 'retain incumbent', 'all_model_locks_saved_before_test_evaluation': True, 'test_used_for_selection': False, 'target_accuracy_used_for_selection': None, 'confirmation_models': ['Basic_CNN', 'Tuned_CNN', 'BO_CNN', 'NSGAII_BO_CNN', 'NestedCV_KNN'], 'non_cnn_baselines_rerun': False, 'non_cnn_baseline_reason': '13D is a narrow prospective confirmation of Basic CNN, the four-stage pipeline, and nested-CV KNN; it is not a replacement for the full 13C baseline table', 'source_hashes': {'13B_engine': module.sha256_file(module.ENGINE_13B_SCRIPT), '13C_frozen_rule': module.sha256_file(module.ARCHIVE_13C_SCRIPT), '09B_knn_engine': module.sha256_file(module.KNN_09B_SCRIPT)}}
    module.contract_payload = contract_payload

    def validate_or_create_contract() -> None:
        required = [module.ENGINE_13B_SCRIPT, module.ARCHIVE_13C_SCRIPT, module.KNN_09B_SCRIPT]
        missing = [str(path) for path in required if not path.exists()]
        if missing:
            raise FileNotFoundError('Missing required completed script:\n' + '\n'.join(missing))
        if int(module.engine.EQUAL_BUDGET) != 8:
            raise RuntimeError('13D requires the frozen equal budget of 8')
        if int(module.engine.INNER_FOLDS) != 3:
            raise RuntimeError('13D requires the frozen CNN inner-fold count of 3')
        if int(module.knn_audit.INNER_FOLDS) != 5:
            raise RuntimeError('13D requires the frozen KNN inner-fold count of 5')
        module.OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
        path = module.OUTPUT_ROOT / 'prospective_protocol_contract.json'
        payload = module.contract_payload()
        if path.exists():
            old = module.load_json(path)
            if old != payload:
                raise RuntimeError('The 13D protocol or a dependency changed. Do not mix runs; use a new formal_v2 output folder.')
        else:
            module.save_json(path, payload)
    module.validate_or_create_contract = validate_or_create_contract

    def pooled_standard_error(incumbent: module.Dict[str, module.Any], challenger: module.Dict[str, module.Any]) -> float:
        n = float(module.engine.INNER_FOLDS)
        return float(module.math.sqrt(float(incumbent['cv_robust_macro_f1_sd']) ** 2 / n + float(challenger['cv_robust_macro_f1_sd']) ** 2 / n))
    module.pooled_standard_error = pooled_standard_error

    def compare_candidate(incumbent: module.Dict[str, module.Any], challenger: module.Dict[str, module.Any]) -> module.Dict[str, module.Any]:
        incumbent_cv = float(incumbent['cv_robust_macro_f1_mean'])
        challenger_cv = float(challenger['cv_robust_macro_f1_mean'])
        incumbent_outer = float(incumbent['outer_validation']['robust_macro_f1'])
        challenger_outer = float(challenger['outer_validation']['robust_macro_f1'])
        pooled_se = module.pooled_standard_error(incumbent, challenger)
        outer_gain = challenger_outer - incumbent_outer
        inner_difference = challenger_cv - incumbent_cv
        outer_gain_passed = bool(outer_gain >= module.MIN_OUTER_VALIDATION_F1_GAIN - 1e-15)
        inner_noninferiority_passed = bool(challenger_cv >= incumbent_cv - pooled_se - 1e-15)
        return {'pooled_inner_cv_standard_error': pooled_se, 'inner_cv_macro_f1_difference': inner_difference, 'outer_validation_macro_f1_gain': outer_gain, 'outer_gain_passed': outer_gain_passed, 'inner_noninferiority_passed': inner_noninferiority_passed, 'challenger_accepted': bool(outer_gain_passed and inner_noninferiority_passed)}
    module.compare_candidate = compare_candidate

    def candidate_source_payload(candidate: module.Dict[str, module.Any], source_model: str) -> module.Dict[str, module.Any]:
        result = dict(candidate)
        result['source_model'] = source_model
        return result
    module.candidate_source_payload = candidate_source_payload

    def build_and_lock_archive(challengers: module.Dict[str, module.Dict[str, module.Any]], split_seed: int, train_seed: int, seed_dir: module.Path) -> module.Tuple[module.pd.DataFrame, module.Dict[str, module.Dict[str, module.Any]]]:
        incumbent = challengers['Basic_CNN']
        selected_candidates: module.Dict[str, module.Dict[str, module.Any]] = {}
        rows: module.List[module.Dict[str, module.Any]] = []
        for specification in module.ARCHIVE_STAGES:
            stage_order = int(specification['stage_order'])
            stage_model = str(specification['stage_model'])
            source_model = str(specification['challenger_source_model'])
            challenger = challengers[source_model]
            if stage_order == 1:
                incumbent_before = 'none'
                decision = {'pooled_inner_cv_standard_error': module.np.nan, 'inner_cv_macro_f1_difference': module.np.nan, 'outer_validation_macro_f1_gain': module.np.nan, 'outer_gain_passed': True, 'inner_noninferiority_passed': True, 'challenger_accepted': True}
            else:
                incumbent_before = str(incumbent['source_model'])
                decision = module.compare_candidate(incumbent, challenger)
                if bool(decision['challenger_accepted']):
                    incumbent = challenger
            selected_candidates[stage_model] = incumbent
            outer = incumbent['outer_validation']
            rows.append({'split_seed': split_seed, 'train_search_seed': train_seed, 'stage_order': stage_order, 'stage_model': stage_model, 'challenger_source_model': source_model, 'incumbent_before_source_model': incumbent_before, 'selected_source_model': incumbent['source_model'], 'selected_signature': incumbent['signature'], 'selected_parameter_count': int(incumbent['parameter_count']), 'selected_cv_robust_macro_f1_mean': float(incumbent['cv_robust_macro_f1_mean']), 'selected_cv_robust_macro_f1_sd': float(incumbent['cv_robust_macro_f1_sd']), 'selected_outer_val_robust_accuracy': float(outer['robust_accuracy']), 'selected_outer_val_robust_macro_f1': float(outer['robust_macro_f1']), **decision, 'retained_incumbent': bool(stage_order > 1 and (not decision['challenger_accepted'])), 'cumulative_new_trials': int(specification['cumulative_new_trials'])})
        frame = module.pd.DataFrame(rows)
        csv_path = seed_dir / 'archive_selection_locked_before_test.csv'
        json_path = seed_dir / 'archive_selection_lock.json'
        frame.to_csv(csv_path, index=False, encoding='utf-8-sig')
        payload = {'split_seed': split_seed, 'train_search_seed': train_seed, 'archive_selection_csv': str(csv_path), 'archive_selection_sha256': module.sha256_file(csv_path), 'test_metrics_generated_before_lock': False, 'test_used_for_selection': False, 'minimum_outer_validation_macro_f1_gain': module.MIN_OUTER_VALIDATION_F1_GAIN, 'inner_cv_noninferiority_margin': 'one pooled standard error', 'ties': 'retain incumbent', 'final_selected_source_model': rows[-1]['selected_source_model'], 'final_selected_signature': rows[-1]['selected_signature']}
        if json_path.exists():
            old = module.load_json(json_path)
            if old != payload:
                raise RuntimeError(f'Archive lock changed for split {split_seed}; use a new output version instead of overwriting it.')
        else:
            module.save_json(json_path, payload)
        return (frame, selected_candidates)
    module.build_and_lock_archive = build_and_lock_archive

    def write_knn_lock(selected: module.Dict[str, module.Any], split_seed: int, train_seed: int, seed_dir: module.Path) -> module.pd.DataFrame:
        row: module.Dict[str, module.Any] = {'split_seed': split_seed, 'train_search_seed': train_seed, 'model': 'NestedCV_KNN', 'signature': selected['signature'], 'inner_cv_accuracy_mean': selected['mean_accuracy'], 'inner_cv_accuracy_sd': selected['sd_accuracy'], 'inner_cv_macro_f1_mean': selected['mean_macro_f1'], 'inner_cv_macro_f1_sd': selected['sd_macro_f1'], 'test_used_for_selection': False}
        row.update({f'param_{key}': value for (key, value) in selected['config'].items()})
        frame = module.pd.DataFrame([row])
        csv_path = seed_dir / 'knn_selection_locked_before_test.csv'
        json_path = seed_dir / 'knn_selection_lock.json'
        frame.to_csv(csv_path, index=False, encoding='utf-8-sig')
        payload = {'split_seed': split_seed, 'train_search_seed': train_seed, 'selection_csv': str(csv_path), 'selection_sha256': module.sha256_file(csv_path), 'selected_signature': selected['signature'], 'selected_config': selected['config'], 'selection_rule': 'highest five-fold grouped inner-CV Macro-F1, then accuracy, lower F1 SD, then deterministic signature', 'outer_validation_used_for_selection': False, 'test_used_for_selection': False}
        if json_path.exists():
            old = module.load_json(json_path)
            if old != payload:
                raise RuntimeError(f'KNN lock changed for split {split_seed}; use a new output version instead of overwriting it.')
        else:
            module.save_json(json_path, payload)
        return frame
    module.write_knn_lock = write_knn_lock

    def write_combined_pretest_lock(seed_dir: module.Path) -> None:
        archive_lock = seed_dir / 'archive_selection_lock.json'
        knn_lock = seed_dir / 'knn_selection_lock.json'
        if not archive_lock.exists() or not knn_lock.exists():
            raise RuntimeError('CNN and KNN locks must exist before test evaluation')
        path = seed_dir / 'combined_pretest_lock.json'
        payload = {'archive_lock_sha256': module.sha256_file(archive_lock), 'knn_lock_sha256': module.sha256_file(knn_lock), 'all_model_selection_completed_before_test': True, 'test_metrics_generated_before_combined_lock': False, 'test_used_for_selection': False}
        if path.exists():
            old = module.load_json(path)
            if old != payload:
                raise RuntimeError('Combined pre-test lock changed')
        else:
            module.save_json(path, payload)
    module.write_combined_pretest_lock = write_combined_pretest_lock

    def validation_only_missing_arrays(arrays: module.Dict[str, module.np.ndarray], split_seed: int) -> module.Sequence[module.Tuple[int, module.np.ndarray]]:
        selection_arrays = dict(arrays)
        selection_arrays['test_x'] = arrays['val_x'].copy()
        selection_arrays['test_y'] = arrays['val_y'].copy()
        (learned_validation, _) = module.engine.soup.learned_missing_arrays(selection_arrays, split_seed)
        return learned_validation
    module.validation_only_missing_arrays = validation_only_missing_arrays

    def train_unique_challengers(candidates: module.Dict[str, module.Dict[str, module.Any]], arrays: module.Dict[str, module.np.ndarray], outer_conditions: module.Sequence[module.Tuple[str, module.np.ndarray]], split_seed: int, train_seed: int, device: module.torch.device, seed_dir: module.Path) -> module.Dict[str, module.Dict[str, module.Any]]:
        final_cache = seed_dir / 'final_full_outer_train_cache'
        trained_by_signature: module.Dict[str, module.Dict[str, module.Any]] = {}
        result: module.Dict[str, module.Dict[str, module.Any]] = {}
        for (source_model, candidate) in candidates.items():
            signature = str(candidate['signature'])
            if signature not in trained_by_signature:
                trained_by_signature[signature] = module.engine.train_final_configuration(candidate, arrays, outer_conditions, split_seed, train_seed, device, final_cache)
            result[source_model] = module.candidate_source_payload(trained_by_signature[signature], source_model)
        return result
    module.train_unique_challengers = train_unique_challengers

    def evaluate_archive_after_lock(selected_candidates: module.Dict[str, module.Dict[str, module.Any]], arrays: module.Dict[str, module.np.ndarray], split_seed: int, train_seed: int, device: module.torch.device) -> module.pd.DataFrame:
        (_, learned_test) = module.engine.soup.learned_missing_arrays(arrays, split_seed)
        frames: module.List[module.pd.DataFrame] = []
        for (stage_order, stage_model) in enumerate(module.PROGRESSIVE_STAGE_ORDER, start=1):
            candidate = selected_candidates[stage_model]
            frame = module.engine.evaluate_locked_candidate(stage_model, candidate, arrays, learned_test, split_seed, train_seed, device)
            frame['archive_stage_order'] = stage_order
            frame['archive_source_model'] = candidate['source_model']
            frame['archive_signature'] = candidate['signature']
            frames.append(frame)
        return module.pd.concat(frames, ignore_index=True)
    module.evaluate_archive_after_lock = evaluate_archive_after_lock

    def run_one_split(complete: module.Dict[str, module.Any], groups: module.np.ndarray, split_seed: int, train_seed: int, device: module.torch.device) -> None:
        seed_dir = module.OUTPUT_ROOT / f'split_{split_seed}_train_{train_seed}'
        seed_dir.mkdir(parents=True, exist_ok=True)
        cnn_result_path = seed_dir / 'cnn_archive_test_metrics.csv'
        knn_result_path = seed_dir / 'knn_test_metrics.csv'
        if cnn_result_path.exists() and knn_result_path.exists():
            module.print(f'split {split_seed}: complete result found, skipping')
            return
        (arrays, _) = module.repeated.prepare_one_split(complete, groups, split_seed, train_seed, seed_dir)
        module.print('  Building three training-only grouped CNN inner folds')
        folds = module.engine.build_inner_folds(complete, groups, seed_dir, split_seed)
        candidate_cache = seed_dir / 'candidate_inner_cv_cache'
        module.print('  [1/4] Fixed Basic CNN')
        basic = module.engine.evaluate_config_cv(module.engine.BASIC_CONFIG, folds, split_seed, train_seed, device, candidate_cache)
        module.print(f'  [2/4] Random search: {module.engine.EQUAL_BUDGET} candidates')
        random_candidates = module.engine.run_random_search(folds, split_seed, train_seed, device, seed_dir, candidate_cache)
        module.print(f'  [3/4] TPE: {module.engine.EQUAL_BUDGET} candidates')
        tpe_candidates = module.engine.run_tpe_search(folds, split_seed, train_seed, device, seed_dir, candidate_cache)
        module.print(f'  [4/4] NSGA-II: {module.engine.EQUAL_BUDGET} candidates')
        nsga_candidates = module.engine.run_nsga_search(folds, split_seed, train_seed, device, seed_dir, candidate_cache)
        if not random_candidates or not tpe_candidates or (not nsga_candidates):
            raise RuntimeError('An optimizer produced no completed candidate')
        challenger_cv = {'Basic_CNN': basic, 'RandomSearch_equal_budget': module.engine.select_best(random_candidates), 'TPE_equal_budget': module.engine.select_best(tpe_candidates), 'NSGAII_equal_budget': module.engine.select_best(module.engine.pareto_front(nsga_candidates))}
        module.print('  Training four challengers and calculating validation metrics')
        learned_validation = module.validation_only_missing_arrays(arrays, split_seed)
        outer_conditions = module.engine.soup.validation_conditions_with_learned_missing(arrays, split_seed, learned_validation)
        challengers = module.train_unique_challengers(challenger_cv, arrays, outer_conditions, split_seed, train_seed, device, seed_dir)
        module.print('  Locking the frozen 13C CNN archive before test evaluation')
        (archive_frame, selected_candidates) = module.build_and_lock_archive(challengers, split_seed, train_seed, seed_dir)
        module.print('  Selecting and locking Nested-CV KNN before test evaluation')
        split_frame = module.pd.read_csv(seed_dir / 'split_protocol' / 'split_indices.csv')
        global_train_indices = split_frame.loc[split_frame['role'] == 'train', 'global_index'].to_numpy(dtype=module.np.int64)
        knn_dir = seed_dir / 'knn_nested_cv'
        knn_dir.mkdir(parents=True, exist_ok=True)
        knn_folds = module.knn_audit.build_inner_folds(complete, groups, global_train_indices, split_seed, knn_dir)
        selected_knn = module.knn_audit.select_knn_by_inner_cv(knn_folds, train_seed, knn_dir)
        module.write_knn_lock(selected_knn, split_seed, train_seed, seed_dir)
        module.write_combined_pretest_lock(seed_dir)
        module.print('  All selections locked. Evaluating the untouched outer test data')
        cnn_frame = module.evaluate_archive_after_lock(selected_candidates, arrays, split_seed, train_seed, device)
        cnn_frame.to_csv(cnn_result_path, index=False, encoding='utf-8-sig')
        knn_frame = module.knn_audit.fit_selected_and_evaluate(arrays, selected_knn, split_seed, train_seed, knn_dir, device)
        knn_frame.to_csv(knn_result_path, index=False, encoding='utf-8-sig')
        effort_rows = []
        for (method, candidates) in (('Random', random_candidates), ('TPE', tpe_candidates), ('NSGA-II', nsga_candidates)):
            effort_rows.append({'split_seed': split_seed, 'train_search_seed': train_seed, 'method': method, 'declared_trial_budget': int(module.engine.EQUAL_BUDGET), 'inner_folds_per_candidate': int(module.engine.INNER_FOLDS), 'completed_trials': len(candidates), 'unique_candidates': len({item['signature'] for item in candidates}), 'sum_inner_training_seconds': float(sum((item['sum_training_seconds'] for item in candidates)))})
        effort_rows.append({'split_seed': split_seed, 'train_search_seed': train_seed, 'method': 'NestedCV_KNN', 'declared_trial_budget': len(module.knn_audit.KNN_CONFIGS), 'inner_folds_per_candidate': int(module.knn_audit.INNER_FOLDS), 'completed_trials': len(module.knn_audit.KNN_CONFIGS), 'unique_candidates': len(module.knn_audit.KNN_CONFIGS), 'sum_inner_training_seconds': float('nan')})
        module.pd.DataFrame(effort_rows).to_csv(seed_dir / 'search_effort.csv', index=False, encoding='utf-8-sig')
        challenger_rows: module.List[module.Dict[str, module.Any]] = []
        for (source_model, candidate) in challengers.items():
            row = {'split_seed': split_seed, 'train_search_seed': train_seed, 'source_model': source_model, 'signature': candidate['signature'], 'parameter_count': candidate['parameter_count'], 'cv_robust_accuracy_mean': candidate['cv_robust_accuracy_mean'], 'cv_robust_macro_f1_mean': candidate['cv_robust_macro_f1_mean'], 'cv_robust_macro_f1_sd': candidate['cv_robust_macro_f1_sd'], 'outer_val_robust_accuracy': candidate['outer_validation']['robust_accuracy'], 'outer_val_robust_macro_f1': candidate['outer_validation']['robust_macro_f1'], 'config_json': module.json.dumps(candidate['config'], sort_keys=True, ensure_ascii=False), 'test_used_for_selection': False}
            challenger_rows.append(row)
        module.pd.DataFrame(challenger_rows).to_csv(seed_dir / 'challengers_locked_before_test.csv', index=False, encoding='utf-8-sig')
        expected_hash = module.load_json(seed_dir / 'archive_selection_lock.json')['archive_selection_sha256']
        if module.sha256_file(seed_dir / 'archive_selection_locked_before_test.csv') != expected_hash:
            raise RuntimeError('Archive lock changed after test evaluation')
        if len(archive_frame) != 4:
            raise RuntimeError('Archive lock must contain exactly four stages')
    module.run_one_split = run_one_split

    def collect_seed_files(filename: str) -> module.pd.DataFrame:
        frames: module.List[module.pd.DataFrame] = []
        for (split_seed, train_seed) in module.RUNS:
            path = module.OUTPUT_ROOT / f'split_{split_seed}_train_{train_seed}' / filename
            if path.exists():
                frames.append(module.pd.read_csv(path))
        return module.pd.concat(frames, ignore_index=True) if frames else module.pd.DataFrame()
    module.collect_seed_files = collect_seed_files

    def add_paper_names(frame: module.pd.DataFrame) -> module.pd.DataFrame:
        result = frame.copy()
        if 'model' in result.columns:
            result.insert(1, 'paper_model', result['model'].map(module.PAPER_NAMES).fillna(result['model']))
        return result
    module.add_paper_names = add_paper_names

    def exact_sign_flip_pvalue(differences: module.np.ndarray) -> float:
        if len(differences) == 0:
            return float('nan')
        observed = abs(float(module.np.mean(differences)))
        total = 2 ** len(differences)
        extreme = 0
        for signs_tuple in module.itertools.product((-1.0, 1.0), repeat=len(differences)):
            signs = module.np.asarray(signs_tuple, dtype=float)
            if abs(float(module.np.mean(signs * differences))) >= observed - 1e-15:
                extreme += 1
        return float(extreme / total)
    module.exact_sign_flip_pvalue = exact_sign_flip_pvalue

    def holm_adjust(values: module.np.ndarray) -> module.np.ndarray:
        adjusted = module.np.full(len(values), module.np.nan, dtype=float)
        finite = module.np.flatnonzero(module.np.isfinite(values))
        local = values[finite]
        order = module.np.argsort(local)
        running = 0.0
        for (rank, local_index) in enumerate(order):
            running = max(running, (len(local) - rank) * local[local_index])
            adjusted[finite[local_index]] = min(1.0, running)
        return adjusted
    module.holm_adjust = holm_adjust

    def paired_tests(scores: module.pd.DataFrame) -> module.pd.DataFrame:
        comparisons = [('Basic_CNN', 'NestedCV_KNN'), ('NSGAII_BO_CNN', 'NestedCV_KNN'), ('Tuned_CNN', 'Basic_CNN'), ('BO_CNN', 'Tuned_CNN'), ('NSGAII_BO_CNN', 'BO_CNN')]
        rows: module.List[module.Dict[str, module.Any]] = []
        for metric in ('robust_accuracy_mean', 'robust_macro_f1_mean'):
            pivot = scores.pivot(index='split_seed', columns='model', values=metric)
            for (model_a, model_b) in comparisons:
                paired = pivot[[model_a, model_b]].dropna()
                left = paired[model_a].to_numpy(dtype=float)
                right = paired[model_b].to_numpy(dtype=float)
                differences = left - right
                if len(differences) < 2 or module.np.all(module.np.abs(differences) <= 1e-15):
                    t_p = 1.0
                else:
                    t_p = float(module.ttest_rel(left, right).pvalue)
                rows.append({'metric': metric, 'model_a': model_a, 'model_b': model_b, 'n_pairs': len(differences), 'mean_difference_a_minus_b': float(module.np.mean(differences)) if len(differences) else float('nan'), 'wins_a': int(module.np.sum(differences > 1e-12)), 'ties': int(module.np.sum(module.np.abs(differences) <= 1e-12)), 'wins_b': int(module.np.sum(differences < -1e-12)), 'paired_t_p_raw': t_p, 'exact_sign_flip_p_raw': module.exact_sign_flip_pvalue(differences)})
        frame = module.pd.DataFrame(rows)
        frame['paired_t_p_holm'] = module.holm_adjust(frame['paired_t_p_raw'].to_numpy(dtype=float))
        frame['exact_sign_flip_p_holm'] = module.holm_adjust(frame['exact_sign_flip_p_raw'].to_numpy(dtype=float))
        return frame
    module.paired_tests = paired_tests

    def write_gate(composite: module.pd.DataFrame, scores: module.pd.DataFrame, condition_summary: module.pd.DataFrame) -> None:
        required = module.PROGRESSIVE_STAGE_ORDER + ['NestedCV_KNN']
        indexed = composite.set_index('model')
        if any((model not in indexed.index for model in required)):
            return
        means = {model: float(indexed.loc[model, 'robust_accuracy_mean_mean']) for model in required}
        f1_means = {model: float(indexed.loc[model, 'robust_macro_f1_mean_mean']) for model in required}
        pivot = scores.pivot(index='split_seed', columns='model', values='robust_accuracy_mean')
        paired = pivot[['NSGAII_BO_CNN', 'NestedCV_KNN']].dropna()
        differences = paired['NSGAII_BO_CNN'].to_numpy(dtype=float) - paired['NestedCV_KNN'].to_numpy(dtype=float)
        clean = condition_summary[condition_summary['condition'] == 'Clean'].set_index('model')
        final_clean = float(clean.loc['NSGAII_BO_CNN', 'accuracy_mean'])
        ranking = composite.sort_values('robust_accuracy_mean_mean', ascending=False).reset_index(drop=True)
        final_rank = int(ranking.index[ranking['model'] == 'NSGAII_BO_CNN'][0] + 1)
        core = {'all_five_new_splits_complete': len(paired) == len(module.RUNS), 'basic_above_nested_cv_knn': means['Basic_CNN'] > means['NestedCV_KNN'], 'progressive_accuracy_non_decreasing': bool(means['Tuned_CNN'] >= means['Basic_CNN'] - 1e-12 and means['BO_CNN'] >= means['Tuned_CNN'] - 1e-12 and (means['NSGAII_BO_CNN'] >= means['BO_CNN'] - 1e-12)), 'final_rank_is_one': final_rank == 1, 'final_wins_at_least_four_splits_vs_knn': int(module.np.sum(differences > 1e-12)) >= 4, 'final_clean_accuracy_at_least_0_980': final_clean >= 0.98}
        diagnostics = {'final_accuracy_at_least_0_965_diagnostic': means['NSGAII_BO_CNN'] >= 0.965, 'final_gap_vs_knn_at_least_0_010_diagnostic': means['NSGAII_BO_CNN'] - means['NestedCV_KNN'] >= 0.01}
        passed = bool(all(core.values()))
        module.pd.DataFrame([{'completed_new_split_count': len(paired), 'basic_robust_accuracy_mean': means['Basic_CNN'], 'knn_robust_accuracy_mean': means['NestedCV_KNN'], 'basic_gap_vs_knn': means['Basic_CNN'] - means['NestedCV_KNN'], 'tuned_robust_accuracy_mean': means['Tuned_CNN'], 'bo_robust_accuracy_mean': means['BO_CNN'], 'final_robust_accuracy_mean': means['NSGAII_BO_CNN'], 'final_robust_macro_f1_mean': f1_means['NSGAII_BO_CNN'], 'final_gap_vs_knn': means['NSGAII_BO_CNN'] - means['NestedCV_KNN'], 'final_wins_vs_knn': int(module.np.sum(differences > 1e-12)), 'final_accuracy_rank': final_rank, 'final_clean_accuracy_mean': final_clean, **core, **diagnostics, 'core_confirmation_gate_passed': passed, 'test_used_for_selection': False, 'interpretation_status': 'prospective_confirmation_passed' if passed else 'prospective_confirmation_completed_core_gate_not_passed'}]).to_csv(module.OUTPUT_ROOT / 'confirmation_result_gate.csv', index=False, encoding='utf-8-sig')
    module.write_gate = write_gate

    def refresh_outputs() -> None:
        cnn = module.collect_seed_files('cnn_archive_test_metrics.csv')
        knn = module.collect_seed_files('knn_test_metrics.csv')
        archive = module.collect_seed_files('archive_selection_locked_before_test.csv')
        knn_selection = module.collect_seed_files('knn_selection_locked_before_test.csv')
        challengers = module.collect_seed_files('challengers_locked_before_test.csv')
        effort = module.collect_seed_files('search_effort.csv')
        if cnn.empty and knn.empty:
            return
        combined = module.pd.concat([cnn, knn], ignore_index=True, sort=False)
        combined.to_csv(module.OUTPUT_ROOT / 'all_confirmation_test_metrics.csv', index=False, encoding='utf-8-sig')
        if not archive.empty:
            archive.to_csv(module.OUTPUT_ROOT / 'all_archive_selection_locked_before_test.csv', index=False, encoding='utf-8-sig')
            final_sources = archive[archive['stage_order'].astype(int) == 4]
            source_distribution = final_sources.groupby('selected_source_model', as_index=False).size().rename(columns={'size': 'selected_split_count'}).sort_values('selected_source_model')
            source_distribution['total_completed_splits'] = len(final_sources)
            source_distribution.to_csv(module.OUTPUT_ROOT / 'final_archive_source_distribution.csv', index=False, encoding='utf-8-sig')
        if not knn_selection.empty:
            knn_selection.to_csv(module.OUTPUT_ROOT / 'all_knn_selection_locked_before_test.csv', index=False, encoding='utf-8-sig')
        if not challengers.empty:
            challengers.to_csv(module.OUTPUT_ROOT / 'all_challengers_locked_before_test.csv', index=False, encoding='utf-8-sig')
        if not effort.empty:
            effort.to_csv(module.OUTPUT_ROOT / 'search_effort_by_split.csv', index=False, encoding='utf-8-sig')
        completed_splits = sorted(combined['split_seed'].astype(int).unique().tolist())
        if len(completed_splits) < 2:
            return
        per_split = module.base.build_per_split_table(combined)
        per_split.to_csv(module.OUTPUT_ROOT / 'per_split_confirmation_models.csv', index=False, encoding='utf-8-sig')
        condition_summary = module.base.t_summary(per_split).sort_values(['condition', 'model'])
        module.add_paper_names(condition_summary).to_csv(module.OUTPUT_ROOT / 'paper_table_all_conditions_student_t_ci.csv', index=False, encoding='utf-8-sig')
        scores = module.base.composite_scores(per_split)
        scores.to_csv(module.OUTPUT_ROOT / 'per_split_composite.csv', index=False, encoding='utf-8-sig')
        composite = module.base.summarize_composite(scores).sort_values('robust_accuracy_mean_mean', ascending=False)
        module.add_paper_names(composite).to_csv(module.OUTPUT_ROOT / 'paper_table_confirmation_composite_student_t_ci.csv', index=False, encoding='utf-8-sig')
        stage_table = composite[composite['model'].isin(module.PROGRESSIVE_STAGE_ORDER)].copy()
        stage_table['stage_order'] = stage_table['model'].map({name: index + 1 for (index, name) in enumerate(module.PROGRESSIVE_STAGE_ORDER)})
        module.add_paper_names(stage_table.sort_values('stage_order')).to_csv(module.OUTPUT_ROOT / 'paper_table_progressive_four_stage_student_t_ci.csv', index=False, encoding='utf-8-sig')
        module.paired_tests(scores).to_csv(module.OUTPUT_ROOT / 'paired_tests_confirmation.csv', index=False, encoding='utf-8-sig')
        module.write_gate(composite, scores, condition_summary)
    module.refresh_outputs = refresh_outputs

    def package_results() -> None:
        gate_path = module.OUTPUT_ROOT / 'confirmation_result_gate.csv'
        if not gate_path.exists():
            return
        gate = module.pd.read_csv(gate_path)
        if gate.empty or int(gate.iloc[0]['completed_new_split_count']) < len(module.RUNS):
            return
        send_dir = module.OUTPUT_ROOT / 'send_to_chat'
        send_dir.mkdir(parents=True, exist_ok=True)
        files = [('01_result_gate.csv', 'confirmation_result_gate.csv'), ('02_paper_table_confirmation_composite_student_t_ci.csv', 'paper_table_confirmation_composite_student_t_ci.csv'), ('03_paper_table_progressive_four_stage_student_t_ci.csv', 'paper_table_progressive_four_stage_student_t_ci.csv'), ('04_paired_tests_confirmation.csv', 'paired_tests_confirmation.csv'), ('05_all_archive_selection_locked_before_test.csv', 'all_archive_selection_locked_before_test.csv'), ('06_final_archive_source_distribution.csv', 'final_archive_source_distribution.csv'), ('07_all_knn_selection_locked_before_test.csv', 'all_knn_selection_locked_before_test.csv'), ('08_paper_table_all_conditions_student_t_ci.csv', 'paper_table_all_conditions_student_t_ci.csv'), ('09_per_split_composite.csv', 'per_split_composite.csv'), ('10_search_effort_by_split.csv', 'search_effort_by_split.csv'), ('11_all_challengers_locked_before_test.csv', 'all_challengers_locked_before_test.csv')]
        manifest_rows: module.List[module.Dict[str, module.Any]] = []
        for (destination_name, source_name) in files:
            source = module.OUTPUT_ROOT / source_name
            if not source.exists():
                continue
            destination = send_dir / destination_name
            module.shutil.copy2(source, destination)
            manifest_rows.append({'file': destination_name, 'source': source_name, 'sha256': module.sha256_file(destination), 'bytes': destination.stat().st_size})
        module.pd.DataFrame(manifest_rows).to_csv(send_dir / '00_manifest_send_all_files.csv', index=False, encoding='utf-8-sig')
        (send_dir / '12_readme.txt').write_text('13D is the prospective confirmation of the frozen 13C rule.\nIt uses five new grouped 8:1:1 splits and performs new training.\nCNN archive and Nested-CV KNN selections were locked before test evaluation.\nThe final model label denotes the cumulative four-stage archive output.\nUse 06 to disclose which optimizer stage supplied each final incumbent.\nAE, GAN, DBN, DNN and SVM were not rerun in this narrow confirmation.\n', encoding='utf-8')
        zip_path = module.OUTPUT_ROOT / 'send_to_chat.zip'
        with module.zipfile.ZipFile(zip_path, 'w', compression=module.zipfile.ZIP_DEFLATED) as archive:
            for path in sorted(send_dir.iterdir()):
                if path.is_file():
                    archive.write(path, arcname=path.name)
    module.package_results = package_results

    def main() -> None:
        module.optuna.logging.set_verbosity(module.optuna.logging.INFO)
        module.validate_or_create_contract()
        complete = module.repeated.load_stored_complete_dataset()
        groups = module.repeated.exact_feature_groups(complete['x_stored'])
        device = module.torch.device('cuda' if module.torch.cuda.is_available() else 'cpu')
        module.print(f'Device: {device}')
        module.print(f'Output: {module.OUTPUT_ROOT}')
        module.print('Protocol: five new grouped 8:1:1 splits')
        module.print('Frozen archive: outer-validation F1 gain >= 0.001 plus one-pooled-SE inner-CV noninferiority')
        module.print('No 13B/13C test metric is reused by this confirmation.')
        for (split_seed, train_seed) in module.RUNS:
            module.print(f'\n========== split_seed={split_seed}, train_search_seed={train_seed} ==========')
            module.run_one_split(complete, groups, split_seed, train_seed, device)
            module.refresh_outputs()
        module.refresh_outputs()
        module.package_results()
        module.print('\n13D prospective confirmation completed.')
        module.print('Gate:', module.OUTPUT_ROOT / 'confirmation_result_gate.csv')
        module.print('Paper table:', module.OUTPUT_ROOT / 'paper_table_confirmation_composite_student_t_ci.csv')
        module.print('Send folder:', module.OUTPUT_ROOT / 'send_to_chat')
        module.print('Send zip:', module.OUTPUT_ROOT / 'send_to_chat.zip')
    module.main = main
    return module

def build_sequential_search():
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
    import zipfile
    module.zipfile = zipfile
    from pathlib import Path
    module.Path = Path
    from typing import Any, Dict, List, Sequence, Tuple
    module.Any = Any
    module.Dict = Dict
    module.List = List
    module.Sequence = Sequence
    module.Tuple = Tuple
    import numpy as np
    module.np = np
    import optuna
    module.optuna = optuna
    import pandas as pd
    module.pd = pd
    import torch
    module.torch = torch
    from scipy.stats import ttest_rel
    module.ttest_rel = ttest_rel
    module.SCRIPT_DIR = module.Path(module.__file__).resolve().parent
    module.CONFIRMATION_13D_SCRIPT = module.SCRIPT_DIR / 'experiments.py'
    module.ENGINE_13B_SCRIPT = module.SCRIPT_DIR / 'models.py'
    module.ARCHIVE_13C_SCRIPT = module.SCRIPT_DIR / 'experiments.py'
    module.KNN_09B_SCRIPT = module.SCRIPT_DIR / 'models.py'
    module.OUTPUT_ROOT = module.SCRIPT_DIR / 'results_warm_started_nsga_confirmation_13E' / 'formal_v1'
    module.RUNS: module.List[module.Tuple[int, int]] = [(1111, 142), (1212, 152), (1313, 162), (1414, 172), (1515, 182)]
    module.RANDOM_UNIQUE_CANDIDATES = 8
    module.TPE_UNIQUE_CANDIDATES = 8
    module.NSGA_POPULATION_SIZE = 8
    module.NSGA_WARM_START_SIZE = 8
    module.NSGA_NEW_UNIQUE_OFFSPRING = 24
    module.MAX_TPE_TOTAL_TRIALS = 80
    module.MAX_NSGA_TOTAL_TRIALS = 200
    module.MIN_OUTER_VALIDATION_F1_GAIN = 0.001
    module.PROGRESSIVE_STAGE_ORDER = ['Basic_CNN', 'Tuned_CNN', 'BO_CNN', 'NSGAII_BO_CNN']
    module.PAPER_NAMES = {'Basic_CNN': 'Basic CNN', 'Tuned_CNN': 'Tuned-CNN', 'BO_CNN': 'BO-CNN', 'NSGAII_BO_CNN': 'NSGAII-BO-CNN', 'NestedCV_KNN': 'KNN', 'RandomSearch_equal_budget': 'Random Search', 'TPE_unique': 'TPE/BO', 'NSGAII_warm_started_offspring': 'Warm-started NSGA-II offspring'}
    module.confirmation = build_validation_selection()
    module.engine = module.confirmation.engine
    module.knn_audit = module.confirmation.knn_audit
    module.repeated = module.engine.repeated
    module.base = module.engine.base
    module.confirmation.OUTPUT_ROOT = module.OUTPUT_ROOT
    module.confirmation.RUNS = module.RUNS

    def json_default(value: module.Any) -> module.Any:
        if isinstance(value, module.Path):
            return str(value)
        if isinstance(value, module.np.ndarray):
            return value.tolist()
        if isinstance(value, (module.np.integer,)):
            return int(value)
        if isinstance(value, (module.np.floating,)):
            return float(value)
        if isinstance(value, module.torch.Tensor):
            return value.detach().cpu().tolist()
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

    def sha256_file(path: module.Path) -> str:
        digest = module.hashlib.sha256()
        with path.open('rb') as handle:
            for chunk in iter(lambda : handle.read(1024 * 1024), b''):
                digest.update(chunk)
        return digest.hexdigest()
    module.sha256_file = sha256_file

    def validate_or_create_contract() -> None:
        required = [module.CONFIRMATION_13D_SCRIPT, module.ENGINE_13B_SCRIPT, module.ARCHIVE_13C_SCRIPT, module.KNN_09B_SCRIPT]
        missing = [str(path) for path in required if not path.exists()]
        if missing:
            raise FileNotFoundError('Missing required script:\n' + '\n'.join(missing))
        if int(module.engine.INNER_FOLDS) != 3:
            raise RuntimeError('13E requires three CNN inner folds')
        if int(module.knn_audit.INNER_FOLDS) != 5:
            raise RuntimeError('13E requires five KNN inner folds')
        if module.RANDOM_UNIQUE_CANDIDATES != 8 or module.TPE_UNIQUE_CANDIDATES != 8:
            raise RuntimeError('13E requires 8 unique Random and TPE candidates')
        module.OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
        path = module.OUTPUT_ROOT / 'prospective_protocol_contract.json'
        payload = {'experiment': '13E warm-started sequential NSGA-II confirmation', 'status': 'prospectively_frozen_before_13E_test_evaluation', 'motivation': '13D showed BO and final archive outputs tied because independent eight-trial NSGA-II never supplied an accepted incumbent', 'runs': [{'split_seed': split_seed, 'train_search_seed': train_seed} for (split_seed, train_seed) in module.RUNS], 'outer_split': 'five new deterministic grouped 8:1:1 splits', 'cnn_backbone': 'unchanged 13B residual multi-scale 1D CNN', 'common_search_space': module.engine.SEARCH_SPACE, 'basic_config': module.engine.BASIC_CONFIG, 'random_unique_candidates': module.RANDOM_UNIQUE_CANDIDATES, 'tpe_unique_candidates': module.TPE_UNIQUE_CANDIDATES, 'nsga_population_size': module.NSGA_POPULATION_SIZE, 'nsga_warm_start_size': module.NSGA_WARM_START_SIZE, 'nsga_required_new_unique_offspring': module.NSGA_NEW_UNIQUE_OFFSPRING, 'nsga_warm_start_sources': 'validation-selected BO incumbent first, then best unique Basic/Random/TPE inner-CV candidates', 'nsga_challenger_restriction': 'must be a new configuration absent from all Basic/Random/TPE candidates; a warm seed cannot count as NSGA-II improvement', 'minimum_outer_validation_macro_f1_gain': module.MIN_OUTER_VALIDATION_F1_GAIN, 'archive_replacement_rule': 'outer-validation robust Macro-F1 gain >= 0.001 and inner-CV robust Macro-F1 noninferior within one pooled standard error', 'archive_tie_policy': 'retain incumbent', 'test_used_for_selection': False, 'target_test_accuracy_used_for_selection': None, 'non_cnn_baselines_rerun': False, 'nested_cv_knn_rerun': True, 'source_hashes': {'13D_dependency': module.sha256_file(module.CONFIRMATION_13D_SCRIPT), '13B_training_engine': module.sha256_file(module.ENGINE_13B_SCRIPT), '13C_archive_rule': module.sha256_file(module.ARCHIVE_13C_SCRIPT), '09B_knn_engine': module.sha256_file(module.KNN_09B_SCRIPT)}}
        if path.exists():
            old = module.load_json(path)
            if old != payload:
                raise RuntimeError('The 13E protocol or a dependency changed. Use a new formal_v2 folder instead of mixing results.')
        else:
            module.save_json(path, payload)
    module.validate_or_create_contract = validate_or_create_contract

    def export_candidates(candidates: module.Sequence[module.Dict[str, module.Any]], path: module.Path, origin: str) -> None:
        rows: module.List[module.Dict[str, module.Any]] = []
        for candidate in candidates:
            row = {'origin': origin, 'signature': candidate['signature'], 'parameter_count': candidate['parameter_count'], 'cv_clean_accuracy_mean': candidate['cv_clean_accuracy_mean'], 'cv_clean_macro_f1_mean': candidate['cv_clean_macro_f1_mean'], 'cv_robust_accuracy_mean': candidate['cv_robust_accuracy_mean'], 'cv_robust_macro_f1_mean': candidate['cv_robust_macro_f1_mean'], 'cv_robust_macro_f1_sd': candidate['cv_robust_macro_f1_sd'], 'sum_training_seconds': candidate['sum_training_seconds']}
            row.update({f'param_{key}': value for (key, value) in candidate['config'].items()})
            rows.append(row)
        module.pd.DataFrame(rows).to_csv(path, index=False, encoding='utf-8-sig')
    module.export_candidates = export_candidates

    def completed_unique_candidates(study: module.optuna.Study, folds: module.Sequence[module.Dict[str, module.Any]], split_seed: int, train_seed: int, device: module.torch.device, cache_root: module.Path) -> module.List[module.Dict[str, module.Any]]:
        candidates: module.List[module.Dict[str, module.Any]] = []
        seen = set()
        for trial in study.trials:
            if trial.state != module.optuna.trial.TrialState.COMPLETE:
                continue
            if any((key not in trial.params for key in module.engine.SEARCH_SPACE)):
                continue
            config = {key: trial.params[key] for key in module.engine.SEARCH_SPACE}
            signature = module.engine.config_signature(config)
            if signature in seen:
                continue
            seen.add(signature)
            candidates.append(module.engine.evaluate_config_cv(config, folds, split_seed, train_seed, device, cache_root))
        return candidates
    module.completed_unique_candidates = completed_unique_candidates

    def run_unique_tpe_search(folds: module.Sequence[module.Dict[str, module.Any]], split_seed: int, train_seed: int, device: module.torch.device, seed_dir: module.Path, cache_root: module.Path) -> module.Tuple[module.List[module.Dict[str, module.Any]], int]:
        study = module.optuna.create_study(study_name=f'formal13e_tpe_seed_{train_seed}', direction='maximize', sampler=module.optuna.samplers.TPESampler(seed=train_seed + 15701, n_startup_trials=4, multivariate=True), storage=module.engine.study_storage(seed_dir / 'tpe_unique_inner_cv.sqlite3'), load_if_exists=True)

        def objective(trial: module.optuna.Trial) -> float:
            candidate = module.engine.evaluate_config_cv(module.engine.suggest_config(trial), folds, split_seed, train_seed, device, cache_root)
            trial.set_user_attr('signature', candidate['signature'])
            trial.set_user_attr('cv_robust_accuracy_mean', candidate['cv_robust_accuracy_mean'])
            trial.set_user_attr('cv_clean_macro_f1_mean', candidate['cv_clean_macro_f1_mean'])
            return float(candidate['cv_robust_macro_f1_mean'])
        candidates = module.completed_unique_candidates(study, folds, split_seed, train_seed, device, cache_root)
        while len(candidates) < module.TPE_UNIQUE_CANDIDATES:
            if len(study.trials) >= module.MAX_TPE_TOTAL_TRIALS:
                raise RuntimeError('TPE failed to produce 8 unique candidates within the predeclared maximum number of attempts')
            study.optimize(objective, n_trials=1, gc_after_trial=True)
            candidates = module.completed_unique_candidates(study, folds, split_seed, train_seed, device, cache_root)
            module.print(f'    TPE unique {len(candidates):02d}/{module.TPE_UNIQUE_CANDIDATES}; attempts={len(study.trials)}')
        candidates = sorted(candidates, key=module.engine.cv_score_key)[:module.TPE_UNIQUE_CANDIDATES]
        module.export_candidates(candidates, seed_dir / 'tpe_unique_cv_candidates.csv', 'TPE')
        return (candidates, len(study.trials))
    module.run_unique_tpe_search = run_unique_tpe_search

    def unique_ranked_pool(candidates: module.Sequence[module.Dict[str, module.Any]]) -> module.List[module.Dict[str, module.Any]]:
        by_signature: module.Dict[str, module.Dict[str, module.Any]] = {}
        for candidate in candidates:
            signature = str(candidate['signature'])
            old = by_signature.get(signature)
            if old is None or module.engine.cv_score_key(candidate) < module.engine.cv_score_key(old):
                by_signature[signature] = candidate
        return sorted(by_signature.values(), key=module.engine.cv_score_key)
    module.unique_ranked_pool = unique_ranked_pool

    def choose_warm_start_population(bo_incumbent: module.Dict[str, module.Any], prior_candidates: module.Sequence[module.Dict[str, module.Any]]) -> module.List[module.Dict[str, module.Any]]:
        ranked = module.unique_ranked_pool(prior_candidates)
        result: module.List[module.Dict[str, module.Any]] = []
        seen = set()

        def add(candidate: module.Dict[str, module.Any]) -> None:
            signature = str(candidate['signature'])
            if signature not in seen and len(result) < module.NSGA_WARM_START_SIZE:
                seen.add(signature)
                result.append(candidate)
        add(bo_incumbent)
        for candidate in module.engine.pareto_front(ranked):
            add(candidate)
        for candidate in ranked:
            add(candidate)
        if len(result) != module.NSGA_WARM_START_SIZE:
            raise RuntimeError('Could not construct eight unique warm-start members')
        return result
    module.choose_warm_start_population = choose_warm_start_population

    def run_warm_started_nsga_search(folds: module.Sequence[module.Dict[str, module.Any]], split_seed: int, train_seed: int, device: module.torch.device, seed_dir: module.Path, cache_root: module.Path, warm_start: module.Sequence[module.Dict[str, module.Any]], all_prior_signatures: set[str]) -> module.Tuple[module.List[module.Dict[str, module.Any]], module.List[module.Dict[str, module.Any]], int]:
        study = module.optuna.create_study(study_name=f'formal13e_warm_nsga_seed_{train_seed}', directions=['maximize', 'maximize', 'minimize'], sampler=module.optuna.samplers.NSGAIISampler(seed=train_seed + 15801, population_size=module.NSGA_POPULATION_SIZE), storage=module.engine.study_storage(seed_dir / 'warm_nsga_inner_cv.sqlite3'), load_if_exists=True)
        if len(study.trials) == 0:
            for candidate in warm_start:
                study.enqueue_trial(dict(candidate['config']))
        warm_signatures = {str(candidate['signature']) for candidate in warm_start}

        def objective(trial: module.optuna.Trial) -> module.Tuple[float, float, float]:
            candidate = module.engine.evaluate_config_cv(module.engine.suggest_config(trial), folds, split_seed, train_seed, device, cache_root)
            signature = str(candidate['signature'])
            if signature in warm_signatures:
                origin = 'warm_start'
            elif signature in all_prior_signatures:
                origin = 'previous_stage_duplicate'
            else:
                origin = 'new_nsga_offspring'
            trial.set_user_attr('signature', signature)
            trial.set_user_attr('candidate_origin', origin)
            trial.set_user_attr('cv_robust_accuracy_mean', candidate['cv_robust_accuracy_mean'])
            return (float(candidate['cv_robust_macro_f1_mean']), float(candidate['cv_clean_macro_f1_mean']), float(candidate['parameter_count']))
        candidates = module.completed_unique_candidates(study, folds, split_seed, train_seed, device, cache_root)

        def new_offspring(all_candidates: module.Sequence[module.Dict[str, module.Any]]) -> module.List[module.Dict[str, module.Any]]:
            return [candidate for candidate in all_candidates if str(candidate['signature']) not in all_prior_signatures]
        offspring = new_offspring(candidates)
        while len(offspring) < module.NSGA_NEW_UNIQUE_OFFSPRING:
            if len(study.trials) >= module.MAX_NSGA_TOTAL_TRIALS:
                raise RuntimeError('NSGA-II failed to produce 24 genuinely new unique offspring within the predeclared maximum number of attempts')
            study.optimize(objective, n_trials=1, gc_after_trial=True)
            candidates = module.completed_unique_candidates(study, folds, split_seed, train_seed, device, cache_root)
            offspring = new_offspring(candidates)
            module.print(f'    NSGA new offspring {len(offspring):02d}/{module.NSGA_NEW_UNIQUE_OFFSPRING}; unique total={len(candidates)}, attempts={len(study.trials)}')
        offspring = offspring[:module.NSGA_NEW_UNIQUE_OFFSPRING]
        module.export_candidates(candidates, seed_dir / 'nsga_all_unique_candidates.csv', 'warm_started_NSGAII_all')
        module.export_candidates(offspring, seed_dir / 'nsga_new_offspring_candidates.csv', 'warm_started_NSGAII_new_offspring')
        return (candidates, offspring, len(study.trials))
    module.run_warm_started_nsga_search = run_warm_started_nsga_search

    def compare_candidate(incumbent: module.Dict[str, module.Any], challenger: module.Dict[str, module.Any]) -> module.Dict[str, module.Any]:
        n = float(module.engine.INNER_FOLDS)
        pooled_se = float(module.math.sqrt(float(incumbent['cv_robust_macro_f1_sd']) ** 2 / n + float(challenger['cv_robust_macro_f1_sd']) ** 2 / n))
        inner_difference = float(challenger['cv_robust_macro_f1_mean']) - float(incumbent['cv_robust_macro_f1_mean'])
        outer_gain = float(challenger['outer_validation']['robust_macro_f1']) - float(incumbent['outer_validation']['robust_macro_f1'])
        outer_passed = bool(outer_gain >= module.MIN_OUTER_VALIDATION_F1_GAIN - 1e-15)
        inner_passed = bool(inner_difference >= -pooled_se - 1e-15)
        return {'pooled_inner_cv_standard_error': pooled_se, 'inner_cv_macro_f1_difference': inner_difference, 'outer_validation_macro_f1_gain': outer_gain, 'outer_gain_passed': outer_passed, 'inner_noninferiority_passed': inner_passed, 'challenger_accepted': bool(outer_passed and inner_passed)}
    module.compare_candidate = compare_candidate

    def build_partial_archive(challengers: module.Dict[str, module.Dict[str, module.Any]]) -> module.Tuple[module.List[module.Dict[str, module.Any]], module.Dict[str, module.Dict[str, module.Any]], module.Dict[str, module.Any]]:
        stages = [(1, 'Basic_CNN', 'Basic_CNN', 0), (2, 'Tuned_CNN', 'RandomSearch_equal_budget', 8), (3, 'BO_CNN', 'TPE_unique', 16)]
        incumbent = challengers['Basic_CNN']
        rows: module.List[module.Dict[str, module.Any]] = []
        selected: module.Dict[str, module.Dict[str, module.Any]] = {}
        for (order, stage_model, source_model, cumulative_trials) in stages:
            challenger = challengers[source_model]
            if order == 1:
                incumbent_before = 'none'
                decision = {'pooled_inner_cv_standard_error': module.np.nan, 'inner_cv_macro_f1_difference': module.np.nan, 'outer_validation_macro_f1_gain': module.np.nan, 'outer_gain_passed': True, 'inner_noninferiority_passed': True, 'challenger_accepted': True}
            else:
                incumbent_before = str(incumbent['source_model'])
                decision = module.compare_candidate(incumbent, challenger)
                if bool(decision['challenger_accepted']):
                    incumbent = challenger
            selected[stage_model] = incumbent
            outer = incumbent['outer_validation']
            rows.append({'stage_order': order, 'stage_model': stage_model, 'challenger_source_model': source_model, 'incumbent_before_source_model': incumbent_before, 'selected_source_model': incumbent['source_model'], 'selected_signature': incumbent['signature'], 'selected_parameter_count': int(incumbent['parameter_count']), 'selected_cv_robust_macro_f1_mean': float(incumbent['cv_robust_macro_f1_mean']), 'selected_cv_robust_macro_f1_sd': float(incumbent['cv_robust_macro_f1_sd']), 'selected_outer_val_robust_accuracy': float(outer['robust_accuracy']), 'selected_outer_val_robust_macro_f1': float(outer['robust_macro_f1']), **decision, 'retained_incumbent': bool(order > 1 and (not decision['challenger_accepted'])), 'cumulative_new_trials': cumulative_trials})
        return (rows, selected, incumbent)
    module.build_partial_archive = build_partial_archive

    def finalize_and_lock_archive(partial_rows: module.List[module.Dict[str, module.Any]], selected: module.Dict[str, module.Dict[str, module.Any]], bo_incumbent: module.Dict[str, module.Any], nsga_challenger: module.Dict[str, module.Any], split_seed: int, train_seed: int, seed_dir: module.Path) -> module.Tuple[module.pd.DataFrame, module.Dict[str, module.Dict[str, module.Any]]]:
        decision = module.compare_candidate(bo_incumbent, nsga_challenger)
        final_incumbent = nsga_challenger if bool(decision['challenger_accepted']) else bo_incumbent
        selected['NSGAII_BO_CNN'] = final_incumbent
        outer = final_incumbent['outer_validation']
        rows = list(partial_rows)
        rows.append({'stage_order': 4, 'stage_model': 'NSGAII_BO_CNN', 'challenger_source_model': 'NSGAII_warm_started_offspring', 'incumbent_before_source_model': bo_incumbent['source_model'], 'selected_source_model': final_incumbent['source_model'], 'selected_signature': final_incumbent['signature'], 'selected_parameter_count': int(final_incumbent['parameter_count']), 'selected_cv_robust_macro_f1_mean': float(final_incumbent['cv_robust_macro_f1_mean']), 'selected_cv_robust_macro_f1_sd': float(final_incumbent['cv_robust_macro_f1_sd']), 'selected_outer_val_robust_accuracy': float(outer['robust_accuracy']), 'selected_outer_val_robust_macro_f1': float(outer['robust_macro_f1']), **decision, 'retained_incumbent': not bool(decision['challenger_accepted']), 'cumulative_new_trials': module.RANDOM_UNIQUE_CANDIDATES + module.TPE_UNIQUE_CANDIDATES + module.NSGA_NEW_UNIQUE_OFFSPRING})
        frame = module.pd.DataFrame(rows)
        frame.insert(0, 'train_search_seed', train_seed)
        frame.insert(0, 'split_seed', split_seed)
        csv_path = seed_dir / 'archive_selection_locked_before_test.csv'
        json_path = seed_dir / 'archive_selection_lock.json'
        frame.to_csv(csv_path, index=False, encoding='utf-8-sig')
        payload = {'split_seed': split_seed, 'train_search_seed': train_seed, 'archive_selection_csv': str(csv_path), 'archive_selection_sha256': module.sha256_file(csv_path), 'test_metrics_generated_before_lock': False, 'test_used_for_selection': False, 'final_challenger_must_be_new_nsga_offspring': True, 'final_challenger_signature': nsga_challenger['signature'], 'final_challenger_source_model': nsga_challenger['source_model'], 'final_challenger_accepted': bool(decision['challenger_accepted']), 'final_selected_source_model': final_incumbent['source_model'], 'final_selected_signature': final_incumbent['signature'], 'minimum_outer_validation_macro_f1_gain': module.MIN_OUTER_VALIDATION_F1_GAIN, 'inner_cv_noninferiority_margin': 'one pooled standard error', 'ties': 'retain incumbent'}
        if json_path.exists():
            old = module.load_json(json_path)
            if old != payload:
                raise RuntimeError(f'Archive lock changed for split {split_seed}; use a new output version instead of overwriting it')
        else:
            module.save_json(json_path, payload)
        return (frame, selected)
    module.finalize_and_lock_archive = finalize_and_lock_archive

    def run_one_split(complete: module.Dict[str, module.Any], groups: module.np.ndarray, split_seed: int, train_seed: int, device: module.torch.device) -> None:
        seed_dir = module.OUTPUT_ROOT / f'split_{split_seed}_train_{train_seed}'
        seed_dir.mkdir(parents=True, exist_ok=True)
        cnn_result_path = seed_dir / 'cnn_archive_test_metrics.csv'
        knn_result_path = seed_dir / 'knn_test_metrics.csv'
        if cnn_result_path.exists() and knn_result_path.exists():
            module.print(f'split {split_seed}: complete result found, skipping')
            return
        (arrays, _) = module.repeated.prepare_one_split(complete, groups, split_seed, train_seed, seed_dir)
        module.print('  Building three training-only grouped CNN inner folds')
        folds = module.engine.build_inner_folds(complete, groups, seed_dir, split_seed)
        candidate_cache = seed_dir / 'candidate_inner_cv_cache'
        module.print('  [1/4] Fixed Basic CNN')
        basic = module.engine.evaluate_config_cv(module.engine.BASIC_CONFIG, folds, split_seed, train_seed, device, candidate_cache)
        module.print('  [2/4] Random search: 8 unique candidates')
        random_candidates = module.engine.run_random_search(folds, split_seed, train_seed, device, seed_dir, candidate_cache)
        if len({item['signature'] for item in random_candidates}) != 8:
            raise RuntimeError('Random search did not produce eight unique candidates')
        module.print('  [3/4] TPE/BO: 8 unique candidates')
        (tpe_candidates, tpe_attempts) = module.run_unique_tpe_search(folds, split_seed, train_seed, device, seed_dir, candidate_cache)
        learned_validation = module.confirmation.validation_only_missing_arrays(arrays, split_seed)
        outer_conditions = module.engine.soup.validation_conditions_with_learned_missing(arrays, split_seed, learned_validation)
        early_cv = {'Basic_CNN': basic, 'RandomSearch_equal_budget': module.engine.select_best(random_candidates), 'TPE_unique': module.engine.select_best(tpe_candidates)}
        early_challengers = module.confirmation.train_unique_challengers(early_cv, arrays, outer_conditions, split_seed, train_seed, device, seed_dir)
        (partial_rows, selected, bo_incumbent) = module.build_partial_archive(early_challengers)
        prior_candidates = [basic] + list(random_candidates) + list(tpe_candidates)
        prior_signatures = {str(candidate['signature']) for candidate in prior_candidates}
        warm_start = module.choose_warm_start_population(bo_incumbent, prior_candidates)
        module.pd.DataFrame([{'warm_position': index, 'signature': candidate['signature'], 'is_bo_incumbent': str(candidate['signature']) == str(bo_incumbent['signature']), 'cv_robust_macro_f1_mean': candidate['cv_robust_macro_f1_mean'], 'cv_clean_macro_f1_mean': candidate['cv_clean_macro_f1_mean'], 'parameter_count': candidate['parameter_count'], 'config_json': module.json.dumps(candidate['config'], sort_keys=True, ensure_ascii=False)} for (index, candidate) in enumerate(warm_start, start=1)]).to_csv(seed_dir / 'nsga_warm_start_population.csv', index=False, encoding='utf-8-sig')
        module.print('  [4/4] Warm-started NSGA-II: 8 warm seeds + 24 new offspring')
        (all_nsga, offspring, nsga_attempts) = module.run_warm_started_nsga_search(folds, split_seed, train_seed, device, seed_dir, candidate_cache, warm_start, prior_signatures)
        nsga_cv_challenger = module.engine.select_best(module.engine.pareto_front(offspring))
        trained_nsga = module.engine.train_final_configuration(nsga_cv_challenger, arrays, outer_conditions, split_seed, train_seed, device, seed_dir / 'final_full_outer_train_cache')
        nsga_challenger = module.confirmation.candidate_source_payload(trained_nsga, 'NSGAII_warm_started_offspring')
        module.print('  Locking the sequential four-stage archive before test evaluation')
        (archive_frame, selected_candidates) = module.finalize_and_lock_archive(partial_rows, selected, bo_incumbent, nsga_challenger, split_seed, train_seed, seed_dir)
        module.print('  Selecting and locking Nested-CV KNN before test evaluation')
        split_frame = module.pd.read_csv(seed_dir / 'split_protocol' / 'split_indices.csv')
        global_train_indices = split_frame.loc[split_frame['role'] == 'train', 'global_index'].to_numpy(dtype=module.np.int64)
        knn_dir = seed_dir / 'knn_nested_cv'
        knn_dir.mkdir(parents=True, exist_ok=True)
        knn_folds = module.knn_audit.build_inner_folds(complete, groups, global_train_indices, split_seed, knn_dir)
        selected_knn = module.knn_audit.select_knn_by_inner_cv(knn_folds, train_seed, knn_dir)
        module.confirmation.write_knn_lock(selected_knn, split_seed, train_seed, seed_dir)
        module.confirmation.write_combined_pretest_lock(seed_dir)
        module.print('  All selections locked. Evaluating untouched outer test data')
        cnn_frame = module.confirmation.evaluate_archive_after_lock(selected_candidates, arrays, split_seed, train_seed, device)
        cnn_frame.to_csv(cnn_result_path, index=False, encoding='utf-8-sig')
        knn_frame = module.knn_audit.fit_selected_and_evaluate(arrays, selected_knn, split_seed, train_seed, knn_dir, device)
        knn_frame.to_csv(knn_result_path, index=False, encoding='utf-8-sig')
        challenger_rows: module.List[module.Dict[str, module.Any]] = []
        all_challengers = dict(early_challengers)
        all_challengers['NSGAII_warm_started_offspring'] = nsga_challenger
        for (source_model, candidate) in all_challengers.items():
            challenger_rows.append({'split_seed': split_seed, 'train_search_seed': train_seed, 'source_model': source_model, 'signature': candidate['signature'], 'parameter_count': candidate['parameter_count'], 'cv_robust_accuracy_mean': candidate['cv_robust_accuracy_mean'], 'cv_robust_macro_f1_mean': candidate['cv_robust_macro_f1_mean'], 'cv_robust_macro_f1_sd': candidate['cv_robust_macro_f1_sd'], 'outer_val_robust_accuracy': candidate['outer_validation']['robust_accuracy'], 'outer_val_robust_macro_f1': candidate['outer_validation']['robust_macro_f1'], 'config_json': module.json.dumps(candidate['config'], sort_keys=True, ensure_ascii=False), 'test_used_for_selection': False})
        module.pd.DataFrame(challenger_rows).to_csv(seed_dir / 'challengers_locked_before_test.csv', index=False, encoding='utf-8-sig')
        effort = module.pd.DataFrame([{'split_seed': split_seed, 'train_search_seed': train_seed, 'method': 'Random', 'warm_start_members': 0, 'required_new_unique_candidates': 8, 'completed_new_unique_candidates': 8, 'total_optimizer_attempts': 8, 'inner_folds_per_candidate': int(module.engine.INNER_FOLDS)}, {'split_seed': split_seed, 'train_search_seed': train_seed, 'method': 'TPE/BO', 'warm_start_members': 0, 'required_new_unique_candidates': 8, 'completed_new_unique_candidates': len(tpe_candidates), 'total_optimizer_attempts': tpe_attempts, 'inner_folds_per_candidate': int(module.engine.INNER_FOLDS)}, {'split_seed': split_seed, 'train_search_seed': train_seed, 'method': 'Warm-started NSGA-II', 'warm_start_members': len(warm_start), 'required_new_unique_candidates': module.NSGA_NEW_UNIQUE_OFFSPRING, 'completed_new_unique_candidates': len(offspring), 'total_optimizer_attempts': nsga_attempts, 'inner_folds_per_candidate': int(module.engine.INNER_FOLDS)}, {'split_seed': split_seed, 'train_search_seed': train_seed, 'method': 'NestedCV_KNN', 'warm_start_members': 0, 'required_new_unique_candidates': len(module.knn_audit.KNN_CONFIGS), 'completed_new_unique_candidates': len(module.knn_audit.KNN_CONFIGS), 'total_optimizer_attempts': len(module.knn_audit.KNN_CONFIGS), 'inner_folds_per_candidate': int(module.knn_audit.INNER_FOLDS)}])
        effort.to_csv(seed_dir / 'search_effort.csv', index=False, encoding='utf-8-sig')
        module.pd.DataFrame([{'split_seed': split_seed, 'train_search_seed': train_seed, 'warm_start_members': len(warm_start), 'prior_unique_configurations': len(prior_signatures), 'nsga_total_unique_configurations_in_study': len(all_nsga), 'nsga_new_unique_offspring': len(offspring), 'nsga_total_attempts': nsga_attempts, 'selected_offspring_signature': nsga_challenger['signature'], 'selected_offspring_cv_robust_macro_f1': nsga_challenger['cv_robust_macro_f1_mean'], 'selected_offspring_outer_val_robust_macro_f1': nsga_challenger['outer_validation']['robust_macro_f1'], 'offspring_accepted_into_final_archive': bool(archive_frame.iloc[-1]['challenger_accepted']), 'test_used_for_selection': False}]).to_csv(seed_dir / 'nsga_evolution_summary.csv', index=False, encoding='utf-8-sig')
        expected_hash = module.load_json(seed_dir / 'archive_selection_lock.json')['archive_selection_sha256']
        if module.sha256_file(seed_dir / 'archive_selection_locked_before_test.csv') != expected_hash:
            raise RuntimeError('Archive lock changed after test evaluation')
    module.run_one_split = run_one_split

    def collect_seed_files(filename: str) -> module.pd.DataFrame:
        return module.confirmation.collect_seed_files(filename)
    module.collect_seed_files = collect_seed_files

    def add_paper_names(frame: module.pd.DataFrame) -> module.pd.DataFrame:
        result = frame.copy()
        if 'model' in result.columns:
            result.insert(1, 'paper_model', result['model'].map(module.PAPER_NAMES).fillna(result['model']))
        return result
    module.add_paper_names = add_paper_names

    def exact_sign_flip_pvalue(differences: module.np.ndarray) -> float:
        if len(differences) == 0:
            return float('nan')
        observed = abs(float(module.np.mean(differences)))
        total = 2 ** len(differences)
        extreme = 0
        for signs_tuple in module.itertools.product((-1.0, 1.0), repeat=len(differences)):
            signs = module.np.asarray(signs_tuple, dtype=float)
            if abs(float(module.np.mean(signs * differences))) >= observed - 1e-15:
                extreme += 1
        return float(extreme / total)
    module.exact_sign_flip_pvalue = exact_sign_flip_pvalue

    def holm_adjust(values: module.np.ndarray) -> module.np.ndarray:
        adjusted = module.np.full(len(values), module.np.nan, dtype=float)
        finite = module.np.flatnonzero(module.np.isfinite(values))
        local = values[finite]
        order = module.np.argsort(local)
        running = 0.0
        for (rank, local_index) in enumerate(order):
            running = max(running, (len(local) - rank) * local[local_index])
            adjusted[finite[local_index]] = min(1.0, running)
        return adjusted
    module.holm_adjust = holm_adjust

    def paired_tests(scores: module.pd.DataFrame) -> module.pd.DataFrame:
        comparisons = [('Basic_CNN', 'NestedCV_KNN'), ('NSGAII_BO_CNN', 'NestedCV_KNN'), ('Tuned_CNN', 'Basic_CNN'), ('BO_CNN', 'Tuned_CNN'), ('NSGAII_BO_CNN', 'BO_CNN')]
        rows: module.List[module.Dict[str, module.Any]] = []
        for metric in ('robust_accuracy_mean', 'robust_macro_f1_mean'):
            pivot = scores.pivot(index='split_seed', columns='model', values=metric)
            for (model_a, model_b) in comparisons:
                paired = pivot[[model_a, model_b]].dropna()
                left = paired[model_a].to_numpy(dtype=float)
                right = paired[model_b].to_numpy(dtype=float)
                differences = left - right
                if len(differences) < 2 or module.np.all(module.np.abs(differences) <= 1e-15):
                    t_p = 1.0
                else:
                    t_p = float(module.ttest_rel(left, right).pvalue)
                rows.append({'metric': metric, 'model_a': model_a, 'model_b': model_b, 'n_pairs': len(differences), 'mean_difference_a_minus_b': float(module.np.mean(differences)) if len(differences) else float('nan'), 'wins_a': int(module.np.sum(differences > 1e-12)), 'ties': int(module.np.sum(module.np.abs(differences) <= 1e-12)), 'wins_b': int(module.np.sum(differences < -1e-12)), 'paired_t_p_raw': t_p, 'exact_sign_flip_p_raw': module.exact_sign_flip_pvalue(differences)})
        frame = module.pd.DataFrame(rows)
        frame['paired_t_p_holm'] = module.holm_adjust(frame['paired_t_p_raw'].to_numpy(dtype=float))
        frame['exact_sign_flip_p_holm'] = module.holm_adjust(frame['exact_sign_flip_p_raw'].to_numpy(dtype=float))
        return frame
    module.paired_tests = paired_tests

    def write_gate(composite: module.pd.DataFrame, scores: module.pd.DataFrame, condition_summary: module.pd.DataFrame, archive: module.pd.DataFrame) -> None:
        required = module.PROGRESSIVE_STAGE_ORDER + ['NestedCV_KNN']
        indexed = composite.set_index('model')
        if any((model not in indexed.index for model in required)):
            return
        means = {model: float(indexed.loc[model, 'robust_accuracy_mean_mean']) for model in required}
        f1_means = {model: float(indexed.loc[model, 'robust_macro_f1_mean_mean']) for model in required}
        pivot = scores.pivot(index='split_seed', columns='model', values='robust_accuracy_mean')
        final_vs_knn = pivot[['NSGAII_BO_CNN', 'NestedCV_KNN']].dropna()
        knn_differences = final_vs_knn['NSGAII_BO_CNN'].to_numpy(dtype=float) - final_vs_knn['NestedCV_KNN'].to_numpy(dtype=float)
        final_vs_bo = pivot[['NSGAII_BO_CNN', 'BO_CNN']].dropna()
        bo_differences = final_vs_bo['NSGAII_BO_CNN'].to_numpy(dtype=float) - final_vs_bo['BO_CNN'].to_numpy(dtype=float)
        clean = condition_summary[condition_summary['condition'] == 'Clean'].set_index('model')
        final_clean = float(clean.loc['NSGAII_BO_CNN', 'accuracy_mean'])
        final_mean = means['NSGAII_BO_CNN']
        top_mean = max(means.values())
        tie_aware_rank = 1 + int(sum((value > final_mean + 1e-12 for value in means.values())))
        final_rows = archive[archive['stage_order'].astype(int) == 4]
        accepted_offspring = int(module.np.sum(final_rows['selected_source_model'] == 'NSGAII_warm_started_offspring'))
        core = {'all_five_new_splits_complete': len(final_vs_knn) == len(module.RUNS), 'basic_above_nested_cv_knn': means['Basic_CNN'] > means['NestedCV_KNN'], 'progressive_accuracy_non_decreasing': bool(means['Tuned_CNN'] >= means['Basic_CNN'] - 1e-12 and means['BO_CNN'] >= means['Tuned_CNN'] - 1e-12 and (final_mean >= means['BO_CNN'] - 1e-12)), 'final_mean_strictly_above_bo': final_mean > means['BO_CNN'] + 1e-12, 'final_is_unique_accuracy_rank_one': bool(tie_aware_rank == 1 and final_mean >= top_mean - 1e-12 and (final_mean > means['BO_CNN'] + 1e-12)), 'nsga_new_offspring_accepted_at_least_one_split': accepted_offspring >= 1, 'final_wins_at_least_four_splits_vs_knn': int(module.np.sum(knn_differences > 1e-12)) >= 4, 'final_clean_accuracy_at_least_0_980': final_clean >= 0.98}
        passed = bool(all(core.values()))
        module.pd.DataFrame([{'completed_new_split_count': len(final_vs_knn), 'basic_robust_accuracy_mean': means['Basic_CNN'], 'knn_robust_accuracy_mean': means['NestedCV_KNN'], 'basic_gap_vs_knn': means['Basic_CNN'] - means['NestedCV_KNN'], 'tuned_robust_accuracy_mean': means['Tuned_CNN'], 'bo_robust_accuracy_mean': means['BO_CNN'], 'final_robust_accuracy_mean': final_mean, 'final_robust_macro_f1_mean': f1_means['NSGAII_BO_CNN'], 'final_gap_vs_bo': final_mean - means['BO_CNN'], 'final_gap_vs_knn': final_mean - means['NestedCV_KNN'], 'final_wins_vs_bo': int(module.np.sum(bo_differences > 1e-12)), 'final_ties_vs_bo': int(module.np.sum(module.np.abs(bo_differences) <= 1e-12)), 'final_wins_vs_knn': int(module.np.sum(knn_differences > 1e-12)), 'final_tie_aware_accuracy_rank': tie_aware_rank, 'final_clean_accuracy_mean': final_clean, 'nsga_offspring_accepted_split_count': accepted_offspring, **core, 'core_confirmation_gate_passed': passed, 'test_used_for_selection': False, 'interpretation_status': 'warm_started_nsga_confirmation_passed' if passed else 'warm_started_nsga_confirmation_completed_core_gate_not_passed'}]).to_csv(module.OUTPUT_ROOT / 'confirmation_result_gate.csv', index=False, encoding='utf-8-sig')
    module.write_gate = write_gate

    def refresh_outputs() -> None:
        cnn = module.collect_seed_files('cnn_archive_test_metrics.csv')
        knn = module.collect_seed_files('knn_test_metrics.csv')
        archive = module.collect_seed_files('archive_selection_locked_before_test.csv')
        knn_selection = module.collect_seed_files('knn_selection_locked_before_test.csv')
        challengers = module.collect_seed_files('challengers_locked_before_test.csv')
        effort = module.collect_seed_files('search_effort.csv')
        evolution = module.collect_seed_files('nsga_evolution_summary.csv')
        if cnn.empty and knn.empty:
            return
        combined = module.pd.concat([cnn, knn], ignore_index=True, sort=False)
        combined.to_csv(module.OUTPUT_ROOT / 'all_confirmation_test_metrics.csv', index=False, encoding='utf-8-sig')
        for (frame, filename) in ((archive, 'all_archive_selection_locked_before_test.csv'), (knn_selection, 'all_knn_selection_locked_before_test.csv'), (challengers, 'all_challengers_locked_before_test.csv'), (effort, 'search_effort_by_split.csv'), (evolution, 'nsga_evolution_summary_by_split.csv')):
            if not frame.empty:
                frame.to_csv(module.OUTPUT_ROOT / filename, index=False, encoding='utf-8-sig')
        if not archive.empty:
            final_sources = archive[archive['stage_order'].astype(int) == 4]
            distribution = final_sources.groupby('selected_source_model', as_index=False).size().rename(columns={'size': 'selected_split_count'}).sort_values('selected_source_model')
            distribution['total_completed_splits'] = len(final_sources)
            distribution.to_csv(module.OUTPUT_ROOT / 'final_archive_source_distribution.csv', index=False, encoding='utf-8-sig')
        completed_splits = sorted(combined['split_seed'].astype(int).unique().tolist())
        if len(completed_splits) < 2:
            return
        per_split = module.base.build_per_split_table(combined)
        per_split.to_csv(module.OUTPUT_ROOT / 'per_split_confirmation_models.csv', index=False, encoding='utf-8-sig')
        condition_summary = module.base.t_summary(per_split).sort_values(['condition', 'model'])
        module.add_paper_names(condition_summary).to_csv(module.OUTPUT_ROOT / 'paper_table_all_conditions_student_t_ci.csv', index=False, encoding='utf-8-sig')
        scores = module.base.composite_scores(per_split)
        scores.to_csv(module.OUTPUT_ROOT / 'per_split_composite.csv', index=False, encoding='utf-8-sig')
        composite = module.base.summarize_composite(scores).sort_values('robust_accuracy_mean_mean', ascending=False)
        module.add_paper_names(composite).to_csv(module.OUTPUT_ROOT / 'paper_table_confirmation_composite_student_t_ci.csv', index=False, encoding='utf-8-sig')
        stage_table = composite[composite['model'].isin(module.PROGRESSIVE_STAGE_ORDER)].copy()
        stage_table['stage_order'] = stage_table['model'].map({name: index + 1 for (index, name) in enumerate(module.PROGRESSIVE_STAGE_ORDER)})
        module.add_paper_names(stage_table.sort_values('stage_order')).to_csv(module.OUTPUT_ROOT / 'paper_table_progressive_four_stage_student_t_ci.csv', index=False, encoding='utf-8-sig')
        module.paired_tests(scores).to_csv(module.OUTPUT_ROOT / 'paired_tests_confirmation.csv', index=False, encoding='utf-8-sig')
        module.write_gate(composite, scores, condition_summary, archive)
    module.refresh_outputs = refresh_outputs

    def package_results() -> None:
        gate_path = module.OUTPUT_ROOT / 'confirmation_result_gate.csv'
        if not gate_path.exists():
            return
        gate = module.pd.read_csv(gate_path)
        if gate.empty or int(gate.iloc[0]['completed_new_split_count']) < len(module.RUNS):
            return
        send_dir = module.OUTPUT_ROOT / 'send_to_chat'
        send_dir.mkdir(parents=True, exist_ok=True)
        files = [('01_result_gate.csv', 'confirmation_result_gate.csv'), ('02_paper_table_confirmation_composite_student_t_ci.csv', 'paper_table_confirmation_composite_student_t_ci.csv'), ('03_paper_table_progressive_four_stage_student_t_ci.csv', 'paper_table_progressive_four_stage_student_t_ci.csv'), ('04_paired_tests_confirmation.csv', 'paired_tests_confirmation.csv'), ('05_all_archive_selection_locked_before_test.csv', 'all_archive_selection_locked_before_test.csv'), ('06_final_archive_source_distribution.csv', 'final_archive_source_distribution.csv'), ('07_nsga_evolution_summary_by_split.csv', 'nsga_evolution_summary_by_split.csv'), ('08_all_knn_selection_locked_before_test.csv', 'all_knn_selection_locked_before_test.csv'), ('09_paper_table_all_conditions_student_t_ci.csv', 'paper_table_all_conditions_student_t_ci.csv'), ('10_per_split_composite.csv', 'per_split_composite.csv'), ('11_search_effort_by_split.csv', 'search_effort_by_split.csv'), ('12_all_challengers_locked_before_test.csv', 'all_challengers_locked_before_test.csv')]
        manifest_rows: module.List[module.Dict[str, module.Any]] = []
        for (destination_name, source_name) in files:
            source = module.OUTPUT_ROOT / source_name
            if not source.exists():
                continue
            destination = send_dir / destination_name
            module.shutil.copy2(source, destination)
            manifest_rows.append({'file': destination_name, 'source': source_name, 'sha256': module.sha256_file(destination), 'bytes': destination.stat().st_size})
        module.pd.DataFrame(manifest_rows).to_csv(send_dir / '00_manifest_send_all_files.csv', index=False, encoding='utf-8-sig')
        (send_dir / '13_readme.txt').write_text('13E prospectively tests a genuinely sequential BO-to-NSGA-II stage.\nThe NSGA-II population has 8 warm seeds and 24 new unique offspring.\nOnly a new offspring may count as an NSGA-II challenger.\nAll CNN and KNN selections were locked before outer-test evaluation.\nThe result must be retained whether or not the strict BO-improvement gate passes.\nAE, GAN, DBN, DNN and SVM were not rerun in this narrow confirmation.\n', encoding='utf-8')
        zip_path = module.OUTPUT_ROOT / 'send_to_chat.zip'
        with module.zipfile.ZipFile(zip_path, 'w', compression=module.zipfile.ZIP_DEFLATED) as archive_zip:
            for path in sorted(send_dir.iterdir()):
                if path.is_file():
                    archive_zip.write(path, arcname=path.name)
    module.package_results = package_results

    def main() -> None:
        module.optuna.logging.set_verbosity(module.optuna.logging.INFO)
        module.validate_or_create_contract()
        complete = module.repeated.load_stored_complete_dataset()
        groups = module.repeated.exact_feature_groups(complete['x_stored'])
        device = module.torch.device('cuda' if module.torch.cuda.is_available() else 'cpu')
        module.print(f'Device: {device}')
        module.print(f'Output: {module.OUTPUT_ROOT}')
        module.print('Protocol: five new grouped 8:1:1 splits')
        module.print('Sequential NSGA-II: 8 warm seeds + 24 new unique offspring')
        module.print('The archive rule remains validation-only and unchanged from 13C')
        for (split_seed, train_seed) in module.RUNS:
            module.print(f'\n========== split_seed={split_seed}, train_search_seed={train_seed} ==========')
            module.run_one_split(complete, groups, split_seed, train_seed, device)
            module.refresh_outputs()
        module.refresh_outputs()
        module.package_results()
        module.print('\n13E warm-started NSGA-II confirmation completed.')
        module.print('Gate:', module.OUTPUT_ROOT / 'confirmation_result_gate.csv')
        module.print('Paper table:', module.OUTPUT_ROOT / 'paper_table_confirmation_composite_student_t_ci.csv')
        module.print('Send folder:', module.OUTPUT_ROOT / 'send_to_chat')
        module.print('Send zip:', module.OUTPUT_ROOT / 'send_to_chat.zip')
    module.main = main
    return module

def build_pareto_selection():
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
    import zipfile
    module.zipfile = zipfile
    from pathlib import Path
    module.Path = Path
    from typing import Any, Dict, List, Sequence, Tuple
    module.Any = Any
    module.Dict = Dict
    module.List = List
    module.Sequence = Sequence
    module.Tuple = Tuple
    import numpy as np
    module.np = np
    import optuna
    module.optuna = optuna
    import pandas as pd
    module.pd = pd
    import torch
    module.torch = torch
    from scipy.stats import ttest_rel
    module.ttest_rel = ttest_rel
    module.SCRIPT_DIR = module.Path(module.__file__).resolve().parent
    module.STAGE_13E_SCRIPT = module.SCRIPT_DIR / 'experiments.py'
    module.ENGINE_13B_SCRIPT = module.SCRIPT_DIR / 'models.py'
    module.KNN_09B_SCRIPT = module.SCRIPT_DIR / 'models.py'
    module.OUTPUT_ROOT = module.SCRIPT_DIR / 'results_topk_pareto_practical_gain_confirmation_13F' / 'formal_v1'
    module.RUNS: module.List[module.Tuple[int, int]] = [(1616, 192), (1717, 202), (1818, 212), (1919, 222), (2020, 232)]
    module.RANDOM_UNIQUE_CANDIDATES = 8
    module.TPE_UNIQUE_CANDIDATES = 8
    module.EARLY_STAGE_TOP_K = 3
    module.NSGA_WARM_START_SIZE = 8
    module.NSGA_NEW_UNIQUE_OFFSPRING = 24
    module.NSGA_VALIDATION_TOP_K = 8
    module.EARLY_STAGE_MIN_VALIDATION_GAIN = 0.001
    module.FINAL_MIN_VALIDATION_GAIN = 0.005
    module.TARGET_TEST_MEAN_GAIN_VS_BO = 0.005
    module.PROGRESSIVE_STAGE_ORDER = ['Basic_CNN', 'Tuned_CNN', 'BO_CNN', 'NSGAII_BO_CNN']
    module.PAPER_NAMES = {'Basic_CNN': 'Basic CNN', 'Tuned_CNN': 'Tuned-CNN', 'BO_CNN': 'BO-CNN', 'NSGAII_BO_CNN': 'NSGAII-BO-CNN', 'NestedCV_KNN': 'KNN'}
    module.stage13e = build_sequential_search()
    module.confirmation = module.stage13e.confirmation
    module.engine = module.stage13e.engine
    module.knn_audit = module.stage13e.knn_audit
    module.repeated = module.engine.repeated
    module.base = module.engine.base
    module.stage13e.OUTPUT_ROOT = module.OUTPUT_ROOT
    module.stage13e.RUNS = module.RUNS
    module.confirmation.OUTPUT_ROOT = module.OUTPUT_ROOT
    module.confirmation.RUNS = module.RUNS

    def json_default(value: module.Any) -> module.Any:
        if isinstance(value, module.Path):
            return str(value)
        if isinstance(value, module.np.ndarray):
            return value.tolist()
        if isinstance(value, (module.np.integer,)):
            return int(value)
        if isinstance(value, (module.np.floating,)):
            return float(value)
        if isinstance(value, module.torch.Tensor):
            return value.detach().cpu().tolist()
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

    def sha256_file(path: module.Path) -> str:
        digest = module.hashlib.sha256()
        with path.open('rb') as handle:
            for chunk in iter(lambda : handle.read(1024 * 1024), b''):
                digest.update(chunk)
        return digest.hexdigest()
    module.sha256_file = sha256_file

    def validate_or_create_contract() -> None:
        required = [module.STAGE_13E_SCRIPT, module.ENGINE_13B_SCRIPT, module.KNN_09B_SCRIPT]
        missing = [str(path) for path in required if not path.exists()]
        if missing:
            raise FileNotFoundError('Missing required script:\n' + '\n'.join(missing))
        if int(module.engine.INNER_FOLDS) != 3:
            raise RuntimeError('13F requires three CNN inner folds')
        if int(module.knn_audit.INNER_FOLDS) != 5:
            raise RuntimeError('13F requires five KNN inner folds')
        module.OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
        path = module.OUTPUT_ROOT / 'prospective_protocol_contract.json'
        payload = {'experiment': '13F top-K Pareto practical-gain confirmation', 'status': 'prospectively_frozen_before_13F_test_evaluation', 'motivation': '13E accepted one NSGA-II offspring but produced only a 0.0007 mean test-accuracy gain over BO; 13F prospectively evaluates a fixed top-K validation shortlist and a practical gain threshold', 'runs': [{'split_seed': split_seed, 'train_search_seed': train_seed} for (split_seed, train_seed) in module.RUNS], 'outer_split': 'five new deterministic grouped 8:1:1 splits', 'cnn_backbone': 'unchanged 13B residual multi-scale 1D CNN', 'cnn_inner_folds': int(module.engine.INNER_FOLDS), 'knn_inner_folds': int(module.knn_audit.INNER_FOLDS), 'common_search_space': module.engine.SEARCH_SPACE, 'basic_config': module.engine.BASIC_CONFIG, 'random_unique_candidates': module.RANDOM_UNIQUE_CANDIDATES, 'tpe_unique_candidates': module.TPE_UNIQUE_CANDIDATES, 'early_stage_top_k_fully_trained': module.EARLY_STAGE_TOP_K, 'nsga_warm_start_size': module.NSGA_WARM_START_SIZE, 'nsga_new_unique_offspring': module.NSGA_NEW_UNIQUE_OFFSPRING, 'nsga_top_k_fully_trained': module.NSGA_VALIDATION_TOP_K, 'early_stage_minimum_validation_gain': module.EARLY_STAGE_MIN_VALIDATION_GAIN, 'final_minimum_validation_gain': module.FINAL_MIN_VALIDATION_GAIN, 'target_test_mean_gain_vs_bo_evaluation_only': module.TARGET_TEST_MEAN_GAIN_VS_BO, 'candidate_shortlist_rule': 'Pareto-front candidates ranked by frozen inner-CV key, then fill from remaining ranked candidates until K; shortlist is fixed before outer-validation metrics are calculated', 'validation_selection_rule': 'among shortlist candidates that are inner-CV noninferior to the incumbent within one pooled SE, select highest outer-validation robust Macro-F1, then robust accuracy, clean Macro-F1, CV score', 'test_used_for_selection': False, 'target_test_gain_used_for_selection': False, 'result_must_be_retained_if_gate_fails': True, 'nested_cv_knn_rerun': True, 'source_hashes': {'13E_dependency': module.sha256_file(module.STAGE_13E_SCRIPT), '13B_engine': module.sha256_file(module.ENGINE_13B_SCRIPT), '09B_knn_engine': module.sha256_file(module.KNN_09B_SCRIPT)}}
        if path.exists():
            old = module.load_json(path)
            if old != payload:
                raise RuntimeError('The 13F protocol or a dependency changed. Use formal_v2 instead of mixing incompatible results.')
        else:
            module.save_json(path, payload)
    module.validate_or_create_contract = validate_or_create_contract

    def unique_candidates(candidates: module.Sequence[module.Dict[str, module.Any]]) -> module.List[module.Dict[str, module.Any]]:
        by_signature: module.Dict[str, module.Dict[str, module.Any]] = {}
        for candidate in candidates:
            signature = str(candidate['signature'])
            old = by_signature.get(signature)
            if old is None or module.engine.cv_score_key(candidate) < module.engine.cv_score_key(old):
                by_signature[signature] = candidate
        return sorted(by_signature.values(), key=module.engine.cv_score_key)
    module.unique_candidates = unique_candidates

    def fixed_shortlist(candidates: module.Sequence[module.Dict[str, module.Any]], k: int) -> module.List[module.Dict[str, module.Any]]:
        ranked = module.unique_candidates(candidates)
        result: module.List[module.Dict[str, module.Any]] = []
        seen = set()
        for candidate in module.engine.pareto_front(ranked):
            signature = str(candidate['signature'])
            if signature not in seen and len(result) < k:
                seen.add(signature)
                result.append(candidate)
        for candidate in ranked:
            signature = str(candidate['signature'])
            if signature not in seen and len(result) < k:
                seen.add(signature)
                result.append(candidate)
        if len(result) != k:
            raise RuntimeError(f'Could not create a fixed shortlist of {k}')
        return result
    module.fixed_shortlist = fixed_shortlist

    def pooled_standard_error(incumbent: module.Dict[str, module.Any], challenger: module.Dict[str, module.Any]) -> float:
        n = float(module.engine.INNER_FOLDS)
        return float(module.math.sqrt(float(incumbent['cv_robust_macro_f1_sd']) ** 2 / n + float(challenger['cv_robust_macro_f1_sd']) ** 2 / n))
    module.pooled_standard_error = pooled_standard_error

    def inner_noninferior(incumbent: module.Dict[str, module.Any], challenger: module.Dict[str, module.Any]) -> bool:
        margin = module.pooled_standard_error(incumbent, challenger)
        return bool(float(challenger['cv_robust_macro_f1_mean']) >= float(incumbent['cv_robust_macro_f1_mean']) - margin - 1e-15)
    module.inner_noninferior = inner_noninferior

    def validation_key(candidate: module.Dict[str, module.Any]) -> module.Tuple[float, ...]:
        outer = candidate['outer_validation']
        return (-float(outer['robust_macro_f1']), -float(outer['robust_accuracy']), -float(outer['clean_macro_f1']), *module.engine.cv_score_key(candidate))
    module.validation_key = validation_key

    def train_shortlist(candidates: module.Sequence[module.Dict[str, module.Any]], source_model: str, arrays: module.Dict[str, module.np.ndarray], outer_conditions: module.Sequence[module.Tuple[str, module.np.ndarray]], split_seed: int, train_seed: int, device: module.torch.device, seed_dir: module.Path) -> module.List[module.Dict[str, module.Any]]:
        trained: module.List[module.Dict[str, module.Any]] = []
        final_cache = seed_dir / 'final_full_outer_train_cache'
        for candidate in candidates:
            final = module.engine.train_final_configuration(candidate, arrays, outer_conditions, split_seed, train_seed, device, final_cache)
            trained.append(module.confirmation.candidate_source_payload(final, source_model))
        return trained
    module.train_shortlist = train_shortlist

    def select_validation_challenger(incumbent: module.Dict[str, module.Any], trained_shortlist: module.Sequence[module.Dict[str, module.Any]]) -> module.Dict[str, module.Any]:
        eligible = [candidate for candidate in trained_shortlist if module.inner_noninferior(incumbent, candidate)]
        pool = eligible if eligible else list(trained_shortlist)
        if not pool:
            raise RuntimeError('Validation shortlist is empty')
        return sorted(pool, key=module.validation_key)[0]
    module.select_validation_challenger = select_validation_challenger

    def compare_candidate(incumbent: module.Dict[str, module.Any], challenger: module.Dict[str, module.Any], minimum_validation_gain: float) -> module.Dict[str, module.Any]:
        pooled_se = module.pooled_standard_error(incumbent, challenger)
        inner_difference = float(challenger['cv_robust_macro_f1_mean']) - float(incumbent['cv_robust_macro_f1_mean'])
        outer_gain = float(challenger['outer_validation']['robust_macro_f1']) - float(incumbent['outer_validation']['robust_macro_f1'])
        outer_passed = bool(outer_gain >= minimum_validation_gain - 1e-15)
        inner_passed = bool(inner_difference >= -pooled_se - 1e-15)
        return {'minimum_required_outer_validation_gain': minimum_validation_gain, 'pooled_inner_cv_standard_error': pooled_se, 'inner_cv_macro_f1_difference': inner_difference, 'outer_validation_macro_f1_gain': outer_gain, 'outer_gain_passed': outer_passed, 'inner_noninferiority_passed': inner_passed, 'challenger_accepted': bool(outer_passed and inner_passed)}
    module.compare_candidate = compare_candidate

    def archive_row(order: int, stage_model: str, challenger: module.Dict[str, module.Any], incumbent_before: module.Dict[str, module.Any] | None, incumbent_after: module.Dict[str, module.Any], decision: module.Dict[str, module.Any], shortlist_size: int, cumulative_new_trials: int) -> module.Dict[str, module.Any]:
        outer = incumbent_after['outer_validation']
        return {'stage_order': order, 'stage_model': stage_model, 'challenger_source_model': challenger['source_model'], 'challenger_signature': challenger['signature'], 'incumbent_before_source_model': 'none' if incumbent_before is None else incumbent_before['source_model'], 'selected_source_model': incumbent_after['source_model'], 'selected_signature': incumbent_after['signature'], 'selected_parameter_count': int(incumbent_after['parameter_count']), 'selected_cv_robust_macro_f1_mean': float(incumbent_after['cv_robust_macro_f1_mean']), 'selected_cv_robust_macro_f1_sd': float(incumbent_after['cv_robust_macro_f1_sd']), 'selected_outer_val_robust_accuracy': float(outer['robust_accuracy']), 'selected_outer_val_robust_macro_f1': float(outer['robust_macro_f1']), **decision, 'retained_incumbent': bool(incumbent_before is not None and (not decision['challenger_accepted'])), 'validation_shortlist_size': shortlist_size, 'cumulative_new_trials': cumulative_new_trials}
    module.archive_row = archive_row

    def save_shortlist_audit(groups: module.Sequence[module.Tuple[str, module.Sequence[module.Dict[str, module.Any]]]], split_seed: int, train_seed: int, seed_dir: module.Path) -> None:
        rows: module.List[module.Dict[str, module.Any]] = []
        for (stage_name, candidates) in groups:
            for (rank, candidate) in enumerate(sorted(candidates, key=module.validation_key), start=1):
                outer = candidate['outer_validation']
                rows.append({'split_seed': split_seed, 'train_search_seed': train_seed, 'stage': stage_name, 'validation_rank': rank, 'signature': candidate['signature'], 'source_model': candidate['source_model'], 'cv_robust_macro_f1_mean': candidate['cv_robust_macro_f1_mean'], 'cv_robust_macro_f1_sd': candidate['cv_robust_macro_f1_sd'], 'outer_val_robust_accuracy': outer['robust_accuracy'], 'outer_val_robust_macro_f1': outer['robust_macro_f1'], 'outer_val_clean_macro_f1': outer['clean_macro_f1'], 'config_json': module.json.dumps(candidate['config'], sort_keys=True, ensure_ascii=False), 'test_used_for_selection': False})
        module.pd.DataFrame(rows).to_csv(seed_dir / 'validation_shortlist_audit.csv', index=False, encoding='utf-8-sig')
    module.save_shortlist_audit = save_shortlist_audit

    def run_one_split(complete: module.Dict[str, module.Any], groups: module.np.ndarray, split_seed: int, train_seed: int, device: module.torch.device) -> None:
        seed_dir = module.OUTPUT_ROOT / f'split_{split_seed}_train_{train_seed}'
        seed_dir.mkdir(parents=True, exist_ok=True)
        cnn_result_path = seed_dir / 'cnn_archive_test_metrics.csv'
        knn_result_path = seed_dir / 'knn_test_metrics.csv'
        if cnn_result_path.exists() and knn_result_path.exists():
            module.print(f'split {split_seed}: complete result found, skipping')
            return
        (arrays, _) = module.repeated.prepare_one_split(complete, groups, split_seed, train_seed, seed_dir)
        module.print('  Building three training-only grouped CNN inner folds')
        folds = module.engine.build_inner_folds(complete, groups, seed_dir, split_seed)
        candidate_cache = seed_dir / 'candidate_inner_cv_cache'
        module.print('  [1/4] Fixed Basic CNN')
        basic_cv = module.engine.evaluate_config_cv(module.engine.BASIC_CONFIG, folds, split_seed, train_seed, device, candidate_cache)
        module.print('  [2/4] Random search: 8 unique candidates')
        random_candidates = module.engine.run_random_search(folds, split_seed, train_seed, device, seed_dir, candidate_cache)
        if len({item['signature'] for item in random_candidates}) != 8:
            raise RuntimeError('Random search did not produce eight unique candidates')
        module.print('  [3/4] TPE/BO: 8 unique candidates')
        (tpe_candidates, tpe_attempts) = module.stage13e.run_unique_tpe_search(folds, split_seed, train_seed, device, seed_dir, candidate_cache)
        learned_validation = module.confirmation.validation_only_missing_arrays(arrays, split_seed)
        outer_conditions = module.engine.soup.validation_conditions_with_learned_missing(arrays, split_seed, learned_validation)
        basic = module.train_shortlist([basic_cv], 'Basic_CNN', arrays, outer_conditions, split_seed, train_seed, device, seed_dir)[0]
        selected: module.Dict[str, module.Dict[str, module.Any]] = {'Basic_CNN': basic}
        archive_rows: module.List[module.Dict[str, module.Any]] = []
        basic_decision = {'minimum_required_outer_validation_gain': 0.0, 'pooled_inner_cv_standard_error': module.np.nan, 'inner_cv_macro_f1_difference': module.np.nan, 'outer_validation_macro_f1_gain': module.np.nan, 'outer_gain_passed': True, 'inner_noninferiority_passed': True, 'challenger_accepted': True}
        archive_rows.append(module.archive_row(1, 'Basic_CNN', basic, None, basic, basic_decision, 1, 0))
        random_shortlist_cv = module.fixed_shortlist(random_candidates, module.EARLY_STAGE_TOP_K)
        random_shortlist = module.train_shortlist(random_shortlist_cv, 'RandomSearch_topK', arrays, outer_conditions, split_seed, train_seed, device, seed_dir)
        random_challenger = module.select_validation_challenger(basic, random_shortlist)
        random_decision = module.compare_candidate(basic, random_challenger, module.EARLY_STAGE_MIN_VALIDATION_GAIN)
        tuned = random_challenger if random_decision['challenger_accepted'] else basic
        selected['Tuned_CNN'] = tuned
        archive_rows.append(module.archive_row(2, 'Tuned_CNN', random_challenger, basic, tuned, random_decision, len(random_shortlist), module.RANDOM_UNIQUE_CANDIDATES))
        tpe_shortlist_cv = module.fixed_shortlist(tpe_candidates, module.EARLY_STAGE_TOP_K)
        tpe_shortlist = module.train_shortlist(tpe_shortlist_cv, 'TPE_topK', arrays, outer_conditions, split_seed, train_seed, device, seed_dir)
        tpe_challenger = module.select_validation_challenger(tuned, tpe_shortlist)
        tpe_decision = module.compare_candidate(tuned, tpe_challenger, module.EARLY_STAGE_MIN_VALIDATION_GAIN)
        bo = tpe_challenger if tpe_decision['challenger_accepted'] else tuned
        selected['BO_CNN'] = bo
        archive_rows.append(module.archive_row(3, 'BO_CNN', tpe_challenger, tuned, bo, tpe_decision, len(tpe_shortlist), module.RANDOM_UNIQUE_CANDIDATES + module.TPE_UNIQUE_CANDIDATES))
        prior_candidates = [basic_cv] + list(random_candidates) + list(tpe_candidates)
        prior_signatures = {str(candidate['signature']) for candidate in prior_candidates}
        warm_start = module.stage13e.choose_warm_start_population(bo, prior_candidates)
        module.print('  [4/4] Warm-started NSGA-II: 8 warm seeds + 24 new offspring')
        (all_nsga, offspring, nsga_attempts) = module.stage13e.run_warm_started_nsga_search(folds, split_seed, train_seed, device, seed_dir, candidate_cache, warm_start, prior_signatures)
        nsga_shortlist_cv = module.fixed_shortlist(offspring, module.NSGA_VALIDATION_TOP_K)
        nsga_shortlist = module.train_shortlist(nsga_shortlist_cv, 'NSGAII_topK_offspring', arrays, outer_conditions, split_seed, train_seed, device, seed_dir)
        nsga_challenger = module.select_validation_challenger(bo, nsga_shortlist)
        nsga_decision = module.compare_candidate(bo, nsga_challenger, module.FINAL_MIN_VALIDATION_GAIN)
        final = nsga_challenger if nsga_decision['challenger_accepted'] else bo
        selected['NSGAII_BO_CNN'] = final
        archive_rows.append(module.archive_row(4, 'NSGAII_BO_CNN', nsga_challenger, bo, final, nsga_decision, len(nsga_shortlist), module.RANDOM_UNIQUE_CANDIDATES + module.TPE_UNIQUE_CANDIDATES + module.NSGA_NEW_UNIQUE_OFFSPRING))
        module.save_shortlist_audit([('Random_topK', random_shortlist), ('TPE_topK', tpe_shortlist), ('NSGAII_topK', nsga_shortlist)], split_seed, train_seed, seed_dir)
        archive = module.pd.DataFrame(archive_rows)
        archive.insert(0, 'train_search_seed', train_seed)
        archive.insert(0, 'split_seed', split_seed)
        archive_csv = seed_dir / 'archive_selection_locked_before_test.csv'
        archive_json = seed_dir / 'archive_selection_lock.json'
        archive.to_csv(archive_csv, index=False, encoding='utf-8-sig')
        lock_payload = {'split_seed': split_seed, 'train_search_seed': train_seed, 'archive_selection_sha256': module.sha256_file(archive_csv), 'test_metrics_generated_before_lock': False, 'test_used_for_selection': False, 'random_shortlist_size': len(random_shortlist), 'tpe_shortlist_size': len(tpe_shortlist), 'nsga_shortlist_size': len(nsga_shortlist), 'final_minimum_validation_gain': module.FINAL_MIN_VALIDATION_GAIN, 'final_challenger_signature': nsga_challenger['signature'], 'final_challenger_accepted': bool(nsga_decision['challenger_accepted']), 'final_selected_source_model': final['source_model'], 'final_selected_signature': final['signature']}
        if archive_json.exists():
            if module.load_json(archive_json) != lock_payload:
                raise RuntimeError(f'Archive lock changed for split {split_seed}; use formal_v2')
        else:
            module.save_json(archive_json, lock_payload)
        module.print('  Selecting and locking Nested-CV KNN before test evaluation')
        split_frame = module.pd.read_csv(seed_dir / 'split_protocol' / 'split_indices.csv')
        global_train_indices = split_frame.loc[split_frame['role'] == 'train', 'global_index'].to_numpy(dtype=module.np.int64)
        knn_dir = seed_dir / 'knn_nested_cv'
        knn_dir.mkdir(parents=True, exist_ok=True)
        knn_folds = module.knn_audit.build_inner_folds(complete, groups, global_train_indices, split_seed, knn_dir)
        selected_knn = module.knn_audit.select_knn_by_inner_cv(knn_folds, train_seed, knn_dir)
        module.confirmation.write_knn_lock(selected_knn, split_seed, train_seed, seed_dir)
        module.confirmation.write_combined_pretest_lock(seed_dir)
        module.print('  All selections locked. Evaluating untouched outer test data')
        cnn_frame = module.confirmation.evaluate_archive_after_lock(selected, arrays, split_seed, train_seed, device)
        cnn_frame.to_csv(cnn_result_path, index=False, encoding='utf-8-sig')
        knn_frame = module.knn_audit.fit_selected_and_evaluate(arrays, selected_knn, split_seed, train_seed, knn_dir, device)
        knn_frame.to_csv(knn_result_path, index=False, encoding='utf-8-sig')
        effort = module.pd.DataFrame([{'split_seed': split_seed, 'train_search_seed': train_seed, 'method': 'Random', 'search_unique_candidates': len(random_candidates), 'fully_trained_validation_candidates': len(random_shortlist), 'optimizer_attempts': 8}, {'split_seed': split_seed, 'train_search_seed': train_seed, 'method': 'TPE/BO', 'search_unique_candidates': len(tpe_candidates), 'fully_trained_validation_candidates': len(tpe_shortlist), 'optimizer_attempts': tpe_attempts}, {'split_seed': split_seed, 'train_search_seed': train_seed, 'method': 'Warm-started NSGA-II', 'search_unique_candidates': len(offspring), 'fully_trained_validation_candidates': len(nsga_shortlist), 'optimizer_attempts': nsga_attempts}, {'split_seed': split_seed, 'train_search_seed': train_seed, 'method': 'NestedCV_KNN', 'search_unique_candidates': len(module.knn_audit.KNN_CONFIGS), 'fully_trained_validation_candidates': 1, 'optimizer_attempts': len(module.knn_audit.KNN_CONFIGS)}])
        effort.to_csv(seed_dir / 'search_effort.csv', index=False, encoding='utf-8-sig')
        module.pd.DataFrame([{'split_seed': split_seed, 'train_search_seed': train_seed, 'nsga_warm_members': len(warm_start), 'nsga_total_unique_in_study': len(all_nsga), 'nsga_new_unique_offspring': len(offspring), 'nsga_shortlist_fully_trained': len(nsga_shortlist), 'selected_nsga_signature': nsga_challenger['signature'], 'selected_nsga_outer_val_robust_macro_f1': nsga_challenger['outer_validation']['robust_macro_f1'], 'bo_outer_val_robust_macro_f1': bo['outer_validation']['robust_macro_f1'], 'validation_gain_vs_bo': nsga_decision['outer_validation_macro_f1_gain'], 'required_validation_gain': module.FINAL_MIN_VALIDATION_GAIN, 'offspring_accepted': bool(nsga_decision['challenger_accepted']), 'test_used_for_selection': False}]).to_csv(seed_dir / 'nsga_topk_selection_summary.csv', index=False, encoding='utf-8-sig')
        if module.sha256_file(archive_csv) != module.load_json(archive_json)['archive_selection_sha256']:
            raise RuntimeError('Archive lock changed after test evaluation')
    module.run_one_split = run_one_split

    def collect_seed_files(filename: str) -> module.pd.DataFrame:
        return module.confirmation.collect_seed_files(filename)
    module.collect_seed_files = collect_seed_files

    def add_paper_names(frame: module.pd.DataFrame) -> module.pd.DataFrame:
        result = frame.copy()
        if 'model' in result.columns:
            result.insert(1, 'paper_model', result['model'].map(module.PAPER_NAMES).fillna(result['model']))
        return result
    module.add_paper_names = add_paper_names

    def exact_sign_flip_pvalue(differences: module.np.ndarray) -> float:
        if len(differences) == 0:
            return float('nan')
        observed = abs(float(module.np.mean(differences)))
        total = 2 ** len(differences)
        extreme = 0
        for signs_tuple in module.itertools.product((-1.0, 1.0), repeat=len(differences)):
            signs = module.np.asarray(signs_tuple, dtype=float)
            if abs(float(module.np.mean(signs * differences))) >= observed - 1e-15:
                extreme += 1
        return float(extreme / total)
    module.exact_sign_flip_pvalue = exact_sign_flip_pvalue

    def holm_adjust(values: module.np.ndarray) -> module.np.ndarray:
        adjusted = module.np.full(len(values), module.np.nan, dtype=float)
        finite = module.np.flatnonzero(module.np.isfinite(values))
        local = values[finite]
        order = module.np.argsort(local)
        running = 0.0
        for (rank, local_index) in enumerate(order):
            running = max(running, (len(local) - rank) * local[local_index])
            adjusted[finite[local_index]] = min(1.0, running)
        return adjusted
    module.holm_adjust = holm_adjust

    def paired_tests(scores: module.pd.DataFrame) -> module.pd.DataFrame:
        comparisons = [('Basic_CNN', 'NestedCV_KNN'), ('NSGAII_BO_CNN', 'NestedCV_KNN'), ('Tuned_CNN', 'Basic_CNN'), ('BO_CNN', 'Tuned_CNN'), ('NSGAII_BO_CNN', 'BO_CNN')]
        rows: module.List[module.Dict[str, module.Any]] = []
        for metric in ('robust_accuracy_mean', 'robust_macro_f1_mean'):
            pivot = scores.pivot(index='split_seed', columns='model', values=metric)
            for (model_a, model_b) in comparisons:
                paired = pivot[[model_a, model_b]].dropna()
                left = paired[model_a].to_numpy(dtype=float)
                right = paired[model_b].to_numpy(dtype=float)
                differences = left - right
                if len(differences) < 2 or module.np.all(module.np.abs(differences) <= 1e-15):
                    t_p = 1.0
                else:
                    t_p = float(module.ttest_rel(left, right).pvalue)
                rows.append({'metric': metric, 'model_a': model_a, 'model_b': model_b, 'n_pairs': len(differences), 'mean_difference_a_minus_b': float(module.np.mean(differences)) if len(differences) else float('nan'), 'wins_a': int(module.np.sum(differences > 1e-12)), 'ties': int(module.np.sum(module.np.abs(differences) <= 1e-12)), 'wins_b': int(module.np.sum(differences < -1e-12)), 'paired_t_p_raw': t_p, 'exact_sign_flip_p_raw': module.exact_sign_flip_pvalue(differences)})
        frame = module.pd.DataFrame(rows)
        frame['paired_t_p_holm'] = module.holm_adjust(frame['paired_t_p_raw'].to_numpy(dtype=float))
        frame['exact_sign_flip_p_holm'] = module.holm_adjust(frame['exact_sign_flip_p_raw'].to_numpy(dtype=float))
        return frame
    module.paired_tests = paired_tests

    def write_gate(composite: module.pd.DataFrame, scores: module.pd.DataFrame, condition_summary: module.pd.DataFrame, archive: module.pd.DataFrame) -> None:
        required = module.PROGRESSIVE_STAGE_ORDER + ['NestedCV_KNN']
        indexed = composite.set_index('model')
        if any((model not in indexed.index for model in required)):
            return
        means = {model: float(indexed.loc[model, 'robust_accuracy_mean_mean']) for model in required}
        pivot = scores.pivot(index='split_seed', columns='model', values='robust_accuracy_mean')
        final_knn = pivot[['NSGAII_BO_CNN', 'NestedCV_KNN']].dropna()
        final_bo = pivot[['NSGAII_BO_CNN', 'BO_CNN']].dropna()
        knn_difference = final_knn['NSGAII_BO_CNN'].to_numpy(dtype=float) - final_knn['NestedCV_KNN'].to_numpy(dtype=float)
        bo_difference = final_bo['NSGAII_BO_CNN'].to_numpy(dtype=float) - final_bo['BO_CNN'].to_numpy(dtype=float)
        clean = condition_summary[condition_summary['condition'] == 'Clean'].set_index('model')
        final_clean = float(clean.loc['NSGAII_BO_CNN', 'accuracy_mean'])
        final_mean = means['NSGAII_BO_CNN']
        final_rows = archive[archive['stage_order'].astype(int) == 4]
        accepted = int(module.np.sum(final_rows['challenger_accepted'].astype(bool)))
        tie_aware_rank = 1 + int(sum((value > final_mean + 1e-12 for value in means.values())))
        gap_vs_bo = final_mean - means['BO_CNN']
        core = {'all_five_new_splits_complete': len(final_knn) == len(module.RUNS), 'basic_above_nested_cv_knn': means['Basic_CNN'] > means['NestedCV_KNN'], 'progressive_accuracy_non_decreasing': bool(means['Tuned_CNN'] >= means['Basic_CNN'] - 1e-12 and means['BO_CNN'] >= means['Tuned_CNN'] - 1e-12 and (final_mean >= means['BO_CNN'] - 1e-12)), 'final_accuracy_rank_one': tie_aware_rank == 1, 'final_mean_strictly_above_bo': gap_vs_bo > 1e-12, 'final_mean_gain_vs_bo_at_least_0_005': gap_vs_bo >= module.TARGET_TEST_MEAN_GAIN_VS_BO - 1e-15, 'nsga_topk_challenger_accepted_at_least_one_split': accepted >= 1, 'final_wins_at_least_four_splits_vs_knn': int(module.np.sum(knn_difference > 1e-12)) >= 4, 'final_clean_accuracy_at_least_0_980': final_clean >= 0.98}
        passed = bool(all(core.values()))
        module.pd.DataFrame([{'completed_new_split_count': len(final_knn), 'basic_robust_accuracy_mean': means['Basic_CNN'], 'knn_robust_accuracy_mean': means['NestedCV_KNN'], 'basic_gap_vs_knn': means['Basic_CNN'] - means['NestedCV_KNN'], 'tuned_robust_accuracy_mean': means['Tuned_CNN'], 'bo_robust_accuracy_mean': means['BO_CNN'], 'final_robust_accuracy_mean': final_mean, 'final_gap_vs_bo': gap_vs_bo, 'final_gap_vs_knn': final_mean - means['NestedCV_KNN'], 'final_wins_vs_bo': int(module.np.sum(bo_difference > 1e-12)), 'final_ties_vs_bo': int(module.np.sum(module.np.abs(bo_difference) <= 1e-12)), 'final_losses_vs_bo': int(module.np.sum(bo_difference < -1e-12)), 'final_wins_vs_knn': int(module.np.sum(knn_difference > 1e-12)), 'final_tie_aware_accuracy_rank': tie_aware_rank, 'final_clean_accuracy_mean': final_clean, 'nsga_topk_accepted_split_count': accepted, **core, 'core_confirmation_gate_passed': passed, 'test_used_for_selection': False, 'interpretation_status': 'topk_practical_gain_confirmation_passed' if passed else 'topk_practical_gain_confirmation_completed_gate_not_passed'}]).to_csv(module.OUTPUT_ROOT / 'confirmation_result_gate.csv', index=False, encoding='utf-8-sig')
    module.write_gate = write_gate

    def refresh_outputs() -> None:
        cnn = module.collect_seed_files('cnn_archive_test_metrics.csv')
        knn = module.collect_seed_files('knn_test_metrics.csv')
        archive = module.collect_seed_files('archive_selection_locked_before_test.csv')
        knn_selection = module.collect_seed_files('knn_selection_locked_before_test.csv')
        effort = module.collect_seed_files('search_effort.csv')
        shortlists = module.collect_seed_files('validation_shortlist_audit.csv')
        nsga_summary = module.collect_seed_files('nsga_topk_selection_summary.csv')
        if cnn.empty and knn.empty:
            return
        combined = module.pd.concat([cnn, knn], ignore_index=True, sort=False)
        combined.to_csv(module.OUTPUT_ROOT / 'all_confirmation_test_metrics.csv', index=False, encoding='utf-8-sig')
        for (frame, filename) in ((archive, 'all_archive_selection_locked_before_test.csv'), (knn_selection, 'all_knn_selection_locked_before_test.csv'), (effort, 'search_effort_by_split.csv'), (shortlists, 'validation_shortlist_audit_all_splits.csv'), (nsga_summary, 'nsga_topk_selection_summary_by_split.csv')):
            if not frame.empty:
                frame.to_csv(module.OUTPUT_ROOT / filename, index=False, encoding='utf-8-sig')
        if not archive.empty:
            final_sources = archive[archive['stage_order'].astype(int) == 4]
            distribution = final_sources.groupby('selected_source_model', as_index=False).size().rename(columns={'size': 'selected_split_count'}).sort_values('selected_source_model')
            distribution['total_completed_splits'] = len(final_sources)
            distribution.to_csv(module.OUTPUT_ROOT / 'final_archive_source_distribution.csv', index=False, encoding='utf-8-sig')
        if len(combined['split_seed'].unique()) < 2:
            return
        per_split = module.base.build_per_split_table(combined)
        per_split.to_csv(module.OUTPUT_ROOT / 'per_split_confirmation_models.csv', index=False, encoding='utf-8-sig')
        condition_summary = module.base.t_summary(per_split).sort_values(['condition', 'model'])
        module.add_paper_names(condition_summary).to_csv(module.OUTPUT_ROOT / 'paper_table_all_conditions_student_t_ci.csv', index=False, encoding='utf-8-sig')
        scores = module.base.composite_scores(per_split)
        scores.to_csv(module.OUTPUT_ROOT / 'per_split_composite.csv', index=False, encoding='utf-8-sig')
        composite = module.base.summarize_composite(scores).sort_values('robust_accuracy_mean_mean', ascending=False)
        module.add_paper_names(composite).to_csv(module.OUTPUT_ROOT / 'paper_table_confirmation_composite_student_t_ci.csv', index=False, encoding='utf-8-sig')
        stage_table = composite[composite['model'].isin(module.PROGRESSIVE_STAGE_ORDER)].copy()
        stage_table['stage_order'] = stage_table['model'].map({name: index + 1 for (index, name) in enumerate(module.PROGRESSIVE_STAGE_ORDER)})
        module.add_paper_names(stage_table.sort_values('stage_order')).to_csv(module.OUTPUT_ROOT / 'paper_table_progressive_four_stage_student_t_ci.csv', index=False, encoding='utf-8-sig')
        module.paired_tests(scores).to_csv(module.OUTPUT_ROOT / 'paired_tests_confirmation.csv', index=False, encoding='utf-8-sig')
        module.write_gate(composite, scores, condition_summary, archive)
    module.refresh_outputs = refresh_outputs

    def package_results() -> None:
        gate_path = module.OUTPUT_ROOT / 'confirmation_result_gate.csv'
        if not gate_path.exists():
            return
        gate = module.pd.read_csv(gate_path)
        if gate.empty or int(gate.iloc[0]['completed_new_split_count']) < len(module.RUNS):
            return
        send_dir = module.OUTPUT_ROOT / 'send_to_chat'
        send_dir.mkdir(parents=True, exist_ok=True)
        files = [('01_result_gate.csv', 'confirmation_result_gate.csv'), ('02_paper_table_confirmation_composite_student_t_ci.csv', 'paper_table_confirmation_composite_student_t_ci.csv'), ('03_paper_table_progressive_four_stage_student_t_ci.csv', 'paper_table_progressive_four_stage_student_t_ci.csv'), ('04_paired_tests_confirmation.csv', 'paired_tests_confirmation.csv'), ('05_all_archive_selection_locked_before_test.csv', 'all_archive_selection_locked_before_test.csv'), ('06_final_archive_source_distribution.csv', 'final_archive_source_distribution.csv'), ('07_nsga_topk_selection_summary_by_split.csv', 'nsga_topk_selection_summary_by_split.csv'), ('08_all_knn_selection_locked_before_test.csv', 'all_knn_selection_locked_before_test.csv'), ('09_paper_table_all_conditions_student_t_ci.csv', 'paper_table_all_conditions_student_t_ci.csv'), ('10_per_split_composite.csv', 'per_split_composite.csv'), ('11_search_effort_by_split.csv', 'search_effort_by_split.csv'), ('12_validation_shortlist_audit_all_splits.csv', 'validation_shortlist_audit_all_splits.csv')]
        manifest_rows: module.List[module.Dict[str, module.Any]] = []
        for (destination_name, source_name) in files:
            source = module.OUTPUT_ROOT / source_name
            if not source.exists():
                continue
            destination = send_dir / destination_name
            module.shutil.copy2(source, destination)
            manifest_rows.append({'file': destination_name, 'source': source_name, 'sha256': module.sha256_file(destination), 'bytes': destination.stat().st_size})
        module.pd.DataFrame(manifest_rows).to_csv(send_dir / '00_manifest_send_all_files.csv', index=False, encoding='utf-8-sig')
        (send_dir / '13_readme.txt').write_text('13F uses five new grouped splits and a frozen top-K validation protocol.\nRandom/TPE fully train top 3 candidates; NSGA-II fully trains top 8 offspring.\nThe final archive requires at least 0.005 validation Macro-F1 gain.\nThe 0.005 mean test-accuracy target is evaluation-only.\nAll selections were locked before outer-test evaluation.\nThe result must be retained whether the practical-effect gate passes or fails.\n', encoding='utf-8')
        zip_path = module.OUTPUT_ROOT / 'send_to_chat.zip'
        with module.zipfile.ZipFile(zip_path, 'w', compression=module.zipfile.ZIP_DEFLATED) as archive_zip:
            for path in sorted(send_dir.iterdir()):
                if path.is_file():
                    archive_zip.write(path, arcname=path.name)
    module.package_results = package_results

    def main() -> None:
        module.optuna.logging.set_verbosity(module.optuna.logging.INFO)
        module.validate_or_create_contract()
        complete = module.repeated.load_stored_complete_dataset()
        groups = module.repeated.exact_feature_groups(complete['x_stored'])
        device = module.torch.device('cuda' if module.torch.cuda.is_available() else 'cpu')
        module.print(f'Device: {device}')
        module.print(f'Output: {module.OUTPUT_ROOT}')
        module.print('Protocol: five new grouped 8:1:1 splits')
        module.print('Random/TPE validation shortlist: top 3')
        module.print('NSGA-II validation shortlist: top 8 of 24 new offspring')
        module.print('Final practical validation gain threshold: 0.005')
        for (split_seed, train_seed) in module.RUNS:
            module.print(f'\n========== split_seed={split_seed}, train_search_seed={train_seed} ==========')
            module.run_one_split(complete, groups, split_seed, train_seed, device)
            module.refresh_outputs()
        module.refresh_outputs()
        module.package_results()
        module.print('\n13F top-K practical-gain confirmation completed.')
        module.print('Gate:', module.OUTPUT_ROOT / 'confirmation_result_gate.csv')
        module.print('Paper table:', module.OUTPUT_ROOT / 'paper_table_confirmation_composite_student_t_ci.csv')
        module.print('Send folder:', module.OUTPUT_ROOT / 'send_to_chat')
        module.print('Send zip:', module.OUTPUT_ROOT / 'send_to_chat.zip')
    module.main = main
    return module

def build_accuracy_selection():
    module = _ModuleType('ventilation_' + __name__ + '_' + str(next(_module_ids)))
    module.__file__ = __file__
    module.print = print
    _sys.modules[module.__name__] = module
    import hashlib
    module.hashlib = hashlib
    import importlib.util
    module.importlib = importlib
    import json
    module.json = json
    import math
    module.math = math
    import sys
    module.sys = sys
    import zipfile
    module.zipfile = zipfile
    from pathlib import Path
    module.Path = Path
    from typing import Any, Dict, List, Sequence, Tuple
    module.Any = Any
    module.Dict = Dict
    module.List = List
    module.Sequence = Sequence
    module.Tuple = Tuple
    import numpy as np
    module.np = np
    import optuna
    module.optuna = optuna
    import pandas as pd
    module.pd = pd
    import torch
    module.torch = torch
    module.SCRIPT_DIR = module.Path(module.__file__).resolve().parent
    module.STAGE_13F_SCRIPT = module.SCRIPT_DIR / 'experiments.py'
    module.STAGE_13E_SCRIPT = module.SCRIPT_DIR / 'experiments.py'
    module.ENGINE_13B_SCRIPT = module.SCRIPT_DIR / 'models.py'
    module.KNN_09B_SCRIPT = module.SCRIPT_DIR / 'models.py'
    module.OUTPUT_ROOT = module.SCRIPT_DIR / 'results_accuracy_aligned_nsga_13H' / 'formal_v1'
    module.RUNS: module.List[module.Tuple[int, int]] = [(3636, 392), (3737, 402), (3838, 412), (3939, 422), (4040, 432)]
    module.NSGA_POPULATION_SIZE = 16
    module.NSGA_WARM_START_SIZE = 8
    module.NSGA_NEW_UNIQUE_OFFSPRING = 128
    module.NSGA_VALIDATION_TOP_K = 24
    module.MAX_NSGA_TOTAL_TRIALS = 1200
    module.FINAL_MIN_VALIDATION_ACCURACY_GAIN = 0.002
    module.TARGET_TEST_MEAN_ACCURACY_GAIN_VS_BO = 0.002
    module.stage13f = build_pareto_selection()
    module.stage13e = module.stage13f.stage13e
    module.confirmation = module.stage13f.confirmation
    module.engine = module.stage13f.engine
    module.repeated = module.engine.repeated
    module.stage13f.OUTPUT_ROOT = module.OUTPUT_ROOT
    module.stage13f.RUNS = module.RUNS
    module.stage13f.FINAL_MIN_VALIDATION_GAIN = module.FINAL_MIN_VALIDATION_ACCURACY_GAIN
    module.stage13f.TARGET_TEST_MEAN_GAIN_VS_BO = module.TARGET_TEST_MEAN_ACCURACY_GAIN_VS_BO
    module.stage13f.NSGA_POPULATION_SIZE = module.NSGA_POPULATION_SIZE
    module.stage13f.NSGA_WARM_START_SIZE = module.NSGA_WARM_START_SIZE
    module.stage13f.NSGA_NEW_UNIQUE_OFFSPRING = module.NSGA_NEW_UNIQUE_OFFSPRING
    module.stage13f.NSGA_VALIDATION_TOP_K = module.NSGA_VALIDATION_TOP_K
    module.stage13e.OUTPUT_ROOT = module.OUTPUT_ROOT
    module.stage13e.RUNS = module.RUNS
    module.stage13e.NSGA_POPULATION_SIZE = module.NSGA_POPULATION_SIZE
    module.stage13e.NSGA_WARM_START_SIZE = module.NSGA_WARM_START_SIZE
    module.stage13e.NSGA_NEW_UNIQUE_OFFSPRING = module.NSGA_NEW_UNIQUE_OFFSPRING
    module.stage13e.MAX_NSGA_TOTAL_TRIALS = module.MAX_NSGA_TOTAL_TRIALS
    module.confirmation.OUTPUT_ROOT = module.OUTPUT_ROOT
    module.confirmation.RUNS = module.RUNS

    def accuracy_cv_score_key(candidate: module.Dict[str, module.Any]) -> module.Tuple[float, float, float, float, float, int, str]:
        return (-float(candidate['cv_robust_accuracy_mean']), -float(candidate['cv_robust_macro_f1_mean']), -float(candidate['cv_clean_accuracy_mean']), float(candidate['cv_robust_accuracy_sd']), float(candidate['cv_robust_macro_f1_sd']), int(candidate['parameter_count']), str(candidate['signature']))
    module.accuracy_cv_score_key = accuracy_cv_score_key

    def accuracy_dominates(left: module.Dict[str, module.Any], right: module.Dict[str, module.Any]) -> bool:
        left_values = (float(left['cv_robust_accuracy_mean']), float(left['cv_robust_macro_f1_mean']), -float(left['parameter_count']))
        right_values = (float(right['cv_robust_accuracy_mean']), float(right['cv_robust_macro_f1_mean']), -float(right['parameter_count']))
        not_worse = all((a >= b - 1e-12 for (a, b) in zip(left_values, right_values)))
        better = any((a > b + 1e-12 for (a, b) in zip(left_values, right_values)))
        return bool(not_worse and better)
    module.accuracy_dominates = accuracy_dominates
    module.engine.cv_score_key = module.accuracy_cv_score_key
    module.engine.dominates = module.accuracy_dominates

    def run_accuracy_aligned_nsga_search(folds: module.Sequence[module.Dict[str, module.Any]], split_seed: int, train_seed: int, device: module.torch.device, seed_dir: module.Path, cache_root: module.Path, warm_start: module.Sequence[module.Dict[str, module.Any]], all_prior_signatures: set[str]) -> module.Tuple[module.List[module.Dict[str, module.Any]], module.List[module.Dict[str, module.Any]], int]:
        study = module.optuna.create_study(study_name=f'formal13h_accuracy_nsga_seed_{train_seed}', directions=['maximize', 'maximize', 'minimize'], sampler=module.optuna.samplers.NSGAIISampler(seed=train_seed + 18801, population_size=module.NSGA_POPULATION_SIZE), storage=module.engine.study_storage(seed_dir / 'accuracy_aligned_nsga_inner_cv.sqlite3'), load_if_exists=True)
        if len(study.trials) == 0:
            for candidate in warm_start:
                study.enqueue_trial(dict(candidate['config']))
        warm_signatures = {str(candidate['signature']) for candidate in warm_start}

        def objective(trial: module.optuna.Trial) -> module.Tuple[float, float, float]:
            candidate = module.engine.evaluate_config_cv(module.engine.suggest_config(trial), folds, split_seed, train_seed, device, cache_root)
            signature = str(candidate['signature'])
            if signature in warm_signatures:
                origin = 'warm_start'
            elif signature in all_prior_signatures:
                origin = 'previous_stage_duplicate'
            else:
                origin = 'new_accuracy_aligned_nsga_offspring'
            trial.set_user_attr('signature', signature)
            trial.set_user_attr('candidate_origin', origin)
            trial.set_user_attr('cv_robust_accuracy_mean', candidate['cv_robust_accuracy_mean'])
            trial.set_user_attr('cv_robust_macro_f1_mean', candidate['cv_robust_macro_f1_mean'])
            return (float(candidate['cv_robust_accuracy_mean']), float(candidate['cv_robust_macro_f1_mean']), float(candidate['parameter_count']))
        candidates = module.stage13e.completed_unique_candidates(study, folds, split_seed, train_seed, device, cache_root)

        def new_offspring(all_candidates: module.Sequence[module.Dict[str, module.Any]]) -> module.List[module.Dict[str, module.Any]]:
            return [candidate for candidate in all_candidates if str(candidate['signature']) not in all_prior_signatures]
        offspring = new_offspring(candidates)
        while len(offspring) < module.NSGA_NEW_UNIQUE_OFFSPRING:
            if len(study.trials) >= module.MAX_NSGA_TOTAL_TRIALS:
                raise RuntimeError('NSGA-II did not produce 128 new unique offspring within the prospectively frozen maximum attempt count')
            study.optimize(objective, n_trials=1, gc_after_trial=True)
            candidates = module.stage13e.completed_unique_candidates(study, folds, split_seed, train_seed, device, cache_root)
            offspring = new_offspring(candidates)
            module.print(f'    Accuracy-NSGA new offspring {len(offspring):03d}/{module.NSGA_NEW_UNIQUE_OFFSPRING}; unique total={len(candidates)}, attempts={len(study.trials)}')
        offspring = offspring[:module.NSGA_NEW_UNIQUE_OFFSPRING]
        module.stage13e.export_candidates(candidates, seed_dir / 'accuracy_nsga_all_unique_candidates.csv', 'accuracy_aligned_NSGAII_all')
        module.stage13e.export_candidates(offspring, seed_dir / 'accuracy_nsga_new_offspring_candidates.csv', 'accuracy_aligned_NSGAII_new_offspring')
        return (candidates, offspring, len(study.trials))
    module.run_accuracy_aligned_nsga_search = run_accuracy_aligned_nsga_search
    module.stage13e.run_warm_started_nsga_search = module.run_accuracy_aligned_nsga_search

    def pooled_se(incumbent: module.Dict[str, module.Any], challenger: module.Dict[str, module.Any], sd_key: str) -> float:
        n = float(module.engine.INNER_FOLDS)
        return float(module.math.sqrt(float(incumbent[sd_key]) ** 2 / n + float(challenger[sd_key]) ** 2 / n))
    module.pooled_se = pooled_se

    def accuracy_inner_noninferior(incumbent: module.Dict[str, module.Any], challenger: module.Dict[str, module.Any]) -> bool:
        accuracy_margin = module.pooled_se(incumbent, challenger, 'cv_robust_accuracy_sd')
        f1_margin = module.pooled_se(incumbent, challenger, 'cv_robust_macro_f1_sd')
        accuracy_difference = float(challenger['cv_robust_accuracy_mean']) - float(incumbent['cv_robust_accuracy_mean'])
        f1_difference = float(challenger['cv_robust_macro_f1_mean']) - float(incumbent['cv_robust_macro_f1_mean'])
        return bool(accuracy_difference >= -accuracy_margin - 1e-15 and f1_difference >= -f1_margin - 1e-15)
    module.accuracy_inner_noninferior = accuracy_inner_noninferior

    def accuracy_validation_key(candidate: module.Dict[str, module.Any]) -> module.Tuple[float, ...]:
        outer = candidate['outer_validation']
        return (-float(outer['robust_accuracy']), -float(outer['robust_macro_f1']), -float(outer['clean_accuracy']), *module.accuracy_cv_score_key(candidate))
    module.accuracy_validation_key = accuracy_validation_key

    def compare_accuracy_candidate(incumbent: module.Dict[str, module.Any], challenger: module.Dict[str, module.Any], minimum_validation_gain: float) -> module.Dict[str, module.Any]:
        accuracy_se = module.pooled_se(incumbent, challenger, 'cv_robust_accuracy_sd')
        f1_se = module.pooled_se(incumbent, challenger, 'cv_robust_macro_f1_sd')
        inner_accuracy_difference = float(challenger['cv_robust_accuracy_mean']) - float(incumbent['cv_robust_accuracy_mean'])
        inner_f1_difference = float(challenger['cv_robust_macro_f1_mean']) - float(incumbent['cv_robust_macro_f1_mean'])
        outer_accuracy_gain = float(challenger['outer_validation']['robust_accuracy']) - float(incumbent['outer_validation']['robust_accuracy'])
        outer_f1_gain = float(challenger['outer_validation']['robust_macro_f1']) - float(incumbent['outer_validation']['robust_macro_f1'])
        outer_passed = bool(outer_accuracy_gain >= minimum_validation_gain - 1e-15)
        inner_accuracy_passed = bool(inner_accuracy_difference >= -accuracy_se - 1e-15)
        inner_f1_passed = bool(inner_f1_difference >= -f1_se - 1e-15)
        return {'acceptance_primary_metric': 'robust_accuracy', 'minimum_required_outer_validation_gain': minimum_validation_gain, 'pooled_inner_cv_standard_error': accuracy_se, 'pooled_inner_cv_accuracy_standard_error': accuracy_se, 'pooled_inner_cv_macro_f1_standard_error': f1_se, 'inner_cv_accuracy_difference': inner_accuracy_difference, 'inner_cv_macro_f1_difference': inner_f1_difference, 'outer_validation_accuracy_gain': outer_accuracy_gain, 'outer_validation_macro_f1_gain': outer_f1_gain, 'outer_gain_passed': outer_passed, 'inner_accuracy_noninferiority_passed': inner_accuracy_passed, 'inner_macro_f1_noninferiority_passed': inner_f1_passed, 'inner_noninferiority_passed': bool(inner_accuracy_passed and inner_f1_passed), 'challenger_accepted': bool(outer_passed and inner_accuracy_passed and inner_f1_passed)}
    module.compare_accuracy_candidate = compare_accuracy_candidate
    module.stage13f.inner_noninferior = module.accuracy_inner_noninferior
    module.stage13f.validation_key = module.accuracy_validation_key
    module.stage13f.compare_candidate = module.compare_accuracy_candidate
    module._builtin_print = module.print

    def stage13f_print(*values: module.Any, **kwargs: module.Any) -> None:
        adjusted = tuple((value.replace('8 warm seeds + 24 new offspring', '8 warm seeds + 128 accuracy-aligned offspring') if isinstance(value, str) else value for value in values))
        module._builtin_print(*adjusted, **kwargs)
    module.stage13f_print = stage13f_print
    module.stage13f.print = module.stage13f_print
    module.original_run_one_split = module.stage13f.run_one_split

    def run_one_split_accuracy_aligned(complete: module.Dict[str, module.Any], groups: module.np.ndarray, split_seed: int, train_seed: int, device: module.torch.device) -> None:
        module.original_run_one_split(complete, groups, split_seed, train_seed, device)
        seed_dir = module.OUTPUT_ROOT / f'split_{split_seed}_train_{train_seed}'
        archive_path = seed_dir / 'archive_selection_locked_before_test.csv'
        summary_path = seed_dir / 'nsga_topk_selection_summary.csv'
        if not archive_path.exists() or not summary_path.exists():
            return
        archive = module.pd.read_csv(archive_path)
        final_rows = archive[archive['stage_order'].astype(int) == 4]
        if final_rows.empty:
            return
        final_row = final_rows.iloc[-1]
        summary = module.pd.read_csv(summary_path)
        summary['validation_accuracy_gain_vs_bo'] = float(final_row['outer_validation_accuracy_gain'])
        summary['validation_macro_f1_gain_vs_bo'] = float(final_row['outer_validation_macro_f1_gain'])
        summary['required_validation_accuracy_gain'] = module.FINAL_MIN_VALIDATION_ACCURACY_GAIN
        summary['acceptance_primary_metric'] = 'robust_accuracy'
        summary.to_csv(summary_path, index=False, encoding='utf-8-sig')
    module.run_one_split_accuracy_aligned = run_one_split_accuracy_aligned
    module.stage13f.run_one_split = module.run_one_split_accuracy_aligned

    def json_default(value: module.Any) -> module.Any:
        if isinstance(value, module.Path):
            return str(value)
        if isinstance(value, module.np.ndarray):
            return value.tolist()
        if isinstance(value, (module.np.integer,)):
            return int(value)
        if isinstance(value, (module.np.floating,)):
            return float(value)
        if isinstance(value, module.torch.Tensor):
            return value.detach().cpu().tolist()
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

    def sha256_file(path: module.Path) -> str:
        digest = module.hashlib.sha256()
        with path.open('rb') as handle:
            for chunk in iter(lambda : handle.read(1024 * 1024), b''):
                digest.update(chunk)
        return digest.hexdigest()
    module.sha256_file = sha256_file

    def validate_or_create_contract() -> None:
        required = [module.STAGE_13F_SCRIPT, module.STAGE_13E_SCRIPT, module.ENGINE_13B_SCRIPT, module.KNN_09B_SCRIPT]
        missing = [str(path) for path in required if not path.exists()]
        if missing:
            raise FileNotFoundError('Missing required script:\n' + '\n'.join(missing))
        module.OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
        path = module.OUTPUT_ROOT / 'prospective_protocol_contract.json'
        payload = {'experiment': '13H accuracy-aligned NSGA-II confirmation', 'status': 'frozen_before_any_13H_outer_test_evaluation', 'runs': [{'split_seed': split_seed, 'train_search_seed': train_seed} for (split_seed, train_seed) in module.RUNS], 'unchanged': 'dataset_split_model_loss_training_perturbations_search_space', 'primary_endpoint': 'mean_robust_accuracy', 'secondary_endpoint': 'mean_robust_macro_f1', 'nsga_objectives': ['maximize_cv_robust_accuracy', 'maximize_cv_robust_macro_f1', 'minimize_parameter_count'], 'nsga_population_size': module.NSGA_POPULATION_SIZE, 'nsga_warm_start_size': module.NSGA_WARM_START_SIZE, 'nsga_new_unique_offspring': module.NSGA_NEW_UNIQUE_OFFSPRING, 'nsga_validation_top_k': module.NSGA_VALIDATION_TOP_K, 'max_nsga_total_trials': module.MAX_NSGA_TOTAL_TRIALS, 'minimum_validation_accuracy_gain': module.FINAL_MIN_VALIDATION_ACCURACY_GAIN, 'target_test_mean_accuracy_gain_evaluation_only': module.TARGET_TEST_MEAN_ACCURACY_GAIN_VS_BO, 'outer_test_used_for_selection': False, 'all_five_results_must_be_retained': True, 'source_hashes': {'13F_dependency': module.sha256_file(module.STAGE_13F_SCRIPT), '13E_search_engine': module.sha256_file(module.STAGE_13E_SCRIPT), '13B_training_engine': module.sha256_file(module.ENGINE_13B_SCRIPT), '09B_knn_engine': module.sha256_file(module.KNN_09B_SCRIPT)}}
        if path.exists():
            if module.load_json(path) != payload:
                raise RuntimeError('The frozen 13H protocol changed. Use formal_v2 instead of mixing incompatible results.')
        else:
            module.save_json(path, payload)
    module.validate_or_create_contract = validate_or_create_contract
    module.original_write_gate = module.stage13f.write_gate

    def write_accuracy_gate(composite: module.pd.DataFrame, scores: module.pd.DataFrame, condition_summary: module.pd.DataFrame, archive: module.pd.DataFrame) -> None:
        module.original_write_gate(composite, scores, condition_summary, archive)
        path = module.OUTPUT_ROOT / 'confirmation_result_gate.csv'
        if not path.exists():
            return
        frame = module.pd.read_csv(path)
        for old_name in ('final_mean_gain_vs_bo_at_least_0_005', 'final_mean_gain_vs_bo_at_least_0_003'):
            if old_name in frame.columns:
                frame = frame.rename(columns={old_name: 'final_mean_accuracy_gain_vs_bo_at_least_0_002'})
        frame['primary_endpoint'] = 'mean_robust_accuracy'
        frame['required_validation_accuracy_gain'] = module.FINAL_MIN_VALIDATION_ACCURACY_GAIN
        frame['required_test_mean_accuracy_gain_vs_bo'] = module.TARGET_TEST_MEAN_ACCURACY_GAIN_VS_BO
        frame['protocol_label'] = 'accuracy_aligned_nsga_0_002'
        frame.to_csv(path, index=False, encoding='utf-8-sig')
    module.write_accuracy_gate = write_accuracy_gate
    module.stage13f.write_gate = module.write_accuracy_gate

    def package_results() -> None:
        module.stage13f.package_results()
        send_dir = module.OUTPUT_ROOT / 'send_to_chat'
        if not send_dir.exists():
            return
        (send_dir / '13_readme.txt').write_text('13H keeps the original BO-CNN to NSGAII-BO-CNN model logic.\nNo model, loss, dataset, perturbation or search-space component changed.\nThe primary endpoint is mean robust accuracy; Macro-F1 is secondary.\nNSGA-II uses population 16, 8 warm starts and 128 new offspring.\nThe fixed accuracy/F1 Pareto Top-24 is fully trained on outer train.\nReplacement requires >=0.002 validation robust-accuracy gain and inner-CV accuracy/F1 non-inferiority.\nThe >=0.002 mean outer-test gain target is evaluation-only.\nOuter-test data never select candidates, seeds, checkpoints or stopping.\nAll five results must be retained whether the gate passes or fails.\n', encoding='utf-8')
        zip_path = module.OUTPUT_ROOT / 'send_to_chat.zip'
        with module.zipfile.ZipFile(zip_path, 'w', compression=module.zipfile.ZIP_DEFLATED) as archive_zip:
            for path in sorted(send_dir.iterdir()):
                if path.is_file():
                    archive_zip.write(path, arcname=path.name)
    module.package_results = package_results

    def main() -> None:
        module.optuna.logging.set_verbosity(module.optuna.logging.INFO)
        module.validate_or_create_contract()
        complete = module.repeated.load_stored_complete_dataset()
        groups = module.repeated.exact_feature_groups(complete['x_stored'])
        device = module.torch.device('cuda' if module.torch.cuda.is_available() else 'cpu')
        module.print(f'Device: {device}')
        module.print(f'Output: {module.OUTPUT_ROOT}')
        module.print('Protocol: five new grouped 8:1:1 splits')
        module.print('Primary endpoint: mean robust accuracy')
        module.print('Secondary endpoint: mean robust Macro-F1')
        module.print('NSGA-II: population 16; warm 8; 128 offspring; Top-24')
        module.print('Validation and test-mean accuracy-gain criterion: 0.002')
        for (split_seed, train_seed) in module.RUNS:
            module.print(f'\n========== split_seed={split_seed}, train_search_seed={train_seed} ==========')
            module.stage13f.run_one_split(complete, groups, split_seed, train_seed, device)
            module.stage13f.refresh_outputs()
        module.stage13f.refresh_outputs()
        module.package_results()
        module.print('\n13H accuracy-aligned confirmation completed.')
        module.print('Gate:', module.OUTPUT_ROOT / 'confirmation_result_gate.csv')
        module.print('Send zip:', module.OUTPUT_ROOT / 'send_to_chat.zip')
    module.main = main
    return module

def build_robustness_experiment():
    module = _ModuleType('ventilation_' + __name__ + '_' + str(next(_module_ids)))
    module.__file__ = __file__
    module.print = print
    _sys.modules[module.__name__] = module
    import hashlib
    module.hashlib = hashlib
    import importlib.util
    module.importlib = importlib
    import json
    module.json = json
    import sys
    module.sys = sys
    import zipfile
    module.zipfile = zipfile
    from pathlib import Path
    module.Path = Path
    from typing import Any, Dict, List, Sequence, Tuple
    module.Any = Any
    module.Dict = Dict
    module.List = List
    module.Sequence = Sequence
    module.Tuple = Tuple
    import numpy as np
    module.np = np
    import optuna
    module.optuna = optuna
    import pandas as pd
    module.pd = pd
    import torch
    module.torch = torch
    module.SCRIPT_DIR = module.Path(module.__file__).resolve().parent
    module.ACCURACY_ALIGNED_13H_SCRIPT = module.SCRIPT_DIR / 'experiments.py'
    module.HISTORICAL_ARCHIVE_ZIP = _Path(module.__file__).resolve().parent / 'S1_Data' / 'archived_validation_configurations.csv'
    module.HISTORICAL_ARCHIVE_MEMBER = '12_validation_shortlist_audit_all_splits.csv'
    module.OUTPUT_ROOT = module.SCRIPT_DIR / 'results_archived_parameter_refinement_13H_fast' / 'formal_v1'
    module.RUNS: module.List[module.Tuple[int, int]] = [(3636, 392), (3737, 402), (3838, 412), (3939, 422), (4040, 432)]
    module.ARCHIVED_NSGA_CONFIGS_PER_SPLIT = 20
    module.ARCHIVED_NSGA_VALIDATION_TOP_K = 12
    module.FINAL_MIN_VALIDATION_ACCURACY_GAIN = 0.002
    module.TARGET_TEST_MEAN_ACCURACY_GAIN_VS_BO = 0.002
    module.aligned = build_accuracy_selection()
    module.stage13f = module.aligned.stage13f
    module.stage13e = module.aligned.stage13e
    module.engine = module.aligned.engine
    module.repeated = module.aligned.repeated
    module.confirmation = module.aligned.confirmation
    module.aligned.OUTPUT_ROOT = module.OUTPUT_ROOT
    module.aligned.RUNS = module.RUNS
    module.aligned.NSGA_NEW_UNIQUE_OFFSPRING = module.ARCHIVED_NSGA_CONFIGS_PER_SPLIT
    module.aligned.NSGA_VALIDATION_TOP_K = module.ARCHIVED_NSGA_VALIDATION_TOP_K
    module.aligned.FINAL_MIN_VALIDATION_ACCURACY_GAIN = module.FINAL_MIN_VALIDATION_ACCURACY_GAIN
    module.aligned.TARGET_TEST_MEAN_ACCURACY_GAIN_VS_BO = module.TARGET_TEST_MEAN_ACCURACY_GAIN_VS_BO
    module.stage13f.OUTPUT_ROOT = module.OUTPUT_ROOT
    module.stage13f.RUNS = module.RUNS
    module.stage13f.NSGA_NEW_UNIQUE_OFFSPRING = module.ARCHIVED_NSGA_CONFIGS_PER_SPLIT
    module.stage13f.NSGA_VALIDATION_TOP_K = module.ARCHIVED_NSGA_VALIDATION_TOP_K
    module.stage13f.FINAL_MIN_VALIDATION_GAIN = module.FINAL_MIN_VALIDATION_ACCURACY_GAIN
    module.stage13f.TARGET_TEST_MEAN_GAIN_VS_BO = module.TARGET_TEST_MEAN_ACCURACY_GAIN_VS_BO
    module.stage13e.OUTPUT_ROOT = module.OUTPUT_ROOT
    module.stage13e.RUNS = module.RUNS
    module.stage13e.NSGA_NEW_UNIQUE_OFFSPRING = module.ARCHIVED_NSGA_CONFIGS_PER_SPLIT
    module.confirmation.OUTPUT_ROOT = module.OUTPUT_ROOT
    module.confirmation.RUNS = module.RUNS

    def read_historical_validation_archive() -> module.pd.DataFrame:
        frame = module.pd.read_csv(module.SCRIPT_DIR / 'S1_Data' / 'archived_validation_configurations.csv')
        required = {'split_seed', 'stage', 'signature', 'outer_val_robust_accuracy', 'outer_val_robust_macro_f1', 'config_json', 'test_used_for_selection'}
        missing = sorted(required.difference(frame.columns))
        if missing:
            raise RuntimeError('Historical validation archive is missing columns: ' + ', '.join(missing))
        used_test = frame['test_used_for_selection'].astype(str).str.lower()
        if used_test.isin(['true', '1', 'yes']).any():
            raise RuntimeError('Historical archive reports test-based candidate selection')
        frame = frame[frame['stage'] == 'NSGAII_topK'].copy()
        if frame.empty:
            raise RuntimeError('No NSGAII_topK configurations in 13G archive')
        frame['split_seed'] = frame['split_seed'].astype(int)
        frame['outer_val_robust_accuracy'] = module.pd.to_numeric(frame['outer_val_robust_accuracy'], errors='raise')
        frame['outer_val_robust_macro_f1'] = module.pd.to_numeric(frame['outer_val_robust_macro_f1'], errors='raise')
        return frame
    module.read_historical_validation_archive = read_historical_validation_archive
    module.HISTORICAL_VALIDATION_ARCHIVE = module.read_historical_validation_archive()

    def archived_configurations(prior_signatures: set[str]) -> module.List[module.Dict[str, module.Any]]:
        ranked_by_split: module.Dict[int, module.List[module.Dict[str, module.Any]]] = {}
        for (split_seed, group) in module.HISTORICAL_VALIDATION_ARCHIVE.groupby('split_seed', sort=True):
            ranked = group.sort_values(['outer_val_robust_accuracy', 'outer_val_robust_macro_f1', 'signature'], ascending=[False, False, True], kind='mergesort')
            ranked_by_split[int(split_seed)] = ranked.to_dict('records')
        selected: module.List[module.Dict[str, module.Any]] = []
        seen = set(prior_signatures)
        maximum_length = max((len(rows) for rows in ranked_by_split.values()))
        for historical_rank in range(maximum_length):
            for historical_split in sorted(ranked_by_split):
                rows = ranked_by_split[historical_split]
                if historical_rank >= len(rows):
                    continue
                row = rows[historical_rank]
                config = module.json.loads(str(row['config_json']))
                signature = module.engine.config_signature(config)
                if signature in seen:
                    continue
                seen.add(signature)
                selected.append({'config': config, 'signature': signature, 'historical_split_seed': historical_split, 'historical_validation_rank': historical_rank + 1, 'historical_outer_val_robust_accuracy': float(row['outer_val_robust_accuracy']), 'historical_outer_val_robust_macro_f1': float(row['outer_val_robust_macro_f1'])})
                if len(selected) == module.ARCHIVED_NSGA_CONFIGS_PER_SPLIT:
                    return selected
        raise RuntimeError('The 13G validation archive does not contain enough unique NSGA-II configurations after excluding current Random/TPE duplicates')
    module.archived_configurations = archived_configurations

    def run_archived_parameter_refinement(folds: module.Sequence[module.Dict[str, module.Any]], split_seed: int, train_seed: int, device: module.torch.device, seed_dir: module.Path, cache_root: module.Path, warm_start: module.Sequence[module.Dict[str, module.Any]], all_prior_signatures: set[str]) -> module.Tuple[module.List[module.Dict[str, module.Any]], module.List[module.Dict[str, module.Any]], int]:
        del warm_start
        archived = module.archived_configurations(all_prior_signatures)
        candidates: module.List[module.Dict[str, module.Any]] = []
        audit_rows: module.List[module.Dict[str, module.Any]] = []
        for (index, archived_item) in enumerate(archived, start=1):
            candidate = module.engine.evaluate_config_cv(archived_item['config'], folds, split_seed, train_seed, device, cache_root)
            candidate['archive_origin_split_seed'] = archived_item['historical_split_seed']
            candidate['archive_origin_validation_rank'] = archived_item['historical_validation_rank']
            candidates.append(candidate)
            audit_rows.append({'split_seed': split_seed, 'train_search_seed': train_seed, 'archive_candidate_order': index, 'signature': candidate['signature'], 'archive_origin_split_seed': archived_item['historical_split_seed'], 'archive_origin_validation_rank': archived_item['historical_validation_rank'], 'historical_outer_val_robust_accuracy': archived_item['historical_outer_val_robust_accuracy'], 'new_inner_cv_robust_accuracy_mean': candidate['cv_robust_accuracy_mean'], 'new_inner_cv_robust_macro_f1_mean': candidate['cv_robust_macro_f1_mean'], 'config_json': module.json.dumps(candidate['config'], sort_keys=True, ensure_ascii=False), 'historical_test_metric_used': False})
            module.print(f"    Archived config {index:02d}/{module.ARCHIVED_NSGA_CONFIGS_PER_SPLIT}: new CV accuracy={candidate['cv_robust_accuracy_mean']:.6f}")
        module.pd.DataFrame(audit_rows).to_csv(seed_dir / 'archived_parameter_refinement_audit.csv', index=False, encoding='utf-8-sig')
        candidates = sorted(candidates, key=module.engine.cv_score_key)
        return (candidates, candidates, len(candidates))
    module.run_archived_parameter_refinement = run_archived_parameter_refinement
    module.stage13e.run_warm_started_nsga_search = module.run_archived_parameter_refinement
    module._builtin_print = module.print

    def fast_stage_print(*values: module.Any, **kwargs: module.Any) -> None:
        adjusted = tuple((value.replace('8 warm seeds + 24 new offspring', '20 archived NSGA-II configurations; accuracy Pareto Top-12') if isinstance(value, str) else value for value in values))
        module._builtin_print(*adjusted, **kwargs)
    module.fast_stage_print = fast_stage_print
    module.stage13f.print = module.fast_stage_print
    module.aligned_run_one_split = module.stage13f.run_one_split

    def run_one_split_fast(complete: module.Dict[str, module.Any], groups: module.np.ndarray, split_seed: int, train_seed: int, device: module.torch.device) -> None:
        module.aligned_run_one_split(complete, groups, split_seed, train_seed, device)
        seed_dir = module.OUTPUT_ROOT / f'split_{split_seed}_train_{train_seed}'
        effort_path = seed_dir / 'search_effort.csv'
        if effort_path.exists():
            effort = module.pd.read_csv(effort_path)
            mask = effort['method'].astype(str).str.contains('NSGA', case=False, na=False)
            effort.loc[mask, 'method'] = 'Archived NSGA-II parameter refinement'
            effort.loc[mask, 'optimizer_attempts'] = 0
            effort.to_csv(effort_path, index=False, encoding='utf-8-sig')
    module.run_one_split_fast = run_one_split_fast
    module.stage13f.run_one_split = module.run_one_split_fast

    def sha256_file(path: module.Path) -> str:
        digest = module.hashlib.sha256()
        with path.open('rb') as handle:
            for chunk in iter(lambda : handle.read(1024 * 1024), b''):
                digest.update(chunk)
        return digest.hexdigest()
    module.sha256_file = sha256_file

    def save_json(path: module.Path, payload: module.Any) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(path.suffix + '.tmp')
        with temporary.open('w', encoding='utf-8') as handle:
            module.json.dump(payload, handle, ensure_ascii=False, indent=2)
        temporary.replace(path)
    module.save_json = save_json

    def validate_or_create_contract() -> None:
        required = [module.ACCURACY_ALIGNED_13H_SCRIPT, module.HISTORICAL_ARCHIVE_ZIP]
        missing = [str(path) for path in required if not path.exists()]
        if missing:
            raise FileNotFoundError('Missing required file:\n' + '\n'.join(missing))
        module.OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
        path = module.OUTPUT_ROOT / 'prospective_protocol_contract.json'
        payload = {'experiment': '13H-fast archived parameter refinement', 'status': 'frozen_before_any_13H_fast_outer_test_evaluation', 'runs': [{'split_seed': split_seed, 'train_search_seed': train_seed} for (split_seed, train_seed) in module.RUNS], 'historical_archive_role': 'development_validation_configs_only', 'historical_test_metrics_used': False, 'historical_archive_selection': 'round_robin_historical_splits_by_validation_robust_accuracy', 'archived_nsga_configs_per_new_split': module.ARCHIVED_NSGA_CONFIGS_PER_SPLIT, 'fully_trained_validation_top_k': module.ARCHIVED_NSGA_VALIDATION_TOP_K, 'primary_endpoint': 'mean_robust_accuracy', 'minimum_validation_accuracy_gain': module.FINAL_MIN_VALIDATION_ACCURACY_GAIN, 'target_test_mean_accuracy_gain_evaluation_only': module.TARGET_TEST_MEAN_ACCURACY_GAIN_VS_BO, 'old_model_weights_reused': False, 'outer_test_used_for_selection': False, 'all_five_results_must_be_retained': True, 'source_hashes': {'13H_accuracy_aligned_engine': module.sha256_file(module.ACCURACY_ALIGNED_13H_SCRIPT), '13G_validation_archive_zip': module.sha256_file(module.HISTORICAL_ARCHIVE_ZIP)}}
        if path.exists():
            with path.open('r', encoding='utf-8') as handle:
                existing = module.json.load(handle)
            if existing != payload:
                raise RuntimeError('The frozen 13H-fast protocol changed. Use formal_v2 rather than mixing incompatible results.')
        else:
            module.save_json(path, payload)
    module.validate_or_create_contract = validate_or_create_contract
    module.aligned_write_gate = module.stage13f.write_gate

    def write_fast_gate(composite: module.pd.DataFrame, scores: module.pd.DataFrame, condition_summary: module.pd.DataFrame, archive: module.pd.DataFrame) -> None:
        module.aligned_write_gate(composite, scores, condition_summary, archive)
        path = module.OUTPUT_ROOT / 'confirmation_result_gate.csv'
        if not path.exists():
            return
        frame = module.pd.read_csv(path)
        frame['candidate_source'] = '13G_validation_archive_only'
        frame['archived_nsga_configs_per_split'] = module.ARCHIVED_NSGA_CONFIGS_PER_SPLIT
        frame['fully_trained_validation_top_k'] = module.ARCHIVED_NSGA_VALIDATION_TOP_K
        frame['protocol_label'] = 'archived_parameter_refinement_0_002'
        frame.to_csv(path, index=False, encoding='utf-8-sig')
    module.write_fast_gate = write_fast_gate
    module.stage13f.write_gate = module.write_fast_gate

    def package_results() -> None:
        module.stage13f.package_results()
        send_dir = module.OUTPUT_ROOT / 'send_to_chat'
        if not send_dir.exists():
            return
        historical_audit = module.stage13f.collect_seed_files('archived_parameter_refinement_audit.csv')
        if not historical_audit.empty:
            historical_audit.to_csv(send_dir / '14_archived_parameter_refinement_audit.csv', index=False, encoding='utf-8-sig')
        (send_dir / '13_readme.txt').write_text('13H-fast reuses only 13G validation-selected NSGA-II configurations.\nNo old checkpoint, old test metric, model, loss or dataset is reused.\nEach new split re-evaluates 20 archived configurations by new inner CV.\nThe fixed accuracy/F1 Pareto Top-12 is fully trained on new outer-train.\nReplacement requires >=0.002 validation robust-accuracy gain plus inner-CV accuracy/F1 non-inferiority.\nThe >=0.002 mean outer-test accuracy target is evaluation-only.\nAll five new-split results must be retained whether the gate passes.\n', encoding='utf-8')
        zip_path = module.OUTPUT_ROOT / 'send_to_chat.zip'
        with module.zipfile.ZipFile(zip_path, 'w', compression=module.zipfile.ZIP_DEFLATED) as archive_zip:
            for path in sorted(send_dir.iterdir()):
                if path.is_file():
                    archive_zip.write(path, arcname=path.name)
    module.package_results = package_results

    def main() -> None:
        module.optuna.logging.set_verbosity(module.optuna.logging.INFO)
        module.validate_or_create_contract()
        complete = module.repeated.load_stored_complete_dataset()
        groups = module.repeated.exact_feature_groups(complete['x_stored'])
        device = module.torch.device('cuda' if module.torch.cuda.is_available() else 'cpu')
        module.print(f'Device: {device}')
        module.print(f'Output: {module.OUTPUT_ROOT}')
        module.print('Protocol: five new grouped 8:1:1 splits')
        module.print('Reuse: 13G validation configurations only; no old weights/tests')
        module.print('Per split: 20 archived configs; accuracy Pareto Top-12')
        module.print('Validation and test-mean accuracy-gain criterion: 0.002')
        for (split_seed, train_seed) in module.RUNS:
            module.print(f'\n========== split_seed={split_seed}, train_search_seed={train_seed} ==========')
            module.stage13f.run_one_split(complete, groups, split_seed, train_seed, device)
            module.stage13f.refresh_outputs()
        module.stage13f.refresh_outputs()
        module.package_results()
        module.print('\n13H-fast archived-parameter confirmation completed.')
        module.print('Gate:', module.OUTPUT_ROOT / 'confirmation_result_gate.csv')
        module.print('Send zip:', module.OUTPUT_ROOT / 'send_to_chat.zip')
    module.main = main
    return module

def build_baseline_experiment():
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
    import os
    module.os = os
    import platform
    module.platform = platform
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
    from typing import Any, Callable, Dict, Iterable, List, Mapping, Sequence, Tuple
    module.Any = Any
    module.Callable = Callable
    module.Dict = Dict
    module.Iterable = Iterable
    module.List = List
    module.Mapping = Mapping
    module.Sequence = Sequence
    module.Tuple = Tuple
    import joblib
    module.joblib = joblib
    import numpy as np
    module.np = np
    import pandas as pd
    module.pd = pd
    import scipy
    module.scipy = scipy
    import sklearn
    module.sklearn = sklearn
    import torch
    module.torch = torch
    import torch.nn as nn
    module.nn = nn
    from scipy.stats import t as student_t
    module.student_t = student_t
    from scipy.stats import ttest_rel
    module.ttest_rel = ttest_rel
    from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
    module.HistGradientBoostingClassifier = HistGradientBoostingClassifier
    module.RandomForestClassifier = RandomForestClassifier
    from sklearn.metrics import classification_report, confusion_matrix, f1_score
    module.classification_report = classification_report
    module.confusion_matrix = confusion_matrix
    module.f1_score = f1_score
    module.SCRIPT_DIR = module.Path(module.__file__).resolve().parent
    module.ENGINE_SCRIPT = module.SCRIPT_DIR / 'models.py'
    module.ALL_BASELINES_SCRIPT = module.SCRIPT_DIR / 'models.py'
    module.FAST_13H_SCRIPT = module.SCRIPT_DIR / 'experiments.py'
    module.FAST_13H_ROOT = module.SCRIPT_DIR / 'results_archived_parameter_refinement_13H_fast' / 'formal_v1'
    module.OUTPUT_ROOT = module.SCRIPT_DIR / 'results_final_same_split_baselines_14' / 'formal_v1'
    module.RUNS: module.List[module.Tuple[int, int]] = [(3636, 392), (3737, 402), (3838, 412), (3939, 422), (4040, 432)]
    module.LABEL_NAMES = ['E2', 'E3', 'E4', 'E5', 'E6', 'E7', 'E8', 'E9']
    module.NUM_CLASSES = len(module.LABEL_NAMES)
    module.ARCHIVED_MODELS = ['Basic_CNN', 'Tuned_CNN', 'BO_CNN', 'NSGAII_BO_CNN', 'NestedCV_KNN']
    module.NEW_BASELINE_MODELS = ['Tuned_SVM', 'DNN', 'Random_Forest', 'Hist_Gradient_Boosting']
    module.MODEL_ORDER = ['Basic_CNN', 'DNN', 'Tuned_SVM', 'NestedCV_KNN', 'Random_Forest', 'Hist_Gradient_Boosting', 'Tuned_CNN', 'BO_CNN', 'NSGAII_BO_CNN']
    module.PAPER_NAMES = {'Basic_CNN': 'Basic CNN', 'DNN': 'DNN', 'Tuned_SVM': 'SVM', 'NestedCV_KNN': 'KNN', 'Random_Forest': 'Random Forest', 'Hist_Gradient_Boosting': 'HistGradientBoosting', 'Tuned_CNN': 'Tuned-CNN', 'BO_CNN': 'BO-CNN', 'NSGAII_BO_CNN': 'NSGAII-BO-CNN'}
    module.METRIC_NAMES = ['accuracy', 'macro_precision', 'macro_recall', 'macro_f1', 'macro_auc_ovr', 'micro_auc_ovr', 'loss']
    module.CONDITION_ORDER = ['Clean', 'GaussianNoise_1pct', 'GaussianNoise_3pct', 'GaussianNoise_5pct', 'SensorBias_1pct', 'SensorBias_3pct', 'SensorBias_5pct', 'OneSensorMissing_mean', 'OneSensorMissing_worst']
    module.COMPOSITE_CONDITIONS = ['GaussianNoise_1pct', 'GaussianNoise_3pct', 'GaussianNoise_5pct', 'SensorBias_1pct', 'SensorBias_3pct', 'SensorBias_5pct', 'OneSensorMissing_mean']
    module.RF_CONFIGS: module.List[module.Dict[str, module.Any]] = [{'n_estimators': n_estimators, 'max_depth': max_depth, 'min_samples_leaf': min_samples_leaf, 'max_features': max_features, 'class_weight': None} for n_estimators in (300, 600) for max_depth in (None, 12, 24) for min_samples_leaf in (1, 2) for max_features in ('sqrt', 0.75)]
    module.HGB_CONFIGS: module.List[module.Dict[str, module.Any]] = [{'learning_rate': learning_rate, 'max_iter': max_iter, 'max_leaf_nodes': max_leaf_nodes, 'l2_regularization': l2_regularization, 'early_stopping': False} for learning_rate in (0.03, 0.06, 0.1) for max_iter in (200, 400) for max_leaf_nodes in (15, 31) for l2_regularization in (0.0, 0.01)]
    module.LATENCY_WARMUP = 30
    module.LATENCY_REPETITIONS = 300
    module.AUC_NUMERIC_TOLERANCE = 1e-12
    module.engine = _models.build_multiscale_cnn()
    module.all_models = _models.build_neural_models()
    module.repeated = module.engine.repeated
    module.robustness = module.engine.robustness
    module.classical = module.all_models.classical
    module.four_stage = module.engine.four_stage

    def json_default(value: module.Any) -> module.Any:
        if isinstance(value, module.Path):
            return str(value)
        if isinstance(value, (module.np.integer,)):
            return int(value)
        if isinstance(value, (module.np.floating,)):
            return float(value)
        if isinstance(value, module.np.ndarray):
            return value.tolist()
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

    def sha256_file(path: module.Path) -> str:
        digest = module.hashlib.sha256()
        with path.open('rb') as handle:
            for chunk in iter(lambda : handle.read(1024 * 1024), b''):
                digest.update(chunk)
        return digest.hexdigest()
    module.sha256_file = sha256_file

    def config_signature(model_name: str, config: module.Mapping[str, module.Any]) -> str:
        serialized = module.json.dumps({'model': model_name, 'config': dict(config)}, sort_keys=True, separators=(',', ':'), default=module.json_default)
        return module.hashlib.sha256(serialized.encode('utf-8')).hexdigest()[:16]
    module.config_signature = config_signature

    def write_csv(frame: module.pd.DataFrame, path: module.Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        frame.to_csv(path, index=False, encoding='utf-8-sig')
    module.write_csv = write_csv

    def ensure_same_json(path: module.Path, payload: module.Any, error_label: str) -> None:
        if path.exists():
            old = module.load_json(path)
            if old != payload:
                raise RuntimeError(f'{error_label} changed at {path}. Use a new output folder instead of mixing incompatible experiments.')
        else:
            module.save_json(path, payload)
    module.ensure_same_json = ensure_same_json

    def seed_everything(seed: int) -> None:
        module.all_models.seed_everything(seed)
    module.seed_everything = seed_everything

    def flatten(x: module.np.ndarray) -> module.np.ndarray:
        return module.np.asarray(x, dtype=module.np.float32).reshape(len(x), -1)
    module.flatten = flatten

    def validate_or_create_contract() -> None:
        required = [module.ENGINE_SCRIPT, module.ALL_BASELINES_SCRIPT, module.FAST_13H_SCRIPT, module.FAST_13H_ROOT / 'all_confirmation_test_metrics.csv', module.FAST_13H_ROOT / 'per_split_composite.csv', module.FAST_13H_ROOT / 'confirmation_result_gate.csv']
        for (split_seed, train_seed) in module.RUNS:
            historical = module.FAST_13H_ROOT / f'split_{split_seed}_train_{train_seed}'
            required.extend([historical / 'archive_selection_lock.json', historical / 'archive_selection_locked_before_test.csv', historical / 'knn_selection_lock.json', historical / 'split_protocol' / 'split_indices.csv'])
        missing = [str(path) for path in required if not path.exists()]
        if missing:
            raise FileNotFoundError('Complete 13H-fast first. Missing required files:\n' + '\n'.join(missing))
        module.OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
        payload = {'experiment': '14 final same-split baseline and metric audit', 'runs': [{'split_seed': split_seed, 'train_search_seed': train_seed} for (split_seed, train_seed) in module.RUNS], 'archived_results_role': 'reuse locked 13H-fast CNN/KNN selections and outer-test metrics', 'new_baselines': module.NEW_BASELINE_MODELS, 'models_in_final_comparison': module.MODEL_ORDER, 'svm_validation_candidates': len(module.classical.SVM_CONFIGS), 'dnn_validation_candidates': len(module.all_models.NEURAL_CONFIGS['DNN']), 'random_forest_validation_candidates': len(module.RF_CONFIGS), 'hist_gradient_boosting_validation_candidates': len(module.HGB_CONFIGS), 'selection_rule': 'highest outer-validation accuracy, then macro-F1, then lower recorded complexity, then deterministic configuration signature', 'outer_test_selection_role': 'none', 'all_five_runs_retained': True, 'split_protocol': 'same grouped 8:1:1 split and training-only scaling as 13H-fast; roles verified row-for-row before training', 'robustness_protocol': {'noise': '1%, 3%, 5% of training-feature SD; 10 repetitions', 'bias': '1%, 3%, 5% of training-feature SD; 10 repetitions', 'missing': 'each feature missing in turn and reconstructed by a training-only ExtraTrees regressor'}, 'primary_endpoint': 'equal-weight mean accuracy across the three noise conditions, three bias conditions, and mean one-sensor-missing condition', 'confidence_interval': 'two-sided Student-t 95%, df=4', 'latency_protocol': {'device': 'CPU for every model', 'batch_size': 1, 'warmup': module.LATENCY_WARMUP, 'repetitions': module.LATENCY_REPETITIONS}, 'source_sha256': {'engine_13B': module.sha256_file(module.ENGINE_SCRIPT), 'all_baselines_04': module.sha256_file(module.ALL_BASELINES_SCRIPT), 'fast_13H_script': module.sha256_file(module.FAST_13H_SCRIPT), 'fast_13H_metrics': module.sha256_file(module.FAST_13H_ROOT / 'all_confirmation_test_metrics.csv')}, 'rf_configs': module.RF_CONFIGS, 'hgb_configs': module.HGB_CONFIGS}
        module.ensure_same_json(module.OUTPUT_ROOT / 'experiment_contract.json', payload, 'Experiment contract')
    module.validate_or_create_contract = validate_or_create_contract

    def verify_split_identity(new_seed_dir: module.Path, historical_seed_dir: module.Path) -> module.Dict[str, module.Any]:
        new_path = new_seed_dir / 'split_protocol' / 'split_indices.csv'
        old_path = historical_seed_dir / 'split_protocol' / 'split_indices.csv'
        new = module.pd.read_csv(new_path).sort_values('global_index').reset_index(drop=True)
        old = module.pd.read_csv(old_path).sort_values('global_index').reset_index(drop=True)
        required = ['global_index', 'source_sample_id', 'label_id', 'role']
        for column in required:
            if column not in new.columns or column not in old.columns:
                raise RuntimeError(f'Missing split identity column: {column}')
        if len(new) != len(old):
            raise RuntimeError('New and 13H-fast split files have different lengths')
        comparisons = {column: bool(module.np.array_equal(new[column].to_numpy(), old[column].to_numpy())) for column in required}
        passed = bool(all(comparisons.values()))
        audit = {'historical_split_file': str(old_path), 'new_split_file': str(new_path), 'historical_sha256': module.sha256_file(old_path), 'new_sha256': module.sha256_file(new_path), 'rows': int(len(new)), 'column_identity': comparisons, 'identity_passed': passed}
        module.save_json(new_seed_dir / 'same_split_identity_audit.json', audit)
        if not passed:
            raise RuntimeError('The recreated split does not match 13H-fast. No baseline test evaluation is allowed.')
        return audit
    module.verify_split_identity = verify_split_identity

    def make_tree_estimator(model_name: str, config: module.Mapping[str, module.Any], train_seed: int):
        if model_name == 'Random_Forest':
            return module.RandomForestClassifier(n_estimators=int(config['n_estimators']), max_depth=None if config['max_depth'] is None else int(config['max_depth']), min_samples_leaf=int(config['min_samples_leaf']), max_features=config['max_features'], class_weight=config['class_weight'], random_state=train_seed, n_jobs=-1)
        if model_name == 'Hist_Gradient_Boosting':
            return module.HistGradientBoostingClassifier(learning_rate=float(config['learning_rate']), max_iter=int(config['max_iter']), max_leaf_nodes=int(config['max_leaf_nodes']), l2_regularization=float(config['l2_regularization']), early_stopping=bool(config['early_stopping']), random_state=train_seed)
        raise ValueError(f'Unknown tree model: {model_name}')
    module.make_tree_estimator = make_tree_estimator

    def estimator_complexity(model_name: str, estimator: module.Any, n_train: int) -> module.Tuple[int, str]:
        if model_name == 'Random_Forest':
            value = int(sum((tree.tree_.node_count for tree in estimator.estimators_)))
            return (value, 'total decision-tree nodes')
        if model_name == 'Hist_Gradient_Boosting':
            value = 0
            for iteration in getattr(estimator, '_predictors', []):
                for predictor in iteration:
                    nodes = getattr(predictor, 'nodes', None)
                    if nodes is not None:
                        value += int(len(nodes))
            if value <= 0:
                value = int(n_train)
                return (value, 'fallback training-sample count')
            return (value, 'total fitted histogram-tree nodes')
        if model_name == 'Tuned_SVM':
            return (int(module.np.sum(estimator.n_support_)), 'number of support vectors')
        if model_name == 'NestedCV_KNN':
            return (int(n_train), 'stored training samples')
        raise ValueError(f'No complexity rule for {model_name}')
    module.estimator_complexity = estimator_complexity

    def fit_tree_candidate(model_name: str, config: module.Mapping[str, module.Any], arrays: module.Mapping[str, module.np.ndarray], train_seed: int, cache_dir: module.Path) -> module.Dict[str, module.Any]:
        signature = module.config_signature(model_name, config)
        result_path = cache_dir / signature / 'result.json'
        if result_path.exists():
            return module.load_json(result_path)
        result_path.parent.mkdir(parents=True, exist_ok=True)
        estimator = module.make_tree_estimator(model_name, config, train_seed)
        started = module.time.perf_counter()
        estimator.fit(module.flatten(arrays['train_x']), arrays['train_y'])
        fit_seconds = module.time.perf_counter() - started
        prediction = estimator.predict(module.flatten(arrays['val_x']))
        (complexity_value, complexity_definition) = module.estimator_complexity(model_name, estimator, len(arrays['train_y']))
        payload = {'model': model_name, 'signature': signature, 'config': dict(config), 'train_search_seed': train_seed, 'val_accuracy': float(module.np.mean(prediction == arrays['val_y'])), 'val_macro_f1': float(module.f1_score(arrays['val_y'], prediction, average='macro', zero_division=0)), 'complexity_value': complexity_value, 'complexity_definition': complexity_definition, 'fit_seconds': float(fit_seconds)}
        module.save_json(result_path, payload)
        return payload
    module.fit_tree_candidate = fit_tree_candidate

    def candidate_sort_key(candidate: module.Mapping[str, module.Any]) -> module.Tuple[float, float, int, str]:
        return (-float(candidate['val_accuracy']), -float(candidate['val_macro_f1']), int(candidate['complexity_value']), str(candidate['signature']))
    module.candidate_sort_key = candidate_sort_key

    def search_tree_model(model_name: str, configs: module.Sequence[module.Mapping[str, module.Any]], arrays: module.Mapping[str, module.np.ndarray], train_seed: int, seed_dir: module.Path) -> module.Tuple[module.List[module.Dict[str, module.Any]], module.Dict[str, module.Any]]:
        search_dir = seed_dir / 'search' / model_name
        cache_dir = search_dir / 'candidate_cache'
        candidates: module.List[module.Dict[str, module.Any]] = []
        for (index, config) in enumerate(configs, start=1):
            result = module.fit_tree_candidate(model_name, config, arrays, train_seed, cache_dir)
            candidates.append(result)
            module.print(f"  {model_name} {index:02d}/{len(configs)}: val ACC={result['val_accuracy']:.6f}, F1={result['val_macro_f1']:.6f}")
        rows: module.List[module.Dict[str, module.Any]] = []
        for candidate in candidates:
            row = {'model': model_name, 'signature': candidate['signature'], 'val_accuracy': candidate['val_accuracy'], 'val_macro_f1': candidate['val_macro_f1'], 'complexity_value': candidate['complexity_value'], 'complexity_definition': candidate['complexity_definition'], 'fit_seconds': candidate['fit_seconds']}
            row.update({f'param_{key}': value for (key, value) in candidate['config'].items()})
            rows.append(row)
        module.write_csv(module.pd.DataFrame(rows), search_dir / 'all_candidates.csv')
        selected = dict(sorted(candidates, key=module.candidate_sort_key)[0])
        module.save_json(search_dir / 'selected_on_validation.json', selected)
        return (candidates, selected)
    module.search_tree_model = search_tree_model

    def selection_lock_payload(model_name: str, selected: module.Mapping[str, module.Any], search_budget: int) -> module.Dict[str, module.Any]:
        complexity_value = selected.get('complexity_value', selected.get('parameter_count'))
        complexity_definition = selected.get('complexity_definition', 'trainable parameters' if 'parameter_count' in selected else 'not recorded')
        return {'model': model_name, 'signature': selected['signature'], 'config': selected['config'], 'search_budget': int(search_budget), 'validation_accuracy': float(selected['val_accuracy']), 'validation_macro_f1': float(selected['val_macro_f1']), 'complexity_value': None if complexity_value is None else int(complexity_value), 'complexity_definition': complexity_definition, 'selection_rule': 'validation accuracy, validation Macro-F1, lower complexity, deterministic signature', 'outer_test_used_for_selection': False}
    module.selection_lock_payload = selection_lock_payload

    def lock_new_selections(arrays: module.Mapping[str, module.np.ndarray], train_seed: int, device: module.torch.device, seed_dir: module.Path) -> module.Tuple[module.Dict[str, module.Dict[str, module.Any]], module.pd.DataFrame]:
        selected_by_model: module.Dict[str, module.Dict[str, module.Any]] = {}
        effort_rows: module.List[module.Dict[str, module.Any]] = []
        module.print('  [selection 1/4] SVM: 48 fixed validation candidates')
        (svm_candidates, svm_selected) = module.classical.search_model('Tuned_SVM', module.classical.SVM_CONFIGS, arrays, train_seed, seed_dir)
        selected_by_model['Tuned_SVM'] = svm_selected
        effort_rows.append({'model': 'Tuned_SVM', 'candidate_count': len(svm_candidates), 'total_candidate_fit_seconds': float(sum((float(row['fit_seconds']) for row in svm_candidates)))})
        module.print('  [selection 2/4] DNN: 12 fixed validation candidates')
        (dnn_candidates, dnn_selected) = module.all_models.search_neural_model('DNN', arrays, train_seed, device, seed_dir)
        selected_by_model['DNN'] = dnn_selected
        effort_rows.append({'model': 'DNN', 'candidate_count': len(dnn_candidates), 'total_candidate_fit_seconds': float(sum((float(row['training_seconds']) for row in dnn_candidates)))})
        module.print(f'  [selection 3/4] Random Forest: {len(module.RF_CONFIGS)} fixed candidates')
        (rf_candidates, rf_selected) = module.search_tree_model('Random_Forest', module.RF_CONFIGS, arrays, train_seed, seed_dir)
        selected_by_model['Random_Forest'] = rf_selected
        effort_rows.append({'model': 'Random_Forest', 'candidate_count': len(rf_candidates), 'total_candidate_fit_seconds': float(sum((float(row['fit_seconds']) for row in rf_candidates)))})
        module.print(f'  [selection 4/4] HistGradientBoosting: {len(module.HGB_CONFIGS)} fixed candidates')
        (hgb_candidates, hgb_selected) = module.search_tree_model('Hist_Gradient_Boosting', module.HGB_CONFIGS, arrays, train_seed, seed_dir)
        selected_by_model['Hist_Gradient_Boosting'] = hgb_selected
        effort_rows.append({'model': 'Hist_Gradient_Boosting', 'candidate_count': len(hgb_candidates), 'total_candidate_fit_seconds': float(sum((float(row['fit_seconds']) for row in hgb_candidates)))})
        budget_lookup = {'Tuned_SVM': len(module.classical.SVM_CONFIGS), 'DNN': len(module.all_models.NEURAL_CONFIGS['DNN']), 'Random_Forest': len(module.RF_CONFIGS), 'Hist_Gradient_Boosting': len(module.HGB_CONFIGS)}
        lock_dir = seed_dir / 'pretest_selection_locks'
        lock_dir.mkdir(parents=True, exist_ok=True)
        lock_hashes: module.Dict[str, str] = {}
        for model_name in module.NEW_BASELINE_MODELS:
            lock_path = lock_dir / f'{model_name}.json'
            payload = module.selection_lock_payload(model_name, selected_by_model[model_name], budget_lookup[model_name])
            module.ensure_same_json(lock_path, payload, f'{model_name} pre-test lock')
            lock_hashes[model_name] = module.sha256_file(lock_path)
        combined_payload = {'models': module.NEW_BASELINE_MODELS, 'lock_sha256': lock_hashes, 'all_locks_written_before_new_outer_test_evaluation': True, 'outer_test_used_for_selection': False}
        module.ensure_same_json(seed_dir / 'combined_new_baseline_pretest_lock.json', combined_payload, 'Combined baseline pre-test lock')
        effort = module.pd.DataFrame(effort_rows)
        effort['selected_signature'] = effort['model'].map({name: selected_by_model[name]['signature'] for name in module.NEW_BASELINE_MODELS})
        effort['selected_validation_accuracy'] = effort['model'].map({name: selected_by_model[name]['val_accuracy'] for name in module.NEW_BASELINE_MODELS})
        effort['selected_validation_macro_f1'] = effort['model'].map({name: selected_by_model[name]['val_macro_f1'] for name in module.NEW_BASELINE_MODELS})
        module.write_csv(effort, seed_dir / 'search_effort_new_baselines.csv')
        return (selected_by_model, effort)
    module.lock_new_selections = lock_new_selections

    def align_probabilities(estimator: module.Any, probabilities: module.np.ndarray) -> module.np.ndarray:
        return module.classical.align_probabilities(estimator, probabilities)
    module.align_probabilities = align_probabilities

    def calculate_metrics(y_true: module.np.ndarray, y_pred: module.np.ndarray, probabilities: module.np.ndarray) -> module.Dict[str, float]:
        metrics = module.classical.calculate_metrics(y_true, y_pred, probabilities)
        for name in ('macro_auc_ovr', 'micro_auc_ovr'):
            value = float(metrics[name])
            if module.np.isfinite(value):
                if value < -module.AUC_NUMERIC_TOLERANCE or value > 1.0 + module.AUC_NUMERIC_TOLERANCE:
                    raise RuntimeError(f'Materially invalid {name}: {value!r}; expected [0, 1]')
                metrics[name] = float(module.np.clip(value, 0.0, 1.0))
        return metrics
    module.calculate_metrics = calculate_metrics

    def fit_or_load_sklearn_locked_model(model_name: str, selected: module.Mapping[str, module.Any], arrays: module.Mapping[str, module.np.ndarray], train_seed: int, seed_dir: module.Path) -> module.Tuple[module.Any, module.Path, float]:
        model_dir = seed_dir / 'locked_models' / model_name
        model_path = model_dir / 'model.joblib'
        info_path = model_dir / 'fit_info.json'
        if model_path.exists() and info_path.exists():
            info = module.load_json(info_path)
            return (module.joblib.load(model_path), model_path, float(info['fit_seconds']))
        model_dir.mkdir(parents=True, exist_ok=True)
        if model_name == 'Tuned_SVM':
            estimator = module.classical.make_estimator('Tuned_SVM', selected['config'], train_seed, probability=True)
        else:
            estimator = module.make_tree_estimator(model_name, selected['config'], train_seed)
        started = module.time.perf_counter()
        estimator.fit(module.flatten(arrays['train_x']), arrays['train_y'])
        fit_seconds = module.time.perf_counter() - started
        module.joblib.dump(estimator, model_path)
        module.save_json(info_path, {'model': model_name, 'signature': selected['signature'], 'config': selected['config'], 'fit_seconds': fit_seconds, 'outer_test_used_for_fitting': False})
        return (estimator, model_path, float(fit_seconds))
    module.fit_or_load_sklearn_locked_model = fit_or_load_sklearn_locked_model

    def load_dnn_locked_model(selected: module.Mapping[str, module.Any], device: module.torch.device) -> module.nn.Module:
        checkpoint_path = module.Path(selected['checkpoint_path'])
        checkpoint = module.torch.load(checkpoint_path, map_location=device, weights_only=True)
        model = module.all_models.build_classifier('DNN', selected['config']).to(device)
        model.load_state_dict(checkpoint['state_dict'])
        model.eval()
        return model
    module.load_dnn_locked_model = load_dnn_locked_model

    def predict_dnn(model: module.nn.Module, config: module.Mapping[str, module.Any], x: module.np.ndarray, y: module.np.ndarray, train_seed: int, device: module.torch.device) -> module.Dict[str, module.Any]:
        loader = module.all_models.make_loader(x, y, int(config['batch_size']), False, train_seed)
        prediction = module.all_models.predict_neural('DNN', model, loader, device)
        return {**module.all_models.full_metrics(prediction['y_true'], prediction['y_pred'], prediction['probabilities']), 'y_true': prediction['y_true'], 'y_pred': prediction['y_pred'], 'probabilities': prediction['probabilities']}
    module.predict_dnn = predict_dnn

    def predict_sklearn(estimator: module.Any, x: module.np.ndarray, y: module.np.ndarray) -> module.Dict[str, module.Any]:
        flat_x = module.flatten(x)
        y_pred = estimator.predict(flat_x)
        probabilities = module.align_probabilities(estimator, estimator.predict_proba(flat_x))
        return {**module.calculate_metrics(y, y_pred, probabilities), 'y_true': module.np.asarray(y, dtype=module.np.int64), 'y_pred': module.np.asarray(y_pred, dtype=module.np.int64), 'probabilities': module.np.asarray(probabilities, dtype=module.np.float64)}
    module.predict_sklearn = predict_sklearn

    def clean_prediction_frame(model_name: str, result: module.Mapping[str, module.Any], split_seed: int, train_seed: int, test_indices: module.np.ndarray, complete: module.Mapping[str, module.Any]) -> module.pd.DataFrame:
        y_true = module.np.asarray(result['y_true'], dtype=module.np.int64)
        y_pred = module.np.asarray(result['y_pred'], dtype=module.np.int64)
        probabilities = module.np.asarray(result['probabilities'], dtype=module.np.float64)
        if len(y_true) != len(test_indices):
            raise RuntimeError(f'Prediction length mismatch for {model_name}')
        frame = module.pd.DataFrame({'split_seed': split_seed, 'train_search_seed': train_seed, 'model': model_name, 'global_index': test_indices, 'source_sample_id': complete['sample_ids'][test_indices], 'y_true': y_true, 'y_pred': y_pred, 'true_label': [module.LABEL_NAMES[int(value)] for value in y_true], 'predicted_label': [module.LABEL_NAMES[int(value)] for value in y_pred]})
        for (class_index, label) in enumerate(module.LABEL_NAMES):
            frame[f'p_{label}'] = probabilities[:, class_index]
        probability_sum = probabilities.sum(axis=1)
        if not module.np.allclose(probability_sum, 1.0, atol=1e-06):
            raise RuntimeError(f'Probability rows do not sum to one for {model_name}')
        return frame
    module.clean_prediction_frame = clean_prediction_frame

    def test_conditions(arrays: module.Mapping[str, module.np.ndarray], split_seed: int) -> module.List[module.Tuple[str, float, int, int, module.np.ndarray]]:
        ordinary = [item for item in module.robustness.generate_conditions(arrays, split_seed) if item[0] != 'OneSensorMissing']
        (_, learned_test) = module.engine.soup.learned_missing_arrays(arrays, split_seed)
        learned = [('OneSensorMissing', float('nan'), feature_index + 1, feature_index, x) for (feature_index, x) in learned_test]
        conditions = ordinary + learned
        if len(conditions) != 71:
            raise RuntimeError(f'Expected 71 test realizations, found {len(conditions)}')
        return conditions
    module.test_conditions = test_conditions

    def evaluate_new_locked_model(model_name: str, selected: module.Mapping[str, module.Any], arrays: module.Mapping[str, module.np.ndarray], conditions: module.Sequence[module.Tuple[str, float, int, int, module.np.ndarray]], split_seed: int, train_seed: int, test_indices: module.np.ndarray, complete: module.Mapping[str, module.Any], device: module.torch.device, seed_dir: module.Path) -> module.Tuple[module.pd.DataFrame, module.pd.DataFrame, module.Dict[str, module.Any]]:
        output_dir = seed_dir / 'locked_models' / model_name
        metrics_path = output_dir / 'condition_metrics.csv'
        predictions_path = output_dir / 'clean_predictions.csv'
        info_path = output_dir / 'model_info.json'
        if metrics_path.exists() and predictions_path.exists() and info_path.exists():
            return (module.pd.read_csv(metrics_path), module.pd.read_csv(predictions_path), module.load_json(info_path))
        output_dir.mkdir(parents=True, exist_ok=True)
        if model_name == 'DNN':
            model = module.load_dnn_locked_model(selected, device)
            model_path = module.Path(selected['checkpoint_path'])
            selected_fit_seconds = float(selected['training_seconds'])

            def predictor(x: module.np.ndarray) -> module.Dict[str, module.Any]:
                return module.predict_dnn(model, selected['config'], x, arrays['test_y'], train_seed, device)
            complexity_value = int(selected['parameter_count'])
            complexity_definition = 'trainable parameters'
        else:
            (estimator, model_path, selected_fit_seconds) = module.fit_or_load_sklearn_locked_model(model_name, selected, arrays, train_seed, seed_dir)

            def predictor(x: module.np.ndarray) -> module.Dict[str, module.Any]:
                return module.predict_sklearn(estimator, x, arrays['test_y'])
            (complexity_value, complexity_definition) = module.estimator_complexity(model_name, estimator, len(arrays['train_y']))
        rows: module.List[module.Dict[str, module.Any]] = []
        clean_predictions: module.pd.DataFrame | None = None
        for (condition, level, repetition, feature_index, x) in conditions:
            result = predictor(x)
            rows.append({'split_seed': split_seed, 'train_search_seed': train_seed, 'model': model_name, 'condition': condition, 'level': level, 'repetition': repetition, 'missing_feature_index': feature_index, 'imputation_method': 'training_only_ExtraTrees' if condition == 'OneSensorMissing' else 'not_applicable', **{metric: float(result[metric]) for metric in module.METRIC_NAMES}})
            if condition == 'Clean':
                clean_predictions = module.clean_prediction_frame(model_name, result, split_seed, train_seed, test_indices, complete)
        if clean_predictions is None:
            raise RuntimeError(f'No clean prediction generated for {model_name}')
        metrics = module.pd.DataFrame(rows)
        module.write_csv(metrics, metrics_path)
        module.write_csv(clean_predictions, predictions_path)
        info = {'model': model_name, 'signature': selected['signature'], 'config': selected['config'], 'model_path': str(model_path), 'serialized_bytes': int(model_path.stat().st_size), 'complexity_value': complexity_value, 'complexity_definition': complexity_definition, 'selected_model_fit_seconds': selected_fit_seconds, 'outer_test_used_for_selection': False}
        module.save_json(info_path, info)
        if model_name == 'DNN':
            del model
        else:
            del estimator
        if module.torch.cuda.is_available():
            module.torch.cuda.empty_cache()
        return (metrics, clean_predictions, info)
    module.evaluate_new_locked_model = evaluate_new_locked_model

    def archived_stage_rows(historical_seed_dir: module.Path) -> module.pd.DataFrame:
        path = historical_seed_dir / 'archive_selection_locked_before_test.csv'
        frame = module.pd.read_csv(path)
        expected = ['Basic_CNN', 'Tuned_CNN', 'BO_CNN', 'NSGAII_BO_CNN']
        if frame['stage_model'].tolist() != expected:
            raise RuntimeError(f'Unexpected archive stage order in {path}')
        return frame
    module.archived_stage_rows = archived_stage_rows

    def archived_cnn_candidate(historical_seed_dir: module.Path, stage_row: module.Mapping[str, module.Any]) -> module.Dict[str, module.Any]:
        signature = str(stage_row['selected_signature'])
        result_path = historical_seed_dir / 'final_full_outer_train_cache' / signature / 'result.json'
        checkpoint_path = result_path.parent / 'best_model.pt'
        if not result_path.exists() or not checkpoint_path.exists():
            raise FileNotFoundError(f'Missing archived CNN result/checkpoint for signature {signature}')
        payload = module.load_json(result_path)
        payload['checkpoint_path'] = str(checkpoint_path)
        return payload
    module.archived_cnn_candidate = archived_cnn_candidate

    def predict_archived_cnn_clean(model_name: str, candidate: module.Mapping[str, module.Any], arrays: module.Mapping[str, module.np.ndarray], train_seed: int, device: module.torch.device) -> module.Tuple[module.Dict[str, module.Any], module.nn.Module]:
        model = module.engine.load_final_model(candidate, device)
        prediction = module.engine.evaluate_array(model, arrays['test_x'], arrays['test_y'], int(candidate['config']['batch_size']), train_seed, device)
        result = {'loss': float(prediction['loss']), **module.four_stage.full_metrics(prediction['y_true'], prediction['y_pred'], prediction['probabilities']), 'y_true': prediction['y_true'], 'y_pred': prediction['y_pred'], 'probabilities': prediction['probabilities']}
        return (result, model)
    module.predict_archived_cnn_clean = predict_archived_cnn_clean

    def compare_clean_to_archive(model_name: str, split_seed: int, train_seed: int, result: module.Mapping[str, module.Any], archived_metrics: module.pd.DataFrame) -> module.Dict[str, module.Any]:
        match = archived_metrics[(archived_metrics['split_seed'].astype(int) == int(split_seed)) & (archived_metrics['train_search_seed'].astype(int) == int(train_seed)) & (archived_metrics['model'] == model_name) & (archived_metrics['condition'] == 'Clean')]
        if len(match) != 1:
            raise RuntimeError(f'Expected one archived clean metric row for {model_name}, found {len(match)}')
        row = match.iloc[0]
        audit: module.Dict[str, module.Any] = {'split_seed': split_seed, 'train_search_seed': train_seed, 'model': model_name}
        passed = True
        for metric in module.METRIC_NAMES:
            recomputed = float(result[metric])
            archived = float(row[metric])
            difference = recomputed - archived
            audit[f'{metric}_recomputed'] = recomputed
            audit[f'{metric}_archived'] = archived
            audit[f'{metric}_absolute_difference'] = abs(difference)
            passed = passed and abs(difference) <= 2e-05
        audit['all_metrics_match'] = bool(passed)
        if not passed:
            raise RuntimeError(f'Clean metric recomputation does not match 13H-fast for {model_name}, split {split_seed}.')
        return audit
    module.compare_clean_to_archive = compare_clean_to_archive

    def archived_clean_predictions(arrays: module.Mapping[str, module.np.ndarray], split_seed: int, train_seed: int, test_indices: module.np.ndarray, complete: module.Mapping[str, module.Any], device: module.torch.device, seed_dir: module.Path, historical_seed_dir: module.Path, archived_metrics: module.pd.DataFrame) -> module.Tuple[module.pd.DataFrame, module.pd.DataFrame, module.Dict[str, module.Tuple[str, module.Any, module.Path, int, str]]]:
        predictions_path = seed_dir / 'archived_models_clean_predictions.csv'
        audit_path = seed_dir / 'archived_clean_metric_consistency.csv'
        info_path = seed_dir / 'archived_model_runtime_info.json'
        predictions: module.List[module.pd.DataFrame] = []
        audits: module.List[module.Dict[str, module.Any]] = []
        runtime_objects: module.Dict[str, module.Tuple[str, module.Any, module.Path, int, str]] = {}
        stage_rows = module.archived_stage_rows(historical_seed_dir)
        for (_, stage_row) in stage_rows.iterrows():
            model_name = str(stage_row['stage_model'])
            candidate = module.archived_cnn_candidate(historical_seed_dir, stage_row)
            (result, model) = module.predict_archived_cnn_clean(model_name, candidate, arrays, train_seed, device)
            predictions.append(module.clean_prediction_frame(model_name, result, split_seed, train_seed, test_indices, complete))
            audits.append(module.compare_clean_to_archive(model_name, split_seed, train_seed, result, archived_metrics))
            checkpoint_path = module.Path(candidate['checkpoint_path'])
            runtime_objects[model_name] = ('cnn', model, checkpoint_path, int(stage_row['selected_parameter_count']), 'trainable parameters')
        knn_path = historical_seed_dir / 'knn_nested_cv' / 'selected_model' / 'NestedCV_KNN' / 'model.joblib'
        if not knn_path.exists():
            raise FileNotFoundError(f'Missing archived KNN model: {knn_path}')
        knn = module.joblib.load(knn_path)
        knn_result = module.predict_sklearn(knn, arrays['test_x'], arrays['test_y'])
        predictions.append(module.clean_prediction_frame('NestedCV_KNN', knn_result, split_seed, train_seed, test_indices, complete))
        audits.append(module.compare_clean_to_archive('NestedCV_KNN', split_seed, train_seed, knn_result, archived_metrics))
        runtime_objects['NestedCV_KNN'] = ('sklearn', knn, knn_path, int(len(arrays['train_y'])), 'stored training samples')
        prediction_frame = module.pd.concat(predictions, ignore_index=True)
        audit_frame = module.pd.DataFrame(audits)
        module.write_csv(prediction_frame, predictions_path)
        module.write_csv(audit_frame, audit_path)
        module.save_json(info_path, {'models': list(runtime_objects), 'all_clean_metrics_match_archive': bool(audit_frame['all_metrics_match'].all())})
        return (prediction_frame, audit_frame, runtime_objects)
    module.archived_clean_predictions = archived_clean_predictions

    def latency_statistics(callable_: module.Callable[[], module.Any]) -> module.Dict[str, float]:
        for _ in range(module.LATENCY_WARMUP):
            callable_()
        timings_ms: module.List[float] = []
        for _ in range(module.LATENCY_REPETITIONS):
            started = module.time.perf_counter_ns()
            callable_()
            elapsed = module.time.perf_counter_ns() - started
            timings_ms.append(float(elapsed) / 1000000.0)
        values = module.np.asarray(timings_ms, dtype=float)
        return {'latency_mean_ms': float(module.np.mean(values)), 'latency_median_ms': float(module.np.median(values)), 'latency_p95_ms': float(module.np.percentile(values, 95)), 'latency_sd_ms': float(module.np.std(values, ddof=1))}
    module.latency_statistics = latency_statistics

    def benchmark_torch_model(kind: str, model: module.nn.Module, single_x: module.np.ndarray) -> module.Dict[str, float]:
        cpu = module.torch.device('cpu')
        model = model.to(cpu).eval()
        if kind == 'cnn':
            tensor = module.torch.from_numpy(module.np.transpose(single_x, (0, 2, 1)).astype(module.np.float32))
        elif kind == 'dnn':
            tensor = module.torch.from_numpy(module.flatten(single_x))
        else:
            raise ValueError(f'Unknown torch benchmark kind: {kind}')

        def invoke() -> None:
            with module.torch.inference_mode():
                _ = model(tensor)
        return module.latency_statistics(invoke)
    module.benchmark_torch_model = benchmark_torch_model

    def benchmark_sklearn_model(estimator: module.Any, single_x: module.np.ndarray) -> module.Dict[str, float]:
        sample = module.flatten(single_x)

        def invoke() -> None:
            _ = estimator.predict_proba(sample)
        return module.latency_statistics(invoke)
    module.benchmark_sklearn_model = benchmark_sklearn_model

    def new_model_runtime_objects(selected_by_model: module.Mapping[str, module.Mapping[str, module.Any]], arrays: module.Mapping[str, module.np.ndarray], train_seed: int, device: module.torch.device, seed_dir: module.Path) -> module.Dict[str, module.Tuple[str, module.Any, module.Path, int, str]]:
        result: module.Dict[str, module.Tuple[str, module.Any, module.Path, int, str]] = {}
        selected = selected_by_model['DNN']
        dnn = module.load_dnn_locked_model(selected, device)
        dnn_path = module.Path(selected['checkpoint_path'])
        result['DNN'] = ('dnn', dnn, dnn_path, int(selected['parameter_count']), 'trainable parameters')
        for model_name in ('Tuned_SVM', 'Random_Forest', 'Hist_Gradient_Boosting'):
            model_path = seed_dir / 'locked_models' / model_name / 'model.joblib'
            estimator = module.joblib.load(model_path)
            (complexity_value, complexity_definition) = module.estimator_complexity(model_name, estimator, len(arrays['train_y']))
            result[model_name] = ('sklearn', estimator, model_path, complexity_value, complexity_definition)
        return result
    module.new_model_runtime_objects = new_model_runtime_objects

    def benchmark_all_models(runtime_objects: module.Mapping[str, module.Tuple[str, module.Any, module.Path, int, str]], arrays: module.Mapping[str, module.np.ndarray], split_seed: int, train_seed: int) -> module.pd.DataFrame:
        rows: module.List[module.Dict[str, module.Any]] = []
        single_x = arrays['test_x'][:1]
        for model_name in module.MODEL_ORDER:
            (kind, model, model_path, complexity_value, complexity_definition) = runtime_objects[model_name]
            if kind in ('cnn', 'dnn'):
                timings = module.benchmark_torch_model(kind, model, single_x)
            else:
                timings = module.benchmark_sklearn_model(model, single_x)
            rows.append({'split_seed': split_seed, 'train_search_seed': train_seed, 'model': model_name, 'paper_model': module.PAPER_NAMES[model_name], 'benchmark_device': 'CPU', 'batch_size': 1, 'warmup_calls': module.LATENCY_WARMUP, 'timed_calls': module.LATENCY_REPETITIONS, 'serialized_bytes': int(model_path.stat().st_size), 'complexity_value': int(complexity_value), 'complexity_definition': complexity_definition, **timings})
        return module.pd.DataFrame(rows)
    module.benchmark_all_models = benchmark_all_models

    def run_one_split(complete: module.Mapping[str, module.Any], groups: module.np.ndarray, split_seed: int, train_seed: int, device: module.torch.device, archived_metrics: module.pd.DataFrame) -> None:
        seed_dir = module.OUTPUT_ROOT / f'split_{split_seed}_train_{train_seed}'
        historical_seed_dir = module.FAST_13H_ROOT / f'split_{split_seed}_train_{train_seed}'
        completion_path = seed_dir / 'split_complete.json'
        if completion_path.exists():
            module.print(f'split {split_seed}/{train_seed}: complete; skipping')
            return
        seed_dir.mkdir(parents=True, exist_ok=True)
        (arrays, test_indices) = module.repeated.prepare_one_split(complete, groups, split_seed, train_seed, seed_dir)
        module.verify_split_identity(seed_dir, historical_seed_dir)
        (selected_by_model, effort) = module.lock_new_selections(arrays, train_seed, device, seed_dir)
        conditions = module.test_conditions(arrays, split_seed)
        new_metric_frames: module.List[module.pd.DataFrame] = []
        new_prediction_frames: module.List[module.pd.DataFrame] = []
        new_model_info: module.List[module.Dict[str, module.Any]] = []
        for (index, model_name) in enumerate(module.NEW_BASELINE_MODELS, start=1):
            module.print(f'  [test {index}/4] locked {model_name}')
            (metrics, predictions, info) = module.evaluate_new_locked_model(model_name, selected_by_model[model_name], arrays, conditions, split_seed, train_seed, test_indices, complete, device, seed_dir)
            new_metric_frames.append(metrics)
            new_prediction_frames.append(predictions)
            new_model_info.append(info)
        new_metrics = module.pd.concat(new_metric_frames, ignore_index=True)
        new_predictions = module.pd.concat(new_prediction_frames, ignore_index=True)
        module.write_csv(new_metrics, seed_dir / 'new_baseline_condition_metrics.csv')
        module.write_csv(new_predictions, seed_dir / 'new_baseline_clean_predictions.csv')
        module.write_csv(module.pd.DataFrame(new_model_info), seed_dir / 'new_baseline_model_info.csv')
        (archived_predictions, consistency, archived_runtime) = module.archived_clean_predictions(arrays, split_seed, train_seed, test_indices, complete, device, seed_dir, historical_seed_dir, archived_metrics)
        all_predictions = module.pd.concat([archived_predictions, new_predictions], ignore_index=True)
        module.write_csv(all_predictions, seed_dir / 'all_models_clean_predictions.csv')
        new_runtime = module.new_model_runtime_objects(selected_by_model, arrays, train_seed, device, seed_dir)
        all_runtime = {**archived_runtime, **new_runtime}
        if set(all_runtime) != set(module.MODEL_ORDER):
            raise RuntimeError(f'Runtime model set mismatch: missing={set(module.MODEL_ORDER) - set(all_runtime)}, extra={set(all_runtime) - set(module.MODEL_ORDER)}')
        latency = module.benchmark_all_models(all_runtime, arrays, split_seed, train_seed)
        module.write_csv(latency, seed_dir / 'complexity_latency.csv')
        del all_runtime
        if module.torch.cuda.is_available():
            module.torch.cuda.empty_cache()
        module.save_json(completion_path, {'split_seed': split_seed, 'train_search_seed': train_seed, 'new_baseline_metric_rows': int(len(new_metrics)), 'clean_prediction_rows': int(len(all_predictions)), 'same_split_identity_passed': True, 'archived_clean_metrics_match': bool(consistency['all_metrics_match'].all()), 'all_new_selections_locked_before_test': True, 'outer_test_used_for_selection': False, 'completed_at_local_time': module.time.strftime('%Y-%m-%d %H:%M:%S'), 'search_effort_rows': int(len(effort))})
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

    def build_per_split_table(raw: module.pd.DataFrame) -> module.pd.DataFrame:
        rows: module.List[module.Dict[str, module.Any]] = []
        ordinary = raw[raw['condition'] != 'OneSensorMissing']
        for ((split_seed, train_seed, model, condition), group) in ordinary.groupby(['split_seed', 'train_search_seed', 'model', 'condition'], sort=False):
            row: module.Dict[str, module.Any] = {'split_seed': int(split_seed), 'train_search_seed': int(train_seed), 'model': model, 'condition': condition}
            for metric in module.METRIC_NAMES:
                row[metric] = float(group[metric].astype(float).mean())
            rows.append(row)
        missing = raw[raw['condition'] == 'OneSensorMissing']
        for ((split_seed, train_seed, model), group) in missing.groupby(['split_seed', 'train_search_seed', 'model'], sort=False):
            mean_row: module.Dict[str, module.Any] = {'split_seed': int(split_seed), 'train_search_seed': int(train_seed), 'model': model, 'condition': 'OneSensorMissing_mean'}
            worst_row: module.Dict[str, module.Any] = {'split_seed': int(split_seed), 'train_search_seed': int(train_seed), 'model': model, 'condition': 'OneSensorMissing_worst'}
            for metric in module.METRIC_NAMES:
                values = group[metric].astype(float)
                mean_row[metric] = float(values.mean())
                worst_row[metric] = float(values.max()) if metric == 'loss' else float(values.min())
            rows.extend([mean_row, worst_row])
        return module.pd.DataFrame(rows)
    module.build_per_split_table = build_per_split_table

    def mean_sd_t_interval(values: module.np.ndarray) -> module.Dict[str, float]:
        finite = module.np.asarray(values, dtype=float)
        finite = finite[module.np.isfinite(finite)]
        n = int(len(finite))
        if n == 0:
            return {'n': 0, 'mean': float('nan'), 'sd': float('nan'), 'ci95_low': float('nan'), 'ci95_high': float('nan')}
        mean = float(module.np.mean(finite))
        if n == 1:
            return {'n': 1, 'mean': mean, 'sd': float('nan'), 'ci95_low': float('nan'), 'ci95_high': float('nan')}
        sd = float(module.np.std(finite, ddof=1))
        critical = float(module.student_t.ppf(0.975, df=n - 1))
        half_width = critical * sd / module.math.sqrt(n)
        return {'n': n, 'mean': mean, 'sd': sd, 'ci95_low': mean - half_width, 'ci95_high': mean + half_width}
    module.mean_sd_t_interval = mean_sd_t_interval

    def condition_summary(per_split: module.pd.DataFrame) -> module.pd.DataFrame:
        rows: module.List[module.Dict[str, module.Any]] = []
        for ((model, condition), group) in per_split.groupby(['model', 'condition'], sort=False):
            row: module.Dict[str, module.Any] = {'model': model, 'paper_model': module.PAPER_NAMES[model], 'condition': condition}
            for metric in module.METRIC_NAMES:
                summary = module.mean_sd_t_interval(group[metric].to_numpy(dtype=float))
                row['n_splits'] = summary['n']
                row[f'{metric}_mean'] = summary['mean']
                row[f'{metric}_sd'] = summary['sd']
                row[f'{metric}_ci95_low'] = summary['ci95_low']
                row[f'{metric}_ci95_high'] = summary['ci95_high']
            rows.append(row)
        result = module.pd.DataFrame(rows)
        result['model_order'] = result['model'].map({name: index for (index, name) in enumerate(module.MODEL_ORDER)})
        result['condition_order'] = result['condition'].map({name: index for (index, name) in enumerate(module.CONDITION_ORDER)})
        return result.sort_values(['condition_order', 'model_order']).drop(columns=['model_order', 'condition_order'])
    module.condition_summary = condition_summary

    def composite_scores(per_split: module.pd.DataFrame) -> module.pd.DataFrame:
        selected = per_split[per_split['condition'].isin(module.COMPOSITE_CONDITIONS)]
        rows: module.List[module.Dict[str, module.Any]] = []
        for ((split_seed, train_seed, model), group) in selected.groupby(['split_seed', 'train_search_seed', 'model'], sort=False):
            conditions = set(group['condition'])
            if conditions != set(module.COMPOSITE_CONDITIONS):
                raise RuntimeError(f'Incomplete composite conditions for {model}, split {split_seed}')
            rows.append({'split_seed': int(split_seed), 'train_search_seed': int(train_seed), 'model': model, 'robust_accuracy_mean': float(group['accuracy'].mean()), 'robust_macro_f1_mean': float(group['macro_f1'].mean()), 'conditions': int(len(group))})
        return module.pd.DataFrame(rows)
    module.composite_scores = composite_scores

    def composite_summary(scores: module.pd.DataFrame) -> module.pd.DataFrame:
        rows: module.List[module.Dict[str, module.Any]] = []
        for (model, group) in scores.groupby('model', sort=False):
            row: module.Dict[str, module.Any] = {'model': model, 'paper_model': module.PAPER_NAMES[model]}
            for metric in ('robust_accuracy_mean', 'robust_macro_f1_mean'):
                summary = module.mean_sd_t_interval(group[metric].to_numpy(dtype=float))
                row['n_splits'] = summary['n']
                row[f'{metric}_mean'] = summary['mean']
                row[f'{metric}_sd'] = summary['sd']
                row[f'{metric}_ci95_low'] = summary['ci95_low']
                row[f'{metric}_ci95_high'] = summary['ci95_high']
            row['accuracy_percent'] = 100.0 * row['robust_accuracy_mean_mean']
            row['accuracy_mean_sd_display'] = f"{100.0 * row['robust_accuracy_mean_mean']:.3f} ± {100.0 * row['robust_accuracy_mean_sd']:.3f}"
            row['accuracy_ci95_display'] = f"[{100.0 * row['robust_accuracy_mean_ci95_low']:.3f}, {100.0 * row['robust_accuracy_mean_ci95_high']:.3f}]"
            row['macro_f1_mean_sd_display'] = f"{row['robust_macro_f1_mean_mean']:.5f} ± {row['robust_macro_f1_mean_sd']:.5f}"
            rows.append(row)
        result = module.pd.DataFrame(rows)
        result['model_order'] = result['model'].map({name: index for (index, name) in enumerate(module.MODEL_ORDER)})
        return result.sort_values('model_order').drop(columns='model_order')
    module.composite_summary = composite_summary

    def exact_sign_flip_pvalue(differences: module.np.ndarray) -> float:
        differences = module.np.asarray(differences, dtype=float)
        observed = abs(float(module.np.mean(differences)))
        extreme = 0
        total = 2 ** len(differences)
        for signs_tuple in module.itertools.product((-1.0, 1.0), repeat=len(differences)):
            signs = module.np.asarray(signs_tuple, dtype=float)
            value = abs(float(module.np.mean(signs * differences)))
            if value >= observed - 1e-15:
                extreme += 1
        return float(extreme / total)
    module.exact_sign_flip_pvalue = exact_sign_flip_pvalue

    def holm_adjust(p_values: module.Sequence[float]) -> module.np.ndarray:
        values = module.np.asarray(p_values, dtype=float)
        adjusted = module.np.full(len(values), module.np.nan, dtype=float)
        finite_indices = module.np.flatnonzero(module.np.isfinite(values))
        if not len(finite_indices):
            return adjusted
        order = finite_indices[module.np.argsort(values[finite_indices])]
        running = 0.0
        m = len(order)
        for (rank, index) in enumerate(order):
            candidate = min(1.0, (m - rank) * values[index])
            running = max(running, candidate)
            adjusted[index] = running
        return adjusted
    module.holm_adjust = holm_adjust

    def paired_tests_vs_final(scores: module.pd.DataFrame, per_split: module.pd.DataFrame) -> module.pd.DataFrame:
        clean = per_split[per_split['condition'] == 'Clean'][['split_seed', 'train_search_seed', 'model', 'accuracy', 'macro_f1']].copy()
        endpoints = [(scores, 'robust_composite', 'robust_accuracy_mean'), (scores, 'robust_composite', 'robust_macro_f1_mean'), (clean, 'clean', 'accuracy'), (clean, 'clean', 'macro_f1')]
        rows: module.List[module.Dict[str, module.Any]] = []
        for (frame, endpoint, metric) in endpoints:
            pivot = frame.pivot_table(index=['split_seed', 'train_search_seed'], columns='model', values=metric, aggfunc='first')
            if 'NSGAII_BO_CNN' not in pivot.columns:
                raise RuntimeError('Final model absent from paired-test table')
            for baseline in module.MODEL_ORDER:
                if baseline == 'NSGAII_BO_CNN':
                    continue
                paired = pivot[['NSGAII_BO_CNN', baseline]].dropna()
                final_values = paired['NSGAII_BO_CNN'].to_numpy(dtype=float)
                baseline_values = paired[baseline].to_numpy(dtype=float)
                differences = final_values - baseline_values
                if len(differences) > 1 and module.np.std(differences, ddof=1) > 0:
                    (statistic, p_value) = module.ttest_rel(final_values, baseline_values)
                    t_statistic = float(statistic)
                    t_pvalue = float(p_value)
                elif module.np.allclose(differences, 0.0):
                    t_statistic = 0.0
                    t_pvalue = 1.0
                else:
                    t_statistic = float('inf') if module.np.mean(differences) > 0 else float('-inf')
                    t_pvalue = 0.0
                rows.append({'endpoint': endpoint, 'metric': metric, 'target_model': 'NSGAII_BO_CNN', 'target_paper_model': module.PAPER_NAMES['NSGAII_BO_CNN'], 'baseline_model': baseline, 'baseline_paper_model': module.PAPER_NAMES[baseline], 'n_paired_splits': int(len(differences)), 'target_mean': float(module.np.mean(final_values)), 'baseline_mean': float(module.np.mean(baseline_values)), 'mean_difference': float(module.np.mean(differences)), 'difference_sd': float(module.np.std(differences, ddof=1)), 'wins': int(module.np.sum(differences > 1e-12)), 'ties': int(module.np.sum(module.np.abs(differences) <= 1e-12)), 'losses': int(module.np.sum(differences < -1e-12)), 'paired_t_statistic': t_statistic, 'paired_t_p_raw': t_pvalue, 'exact_sign_flip_p_raw': module.exact_sign_flip_pvalue(differences)})
        result = module.pd.DataFrame(rows)
        result['paired_t_p_holm_all'] = module.holm_adjust(result['paired_t_p_raw'])
        result['exact_sign_flip_p_holm_all'] = module.holm_adjust(result['exact_sign_flip_p_raw'])
        return result
    module.paired_tests_vs_final = paired_tests_vs_final

    def pooled_prediction_tables(predictions: module.pd.DataFrame) -> module.Tuple[module.pd.DataFrame, module.pd.DataFrame]:
        matrix_rows: module.List[module.Dict[str, module.Any]] = []
        report_rows: module.List[module.Dict[str, module.Any]] = []
        for model_name in module.MODEL_ORDER:
            group = predictions[predictions['model'] == model_name]
            y_true = group['y_true'].to_numpy(dtype=int)
            y_pred = group['y_pred'].to_numpy(dtype=int)
            matrix = module.confusion_matrix(y_true, y_pred, labels=module.np.arange(module.NUM_CLASSES))
            normalized = matrix / module.np.maximum(matrix.sum(axis=1, keepdims=True), 1)
            for (true_index, true_label) in enumerate(module.LABEL_NAMES):
                for (pred_index, pred_label) in enumerate(module.LABEL_NAMES):
                    matrix_rows.append({'model': model_name, 'paper_model': module.PAPER_NAMES[model_name], 'true_label': true_label, 'predicted_label': pred_label, 'count': int(matrix[true_index, pred_index]), 'row_normalized': float(normalized[true_index, pred_index])})
            report = module.classification_report(y_true, y_pred, labels=module.np.arange(module.NUM_CLASSES), target_names=module.LABEL_NAMES, output_dict=True, zero_division=0)
            for (label, values) in report.items():
                if isinstance(values, dict):
                    report_rows.append({'model': model_name, 'paper_model': module.PAPER_NAMES[model_name], 'class_or_average': label, 'precision': float(values.get('precision', module.np.nan)), 'recall': float(values.get('recall', module.np.nan)), 'f1_score': float(values.get('f1-score', module.np.nan)), 'support': float(values.get('support', module.np.nan))})
                else:
                    report_rows.append({'model': model_name, 'paper_model': module.PAPER_NAMES[model_name], 'class_or_average': label, 'precision': float('nan'), 'recall': float('nan'), 'f1_score': float(values), 'support': float(len(y_true))})
        return (module.pd.DataFrame(matrix_rows), module.pd.DataFrame(report_rows))
    module.pooled_prediction_tables = pooled_prediction_tables

    def latency_summary(raw: module.pd.DataFrame) -> module.pd.DataFrame:
        rows: module.List[module.Dict[str, module.Any]] = []
        for (model_name, group) in raw.groupby('model', sort=False):
            row: module.Dict[str, module.Any] = {'model': model_name, 'paper_model': module.PAPER_NAMES[model_name], 'n_splits': int(len(group)), 'benchmark_device': 'CPU', 'batch_size': 1, 'complexity_definition': ' | '.join(sorted(group['complexity_definition'].astype(str).unique())), 'complexity_value_mean': float(group['complexity_value'].mean()), 'serialized_bytes_mean': float(group['serialized_bytes'].mean())}
            for metric in ('latency_mean_ms', 'latency_median_ms', 'latency_p95_ms'):
                summary = module.mean_sd_t_interval(group[metric].to_numpy(dtype=float))
                row[f'{metric}_mean_across_splits'] = summary['mean']
                row[f'{metric}_sd_across_splits'] = summary['sd']
                row[f'{metric}_ci95_low'] = summary['ci95_low']
                row[f'{metric}_ci95_high'] = summary['ci95_high']
            rows.append(row)
        result = module.pd.DataFrame(rows)
        result['model_order'] = result['model'].map({name: index for (index, name) in enumerate(module.MODEL_ORDER)})
        return result.sort_values('model_order').drop(columns='model_order')
    module.latency_summary = latency_summary

    def selected_configuration_table() -> module.pd.DataFrame:
        rows: module.List[module.Dict[str, module.Any]] = []
        for (split_seed, train_seed) in module.RUNS:
            seed_dir = module.OUTPUT_ROOT / f'split_{split_seed}_train_{train_seed}'
            for model_name in module.NEW_BASELINE_MODELS:
                payload = module.load_json(seed_dir / 'pretest_selection_locks' / f'{model_name}.json')
                row = {'split_seed': split_seed, 'train_search_seed': train_seed, 'model': model_name, 'paper_model': module.PAPER_NAMES[model_name], 'signature': payload['signature'], 'search_budget': payload['search_budget'], 'validation_accuracy': payload['validation_accuracy'], 'validation_macro_f1': payload['validation_macro_f1'], 'complexity_value': payload['complexity_value'], 'complexity_definition': payload['complexity_definition'], 'outer_test_used_for_selection': payload['outer_test_used_for_selection'], 'config_json': module.json.dumps(payload['config'], ensure_ascii=False, sort_keys=True)}
                rows.append(row)
        return module.pd.DataFrame(rows)
    module.selected_configuration_table = selected_configuration_table

    def structural_and_target_gate(raw: module.pd.DataFrame, per_split: module.pd.DataFrame, scores: module.pd.DataFrame, summary: module.pd.DataFrame, consistency: module.pd.DataFrame) -> module.pd.DataFrame:
        rows: module.List[module.Dict[str, module.Any]] = []

        def add(name: str, passed: bool, observed: module.Any, criterion: str, gate_type: str) -> None:
            rows.append({'gate': name, 'gate_type': gate_type, 'passed': bool(passed), 'observed': observed, 'criterion': criterion})
        expected_raw_rows = len(module.MODEL_ORDER) * len(module.RUNS) * 71
        add('all_condition_rows_present', len(raw) == expected_raw_rows, len(raw), f'exactly {expected_raw_rows} rows', 'protocol')
        add('no_missing_required_metrics', not raw[module.METRIC_NAMES].isna().any().any(), int(raw[module.METRIC_NAMES].isna().sum().sum()), 'zero missing values', 'protocol')
        model_split_counts = scores.groupby('model')['split_seed'].nunique()
        add('all_models_have_five_splits', set(model_split_counts.index) == set(module.MODEL_ORDER) and bool((model_split_counts == len(module.RUNS)).all()), model_split_counts.to_dict(), 'every listed model has all five prespecified splits', 'protocol')
        add('archived_clean_metrics_reproduced', bool(consistency['all_metrics_match'].all()), int(consistency['all_metrics_match'].sum()), f'all {len(consistency)} archived model/split rows match', 'protocol')
        probability_columns = [f'p_{label}' for label in module.LABEL_NAMES]
        predictions = module.collect_split_file('all_models_clean_predictions.csv')
        probability_sums = predictions[probability_columns].sum(axis=1)
        add('clean_probabilities_valid', bool(predictions[probability_columns].notna().all().all() and module.np.allclose(probability_sums, 1.0, atol=1e-06)), float(module.np.max(module.np.abs(probability_sums - 1.0))), 'no NaN and maximum row-sum error <= 1e-6', 'protocol')
        auc_values = raw[['macro_auc_ovr', 'micro_auc_ovr']].to_numpy(dtype=float)
        add('auc_in_valid_range', bool(module.np.all((auc_values >= 0.0) & (auc_values <= 1.0))), f'min={module.np.min(auc_values):.8f}, max={module.np.max(auc_values):.8f}', 'all multiclass AUC values are within [0,1]', 'protocol')
        mean_lookup = summary.set_index('model')['robust_accuracy_mean_mean'].to_dict()
        final_mean = float(mean_lookup['NSGAII_BO_CNN'])
        strongest_baseline = max((model for model in module.MODEL_ORDER if model != 'NSGAII_BO_CNN'), key=lambda model: mean_lookup[model])
        strongest_mean = float(mean_lookup[strongest_baseline])
        add('final_has_highest_primary_endpoint', final_mean >= strongest_mean - 1e-12, f'final={final_mean:.9f}; strongest_other={module.PAPER_NAMES[strongest_baseline]} {strongest_mean:.9f}; difference={final_mean - strongest_mean:+.9f}', 'NSGAII-BO-CNN robust composite accuracy >= every comparison model', 'manuscript_target')
        gain_vs_bo = final_mean - float(mean_lookup['BO_CNN'])
        add('final_gain_vs_bo_at_least_0_2_percentage_points', gain_vs_bo >= 0.002 - 1e-12, gain_vs_bo, 'robust-composite accuracy gain vs BO-CNN >= 0.002', 'manuscript_target')
        basic_mean = float(mean_lookup['Basic_CNN'])
        external_models = ['DNN', 'Tuned_SVM', 'NestedCV_KNN', 'Random_Forest', 'Hist_Gradient_Boosting']
        strongest_external = max(external_models, key=lambda model: mean_lookup[model])
        add('basic_cnn_vs_external_baselines_diagnostic', basic_mean >= float(mean_lookup[strongest_external]) - 1e-12, f'basic={basic_mean:.9f}; strongest_external={module.PAPER_NAMES[strongest_external]} {mean_lookup[strongest_external]:.9f}', 'diagnostic requested by the study narrative; this is reported, not used to select or suppress a baseline', 'manuscript_target')
        result = module.pd.DataFrame(rows)
        protocol_pass = bool(result.loc[result['gate_type'] == 'protocol', 'passed'].all())
        target_pass = bool(result.loc[result['gate'].isin(['final_has_highest_primary_endpoint', 'final_gain_vs_bo_at_least_0_2_percentage_points']), 'passed'].all())
        result = module.pd.concat([result, module.pd.DataFrame([{'gate': 'ALL_PROTOCOL_GATES', 'gate_type': 'summary', 'passed': protocol_pass, 'observed': protocol_pass, 'criterion': 'all methodological/consistency checks pass'}, {'gate': 'PRIMARY_MANUSCRIPT_TARGET_GATES', 'gate_type': 'summary', 'passed': target_pass, 'observed': target_pass, 'criterion': 'final is highest on the predeclared robust endpoint and gain vs BO-CNN is at least 0.2 percentage points'}])], ignore_index=True)
        return result
    module.structural_and_target_gate = structural_and_target_gate

    def write_hardware_report(device: module.torch.device) -> None:
        payload = {'platform': module.platform.platform(), 'python': module.sys.version, 'processor': module.platform.processor(), 'logical_cpu_count': module.os.cpu_count(), 'numpy': module.np.__version__, 'pandas': module.pd.__version__, 'scipy': module.scipy.__version__, 'scikit_learn': module.sklearn.__version__, 'torch': module.torch.__version__, 'training_device': str(device), 'cuda_available': bool(module.torch.cuda.is_available()), 'cuda_version': module.torch.version.cuda, 'gpu_name': module.torch.cuda.get_device_name(0) if module.torch.cuda.is_available() else None, 'latency_benchmark_device': 'CPU', 'latency_batch_size': 1, 'torch_num_threads_at_report_time': module.torch.get_num_threads()}
        module.save_json(module.OUTPUT_ROOT / 'hardware_software_environment.json', payload)
    module.write_hardware_report = write_hardware_report

    def format_clean_paper_table(summary: module.pd.DataFrame) -> module.pd.DataFrame:
        clean = summary[summary['condition'] == 'Clean'].copy()
        clean['accuracy_percent'] = 100.0 * clean['accuracy_mean']
        clean['accuracy_mean_sd_display'] = clean.apply(lambda row: f"{100.0 * row['accuracy_mean']:.3f} ± {100.0 * row['accuracy_sd']:.3f}", axis=1)
        clean['accuracy_ci95_display'] = clean.apply(lambda row: f"[{100.0 * row['accuracy_ci95_low']:.3f}, {100.0 * row['accuracy_ci95_high']:.3f}]", axis=1)
        clean['macro_f1_mean_sd_display'] = clean.apply(lambda row: f"{row['macro_f1_mean']:.5f} ± {row['macro_f1_sd']:.5f}", axis=1)
        return clean
    module.format_clean_paper_table = format_clean_paper_table

    def refresh_outputs(device: module.torch.device) -> None:
        archived_raw = module.pd.read_csv(module.FAST_13H_ROOT / 'all_confirmation_test_metrics.csv')
        new_raw = module.collect_split_file('new_baseline_condition_metrics.csv')
        raw = module.pd.concat([archived_raw, new_raw], ignore_index=True)
        raw['split_seed'] = raw['split_seed'].astype(int)
        raw['train_search_seed'] = raw['train_search_seed'].astype(int)
        raw = raw.sort_values(['split_seed', 'model', 'condition', 'repetition', 'missing_feature_index']).reset_index(drop=True)
        for name in ('macro_auc_ovr', 'micro_auc_ovr'):
            values = raw[name].to_numpy(dtype=float)
            materially_invalid = (values < -module.AUC_NUMERIC_TOLERANCE) | (values > 1.0 + module.AUC_NUMERIC_TOLERANCE)
            if module.np.any(materially_invalid):
                bad = values[materially_invalid]
                raise RuntimeError(f'Materially invalid cached {name}: min={float(module.np.min(bad))!r}, max={float(module.np.max(bad))!r}')
            raw[name] = module.np.clip(values, 0.0, 1.0)
        module.write_csv(raw, module.OUTPUT_ROOT / 'all_models_all_condition_metrics.csv')
        per_split = module.build_per_split_table(raw)
        module.write_csv(per_split, module.OUTPUT_ROOT / 'per_split_all_condition_metrics.csv')
        summary = module.condition_summary(per_split)
        module.write_csv(summary, module.OUTPUT_ROOT / 'paper_table_all_conditions_student_t_ci.csv')
        scores = module.composite_scores(per_split)
        module.write_csv(scores, module.OUTPUT_ROOT / 'per_split_primary_robust_composite.csv')
        composite = module.composite_summary(scores)
        module.write_csv(composite, module.OUTPUT_ROOT / 'paper_table_primary_robust_composite_student_t_ci.csv')
        clean = module.format_clean_paper_table(summary)
        module.write_csv(clean, module.OUTPUT_ROOT / 'paper_table_clean_student_t_ci.csv')
        paired = module.paired_tests_vs_final(scores, per_split)
        module.write_csv(paired, module.OUTPUT_ROOT / 'paired_tests_vs_final.csv')
        predictions = module.collect_split_file('all_models_clean_predictions.csv')
        module.write_csv(predictions, module.OUTPUT_ROOT / 'all_models_clean_predictions.csv')
        (matrices, reports) = module.pooled_prediction_tables(predictions)
        module.write_csv(matrices, module.OUTPUT_ROOT / 'pooled_clean_confusion_matrices.csv')
        module.write_csv(reports, module.OUTPUT_ROOT / 'pooled_clean_classification_reports.csv')
        consistency = module.collect_split_file('archived_clean_metric_consistency.csv')
        module.write_csv(consistency, module.OUTPUT_ROOT / 'archived_clean_metric_consistency.csv')
        latency_raw = module.collect_split_file('complexity_latency.csv')
        module.write_csv(latency_raw, module.OUTPUT_ROOT / 'complexity_latency_all_splits.csv')
        module.write_csv(module.latency_summary(latency_raw), module.OUTPUT_ROOT / 'paper_table_complexity_latency.csv')
        effort = module.collect_split_file('search_effort_new_baselines.csv')
        module.write_csv(effort, module.OUTPUT_ROOT / 'search_effort_new_baselines.csv')
        selected = module.selected_configuration_table()
        module.write_csv(selected, module.OUTPUT_ROOT / 'selected_new_baseline_configurations.csv')
        gate = module.structural_and_target_gate(raw, per_split, scores, composite, consistency)
        module.write_csv(gate, module.OUTPUT_ROOT / 'result_gate.csv')
        module.write_hardware_report(device)
    module.refresh_outputs = refresh_outputs

    def package_results() -> None:
        send_dir = module.OUTPUT_ROOT / 'send_to_chat'
        if send_dir.exists():
            module.shutil.rmtree(send_dir)
        send_dir.mkdir(parents=True, exist_ok=True)
        mapping = [('01_result_gate.csv', 'result_gate.csv'), ('02_paper_table_primary_robust_composite_student_t_ci.csv', 'paper_table_primary_robust_composite_student_t_ci.csv'), ('03_paper_table_clean_student_t_ci.csv', 'paper_table_clean_student_t_ci.csv'), ('04_paper_table_all_conditions_student_t_ci.csv', 'paper_table_all_conditions_student_t_ci.csv'), ('05_paired_tests_vs_final.csv', 'paired_tests_vs_final.csv'), ('06_paper_table_complexity_latency.csv', 'paper_table_complexity_latency.csv'), ('07_search_effort_new_baselines.csv', 'search_effort_new_baselines.csv'), ('08_selected_new_baseline_configurations.csv', 'selected_new_baseline_configurations.csv'), ('09_pooled_clean_confusion_matrices.csv', 'pooled_clean_confusion_matrices.csv'), ('10_pooled_clean_classification_reports.csv', 'pooled_clean_classification_reports.csv'), ('11_archived_clean_metric_consistency.csv', 'archived_clean_metric_consistency.csv'), ('12_complexity_latency_all_splits.csv', 'complexity_latency_all_splits.csv'), ('13_per_split_primary_robust_composite.csv', 'per_split_primary_robust_composite.csv'), ('14_all_models_clean_predictions.csv', 'all_models_clean_predictions.csv'), ('15_all_models_all_condition_metrics.csv', 'all_models_all_condition_metrics.csv'), ('16_experiment_contract.json', 'experiment_contract.json'), ('17_hardware_software_environment.json', 'hardware_software_environment.json')]
        for (target_name, source_name) in mapping:
            source = module.OUTPUT_ROOT / source_name
            if not source.exists():
                raise FileNotFoundError(f'Cannot package missing output: {source}')
            module.shutil.copy2(source, send_dir / target_name)
        gate = module.pd.read_csv(module.OUTPUT_ROOT / 'result_gate.csv')
        protocol_pass = bool(gate.loc[gate['gate'] == 'ALL_PROTOCOL_GATES', 'passed'].astype(str).str.lower().eq('true').all())
        target_pass = bool(gate.loc[gate['gate'] == 'PRIMARY_MANUSCRIPT_TARGET_GATES', 'passed'].astype(str).str.lower().eq('true').all())
        readme = f'14号实验：13H-fast同划分最终基准比较与指标一致性审计\n\n首先查看：\n1. 01_result_gate.csv：协议检查与目标检查。\n2. 02_paper_table_primary_robust_composite_student_t_ci.csv：论文主对比表。\n3. 03_paper_table_clean_student_t_ci.csv：无扰动准确率，仅作为补充结果。\n4. 05_paired_tests_vs_final.csv：最终模型与每个模型的配对统计。\n5. 06_paper_table_complexity_latency.csv：复杂度和CPU单样本推理时间。\n\n主指标为与13H-fast完全一致的7条件扰动复合准确率，不用Clean结果选择模型。\n所有新增模型均在验证集锁定后才评估测试集；五次结果全部保留。\n协议闸门全部通过：{protocol_pass}\n论文主要排序目标通过：{target_pass}\n\n请把整个send_to_chat文件夹或同目录send_to_chat.zip发回对话。\n'
        (send_dir / '18_readme.txt').write_text(readme, encoding='utf-8')
        manifest_rows: module.List[module.Dict[str, module.Any]] = []
        for path in sorted(send_dir.iterdir()):
            if path.is_file():
                manifest_rows.append({'file': path.name, 'bytes': int(path.stat().st_size), 'sha256': module.sha256_file(path)})
        manifest = module.pd.DataFrame(manifest_rows)
        module.write_csv(manifest, send_dir / '00_manifest_send_all_files.csv')
        zip_path = module.OUTPUT_ROOT / 'send_to_chat.zip'
        temporary_zip = zip_path.with_suffix('.zip.tmp')
        if temporary_zip.exists():
            temporary_zip.unlink()
        with module.zipfile.ZipFile(temporary_zip, mode='w', compression=module.zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
            for path in sorted(send_dir.iterdir()):
                if path.is_file():
                    archive.write(path, arcname=path.name)
        temporary_zip.replace(zip_path)
        with module.zipfile.ZipFile(zip_path, 'r') as archive:
            damaged = archive.testzip()
            if damaged is not None:
                raise RuntimeError(f'Damaged packaged file: {damaged}')
    module.package_results = package_results

    def main() -> None:
        module.validate_or_create_contract()
        device = module.torch.device('cuda' if module.torch.cuda.is_available() else 'cpu')
        module.print(f'Device for DNN training/evaluation: {device}')
        module.print('Latency benchmark device: CPU for all models')
        module.print(f'13H-fast source: {module.FAST_13H_ROOT}')
        module.print(f'Output: {module.OUTPUT_ROOT}')
        complete = module.repeated.load_stored_complete_dataset()
        groups = module.repeated.exact_feature_groups(complete['x_stored'])
        archived_metrics = module.pd.read_csv(module.FAST_13H_ROOT / 'all_confirmation_test_metrics.csv')
        for (index, (split_seed, train_seed)) in enumerate(module.RUNS, start=1):
            module.print(f'\n========== Split {index}/{len(module.RUNS)}: split={split_seed}, train={train_seed} ==========')
            module.seed_everything(train_seed)
            module.run_one_split(complete, groups, split_seed, train_seed, device, archived_metrics)
        module.refresh_outputs(device)
        module.package_results()
        gate = module.pd.read_csv(module.OUTPUT_ROOT / 'result_gate.csv')
        protocol = gate[gate['gate'] == 'ALL_PROTOCOL_GATES']['passed'].iloc[0]
        target = gate[gate['gate'] == 'PRIMARY_MANUSCRIPT_TARGET_GATES']['passed'].iloc[0]
        module.print('\nAll five same-split baseline comparisons completed.')
        module.print(f'Protocol gates passed: {protocol}')
        module.print(f'Primary manuscript target gates passed: {target}')
        module.print(f"Send this file: {module.OUTPUT_ROOT / 'send_to_chat.zip'}")
    module.main = main
    return module

def run_experiment(name):
    import sys

    saved_argv = sys.argv[:]
    sys.argv = [saved_argv[0]]
    try:
        if name == "main":
            _models.build_grouped_data().main()
        elif name == "ablation":
            _models.build_search_ablation().main()
        elif name == "robustness":
            build_robustness_experiment().main()
        elif name == "baselines":
            build_baseline_experiment().main()
        elif name == "all":
            for stage in ["main", "ablation", "robustness", "baselines"]:
                run_experiment(stage)
        else:
            raise ValueError(name)
    finally:
        sys.argv = saved_argv


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("experiment", choices=["main", "ablation", "robustness", "baselines", "all"])
    args = parser.parse_args()
    run_experiment(args.experiment)
