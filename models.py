from __future__ import annotations

import itertools as _itertools
import sys as _sys
from pathlib import Path as _Path
from types import ModuleType as _ModuleType

_module_ids = _itertools.count()


def build_single_cnn():
    module = _ModuleType('ventilation_' + __name__ + '_' + str(next(_module_ids)))
    module.__file__ = __file__
    module.print = print
    _sys.modules[module.__name__] = module
    import argparse
    module.argparse = argparse
    import copy
    module.copy = copy
    import hashlib
    module.hashlib = hashlib
    import json
    module.json = json
    import math
    module.math = math
    import os
    module.os = os
    import random
    module.random = random
    import shutil
    module.shutil = shutil
    import time
    module.time = time
    from dataclasses import asdict, dataclass
    module.asdict = asdict
    module.dataclass = dataclass
    from pathlib import Path
    module.Path = Path
    from typing import Any, Dict, Iterable, List, Sequence, Tuple
    module.Any = Any
    module.Dict = Dict
    module.Iterable = Iterable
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
    import torch.nn as nn
    module.nn = nn
    from optuna.distributions import CategoricalDistribution
    module.CategoricalDistribution = CategoricalDistribution
    from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
    module.accuracy_score = accuracy_score
    module.f1_score = f1_score
    module.precision_score = precision_score
    module.recall_score = recall_score
    module.roc_auc_score = roc_auc_score
    from sklearn.preprocessing import label_binarize
    module.label_binarize = label_binarize
    from torch.utils.data import DataLoader, Dataset
    module.DataLoader = DataLoader
    module.Dataset = Dataset
    module.SCRIPT_DIR = module.Path(module.__file__).resolve().parent
    module.DATA_DIR = _Path(module.__file__).resolve().parent / 'S1_Data' / 'source_arrays'
    module.OUTPUT_ROOT = module.SCRIPT_DIR / 'results_four_stage'
    module.LABEL_NAMES = ['E2', 'E3', 'E4', 'E5', 'E6', 'E7', 'E8', 'E9']
    module.NUM_CLASSES = 8
    module.INPUT_LENGTH = 10
    module.EPOCHS = 100
    module.MIN_CHECKPOINT_EPOCH = 8
    module.SEEDS = [42, 52, 62, 72, 82]
    module.N_TUNED_TOTAL = 24
    module.N_BO_NEW = 24
    module.N_NSGA_NEW = 48
    module.NSGA_POPULATION = 12
    module.TUNED_SPACE: module.Dict[str, module.List[module.Any]] = {'conv1_filters': [12, 16, 20, 24], 'kernel_size': [3, 5], 'dense_hidden_units': [12, 16, 24, 32], 'batch_size': [32, 64], 'optimizer_type': ['adam'], 'weight_decay': [0.0, 5e-05, 0.0001, 0.0002], 'clipnorm': [1.0, 1.5, 2.0], 'dropout': [0.0, 0.05, 0.1, 0.15], 'lr_schedule': ['S1', 'S2', 'S3'], 'plateau_start_epoch': [45, 50, 55]}
    module.BO_SPACE: module.Dict[str, module.List[module.Any]] = {'conv1_filters': [12, 16, 20, 24, 32], 'kernel_size': [3, 5], 'dense_hidden_units': [12, 16, 24, 32, 48], 'batch_size': [32, 64], 'optimizer_type': ['adam', 'adamw'], 'weight_decay': [0.0, 5e-05, 0.0001, 0.0002], 'clipnorm': [1.0, 1.5, 2.0], 'dropout': [0.0, 0.05, 0.1, 0.15], 'lr_schedule': ['S1', 'S2', 'S3', 'S4'], 'plateau_start_epoch': [45, 50, 55]}
    module.NSGA_SPACE: module.Dict[str, module.List[module.Any]] = {'conv1_filters': [12, 16, 20, 24, 32, 48, 64], 'kernel_size': [3, 5, 7], 'dense_hidden_units': [12, 16, 24, 32, 48, 64, 96], 'batch_size': [16, 32, 64], 'optimizer_type': ['adam', 'adamw'], 'weight_decay': [0.0, 1e-05, 5e-05, 0.0001, 0.0002], 'clipnorm': [0.5, 1.0, 1.5, 2.0], 'dropout': [0.0, 0.05, 0.1, 0.15], 'lr_schedule': ['S1', 'S2', 'S3', 'S4'], 'plateau_start_epoch': [45, 50, 55, 60]}
    module.LR_SCHEDULES: module.Dict[str, module.Tuple[float, float, float, float]] = {'S1': (0.0008, 0.0004, 0.0002, 5e-05), 'S2': (0.001, 0.0006, 0.0003, 0.0001), 'S3': (0.0012, 0.0006, 0.0003, 8e-05), 'S4': (0.0015, 0.0008, 0.0004, 0.0001)}
    module.BASIC_CONFIG: module.Dict[str, module.Any] = {'conv1_filters': 16, 'kernel_size': 5, 'dense_hidden_units': 16, 'batch_size': 64, 'optimizer_type': 'adam', 'weight_decay': 5e-05, 'clipnorm': 1.0, 'dropout': 0.05, 'lr_schedule': 'S2', 'plateau_start_epoch': 50}
    module.TUNED_DISTRIBUTIONS = {key: module.CategoricalDistribution(values) for (key, values) in module.TUNED_SPACE.items()}
    module.BO_DISTRIBUTIONS = {key: module.CategoricalDistribution(values) for (key, values) in module.BO_SPACE.items()}
    module.NSGA_DISTRIBUTIONS = {key: module.CategoricalDistribution(values) for (key, values) in module.NSGA_SPACE.items()}

    @module.dataclass(frozen=True)
    class RunSettings:
        data_dir: str
        epochs: int
        min_checkpoint_epoch: int
        seeds: module.List[int]
        n_tuned_total: int
        n_bo_new: int
        n_nsga_new: int
        nsga_population: int
        tuned_space: module.Dict[str, module.List[module.Any]]
        bo_space: module.Dict[str, module.List[module.Any]]
        nsga_space: module.Dict[str, module.List[module.Any]]
        lr_schedules: module.Dict[str, module.Tuple[float, float, float, float]]
        basic_config: module.Dict[str, module.Any]
    module.RunSettings = RunSettings
    module.SETTINGS = module.RunSettings(data_dir=str(module.DATA_DIR), epochs=module.EPOCHS, min_checkpoint_epoch=module.MIN_CHECKPOINT_EPOCH, seeds=module.SEEDS, n_tuned_total=module.N_TUNED_TOTAL, n_bo_new=module.N_BO_NEW, n_nsga_new=module.N_NSGA_NEW, nsga_population=module.NSGA_POPULATION, tuned_space=module.TUNED_SPACE, bo_space=module.BO_SPACE, nsga_space=module.NSGA_SPACE, lr_schedules=module.LR_SCHEDULES, basic_config=module.BASIC_CONFIG)

    def json_default(value: module.Any) -> module.Any:
        if isinstance(value, (module.np.integer,)):
            return int(value)
        if isinstance(value, (module.np.floating,)):
            return float(value)
        if isinstance(value, module.np.ndarray):
            return value.tolist()
        if isinstance(value, module.Path):
            return str(value)
        raise TypeError(f'Unsupported JSON value: {type(value)}')
    module.json_default = json_default

    def save_json(path: module.Path, payload: module.Any) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open('w', encoding='utf-8') as handle:
            module.json.dump(payload, handle, ensure_ascii=False, indent=2, default=module.json_default)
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

    def config_signature(config: module.Dict[str, module.Any]) -> str:
        text = module.json.dumps(config, sort_keys=True, ensure_ascii=True)
        return module.hashlib.sha256(text.encode('utf-8')).hexdigest()[:16]
    module.config_signature = config_signature

    def contract_hash() -> str:
        text = module.json.dumps(module.asdict(module.SETTINGS), sort_keys=True, default=module.json_default)
        return module.hashlib.sha256(text.encode('utf-8')).hexdigest()
    module.contract_hash = contract_hash

    def seed_everything(seed: int) -> None:
        module.os.environ['PYTHONHASHSEED'] = str(seed)
        module.random.seed(seed)
        module.np.random.seed(seed)
        module.torch.manual_seed(seed)
        if module.torch.cuda.is_available():
            module.torch.cuda.manual_seed(seed)
            module.torch.cuda.manual_seed_all(seed)
        module.torch.backends.cudnn.benchmark = False
        module.torch.backends.cudnn.deterministic = True
    module.seed_everything = seed_everything

    def atomic_json(path: module.Path, payload: module.Any) -> None:
        temporary = path.with_suffix(path.suffix + '.tmp')
        module.save_json(temporary, payload)
        temporary.replace(path)
    module.atomic_json = atomic_json

    def validate_or_create_contract(run_root: module.Path) -> None:
        run_root.mkdir(parents=True, exist_ok=True)
        path = run_root / 'run_contract.json'
        current = {'contract_hash': module.contract_hash(), 'settings': module.asdict(module.SETTINGS), 'selection_policy': {'single_objective': 'maximum validation Accuracy; validation Macro-F1 tie-break; parameter count final tie-break', 'nsga_objectives': ['1 - validation Accuracy', '1 - validation Macro-F1', 'normalized parameter count'], 'nsga_final_choice': 'highest validation Accuracy on the first Pareto front; then highest Macro-F1; then smallest model'}}
        if path.exists():
            old = module.load_json(path)
            if old.get('contract_hash') != current['contract_hash']:
                raise RuntimeError('The experiment contract changed. Use a new --run-tag instead of mixing results.')
        else:
            module.save_json(path, current)
    module.validate_or_create_contract = validate_or_create_contract
    module.REQUIRED_FILES = {'train_x': 'train_images.npy', 'train_y': 'train_labels.npy', 'val_x': 'validation_images.npy', 'val_y': 'validation_labels.npy', 'test_x': 'test_images.npy', 'test_y': 'test_labels.npy'}

    def load_arrays(data_dir: module.Path) -> module.Dict[str, module.np.ndarray]:
        missing = [name for name in module.REQUIRED_FILES.values() if not (data_dir / name).exists()]
        if missing:
            raise FileNotFoundError('Missing data files: ' + ', '.join(missing))
        arrays: module.Dict[str, module.np.ndarray] = {}
        for (key, filename) in module.REQUIRED_FILES.items():
            array = module.np.load(data_dir / filename)
            arrays[key] = array.astype(module.np.float32 if key.endswith('x') else module.np.int64)
        for split in ('train', 'val', 'test'):
            x = arrays[f'{split}_x']
            y = arrays[f'{split}_y'].reshape(-1)
            if x.shape[0] != y.shape[0]:
                raise ValueError(f'{split}: X and y have different sample counts')
            if x.ndim == 3 and x.shape[1:] == (module.INPUT_LENGTH, 1):
                pass
            elif x.ndim == 2 and x.shape[1] == module.INPUT_LENGTH:
                arrays[f'{split}_x'] = x[:, :, None]
            else:
                raise ValueError(f'{split}: expected (N,10,1) or (N,10), got {x.shape}')
            if not set(module.np.unique(y)).issubset(set(range(module.NUM_CLASSES))):
                raise ValueError(f'{split}: labels must be encoded as 0..7')
            arrays[f'{split}_y'] = y
        expected_counts = {'train': 8000, 'val': 1000, 'test': 1000}
        for (split, expected) in expected_counts.items():
            if len(arrays[f'{split}_y']) != expected:
                raise ValueError(f"Expected the fixed 8:1:1 split ({expected_counts}), but {split} has {len(arrays[f'{split}_y'])} samples.")
        info_path = data_dir / 'normalization_info.json'
        if info_path.exists():
            normalization_info = module.load_json(info_path)
            if normalization_info.get('method') == 'minmax_0_1':
                for split in ('train', 'val', 'test'):
                    arrays[f'{split}_x'] = 2.0 * arrays[f'{split}_x'] - 1.0
        return arrays
    module.load_arrays = load_arrays

    def write_data_manifest(data_dir: module.Path, arrays: module.Dict[str, module.np.ndarray], output: module.Path) -> None:
        manifest: module.Dict[str, module.Any] = {'data_dir': str(data_dir), 'normalization': 'Source NPY files use training-fitted [0,1] min-max scaling; this script converts every split in memory to [-1,1] without overwriting the source files.', 'files': {}, 'splits': {}}
        for (key, filename) in module.REQUIRED_FILES.items():
            path = data_dir / filename
            manifest['files'][filename] = {'sha256': module.sha256_file(path), 'bytes': path.stat().st_size, 'shape': list(arrays[key].shape), 'dtype': str(arrays[key].dtype)}
        for split in ('train', 'val', 'test'):
            y = arrays[f'{split}_y']
            manifest['splits'][split] = {'n': int(len(y)), 'class_counts': {module.LABEL_NAMES[i]: int(module.np.sum(y == i)) for i in range(module.NUM_CLASSES)}}
        info_path = data_dir / 'normalization_info.json'
        if info_path.exists():
            manifest['normalization_info_sha256'] = module.sha256_file(info_path)
            manifest['normalization_info'] = module.load_json(info_path)
        module.save_json(output, manifest)
    module.write_data_manifest = write_data_manifest

    class SequenceDataset(module.Dataset):

        def __init__(self, x: module.np.ndarray, y: module.np.ndarray):
            self.x = module.torch.from_numpy(module.np.transpose(x, (0, 2, 1)).astype(module.np.float32))
            self.y = module.torch.from_numpy(y.astype(module.np.int64))

        def __len__(self) -> int:
            return len(self.y)

        def __getitem__(self, index: int) -> module.Tuple[module.torch.Tensor, module.torch.Tensor]:
            return (self.x[index], self.y[index])
    module.SequenceDataset = SequenceDataset

    def make_loader(x: module.np.ndarray, y: module.np.ndarray, batch_size: int, shuffle: bool, seed: int) -> module.DataLoader:
        generator = module.torch.Generator()
        generator.manual_seed(seed)
        return module.DataLoader(module.SequenceDataset(x, y), batch_size=batch_size, shuffle=shuffle, generator=generator if shuffle else None, num_workers=0, pin_memory=module.torch.cuda.is_available(), drop_last=False)
    module.make_loader = make_loader

    class CommonCNN(module.nn.Module):

        def __init__(self, config: module.Dict[str, module.Any]):
            super().__init__()
            filters = int(config['conv1_filters'])
            kernel_size = int(config['kernel_size'])
            hidden = int(config['dense_hidden_units'])
            dropout = float(config['dropout'])
            self.conv = module.nn.Conv1d(in_channels=1, out_channels=filters, kernel_size=kernel_size, stride=1, padding=kernel_size // 2)
            self.pool = module.nn.MaxPool1d(kernel_size=2, stride=2, ceil_mode=True)
            self.fc1 = module.nn.Linear(filters * 5, hidden)
            self.dropout = module.nn.Dropout(dropout) if dropout > 0 else module.nn.Identity()
            self.fc2 = module.nn.Linear(hidden, module.NUM_CLASSES)

        def forward(self, x: module.torch.Tensor) -> module.torch.Tensor:
            x = module.torch.relu(self.conv(x))
            x = self.pool(x)
            x = module.torch.flatten(x, 1)
            x = module.torch.relu(self.fc1(x))
            x = self.dropout(x)
            return self.fc2(x)
    module.CommonCNN = CommonCNN

    def count_parameters_from_config(config: module.Dict[str, module.Any]) -> int:
        filters = int(config['conv1_filters'])
        kernel = int(config['kernel_size'])
        hidden = int(config['dense_hidden_units'])
        conv = filters * kernel + filters
        fc1 = filters * 5 * hidden + hidden
        fc2 = hidden * module.NUM_CLASSES + module.NUM_CLASSES
        return int(conv + fc1 + fc2)
    module.count_parameters_from_config = count_parameters_from_config
    module.MAX_PARAMETER_COUNT = max((module.count_parameters_from_config({**module.BASIC_CONFIG, 'conv1_filters': filters, 'kernel_size': kernel, 'dense_hidden_units': hidden}) for filters in module.NSGA_SPACE['conv1_filters'] for kernel in module.NSGA_SPACE['kernel_size'] for hidden in module.NSGA_SPACE['dense_hidden_units']))

    def build_optimizer_and_scheduler(model: module.nn.Module, config: module.Dict[str, module.Any]) -> module.Tuple[module.torch.optim.Optimizer, module.torch.optim.lr_scheduler.LambdaLR]:
        (lr1, lr2, lr3, lr4) = module.LR_SCHEDULES[str(config['lr_schedule'])]
        weight_decay = float(config['weight_decay'])
        if config['optimizer_type'] == 'adamw':
            optimizer = module.torch.optim.AdamW(model.parameters(), lr=lr1, weight_decay=weight_decay)
        else:
            optimizer = module.torch.optim.Adam(model.parameters(), lr=lr1, weight_decay=weight_decay)
        plateau = int(config['plateau_start_epoch'])

        def multiplier(epoch: int) -> float:
            if epoch < 20:
                lr = lr1
            elif epoch < 35:
                lr = lr2
            elif epoch < plateau:
                lr = lr3
            else:
                lr = lr4
            return lr / lr1
        scheduler = module.torch.optim.lr_scheduler.LambdaLR(optimizer, multiplier)
        return (optimizer, scheduler)
    module.build_optimizer_and_scheduler = build_optimizer_and_scheduler

    @module.torch.no_grad()
    def predict(model: module.nn.Module, loader: module.DataLoader, device: module.torch.device, criterion: module.nn.Module) -> module.Dict[str, module.Any]:
        model.eval()
        total_loss = 0.0
        y_true_parts: module.List[module.np.ndarray] = []
        y_pred_parts: module.List[module.np.ndarray] = []
        probability_parts: module.List[module.np.ndarray] = []
        for (x_batch, y_batch) in loader:
            x_batch = x_batch.to(device, non_blocking=True)
            y_batch = y_batch.to(device, non_blocking=True)
            logits = model(x_batch)
            total_loss += float(criterion(logits, y_batch).item()) * len(y_batch)
            probability = module.torch.softmax(logits, dim=1)
            y_true_parts.append(y_batch.cpu().numpy())
            y_pred_parts.append(module.torch.argmax(logits, dim=1).cpu().numpy())
            probability_parts.append(probability.cpu().numpy())
        y_true = module.np.concatenate(y_true_parts)
        y_pred = module.np.concatenate(y_pred_parts)
        probabilities = module.np.concatenate(probability_parts)
        return {'loss': total_loss / len(loader.dataset), 'y_true': y_true, 'y_pred': y_pred, 'probabilities': probabilities, 'accuracy': module.accuracy_score(y_true, y_pred), 'macro_f1': module.f1_score(y_true, y_pred, average='macro', zero_division=0)}
    module.predict = predict

    def train_configuration(config: module.Dict[str, module.Any], arrays: module.Dict[str, module.np.ndarray], train_seed: int, device: module.torch.device, cache_dir: module.Path) -> module.Dict[str, module.Any]:
        signature = module.config_signature(config)
        result_path = cache_dir / signature / 'result.json'
        checkpoint_path = cache_dir / signature / 'best_model.pt'
        history_path = cache_dir / signature / 'history.csv'
        if result_path.exists() and checkpoint_path.exists() and history_path.exists():
            return module.load_json(result_path)
        target_dir = result_path.parent
        target_dir.mkdir(parents=True, exist_ok=True)
        module.seed_everything(train_seed)
        batch_size = int(config['batch_size'])
        train_loader = module.make_loader(arrays['train_x'], arrays['train_y'], batch_size, True, train_seed)
        val_loader = module.make_loader(arrays['val_x'], arrays['val_y'], batch_size, False, train_seed)
        model = module.CommonCNN(config).to(device)
        (optimizer, scheduler) = module.build_optimizer_and_scheduler(model, config)
        criterion = module.nn.CrossEntropyLoss()
        best_state: module.Dict[str, module.torch.Tensor] | None = None
        best_epoch = 0
        best_val_f1 = -module.math.inf
        best_val_accuracy = -module.math.inf
        best_val_loss = module.math.inf
        history_rows: module.List[module.Dict[str, module.Any]] = []
        start_time = module.time.perf_counter()
        for epoch in range(1, module.EPOCHS + 1):
            model.train()
            train_loss_sum = 0.0
            train_true: module.List[module.np.ndarray] = []
            train_pred: module.List[module.np.ndarray] = []
            for (x_batch, y_batch) in train_loader:
                x_batch = x_batch.to(device, non_blocking=True)
                y_batch = y_batch.to(device, non_blocking=True)
                optimizer.zero_grad(set_to_none=True)
                logits = model(x_batch)
                loss = criterion(logits, y_batch)
                loss.backward()
                module.torch.nn.utils.clip_grad_norm_(model.parameters(), float(config['clipnorm']))
                optimizer.step()
                train_loss_sum += float(loss.item()) * len(y_batch)
                train_true.append(y_batch.detach().cpu().numpy())
                train_pred.append(module.torch.argmax(logits, dim=1).detach().cpu().numpy())
            scheduler.step()
            train_y = module.np.concatenate(train_true)
            train_p = module.np.concatenate(train_pred)
            val = module.predict(model, val_loader, device, criterion)
            current_lr = float(optimizer.param_groups[0]['lr'])
            history_rows.append({'epoch': epoch, 'learning_rate': current_lr, 'train_loss': train_loss_sum / len(train_loader.dataset), 'train_accuracy': module.accuracy_score(train_y, train_p), 'train_macro_f1': module.f1_score(train_y, train_p, average='macro', zero_division=0), 'val_loss': val['loss'], 'val_accuracy': val['accuracy'], 'val_macro_f1': val['macro_f1']})
            eligible = epoch >= module.MIN_CHECKPOINT_EPOCH
            better_f1 = val['macro_f1'] > best_val_f1 + 1e-12
            tied_f1 = abs(val['macro_f1'] - best_val_f1) <= 1e-12
            better_accuracy = val['accuracy'] > best_val_accuracy + 1e-12
            tied_accuracy = abs(val['accuracy'] - best_val_accuracy) <= 1e-12
            better_loss = val['loss'] < best_val_loss
            if eligible and (better_f1 or (tied_f1 and better_accuracy) or (tied_f1 and tied_accuracy and better_loss)):
                best_state = module.copy.deepcopy(model.state_dict())
                best_epoch = epoch
                best_val_f1 = float(val['macro_f1'])
                best_val_accuracy = float(val['accuracy'])
                best_val_loss = float(val['loss'])
        elapsed = module.time.perf_counter() - start_time
        if best_state is None:
            raise RuntimeError('No checkpoint was selected')
        module.torch.save({'state_dict': best_state, 'config': config, 'train_seed': train_seed, 'best_epoch': best_epoch}, checkpoint_path)
        module.pd.DataFrame(history_rows).to_csv(history_path, index=False, encoding='utf-8-sig')
        result = {'signature': signature, 'config': config, 'train_seed': train_seed, 'best_epoch': best_epoch, 'val_accuracy': best_val_accuracy, 'val_macro_f1': best_val_f1, 'val_loss': best_val_loss, 'parameter_count': module.count_parameters_from_config(config), 'normalized_parameter_count': module.count_parameters_from_config(config) / module.MAX_PARAMETER_COUNT, 'training_seconds': elapsed, 'checkpoint_path': str(checkpoint_path), 'history_path': str(history_path)}
        module.atomic_json(result_path, result)
        return result
    module.train_configuration = train_configuration

    def candidate_sort_key(candidate: module.Dict[str, module.Any]) -> module.Tuple[float, float, int]:
        return (-float(candidate['val_accuracy']), -float(candidate['val_macro_f1']), int(candidate['parameter_count']))
    module.candidate_sort_key = candidate_sort_key

    def select_single_objective(candidates: module.Sequence[module.Dict[str, module.Any]]) -> module.Dict[str, module.Any]:
        return dict(sorted(candidates, key=module.candidate_sort_key)[0])
    module.select_single_objective = select_single_objective

    def random_config(rng: module.random.Random, space: module.Dict[str, module.List[module.Any]]) -> module.Dict[str, module.Any]:
        return {key: rng.choice(values) for (key, values) in space.items()}
    module.random_config = random_config

    def unique_by_signature(candidates: module.Iterable[module.Dict[str, module.Any]]) -> module.List[module.Dict[str, module.Any]]:
        unique: module.Dict[str, module.Dict[str, module.Any]] = {}
        for candidate in candidates:
            signature = str(candidate['signature'])
            if signature not in unique or module.candidate_sort_key(candidate) < module.candidate_sort_key(unique[signature]):
                unique[signature] = dict(candidate)
        return list(unique.values())
    module.unique_by_signature = unique_by_signature

    def export_candidates(candidates: module.Sequence[module.Dict[str, module.Any]], path: module.Path, origin: str) -> None:
        rows = []
        for candidate in candidates:
            row = {'origin': origin, 'signature': candidate['signature'], 'val_accuracy': candidate['val_accuracy'], 'val_macro_f1': candidate['val_macro_f1'], 'val_loss': candidate['val_loss'], 'parameter_count': candidate['parameter_count'], 'normalized_parameter_count': candidate['normalized_parameter_count'], 'best_epoch': candidate['best_epoch'], 'training_seconds': candidate['training_seconds']}
            row.update({f'param_{key}': value for (key, value) in candidate['config'].items()})
            rows.append(row)
        module.pd.DataFrame(rows).to_csv(path, index=False, encoding='utf-8-sig')
    module.export_candidates = export_candidates

    def run_tuned_stage(basic: module.Dict[str, module.Any], arrays: module.Dict[str, module.np.ndarray], outer_seed: int, device: module.torch.device, seed_dir: module.Path) -> module.Tuple[module.List[module.Dict[str, module.Any]], module.Dict[str, module.Any]]:
        cache_dir = seed_dir / 'candidate_cache'
        candidates: module.List[module.Dict[str, module.Any]] = [basic]
        rng = module.random.Random(outer_seed + 1000)
        seen = {basic['signature']}
        while len(candidates) < module.N_TUNED_TOTAL:
            config = module.random_config(rng, module.TUNED_SPACE)
            signature = module.config_signature(config)
            if signature in seen:
                continue
            seen.add(signature)
            result = module.train_configuration(config, arrays, outer_seed, device, cache_dir)
            candidates.append(result)
            module.print(f"  Tuned {len(candidates):02d}/{module.N_TUNED_TOTAL}: val F1={result['val_macro_f1']:.6f}, ACC={result['val_accuracy']:.6f}")
        candidates = module.unique_by_signature(candidates)
        module.export_candidates(candidates, seed_dir / 'tuned_candidates.csv', 'tuned_pool')
        return (candidates, module.select_single_objective(candidates))
    module.run_tuned_stage = run_tuned_stage

    def add_single_history(study: module.optuna.Study, candidates: module.Sequence[module.Dict[str, module.Any]]) -> None:
        if any((trial.user_attrs.get('origin') == 'tuned_history' for trial in study.trials)):
            return
        for candidate in candidates:
            trial = module.optuna.trial.create_trial(params=candidate['config'], distributions=module.BO_DISTRIBUTIONS, value=1.0 - float(candidate['val_accuracy']), user_attrs={'origin': 'tuned_history', 'signature': candidate['signature'], 'val_accuracy': candidate['val_accuracy'], 'val_macro_f1': candidate['val_macro_f1'], 'result': candidate})
            study.add_trial(trial)
    module.add_single_history = add_single_history

    def run_bo_stage(tuned_candidates: module.Sequence[module.Dict[str, module.Any]], arrays: module.Dict[str, module.np.ndarray], outer_seed: int, device: module.torch.device, seed_dir: module.Path) -> module.Tuple[module.List[module.Dict[str, module.Any]], module.Dict[str, module.Any]]:
        db_path = (seed_dir / 'bo_study.sqlite3').as_posix()
        study = module.optuna.create_study(study_name=f'bo_seed_{outer_seed}', direction='minimize', sampler=module.optuna.samplers.TPESampler(seed=outer_seed + 2000, multivariate=True, n_startup_trials=0), storage=f'sqlite:///{db_path}', load_if_exists=True)
        module.add_single_history(study, tuned_candidates)
        complete_new = [trial for trial in study.trials if trial.state == module.optuna.trial.TrialState.COMPLETE and trial.user_attrs.get('origin') == 'bo_new']
        cache_dir = seed_dir / 'candidate_cache'
        while len(complete_new) < module.N_BO_NEW:
            trial = study.ask(fixed_distributions=module.BO_DISTRIBUTIONS)
            config = dict(trial.params)
            result = module.train_configuration(config, arrays, outer_seed, device, cache_dir)
            trial.set_user_attr('origin', 'bo_new')
            trial.set_user_attr('signature', result['signature'])
            trial.set_user_attr('val_accuracy', result['val_accuracy'])
            trial.set_user_attr('val_macro_f1', result['val_macro_f1'])
            trial.set_user_attr('result', result)
            study.tell(trial, 1.0 - float(result['val_accuracy']))
            complete_new.append(study.trials[-1])
            module.print(f"  BO {len(complete_new):02d}/{module.N_BO_NEW}: val F1={result['val_macro_f1']:.6f}, ACC={result['val_accuracy']:.6f}")
        bo_new = [dict(trial.user_attrs['result']) for trial in complete_new]
        pool = module.unique_by_signature(list(tuned_candidates) + bo_new)
        module.export_candidates(pool, seed_dir / 'bo_candidate_pool.csv', 'tuned_plus_bo')
        return (pool, module.select_single_objective(pool))
    module.run_bo_stage = run_bo_stage

    def add_multi_history(study: module.optuna.Study, candidates: module.Sequence[module.Dict[str, module.Any]]) -> None:
        if any((trial.user_attrs.get('origin') == 'bo_history' for trial in study.trials)):
            return
        for candidate in candidates:
            values = [1.0 - float(candidate['val_accuracy']), 1.0 - float(candidate['val_macro_f1']), float(candidate['normalized_parameter_count'])]
            trial = module.optuna.trial.create_trial(params=candidate['config'], distributions=module.NSGA_DISTRIBUTIONS, values=values, user_attrs={'origin': 'bo_history', 'signature': candidate['signature'], 'val_accuracy': candidate['val_accuracy'], 'val_macro_f1': candidate['val_macro_f1'], 'result': candidate})
            study.add_trial(trial)
    module.add_multi_history = add_multi_history

    def select_from_pareto(candidates: module.Sequence[module.Dict[str, module.Any]]) -> module.Dict[str, module.Any]:
        best_accuracy = max((float(candidate['val_accuracy']) for candidate in candidates))
        accuracy_pool = [candidate for candidate in candidates if abs(best_accuracy - float(candidate['val_accuracy'])) <= 1e-12]
        best_f1 = max((float(candidate['val_macro_f1']) for candidate in accuracy_pool))
        f1_pool = [candidate for candidate in accuracy_pool if abs(best_f1 - float(candidate['val_macro_f1'])) <= 1e-12]
        return dict(min(f1_pool, key=lambda item: int(item['parameter_count'])))
    module.select_from_pareto = select_from_pareto

    def run_nsga_stage(bo_pool: module.Sequence[module.Dict[str, module.Any]], arrays: module.Dict[str, module.np.ndarray], outer_seed: int, device: module.torch.device, seed_dir: module.Path) -> module.Tuple[module.List[module.Dict[str, module.Any]], module.Dict[str, module.Any]]:
        db_path = (seed_dir / 'nsga_study.sqlite3').as_posix()
        study = module.optuna.create_study(study_name=f'nsga_seed_{outer_seed}', directions=['minimize', 'minimize', 'minimize'], sampler=module.optuna.samplers.NSGAIISampler(seed=outer_seed + 3000, population_size=module.NSGA_POPULATION, crossover_prob=0.9, mutation_prob=None, swapping_prob=0.5), storage=f'sqlite:///{db_path}', load_if_exists=True)
        module.add_multi_history(study, bo_pool)
        complete_new = [trial for trial in study.trials if trial.state == module.optuna.trial.TrialState.COMPLETE and trial.user_attrs.get('origin') == 'nsga_new']
        cache_dir = seed_dir / 'candidate_cache'
        while len(complete_new) < module.N_NSGA_NEW:
            trial = study.ask(fixed_distributions=module.NSGA_DISTRIBUTIONS)
            config = dict(trial.params)
            result = module.train_configuration(config, arrays, outer_seed, device, cache_dir)
            values = [1.0 - float(result['val_accuracy']), 1.0 - float(result['val_macro_f1']), float(result['normalized_parameter_count'])]
            trial.set_user_attr('origin', 'nsga_new')
            trial.set_user_attr('signature', result['signature'])
            trial.set_user_attr('val_accuracy', result['val_accuracy'])
            trial.set_user_attr('val_macro_f1', result['val_macro_f1'])
            trial.set_user_attr('result', result)
            study.tell(trial, values)
            complete_new.append(study.trials[-1])
            module.print(f"  NSGA-II {len(complete_new):02d}/{module.N_NSGA_NEW}: val F1={result['val_macro_f1']:.6f}, ACC={result['val_accuracy']:.6f}, params={result['parameter_count']}")
        pareto_candidates = module.unique_by_signature([dict(trial.user_attrs['result']) for trial in study.best_trials if 'result' in trial.user_attrs])
        module.export_candidates(pareto_candidates, seed_dir / 'pareto_front.csv', 'pareto_front')
        return (pareto_candidates, module.select_from_pareto(pareto_candidates))
    module.run_nsga_stage = run_nsga_stage

    def full_metrics(y_true: module.np.ndarray, y_pred: module.np.ndarray, probabilities: module.np.ndarray) -> module.Dict[str, float]:
        metrics = {'accuracy': float(module.accuracy_score(y_true, y_pred)), 'macro_precision': float(module.precision_score(y_true, y_pred, average='macro', zero_division=0)), 'macro_recall': float(module.recall_score(y_true, y_pred, average='macro', zero_division=0)), 'macro_f1': float(module.f1_score(y_true, y_pred, average='macro', zero_division=0))}
        binary = module.label_binarize(y_true, classes=module.np.arange(module.NUM_CLASSES))
        try:
            metrics['macro_auc_ovr'] = float(module.roc_auc_score(binary, probabilities, average='macro', multi_class='ovr'))
            metrics['micro_auc_ovr'] = float(module.roc_auc_score(binary, probabilities, average='micro', multi_class='ovr'))
        except ValueError:
            metrics['macro_auc_ovr'] = float('nan')
            metrics['micro_auc_ovr'] = float('nan')
        return metrics
    module.full_metrics = full_metrics

    def evaluate_selected_stage(stage_name: str, candidate: module.Dict[str, module.Any], arrays: module.Dict[str, module.np.ndarray], outer_seed: int, device: module.torch.device, seed_dir: module.Path) -> module.Dict[str, module.Any]:
        stage_dir = seed_dir / 'selected_models' / stage_name
        metrics_path = stage_dir / 'metrics.json'
        if metrics_path.exists():
            return module.load_json(metrics_path)
        stage_dir.mkdir(parents=True, exist_ok=True)
        checkpoint = module.torch.load(candidate['checkpoint_path'], map_location=device, weights_only=True)
        model = module.CommonCNN(candidate['config']).to(device)
        model.load_state_dict(checkpoint['state_dict'])
        criterion = module.nn.CrossEntropyLoss()
        split_results: module.Dict[str, module.Any] = {}
        prediction_rows: module.List[module.pd.DataFrame] = []
        for (split, prefix) in (('train', 'train'), ('val', 'validation'), ('test', 'test')):
            loader = module.make_loader(arrays[f'{split}_x'], arrays[f'{split}_y'], int(candidate['config']['batch_size']), False, outer_seed)
            result = module.predict(model, loader, device, criterion)
            split_results[prefix] = {'loss': float(result['loss']), **module.full_metrics(result['y_true'], result['y_pred'], result['probabilities'])}
            if split == 'test':
                frame = module.pd.DataFrame({'sample_id': [f'test_{index:04d}' for index in range(len(result['y_true']))], 'y_true': result['y_true'], 'y_pred': result['y_pred'], 'true_label': [module.LABEL_NAMES[int(value)] for value in result['y_true']], 'predicted_label': [module.LABEL_NAMES[int(value)] for value in result['y_pred']]})
                for (class_index, label) in enumerate(module.LABEL_NAMES):
                    frame[f'p_{label}'] = result['probabilities'][:, class_index]
                prediction_rows.append(frame)
        module.shutil.copy2(candidate['checkpoint_path'], stage_dir / 'best_model.pt')
        module.shutil.copy2(candidate['history_path'], stage_dir / 'history.csv')
        prediction_rows[0].to_csv(stage_dir / 'test_predictions.csv', index=False, encoding='utf-8-sig')
        payload = {'stage': stage_name, 'outer_seed': outer_seed, 'config': candidate['config'], 'signature': candidate['signature'], 'best_epoch': candidate['best_epoch'], 'parameter_count': candidate['parameter_count'], 'validation_selection': {'accuracy': candidate['val_accuracy'], 'macro_f1': candidate['val_macro_f1'], 'loss': candidate['val_loss']}, 'metrics': split_results}
        module.atomic_json(metrics_path, payload)
        return payload
    module.evaluate_selected_stage = evaluate_selected_stage
    module.STAGE_ORDER = ['Basic_CNN', 'Tuned_CNN', 'BO_CNN', 'NSGAII_BO_CNN']

    def run_one_seed(outer_seed: int, arrays: module.Dict[str, module.np.ndarray], device: module.torch.device, run_root: module.Path) -> None:
        module.print(f'\n========== Independent seed {outer_seed} ==========')
        seed_dir = run_root / f'seed_{outer_seed}'
        seed_dir.mkdir(parents=True, exist_ok=True)
        cache_dir = seed_dir / 'candidate_cache'
        module.print('[1/4] Basic CNN')
        basic = module.train_configuration(module.BASIC_CONFIG, arrays, outer_seed, device, cache_dir)
        module.evaluate_selected_stage('Basic_CNN', basic, arrays, outer_seed, device, seed_dir)
        module.print('[2/4] Tuned-CNN: constrained discrete random search')
        (tuned_pool, tuned_best) = module.run_tuned_stage(basic, arrays, outer_seed, device, seed_dir)
        module.evaluate_selected_stage('Tuned_CNN', tuned_best, arrays, outer_seed, device, seed_dir)
        module.print('[3/4] BO-CNN: TPE initialized with Tuned history')
        (bo_pool, bo_best) = module.run_bo_stage(tuned_pool, arrays, outer_seed, device, seed_dir)
        module.evaluate_selected_stage('BO_CNN', bo_best, arrays, outer_seed, device, seed_dir)
        module.print('[4/4] NSGA-II-BO-CNN: BO history initializes NSGA-II')
        (_, final_best) = module.run_nsga_stage(bo_pool, arrays, outer_seed, device, seed_dir)
        module.evaluate_selected_stage('NSGAII_BO_CNN', final_best, arrays, outer_seed, device, seed_dir)
    module.run_one_seed = run_one_seed

    def aggregate_results(run_root: module.Path, seeds: module.Sequence[int]) -> None:
        rows: module.List[module.Dict[str, module.Any]] = []
        for seed in seeds:
            for stage in module.STAGE_ORDER:
                path = run_root / f'seed_{seed}' / 'selected_models' / stage / 'metrics.json'
                if not path.exists():
                    continue
                payload = module.load_json(path)
                for (split, metrics) in payload['metrics'].items():
                    row = {'seed': seed, 'stage': stage, 'split': split, 'parameter_count': payload['parameter_count'], 'best_epoch': payload['best_epoch']}
                    row.update(metrics)
                    rows.append(row)
        raw = module.pd.DataFrame(rows)
        raw.to_csv(run_root / 'all_seed_metrics.csv', index=False, encoding='utf-8-sig')
        if raw.empty:
            return
        summary_rows: module.List[module.Dict[str, module.Any]] = []
        metric_names = ['accuracy', 'macro_precision', 'macro_recall', 'macro_f1', 'macro_auc_ovr', 'micro_auc_ovr', 'loss']
        for ((stage, split), group) in raw.groupby(['stage', 'split'], sort=False):
            summary: module.Dict[str, module.Any] = {'stage': stage, 'split': split, 'n': len(group)}
            for metric in metric_names:
                values = group[metric].astype(float).to_numpy()
                mean = float(module.np.nanmean(values))
                sd = float(module.np.nanstd(values, ddof=1)) if len(values) > 1 else float('nan')
                half_width = 1.96 * sd / module.math.sqrt(len(values)) if len(values) > 1 else float('nan')
                summary[f'{metric}_mean'] = mean
                summary[f'{metric}_sd'] = sd
                summary[f'{metric}_ci95_low'] = mean - half_width
                summary[f'{metric}_ci95_high'] = mean + half_width
            summary['parameter_count_mean'] = float(group['parameter_count'].mean())
            summary_rows.append(summary)
        summary_df = module.pd.DataFrame(summary_rows)
        summary_df.to_csv(run_root / 'summary_mean_sd_ci.csv', index=False, encoding='utf-8-sig')
        test_table = summary_df[summary_df['split'] == 'test'].copy()
        test_table['stage'] = module.pd.Categorical(test_table['stage'], module.STAGE_ORDER, ordered=True)
        test_table = test_table.sort_values('stage')
        test_table.to_csv(run_root / 'paper_table_four_stage.csv', index=False, encoding='utf-8-sig')
    module.aggregate_results = aggregate_results

    def parse_args() -> module.argparse.Namespace:
        parser = module.argparse.ArgumentParser()
        parser.add_argument('--run-tag', default='formal_v2', help='Use a new tag whenever the experiment contract changes.')
        parser.add_argument('--seeds', type=int, nargs='*', default=module.SEEDS, help='Default: 42 52 62 72 82')
        parser.add_argument('--device', choices=['auto', 'cpu', 'cuda'], default='auto')
        return parser.parse_args()
    module.parse_args = parse_args

    def main() -> None:
        args = module.parse_args()
        if args.device == 'cuda' and (not module.torch.cuda.is_available()):
            raise RuntimeError('CUDA was requested but is not available')
        device = module.torch.device('cuda' if args.device == 'cuda' or (args.device == 'auto' and module.torch.cuda.is_available()) else 'cpu')
        run_root = module.OUTPUT_ROOT / args.run_tag
        module.validate_or_create_contract(run_root)
        arrays = module.load_arrays(module.DATA_DIR)
        module.write_data_manifest(module.DATA_DIR, arrays, run_root / 'data_manifest.json')
        module.save_json(run_root / 'environment.json', {'device': str(device), 'gpu': module.torch.cuda.get_device_name(0) if device.type == 'cuda' else None, 'torch': module.torch.__version__, 'numpy': module.np.__version__, 'pandas': module.pd.__version__, 'optuna': module.optuna.__version__})
        module.print(f'Device: {device}')
        module.print(f'Data: {module.DATA_DIR}')
        module.print(f'Output: {run_root}')
        for seed in args.seeds:
            module.run_one_seed(int(seed), arrays, device, run_root)
            module.aggregate_results(run_root, args.seeds)
        module.aggregate_results(run_root, args.seeds)
        module.print('\nFour-stage experiment completed.')
        module.print(f"Summary: {run_root / 'paper_table_four_stage.csv'}")
    module.main = main
    return module

def build_grouped_data():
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
    import pandas as pd
    module.pd = pd
    from scipy.stats import t as student_t
    module.student_t = student_t
    from sklearn.model_selection import StratifiedGroupKFold
    module.StratifiedGroupKFold = StratifiedGroupKFold
    module.SCRIPT_DIR = module.Path(module.__file__).resolve().parent
    module.FOUR_STAGE_SCRIPT = module.SCRIPT_DIR / 'models.py'
    module.DATA_DIR = _Path(module.__file__).resolve().parent / 'S1_Data' / 'source_arrays'
    module.OUTPUT_ROOT = module.SCRIPT_DIR / 'results_repeated_split' / 'formal_v1'
    module.FIXED_SPLIT_ROOT = module.SCRIPT_DIR / 'results_four_stage' / 'formal_v2'
    module.RUNS: module.List[module.Tuple[int, int]] = [(101, 42), (202, 52), (303, 62), (404, 72), (505, 82)]
    module.NUM_CLASSES = 8
    module.LABEL_NAMES = ['E2', 'E3', 'E4', 'E5', 'E6', 'E7', 'E8', 'E9']
    module.four_stage = build_single_cnn()

    def save_json(path: module.Path, payload: module.Any) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open('w', encoding='utf-8') as handle:
            module.json.dump(payload, handle, ensure_ascii=False, indent=2)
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

    def load_stored_complete_dataset() -> module.Dict[str, module.Any]:
        required = ['train_images.npy', 'train_labels.npy', 'validation_images.npy', 'validation_labels.npy', 'test_images.npy', 'test_labels.npy', 'normalization_info.json']
        missing = [name for name in required if not (module.DATA_DIR / name).exists()]
        if missing:
            raise FileNotFoundError('Missing source files: ' + ', '.join(missing))
        blocks_x: module.List[module.np.ndarray] = []
        blocks_y: module.List[module.np.ndarray] = []
        sample_ids: module.List[str] = []
        file_hashes: module.Dict[str, str] = {}
        split_files = [('train', 'train_images.npy', 'train_labels.npy'), ('validation', 'validation_images.npy', 'validation_labels.npy'), ('test', 'test_images.npy', 'test_labels.npy')]
        for (split_name, x_name, y_name) in split_files:
            x = module.np.load(module.DATA_DIR / x_name).astype(module.np.float32)
            y = module.np.load(module.DATA_DIR / y_name).astype(module.np.int64).reshape(-1)
            if x.ndim == 2 and x.shape[1] == 10:
                x = x[:, :, None]
            if x.ndim != 3 or x.shape[1:] != (10, 1):
                raise ValueError(f'Unexpected feature shape in {x_name}: {x.shape}')
            if len(x) != len(y):
                raise ValueError(f'Feature/label count mismatch in {split_name}')
            blocks_x.append(x)
            blocks_y.append(y)
            sample_ids.extend((f'{split_name}_{index:05d}' for index in range(len(y))))
            file_hashes[x_name] = module.sha256_file(module.DATA_DIR / x_name)
            file_hashes[y_name] = module.sha256_file(module.DATA_DIR / y_name)
        x_stored = module.np.concatenate(blocks_x, axis=0)
        y = module.np.concatenate(blocks_y, axis=0)
        if len(y) != 10000:
            raise ValueError(f'Expected 10,000 samples, found {len(y)}')
        normalization = module.load_json(module.DATA_DIR / 'normalization_info.json')
        if normalization.get('method') != 'minmax_0_1':
            raise ValueError('This script expects the supplied files to use minmax_0_1 normalization.')
        if normalization.get('fit_on') != 'train_images.npy':
            raise ValueError('normalization_info.json does not identify train-only fitting')
        feature_min = module.np.asarray(normalization['feature_min'], dtype=module.np.float32)
        feature_max = module.np.asarray(normalization['feature_max'], dtype=module.np.float32)
        if feature_min.shape != (1, 10, 1) or feature_max.shape != (1, 10, 1):
            raise ValueError('Unexpected feature_min/feature_max shape')
        old_range = feature_max - feature_min
        if module.np.any(old_range <= 0):
            raise ValueError('Source normalization contains a non-positive feature range')
        x_raw = x_stored * old_range + feature_min
        return {'x_stored': x_stored, 'x_raw': x_raw.astype(module.np.float32), 'y': y, 'sample_ids': module.np.asarray(sample_ids, dtype=object), 'source_file_hashes': file_hashes, 'normalization_info_sha256': module.sha256_file(module.DATA_DIR / 'normalization_info.json')}
    module.load_stored_complete_dataset = load_stored_complete_dataset

    def exact_feature_groups(x_stored: module.np.ndarray) -> module.np.ndarray:
        flat = module.np.ascontiguousarray(x_stored.reshape(len(x_stored), -1))
        row_dtype = module.np.dtype((module.np.void, flat.dtype.itemsize * flat.shape[1]))
        row_view = flat.view(row_dtype).reshape(-1)
        (_, groups) = module.np.unique(row_view, return_inverse=True)
        return groups.astype(module.np.int64)
    module.exact_feature_groups = exact_feature_groups

    def create_grouped_811_split(y: module.np.ndarray, groups: module.np.ndarray, split_seed: int) -> module.Tuple[module.np.ndarray, module.np.ndarray, module.np.ndarray, module.np.ndarray]:
        splitter = module.StratifiedGroupKFold(n_splits=10, shuffle=True, random_state=split_seed)
        dummy_x = module.np.zeros((len(y), 1), dtype=module.np.float32)
        folds = [held_out for (_, held_out) in splitter.split(dummy_x, y, groups)]
        if len(folds) != 10:
            raise RuntimeError('Expected ten folds')
        test_fold = split_seed % 10
        validation_fold = (test_fold + 1) % 10
        test_indices = module.np.sort(folds[test_fold])
        validation_indices = module.np.sort(folds[validation_fold])
        held_out = module.np.zeros(len(y), dtype=bool)
        held_out[test_indices] = True
        held_out[validation_indices] = True
        train_indices = module.np.flatnonzero(~held_out)
        fold_assignment = module.np.full(len(y), -1, dtype=module.np.int64)
        for (fold_index, indices) in enumerate(folds):
            fold_assignment[indices] = fold_index
        if len(module.np.intersect1d(train_indices, validation_indices)):
            raise RuntimeError('Train/validation index overlap')
        if len(module.np.intersect1d(train_indices, test_indices)):
            raise RuntimeError('Train/test index overlap')
        if len(module.np.intersect1d(validation_indices, test_indices)):
            raise RuntimeError('Validation/test index overlap')
        if len(train_indices) + len(validation_indices) + len(test_indices) != len(y):
            raise RuntimeError('Split does not cover every sample exactly once')
        group_sets = [set(groups[train_indices].tolist()), set(groups[validation_indices].tolist()), set(groups[test_indices].tolist())]
        if group_sets[0] & group_sets[1] or group_sets[0] & group_sets[2] or group_sets[1] & group_sets[2]:
            raise RuntimeError('An exact duplicate group crosses splits')
        return (train_indices, validation_indices, test_indices, fold_assignment)
    module.create_grouped_811_split = create_grouped_811_split

    def scale_from_training_only(x_raw: module.np.ndarray, train_indices: module.np.ndarray, validation_indices: module.np.ndarray, test_indices: module.np.ndarray) -> module.Tuple[module.Dict[str, module.np.ndarray], module.Dict[str, module.Any]]:
        train_raw = x_raw[train_indices]
        feature_min = module.np.min(train_raw, axis=0, keepdims=True)
        feature_max = module.np.max(train_raw, axis=0, keepdims=True)
        feature_range = feature_max - feature_min
        constant_mask = feature_range <= 0
        safe_range = module.np.where(constant_mask, 1.0, feature_range)

        def transform(indices: module.np.ndarray) -> module.np.ndarray:
            return (2.0 * (x_raw[indices] - feature_min) / safe_range - 1.0).astype(module.np.float32)
        arrays = {'train_x': transform(train_indices), 'val_x': transform(validation_indices), 'test_x': transform(test_indices)}
        scaler = {'method': 'training-only per-feature min-max to [-1,1]', 'feature_min': feature_min.tolist(), 'feature_max': feature_max.tolist(), 'constant_feature_mask': constant_mask.tolist(), 'validation_below_minus_one': int(module.np.sum(arrays['val_x'] < -1.0)), 'validation_above_plus_one': int(module.np.sum(arrays['val_x'] > 1.0)), 'test_below_minus_one': int(module.np.sum(arrays['test_x'] < -1.0)), 'test_above_plus_one': int(module.np.sum(arrays['test_x'] > 1.0))}
        return (arrays, scaler)
    module.scale_from_training_only = scale_from_training_only

    def class_counts(y: module.np.ndarray, indices: module.np.ndarray) -> module.Dict[str, int]:
        return {module.LABEL_NAMES[class_id]: int(module.np.sum(y[indices] == class_id)) for class_id in range(module.NUM_CLASSES)}
    module.class_counts = class_counts

    def prepare_one_split(complete: module.Dict[str, module.Any], groups: module.np.ndarray, split_seed: int, train_seed: int, run_dir: module.Path) -> module.Tuple[module.Dict[str, module.np.ndarray], module.np.ndarray]:
        split_dir = run_dir / 'split_protocol'
        split_dir.mkdir(parents=True, exist_ok=True)
        indices_path = split_dir / 'split_indices.csv'
        scaler_path = split_dir / 'scaler.json'
        metadata_path = split_dir / 'split_metadata.json'
        (train_indices, validation_indices, test_indices, fold_assignment) = module.create_grouped_811_split(complete['y'], groups, split_seed)
        (scaled, scaler) = module.scale_from_training_only(complete['x_raw'], train_indices, validation_indices, test_indices)
        arrays = {'train_x': scaled['train_x'], 'train_y': complete['y'][train_indices].astype(module.np.int64), 'val_x': scaled['val_x'], 'val_y': complete['y'][validation_indices].astype(module.np.int64), 'test_x': scaled['test_x'], 'test_y': complete['y'][test_indices].astype(module.np.int64)}
        role = module.np.full(len(complete['y']), 'train', dtype=object)
        role[validation_indices] = 'validation'
        role[test_indices] = 'test'
        index_frame = module.pd.DataFrame({'global_index': module.np.arange(len(complete['y']), dtype=module.np.int64), 'source_sample_id': complete['sample_ids'], 'label_id': complete['y'], 'label': [module.LABEL_NAMES[int(value)] for value in complete['y']], 'exact_feature_group': groups, 'fold': fold_assignment, 'role': role})
        index_frame.to_csv(indices_path, index=False, encoding='utf-8-sig')
        module.save_json(scaler_path, scaler)
        (unique_groups, group_sizes) = module.np.unique(groups, return_counts=True)
        label_conflict_groups = 0
        for group_id in unique_groups:
            if len(module.np.unique(complete['y'][groups == group_id])) > 1:
                label_conflict_groups += 1
        metadata = {'split_seed': split_seed, 'train_search_seed': train_seed, 'method': 'StratifiedGroupKFold with 10 folds; 8 train, 1 validation, 1 test', 'group_definition': 'byte-identical rows in the stored ten-feature float32 arrays', 'counts': {'train': int(len(train_indices)), 'validation': int(len(validation_indices)), 'test': int(len(test_indices))}, 'class_counts': {'train': module.class_counts(complete['y'], train_indices), 'validation': module.class_counts(complete['y'], validation_indices), 'test': module.class_counts(complete['y'], test_indices)}, 'exact_feature_groups': int(len(unique_groups)), 'duplicate_groups': int(module.np.sum(group_sizes > 1)), 'largest_group': int(module.np.max(group_sizes)), 'label_conflict_groups': int(label_conflict_groups), 'group_overlap_train_validation': 0, 'group_overlap_train_test': 0, 'group_overlap_validation_test': 0}
        module.save_json(metadata_path, metadata)
        return (arrays, test_indices)
    module.prepare_one_split = prepare_one_split

    def attach_source_ids_to_predictions(run_dir: module.Path, test_indices: module.np.ndarray, complete: module.Dict[str, module.Any]) -> None:
        for stage in module.four_stage.STAGE_ORDER:
            path = run_dir / 'selected_models' / stage / 'test_predictions.csv'
            if not path.exists():
                continue
            frame = module.pd.read_csv(path)
            if len(frame) != len(test_indices):
                raise RuntimeError(f'Prediction count mismatch for {stage}')
            if 'global_index' in frame.columns:
                frame['global_index'] = test_indices
            else:
                frame.insert(1, 'global_index', test_indices)
            if 'source_sample_id' in frame.columns:
                frame['source_sample_id'] = complete['sample_ids'][test_indices]
            else:
                frame.insert(2, 'source_sample_id', complete['sample_ids'][test_indices])
            frame.to_csv(path, index=False, encoding='utf-8-sig')
    module.attach_source_ids_to_predictions = attach_source_ids_to_predictions
    module.METRIC_NAMES = ['accuracy', 'macro_precision', 'macro_recall', 'macro_f1', 'macro_auc_ovr', 'micro_auc_ovr', 'loss']

    def write_student_t_summary(result_root: module.Path) -> None:
        source = result_root / 'all_seed_metrics.csv'
        if not source.exists():
            return
        raw = module.pd.read_csv(source)
        rows: module.List[module.Dict[str, module.Any]] = []
        for ((stage, split), group) in raw.groupby(['stage', 'split'], sort=False):
            row: module.Dict[str, module.Any] = {'stage': stage, 'split': split, 'n': int(len(group))}
            for metric in module.METRIC_NAMES:
                values = group[metric].astype(float).to_numpy()
                mean = float(module.np.nanmean(values))
                if len(values) > 1:
                    sd = float(module.np.nanstd(values, ddof=1))
                    critical = float(module.student_t.ppf(0.975, df=len(values) - 1))
                    half_width = critical * sd / module.math.sqrt(len(values))
                else:
                    sd = float('nan')
                    critical = float('nan')
                    half_width = float('nan')
                row[f'{metric}_mean'] = mean
                row[f'{metric}_sd'] = sd
                row[f'{metric}_t_critical'] = critical
                row[f'{metric}_ci95_low'] = mean - half_width
                row[f'{metric}_ci95_high'] = mean + half_width
            row['parameter_count_mean'] = float(group['parameter_count'].mean())
            row['parameter_count_sd'] = float(group['parameter_count'].std(ddof=1)) if len(group) > 1 else float('nan')
            rows.append(row)
        summary = module.pd.DataFrame(rows)
        summary.to_csv(result_root / 'summary_mean_sd_student_t_ci.csv', index=False, encoding='utf-8-sig')
        paper = summary[summary['split'] == 'test'].copy()
        paper['stage'] = module.pd.Categorical(paper['stage'], categories=module.four_stage.STAGE_ORDER, ordered=True)
        paper.sort_values('stage').to_csv(result_root / 'paper_table_four_stage_student_t_ci.csv', index=False, encoding='utf-8-sig')
    module.write_student_t_summary = write_student_t_summary

    def write_repeated_split_contract(complete: module.Dict[str, module.Any], groups: module.np.ndarray) -> None:
        module.OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
        contract_path = module.OUTPUT_ROOT / 'repeated_split_contract.json'
        payload = {'source_data_dir': str(module.DATA_DIR), 'source_file_hashes': complete['source_file_hashes'], 'normalization_info_sha256': complete['normalization_info_sha256'], 'four_stage_script': str(module.FOUR_STAGE_SCRIPT), 'four_stage_script_sha256': module.sha256_file(module.FOUR_STAGE_SCRIPT), 'runs': [{'split_seed': split_seed, 'train_search_seed': train_seed} for (split_seed, train_seed) in module.RUNS], 'n_samples': int(len(complete['y'])), 'n_exact_feature_groups': int(len(module.np.unique(groups))), 'split_ratio': 'approximately 8:1:1; exact groups are never divided', 'normalization': 'inverse source [0,1] transform, then fit [-1,1] min-max on each new training split only', 'confidence_interval': 'two-sided Student-t, 95%, df=n-1'}
        if contract_path.exists():
            old = module.load_json(contract_path)
            if old != payload:
                raise RuntimeError('Repeated-split contract changed. Use a new output folder instead of mixing results.')
        else:
            module.save_json(contract_path, payload)
    module.write_repeated_split_contract = write_repeated_split_contract

    def main() -> None:
        complete = module.load_stored_complete_dataset()
        groups = module.exact_feature_groups(complete['x_stored'])
        module.write_repeated_split_contract(complete, groups)
        if (module.FIXED_SPLIT_ROOT / 'all_seed_metrics.csv').exists():
            module.write_student_t_summary(module.FIXED_SPLIT_ROOT)
            module.print('Fixed-split Student-t summary written to:', module.FIXED_SPLIT_ROOT / 'summary_mean_sd_student_t_ci.csv')
        device = module.four_stage.torch.device('cuda' if module.four_stage.torch.cuda.is_available() else 'cpu')
        module.print(f'Device: {device}')
        module.print(f'Repeated-split output: {module.OUTPUT_ROOT}')
        train_seeds: module.List[int] = []
        for (split_seed, train_seed) in module.RUNS:
            module.print(f'\n========== split_seed={split_seed}, train_search_seed={train_seed} ==========')
            run_dir = module.OUTPUT_ROOT / f'seed_{train_seed}'
            (arrays, test_indices) = module.prepare_one_split(complete, groups, split_seed, train_seed, run_dir)
            module.four_stage.run_one_seed(train_seed, arrays, device, module.OUTPUT_ROOT)
            module.attach_source_ids_to_predictions(run_dir, test_indices, complete)
            train_seeds.append(train_seed)
            module.four_stage.aggregate_results(module.OUTPUT_ROOT, train_seeds)
            module.write_student_t_summary(module.OUTPUT_ROOT)
        module.four_stage.aggregate_results(module.OUTPUT_ROOT, train_seeds)
        module.write_student_t_summary(module.OUTPUT_ROOT)
        module.print('\nRepeated-split four-stage experiment completed.')
        module.print('Paper table:', module.OUTPUT_ROOT / 'paper_table_four_stage_student_t_ci.csv')
    module.main = main
    return module

def build_search_ablation():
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
    import random
    module.random = random
    import sys
    module.sys = sys
    from pathlib import Path
    module.Path = Path
    from typing import Any, Dict, Iterable, List, Sequence, Tuple
    module.Any = Any
    module.Dict = Dict
    module.Iterable = Iterable
    module.List = List
    module.Sequence = Sequence
    module.Tuple = Tuple
    import numpy as np
    module.np = np
    import optuna
    module.optuna = optuna
    import pandas as pd
    module.pd = pd
    from optuna.distributions import CategoricalDistribution
    module.CategoricalDistribution = CategoricalDistribution
    from scipy.stats import t as student_t
    module.student_t = student_t
    from scipy.stats import ttest_rel
    module.ttest_rel = ttest_rel
    module.SCRIPT_DIR = module.Path(module.__file__).resolve().parent
    module.REPEATED_SPLIT_SCRIPT = module.SCRIPT_DIR / 'models.py'
    module.FOUR_STAGE_SCRIPT = module.SCRIPT_DIR / 'models.py'
    module.OUTPUT_ROOT = module.SCRIPT_DIR / 'results_ablation' / 'common_space_equal_budget_v1'
    module.RUNS: module.List[module.Tuple[int, int]] = [(101, 42), (202, 52), (303, 62), (404, 72), (505, 82)]
    module.TOTAL_BUDGET = 48
    module.COMBINED_TPE_BUDGET = 24
    module.COMBINED_NSGA_BUDGET = 24
    module.NSGA_POPULATION = 12
    module.METHOD_ORDER = ['Basic_CNN_Reference', 'Random_Search_CNN', 'TPE_BO_CNN', 'NSGAII_CNN', 'TPE_NSGAII_CNN']
    module.SEARCH_BUDGET = {'Basic_CNN_Reference': 0, 'Random_Search_CNN': module.TOTAL_BUDGET, 'TPE_BO_CNN': module.TOTAL_BUDGET, 'NSGAII_CNN': module.TOTAL_BUDGET, 'TPE_NSGAII_CNN': module.TOTAL_BUDGET}
    module.METRIC_NAMES = ['accuracy', 'macro_precision', 'macro_recall', 'macro_f1', 'macro_auc_ovr', 'micro_auc_ovr', 'loss']
    module.repeated = build_grouped_data()
    module.four_stage = module.repeated.four_stage
    module.COMMON_SPACE: module.Dict[str, module.List[module.Any]] = {key: list(values) for (key, values) in module.four_stage.NSGA_SPACE.items()}
    module.COMMON_DISTRIBUTIONS = {key: module.CategoricalDistribution(values) for (key, values) in module.COMMON_SPACE.items()}

    def json_default(value: module.Any) -> module.Any:
        if isinstance(value, (module.np.integer,)):
            return int(value)
        if isinstance(value, (module.np.floating,)):
            return float(value)
        if isinstance(value, module.np.ndarray):
            return value.tolist()
        if isinstance(value, module.Path):
            return str(value)
        raise TypeError(f'Cannot serialize {type(value)!r}')
    module.json_default = json_default

    def save_json(path: module.Path, payload: module.Any) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open('w', encoding='utf-8') as handle:
            module.json.dump(payload, handle, ensure_ascii=False, indent=2, default=module.json_default)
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
        module.OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
        contract_path = module.OUTPUT_ROOT / 'ablation_contract.json'
        payload = {'purpose': 'common search space and equal-budget optimizer ablation', 'four_stage_script': str(module.FOUR_STAGE_SCRIPT), 'four_stage_script_sha256': module.sha256_file(module.FOUR_STAGE_SCRIPT), 'repeated_split_script': str(module.REPEATED_SPLIT_SCRIPT), 'repeated_split_script_sha256': module.sha256_file(module.REPEATED_SPLIT_SCRIPT), 'runs': [{'split_seed': split_seed, 'train_search_seed': train_seed} for (split_seed, train_seed) in module.RUNS], 'methods': module.METHOD_ORDER, 'common_search_space': module.COMMON_SPACE, 'total_unique_configuration_budget': module.TOTAL_BUDGET, 'combined_budget': {'TPE': module.COMBINED_TPE_BUDGET, 'new_NSGAII': module.COMBINED_NSGA_BUDGET}, 'shared_TPE_prefix': 'TPE_NSGAII_CNN directly reuses the first 24 locked evaluations from TPE_BO_CNN as a paired common prefix', 'nsga_population': module.NSGA_POPULATION, 'nsga_generations_equivalent': module.TOTAL_BUDGET // module.NSGA_POPULATION, 'training_epochs_per_configuration': module.four_stage.EPOCHS, 'objectives': ['1 - validation accuracy', '1 - validation macro-F1', 'normalized trainable parameter count'], 'single_objective_selection': 'highest validation accuracy, then highest validation macro-F1, then smallest parameter count', 'pareto_solution_selection': 'among Pareto-optimal candidates: highest validation accuracy, then highest validation macro-F1, then smallest parameter count', 'test_use': 'test data are evaluated only after validation-based selection', 'confidence_interval': 'two-sided Student-t 95%, df=n-1'}
        if contract_path.exists():
            old = module.load_json(contract_path)
            if old != payload:
                raise RuntimeError('The ablation contract has changed. Use a new OUTPUT_ROOT folder instead of mixing incompatible results.')
        else:
            module.save_json(contract_path, payload)
    module.validate_or_create_contract = validate_or_create_contract

    def unique_candidates(candidates: module.Iterable[module.Dict[str, module.Any]]) -> module.List[module.Dict[str, module.Any]]:
        output: module.Dict[str, module.Dict[str, module.Any]] = {}
        for candidate in candidates:
            output[str(candidate['signature'])] = dict(candidate)
        return list(output.values())
    module.unique_candidates = unique_candidates

    def single_objective_key(candidate: module.Dict[str, module.Any]) -> module.Tuple[float, float, int]:
        return (-float(candidate['val_accuracy']), -float(candidate['val_macro_f1']), int(candidate['parameter_count']))
    module.single_objective_key = single_objective_key

    def select_single_objective(candidates: module.Sequence[module.Dict[str, module.Any]]) -> module.Dict[str, module.Any]:
        if not candidates:
            raise RuntimeError('No candidates are available for selection')
        return dict(sorted(candidates, key=module.single_objective_key)[0])
    module.select_single_objective = select_single_objective

    def objective_values(candidate: module.Dict[str, module.Any]) -> module.List[float]:
        return [1.0 - float(candidate['val_accuracy']), 1.0 - float(candidate['val_macro_f1']), float(candidate['normalized_parameter_count'])]
    module.objective_values = objective_values

    def select_pareto_solution(candidates: module.Sequence[module.Dict[str, module.Any]]) -> module.Dict[str, module.Any]:
        return module.select_single_objective(candidates)
    module.select_pareto_solution = select_pareto_solution

    def candidate_frame(candidates: module.Sequence[module.Dict[str, module.Any]], method: str, phase: str) -> module.pd.DataFrame:
        rows: module.List[module.Dict[str, module.Any]] = []
        for (index, candidate) in enumerate(candidates, start=1):
            row: module.Dict[str, module.Any] = {'method': method, 'phase': phase, 'unique_evaluation': index, 'signature': candidate['signature'], 'val_accuracy': candidate['val_accuracy'], 'val_macro_f1': candidate['val_macro_f1'], 'val_loss': candidate['val_loss'], 'parameter_count': candidate['parameter_count'], 'normalized_parameter_count': candidate['normalized_parameter_count'], 'best_epoch': candidate['best_epoch'], 'training_seconds': candidate['training_seconds']}
            row.update({f'param_{key}': value for (key, value) in candidate['config'].items()})
            rows.append(row)
        return module.pd.DataFrame(rows)
    module.candidate_frame = candidate_frame

    def export_candidates(candidates: module.Sequence[module.Dict[str, module.Any]], path: module.Path, method: str, phase: str) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        module.candidate_frame(candidates, method, phase).to_csv(path, index=False, encoding='utf-8-sig')
    module.export_candidates = export_candidates

    def set_trial_result(trial: module.optuna.Trial, origin: str, candidate: module.Dict[str, module.Any]) -> None:
        trial.set_user_attr('origin', origin)
        trial.set_user_attr('signature', candidate['signature'])
        trial.set_user_attr('val_accuracy', candidate['val_accuracy'])
        trial.set_user_attr('val_macro_f1', candidate['val_macro_f1'])
        trial.set_user_attr('result', candidate)
    module.set_trial_result = set_trial_result

    def trial_candidates(study: module.optuna.Study, origins: module.Sequence[str]) -> module.List[module.Dict[str, module.Any]]:
        allowed = set(origins)
        candidates: module.List[module.Dict[str, module.Any]] = []
        for trial in study.trials:
            if trial.state == module.optuna.trial.TrialState.COMPLETE and trial.user_attrs.get('origin') in allowed and ('result' in trial.user_attrs):
                candidates.append(dict(trial.user_attrs['result']))
        return module.unique_candidates(candidates)
    module.trial_candidates = trial_candidates

    def run_random_search(arrays: module.Dict[str, module.np.ndarray], train_seed: int, device, seed_dir: module.Path) -> module.Tuple[module.List[module.Dict[str, module.Any]], module.Dict[str, module.Any]]:
        method = 'Random_Search_CNN'
        method_dir = seed_dir / 'search' / method
        cache_dir = method_dir / 'candidate_cache'
        rng = module.random.Random(train_seed + 41000)
        candidates: module.List[module.Dict[str, module.Any]] = []
        seen: set[str] = set()
        while len(candidates) < module.TOTAL_BUDGET:
            config = module.four_stage.random_config(rng, module.COMMON_SPACE)
            signature = module.four_stage.config_signature(config)
            if signature in seen:
                continue
            seen.add(signature)
            result = module.four_stage.train_configuration(config, arrays, train_seed, device, cache_dir)
            candidates.append(result)
            module.print(f"  Random {len(candidates):02d}/{module.TOTAL_BUDGET}: val F1={result['val_macro_f1']:.6f}, ACC={result['val_accuracy']:.6f}")
        module.export_candidates(candidates, method_dir / 'all_candidates.csv', method, 'random')
        return (candidates, module.select_single_objective(candidates))
    module.run_random_search = run_random_search

    def create_tpe_study(database_path: module.Path, study_name: str, sampler_seed: int) -> module.optuna.Study:
        database_path.parent.mkdir(parents=True, exist_ok=True)
        return module.optuna.create_study(study_name=study_name, direction='minimize', sampler=module.optuna.samplers.TPESampler(seed=sampler_seed, multivariate=True, n_startup_trials=12), storage=f'sqlite:///{database_path.as_posix()}', load_if_exists=True)
    module.create_tpe_study = create_tpe_study

    def run_tpe_search(arrays: module.Dict[str, module.np.ndarray], train_seed: int, device, method_dir: module.Path, method_name: str, budget: int, study_file: str, study_name: str, sampler_seed: int, new_origin: str) -> module.Tuple[module.optuna.Study, module.List[module.Dict[str, module.Any]]]:
        study = module.create_tpe_study(method_dir / study_file, study_name, sampler_seed)
        cache_dir = method_dir / 'candidate_cache'
        candidates = module.trial_candidates(study, [new_origin])
        by_signature = {str(item['signature']): item for item in candidates}
        while len(candidates) < budget:
            trial = study.ask(fixed_distributions=module.COMMON_DISTRIBUTIONS)
            config = dict(trial.params)
            signature = module.four_stage.config_signature(config)
            if signature in by_signature:
                result = by_signature[signature]
                module.set_trial_result(trial, f'{new_origin}_duplicate', result)
                study.tell(trial, 1.0 - float(result['val_accuracy']))
                continue
            result = module.four_stage.train_configuration(config, arrays, train_seed, device, cache_dir)
            module.set_trial_result(trial, new_origin, result)
            study.tell(trial, 1.0 - float(result['val_accuracy']))
            by_signature[signature] = result
            candidates.append(result)
            module.print(f"  {method_name} {len(candidates):02d}/{budget}: val F1={result['val_macro_f1']:.6f}, ACC={result['val_accuracy']:.6f}")
        return (study, candidates)
    module.run_tpe_search = run_tpe_search

    def run_tpe_only(arrays: module.Dict[str, module.np.ndarray], train_seed: int, device, seed_dir: module.Path) -> module.Tuple[module.List[module.Dict[str, module.Any]], module.Dict[str, module.Any]]:
        method = 'TPE_BO_CNN'
        method_dir = seed_dir / 'search' / method
        (_, candidates) = module.run_tpe_search(arrays=arrays, train_seed=train_seed, device=device, method_dir=method_dir, method_name='TPE', budget=module.TOTAL_BUDGET, study_file='tpe_study.sqlite3', study_name=f'ablation_tpe_seed_{train_seed}', sampler_seed=train_seed + 42000, new_origin='tpe_new')
        module.export_candidates(candidates, method_dir / 'all_candidates.csv', method, 'TPE')
        return (candidates, module.select_single_objective(candidates))
    module.run_tpe_only = run_tpe_only

    def create_nsga_study(database_path: module.Path, study_name: str, sampler_seed: int) -> module.optuna.Study:
        database_path.parent.mkdir(parents=True, exist_ok=True)
        return module.optuna.create_study(study_name=study_name, directions=['minimize', 'minimize', 'minimize'], sampler=module.optuna.samplers.NSGAIISampler(seed=sampler_seed, population_size=module.NSGA_POPULATION, crossover_prob=0.9, mutation_prob=None, swapping_prob=0.5), storage=f'sqlite:///{database_path.as_posix()}', load_if_exists=True)
    module.create_nsga_study = create_nsga_study

    def run_nsga_unique_trials(study: module.optuna.Study, arrays: module.Dict[str, module.np.ndarray], train_seed: int, device, cache_dir: module.Path, new_budget: int, new_origin: str, inherited_candidates: module.Sequence[module.Dict[str, module.Any]]=()) -> module.List[module.Dict[str, module.Any]]:
        new_candidates = module.trial_candidates(study, [new_origin])
        all_known = module.unique_candidates(list(inherited_candidates) + list(new_candidates))
        by_signature = {str(item['signature']): item for item in all_known}
        while len(new_candidates) < new_budget:
            trial = study.ask(fixed_distributions=module.COMMON_DISTRIBUTIONS)
            config = dict(trial.params)
            signature = module.four_stage.config_signature(config)
            if signature in by_signature:
                result = by_signature[signature]
                module.set_trial_result(trial, f'{new_origin}_duplicate', result)
                study.tell(trial, module.objective_values(result))
                continue
            result = module.four_stage.train_configuration(config, arrays, train_seed, device, cache_dir)
            module.set_trial_result(trial, new_origin, result)
            study.tell(trial, module.objective_values(result))
            by_signature[signature] = result
            new_candidates.append(result)
            module.print(f"  NSGA-II {len(new_candidates):02d}/{new_budget}: val F1={result['val_macro_f1']:.6f}, ACC={result['val_accuracy']:.6f}, params={result['parameter_count']}")
        return new_candidates
    module.run_nsga_unique_trials = run_nsga_unique_trials

    def study_pareto_candidates(study: module.optuna.Study) -> module.List[module.Dict[str, module.Any]]:
        return module.unique_candidates((dict(trial.user_attrs['result']) for trial in study.best_trials if 'result' in trial.user_attrs))
    module.study_pareto_candidates = study_pareto_candidates

    def run_nsga_only(arrays: module.Dict[str, module.np.ndarray], train_seed: int, device, seed_dir: module.Path) -> module.Tuple[module.List[module.Dict[str, module.Any]], module.Dict[str, module.Any]]:
        method = 'NSGAII_CNN'
        method_dir = seed_dir / 'search' / method
        study = module.create_nsga_study(method_dir / 'nsga_study.sqlite3', f'ablation_nsga_seed_{train_seed}', train_seed + 43000)
        candidates = module.run_nsga_unique_trials(study=study, arrays=arrays, train_seed=train_seed, device=device, cache_dir=method_dir / 'candidate_cache', new_budget=module.TOTAL_BUDGET, new_origin='nsga_new')
        pareto = module.study_pareto_candidates(study)
        module.export_candidates(candidates, method_dir / 'all_candidates.csv', method, 'NSGA-II')
        module.export_candidates(pareto, method_dir / 'pareto_front.csv', method, 'Pareto front')
        return (candidates, module.select_pareto_solution(pareto))
    module.run_nsga_only = run_nsga_only

    def add_tpe_history_to_nsga(study: module.optuna.Study, tpe_candidates: module.Sequence[module.Dict[str, module.Any]]) -> None:
        existing = {str(trial.user_attrs.get('signature')) for trial in study.trials if trial.user_attrs.get('origin') == 'tpe_history'}
        for candidate in tpe_candidates:
            signature = str(candidate['signature'])
            if signature in existing:
                continue
            frozen = module.optuna.trial.create_trial(params=candidate['config'], distributions=module.COMMON_DISTRIBUTIONS, values=module.objective_values(candidate), user_attrs={'origin': 'tpe_history', 'signature': signature, 'val_accuracy': candidate['val_accuracy'], 'val_macro_f1': candidate['val_macro_f1'], 'result': candidate})
            study.add_trial(frozen)
            existing.add(signature)
    module.add_tpe_history_to_nsga = add_tpe_history_to_nsga

    def run_combined_tpe_nsga(arrays: module.Dict[str, module.np.ndarray], train_seed: int, device, seed_dir: module.Path, shared_tpe_candidates: module.Sequence[module.Dict[str, module.Any]]) -> module.Tuple[module.List[module.Dict[str, module.Any]], module.Dict[str, module.Any]]:
        method = 'TPE_NSGAII_CNN'
        method_dir = seed_dir / 'search' / method
        tpe_candidates = [dict(item) for item in shared_tpe_candidates[:module.COMBINED_TPE_BUDGET]]
        if len(tpe_candidates) != module.COMBINED_TPE_BUDGET:
            raise RuntimeError(f'Combined method requires {module.COMBINED_TPE_BUDGET} shared TPE candidates')
        nsga_study = module.create_nsga_study(method_dir / 'combined_nsga_study.sqlite3', f'ablation_combined_nsga_seed_{train_seed}', train_seed + 45000)
        module.add_tpe_history_to_nsga(nsga_study, tpe_candidates)
        nsga_candidates = module.run_nsga_unique_trials(study=nsga_study, arrays=arrays, train_seed=train_seed, device=device, cache_dir=method_dir / 'candidate_cache', new_budget=module.COMBINED_NSGA_BUDGET, new_origin='combined_nsga_new', inherited_candidates=tpe_candidates)
        all_candidates = module.unique_candidates(list(tpe_candidates) + list(nsga_candidates))
        if len(all_candidates) != module.TOTAL_BUDGET:
            raise RuntimeError(f'Combined method expected {module.TOTAL_BUDGET} unique candidates, found {len(all_candidates)}')
        pareto = module.study_pareto_candidates(nsga_study)
        module.export_candidates(tpe_candidates, method_dir / 'tpe_phase_candidates.csv', method, 'TPE')
        module.export_candidates(nsga_candidates, method_dir / 'nsga_phase_new_candidates.csv', method, 'new NSGA-II')
        module.export_candidates(all_candidates, method_dir / 'all_candidates.csv', method, 'TPE plus new NSGA-II')
        module.export_candidates(pareto, method_dir / 'pareto_front.csv', method, 'Pareto front')
        return (all_candidates, module.select_pareto_solution(pareto))
    module.run_combined_tpe_nsga = run_combined_tpe_nsga

    def attach_source_ids_to_predictions(seed_dir: module.Path, test_indices: module.np.ndarray, complete: module.Dict[str, module.Any]) -> None:
        for method in module.METHOD_ORDER:
            path = seed_dir / 'selected_models' / method / 'test_predictions.csv'
            if not path.exists():
                continue
            frame = module.pd.read_csv(path)
            if len(frame) != len(test_indices):
                raise RuntimeError(f'Prediction count mismatch for {method}')
            if 'global_index' in frame.columns:
                frame['global_index'] = test_indices
            else:
                frame.insert(1, 'global_index', test_indices)
            source_ids = complete['sample_ids'][test_indices]
            if 'source_sample_id' in frame.columns:
                frame['source_sample_id'] = source_ids
            else:
                frame.insert(2, 'source_sample_id', source_ids)
            frame.to_csv(path, index=False, encoding='utf-8-sig')
    module.attach_source_ids_to_predictions = attach_source_ids_to_predictions

    def save_selected_candidate(seed_dir: module.Path, method: str, candidate: module.Dict[str, module.Any], candidate_budget: int) -> None:
        module.save_json(seed_dir / 'selected_models' / method / 'selection_record.json', {'method': method, 'unique_search_budget': candidate_budget, 'selection_uses': 'validation metrics only', 'selected_candidate': candidate})
    module.save_selected_candidate = save_selected_candidate

    def evaluate_method(method: str, candidate: module.Dict[str, module.Any], arrays: module.Dict[str, module.np.ndarray], train_seed: int, device, seed_dir: module.Path) -> None:
        module.four_stage.evaluate_selected_stage(method, candidate, arrays, train_seed, device, seed_dir)
        module.save_selected_candidate(seed_dir, method, candidate, module.SEARCH_BUDGET[method])
    module.evaluate_method = evaluate_method

    def aggregate_metrics() -> module.pd.DataFrame:
        rows: module.List[module.Dict[str, module.Any]] = []
        for (split_seed, train_seed) in module.RUNS:
            seed_dir = module.OUTPUT_ROOT / f'seed_{train_seed}'
            for method in module.METHOD_ORDER:
                path = seed_dir / 'selected_models' / method / 'metrics.json'
                if not path.exists():
                    continue
                payload = module.load_json(path)
                for (split_name, metrics) in payload['metrics'].items():
                    row: module.Dict[str, module.Any] = {'split_seed': split_seed, 'train_search_seed': train_seed, 'method': method, 'split': split_name, 'unique_search_budget': module.SEARCH_BUDGET[method], 'parameter_count': payload['parameter_count'], 'best_epoch': payload['best_epoch']}
                    row.update(metrics)
                    rows.append(row)
        raw = module.pd.DataFrame(rows)
        raw.to_csv(module.OUTPUT_ROOT / 'all_ablation_metrics.csv', index=False, encoding='utf-8-sig')
        return raw
    module.aggregate_metrics = aggregate_metrics

    def write_student_t_summary(raw: module.pd.DataFrame) -> module.pd.DataFrame:
        if raw.empty:
            return module.pd.DataFrame()
        rows: module.List[module.Dict[str, module.Any]] = []
        for ((method, split_name), group) in raw.groupby(['method', 'split'], sort=False):
            row: module.Dict[str, module.Any] = {'method': method, 'split': split_name, 'n': int(len(group)), 'unique_search_budget': module.SEARCH_BUDGET[str(method)]}
            for metric in module.METRIC_NAMES:
                values = group[metric].astype(float).to_numpy()
                mean = float(module.np.nanmean(values))
                if len(values) > 1:
                    sd = float(module.np.nanstd(values, ddof=1))
                    critical = float(module.student_t.ppf(0.975, df=len(values) - 1))
                    half_width = critical * sd / module.math.sqrt(len(values))
                else:
                    sd = float('nan')
                    critical = float('nan')
                    half_width = float('nan')
                row[f'{metric}_mean'] = mean
                row[f'{metric}_sd'] = sd
                row[f'{metric}_t_critical'] = critical
                row[f'{metric}_ci95_low'] = mean - half_width
                row[f'{metric}_ci95_high'] = mean + half_width
            row['parameter_count_mean'] = float(group['parameter_count'].mean())
            row['parameter_count_sd'] = float(group['parameter_count'].std(ddof=1))
            rows.append(row)
        summary = module.pd.DataFrame(rows)
        summary.to_csv(module.OUTPUT_ROOT / 'summary_ablation_student_t_ci.csv', index=False, encoding='utf-8-sig')
        paper = summary[summary['split'] == 'test'].copy()
        paper['method'] = module.pd.Categorical(paper['method'], categories=module.METHOD_ORDER, ordered=True)
        paper.sort_values('method').to_csv(module.OUTPUT_ROOT / 'paper_table_ablation_student_t_ci.csv', index=False, encoding='utf-8-sig')
        return summary
    module.write_student_t_summary = write_student_t_summary

    def exact_sign_flip_pvalue(differences: module.np.ndarray) -> float:
        differences = module.np.asarray(differences, dtype=float)
        differences = differences[module.np.isfinite(differences)]
        if len(differences) == 0:
            return float('nan')
        observed = abs(float(module.np.mean(differences)))
        if observed <= 1e-15:
            return 1.0
        extreme = 0
        total = 2 ** len(differences)
        for mask in range(total):
            signs = module.np.asarray([1.0 if mask >> index & 1 else -1.0 for index in range(len(differences))])
            statistic = abs(float(module.np.mean(signs * differences)))
            if statistic >= observed - 1e-15:
                extreme += 1
        return float(extreme / total)
    module.exact_sign_flip_pvalue = exact_sign_flip_pvalue

    def holm_adjust(p_values: module.Sequence[float]) -> module.np.ndarray:
        values = module.np.asarray(p_values, dtype=float)
        adjusted = module.np.full(len(values), module.np.nan, dtype=float)
        finite_indices = module.np.flatnonzero(module.np.isfinite(values))
        if len(finite_indices) == 0:
            return adjusted
        order = finite_indices[module.np.argsort(values[finite_indices])]
        running = 0.0
        m = len(order)
        for (rank, index) in enumerate(order):
            candidate = (m - rank) * values[index]
            running = max(running, candidate)
            adjusted[index] = min(1.0, running)
        return adjusted
    module.holm_adjust = holm_adjust

    def write_paired_tests(raw: module.pd.DataFrame) -> None:
        test = raw[raw['split'] == 'test'].copy()
        rows: module.List[module.Dict[str, module.Any]] = []
        for metric in ('accuracy', 'macro_f1'):
            pivot = test.pivot(index='split_seed', columns='method', values=metric)
            for (method_a, method_b) in module.itertools.combinations(module.METHOD_ORDER, 2):
                if method_a not in pivot.columns or method_b not in pivot.columns:
                    continue
                paired = pivot[[method_a, method_b]].dropna()
                a = paired[method_a].to_numpy(dtype=float)
                b = paired[method_b].to_numpy(dtype=float)
                differences = a - b
                n = len(differences)
                mean_difference = float(module.np.mean(differences))
                if n > 1:
                    sd_difference = float(module.np.std(differences, ddof=1))
                    critical = float(module.student_t.ppf(0.975, df=n - 1))
                    half_width = critical * sd_difference / module.math.sqrt(n)
                    if sd_difference > 0:
                        cohens_dz = mean_difference / sd_difference
                    elif abs(mean_difference) > 0:
                        cohens_dz = module.math.copysign(float('inf'), mean_difference)
                    else:
                        cohens_dz = 0.0
                    paired_t_p = float(module.ttest_rel(a, b).pvalue)
                else:
                    sd_difference = float('nan')
                    half_width = float('nan')
                    cohens_dz = float('nan')
                    paired_t_p = float('nan')
                rows.append({'metric': metric, 'method_a': method_a, 'method_b': method_b, 'n_pairs': n, 'mean_difference_a_minus_b': mean_difference, 'difference_sd': sd_difference, 'difference_ci95_low': mean_difference - half_width, 'difference_ci95_high': mean_difference + half_width, 'cohens_dz': cohens_dz, 'wins_a': int(module.np.sum(differences > 1e-12)), 'ties': int(module.np.sum(module.np.abs(differences) <= 1e-12)), 'wins_b': int(module.np.sum(differences < -1e-12)), 'paired_t_p_raw': paired_t_p, 'exact_sign_flip_p_raw': module.exact_sign_flip_pvalue(differences)})
        result = module.pd.DataFrame(rows)
        if result.empty:
            return
        result['paired_t_p_holm'] = module.np.nan
        result['exact_sign_flip_p_holm'] = module.np.nan
        for (metric, indices) in result.groupby('metric').groups.items():
            index_array = module.np.asarray(list(indices), dtype=int)
            result.loc[index_array, 'paired_t_p_holm'] = module.holm_adjust(result.loc[index_array, 'paired_t_p_raw'].to_numpy())
            result.loc[index_array, 'exact_sign_flip_p_holm'] = module.holm_adjust(result.loc[index_array, 'exact_sign_flip_p_raw'].to_numpy())
        result.to_csv(module.OUTPUT_ROOT / 'paired_tests_ablation.csv', index=False, encoding='utf-8-sig')
    module.write_paired_tests = write_paired_tests

    def write_search_effort_summary() -> None:
        rows: module.List[module.Dict[str, module.Any]] = []
        for (split_seed, train_seed) in module.RUNS:
            seed_dir = module.OUTPUT_ROOT / f'seed_{train_seed}'
            for method in module.METHOD_ORDER[1:]:
                path = seed_dir / 'search' / method / 'all_candidates.csv'
                if not path.exists():
                    continue
                frame = module.pd.read_csv(path)
                rows.append({'split_seed': split_seed, 'train_search_seed': train_seed, 'method': method, 'unique_trained_configurations': int(frame['signature'].nunique()), 'sum_candidate_training_seconds': float(frame['training_seconds'].sum()), 'mean_candidate_training_seconds': float(frame['training_seconds'].mean())})
        module.pd.DataFrame(rows).to_csv(module.OUTPUT_ROOT / 'search_effort_by_run.csv', index=False, encoding='utf-8-sig')
    module.write_search_effort_summary = write_search_effort_summary

    def run_one_split(complete: module.Dict[str, module.Any], groups: module.np.ndarray, split_seed: int, train_seed: int, device) -> None:
        module.print(f'\n========== split_seed={split_seed}, train_search_seed={train_seed} ==========')
        seed_dir = module.OUTPUT_ROOT / f'seed_{train_seed}'
        seed_dir.mkdir(parents=True, exist_ok=True)
        (arrays, test_indices) = module.repeated.prepare_one_split(complete, groups, split_seed, train_seed, seed_dir)
        module.print('[1/5] Basic CNN reference (no search)')
        basic = module.four_stage.train_configuration(module.four_stage.BASIC_CONFIG, arrays, train_seed, device, seed_dir / 'search' / 'Basic_CNN_Reference' / 'candidate_cache')
        module.evaluate_method('Basic_CNN_Reference', basic, arrays, train_seed, device, seed_dir)
        module.print('[2/5] Random search: 48 unique configurations')
        (_, random_best) = module.run_random_search(arrays, train_seed, device, seed_dir)
        module.evaluate_method('Random_Search_CNN', random_best, arrays, train_seed, device, seed_dir)
        module.print('[3/5] TPE Bayesian optimization: 48 unique configurations')
        (tpe_candidates, tpe_best) = module.run_tpe_only(arrays, train_seed, device, seed_dir)
        module.evaluate_method('TPE_BO_CNN', tpe_best, arrays, train_seed, device, seed_dir)
        module.print('[4/5] NSGA-II: 48 unique configurations')
        (_, nsga_best) = module.run_nsga_only(arrays, train_seed, device, seed_dir)
        module.evaluate_method('NSGAII_CNN', nsga_best, arrays, train_seed, device, seed_dir)
        module.print('[5/5] Sequential TPE -> NSGA-II: 24 + 24 unique configurations')
        (_, combined_best) = module.run_combined_tpe_nsga(arrays, train_seed, device, seed_dir, tpe_candidates)
        module.evaluate_method('TPE_NSGAII_CNN', combined_best, arrays, train_seed, device, seed_dir)
        module.attach_source_ids_to_predictions(seed_dir, test_indices, complete)
    module.run_one_split = run_one_split

    def refresh_all_summaries() -> None:
        raw = module.aggregate_metrics()
        module.write_student_t_summary(raw)
        module.write_paired_tests(raw)
        module.write_search_effort_summary()
    module.refresh_all_summaries = refresh_all_summaries

    def main() -> None:
        module.validate_or_create_contract()
        complete = module.repeated.load_stored_complete_dataset()
        groups = module.repeated.exact_feature_groups(complete['x_stored'])
        device = module.four_stage.torch.device('cuda' if module.four_stage.torch.cuda.is_available() else 'cpu')
        module.print(f'Device: {device}')
        module.print(f'Ablation output: {module.OUTPUT_ROOT}')
        module.print(f'Common-space budget per searched method: {module.TOTAL_BUDGET}')
        for (split_seed, train_seed) in module.RUNS:
            module.run_one_split(complete, groups, split_seed, train_seed, device)
            module.refresh_all_summaries()
        module.refresh_all_summaries()
        module.print('\nAblation experiment completed.')
        module.print('Paper table:', module.OUTPUT_ROOT / 'paper_table_ablation_student_t_ci.csv')
        module.print('Paired tests:', module.OUTPUT_ROOT / 'paired_tests_ablation.csv')
    module.main = main
    return module

def build_classical_models():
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
    from pathlib import Path
    module.Path = Path
    from typing import Any, Dict, Iterable, List, Sequence, Tuple
    module.Any = Any
    module.Dict = Dict
    module.Iterable = Iterable
    module.List = List
    module.Sequence = Sequence
    module.Tuple = Tuple
    import joblib
    module.joblib = joblib
    import numpy as np
    module.np = np
    import pandas as pd
    module.pd = pd
    from scipy.stats import t as student_t
    module.student_t = student_t
    from scipy.stats import ttest_rel
    module.ttest_rel = ttest_rel
    from sklearn.metrics import accuracy_score, f1_score, log_loss, precision_score, recall_score, roc_auc_score
    module.accuracy_score = accuracy_score
    module.f1_score = f1_score
    module.log_loss = log_loss
    module.precision_score = precision_score
    module.recall_score = recall_score
    module.roc_auc_score = roc_auc_score
    from sklearn.neighbors import KNeighborsClassifier
    module.KNeighborsClassifier = KNeighborsClassifier
    from sklearn.preprocessing import label_binarize
    module.label_binarize = label_binarize
    from sklearn.svm import SVC
    module.SVC = SVC
    module.SCRIPT_DIR = module.Path(module.__file__).resolve().parent
    module.REPEATED_SCRIPT = module.SCRIPT_DIR / 'models.py'
    module.REFERENCE_ROOT = module.SCRIPT_DIR / 'results_repeated_split' / 'formal_v1'
    module.REFERENCE_METRICS = module.REFERENCE_ROOT / 'all_seed_metrics.csv'
    module.OUTPUT_ROOT = module.SCRIPT_DIR / 'results_classical_baselines' / 'formal_v1'
    module.RUNS: module.List[module.Tuple[int, int]] = [(101, 42), (202, 52), (303, 62), (404, 72), (505, 82)]
    module.LABEL_NAMES = ['E2', 'E3', 'E4', 'E5', 'E6', 'E7', 'E8', 'E9']
    module.NUM_CLASSES = 8
    module.MODEL_ORDER = ['Basic_CNN', 'Tuned_SVM', 'Tuned_KNN', 'NSGAII_BO_CNN']
    module.SEARCH_BUDGET = {'Basic_CNN': 0, 'Tuned_SVM': 48, 'Tuned_KNN': 48, 'NSGAII_BO_CNN': 96}
    module.METRIC_NAMES = ['accuracy', 'macro_precision', 'macro_recall', 'macro_f1', 'macro_auc_ovr', 'micro_auc_ovr', 'loss']

    def build_svm_configs() -> module.List[module.Dict[str, module.Any]]:
        c_values = [0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0]
        gamma_values: module.List[module.Any] = ['scale', 0.001, 0.01, 0.1, 1.0]
        configs: module.List[module.Dict[str, module.Any]] = []
        for c_value in c_values:
            configs.append({'kernel': 'linear', 'C': c_value, 'gamma': 'scale', 'class_weight': None})
        for c_value in c_values:
            for gamma in gamma_values:
                configs.append({'kernel': 'rbf', 'C': c_value, 'gamma': gamma, 'class_weight': None})
        if len(configs) != 48:
            raise RuntimeError('SVM grid must contain exactly 48 configurations')
        return configs
    module.build_svm_configs = build_svm_configs

    def build_knn_configs() -> module.List[module.Dict[str, module.Any]]:
        neighbors = [1, 3, 5, 7, 9, 11, 15, 21, 31, 41, 61, 81]
        configs: module.List[module.Dict[str, module.Any]] = []
        for n_neighbors in neighbors:
            for weights in ['uniform', 'distance']:
                for p_value in [1, 2]:
                    configs.append({'n_neighbors': n_neighbors, 'weights': weights, 'p': p_value, 'metric': 'minkowski'})
        if len(configs) != 48:
            raise RuntimeError('KNN grid must contain exactly 48 configurations')
        return configs
    module.build_knn_configs = build_knn_configs
    module.SVM_CONFIGS = module.build_svm_configs()
    module.KNN_CONFIGS = module.build_knn_configs()
    module.repeated = build_grouped_data()

    def json_default(value: module.Any) -> module.Any:
        if isinstance(value, (module.np.integer,)):
            return int(value)
        if isinstance(value, (module.np.floating,)):
            return float(value)
        if isinstance(value, module.np.ndarray):
            return value.tolist()
        if isinstance(value, module.Path):
            return str(value)
        raise TypeError(f'Cannot serialize {type(value)!r}')
    module.json_default = json_default

    def save_json(path: module.Path, payload: module.Any) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open('w', encoding='utf-8') as handle:
            module.json.dump(payload, handle, ensure_ascii=False, indent=2, default=module.json_default)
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

    def config_signature(model_name: str, config: module.Dict[str, module.Any]) -> str:
        text = module.json.dumps({'model': model_name, 'config': config}, sort_keys=True, separators=(',', ':'), default=module.json_default)
        return module.hashlib.sha256(text.encode('utf-8')).hexdigest()[:16]
    module.config_signature = config_signature

    def validate_or_create_contract() -> None:
        if not module.REFERENCE_METRICS.exists():
            raise FileNotFoundError(f'Missing completed repeated-split CNN results: {module.REFERENCE_METRICS}')
        module.OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
        path = module.OUTPUT_ROOT / 'baseline_contract.json'
        payload = {'purpose': 'fully tuned conventional SVM and KNN baselines', 'repeated_split_script': str(module.REPEATED_SCRIPT), 'repeated_split_script_sha256': module.sha256_file(module.REPEATED_SCRIPT), 'reference_metrics': str(module.REFERENCE_METRICS), 'reference_metrics_sha256': module.sha256_file(module.REFERENCE_METRICS), 'runs': [{'split_seed': split_seed, 'train_search_seed': train_seed} for (split_seed, train_seed) in module.RUNS], 'svm_search_budget': len(module.SVM_CONFIGS), 'knn_search_budget': len(module.KNN_CONFIGS), 'svm_configs': module.SVM_CONFIGS, 'knn_configs': module.KNN_CONFIGS, 'preprocessing': 'same grouped 8:1:1 splits; min-max scaling to [-1,1] fitted on each training subset only', 'selection_rule': 'highest validation accuracy, then highest validation macro-F1, then lower recorded complexity', 'test_use': 'test data are evaluated only after validation-based selection', 'confidence_interval': 'two-sided Student-t 95%, df=n-1'}
        if path.exists():
            old = module.load_json(path)
            if old != payload:
                raise RuntimeError('Baseline contract changed. Use a new OUTPUT_ROOT instead of mixing incompatible results.')
        else:
            module.save_json(path, payload)
    module.validate_or_create_contract = validate_or_create_contract

    def flatten(x: module.np.ndarray) -> module.np.ndarray:
        return module.np.asarray(x, dtype=module.np.float32).reshape(len(x), -1)
    module.flatten = flatten

    def make_estimator(model_name: str, config: module.Dict[str, module.Any], train_seed: int, probability: bool):
        if model_name == 'Tuned_SVM':
            return module.SVC(kernel=str(config['kernel']), C=float(config['C']), gamma=config['gamma'], class_weight=config['class_weight'], probability=probability, random_state=train_seed, cache_size=2048)
        if model_name == 'Tuned_KNN':
            return module.KNeighborsClassifier(n_neighbors=int(config['n_neighbors']), weights=str(config['weights']), p=int(config['p']), metric=str(config['metric']), algorithm='auto', n_jobs=-1)
        raise ValueError(f'Unknown model: {model_name}')
    module.make_estimator = make_estimator

    def fit_candidate(model_name: str, config: module.Dict[str, module.Any], arrays: module.Dict[str, module.np.ndarray], train_seed: int, cache_dir: module.Path) -> module.Dict[str, module.Any]:
        signature = module.config_signature(model_name, config)
        result_path = cache_dir / signature / 'result.json'
        if result_path.exists():
            return module.load_json(result_path)
        result_path.parent.mkdir(parents=True, exist_ok=True)
        estimator = module.make_estimator(model_name, config, train_seed, probability=False)
        train_x = module.flatten(arrays['train_x'])
        val_x = module.flatten(arrays['val_x'])
        train_y = arrays['train_y']
        val_y = arrays['val_y']
        start = module.time.perf_counter()
        estimator.fit(train_x, train_y)
        elapsed = module.time.perf_counter() - start
        prediction = estimator.predict(val_x)
        if model_name == 'Tuned_SVM':
            complexity_value = int(module.np.sum(estimator.n_support_))
            complexity_definition = 'number of support vectors'
        else:
            complexity_value = int(len(train_y))
            complexity_definition = 'stored training samples'
        payload = {'model': model_name, 'signature': signature, 'config': config, 'train_search_seed': train_seed, 'val_accuracy': float(module.accuracy_score(val_y, prediction)), 'val_macro_f1': float(module.f1_score(val_y, prediction, average='macro', zero_division=0)), 'complexity_value': complexity_value, 'complexity_definition': complexity_definition, 'fit_seconds': float(elapsed)}
        module.save_json(result_path, payload)
        return payload
    module.fit_candidate = fit_candidate

    def candidate_sort_key(candidate: module.Dict[str, module.Any]) -> module.Tuple[float, float, int, str]:
        return (-float(candidate['val_accuracy']), -float(candidate['val_macro_f1']), int(candidate['complexity_value']), str(candidate['signature']))
    module.candidate_sort_key = candidate_sort_key

    def search_model(model_name: str, configs: module.Sequence[module.Dict[str, module.Any]], arrays: module.Dict[str, module.np.ndarray], train_seed: int, seed_dir: module.Path) -> module.Tuple[module.List[module.Dict[str, module.Any]], module.Dict[str, module.Any]]:
        search_dir = seed_dir / 'search' / model_name
        cache_dir = search_dir / 'candidate_cache'
        candidates: module.List[module.Dict[str, module.Any]] = []
        for (index, config) in enumerate(configs, start=1):
            result = module.fit_candidate(model_name, config, arrays, train_seed, cache_dir)
            candidates.append(result)
            module.print(f"  {model_name} {index:02d}/{len(configs)}: val F1={result['val_macro_f1']:.6f}, ACC={result['val_accuracy']:.6f}")
        rows: module.List[module.Dict[str, module.Any]] = []
        for candidate in candidates:
            row = {'model': model_name, 'signature': candidate['signature'], 'val_accuracy': candidate['val_accuracy'], 'val_macro_f1': candidate['val_macro_f1'], 'complexity_value': candidate['complexity_value'], 'complexity_definition': candidate['complexity_definition'], 'fit_seconds': candidate['fit_seconds']}
            row.update({f'param_{key}': value for (key, value) in candidate['config'].items()})
            rows.append(row)
        module.pd.DataFrame(rows).to_csv(search_dir / 'all_candidates.csv', index=False, encoding='utf-8-sig')
        selected = dict(sorted(candidates, key=module.candidate_sort_key)[0])
        module.save_json(search_dir / 'selected_on_validation.json', selected)
        return (candidates, selected)
    module.search_model = search_model

    def align_probabilities(estimator, probabilities: module.np.ndarray) -> module.np.ndarray:
        aligned = module.np.zeros((len(probabilities), module.NUM_CLASSES), dtype=module.np.float64)
        for (source_column, class_id) in enumerate(estimator.classes_):
            aligned[:, int(class_id)] = probabilities[:, source_column]
        row_sums = aligned.sum(axis=1, keepdims=True)
        if module.np.any(row_sums <= 0):
            raise RuntimeError('A probability row has a non-positive sum')
        return aligned / row_sums
    module.align_probabilities = align_probabilities

    def calculate_metrics(y_true: module.np.ndarray, y_pred: module.np.ndarray, probabilities: module.np.ndarray) -> module.Dict[str, float]:
        binary = module.label_binarize(y_true, classes=module.np.arange(module.NUM_CLASSES))
        metrics = {'loss': float(module.log_loss(y_true, probabilities, labels=module.np.arange(module.NUM_CLASSES))), 'accuracy': float(module.accuracy_score(y_true, y_pred)), 'macro_precision': float(module.precision_score(y_true, y_pred, average='macro', zero_division=0)), 'macro_recall': float(module.recall_score(y_true, y_pred, average='macro', zero_division=0)), 'macro_f1': float(module.f1_score(y_true, y_pred, average='macro', zero_division=0))}
        try:
            metrics['macro_auc_ovr'] = float(module.roc_auc_score(binary, probabilities, average='macro', multi_class='ovr'))
            metrics['micro_auc_ovr'] = float(module.roc_auc_score(binary, probabilities, average='micro', multi_class='ovr'))
        except ValueError:
            metrics['macro_auc_ovr'] = float('nan')
            metrics['micro_auc_ovr'] = float('nan')
        return metrics
    module.calculate_metrics = calculate_metrics

    def evaluate_selected(model_name: str, selected: module.Dict[str, module.Any], arrays: module.Dict[str, module.np.ndarray], train_seed: int, seed_dir: module.Path, test_indices: module.np.ndarray, complete: module.Dict[str, module.Any]) -> module.Dict[str, module.Any]:
        model_dir = seed_dir / 'selected_models' / model_name
        metrics_path = model_dir / 'metrics.json'
        model_path = model_dir / 'model.joblib'
        if metrics_path.exists() and model_path.exists():
            return module.load_json(metrics_path)
        model_dir.mkdir(parents=True, exist_ok=True)
        estimator = module.make_estimator(model_name, selected['config'], train_seed, probability=True)
        start = module.time.perf_counter()
        estimator.fit(module.flatten(arrays['train_x']), arrays['train_y'])
        selected_fit_seconds = module.time.perf_counter() - start
        module.joblib.dump(estimator, model_path)
        split_results: module.Dict[str, module.Dict[str, float]] = {}
        for (key, output_name) in (('train', 'train'), ('val', 'validation'), ('test', 'test')):
            x = module.flatten(arrays[f'{key}_x'])
            y = arrays[f'{key}_y']
            prediction = estimator.predict(x)
            probabilities = module.align_probabilities(estimator, estimator.predict_proba(x))
            split_results[output_name] = module.calculate_metrics(y, prediction, probabilities)
            if key == 'test':
                frame = module.pd.DataFrame({'sample_id': [f'test_{index:04d}' for index in range(len(y))], 'global_index': test_indices, 'source_sample_id': complete['sample_ids'][test_indices], 'y_true': y, 'y_pred': prediction, 'true_label': [module.LABEL_NAMES[int(value)] for value in y], 'predicted_label': [module.LABEL_NAMES[int(value)] for value in prediction]})
                for (class_index, label) in enumerate(module.LABEL_NAMES):
                    frame[f'p_{label}'] = probabilities[:, class_index]
                frame.to_csv(model_dir / 'test_predictions.csv', index=False, encoding='utf-8-sig')
        payload = {'model': model_name, 'split_seed': None, 'train_search_seed': train_seed, 'search_budget': 48, 'config': selected['config'], 'signature': selected['signature'], 'validation_selection': {'accuracy': selected['val_accuracy'], 'macro_f1': selected['val_macro_f1']}, 'complexity_value': selected['complexity_value'], 'complexity_definition': selected['complexity_definition'], 'selected_model_fit_seconds': float(selected_fit_seconds), 'metrics': split_results}
        module.save_json(metrics_path, payload)
        return payload
    module.evaluate_selected = evaluate_selected

    def load_reference_rows() -> module.List[module.Dict[str, module.Any]]:
        source = module.pd.read_csv(module.REFERENCE_METRICS)
        seed_to_split = {train_seed: split_seed for (split_seed, train_seed) in module.RUNS}
        rows: module.List[module.Dict[str, module.Any]] = []
        for (_, source_row) in source.iterrows():
            stage = str(source_row['stage'])
            if stage not in ('Basic_CNN', 'NSGAII_BO_CNN'):
                continue
            train_seed = int(source_row['seed'])
            row = {'split_seed': seed_to_split[train_seed], 'train_search_seed': train_seed, 'model': stage, 'split': str(source_row['split']), 'search_budget': module.SEARCH_BUDGET[stage], 'complexity_value': float(source_row['parameter_count']), 'complexity_definition': 'trainable parameters'}
            for metric in module.METRIC_NAMES:
                row[metric] = float(source_row[metric])
            rows.append(row)
        return rows
    module.load_reference_rows = load_reference_rows

    def aggregate_metrics() -> module.pd.DataFrame:
        rows = module.load_reference_rows()
        for (split_seed, train_seed) in module.RUNS:
            seed_dir = module.OUTPUT_ROOT / f'seed_{train_seed}'
            for model_name in ('Tuned_SVM', 'Tuned_KNN'):
                path = seed_dir / 'selected_models' / model_name / 'metrics.json'
                if not path.exists():
                    continue
                payload = module.load_json(path)
                for (split_name, metrics) in payload['metrics'].items():
                    row = {'split_seed': split_seed, 'train_search_seed': train_seed, 'model': model_name, 'split': split_name, 'search_budget': 48, 'complexity_value': payload['complexity_value'], 'complexity_definition': payload['complexity_definition']}
                    row.update(metrics)
                    rows.append(row)
        raw = module.pd.DataFrame(rows)
        raw.to_csv(module.OUTPUT_ROOT / 'all_classical_baseline_metrics.csv', index=False, encoding='utf-8-sig')
        return raw
    module.aggregate_metrics = aggregate_metrics

    def write_student_t_summary(raw: module.pd.DataFrame) -> None:
        rows: module.List[module.Dict[str, module.Any]] = []
        for ((model, split_name), group) in raw.groupby(['model', 'split'], sort=False):
            row: module.Dict[str, module.Any] = {'model': model, 'split': split_name, 'n': int(len(group)), 'search_budget': module.SEARCH_BUDGET[str(model)], 'complexity_definition': str(group['complexity_definition'].iloc[0]), 'complexity_mean': float(group['complexity_value'].mean()), 'complexity_sd': float(group['complexity_value'].std(ddof=1))}
            for metric in module.METRIC_NAMES:
                values = group[metric].astype(float).to_numpy()
                mean = float(module.np.nanmean(values))
                sd = float(module.np.nanstd(values, ddof=1))
                critical = float(module.student_t.ppf(0.975, df=len(values) - 1))
                half_width = critical * sd / module.math.sqrt(len(values))
                row[f'{metric}_mean'] = mean
                row[f'{metric}_sd'] = sd
                row[f'{metric}_t_critical'] = critical
                row[f'{metric}_ci95_low'] = mean - half_width
                row[f'{metric}_ci95_high'] = mean + half_width
            rows.append(row)
        summary = module.pd.DataFrame(rows)
        summary.to_csv(module.OUTPUT_ROOT / 'summary_classical_baselines_student_t_ci.csv', index=False, encoding='utf-8-sig')
        paper = summary[summary['split'] == 'test'].copy()
        paper['model'] = module.pd.Categorical(paper['model'], categories=module.MODEL_ORDER, ordered=True)
        paper.sort_values('model').to_csv(module.OUTPUT_ROOT / 'paper_table_classical_baselines_student_t_ci.csv', index=False, encoding='utf-8-sig')
    module.write_student_t_summary = write_student_t_summary

    def exact_sign_flip_pvalue(differences: module.np.ndarray) -> float:
        differences = module.np.asarray(differences, dtype=float)
        observed = abs(float(module.np.mean(differences)))
        if observed <= 1e-15:
            return 1.0
        extreme = 0
        total = 2 ** len(differences)
        for mask in range(total):
            signs = module.np.asarray([1.0 if mask >> index & 1 else -1.0 for index in range(len(differences))])
            if abs(float(module.np.mean(signs * differences))) >= observed - 1e-15:
                extreme += 1
        return float(extreme / total)
    module.exact_sign_flip_pvalue = exact_sign_flip_pvalue

    def holm_adjust(p_values: module.Sequence[float]) -> module.np.ndarray:
        values = module.np.asarray(p_values, dtype=float)
        output = module.np.full(len(values), module.np.nan)
        finite = module.np.flatnonzero(module.np.isfinite(values))
        order = finite[module.np.argsort(values[finite])]
        running = 0.0
        for (rank, index) in enumerate(order):
            adjusted = (len(order) - rank) * values[index]
            running = max(running, adjusted)
            output[index] = min(1.0, running)
        return output
    module.holm_adjust = holm_adjust

    def write_paired_tests(raw: module.pd.DataFrame) -> None:
        test = raw[raw['split'] == 'test']
        rows: module.List[module.Dict[str, module.Any]] = []
        for metric in ('accuracy', 'macro_f1'):
            pivot = test.pivot(index='split_seed', columns='model', values=metric)
            for (model_a, model_b) in module.itertools.combinations(module.MODEL_ORDER, 2):
                paired = pivot[[model_a, model_b]].dropna()
                a = paired[model_a].to_numpy(dtype=float)
                b = paired[model_b].to_numpy(dtype=float)
                differences = a - b
                mean_difference = float(module.np.mean(differences))
                sd_difference = float(module.np.std(differences, ddof=1))
                critical = float(module.student_t.ppf(0.975, df=len(differences) - 1))
                half_width = critical * sd_difference / module.math.sqrt(len(differences))
                rows.append({'metric': metric, 'model_a': model_a, 'model_b': model_b, 'n_pairs': len(differences), 'mean_difference_a_minus_b': mean_difference, 'difference_sd': sd_difference, 'difference_ci95_low': mean_difference - half_width, 'difference_ci95_high': mean_difference + half_width, 'wins_a': int(module.np.sum(differences > 1e-12)), 'ties': int(module.np.sum(module.np.abs(differences) <= 1e-12)), 'wins_b': int(module.np.sum(differences < -1e-12)), 'paired_t_p_raw': float(module.ttest_rel(a, b).pvalue), 'exact_sign_flip_p_raw': module.exact_sign_flip_pvalue(differences)})
        result = module.pd.DataFrame(rows)
        result['paired_t_p_holm'] = module.np.nan
        result['exact_sign_flip_p_holm'] = module.np.nan
        for (metric, indices) in result.groupby('metric').groups.items():
            index_array = module.np.asarray(list(indices), dtype=int)
            result.loc[index_array, 'paired_t_p_holm'] = module.holm_adjust(result.loc[index_array, 'paired_t_p_raw'].to_numpy())
            result.loc[index_array, 'exact_sign_flip_p_holm'] = module.holm_adjust(result.loc[index_array, 'exact_sign_flip_p_raw'].to_numpy())
        result.to_csv(module.OUTPUT_ROOT / 'paired_tests_classical_baselines.csv', index=False, encoding='utf-8-sig')
    module.write_paired_tests = write_paired_tests

    def write_search_effort() -> None:
        rows: module.List[module.Dict[str, module.Any]] = []
        for (split_seed, train_seed) in module.RUNS:
            seed_dir = module.OUTPUT_ROOT / f'seed_{train_seed}'
            for model_name in ('Tuned_SVM', 'Tuned_KNN'):
                path = seed_dir / 'search' / model_name / 'all_candidates.csv'
                if not path.exists():
                    continue
                frame = module.pd.read_csv(path)
                rows.append({'split_seed': split_seed, 'train_search_seed': train_seed, 'model': model_name, 'evaluated_configurations': int(len(frame)), 'unique_configurations': int(frame['signature'].nunique()), 'sum_fit_seconds': float(frame['fit_seconds'].sum())})
        module.pd.DataFrame(rows).to_csv(module.OUTPUT_ROOT / 'search_effort_classical_baselines.csv', index=False, encoding='utf-8-sig')
    module.write_search_effort = write_search_effort

    def refresh_summaries() -> None:
        raw = module.aggregate_metrics()
        module.write_student_t_summary(raw)
        module.write_paired_tests(raw)
        module.write_search_effort()
    module.refresh_summaries = refresh_summaries

    def run_one_split(complete: module.Dict[str, module.Any], groups: module.np.ndarray, split_seed: int, train_seed: int) -> None:
        module.print(f'\n========== split_seed={split_seed}, train_search_seed={train_seed} ==========')
        seed_dir = module.OUTPUT_ROOT / f'seed_{train_seed}'
        seed_dir.mkdir(parents=True, exist_ok=True)
        (arrays, test_indices) = module.repeated.prepare_one_split(complete, groups, split_seed, train_seed, seed_dir)
        module.print('[1/2] Tuned SVM: 48 configurations')
        (_, svm_selected) = module.search_model('Tuned_SVM', module.SVM_CONFIGS, arrays, train_seed, seed_dir)
        module.evaluate_selected('Tuned_SVM', svm_selected, arrays, train_seed, seed_dir, test_indices, complete)
        module.print('[2/2] Tuned KNN: 48 configurations')
        (_, knn_selected) = module.search_model('Tuned_KNN', module.KNN_CONFIGS, arrays, train_seed, seed_dir)
        module.evaluate_selected('Tuned_KNN', knn_selected, arrays, train_seed, seed_dir, test_indices, complete)
    module.run_one_split = run_one_split

    def main() -> None:
        module.validate_or_create_contract()
        complete = module.repeated.load_stored_complete_dataset()
        groups = module.repeated.exact_feature_groups(complete['x_stored'])
        module.print(f'Output: {module.OUTPUT_ROOT}')
        module.print('SVM budget: 48 configurations')
        module.print('KNN budget: 48 configurations')
        for (split_seed, train_seed) in module.RUNS:
            module.run_one_split(complete, groups, split_seed, train_seed)
            module.refresh_summaries()
        module.refresh_summaries()
        module.print('\nClassical baseline experiment completed.')
        module.print('Paper table:', module.OUTPUT_ROOT / 'paper_table_classical_baselines_student_t_ci.csv')
        module.print('Paired tests:', module.OUTPUT_ROOT / 'paired_tests_classical_baselines.csv')
    module.main = main
    return module

def build_neural_models():
    module = _ModuleType('ventilation_' + __name__ + '_' + str(next(_module_ids)))
    module.__file__ = __file__
    module.print = print
    _sys.modules[module.__name__] = module
    import copy
    module.copy = copy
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
    import random
    module.random = random
    import shutil
    module.shutil = shutil
    import sys
    module.sys = sys
    import time
    module.time = time
    from pathlib import Path
    module.Path = Path
    from typing import Any, Dict, Iterable, List, Sequence, Tuple
    module.Any = Any
    module.Dict = Dict
    module.Iterable = Iterable
    module.List = List
    module.Sequence = Sequence
    module.Tuple = Tuple
    import numpy as np
    module.np = np
    import pandas as pd
    module.pd = pd
    import torch
    module.torch = torch
    import torch.nn as nn
    module.nn = nn
    from scipy.stats import t as student_t
    module.student_t = student_t
    from scipy.stats import ttest_rel
    module.ttest_rel = ttest_rel
    from sklearn.metrics import accuracy_score, f1_score, log_loss, precision_score, recall_score, roc_auc_score
    module.accuracy_score = accuracy_score
    module.f1_score = f1_score
    module.log_loss = log_loss
    module.precision_score = precision_score
    module.recall_score = recall_score
    module.roc_auc_score = roc_auc_score
    from sklearn.preprocessing import label_binarize
    module.label_binarize = label_binarize
    from torch.utils.data import DataLoader, Dataset
    module.DataLoader = DataLoader
    module.Dataset = Dataset
    module.SCRIPT_DIR = module.Path(module.__file__).resolve().parent
    module.CLASSICAL_SCRIPT = module.SCRIPT_DIR / 'models.py'
    module.OUTPUT_ROOT = module.SCRIPT_DIR / 'results_all_baselines' / 'formal_v1'
    module.RUNS: module.List[module.Tuple[int, int]] = [(101, 42), (202, 52), (303, 62), (404, 72), (505, 82)]
    module.LABEL_NAMES = ['E2', 'E3', 'E4', 'E5', 'E6', 'E7', 'E8', 'E9']
    module.NUM_CLASSES = 8
    module.INPUT_DIM = 10
    module.EPOCHS = 100
    module.MIN_CHECKPOINT_EPOCH = 8
    module.NEURAL_SEARCH_BUDGET = 12
    module.MODEL_ORDER = ['Basic_CNN', 'Tuned_SVM', 'Tuned_KNN', 'DNN', 'AE', 'DBN', 'GAN', 'NSGAII_BO_CNN']
    module.SEARCH_BUDGET = {'Basic_CNN': 0, 'Tuned_SVM': 48, 'Tuned_KNN': 48, 'DNN': module.NEURAL_SEARCH_BUDGET, 'AE': module.NEURAL_SEARCH_BUDGET, 'DBN': module.NEURAL_SEARCH_BUDGET, 'GAN': module.NEURAL_SEARCH_BUDGET, 'NSGAII_BO_CNN': 96}
    module.METRIC_NAMES = ['accuracy', 'macro_precision', 'macro_recall', 'macro_f1', 'macro_auc_ovr', 'micro_auc_ovr', 'loss']
    module.classical = build_classical_models()
    module.repeated = module.classical.repeated

    def build_neural_configs() -> module.Dict[str, module.List[module.Dict[str, module.Any]]]:
        common = [(32, 16, 0.05, 0.001, 0.0, 64), (32, 16, 0.1, 0.0008, 5e-05, 64), (48, 24, 0.1, 0.001, 0.0001, 64), (48, 24, 0.15, 0.0008, 5e-05, 32), (64, 32, 0.1, 0.0012, 0.0001, 64), (64, 32, 0.2, 0.0008, 0.0002, 32), (96, 48, 0.1, 0.001, 0.0001, 64), (96, 48, 0.2, 0.0006, 0.0002, 32), (128, 64, 0.15, 0.0008, 0.0001, 64), (128, 64, 0.25, 0.0006, 0.0002, 32), (64, 16, 0.15, 0.0012, 5e-05, 64), (96, 24, 0.2, 0.0008, 0.0001, 32)]
        dnn = [{'hidden1': h1, 'hidden2': h2, 'dropout': dropout, 'lr': lr, 'weight_decay': wd, 'batch_size': batch} for (h1, h2, dropout, lr, wd, batch) in common]
        ae_latent = [6, 8, 10, 12, 16, 20, 8, 12, 16, 20, 10, 16]
        ae = []
        for (index, (h1, h2, dropout, lr, wd, batch)) in enumerate(common):
            ae.append({'encoder_hidden': h1, 'latent': ae_latent[index], 'classifier_hidden': h2, 'dropout': dropout, 'lr': lr, 'pretrain_lr': 0.001 if index % 2 == 0 else 0.0006, 'weight_decay': wd, 'batch_size': batch, 'pretrain_epochs': 15, 'noise_std': 0.02})
        dbn = []
        for (h1, h2, dropout, lr, wd, batch) in common:
            dbn.append({'hidden1': h1, 'hidden2': h2, 'dropout': dropout, 'lr': lr, 'weight_decay': wd, 'batch_size': batch, 'rbm1_lr': 0.003, 'rbm2_lr': 0.002, 'rbm_epochs': 5})
        gan = []
        for (index, (h1, h2, dropout, lr, wd, batch)) in enumerate(common):
            gan.append({'generator_hidden1': h1, 'generator_hidden2': h2, 'discriminator_hidden1': h1, 'discriminator_hidden2': h2, 'noise_dim': 16 if index < 6 else 24, 'dropout': dropout, 'lr_g': lr, 'lr_d': lr * 0.8, 'weight_decay': wd, 'batch_size': batch, 'classification_weight': 1.0})
        configs = {'DNN': dnn, 'AE': ae, 'DBN': dbn, 'GAN': gan}
        for (model_name, values) in configs.items():
            if len(values) != module.NEURAL_SEARCH_BUDGET:
                raise RuntimeError(f'{model_name} must have 12 configurations')
        return configs
    module.build_neural_configs = build_neural_configs
    module.NEURAL_CONFIGS = module.build_neural_configs()

    def json_default(value: module.Any) -> module.Any:
        if isinstance(value, (module.np.integer,)):
            return int(value)
        if isinstance(value, (module.np.floating,)):
            return float(value)
        if isinstance(value, module.np.ndarray):
            return value.tolist()
        if isinstance(value, module.Path):
            return str(value)
        raise TypeError(f'Cannot serialize {type(value)!r}')
    module.json_default = json_default

    def save_json(path: module.Path, payload: module.Any) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open('w', encoding='utf-8') as handle:
            module.json.dump(payload, handle, ensure_ascii=False, indent=2, default=module.json_default)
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

    def config_signature(model_name: str, config: module.Dict[str, module.Any]) -> str:
        text = module.json.dumps({'model': model_name, 'config': config}, sort_keys=True, separators=(',', ':'), default=module.json_default)
        return module.hashlib.sha256(text.encode('utf-8')).hexdigest()[:16]
    module.config_signature = config_signature

    def seed_everything(seed: int) -> None:
        module.random.seed(seed)
        module.np.random.seed(seed)
        module.torch.manual_seed(seed)
        if module.torch.cuda.is_available():
            module.torch.cuda.manual_seed_all(seed)
        module.torch.backends.cudnn.deterministic = True
        module.torch.backends.cudnn.benchmark = False
    module.seed_everything = seed_everything

    def count_parameters(model: module.nn.Module) -> int:
        return int(sum((parameter.numel() for parameter in model.parameters() if parameter.requires_grad)))
    module.count_parameters = count_parameters

    def validate_or_create_contract() -> None:
        module.OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
        path = module.OUTPUT_ROOT / 'all_baselines_contract.json'
        payload = {'purpose': 'unified SVM KNN DNN AE DBN GAN comparison', 'classical_script': str(module.CLASSICAL_SCRIPT), 'classical_script_sha256': module.sha256_file(module.CLASSICAL_SCRIPT), 'reference_metrics': str(module.classical.REFERENCE_METRICS), 'reference_metrics_sha256': module.sha256_file(module.classical.REFERENCE_METRICS), 'runs': [{'split_seed': split_seed, 'train_search_seed': train_seed} for (split_seed, train_seed) in module.RUNS], 'search_budgets': module.SEARCH_BUDGET, 'epochs': module.EPOCHS, 'minimum_checkpoint_epoch': module.MIN_CHECKPOINT_EPOCH, 'neural_configs': module.NEURAL_CONFIGS, 'selection_rule': 'highest validation accuracy, then highest validation macro-F1, then smallest trainable parameter count', 'data_protocol': 'same five grouped 8:1:1 splits and training-only scaling as the formal repeated-split CNN experiment', 'test_use': 'test data are evaluated only after validation-based selection'}
        if path.exists():
            old = module.load_json(path)
            if old != payload:
                raise RuntimeError('Experiment contract changed. Use a new OUTPUT_ROOT instead of mixing incompatible results.')
        else:
            module.save_json(path, payload)
    module.validate_or_create_contract = validate_or_create_contract

    class FlatDataset(module.Dataset):

        def __init__(self, x: module.np.ndarray, y: module.np.ndarray):
            self.x = module.torch.from_numpy(module.np.asarray(x, dtype=module.np.float32).reshape(len(x), -1))
            self.y = module.torch.from_numpy(module.np.asarray(y, dtype=module.np.int64))

        def __len__(self) -> int:
            return len(self.y)

        def __getitem__(self, index: int):
            return (self.x[index], self.y[index])
    module.FlatDataset = FlatDataset

    def make_loader(x: module.np.ndarray, y: module.np.ndarray, batch_size: int, shuffle: bool, seed: int) -> module.DataLoader:
        generator = module.torch.Generator()
        generator.manual_seed(seed)
        return module.DataLoader(module.FlatDataset(x, y), batch_size=batch_size, shuffle=shuffle, generator=generator if shuffle else None, num_workers=0, pin_memory=module.torch.cuda.is_available(), drop_last=False)
    module.make_loader = make_loader

    class DNNClassifier(module.nn.Module):

        def __init__(self, config: module.Dict[str, module.Any]):
            super().__init__()
            self.network = module.nn.Sequential(module.nn.Linear(module.INPUT_DIM, int(config['hidden1'])), module.nn.ReLU(), module.nn.Dropout(float(config['dropout'])), module.nn.Linear(int(config['hidden1']), int(config['hidden2'])), module.nn.ReLU(), module.nn.Dropout(float(config['dropout'])), module.nn.Linear(int(config['hidden2']), module.NUM_CLASSES))

        def forward(self, x: module.torch.Tensor) -> module.torch.Tensor:
            return self.network(x)
    module.DNNClassifier = DNNClassifier

    class AutoEncoderClassifier(module.nn.Module):

        def __init__(self, config: module.Dict[str, module.Any]):
            super().__init__()
            hidden = int(config['encoder_hidden'])
            latent = int(config['latent'])
            cls_hidden = int(config['classifier_hidden'])
            self.encoder = module.nn.Sequential(module.nn.Linear(module.INPUT_DIM, hidden), module.nn.ReLU(), module.nn.Linear(hidden, latent), module.nn.ReLU())
            self.decoder = module.nn.Sequential(module.nn.Linear(latent, hidden), module.nn.ReLU(), module.nn.Linear(hidden, module.INPUT_DIM))
            self.classifier = module.nn.Sequential(module.nn.Dropout(float(config['dropout'])), module.nn.Linear(latent, cls_hidden), module.nn.ReLU(), module.nn.Linear(cls_hidden, module.NUM_CLASSES))

        def reconstruct(self, x: module.torch.Tensor) -> module.torch.Tensor:
            return self.decoder(self.encoder(x))

        def forward(self, x: module.torch.Tensor) -> module.torch.Tensor:
            return self.classifier(self.encoder(x))
    module.AutoEncoderClassifier = AutoEncoderClassifier

    class GaussianBernoulliRBM(module.nn.Module):

        def __init__(self, visible: int, hidden: int):
            super().__init__()
            self.weight = module.nn.Parameter(module.torch.randn(visible, hidden) * 0.01)
            self.visible_bias = module.nn.Parameter(module.torch.zeros(visible))
            self.hidden_bias = module.nn.Parameter(module.torch.zeros(hidden))

        def hidden_probability(self, visible: module.torch.Tensor) -> module.torch.Tensor:
            return module.torch.sigmoid(visible @ self.weight + self.hidden_bias)

        def visible_mean(self, hidden: module.torch.Tensor) -> module.torch.Tensor:
            return hidden @ self.weight.t() + self.visible_bias

        @module.torch.no_grad()
        def cd1(self, visible0: module.torch.Tensor, learning_rate: float) -> None:
            hidden0_prob = self.hidden_probability(visible0)
            hidden0 = module.torch.bernoulli(hidden0_prob)
            visible1 = self.visible_mean(hidden0)
            hidden1_prob = self.hidden_probability(visible1)
            batch = float(len(visible0))
            self.weight.add_(learning_rate * (visible0.t() @ hidden0_prob - visible1.t() @ hidden1_prob) / batch)
            self.visible_bias.add_(learning_rate * module.torch.mean(visible0 - visible1, dim=0))
            self.hidden_bias.add_(learning_rate * module.torch.mean(hidden0_prob - hidden1_prob, dim=0))
    module.GaussianBernoulliRBM = GaussianBernoulliRBM

    class BernoulliRBM(module.nn.Module):

        def __init__(self, visible: int, hidden: int):
            super().__init__()
            self.weight = module.nn.Parameter(module.torch.randn(visible, hidden) * 0.01)
            self.visible_bias = module.nn.Parameter(module.torch.zeros(visible))
            self.hidden_bias = module.nn.Parameter(module.torch.zeros(hidden))

        def hidden_probability(self, visible: module.torch.Tensor) -> module.torch.Tensor:
            return module.torch.sigmoid(visible @ self.weight + self.hidden_bias)

        def visible_probability(self, hidden: module.torch.Tensor) -> module.torch.Tensor:
            return module.torch.sigmoid(hidden @ self.weight.t() + self.visible_bias)

        @module.torch.no_grad()
        def cd1(self, visible0: module.torch.Tensor, learning_rate: float) -> None:
            hidden0_prob = self.hidden_probability(visible0)
            hidden0 = module.torch.bernoulli(hidden0_prob)
            visible1_prob = self.visible_probability(hidden0)
            visible1 = module.torch.bernoulli(visible1_prob)
            hidden1_prob = self.hidden_probability(visible1)
            batch = float(len(visible0))
            self.weight.add_(learning_rate * (visible0.t() @ hidden0_prob - visible1.t() @ hidden1_prob) / batch)
            self.visible_bias.add_(learning_rate * module.torch.mean(visible0 - visible1, dim=0))
            self.hidden_bias.add_(learning_rate * module.torch.mean(hidden0_prob - hidden1_prob, dim=0))
    module.BernoulliRBM = BernoulliRBM

    class DBNClassifier(module.nn.Module):

        def __init__(self, config: module.Dict[str, module.Any]):
            super().__init__()
            self.fc1 = module.nn.Linear(module.INPUT_DIM, int(config['hidden1']))
            self.fc2 = module.nn.Linear(int(config['hidden1']), int(config['hidden2']))
            self.dropout = module.nn.Dropout(float(config['dropout']))
            self.output = module.nn.Linear(int(config['hidden2']), module.NUM_CLASSES)

        def forward(self, x: module.torch.Tensor) -> module.torch.Tensor:
            x = module.torch.sigmoid(self.fc1(x))
            x = self.dropout(module.torch.sigmoid(self.fc2(x)))
            return self.output(x)
    module.DBNClassifier = DBNClassifier

    class ConditionalGenerator(module.nn.Module):

        def __init__(self, config: module.Dict[str, module.Any]):
            super().__init__()
            noise_dim = int(config['noise_dim'])
            self.noise_dim = noise_dim
            self.network = module.nn.Sequential(module.nn.Linear(noise_dim + module.NUM_CLASSES, int(config['generator_hidden1'])), module.nn.ReLU(), module.nn.Linear(int(config['generator_hidden1']), int(config['generator_hidden2'])), module.nn.ReLU(), module.nn.Linear(int(config['generator_hidden2']), module.INPUT_DIM), module.nn.Tanh())

        def forward(self, noise: module.torch.Tensor, labels: module.torch.Tensor) -> module.torch.Tensor:
            one_hot = module.torch.nn.functional.one_hot(labels, module.NUM_CLASSES).float()
            return self.network(module.torch.cat([noise, one_hot], dim=1))
    module.ConditionalGenerator = ConditionalGenerator

    class AuxiliaryDiscriminator(module.nn.Module):

        def __init__(self, config: module.Dict[str, module.Any]):
            super().__init__()
            self.features = module.nn.Sequential(module.nn.Linear(module.INPUT_DIM, int(config['discriminator_hidden1'])), module.nn.LeakyReLU(0.2), module.nn.Dropout(float(config['dropout'])), module.nn.Linear(int(config['discriminator_hidden1']), int(config['discriminator_hidden2'])), module.nn.LeakyReLU(0.2), module.nn.Dropout(float(config['dropout'])))
            self.adversarial = module.nn.Linear(int(config['discriminator_hidden2']), 1)
            self.classifier = module.nn.Linear(int(config['discriminator_hidden2']), module.NUM_CLASSES)

        def forward(self, x: module.torch.Tensor) -> module.Tuple[module.torch.Tensor, module.torch.Tensor]:
            features = self.features(x)
            return (self.adversarial(features), self.classifier(features))
    module.AuxiliaryDiscriminator = AuxiliaryDiscriminator

    def build_classifier(model_name: str, config: module.Dict[str, module.Any]) -> module.nn.Module:
        if model_name == 'DNN':
            return module.DNNClassifier(config)
        if model_name == 'AE':
            return module.AutoEncoderClassifier(config)
        if model_name == 'DBN':
            return module.DBNClassifier(config)
        if model_name == 'GAN':
            return module.AuxiliaryDiscriminator(config)
        raise ValueError(f'Unknown model: {model_name}')
    module.build_classifier = build_classifier

    def forward_logits(model_name: str, model: module.nn.Module, x: module.torch.Tensor) -> module.torch.Tensor:
        if model_name == 'GAN':
            return model(x)[1]
        return model(x)
    module.forward_logits = forward_logits

    @module.torch.no_grad()
    def predict_neural(model_name: str, model: module.nn.Module, loader: module.DataLoader, device: module.torch.device) -> module.Dict[str, module.Any]:
        model.eval()
        criterion = module.nn.CrossEntropyLoss()
        loss_sum = 0.0
        true_parts: module.List[module.np.ndarray] = []
        pred_parts: module.List[module.np.ndarray] = []
        prob_parts: module.List[module.np.ndarray] = []
        for (x_batch, y_batch) in loader:
            x_batch = x_batch.to(device, non_blocking=True)
            y_batch = y_batch.to(device, non_blocking=True)
            logits = module.forward_logits(model_name, model, x_batch)
            loss_sum += float(criterion(logits, y_batch).item()) * len(y_batch)
            probabilities = module.torch.softmax(logits, dim=1)
            true_parts.append(y_batch.cpu().numpy())
            pred_parts.append(module.torch.argmax(logits, dim=1).cpu().numpy())
            prob_parts.append(probabilities.cpu().numpy())
        y_true = module.np.concatenate(true_parts)
        y_pred = module.np.concatenate(pred_parts)
        probabilities = module.np.concatenate(prob_parts)
        return {'loss': loss_sum / len(loader.dataset), 'y_true': y_true, 'y_pred': y_pred, 'probabilities': probabilities, 'accuracy': float(module.accuracy_score(y_true, y_pred)), 'macro_f1': float(module.f1_score(y_true, y_pred, average='macro', zero_division=0))}
    module.predict_neural = predict_neural

    def pretrain_autoencoder(model: module.AutoEncoderClassifier, loader: module.DataLoader, config: module.Dict[str, module.Any], device: module.torch.device) -> None:
        optimizer = module.torch.optim.AdamW(list(model.encoder.parameters()) + list(model.decoder.parameters()), lr=float(config['pretrain_lr']), weight_decay=1e-05)
        criterion = module.nn.MSELoss()
        model.train()
        for _ in range(int(config['pretrain_epochs'])):
            for (x_batch, _) in loader:
                x_batch = x_batch.to(device)
                noisy = x_batch + float(config['noise_std']) * module.torch.randn_like(x_batch)
                optimizer.zero_grad(set_to_none=True)
                loss = criterion(model.reconstruct(noisy), x_batch)
                loss.backward()
                optimizer.step()
    module.pretrain_autoencoder = pretrain_autoencoder

    def pretrain_dbn(model: module.DBNClassifier, loader: module.DataLoader, config: module.Dict[str, module.Any], device: module.torch.device) -> None:
        rbm1 = module.GaussianBernoulliRBM(module.INPUT_DIM, int(config['hidden1'])).to(device)
        rbm2 = module.BernoulliRBM(int(config['hidden1']), int(config['hidden2'])).to(device)
        for _ in range(int(config['rbm_epochs'])):
            for (x_batch, _) in loader:
                rbm1.cd1(x_batch.to(device), float(config['rbm1_lr']))
        for _ in range(int(config['rbm_epochs'])):
            for (x_batch, _) in loader:
                hidden1 = rbm1.hidden_probability(x_batch.to(device))
                rbm2.cd1(hidden1, float(config['rbm2_lr']))
        with module.torch.no_grad():
            model.fc1.weight.copy_(rbm1.weight.t())
            model.fc1.bias.copy_(rbm1.hidden_bias)
            model.fc2.weight.copy_(rbm2.weight.t())
            model.fc2.bias.copy_(rbm2.hidden_bias)
    module.pretrain_dbn = pretrain_dbn

    def train_standard_model(model_name: str, model: module.nn.Module, train_loader: module.DataLoader, val_loader: module.DataLoader, config: module.Dict[str, module.Any], device: module.torch.device) -> module.Tuple[module.Dict[str, module.torch.Tensor], int, float, float, float, module.List[module.Dict[str, module.Any]]]:
        optimizer = module.torch.optim.AdamW(model.parameters(), lr=float(config['lr']), weight_decay=float(config['weight_decay']))
        scheduler = module.torch.optim.lr_scheduler.MultiStepLR(optimizer, milestones=[40, 70], gamma=0.3)
        criterion = module.nn.CrossEntropyLoss()
        best_state = None
        best_epoch = 0
        best_accuracy = -module.math.inf
        best_f1 = -module.math.inf
        best_loss = module.math.inf
        history: module.List[module.Dict[str, module.Any]] = []
        for epoch in range(1, module.EPOCHS + 1):
            model.train()
            for (x_batch, y_batch) in train_loader:
                x_batch = x_batch.to(device, non_blocking=True)
                y_batch = y_batch.to(device, non_blocking=True)
                optimizer.zero_grad(set_to_none=True)
                logits = module.forward_logits(model_name, model, x_batch)
                loss = criterion(logits, y_batch)
                loss.backward()
                module.torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                optimizer.step()
            scheduler.step()
            val = module.predict_neural(model_name, model, val_loader, device)
            history.append({'epoch': epoch, 'learning_rate': optimizer.param_groups[0]['lr'], 'val_loss': val['loss'], 'val_accuracy': val['accuracy'], 'val_macro_f1': val['macro_f1']})
            eligible = epoch >= module.MIN_CHECKPOINT_EPOCH
            key = (val['accuracy'], val['macro_f1'], -val['loss'])
            best_key = (best_accuracy, best_f1, -best_loss)
            if eligible and key > best_key:
                best_state = module.copy.deepcopy(model.state_dict())
                best_epoch = epoch
                best_accuracy = val['accuracy']
                best_f1 = val['macro_f1']
                best_loss = val['loss']
        if best_state is None:
            raise RuntimeError('No checkpoint selected')
        return (best_state, best_epoch, best_accuracy, best_f1, best_loss, history)
    module.train_standard_model = train_standard_model

    def train_gan_model(discriminator: module.AuxiliaryDiscriminator, generator: module.ConditionalGenerator, train_loader: module.DataLoader, val_loader: module.DataLoader, config: module.Dict[str, module.Any], device: module.torch.device) -> module.Tuple[module.Dict[str, module.torch.Tensor], int, float, float, float, module.List[module.Dict[str, module.Any]]]:
        optimizer_d = module.torch.optim.AdamW(discriminator.parameters(), lr=float(config['lr_d']), weight_decay=float(config['weight_decay']))
        optimizer_g = module.torch.optim.AdamW(generator.parameters(), lr=float(config['lr_g']), weight_decay=0.0)
        bce = module.nn.BCEWithLogitsLoss()
        ce = module.nn.CrossEntropyLoss()
        best_state = None
        best_epoch = 0
        best_accuracy = -module.math.inf
        best_f1 = -module.math.inf
        best_loss = module.math.inf
        history: module.List[module.Dict[str, module.Any]] = []
        noise_dim = int(config['noise_dim'])
        cls_weight = float(config['classification_weight'])
        for epoch in range(1, module.EPOCHS + 1):
            discriminator.train()
            generator.train()
            for (real_x, real_y) in train_loader:
                real_x = real_x.to(device)
                real_y = real_y.to(device)
                batch = len(real_y)
                fake_y = module.torch.randint(0, module.NUM_CLASSES, (batch,), device=device)
                noise = module.torch.randn(batch, noise_dim, device=device)
                fake_x = generator(noise, fake_y)
                optimizer_d.zero_grad(set_to_none=True)
                (real_adv, real_cls) = discriminator(real_x)
                (fake_adv, fake_cls) = discriminator(fake_x.detach())
                d_loss = bce(real_adv, module.torch.ones_like(real_adv)) + bce(fake_adv, module.torch.zeros_like(fake_adv)) + cls_weight * (ce(real_cls, real_y) + ce(fake_cls, fake_y))
                d_loss.backward()
                module.torch.nn.utils.clip_grad_norm_(discriminator.parameters(), 2.0)
                optimizer_d.step()
                optimizer_g.zero_grad(set_to_none=True)
                (generated_adv, generated_cls) = discriminator(fake_x)
                g_loss = bce(generated_adv, module.torch.ones_like(generated_adv)) + cls_weight * ce(generated_cls, fake_y)
                g_loss.backward()
                module.torch.nn.utils.clip_grad_norm_(generator.parameters(), 2.0)
                optimizer_g.step()
            val = module.predict_neural('GAN', discriminator, val_loader, device)
            history.append({'epoch': epoch, 'val_loss': val['loss'], 'val_accuracy': val['accuracy'], 'val_macro_f1': val['macro_f1']})
            key = (val['accuracy'], val['macro_f1'], -val['loss'])
            best_key = (best_accuracy, best_f1, -best_loss)
            if epoch >= module.MIN_CHECKPOINT_EPOCH and key > best_key:
                best_state = module.copy.deepcopy(discriminator.state_dict())
                best_epoch = epoch
                best_accuracy = val['accuracy']
                best_f1 = val['macro_f1']
                best_loss = val['loss']
        if best_state is None:
            raise RuntimeError('No GAN checkpoint selected')
        return (best_state, best_epoch, best_accuracy, best_f1, best_loss, history)
    module.train_gan_model = train_gan_model

    def train_neural_candidate(model_name: str, config: module.Dict[str, module.Any], arrays: module.Dict[str, module.np.ndarray], train_seed: int, device: module.torch.device, cache_dir: module.Path) -> module.Dict[str, module.Any]:
        signature = module.config_signature(model_name, config)
        candidate_dir = cache_dir / signature
        result_path = candidate_dir / 'result.json'
        checkpoint_path = candidate_dir / 'best_model.pt'
        history_path = candidate_dir / 'history.csv'
        if result_path.exists() and checkpoint_path.exists() and history_path.exists():
            return module.load_json(result_path)
        candidate_dir.mkdir(parents=True, exist_ok=True)
        module.seed_everything(train_seed)
        batch_size = int(config['batch_size'])
        train_loader = module.make_loader(arrays['train_x'], arrays['train_y'], batch_size, True, train_seed)
        val_loader = module.make_loader(arrays['val_x'], arrays['val_y'], batch_size, False, train_seed)
        model = module.build_classifier(model_name, config).to(device)
        start = module.time.perf_counter()
        if model_name == 'AE':
            module.pretrain_autoencoder(model, train_loader, config, device)
        elif model_name == 'DBN':
            module.pretrain_dbn(model, train_loader, config, device)
        if model_name == 'GAN':
            generator = module.ConditionalGenerator(config).to(device)
            output = module.train_gan_model(model, generator, train_loader, val_loader, config, device)
        else:
            output = module.train_standard_model(model_name, model, train_loader, val_loader, config, device)
        (best_state, best_epoch, best_accuracy, best_f1, best_loss, history) = output
        elapsed = module.time.perf_counter() - start
        module.torch.save({'state_dict': best_state, 'model_name': model_name, 'config': config, 'train_seed': train_seed, 'best_epoch': best_epoch}, checkpoint_path)
        module.pd.DataFrame(history).to_csv(history_path, index=False, encoding='utf-8-sig')
        payload = {'model': model_name, 'signature': signature, 'config': config, 'train_seed': train_seed, 'best_epoch': best_epoch, 'val_accuracy': best_accuracy, 'val_macro_f1': best_f1, 'val_loss': best_loss, 'parameter_count': module.count_parameters(model), 'training_seconds': elapsed, 'checkpoint_path': str(checkpoint_path), 'history_path': str(history_path)}
        module.save_json(result_path, payload)
        return payload
    module.train_neural_candidate = train_neural_candidate

    def neural_candidate_key(candidate: module.Dict[str, module.Any]) -> module.Tuple[float, float, int]:
        return (-float(candidate['val_accuracy']), -float(candidate['val_macro_f1']), int(candidate['parameter_count']))
    module.neural_candidate_key = neural_candidate_key

    def search_neural_model(model_name: str, arrays: module.Dict[str, module.np.ndarray], train_seed: int, device: module.torch.device, seed_dir: module.Path) -> module.Tuple[module.List[module.Dict[str, module.Any]], module.Dict[str, module.Any]]:
        search_dir = seed_dir / 'search' / model_name
        cache_dir = search_dir / 'candidate_cache'
        candidates: module.List[module.Dict[str, module.Any]] = []
        for (index, config) in enumerate(module.NEURAL_CONFIGS[model_name], start=1):
            result = module.train_neural_candidate(model_name, config, arrays, train_seed, device, cache_dir)
            candidates.append(result)
            module.print(f"  {model_name} {index:02d}/{module.NEURAL_SEARCH_BUDGET}: val F1={result['val_macro_f1']:.6f}, ACC={result['val_accuracy']:.6f}")
        rows: module.List[module.Dict[str, module.Any]] = []
        for candidate in candidates:
            row = {'model': model_name, 'signature': candidate['signature'], 'val_accuracy': candidate['val_accuracy'], 'val_macro_f1': candidate['val_macro_f1'], 'val_loss': candidate['val_loss'], 'parameter_count': candidate['parameter_count'], 'best_epoch': candidate['best_epoch'], 'training_seconds': candidate['training_seconds']}
            row.update({f'param_{key}': value for (key, value) in candidate['config'].items()})
            rows.append(row)
        module.pd.DataFrame(rows).to_csv(search_dir / 'all_candidates.csv', index=False, encoding='utf-8-sig')
        selected = dict(sorted(candidates, key=module.neural_candidate_key)[0])
        module.save_json(search_dir / 'selected_on_validation.json', selected)
        return (candidates, selected)
    module.search_neural_model = search_neural_model

    def full_metrics(y_true: module.np.ndarray, y_pred: module.np.ndarray, probabilities: module.np.ndarray) -> module.Dict[str, float]:
        binary = module.label_binarize(y_true, classes=module.np.arange(module.NUM_CLASSES))
        result = {'loss': float(module.log_loss(y_true, probabilities, labels=module.np.arange(module.NUM_CLASSES))), 'accuracy': float(module.accuracy_score(y_true, y_pred)), 'macro_precision': float(module.precision_score(y_true, y_pred, average='macro', zero_division=0)), 'macro_recall': float(module.recall_score(y_true, y_pred, average='macro', zero_division=0)), 'macro_f1': float(module.f1_score(y_true, y_pred, average='macro', zero_division=0))}
        try:
            result['macro_auc_ovr'] = float(module.roc_auc_score(binary, probabilities, average='macro', multi_class='ovr'))
            result['micro_auc_ovr'] = float(module.roc_auc_score(binary, probabilities, average='micro', multi_class='ovr'))
        except ValueError:
            result['macro_auc_ovr'] = float('nan')
            result['micro_auc_ovr'] = float('nan')
        return result
    module.full_metrics = full_metrics

    def evaluate_neural_selected(model_name: str, selected: module.Dict[str, module.Any], arrays: module.Dict[str, module.np.ndarray], train_seed: int, device: module.torch.device, seed_dir: module.Path, test_indices: module.np.ndarray, complete: module.Dict[str, module.Any]) -> module.Dict[str, module.Any]:
        model_dir = seed_dir / 'selected_models' / model_name
        metrics_path = model_dir / 'metrics.json'
        if metrics_path.exists():
            return module.load_json(metrics_path)
        model_dir.mkdir(parents=True, exist_ok=True)
        checkpoint = module.torch.load(selected['checkpoint_path'], map_location=device, weights_only=True)
        model = module.build_classifier(model_name, selected['config']).to(device)
        model.load_state_dict(checkpoint['state_dict'])
        split_metrics: module.Dict[str, module.Dict[str, float]] = {}
        for (key, output_name) in (('train', 'train'), ('val', 'validation'), ('test', 'test')):
            loader = module.make_loader(arrays[f'{key}_x'], arrays[f'{key}_y'], int(selected['config']['batch_size']), False, train_seed)
            prediction = module.predict_neural(model_name, model, loader, device)
            split_metrics[output_name] = module.full_metrics(prediction['y_true'], prediction['y_pred'], prediction['probabilities'])
            if key == 'test':
                frame = module.pd.DataFrame({'sample_id': [f'test_{index:04d}' for index in range(len(prediction['y_true']))], 'global_index': test_indices, 'source_sample_id': complete['sample_ids'][test_indices], 'y_true': prediction['y_true'], 'y_pred': prediction['y_pred'], 'true_label': [module.LABEL_NAMES[int(value)] for value in prediction['y_true']], 'predicted_label': [module.LABEL_NAMES[int(value)] for value in prediction['y_pred']]})
                for (class_index, label) in enumerate(module.LABEL_NAMES):
                    frame[f'p_{label}'] = prediction['probabilities'][:, class_index]
                frame.to_csv(model_dir / 'test_predictions.csv', index=False, encoding='utf-8-sig')
        module.shutil.copy2(selected['checkpoint_path'], model_dir / 'best_model.pt')
        module.shutil.copy2(selected['history_path'], model_dir / 'history.csv')
        payload = {'model': model_name, 'train_search_seed': train_seed, 'search_budget': module.NEURAL_SEARCH_BUDGET, 'config': selected['config'], 'signature': selected['signature'], 'best_epoch': selected['best_epoch'], 'parameter_count': selected['parameter_count'], 'validation_selection': {'accuracy': selected['val_accuracy'], 'macro_f1': selected['val_macro_f1'], 'loss': selected['val_loss']}, 'metrics': split_metrics}
        module.save_json(metrics_path, payload)
        return payload
    module.evaluate_neural_selected = evaluate_neural_selected

    def reference_rows() -> module.List[module.Dict[str, module.Any]]:
        return module.classical.load_reference_rows()
    module.reference_rows = reference_rows

    def aggregate_all_metrics() -> module.pd.DataFrame:
        rows = module.reference_rows()
        for (split_seed, train_seed) in module.RUNS:
            seed_dir = module.OUTPUT_ROOT / f'seed_{train_seed}'
            for model_name in module.MODEL_ORDER[1:-1]:
                path = seed_dir / 'selected_models' / model_name / 'metrics.json'
                if not path.exists():
                    continue
                payload = module.load_json(path)
                if model_name in ('Tuned_SVM', 'Tuned_KNN'):
                    complexity_value = payload['complexity_value']
                    complexity_definition = payload['complexity_definition']
                else:
                    complexity_value = payload['parameter_count']
                    complexity_definition = 'trainable parameters'
                for (split_name, metrics) in payload['metrics'].items():
                    row = {'split_seed': split_seed, 'train_search_seed': train_seed, 'model': model_name, 'split': split_name, 'search_budget': module.SEARCH_BUDGET[model_name], 'complexity_value': complexity_value, 'complexity_definition': complexity_definition}
                    row.update(metrics)
                    rows.append(row)
        raw = module.pd.DataFrame(rows)
        raw.to_csv(module.OUTPUT_ROOT / 'all_baseline_metrics.csv', index=False, encoding='utf-8-sig')
        return raw
    module.aggregate_all_metrics = aggregate_all_metrics

    def write_summary(raw: module.pd.DataFrame) -> None:
        rows: module.List[module.Dict[str, module.Any]] = []
        for ((model, split_name), group) in raw.groupby(['model', 'split'], sort=False):
            row: module.Dict[str, module.Any] = {'model': model, 'split': split_name, 'n': int(len(group)), 'search_budget': module.SEARCH_BUDGET[str(model)], 'complexity_definition': str(group['complexity_definition'].iloc[0]), 'complexity_mean': float(group['complexity_value'].mean()), 'complexity_sd': float(group['complexity_value'].std(ddof=1))}
            for metric in module.METRIC_NAMES:
                values = group[metric].astype(float).to_numpy()
                mean = float(module.np.nanmean(values))
                sd = float(module.np.nanstd(values, ddof=1))
                critical = float(module.student_t.ppf(0.975, df=len(values) - 1))
                half_width = critical * sd / module.math.sqrt(len(values))
                row[f'{metric}_mean'] = mean
                row[f'{metric}_sd'] = sd
                row[f'{metric}_ci95_low'] = mean - half_width
                row[f'{metric}_ci95_high'] = mean + half_width
            rows.append(row)
        summary = module.pd.DataFrame(rows)
        summary.to_csv(module.OUTPUT_ROOT / 'summary_all_baselines_student_t_ci.csv', index=False, encoding='utf-8-sig')
        paper = summary[summary['split'] == 'test'].copy()
        paper['model'] = module.pd.Categorical(paper['model'], categories=module.MODEL_ORDER, ordered=True)
        paper.sort_values('model').to_csv(module.OUTPUT_ROOT / 'paper_table_all_baselines_student_t_ci.csv', index=False, encoding='utf-8-sig')
    module.write_summary = write_summary

    def exact_sign_flip_pvalue(differences: module.np.ndarray) -> float:
        observed = abs(float(module.np.mean(differences)))
        if observed <= 1e-15:
            return 1.0
        extreme = 0
        total = 2 ** len(differences)
        for mask in range(total):
            signs = module.np.asarray([1.0 if mask >> i & 1 else -1.0 for i in range(len(differences))])
            if abs(float(module.np.mean(signs * differences))) >= observed - 1e-15:
                extreme += 1
        return float(extreme / total)
    module.exact_sign_flip_pvalue = exact_sign_flip_pvalue

    def holm_adjust(p_values: module.Sequence[float]) -> module.np.ndarray:
        values = module.np.asarray(p_values, dtype=float)
        output = module.np.full(len(values), module.np.nan)
        finite = module.np.flatnonzero(module.np.isfinite(values))
        order = finite[module.np.argsort(values[finite])]
        running = 0.0
        for (rank, index) in enumerate(order):
            running = max(running, (len(order) - rank) * values[index])
            output[index] = min(1.0, running)
        return output
    module.holm_adjust = holm_adjust

    def write_paired_tests(raw: module.pd.DataFrame) -> None:
        test = raw[raw['split'] == 'test']
        rows: module.List[module.Dict[str, module.Any]] = []
        for metric in ('accuracy', 'macro_f1'):
            pivot = test.pivot(index='split_seed', columns='model', values=metric)
            for (model_a, model_b) in module.itertools.combinations(module.MODEL_ORDER, 2):
                if model_a not in pivot.columns or model_b not in pivot.columns:
                    continue
                paired = pivot[[model_a, model_b]].dropna()
                differences = paired[model_a].to_numpy() - paired[model_b].to_numpy()
                if len(differences) < 2:
                    continue
                mean_difference = float(module.np.mean(differences))
                sd_difference = float(module.np.std(differences, ddof=1))
                critical = float(module.student_t.ppf(0.975, df=len(differences) - 1))
                half_width = critical * sd_difference / module.math.sqrt(len(differences))
                rows.append({'metric': metric, 'model_a': model_a, 'model_b': model_b, 'n_pairs': len(differences), 'mean_difference_a_minus_b': mean_difference, 'difference_ci95_low': mean_difference - half_width, 'difference_ci95_high': mean_difference + half_width, 'wins_a': int(module.np.sum(differences > 1e-12)), 'ties': int(module.np.sum(module.np.abs(differences) <= 1e-12)), 'wins_b': int(module.np.sum(differences < -1e-12)), 'paired_t_p_raw': float(module.ttest_rel(paired[model_a], paired[model_b]).pvalue), 'exact_sign_flip_p_raw': module.exact_sign_flip_pvalue(differences)})
        result = module.pd.DataFrame(rows)
        if result.empty:
            return
        result['paired_t_p_holm'] = module.np.nan
        result['exact_sign_flip_p_holm'] = module.np.nan
        for (metric, indices) in result.groupby('metric').groups.items():
            idx = module.np.asarray(list(indices), dtype=int)
            result.loc[idx, 'paired_t_p_holm'] = module.holm_adjust(result.loc[idx, 'paired_t_p_raw'].to_numpy())
            result.loc[idx, 'exact_sign_flip_p_holm'] = module.holm_adjust(result.loc[idx, 'exact_sign_flip_p_raw'].to_numpy())
        result.to_csv(module.OUTPUT_ROOT / 'paired_tests_all_baselines.csv', index=False, encoding='utf-8-sig')
    module.write_paired_tests = write_paired_tests

    def write_search_effort() -> None:
        rows: module.List[module.Dict[str, module.Any]] = []
        for (split_seed, train_seed) in module.RUNS:
            seed_dir = module.OUTPUT_ROOT / f'seed_{train_seed}'
            for model_name in module.MODEL_ORDER[1:-1]:
                path = seed_dir / 'search' / model_name / 'all_candidates.csv'
                if not path.exists():
                    continue
                frame = module.pd.read_csv(path)
                time_column = 'fit_seconds' if 'fit_seconds' in frame.columns else 'training_seconds'
                rows.append({'split_seed': split_seed, 'train_search_seed': train_seed, 'model': model_name, 'evaluated_configurations': int(len(frame)), 'unique_configurations': int(frame['signature'].nunique()), 'sum_training_seconds': float(frame[time_column].sum())})
        module.pd.DataFrame(rows).to_csv(module.OUTPUT_ROOT / 'search_effort_all_baselines.csv', index=False, encoding='utf-8-sig')
    module.write_search_effort = write_search_effort

    def refresh_summaries() -> None:
        raw = module.aggregate_all_metrics()
        module.write_summary(raw)
        module.write_paired_tests(raw)
        module.write_search_effort()
    module.refresh_summaries = refresh_summaries

    def run_one_split(complete: module.Dict[str, module.Any], groups: module.np.ndarray, split_seed: int, train_seed: int, device: module.torch.device) -> None:
        module.print(f'\n========== split_seed={split_seed}, train_search_seed={train_seed} ==========')
        seed_dir = module.OUTPUT_ROOT / f'seed_{train_seed}'
        seed_dir.mkdir(parents=True, exist_ok=True)
        (arrays, test_indices) = module.repeated.prepare_one_split(complete, groups, split_seed, train_seed, seed_dir)
        module.print('[1/6] Tuned SVM')
        (_, selected) = module.classical.search_model('Tuned_SVM', module.classical.SVM_CONFIGS, arrays, train_seed, seed_dir)
        module.classical.evaluate_selected('Tuned_SVM', selected, arrays, train_seed, seed_dir, test_indices, complete)
        module.print('[2/6] Tuned KNN')
        (_, selected) = module.classical.search_model('Tuned_KNN', module.classical.KNN_CONFIGS, arrays, train_seed, seed_dir)
        module.classical.evaluate_selected('Tuned_KNN', selected, arrays, train_seed, seed_dir, test_indices, complete)
        for (step, model_name) in enumerate(('DNN', 'AE', 'DBN', 'GAN'), start=3):
            module.print(f'[{step}/6] {model_name}: {module.NEURAL_SEARCH_BUDGET} configurations')
            (_, selected) = module.search_neural_model(model_name, arrays, train_seed, device, seed_dir)
            module.evaluate_neural_selected(model_name, selected, arrays, train_seed, device, seed_dir, test_indices, complete)
    module.run_one_split = run_one_split

    def main() -> None:
        module.validate_or_create_contract()
        complete = module.repeated.load_stored_complete_dataset()
        groups = module.repeated.exact_feature_groups(complete['x_stored'])
        device = module.torch.device('cuda' if module.torch.cuda.is_available() else 'cpu')
        module.print(f'Device: {device}')
        module.print(f'Output: {module.OUTPUT_ROOT}')
        module.print('Run this file only; 03 is imported automatically.')
        for (split_seed, train_seed) in module.RUNS:
            module.run_one_split(complete, groups, split_seed, train_seed, device)
            module.refresh_summaries()
        module.refresh_summaries()
        module.print('\nAll baseline experiments completed.')
        module.print('Paper table:', module.OUTPUT_ROOT / 'paper_table_all_baselines_student_t_ci.csv')
        module.print('Paired tests:', module.OUTPUT_ROOT / 'paired_tests_all_baselines.csv')
    module.main = main
    return module

def build_measurement_conditions():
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
    from pathlib import Path
    module.Path = Path
    from typing import Any, Dict, List, Sequence, Tuple
    module.Any = Any
    module.Dict = Dict
    module.List = List
    module.Sequence = Sequence
    module.Tuple = Tuple
    import joblib
    module.joblib = joblib
    import numpy as np
    module.np = np
    import pandas as pd
    module.pd = pd
    import torch
    module.torch = torch
    import torch.nn as nn
    module.nn = nn
    from scipy.stats import t as student_t
    module.student_t = student_t
    from scipy.stats import ttest_rel
    module.ttest_rel = ttest_rel
    module.SCRIPT_DIR = module.Path(module.__file__).resolve().parent
    module.ALL_BASELINE_SCRIPT = module.SCRIPT_DIR / 'models.py'
    module.ALL_BASELINE_ROOT = module.SCRIPT_DIR / 'results_all_baselines' / 'formal_v1'
    module.CNN_ROOT = module.SCRIPT_DIR / 'results_repeated_split' / 'formal_v1'
    module.OUTPUT_ROOT = module.SCRIPT_DIR / 'results_robustness' / 'formal_v1'
    module.RUNS: module.List[module.Tuple[int, int]] = [(101, 42), (202, 52), (303, 62), (404, 72), (505, 82)]
    module.MODEL_ORDER = ['Basic_CNN', 'Tuned_SVM', 'Tuned_KNN', 'DNN', 'AE', 'DBN', 'GAN', 'NSGAII_BO_CNN']
    module.NOISE_LEVELS = [0.01, 0.03, 0.05]
    module.BIAS_LEVELS = [0.01, 0.03, 0.05]
    module.PERTURBATION_REPETITIONS = 10
    module.NUM_FEATURES = 10
    module.METRIC_NAMES = ['accuracy', 'macro_precision', 'macro_recall', 'macro_f1', 'macro_auc_ovr', 'micro_auc_ovr', 'loss']
    module.CONDITION_ORDER = ['Clean', 'GaussianNoise_1pct', 'GaussianNoise_3pct', 'GaussianNoise_5pct', 'SensorBias_1pct', 'SensorBias_3pct', 'SensorBias_5pct', 'OneSensorMissing_mean', 'OneSensorMissing_worst']
    module.all_models = build_neural_models()
    module.repeated = module.all_models.repeated
    module.four_stage = module.repeated.four_stage

    def json_default(value: module.Any) -> module.Any:
        if isinstance(value, (module.np.integer,)):
            return int(value)
        if isinstance(value, (module.np.floating,)):
            return float(value)
        if isinstance(value, module.np.ndarray):
            return value.tolist()
        if isinstance(value, module.Path):
            return str(value)
        raise TypeError(f'Cannot serialize {type(value)!r}')
    module.json_default = json_default

    def save_json(path: module.Path, payload: module.Any) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open('w', encoding='utf-8') as handle:
            module.json.dump(payload, handle, ensure_ascii=False, indent=2, default=module.json_default)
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
        required = [module.ALL_BASELINE_SCRIPT, module.ALL_BASELINE_ROOT / 'all_baseline_metrics.csv', module.CNN_ROOT / 'all_seed_metrics.csv']
        missing = [str(path) for path in required if not path.exists()]
        if missing:
            raise FileNotFoundError('Missing completed inputs: ' + ', '.join(missing))
        module.OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
        path = module.OUTPUT_ROOT / 'robustness_contract.json'
        payload = {'all_baseline_script': str(module.ALL_BASELINE_SCRIPT), 'all_baseline_script_sha256': module.sha256_file(module.ALL_BASELINE_SCRIPT), 'all_baseline_metrics_sha256': module.sha256_file(module.ALL_BASELINE_ROOT / 'all_baseline_metrics.csv'), 'cnn_metrics_sha256': module.sha256_file(module.CNN_ROOT / 'all_seed_metrics.csv'), 'models': module.MODEL_ORDER, 'runs': [{'split_seed': split_seed, 'train_search_seed': train_seed} for (split_seed, train_seed) in module.RUNS], 'noise_levels': module.NOISE_LEVELS, 'bias_levels': module.BIAS_LEVELS, 'perturbation_repetitions': module.PERTURBATION_REPETITIONS, 'noise_definition': 'independent zero-mean Gaussian noise with per-feature SD equal to level times the corresponding training-feature SD', 'bias_definition': 'one fixed random signed bias vector per realization; absolute per-feature bias equals level times training-feature SD', 'missing_definition': 'one feature is replaced by its training-set mean; all ten feature positions are evaluated separately', 'model_selection': 'all models remain locked from the clean validation experiment', 'statistical_unit': 'five independent repeated splits'}
        if path.exists():
            old = module.load_json(path)
            if old != payload:
                raise RuntimeError('Robustness contract changed. Use a new output folder instead of mixing incompatible results.')
        else:
            module.save_json(path, payload)
    module.validate_or_create_contract = validate_or_create_contract

    def load_locked_model(model_name: str, train_seed: int, device: module.torch.device) -> module.Tuple[str, module.Any, module.Dict[str, module.Any]]:
        if model_name in ('Basic_CNN', 'NSGAII_BO_CNN'):
            model_dir = module.CNN_ROOT / f'seed_{train_seed}' / 'selected_models' / model_name
            payload = module.load_json(model_dir / 'metrics.json')
            checkpoint = module.torch.load(model_dir / 'best_model.pt', map_location=device, weights_only=True)
            model = module.four_stage.CommonCNN(payload['config']).to(device)
            model.load_state_dict(checkpoint['state_dict'])
            model.eval()
            return ('cnn', model, payload)
        model_dir = module.ALL_BASELINE_ROOT / f'seed_{train_seed}' / 'selected_models' / model_name
        payload = module.load_json(model_dir / 'metrics.json')
        if model_name in ('Tuned_SVM', 'Tuned_KNN'):
            estimator = module.joblib.load(model_dir / 'model.joblib')
            return ('sklearn', estimator, payload)
        checkpoint = module.torch.load(model_dir / 'best_model.pt', map_location=device, weights_only=True)
        model = module.all_models.build_classifier(model_name, payload['config']).to(device)
        model.load_state_dict(checkpoint['state_dict'])
        model.eval()
        return ('neural', model, payload)
    module.load_locked_model = load_locked_model

    def evaluate_locked(model_name: str, model_kind: str, model: module.Any, payload: module.Dict[str, module.Any], x: module.np.ndarray, y: module.np.ndarray, train_seed: int, device: module.torch.device) -> module.Dict[str, float]:
        if model_kind == 'sklearn':
            flat = module.np.asarray(x, dtype=module.np.float32).reshape(len(x), -1)
            prediction = model.predict(flat)
            probabilities = module.all_models.classical.align_probabilities(model, model.predict_proba(flat))
            return module.all_models.classical.calculate_metrics(y, prediction, probabilities)
        if model_kind == 'cnn':
            loader = module.four_stage.make_loader(x, y, int(payload['config']['batch_size']), False, train_seed)
            prediction = module.four_stage.predict(model, loader, device, module.nn.CrossEntropyLoss())
            return {'loss': float(prediction['loss']), **module.four_stage.full_metrics(prediction['y_true'], prediction['y_pred'], prediction['probabilities'])}
        loader = module.all_models.make_loader(x, y, int(payload['config']['batch_size']), False, train_seed)
        prediction = module.all_models.predict_neural(model_name, model, loader, device)
        return module.all_models.full_metrics(prediction['y_true'], prediction['y_pred'], prediction['probabilities'])
    module.evaluate_locked = evaluate_locked

    def perturbation_seed(split_seed: int, family_code: int, level_index: int, repetition: int) -> int:
        return int(split_seed * 100000 + family_code * 10000 + level_index * 100 + repetition)
    module.perturbation_seed = perturbation_seed

    def generate_conditions(arrays: module.Dict[str, module.np.ndarray], split_seed: int) -> module.List[module.Tuple[str, float, int, int, module.np.ndarray]]:
        train_flat = arrays['train_x'].reshape(len(arrays['train_x']), -1)
        test_flat = arrays['test_x'].reshape(len(arrays['test_x']), -1)
        feature_std = module.np.std(train_flat, axis=0, ddof=1)
        feature_mean = module.np.mean(train_flat, axis=0)
        safe_std = module.np.where(feature_std > 0, feature_std, 1.0)
        conditions: module.List[module.Tuple[str, float, int, int, module.np.ndarray]] = []
        conditions.append(('Clean', 0.0, 0, -1, arrays['test_x'].copy()))
        for (level_index, level) in enumerate(module.NOISE_LEVELS, start=1):
            condition_name = f'GaussianNoise_{int(level * 100)}pct'
            for repetition in range(1, module.PERTURBATION_REPETITIONS + 1):
                rng = module.np.random.default_rng(module.perturbation_seed(split_seed, 1, level_index, repetition))
                noise = rng.normal(loc=0.0, scale=level * safe_std, size=test_flat.shape)
                perturbed = (test_flat + noise).astype(module.np.float32).reshape(arrays['test_x'].shape)
                conditions.append((condition_name, level, repetition, -1, perturbed))
        for (level_index, level) in enumerate(module.BIAS_LEVELS, start=1):
            condition_name = f'SensorBias_{int(level * 100)}pct'
            for repetition in range(1, module.PERTURBATION_REPETITIONS + 1):
                rng = module.np.random.default_rng(module.perturbation_seed(split_seed, 2, level_index, repetition))
                signs = rng.choice(module.np.asarray([-1.0, 1.0]), size=module.NUM_FEATURES)
                bias = level * safe_std * signs
                perturbed = (test_flat + bias).astype(module.np.float32).reshape(arrays['test_x'].shape)
                conditions.append((condition_name, level, repetition, -1, perturbed))
        for feature_index in range(module.NUM_FEATURES):
            perturbed = test_flat.copy()
            perturbed[:, feature_index] = feature_mean[feature_index]
            conditions.append(('OneSensorMissing', float('nan'), feature_index + 1, feature_index, perturbed.astype(module.np.float32).reshape(arrays['test_x'].shape)))
        return conditions
    module.generate_conditions = generate_conditions

    def run_one_split(complete: module.Dict[str, module.Any], groups: module.np.ndarray, split_seed: int, train_seed: int, device: module.torch.device) -> None:
        seed_dir = module.OUTPUT_ROOT / f'seed_{train_seed}'
        seed_dir.mkdir(parents=True, exist_ok=True)
        result_path = seed_dir / 'robustness_metrics.csv'
        if result_path.exists():
            module.print(f'seed {train_seed}: existing robustness file found, skipping')
            return
        (arrays, _) = module.repeated.prepare_one_split(complete, groups, split_seed, train_seed, seed_dir)
        conditions = module.generate_conditions(arrays, split_seed)
        rows: module.List[module.Dict[str, module.Any]] = []
        for model_name in module.MODEL_ORDER:
            module.print(f'  Loading locked {model_name}')
            (model_kind, model, payload) = module.load_locked_model(model_name, train_seed, device)
            for (condition_name, level, repetition, feature_index, perturbed_x) in conditions:
                metrics = module.evaluate_locked(model_name, model_kind, model, payload, perturbed_x, arrays['test_y'], train_seed, device)
                row = {'split_seed': split_seed, 'train_search_seed': train_seed, 'model': model_name, 'condition': condition_name, 'level': level, 'repetition': repetition, 'missing_feature_index': feature_index}
                row.update(metrics)
                rows.append(row)
            del model
            if module.torch.cuda.is_available():
                module.torch.cuda.empty_cache()
        module.pd.DataFrame(rows).to_csv(result_path, index=False, encoding='utf-8-sig')
    module.run_one_split = run_one_split

    def collect_raw_results() -> module.pd.DataFrame:
        frames: module.List[module.pd.DataFrame] = []
        for (_, train_seed) in module.RUNS:
            path = module.OUTPUT_ROOT / f'seed_{train_seed}' / 'robustness_metrics.csv'
            if path.exists():
                frames.append(module.pd.read_csv(path))
        if not frames:
            return module.pd.DataFrame()
        raw = module.pd.concat(frames, ignore_index=True)
        raw.to_csv(module.OUTPUT_ROOT / 'all_robustness_metrics.csv', index=False, encoding='utf-8-sig')
        return raw
    module.collect_raw_results = collect_raw_results

    def build_per_split_table(raw: module.pd.DataFrame) -> module.pd.DataFrame:
        rows: module.List[module.Dict[str, module.Any]] = []
        ordinary = raw[raw['condition'] != 'OneSensorMissing']
        for ((split_seed, train_seed, model, condition), group) in ordinary.groupby(['split_seed', 'train_search_seed', 'model', 'condition'], sort=False):
            row = {'split_seed': split_seed, 'train_search_seed': train_seed, 'model': model, 'condition': condition}
            for metric in module.METRIC_NAMES:
                row[metric] = float(group[metric].mean())
            rows.append(row)
        missing = raw[raw['condition'] == 'OneSensorMissing']
        for ((split_seed, train_seed, model), group) in missing.groupby(['split_seed', 'train_search_seed', 'model'], sort=False):
            mean_row = {'split_seed': split_seed, 'train_search_seed': train_seed, 'model': model, 'condition': 'OneSensorMissing_mean'}
            worst_row = {'split_seed': split_seed, 'train_search_seed': train_seed, 'model': model, 'condition': 'OneSensorMissing_worst'}
            for metric in module.METRIC_NAMES:
                values = group[metric].astype(float)
                mean_row[metric] = float(values.mean())
                if metric == 'loss':
                    worst_row[metric] = float(values.max())
                else:
                    worst_row[metric] = float(values.min())
            rows.extend([mean_row, worst_row])
        per_split = module.pd.DataFrame(rows)
        per_split.to_csv(module.OUTPUT_ROOT / 'per_split_robustness_metrics.csv', index=False, encoding='utf-8-sig')
        return per_split
    module.build_per_split_table = build_per_split_table

    def write_summary(per_split: module.pd.DataFrame) -> None:
        rows: module.List[module.Dict[str, module.Any]] = []
        for ((model, condition), group) in per_split.groupby(['model', 'condition'], sort=False):
            row: module.Dict[str, module.Any] = {'model': model, 'condition': condition, 'n_splits': int(len(group))}
            for metric in module.METRIC_NAMES:
                values = group[metric].astype(float).to_numpy()
                mean = float(module.np.nanmean(values))
                sd = float(module.np.nanstd(values, ddof=1))
                critical = float(module.student_t.ppf(0.975, df=len(values) - 1))
                half_width = critical * sd / module.math.sqrt(len(values))
                row[f'{metric}_mean'] = mean
                row[f'{metric}_sd'] = sd
                row[f'{metric}_ci95_low'] = mean - half_width
                row[f'{metric}_ci95_high'] = mean + half_width
            rows.append(row)
        summary = module.pd.DataFrame(rows)
        summary['model'] = module.pd.Categorical(summary['model'], module.MODEL_ORDER, ordered=True)
        summary['condition'] = module.pd.Categorical(summary['condition'], module.CONDITION_ORDER, ordered=True)
        summary.sort_values(['condition', 'model']).to_csv(module.OUTPUT_ROOT / 'paper_table_robustness_student_t_ci.csv', index=False, encoding='utf-8-sig')
        summary[summary['condition'] != 'Clean'].sort_values(['condition', 'model']).to_csv(module.OUTPUT_ROOT / 'paper_table_robustness_perturbed_only_student_t_ci.csv', index=False, encoding='utf-8-sig')
    module.write_summary = write_summary

    def write_composite_scores(per_split: module.pd.DataFrame) -> None:
        included_conditions = ['GaussianNoise_1pct', 'GaussianNoise_3pct', 'GaussianNoise_5pct', 'SensorBias_1pct', 'SensorBias_3pct', 'SensorBias_5pct', 'OneSensorMissing_mean']
        selected = per_split[per_split['condition'].isin(included_conditions)].copy()
        rows: module.List[module.Dict[str, module.Any]] = []
        for ((split_seed, train_seed, model), group) in selected.groupby(['split_seed', 'train_search_seed', 'model'], sort=False):
            rows.append({'split_seed': split_seed, 'train_search_seed': train_seed, 'model': model, 'robust_accuracy_mean': float(group['accuracy'].mean()), 'robust_macro_f1_mean': float(group['macro_f1'].mean()), 'conditions': int(len(group))})
        scores = module.pd.DataFrame(rows)
        scores.to_csv(module.OUTPUT_ROOT / 'per_split_composite_robustness.csv', index=False, encoding='utf-8-sig')
        summary_rows: module.List[module.Dict[str, module.Any]] = []
        for (model, group) in scores.groupby('model', sort=False):
            row: module.Dict[str, module.Any] = {'model': model, 'n_splits': len(group)}
            for metric in ('robust_accuracy_mean', 'robust_macro_f1_mean'):
                values = group[metric].to_numpy(dtype=float)
                mean = float(module.np.mean(values))
                sd = float(module.np.std(values, ddof=1))
                critical = float(module.student_t.ppf(0.975, df=len(values) - 1))
                half_width = critical * sd / module.math.sqrt(len(values))
                row[f'{metric}_mean'] = mean
                row[f'{metric}_sd'] = sd
                row[f'{metric}_ci95_low'] = mean - half_width
                row[f'{metric}_ci95_high'] = mean + half_width
            summary_rows.append(row)
        summary = module.pd.DataFrame(summary_rows)
        summary['model'] = module.pd.Categorical(summary['model'], module.MODEL_ORDER, ordered=True)
        summary.sort_values('model').to_csv(module.OUTPUT_ROOT / 'paper_table_composite_robustness.csv', index=False, encoding='utf-8-sig')
        proposed = 'NSGAII_BO_CNN'
        pivot = scores.pivot(index='split_seed', columns='model', values='robust_macro_f1_mean')
        comparison_rows: module.List[module.Dict[str, module.Any]] = []
        for model in module.MODEL_ORDER:
            if model == proposed or model not in pivot.columns:
                continue
            paired = pivot[[proposed, model]].dropna()
            difference = paired[proposed].to_numpy() - paired[model].to_numpy()
            observed = abs(float(module.np.mean(difference)))
            extreme = 0
            total = 2 ** len(difference)
            for mask in range(total):
                signs = module.np.asarray([1.0 if mask >> index & 1 else -1.0 for index in range(len(difference))])
                if abs(float(module.np.mean(signs * difference))) >= observed - 1e-15:
                    extreme += 1
            comparison_rows.append({'proposed_model': proposed, 'comparison_model': model, 'n_pairs': len(difference), 'mean_macro_f1_difference': float(module.np.mean(difference)), 'wins_proposed': int(module.np.sum(difference > 1e-12)), 'ties': int(module.np.sum(module.np.abs(difference) <= 1e-12)), 'wins_comparison': int(module.np.sum(difference < -1e-12)), 'paired_t_p_raw': float(module.ttest_rel(paired[proposed], paired[model]).pvalue), 'exact_sign_flip_p_raw': float(extreme / total)})
        comparisons = module.pd.DataFrame(comparison_rows)
        if not comparisons.empty:
            for (source_column, output_column) in (('paired_t_p_raw', 'paired_t_p_holm'), ('exact_sign_flip_p_raw', 'exact_sign_flip_p_holm')):
                values = comparisons[source_column].to_numpy(dtype=float)
                order = module.np.argsort(values)
                adjusted = module.np.empty(len(values), dtype=float)
                running = 0.0
                for (rank, index) in enumerate(order):
                    running = max(running, (len(values) - rank) * values[index])
                    adjusted[index] = min(1.0, running)
                comparisons[output_column] = adjusted
        comparisons.to_csv(module.OUTPUT_ROOT / 'paired_tests_composite_robustness.csv', index=False, encoding='utf-8-sig')
    module.write_composite_scores = write_composite_scores

    def refresh_outputs() -> None:
        raw = module.collect_raw_results()
        if raw.empty:
            return
        per_split = module.build_per_split_table(raw)
        if per_split['split_seed'].nunique() < 2:
            return
        module.write_summary(per_split)
        module.write_composite_scores(per_split)
    module.refresh_outputs = refresh_outputs

    def main() -> None:
        module.validate_or_create_contract()
        complete = module.repeated.load_stored_complete_dataset()
        groups = module.repeated.exact_feature_groups(complete['x_stored'])
        device = module.torch.device('cuda' if module.torch.cuda.is_available() else 'cpu')
        module.print(f'Device: {device}')
        module.print(f'Output: {module.OUTPUT_ROOT}')
        for (split_seed, train_seed) in module.RUNS:
            module.print(f'\n========== split_seed={split_seed}, train_search_seed={train_seed} ==========')
            module.run_one_split(complete, groups, split_seed, train_seed, device)
            module.refresh_outputs()
        module.refresh_outputs()
        module.print('\nRobustness experiment completed.')
        module.print('Condition table:', module.OUTPUT_ROOT / 'paper_table_robustness_student_t_ci.csv')
        module.print('Perturbed-only paper table:', module.OUTPUT_ROOT / 'paper_table_robustness_perturbed_only_student_t_ci.csv')
        module.print('Composite table:', module.OUTPUT_ROOT / 'paper_table_composite_robustness.csv')
    module.main = main
    return module

def build_refinement():
    module = _ModuleType('ventilation_' + __name__ + '_' + str(next(_module_ids)))
    module.__file__ = __file__
    module.print = print
    _sys.modules[module.__name__] = module
    import copy
    module.copy = copy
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
    import sys
    module.sys = sys
    import time
    module.time = time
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
    import pandas as pd
    module.pd = pd
    import torch
    module.torch = torch
    import torch.nn as nn
    module.nn = nn
    from scipy.stats import t as student_t
    module.student_t = student_t
    from scipy.stats import ttest_rel
    module.ttest_rel = ttest_rel
    module.SCRIPT_DIR = module.Path(module.__file__).resolve().parent
    module.FOUR_STAGE_SCRIPT = module.SCRIPT_DIR / 'models.py'
    module.REPEATED_SCRIPT = module.SCRIPT_DIR / 'models.py'
    module.ROBUSTNESS_SCRIPT = module.SCRIPT_DIR / 'models.py'
    module.CNN_ROOT = module.SCRIPT_DIR / 'results_repeated_split' / 'formal_v1'
    module.REFERENCE_ROOT = module.SCRIPT_DIR / 'results_robustness' / 'formal_v1'
    module.OUTPUT_ROOT = module.SCRIPT_DIR / 'results_robust_finetuning' / 'formal_v1'
    module.RUNS: module.List[module.Tuple[int, int]] = [(101, 42), (202, 52), (303, 62), (404, 72), (505, 82)]
    module.ORIGINAL_MODEL = 'NSGAII_BO_CNN'
    module.ROBUST_MODEL = 'Robust_NSGAII_BO_CNN'
    module.COMPARISON_MODELS = ['NSGAII_BO_CNN', 'Tuned_KNN']
    module.FINE_TUNE_EPOCHS = 35
    module.MIN_FINE_TUNE_EPOCHS = 8
    module.EARLY_STOP_PATIENCE = 10
    module.ROBUST_LEARNING_RATE = 0.0001
    module.CLEAN_MACRO_F1_TOLERANCE = 0.005
    module.AUGMENTATION_LEVEL_MIN = 0.01
    module.AUGMENTATION_LEVEL_MAX = 0.05
    module.LOSS_WEIGHTS = {'clean': 0.4, 'gaussian_noise': 0.2, 'sensor_bias': 0.2, 'one_sensor_missing': 0.2}
    module.METRIC_NAMES = ['accuracy', 'macro_precision', 'macro_recall', 'macro_f1', 'macro_auc_ovr', 'micro_auc_ovr', 'loss']
    module.COMPOSITE_CONDITIONS = ['GaussianNoise_1pct', 'GaussianNoise_3pct', 'GaussianNoise_5pct', 'SensorBias_1pct', 'SensorBias_3pct', 'SensorBias_5pct', 'OneSensorMissing_mean']
    module.four_stage = build_single_cnn()
    module.repeated = build_grouped_data()
    module.robustness = build_measurement_conditions()

    def json_default(value: module.Any) -> module.Any:
        if isinstance(value, module.Path):
            return str(value)
        if isinstance(value, (module.np.integer,)):
            return int(value)
        if isinstance(value, (module.np.floating,)):
            return float(value)
        if isinstance(value, module.np.ndarray):
            return value.tolist()
        raise TypeError(f'Cannot serialize {type(value)}')
    module.json_default = json_default

    def save_json(path: module.Path, payload: module.Any) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open('w', encoding='utf-8') as handle:
            module.json.dump(payload, handle, indent=2, ensure_ascii=False, default=module.json_default)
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
        required = [module.FOUR_STAGE_SCRIPT, module.REPEATED_SCRIPT, module.ROBUSTNESS_SCRIPT, module.REFERENCE_ROOT / 'all_robustness_metrics.csv']
        for (_, train_seed) in module.RUNS:
            required.extend([module.CNN_ROOT / f'seed_{train_seed}' / 'selected_models' / module.ORIGINAL_MODEL / 'best_model.pt', module.CNN_ROOT / f'seed_{train_seed}' / 'selected_models' / module.ORIGINAL_MODEL / 'metrics.json'])
        missing = [str(path) for path in required if not path.exists()]
        if missing:
            raise FileNotFoundError('Missing completed prerequisite: ' + ', '.join(missing))
        module.OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
        contract_path = module.OUTPUT_ROOT / 'robust_finetuning_contract.json'
        payload = {'experiment': 'training-only robust fine-tuning of locked NSGA-II-BO-CNN', 'dataset': 'unchanged 10,000-sample dataset', 'split_protocol': 'same five grouped 8:1:1 splits as 01B and 05', 'runs': [{'split_seed': split_seed, 'train_search_seed': train_seed} for (split_seed, train_seed) in module.RUNS], 'fine_tune_epochs': module.FINE_TUNE_EPOCHS, 'minimum_fine_tune_epochs': module.MIN_FINE_TUNE_EPOCHS, 'early_stop_patience': module.EARLY_STOP_PATIENCE, 'learning_rate': module.ROBUST_LEARNING_RATE, 'clean_macro_f1_tolerance': module.CLEAN_MACRO_F1_TOLERANCE, 'augmentation_level_range': [module.AUGMENTATION_LEVEL_MIN, module.AUGMENTATION_LEVEL_MAX], 'loss_weights': module.LOSS_WEIGHTS, 'checkpoint_selection': 'maximize validation perturbation Macro-F1 subject to clean validation Macro-F1 >= original clean Macro-F1 - 0.005', 'test_conditions': 'identical generator and seeds from 05_run_robustness.py', 'four_stage_script_sha256': module.sha256_file(module.FOUR_STAGE_SCRIPT), 'repeated_split_script_sha256': module.sha256_file(module.REPEATED_SCRIPT), 'robustness_script_sha256': module.sha256_file(module.ROBUSTNESS_SCRIPT), 'reference_robustness_metrics_sha256': module.sha256_file(module.REFERENCE_ROOT / 'all_robustness_metrics.csv')}
        if contract_path.exists():
            old = module.load_json(contract_path)
            if old != payload:
                raise RuntimeError('Robust fine-tuning contract changed. Use a new output folder instead of mixing incompatible results.')
        else:
            module.save_json(contract_path, payload)
    module.validate_or_create_contract = validate_or_create_contract

    def load_original_model(train_seed: int, device: module.torch.device) -> module.Tuple[module.nn.Module, module.Dict[str, module.Any], module.Path]:
        model_dir = module.CNN_ROOT / f'seed_{train_seed}' / 'selected_models' / module.ORIGINAL_MODEL
        payload = module.load_json(model_dir / 'metrics.json')
        checkpoint_path = model_dir / 'best_model.pt'
        checkpoint = module.torch.load(checkpoint_path, map_location=device, weights_only=True)
        model = module.four_stage.CommonCNN(payload['config']).to(device)
        model.load_state_dict(checkpoint['state_dict'])
        return (model, payload, checkpoint_path)
    module.load_original_model = load_original_model

    def training_feature_statistics(arrays: module.Dict[str, module.np.ndarray]) -> module.Tuple[module.np.ndarray, module.np.ndarray]:
        train_flat = arrays['train_x'].reshape(len(arrays['train_x']), -1)
        mean = module.np.mean(train_flat, axis=0).astype(module.np.float32)
        std = module.np.std(train_flat, axis=0, ddof=1).astype(module.np.float32)
        std = module.np.where(std > 0, std, 1.0).astype(module.np.float32)
        return (mean, std)
    module.training_feature_statistics = training_feature_statistics

    def augmented_batch(x: module.torch.Tensor, feature_mean: module.torch.Tensor, feature_std: module.torch.Tensor) -> module.torch.Tensor:
        batch_size = x.shape[0]
        device = x.device
        noise_level = module.torch.empty((batch_size, 1, 1), device=device).uniform_(module.AUGMENTATION_LEVEL_MIN, module.AUGMENTATION_LEVEL_MAX)
        noisy = x + module.torch.randn_like(x) * feature_std * noise_level
        bias_level = float(module.torch.empty((), device=device).uniform_(module.AUGMENTATION_LEVEL_MIN, module.AUGMENTATION_LEVEL_MAX).item())
        signs = module.torch.where(module.torch.rand((1, 1, x.shape[2]), device=device) < 0.5, -module.torch.ones((1, 1, x.shape[2]), device=device), module.torch.ones((1, 1, x.shape[2]), device=device))
        biased = x + bias_level * feature_std * signs
        missing = x.clone()
        missing_index = module.torch.randint(0, x.shape[2], (batch_size,), device=device)
        row_index = module.torch.arange(batch_size, device=device)
        missing[row_index, 0, missing_index] = feature_mean[0, 0, missing_index]
        return module.torch.cat([x, noisy, biased, missing], dim=0)
    module.augmented_batch = augmented_batch

    def evaluate_cnn(model: module.nn.Module, x: module.np.ndarray, y: module.np.ndarray, batch_size: int, seed: int, device: module.torch.device) -> module.Dict[str, module.Any]:
        loader = module.four_stage.make_loader(x, y, batch_size, False, seed)
        return module.four_stage.predict(model, loader, device, module.nn.CrossEntropyLoss())
    module.evaluate_cnn = evaluate_cnn

    def fixed_validation_conditions(arrays: module.Dict[str, module.np.ndarray], split_seed: int) -> module.List[module.Tuple[str, module.np.ndarray]]:
        train_flat = arrays['train_x'].reshape(len(arrays['train_x']), -1)
        validation_flat = arrays['val_x'].reshape(len(arrays['val_x']), -1)
        feature_mean = module.np.mean(train_flat, axis=0)
        feature_std = module.np.std(train_flat, axis=0, ddof=1)
        feature_std = module.np.where(feature_std > 0, feature_std, 1.0)
        shape = arrays['val_x'].shape
        conditions: module.List[module.Tuple[str, module.np.ndarray]] = [('Clean', arrays['val_x'].copy())]
        for (level_index, level) in enumerate((0.01, 0.03, 0.05), start=1):
            rng = module.np.random.default_rng(module.robustness.perturbation_seed(split_seed + 9000, 1, level_index, 1))
            noise = rng.normal(0.0, level * feature_std, size=validation_flat.shape)
            conditions.append((f'GaussianNoise_{int(level * 100)}pct', (validation_flat + noise).astype(module.np.float32).reshape(shape)))
        for (level_index, level) in enumerate((0.01, 0.03, 0.05), start=1):
            rng = module.np.random.default_rng(module.robustness.perturbation_seed(split_seed + 9000, 2, level_index, 1))
            signs = rng.choice(module.np.asarray([-1.0, 1.0]), size=validation_flat.shape[1])
            conditions.append((f'SensorBias_{int(level * 100)}pct', (validation_flat + level * feature_std * signs).astype(module.np.float32).reshape(shape)))
        for feature_index in range(validation_flat.shape[1]):
            missing = validation_flat.copy()
            missing[:, feature_index] = feature_mean[feature_index]
            conditions.append((f'OneSensorMissing_{feature_index + 1:02d}', missing.astype(module.np.float32).reshape(shape)))
        return conditions
    module.fixed_validation_conditions = fixed_validation_conditions

    def validation_scores(model: module.nn.Module, arrays: module.Dict[str, module.np.ndarray], conditions: module.Sequence[module.Tuple[str, module.np.ndarray]], batch_size: int, train_seed: int, device: module.torch.device) -> module.Dict[str, float]:
        condition_scores: module.Dict[str, float] = {}
        condition_accuracy: module.Dict[str, float] = {}
        for (condition_name, x) in conditions:
            result = module.evaluate_cnn(model, x, arrays['val_y'], batch_size, train_seed, device)
            condition_scores[condition_name] = float(result['macro_f1'])
            condition_accuracy[condition_name] = float(result['accuracy'])
        missing_f1 = module.np.mean([value for (name, value) in condition_scores.items() if name.startswith('OneSensorMissing_')])
        missing_accuracy = module.np.mean([value for (name, value) in condition_accuracy.items() if name.startswith('OneSensorMissing_')])
        robust_f1_parts = [condition_scores['GaussianNoise_1pct'], condition_scores['GaussianNoise_3pct'], condition_scores['GaussianNoise_5pct'], condition_scores['SensorBias_1pct'], condition_scores['SensorBias_3pct'], condition_scores['SensorBias_5pct'], float(missing_f1)]
        robust_accuracy_parts = [condition_accuracy['GaussianNoise_1pct'], condition_accuracy['GaussianNoise_3pct'], condition_accuracy['GaussianNoise_5pct'], condition_accuracy['SensorBias_1pct'], condition_accuracy['SensorBias_3pct'], condition_accuracy['SensorBias_5pct'], float(missing_accuracy)]
        return {'clean_macro_f1': condition_scores['Clean'], 'clean_accuracy': condition_accuracy['Clean'], 'robust_macro_f1': float(module.np.mean(robust_f1_parts)), 'robust_accuracy': float(module.np.mean(robust_accuracy_parts)), 'missing_macro_f1': float(missing_f1), 'missing_accuracy': float(missing_accuracy)}
    module.validation_scores = validation_scores

    def fine_tune_one_split(arrays: module.Dict[str, module.np.ndarray], split_seed: int, train_seed: int, device: module.torch.device, seed_dir: module.Path) -> module.Tuple[module.nn.Module, module.Dict[str, module.Any]]:
        model_dir = seed_dir / 'selected_models' / module.ROBUST_MODEL
        checkpoint_path = model_dir / 'best_model.pt'
        metadata_path = model_dir / 'metrics.json'
        history_path = model_dir / 'history.csv'
        (original_model, original_payload, original_checkpoint) = module.load_original_model(train_seed, device)
        config = original_payload['config']
        batch_size = int(config['batch_size'])
        if checkpoint_path.exists() and metadata_path.exists() and history_path.exists():
            saved = module.torch.load(checkpoint_path, map_location=device, weights_only=True)
            model = module.four_stage.CommonCNN(config).to(device)
            model.load_state_dict(saved['state_dict'])
            return (model, module.load_json(metadata_path))
        model_dir.mkdir(parents=True, exist_ok=True)
        module.four_stage.seed_everything(train_seed + 60000)
        model = original_model
        conditions = module.fixed_validation_conditions(arrays, split_seed)
        reference_scores = module.validation_scores(model, arrays, conditions, batch_size, train_seed, device)
        clean_floor = reference_scores['clean_macro_f1'] - module.CLEAN_MACRO_F1_TOLERANCE
        best_state = module.copy.deepcopy(model.state_dict())
        best_epoch = 0
        best_scores = dict(reference_scores)
        epochs_without_improvement = 0
        optimizer = module.torch.optim.AdamW(model.parameters(), lr=module.ROBUST_LEARNING_RATE, weight_decay=float(config.get('weight_decay', 0.0)))
        scheduler = module.torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=module.FINE_TUNE_EPOCHS, eta_min=module.ROBUST_LEARNING_RATE * 0.1)
        criterion_none = module.nn.CrossEntropyLoss(reduction='none')
        (feature_mean_np, feature_std_np) = module.training_feature_statistics(arrays)
        feature_mean = module.torch.from_numpy(feature_mean_np).view(1, 1, -1).to(device)
        feature_std = module.torch.from_numpy(feature_std_np).view(1, 1, -1).to(device)
        train_loader = module.four_stage.make_loader(arrays['train_x'], arrays['train_y'], batch_size, True, train_seed + 60000)
        history_rows: module.List[module.Dict[str, module.Any]] = [{'epoch': 0, 'learning_rate': 0.0, 'train_weighted_loss': float('nan'), 'validation_clean_accuracy': reference_scores['clean_accuracy'], 'validation_clean_macro_f1': reference_scores['clean_macro_f1'], 'validation_robust_accuracy': reference_scores['robust_accuracy'], 'validation_robust_macro_f1': reference_scores['robust_macro_f1'], 'validation_missing_accuracy': reference_scores['missing_accuracy'], 'validation_missing_macro_f1': reference_scores['missing_macro_f1'], 'clean_floor': clean_floor, 'eligible': True, 'selected_so_far': True}]
        start_time = module.time.perf_counter()
        for epoch in range(1, module.FINE_TUNE_EPOCHS + 1):
            module.four_stage.seed_everything(train_seed + 60000 + epoch)
            model.train()
            total_loss = 0.0
            total_examples = 0
            for (x_batch, y_batch) in train_loader:
                x_batch = x_batch.to(device, non_blocking=True)
                y_batch = y_batch.to(device, non_blocking=True)
                optimizer.zero_grad(set_to_none=True)
                augmented = module.augmented_batch(x_batch, feature_mean, feature_std)
                repeated_y = y_batch.repeat(4)
                logits = model(augmented)
                losses = criterion_none(logits, repeated_y).reshape(4, len(y_batch)).mean(dim=1)
                weighted_loss = module.LOSS_WEIGHTS['clean'] * losses[0] + module.LOSS_WEIGHTS['gaussian_noise'] * losses[1] + module.LOSS_WEIGHTS['sensor_bias'] * losses[2] + module.LOSS_WEIGHTS['one_sensor_missing'] * losses[3]
                weighted_loss.backward()
                module.torch.nn.utils.clip_grad_norm_(model.parameters(), float(config.get('clipnorm', 1.0)))
                optimizer.step()
                total_loss += float(weighted_loss.item()) * len(y_batch)
                total_examples += len(y_batch)
            scheduler.step()
            scores = module.validation_scores(model, arrays, conditions, batch_size, train_seed, device)
            eligible = scores['clean_macro_f1'] >= clean_floor - 1e-12
            better_robust = scores['robust_macro_f1'] > best_scores['robust_macro_f1'] + 1e-12
            tied_robust = abs(scores['robust_macro_f1'] - best_scores['robust_macro_f1']) <= 1e-12
            better_clean = scores['clean_macro_f1'] > best_scores['clean_macro_f1']
            selected = bool(eligible and (better_robust or (tied_robust and better_clean)))
            if selected:
                best_state = module.copy.deepcopy(model.state_dict())
                best_epoch = epoch
                best_scores = dict(scores)
                epochs_without_improvement = 0
            else:
                epochs_without_improvement += 1
            history_rows.append({'epoch': epoch, 'learning_rate': float(optimizer.param_groups[0]['lr']), 'train_weighted_loss': total_loss / max(total_examples, 1), 'validation_clean_accuracy': scores['clean_accuracy'], 'validation_clean_macro_f1': scores['clean_macro_f1'], 'validation_robust_accuracy': scores['robust_accuracy'], 'validation_robust_macro_f1': scores['robust_macro_f1'], 'validation_missing_accuracy': scores['missing_accuracy'], 'validation_missing_macro_f1': scores['missing_macro_f1'], 'clean_floor': clean_floor, 'eligible': eligible, 'selected_so_far': selected})
            module.print(f"    epoch {epoch:02d}: clean F1={scores['clean_macro_f1']:.6f}, robust F1={scores['robust_macro_f1']:.6f}, missing F1={scores['missing_macro_f1']:.6f}")
            if epoch >= module.MIN_FINE_TUNE_EPOCHS and epochs_without_improvement >= module.EARLY_STOP_PATIENCE:
                break
        elapsed = module.time.perf_counter() - start_time
        model.load_state_dict(best_state)
        module.torch.save({'state_dict': best_state, 'config': config, 'split_seed': split_seed, 'train_search_seed': train_seed, 'best_epoch': best_epoch}, checkpoint_path)
        module.pd.DataFrame(history_rows).to_csv(history_path, index=False, encoding='utf-8-sig')
        metadata = {'model': module.ROBUST_MODEL, 'base_model': module.ORIGINAL_MODEL, 'split_seed': split_seed, 'train_search_seed': train_seed, 'config': config, 'parameter_count': int(original_payload['parameter_count']), 'original_checkpoint': str(original_checkpoint), 'original_checkpoint_sha256': module.sha256_file(original_checkpoint), 'best_epoch': best_epoch, 'reference_validation': reference_scores, 'selected_validation': best_scores, 'clean_macro_f1_floor': clean_floor, 'training_seconds': elapsed, 'augmentation': {'level_range': [module.AUGMENTATION_LEVEL_MIN, module.AUGMENTATION_LEVEL_MAX], 'loss_weights': module.LOSS_WEIGHTS, 'missing_imputation': 'corresponding training-feature mean'}}
        module.save_json(metadata_path, metadata)
        return (model, metadata)
    module.fine_tune_one_split = fine_tune_one_split

    def evaluate_robust_model_on_test(model: module.nn.Module, metadata: module.Dict[str, module.Any], arrays: module.Dict[str, module.np.ndarray], split_seed: int, train_seed: int, device: module.torch.device) -> module.pd.DataFrame:
        rows: module.List[module.Dict[str, module.Any]] = []
        conditions = module.robustness.generate_conditions(arrays, split_seed)
        payload = {'config': metadata['config']}
        for (condition_name, level, repetition, feature_index, perturbed_x) in conditions:
            metrics = module.robustness.evaluate_locked(module.ROBUST_MODEL, 'cnn', model, payload, perturbed_x, arrays['test_y'], train_seed, device)
            row = {'split_seed': split_seed, 'train_search_seed': train_seed, 'model': module.ROBUST_MODEL, 'condition': condition_name, 'level': level, 'repetition': repetition, 'missing_feature_index': feature_index}
            row.update(metrics)
            rows.append(row)
        return module.pd.DataFrame(rows)
    module.evaluate_robust_model_on_test = evaluate_robust_model_on_test

    def run_one_split(complete: module.Dict[str, module.Any], groups: module.np.ndarray, split_seed: int, train_seed: int, device: module.torch.device) -> None:
        seed_dir = module.OUTPUT_ROOT / f'seed_{train_seed}'
        seed_dir.mkdir(parents=True, exist_ok=True)
        result_path = seed_dir / 'robustness_metrics.csv'
        if result_path.exists():
            module.print(f'seed {train_seed}: existing robust fine-tuning result found, skipping')
            return
        (arrays, _) = module.repeated.prepare_one_split(complete, groups, split_seed, train_seed, seed_dir)
        module.print('  Robust fine-tuning locked final CNN')
        (model, metadata) = module.fine_tune_one_split(arrays, split_seed, train_seed, device, seed_dir)
        module.print('  Locked test evaluation')
        frame = module.evaluate_robust_model_on_test(model, metadata, arrays, split_seed, train_seed, device)
        frame.to_csv(result_path, index=False, encoding='utf-8-sig')
        del model
        if module.torch.cuda.is_available():
            module.torch.cuda.empty_cache()
    module.run_one_split = run_one_split

    def collect_robust_rows() -> module.pd.DataFrame:
        frames: module.List[module.pd.DataFrame] = []
        for (_, train_seed) in module.RUNS:
            path = module.OUTPUT_ROOT / f'seed_{train_seed}' / 'robustness_metrics.csv'
            if path.exists():
                frames.append(module.pd.read_csv(path))
        if not frames:
            return module.pd.DataFrame()
        raw = module.pd.concat(frames, ignore_index=True)
        raw.to_csv(module.OUTPUT_ROOT / 'all_robust_finetuning_metrics.csv', index=False, encoding='utf-8-sig')
        return raw
    module.collect_robust_rows = collect_robust_rows

    def build_per_split_table(raw: module.pd.DataFrame) -> module.pd.DataFrame:
        rows: module.List[module.Dict[str, module.Any]] = []
        ordinary = raw[raw['condition'] != 'OneSensorMissing']
        for ((split_seed, train_seed, model, condition), group) in ordinary.groupby(['split_seed', 'train_search_seed', 'model', 'condition'], sort=False):
            row: module.Dict[str, module.Any] = {'split_seed': split_seed, 'train_search_seed': train_seed, 'model': model, 'condition': condition}
            for metric in module.METRIC_NAMES:
                row[metric] = float(group[metric].mean())
            rows.append(row)
        missing = raw[raw['condition'] == 'OneSensorMissing']
        for ((split_seed, train_seed, model), group) in missing.groupby(['split_seed', 'train_search_seed', 'model'], sort=False):
            mean_row: module.Dict[str, module.Any] = {'split_seed': split_seed, 'train_search_seed': train_seed, 'model': model, 'condition': 'OneSensorMissing_mean'}
            worst_row: module.Dict[str, module.Any] = {'split_seed': split_seed, 'train_search_seed': train_seed, 'model': model, 'condition': 'OneSensorMissing_worst'}
            for metric in module.METRIC_NAMES:
                values = group[metric].astype(float)
                mean_row[metric] = float(values.mean())
                worst_row[metric] = float(values.max()) if metric == 'loss' else float(values.min())
            rows.extend([mean_row, worst_row])
        return module.pd.DataFrame(rows)
    module.build_per_split_table = build_per_split_table

    def t_summary(per_split: module.pd.DataFrame) -> module.pd.DataFrame:
        rows: module.List[module.Dict[str, module.Any]] = []
        for ((model, condition), group) in per_split.groupby(['model', 'condition'], sort=False):
            row: module.Dict[str, module.Any] = {'model': model, 'condition': condition, 'n_splits': int(len(group))}
            for metric in module.METRIC_NAMES:
                values = group[metric].to_numpy(dtype=float)
                mean = float(module.np.nanmean(values))
                sd = float(module.np.nanstd(values, ddof=1))
                critical = float(module.student_t.ppf(0.975, df=len(values) - 1))
                half_width = critical * sd / module.math.sqrt(len(values))
                row[f'{metric}_mean'] = mean
                row[f'{metric}_sd'] = sd
                row[f'{metric}_ci95_low'] = mean - half_width
                row[f'{metric}_ci95_high'] = mean + half_width
            rows.append(row)
        return module.pd.DataFrame(rows)
    module.t_summary = t_summary

    def composite_scores(per_split: module.pd.DataFrame) -> module.pd.DataFrame:
        selected = per_split[per_split['condition'].isin(module.COMPOSITE_CONDITIONS)]
        rows: module.List[module.Dict[str, module.Any]] = []
        for ((split_seed, train_seed, model), group) in selected.groupby(['split_seed', 'train_search_seed', 'model'], sort=False):
            rows.append({'split_seed': split_seed, 'train_search_seed': train_seed, 'model': model, 'robust_accuracy_mean': float(group['accuracy'].mean()), 'robust_macro_f1_mean': float(group['macro_f1'].mean()), 'conditions': int(len(group))})
        return module.pd.DataFrame(rows)
    module.composite_scores = composite_scores

    def summarize_composite(scores: module.pd.DataFrame) -> module.pd.DataFrame:
        rows: module.List[module.Dict[str, module.Any]] = []
        for (model, group) in scores.groupby('model', sort=False):
            row: module.Dict[str, module.Any] = {'model': model, 'n_splits': int(len(group))}
            for metric in ('robust_accuracy_mean', 'robust_macro_f1_mean'):
                values = group[metric].to_numpy(dtype=float)
                mean = float(module.np.mean(values))
                sd = float(module.np.std(values, ddof=1))
                critical = float(module.student_t.ppf(0.975, df=len(values) - 1))
                half_width = critical * sd / module.math.sqrt(len(values))
                row[f'{metric}_mean'] = mean
                row[f'{metric}_sd'] = sd
                row[f'{metric}_ci95_low'] = mean - half_width
                row[f'{metric}_ci95_high'] = mean + half_width
            rows.append(row)
        return module.pd.DataFrame(rows)
    module.summarize_composite = summarize_composite

    def exact_sign_flip_pvalue(differences: module.np.ndarray) -> float:
        observed = abs(float(module.np.mean(differences)))
        extreme = 0
        total = 2 ** len(differences)
        for signs_tuple in module.itertools.product((-1.0, 1.0), repeat=len(differences)):
            signs = module.np.asarray(signs_tuple, dtype=float)
            if abs(float(module.np.mean(signs * differences))) >= observed - 1e-15:
                extreme += 1
        return float(extreme / total)
    module.exact_sign_flip_pvalue = exact_sign_flip_pvalue

    def paired_tests(scores: module.pd.DataFrame) -> module.pd.DataFrame:
        pivot = scores.pivot(index='split_seed', columns='model', values='robust_macro_f1_mean')
        rows: module.List[module.Dict[str, module.Any]] = []
        for comparison in module.COMPARISON_MODELS:
            if module.ROBUST_MODEL not in pivot.columns or comparison not in pivot.columns:
                continue
            paired = pivot[[module.ROBUST_MODEL, comparison]].dropna()
            difference = paired[module.ROBUST_MODEL].to_numpy(dtype=float) - paired[comparison].to_numpy(dtype=float)
            rows.append({'proposed_model': module.ROBUST_MODEL, 'comparison_model': comparison, 'n_pairs': int(len(difference)), 'mean_macro_f1_difference': float(module.np.mean(difference)), 'wins_proposed': int(module.np.sum(difference > 1e-12)), 'ties': int(module.np.sum(module.np.abs(difference) <= 1e-12)), 'wins_comparison': int(module.np.sum(difference < -1e-12)), 'paired_t_p_raw': float(module.ttest_rel(paired[module.ROBUST_MODEL], paired[comparison]).pvalue), 'exact_sign_flip_p_raw': module.exact_sign_flip_pvalue(difference)})
        frame = module.pd.DataFrame(rows)
        if not frame.empty:
            for (source, target) in (('paired_t_p_raw', 'paired_t_p_holm'), ('exact_sign_flip_p_raw', 'exact_sign_flip_p_holm')):
                values = frame[source].to_numpy(dtype=float)
                order = module.np.argsort(values)
                adjusted = module.np.empty(len(values), dtype=float)
                running = 0.0
                for (rank, index) in enumerate(order):
                    running = max(running, (len(values) - rank) * values[index])
                    adjusted[index] = min(1.0, running)
                frame[target] = adjusted
        return frame
    module.paired_tests = paired_tests

    def write_acceptance_gate(condition_summary: module.pd.DataFrame, composite_summary: module.pd.DataFrame, scores: module.pd.DataFrame) -> None:
        ranked_accuracy = composite_summary.sort_values('robust_accuracy_mean_mean', ascending=False).reset_index(drop=True)
        ranked_f1 = composite_summary.sort_values('robust_macro_f1_mean_mean', ascending=False).reset_index(drop=True)
        accuracy_rank = int(ranked_accuracy.index[ranked_accuracy['model'] == module.ROBUST_MODEL][0] + 1)
        f1_rank = int(ranked_f1.index[ranked_f1['model'] == module.ROBUST_MODEL][0] + 1)
        robust_row = composite_summary[composite_summary['model'] == module.ROBUST_MODEL].iloc[0]
        best_other_accuracy = ranked_accuracy[ranked_accuracy['model'] != module.ROBUST_MODEL].iloc[0]
        best_other_f1 = ranked_f1[ranked_f1['model'] != module.ROBUST_MODEL].iloc[0]
        clean = condition_summary[condition_summary['condition'] == 'Clean']
        robust_clean = clean[clean['model'] == module.ROBUST_MODEL].iloc[0]
        original_clean = clean[clean['model'] == module.ORIGINAL_MODEL].iloc[0]
        clean_retained = bool(float(robust_clean['accuracy_mean']) >= float(original_clean['accuracy_mean']) - module.CLEAN_MACRO_F1_TOLERANCE)
        pivot = scores.pivot(index='split_seed', columns='model', values='robust_macro_f1_mean')
        paired_for_gate = pivot[[module.ROBUST_MODEL, 'Tuned_KNN']].dropna()
        paired_difference = paired_for_gate[module.ROBUST_MODEL].to_numpy(dtype=float) - paired_for_gate['Tuned_KNN'].to_numpy(dtype=float)
        wins_vs_knn = int(module.np.sum(paired_difference > 1e-12))
        completed_split_count = int(len(paired_for_gate))
        all_splits_complete = bool(completed_split_count == len(module.RUNS))
        rank_gate_passed = bool(accuracy_rank == 1 and f1_rank == 1)
        overall_gate_passed = bool(all_splits_complete and rank_gate_passed and clean_retained)
        module.pd.DataFrame([{'model': module.ROBUST_MODEL, 'robust_accuracy_mean': float(robust_row['robust_accuracy_mean_mean']), 'robust_accuracy_rank': accuracy_rank, 'best_other_accuracy_model': str(best_other_accuracy['model']), 'best_other_accuracy_mean': float(best_other_accuracy['robust_accuracy_mean_mean']), 'robust_macro_f1_mean': float(robust_row['robust_macro_f1_mean_mean']), 'robust_macro_f1_rank': f1_rank, 'best_other_macro_f1_model': str(best_other_f1['model']), 'best_other_macro_f1_mean': float(best_other_f1['robust_macro_f1_mean_mean']), 'completed_split_count': completed_split_count, 'all_splits_complete': all_splits_complete, 'wins_vs_knn_across_five_splits': wins_vs_knn, 'clean_accuracy_mean': float(robust_clean['accuracy_mean']), 'original_clean_accuracy_mean': float(original_clean['accuracy_mean']), 'clean_accuracy_retained': clean_retained, 'rank_gate_passed': rank_gate_passed, 'overall_gate_passed': overall_gate_passed, 'gate_definition': 'rank 1 in perturbed composite Accuracy and Macro-F1, while mean clean Accuracy is no more than 0.005 below the original final model'}]).to_csv(module.OUTPUT_ROOT / 'manuscript_acceptance_gate.csv', index=False, encoding='utf-8-sig')
    module.write_acceptance_gate = write_acceptance_gate

    def refresh_outputs() -> None:
        robust_raw = module.collect_robust_rows()
        if robust_raw.empty:
            return
        completed_splits = robust_raw['split_seed'].nunique()
        if completed_splits < 2:
            return
        reference_raw = module.pd.read_csv(module.REFERENCE_ROOT / 'all_robustness_metrics.csv')
        combined_raw = module.pd.concat([reference_raw, robust_raw], ignore_index=True)
        per_split = module.build_per_split_table(combined_raw)
        per_split.to_csv(module.OUTPUT_ROOT / 'per_split_all_models_robustness.csv', index=False, encoding='utf-8-sig')
        summary = module.t_summary(per_split)
        summary.sort_values(['condition', 'model']).to_csv(module.OUTPUT_ROOT / 'paper_table_all_models_with_robust_final_student_t_ci.csv', index=False, encoding='utf-8-sig')
        summary[summary['condition'] != 'Clean'].sort_values(['condition', 'model']).to_csv(module.OUTPUT_ROOT / 'paper_table_perturbed_only_with_robust_final_student_t_ci.csv', index=False, encoding='utf-8-sig')
        scores = module.composite_scores(per_split)
        scores.to_csv(module.OUTPUT_ROOT / 'per_split_composite_with_robust_final.csv', index=False, encoding='utf-8-sig')
        composite_summary = module.summarize_composite(scores)
        composite_summary.sort_values('robust_accuracy_mean_mean', ascending=False).to_csv(module.OUTPUT_ROOT / 'paper_table_composite_with_robust_final_student_t_ci.csv', index=False, encoding='utf-8-sig')
        module.paired_tests(scores).to_csv(module.OUTPUT_ROOT / 'paired_tests_robust_final.csv', index=False, encoding='utf-8-sig')
        module.write_acceptance_gate(summary, composite_summary, scores)
    module.refresh_outputs = refresh_outputs

    def main() -> None:
        module.validate_or_create_contract()
        complete = module.repeated.load_stored_complete_dataset()
        groups = module.repeated.exact_feature_groups(complete['x_stored'])
        device = module.torch.device('cuda' if module.torch.cuda.is_available() else 'cpu')
        module.print(f'Device: {device}')
        module.print(f'Output: {module.OUTPUT_ROOT}')
        for (split_seed, train_seed) in module.RUNS:
            module.print(f'\n========== split_seed={split_seed}, train_search_seed={train_seed} ==========')
            module.run_one_split(complete, groups, split_seed, train_seed, device)
            module.refresh_outputs()
        module.refresh_outputs()
        module.print('\nRobust fine-tuning experiment completed.')
        module.print('Main condition table:', module.OUTPUT_ROOT / 'paper_table_perturbed_only_with_robust_final_student_t_ci.csv')
        module.print('Composite table:', module.OUTPUT_ROOT / 'paper_table_composite_with_robust_final_student_t_ci.csv')
        module.print('Paired tests:', module.OUTPUT_ROOT / 'paired_tests_robust_final.csv')
        module.print('Manuscript acceptance gate:', module.OUTPUT_ROOT / 'manuscript_acceptance_gate.csv')
    module.main = main
    return module

def build_distillation():
    module = _ModuleType('ventilation_' + __name__ + '_' + str(next(_module_ids)))
    module.__file__ = __file__
    module.print = print
    _sys.modules[module.__name__] = module
    import copy
    module.copy = copy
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
    import sys
    module.sys = sys
    import time
    module.time = time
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
    import pandas as pd
    module.pd = pd
    import torch
    module.torch = torch
    import torch.nn as nn
    module.nn = nn
    import torch.nn.functional as F
    module.F = F
    from scipy.stats import t as student_t
    module.student_t = student_t
    from scipy.stats import ttest_rel
    module.ttest_rel = ttest_rel
    module.SCRIPT_DIR = module.Path(module.__file__).resolve().parent
    module.BASE_SCRIPT = module.SCRIPT_DIR / 'models.py'
    module.base = build_refinement()
    module.four_stage = module.base.four_stage
    module.repeated = module.base.repeated
    module.robustness = module.base.robustness
    module.RUNS: module.List[module.Tuple[int, int]] = list(module.base.RUNS)
    module.CNN_ROOT = module.base.CNN_ROOT
    module.REFERENCE_ROOT = module.base.REFERENCE_ROOT
    module.OUTPUT_ROOT = module.SCRIPT_DIR / 'results_distilled_robust_final' / 'formal_v1'
    module.ORIGINAL_MODEL = 'NSGAII_BO_CNN'
    module.MODEL_NAME = 'Distilled_Robust_NSGAII_BO_CNN'
    module.COMPARISON_MODELS = ['NSGAII_BO_CNN', 'Tuned_KNN']
    module.CLEAN_TOLERANCE = 0.005
    module.TEMPERATURE = 2.0
    module.TOP_ENDPOINTS_PER_PROTOCOL = 2
    module.ALPHAS = [0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.65, 0.8, 1.0]
    module.PROTOCOLS: module.List[module.Dict[str, module.Any]] = [{'name': 'conservative_distillation', 'epochs': 28, 'learning_rate': 1e-05, 'conv_lr_multiplier': 0.25, 'robust_weight': 0.6, 'kd_weight': 2.0, 'consistency_weight': 0.75, 'l2sp_weight': 20.0, 'noise_fraction': 0.3, 'bias_fraction': 0.3, 'missing_fraction': 0.4}, {'name': 'balanced_distillation', 'epochs': 28, 'learning_rate': 2e-05, 'conv_lr_multiplier': 0.25, 'robust_weight': 0.85, 'kd_weight': 1.5, 'consistency_weight': 1.0, 'l2sp_weight': 12.0, 'noise_fraction': 0.3, 'bias_fraction': 0.2, 'missing_fraction': 0.5}, {'name': 'missing_focused_trades', 'epochs': 28, 'learning_rate': 1.5e-05, 'conv_lr_multiplier': 0.2, 'robust_weight': 0.8, 'kd_weight': 1.75, 'consistency_weight': 1.75, 'l2sp_weight': 15.0, 'noise_fraction': 0.25, 'bias_fraction': 0.2, 'missing_fraction': 0.55}]
    module.METRIC_NAMES = list(module.base.METRIC_NAMES)
    module.COMPOSITE_CONDITIONS = list(module.base.COMPOSITE_CONDITIONS)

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
        with path.open('w', encoding='utf-8') as handle:
            module.json.dump(payload, handle, indent=2, ensure_ascii=False, default=module.json_default)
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
        required = [module.BASE_SCRIPT, module.REFERENCE_ROOT / 'all_robustness_metrics.csv']
        for (_, train_seed) in module.RUNS:
            required.extend([module.CNN_ROOT / f'seed_{train_seed}' / 'selected_models' / module.ORIGINAL_MODEL / 'best_model.pt', module.CNN_ROOT / f'seed_{train_seed}' / 'selected_models' / module.ORIGINAL_MODEL / 'metrics.json'])
        missing = [str(path) for path in required if not path.exists()]
        if missing:
            raise FileNotFoundError('Missing prerequisite: ' + ', '.join(missing))
        module.OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
        path = module.OUTPUT_ROOT / 'distilled_robust_contract.json'
        payload = {'method': 'teacher distillation + perturbation consistency + L2-SP + validation-selected weight interpolation', 'model_structure': 'unchanged locked NSGA-II-BO-CNN architecture', 'dataset': 'unchanged 10,000 samples', 'runs': [{'split_seed': split_seed, 'train_search_seed': train_seed} for (split_seed, train_seed) in module.RUNS], 'protocols': module.PROTOCOLS, 'interpolation_alphas': module.ALPHAS, 'clean_tolerance': module.CLEAN_TOLERANCE, 'temperature': module.TEMPERATURE, 'top_endpoints_per_protocol': module.TOP_ENDPOINTS_PER_PROTOCOL, 'selection': 'maximum validation composite robust Macro-F1 subject to clean validation Macro-F1 >= original - 0.005; ties use clean Macro-F1', 'test_protocol': 'exactly reused from 05_run_robustness.py', 'base_script_sha256': module.sha256_file(module.BASE_SCRIPT), 'reference_metrics_sha256': module.sha256_file(module.REFERENCE_ROOT / 'all_robustness_metrics.csv')}
        if path.exists():
            old = module.load_json(path)
            if old != payload:
                raise RuntimeError('The 07 contract changed. Use a new output folder rather than mixing incompatible runs.')
        else:
            module.save_json(path, payload)
    module.validate_or_create_contract = validate_or_create_contract

    def clone_state(state: module.Dict[str, module.torch.Tensor]) -> module.Dict[str, module.torch.Tensor]:
        return {key: value.detach().clone() for (key, value) in state.items()}
    module.clone_state = clone_state

    def cpu_state(state: module.Dict[str, module.torch.Tensor]) -> module.Dict[str, module.torch.Tensor]:
        return {key: value.detach().cpu().clone() for (key, value) in state.items()}
    module.cpu_state = cpu_state

    def interpolate_state(original: module.Dict[str, module.torch.Tensor], endpoint: module.Dict[str, module.torch.Tensor], alpha: float) -> module.Dict[str, module.torch.Tensor]:
        mixed: module.Dict[str, module.torch.Tensor] = {}
        for key in original:
            source = original[key]
            target = endpoint[key].to(source.device)
            if module.torch.is_floating_point(source):
                mixed[key] = (1.0 - alpha) * source + alpha * target
            else:
                mixed[key] = target if alpha >= 0.5 else source
        return mixed
    module.interpolate_state = interpolate_state

    def make_augmented_versions(x: module.torch.Tensor, feature_mean: module.torch.Tensor, feature_std: module.torch.Tensor) -> module.Tuple[module.torch.Tensor, module.torch.Tensor, module.torch.Tensor]:
        batch_size = len(x)
        device = x.device
        noise_level = module.torch.empty((batch_size, 1, 1), device=device).uniform_(0.01, 0.05)
        noisy = x + module.torch.randn_like(x) * feature_std * noise_level
        bias_level = module.torch.empty((), device=device).uniform_(0.01, 0.05)
        signs = module.torch.where(module.torch.rand((1, 1, x.shape[2]), device=device) < 0.5, -module.torch.ones((1, 1, x.shape[2]), device=device), module.torch.ones((1, 1, x.shape[2]), device=device))
        biased = x + bias_level * feature_std * signs
        missing = x.clone()
        missing_index = module.torch.randint(0, x.shape[2], (batch_size,), device=device)
        row_index = module.torch.arange(batch_size, device=device)
        missing[row_index, 0, missing_index] = feature_mean[0, 0, missing_index]
        return (noisy, biased, missing)
    module.make_augmented_versions = make_augmented_versions

    def kl_divergence(student_logits: module.torch.Tensor, target_logits: module.torch.Tensor) -> module.torch.Tensor:
        temperature = module.TEMPERATURE
        return module.F.kl_div(module.F.log_softmax(student_logits / temperature, dim=1), module.F.softmax(target_logits / temperature, dim=1), reduction='batchmean') * temperature ** 2
    module.kl_divergence = kl_divergence

    def parameter_drift(model: module.nn.Module, original_parameters: module.Dict[str, module.torch.Tensor]) -> module.torch.Tensor:
        total = module.torch.zeros((), device=next(model.parameters()).device)
        count = 0
        for (name, parameter) in model.named_parameters():
            reference = original_parameters[name]
            total = total + module.torch.sum((parameter - reference) ** 2)
            count += parameter.numel()
        return total / max(count, 1)
    module.parameter_drift = parameter_drift

    def endpoint_is_better(new_scores: module.Dict[str, float], old_scores: module.Dict[str, float]) -> bool:
        if new_scores['robust_macro_f1'] > old_scores['robust_macro_f1'] + 1e-12:
            return True
        if abs(new_scores['robust_macro_f1'] - old_scores['robust_macro_f1']) <= 1e-12:
            return new_scores['clean_macro_f1'] > old_scores['clean_macro_f1']
        return False
    module.endpoint_is_better = endpoint_is_better

    def retain_top_endpoints(endpoints: module.List[module.Dict[str, module.Any]], candidate: module.Dict[str, module.Any]) -> module.List[module.Dict[str, module.Any]]:
        updated = endpoints + [candidate]
        updated.sort(key=lambda item: (-float(item['scores']['robust_macro_f1']), -float(item['scores']['clean_macro_f1']), int(item['epoch'])))
        unique: module.List[module.Dict[str, module.Any]] = []
        seen_epochs = set()
        for item in updated:
            if item['epoch'] in seen_epochs:
                continue
            seen_epochs.add(item['epoch'])
            unique.append(item)
            if len(unique) >= module.TOP_ENDPOINTS_PER_PROTOCOL:
                break
        return unique
    module.retain_top_endpoints = retain_top_endpoints

    def train_protocol(protocol: module.Dict[str, module.Any], teacher: module.nn.Module, original_state: module.Dict[str, module.torch.Tensor], config: module.Dict[str, module.Any], arrays: module.Dict[str, module.np.ndarray], validation_conditions: module.Sequence[module.Tuple[str, module.np.ndarray]], split_seed: int, train_seed: int, device: module.torch.device, protocol_index: int) -> module.Tuple[module.List[module.Dict[str, module.Any]], module.pd.DataFrame]:
        student = module.four_stage.CommonCNN(config).to(device)
        student.load_state_dict(original_state)
        teacher.eval()
        for parameter in teacher.parameters():
            parameter.requires_grad_(False)
        base_lr = float(protocol['learning_rate'])
        conv_parameters = list(student.conv.parameters())
        head_parameters = [parameter for (name, parameter) in student.named_parameters() if not name.startswith('conv.')]
        optimizer = module.torch.optim.AdamW([{'params': conv_parameters, 'lr': base_lr * float(protocol['conv_lr_multiplier'])}, {'params': head_parameters, 'lr': base_lr}], weight_decay=float(config.get('weight_decay', 0.0)))
        scheduler = module.torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=int(protocol['epochs']), eta_min=base_lr * 0.05)
        criterion = module.nn.CrossEntropyLoss()
        batch_size = int(config['batch_size'])
        loader = module.four_stage.make_loader(arrays['train_x'], arrays['train_y'], batch_size, True, train_seed + 70000 + 1000 * protocol_index)
        (mean_np, std_np) = module.base.training_feature_statistics(arrays)
        feature_mean = module.torch.from_numpy(mean_np).view(1, 1, -1).to(device)
        feature_std = module.torch.from_numpy(std_np).view(1, 1, -1).to(device)
        original_parameters = {name: parameter.detach().clone() for (name, parameter) in student.named_parameters()}
        history: module.List[module.Dict[str, module.Any]] = []
        top_endpoints: module.List[module.Dict[str, module.Any]] = []
        start = module.time.perf_counter()
        for epoch in range(1, int(protocol['epochs']) + 1):
            module.four_stage.seed_everything(train_seed + 70000 + 1000 * protocol_index + epoch)
            student.train()
            loss_total = 0.0
            example_total = 0
            for (x_batch, y_batch) in loader:
                x_batch = x_batch.to(device, non_blocking=True)
                y_batch = y_batch.to(device, non_blocking=True)
                (noisy, biased, missing) = module.make_augmented_versions(x_batch, feature_mean, feature_std)
                optimizer.zero_grad(set_to_none=True)
                with module.torch.no_grad():
                    teacher_clean = teacher(x_batch)
                all_inputs = module.torch.cat([x_batch, noisy, biased, missing], dim=0)
                all_logits = student(all_inputs)
                (clean_logits, noise_logits, bias_logits, missing_logits) = module.torch.chunk(all_logits, 4, dim=0)
                clean_ce = criterion(clean_logits, y_batch)
                noise_ce = criterion(noise_logits, y_batch)
                bias_ce = criterion(bias_logits, y_batch)
                missing_ce = criterion(missing_logits, y_batch)
                robust_ce = float(protocol['noise_fraction']) * noise_ce + float(protocol['bias_fraction']) * bias_ce + float(protocol['missing_fraction']) * missing_ce
                clean_kd = module.kl_divergence(clean_logits, teacher_clean)
                clean_reference = clean_logits.detach()
                consistency = float(protocol['noise_fraction']) * module.kl_divergence(noise_logits, clean_reference) + float(protocol['bias_fraction']) * module.kl_divergence(bias_logits, clean_reference) + float(protocol['missing_fraction']) * module.kl_divergence(missing_logits, clean_reference)
                drift = module.parameter_drift(student, original_parameters)
                loss = clean_ce + float(protocol['robust_weight']) * robust_ce + float(protocol['kd_weight']) * clean_kd + float(protocol['consistency_weight']) * consistency + float(protocol['l2sp_weight']) * drift
                loss.backward()
                module.torch.nn.utils.clip_grad_norm_(student.parameters(), float(config.get('clipnorm', 1.0)))
                optimizer.step()
                loss_total += float(loss.item()) * len(y_batch)
                example_total += len(y_batch)
            scheduler.step()
            scores = module.base.validation_scores(student, arrays, validation_conditions, batch_size, train_seed, device)
            candidate = {'epoch': epoch, 'scores': dict(scores), 'state_dict': module.clone_state(student.state_dict())}
            top_endpoints = module.retain_top_endpoints(top_endpoints, candidate)
            history.append({'protocol': protocol['name'], 'epoch': epoch, 'head_learning_rate': float(optimizer.param_groups[1]['lr']), 'train_total_loss': loss_total / max(example_total, 1), 'validation_clean_accuracy': scores['clean_accuracy'], 'validation_clean_macro_f1': scores['clean_macro_f1'], 'validation_robust_accuracy': scores['robust_accuracy'], 'validation_robust_macro_f1': scores['robust_macro_f1'], 'validation_missing_accuracy': scores['missing_accuracy'], 'validation_missing_macro_f1': scores['missing_macro_f1']})
            module.print(f"    {protocol['name']} epoch {epoch:02d}: clean F1={scores['clean_macro_f1']:.6f}, robust F1={scores['robust_macro_f1']:.6f}")
        elapsed = module.time.perf_counter() - start
        for endpoint in top_endpoints:
            endpoint['training_seconds'] = elapsed
            endpoint['protocol'] = protocol['name']
        return (top_endpoints, module.pd.DataFrame(history))
    module.train_protocol = train_protocol

    def candidate_better(new: module.Dict[str, module.Any], old: module.Dict[str, module.Any]) -> bool:
        new_scores = new['scores']
        old_scores = old['scores']
        if new_scores['robust_macro_f1'] > old_scores['robust_macro_f1'] + 1e-12:
            return True
        if abs(new_scores['robust_macro_f1'] - old_scores['robust_macro_f1']) <= 1e-12:
            return new_scores['clean_macro_f1'] > old_scores['clean_macro_f1']
        return False
    module.candidate_better = candidate_better

    def train_and_select_one_split(arrays: module.Dict[str, module.np.ndarray], split_seed: int, train_seed: int, device: module.torch.device, seed_dir: module.Path) -> module.Tuple[module.nn.Module, module.Dict[str, module.Any]]:
        model_dir = seed_dir / 'selected_models' / module.MODEL_NAME
        checkpoint_path = model_dir / 'best_model.pt'
        metrics_path = model_dir / 'metrics.json'
        search_path = model_dir / 'validation_interpolation_search.csv'
        history_path = model_dir / 'training_histories.csv'
        (teacher, original_payload, original_checkpoint) = module.base.load_original_model(train_seed, device)
        config = original_payload['config']
        batch_size = int(config['batch_size'])
        if checkpoint_path.exists() and metrics_path.exists() and search_path.exists():
            saved = module.torch.load(checkpoint_path, map_location=device, weights_only=True)
            model = module.four_stage.CommonCNN(config).to(device)
            model.load_state_dict(saved['state_dict'])
            return (model, module.load_json(metrics_path))
        model_dir.mkdir(parents=True, exist_ok=True)
        validation_conditions = module.base.fixed_validation_conditions(arrays, split_seed)
        original_scores = module.base.validation_scores(teacher, arrays, validation_conditions, batch_size, train_seed, device)
        clean_floor = original_scores['clean_macro_f1'] - module.CLEAN_TOLERANCE
        original_state = module.clone_state(teacher.state_dict())
        selected: module.Dict[str, module.Any] = {'protocol': 'original_checkpoint', 'endpoint_epoch': 0, 'endpoint_rank': 0, 'alpha': 0.0, 'scores': dict(original_scores), 'state_dict': module.clone_state(original_state), 'eligible': True}
        search_rows: module.List[module.Dict[str, module.Any]] = [{'protocol': 'original_checkpoint', 'endpoint_epoch': 0, 'endpoint_rank': 0, 'alpha': 0.0, **original_scores, 'clean_floor': clean_floor, 'eligible': True, 'selected': False}]
        histories: module.List[module.pd.DataFrame] = []
        endpoint_records: module.List[module.Dict[str, module.Any]] = []
        for (protocol_index, protocol) in enumerate(module.PROTOCOLS, start=1):
            module.print(f"  Training protocol: {protocol['name']}")
            (endpoints, history) = module.train_protocol(protocol, teacher, original_state, config, arrays, validation_conditions, split_seed, train_seed, device, protocol_index)
            histories.append(history)
            for (endpoint_rank, endpoint) in enumerate(endpoints, start=1):
                endpoint_path = model_dir / f"endpoint_{protocol['name']}_rank_{endpoint_rank}.pt"
                module.torch.save({'state_dict': module.cpu_state(endpoint['state_dict']), 'config': config, 'protocol': protocol, 'epoch': endpoint['epoch'], 'validation_scores': endpoint['scores']}, endpoint_path)
                endpoint_records.append({'protocol': protocol, 'protocol_name': protocol['name'], 'endpoint_rank': endpoint_rank, 'endpoint_epoch': endpoint['epoch'], 'state_dict': endpoint['state_dict'], 'training_seconds': endpoint['training_seconds']})
        if histories:
            module.pd.concat(histories, ignore_index=True).to_csv(history_path, index=False, encoding='utf-8-sig')
        candidate_model = module.four_stage.CommonCNN(config).to(device)
        for endpoint in endpoint_records:
            for alpha in module.ALPHAS:
                mixed_state = module.interpolate_state(original_state, endpoint['state_dict'], float(alpha))
                candidate_model.load_state_dict(mixed_state)
                scores = module.base.validation_scores(candidate_model, arrays, validation_conditions, batch_size, train_seed, device)
                eligible = bool(scores['clean_macro_f1'] >= clean_floor - 1e-12)
                candidate = {'protocol': endpoint['protocol_name'], 'endpoint_epoch': endpoint['endpoint_epoch'], 'endpoint_rank': endpoint['endpoint_rank'], 'alpha': float(alpha), 'scores': dict(scores), 'state_dict': module.clone_state(mixed_state), 'eligible': eligible}
                if eligible and module.candidate_better(candidate, selected):
                    selected = candidate
                search_rows.append({'protocol': endpoint['protocol_name'], 'endpoint_epoch': endpoint['endpoint_epoch'], 'endpoint_rank': endpoint['endpoint_rank'], 'alpha': float(alpha), **scores, 'clean_floor': clean_floor, 'eligible': eligible, 'selected': False})
        for row in search_rows:
            row['selected'] = bool(row['protocol'] == selected['protocol'] and int(row['endpoint_epoch']) == int(selected['endpoint_epoch']) and (int(row['endpoint_rank']) == int(selected['endpoint_rank'])) and (abs(float(row['alpha']) - float(selected['alpha'])) <= 1e-12))
        module.pd.DataFrame(search_rows).to_csv(search_path, index=False, encoding='utf-8-sig')
        selected_cpu = module.cpu_state(selected['state_dict'])
        module.torch.save({'state_dict': selected_cpu, 'config': config, 'split_seed': split_seed, 'train_search_seed': train_seed, 'protocol': selected['protocol'], 'endpoint_epoch': selected['endpoint_epoch'], 'endpoint_rank': selected['endpoint_rank'], 'alpha': selected['alpha']}, checkpoint_path)
        metadata = {'model': module.MODEL_NAME, 'base_model': module.ORIGINAL_MODEL, 'split_seed': split_seed, 'train_search_seed': train_seed, 'config': config, 'parameter_count': int(original_payload['parameter_count']), 'original_checkpoint': str(original_checkpoint), 'original_checkpoint_sha256': module.sha256_file(original_checkpoint), 'original_validation': original_scores, 'clean_floor': clean_floor, 'selected_protocol': selected['protocol'], 'selected_endpoint_epoch': int(selected['endpoint_epoch']), 'selected_endpoint_rank': int(selected['endpoint_rank']), 'selected_alpha': float(selected['alpha']), 'selected_validation': selected['scores'], 'candidate_count': len(search_rows), 'test_used_for_selection': False}
        module.save_json(metrics_path, metadata)
        final_model = module.four_stage.CommonCNN(config).to(device)
        final_model.load_state_dict(selected['state_dict'])
        return (final_model, metadata)
    module.train_and_select_one_split = train_and_select_one_split

    def evaluate_test(model: module.nn.Module, metadata: module.Dict[str, module.Any], arrays: module.Dict[str, module.np.ndarray], split_seed: int, train_seed: int, device: module.torch.device) -> module.pd.DataFrame:
        rows: module.List[module.Dict[str, module.Any]] = []
        payload = {'config': metadata['config']}
        for (condition, level, repetition, feature_index, x) in module.robustness.generate_conditions(arrays, split_seed):
            metrics = module.robustness.evaluate_locked(module.MODEL_NAME, 'cnn', model, payload, x, arrays['test_y'], train_seed, device)
            row = {'split_seed': split_seed, 'train_search_seed': train_seed, 'model': module.MODEL_NAME, 'condition': condition, 'level': level, 'repetition': repetition, 'missing_feature_index': feature_index}
            row.update(metrics)
            rows.append(row)
        return module.pd.DataFrame(rows)
    module.evaluate_test = evaluate_test

    def run_one_split(complete: module.Dict[str, module.Any], groups: module.np.ndarray, split_seed: int, train_seed: int, device: module.torch.device) -> None:
        seed_dir = module.OUTPUT_ROOT / f'seed_{train_seed}'
        seed_dir.mkdir(parents=True, exist_ok=True)
        result_path = seed_dir / 'robustness_metrics.csv'
        if result_path.exists():
            module.print(f'seed {train_seed}: existing 07 result found, skipping')
            return
        (arrays, _) = module.repeated.prepare_one_split(complete, groups, split_seed, train_seed, seed_dir)
        (model, metadata) = module.train_and_select_one_split(arrays, split_seed, train_seed, device, seed_dir)
        module.print(f"  Selected {metadata['selected_protocol']}, epoch={metadata['selected_endpoint_epoch']}, alpha={metadata['selected_alpha']:.2f}")
        module.print('  Locked test evaluation')
        module.evaluate_test(model, metadata, arrays, split_seed, train_seed, device).to_csv(result_path, index=False, encoding='utf-8-sig')
        del model
        if module.torch.cuda.is_available():
            module.torch.cuda.empty_cache()
    module.run_one_split = run_one_split

    def collect_new_rows() -> module.pd.DataFrame:
        frames: module.List[module.pd.DataFrame] = []
        selections: module.List[module.Dict[str, module.Any]] = []
        for (_, train_seed) in module.RUNS:
            seed_dir = module.OUTPUT_ROOT / f'seed_{train_seed}'
            result = seed_dir / 'robustness_metrics.csv'
            metadata = seed_dir / 'selected_models' / module.MODEL_NAME / 'metrics.json'
            if result.exists():
                frames.append(module.pd.read_csv(result))
            if metadata.exists():
                payload = module.load_json(metadata)
                selections.append({'split_seed': payload['split_seed'], 'train_search_seed': payload['train_search_seed'], 'selected_protocol': payload['selected_protocol'], 'selected_endpoint_epoch': payload['selected_endpoint_epoch'], 'selected_endpoint_rank': payload['selected_endpoint_rank'], 'selected_alpha': payload['selected_alpha'], 'original_clean_macro_f1': payload['original_validation']['clean_macro_f1'], 'selected_clean_macro_f1': payload['selected_validation']['clean_macro_f1'], 'original_robust_macro_f1': payload['original_validation']['robust_macro_f1'], 'selected_robust_macro_f1': payload['selected_validation']['robust_macro_f1'], 'candidate_count': payload['candidate_count']})
        if selections:
            module.pd.DataFrame(selections).to_csv(module.OUTPUT_ROOT / 'selected_validation_candidates.csv', index=False, encoding='utf-8-sig')
        if not frames:
            return module.pd.DataFrame()
        raw = module.pd.concat(frames, ignore_index=True)
        raw.to_csv(module.OUTPUT_ROOT / 'all_distilled_robust_metrics.csv', index=False, encoding='utf-8-sig')
        return raw
    module.collect_new_rows = collect_new_rows

    def exact_sign_flip_pvalue(differences: module.np.ndarray) -> float:
        if len(differences) == 0:
            return float('nan')
        observed = abs(float(module.np.mean(differences)))
        extreme = 0
        total = 2 ** len(differences)
        for signs_tuple in module.itertools.product((-1.0, 1.0), repeat=len(differences)):
            signs = module.np.asarray(signs_tuple, dtype=float)
            if abs(float(module.np.mean(signs * differences))) >= observed - 1e-15:
                extreme += 1
        return float(extreme / total)
    module.exact_sign_flip_pvalue = exact_sign_flip_pvalue

    def paired_t_pvalue(a: module.np.ndarray, b: module.np.ndarray) -> float:
        difference = a - b
        if module.np.all(module.np.abs(difference) <= 1e-15):
            return 1.0
        return float(module.ttest_rel(a, b).pvalue)
    module.paired_t_pvalue = paired_t_pvalue

    def holm_adjust_finite(values: module.np.ndarray) -> module.np.ndarray:
        adjusted = module.np.full(len(values), module.np.nan, dtype=float)
        finite_indices = module.np.flatnonzero(module.np.isfinite(values))
        if len(finite_indices) == 0:
            return adjusted
        finite_values = values[finite_indices]
        order_local = module.np.argsort(finite_values)
        running = 0.0
        m = len(finite_values)
        for (rank, local_index) in enumerate(order_local):
            running = max(running, (m - rank) * finite_values[local_index])
            adjusted[finite_indices[local_index]] = min(1.0, running)
        return adjusted
    module.holm_adjust_finite = holm_adjust_finite

    def paired_tests(scores: module.pd.DataFrame) -> module.pd.DataFrame:
        pivot = scores.pivot(index='split_seed', columns='model', values='robust_macro_f1_mean')
        rows: module.List[module.Dict[str, module.Any]] = []
        for comparison in module.COMPARISON_MODELS:
            if module.MODEL_NAME not in pivot.columns or comparison not in pivot.columns:
                continue
            paired = pivot[[module.MODEL_NAME, comparison]].dropna()
            proposed_values = paired[module.MODEL_NAME].to_numpy(dtype=float)
            comparison_values = paired[comparison].to_numpy(dtype=float)
            difference = proposed_values - comparison_values
            rows.append({'proposed_model': module.MODEL_NAME, 'comparison_model': comparison, 'n_pairs': len(difference), 'mean_macro_f1_difference': float(module.np.mean(difference)), 'wins_proposed': int(module.np.sum(difference > 1e-12)), 'ties': int(module.np.sum(module.np.abs(difference) <= 1e-12)), 'wins_comparison': int(module.np.sum(difference < -1e-12)), 'paired_t_p_raw': module.paired_t_pvalue(proposed_values, comparison_values), 'exact_sign_flip_p_raw': module.exact_sign_flip_pvalue(difference)})
        frame = module.pd.DataFrame(rows)
        if not frame.empty:
            frame['paired_t_p_holm'] = module.holm_adjust_finite(frame['paired_t_p_raw'].to_numpy(dtype=float))
            frame['exact_sign_flip_p_holm'] = module.holm_adjust_finite(frame['exact_sign_flip_p_raw'].to_numpy(dtype=float))
        return frame
    module.paired_tests = paired_tests

    def write_acceptance_gate(condition_summary: module.pd.DataFrame, composite_summary: module.pd.DataFrame, scores: module.pd.DataFrame) -> None:
        accuracy_ranked = composite_summary.sort_values('robust_accuracy_mean_mean', ascending=False).reset_index(drop=True)
        f1_ranked = composite_summary.sort_values('robust_macro_f1_mean_mean', ascending=False).reset_index(drop=True)
        accuracy_rank = int(accuracy_ranked.index[accuracy_ranked['model'] == module.MODEL_NAME][0] + 1)
        f1_rank = int(f1_ranked.index[f1_ranked['model'] == module.MODEL_NAME][0] + 1)
        proposed = composite_summary[composite_summary['model'] == module.MODEL_NAME].iloc[0]
        best_other_accuracy = accuracy_ranked[accuracy_ranked['model'] != module.MODEL_NAME].iloc[0]
        best_other_f1 = f1_ranked[f1_ranked['model'] != module.MODEL_NAME].iloc[0]
        clean = condition_summary[condition_summary['condition'] == 'Clean']
        proposed_clean = clean[clean['model'] == module.MODEL_NAME].iloc[0]
        original_clean = clean[clean['model'] == module.ORIGINAL_MODEL].iloc[0]
        clean_retained = bool(float(proposed_clean['accuracy_mean']) >= float(original_clean['accuracy_mean']) - module.CLEAN_TOLERANCE)
        pivot = scores.pivot(index='split_seed', columns='model', values='robust_macro_f1_mean')
        paired = pivot[[module.MODEL_NAME, 'Tuned_KNN']].dropna()
        difference = paired[module.MODEL_NAME].to_numpy(dtype=float) - paired['Tuned_KNN'].to_numpy(dtype=float)
        complete = bool(len(paired) == len(module.RUNS))
        rank_passed = bool(accuracy_rank == 1 and f1_rank == 1)
        overall_passed = bool(complete and clean_retained and rank_passed)
        module.pd.DataFrame([{'model': module.MODEL_NAME, 'completed_split_count': int(len(paired)), 'all_splits_complete': complete, 'robust_accuracy_mean': float(proposed['robust_accuracy_mean_mean']), 'robust_accuracy_rank': accuracy_rank, 'best_other_accuracy_model': str(best_other_accuracy['model']), 'best_other_accuracy_mean': float(best_other_accuracy['robust_accuracy_mean_mean']), 'robust_macro_f1_mean': float(proposed['robust_macro_f1_mean_mean']), 'robust_macro_f1_rank': f1_rank, 'best_other_macro_f1_model': str(best_other_f1['model']), 'best_other_macro_f1_mean': float(best_other_f1['robust_macro_f1_mean_mean']), 'wins_vs_knn_across_five_splits': int(module.np.sum(difference > 1e-12)), 'clean_accuracy_mean': float(proposed_clean['accuracy_mean']), 'original_clean_accuracy_mean': float(original_clean['accuracy_mean']), 'clean_accuracy_retained': clean_retained, 'rank_gate_passed': rank_passed, 'overall_gate_passed': overall_passed}]).to_csv(module.OUTPUT_ROOT / 'manuscript_acceptance_gate.csv', index=False, encoding='utf-8-sig')
    module.write_acceptance_gate = write_acceptance_gate

    def refresh_outputs() -> None:
        new_raw = module.collect_new_rows()
        if new_raw.empty or new_raw['split_seed'].nunique() < 2:
            return
        reference_raw = module.pd.read_csv(module.REFERENCE_ROOT / 'all_robustness_metrics.csv')
        combined = module.pd.concat([reference_raw, new_raw], ignore_index=True)
        per_split = module.base.build_per_split_table(combined)
        per_split.to_csv(module.OUTPUT_ROOT / 'per_split_all_models.csv', index=False, encoding='utf-8-sig')
        condition_summary = module.base.t_summary(per_split)
        condition_summary.sort_values(['condition', 'model']).to_csv(module.OUTPUT_ROOT / 'paper_table_all_conditions_student_t_ci.csv', index=False, encoding='utf-8-sig')
        condition_summary[condition_summary['condition'] != 'Clean'].sort_values(['condition', 'model']).to_csv(module.OUTPUT_ROOT / 'paper_table_perturbed_only_student_t_ci.csv', index=False, encoding='utf-8-sig')
        scores = module.base.composite_scores(per_split)
        scores.to_csv(module.OUTPUT_ROOT / 'per_split_composite.csv', index=False, encoding='utf-8-sig')
        composite_summary = module.base.summarize_composite(scores)
        composite_summary.sort_values('robust_accuracy_mean_mean', ascending=False).to_csv(module.OUTPUT_ROOT / 'paper_table_composite_student_t_ci.csv', index=False, encoding='utf-8-sig')
        module.paired_tests(scores).to_csv(module.OUTPUT_ROOT / 'paired_tests_distilled_robust_final.csv', index=False, encoding='utf-8-sig')
        module.write_acceptance_gate(condition_summary, composite_summary, scores)
    module.refresh_outputs = refresh_outputs

    def main() -> None:
        module.validate_or_create_contract()
        complete = module.repeated.load_stored_complete_dataset()
        groups = module.repeated.exact_feature_groups(complete['x_stored'])
        device = module.torch.device('cuda' if module.torch.cuda.is_available() else 'cpu')
        module.print(f'Device: {device}')
        module.print(f'Output: {module.OUTPUT_ROOT}')
        for (split_seed, train_seed) in module.RUNS:
            module.print(f'\n========== split_seed={split_seed}, train_search_seed={train_seed} ==========')
            module.run_one_split(complete, groups, split_seed, train_seed, device)
            module.refresh_outputs()
        module.refresh_outputs()
        module.print('\nDistilled robust experiment completed.')
        module.print('Acceptance gate:', module.OUTPUT_ROOT / 'manuscript_acceptance_gate.csv')
        module.print('Composite table:', module.OUTPUT_ROOT / 'paper_table_composite_student_t_ci.csv')
        module.print('Paired tests:', module.OUTPUT_ROOT / 'paired_tests_distilled_robust_final.csv')
    module.main = main
    return module

def build_imputation():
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
    import sys
    module.sys = sys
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
    import torch
    module.torch = torch
    from scipy.stats import ttest_rel
    module.ttest_rel = ttest_rel
    from sklearn.ensemble import ExtraTreesRegressor
    module.ExtraTreesRegressor = ExtraTreesRegressor
    from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
    module.mean_absolute_error = mean_absolute_error
    module.mean_squared_error = mean_squared_error
    module.r2_score = r2_score
    module.SCRIPT_DIR = module.Path(module.__file__).resolve().parent
    module.DISTILLED_SCRIPT = module.SCRIPT_DIR / 'models.py'
    module.distilled = build_distillation()
    module.base = module.distilled.base
    module.four_stage = module.distilled.four_stage
    module.repeated = module.distilled.repeated
    module.robustness = module.distilled.robustness
    module.RUNS: module.List[module.Tuple[int, int]] = list(module.distilled.RUNS)
    module.REFERENCE_ROOT = module.distilled.REFERENCE_ROOT
    module.DISTILLED_ROOT = module.distilled.OUTPUT_ROOT
    module.OUTPUT_ROOT = module.SCRIPT_DIR / 'results_learned_imputation_robustness' / 'formal_v1'
    module.PROPOSED_MODEL = module.distilled.MODEL_NAME
    module.ORIGINAL_MODEL = 'NSGAII_BO_CNN'
    module.MODEL_ORDER = list(module.robustness.MODEL_ORDER) + [module.PROPOSED_MODEL]
    module.COMPARISON_MODELS = [module.ORIGINAL_MODEL, 'Tuned_KNN']
    module.CLEAN_TOLERANCE = 0.005
    module.IMPUTER_SETTINGS: module.Dict[str, module.Any] = {'n_estimators': 300, 'max_depth': None, 'min_samples_leaf': 1, 'max_features': 1.0, 'bootstrap': False, 'n_jobs': -1}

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
        with path.open('w', encoding='utf-8') as handle:
            module.json.dump(payload, handle, indent=2, ensure_ascii=False, default=module.json_default)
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
        required = [module.DISTILLED_SCRIPT, module.REFERENCE_ROOT / 'all_robustness_metrics.csv', module.DISTILLED_ROOT / 'all_distilled_robust_metrics.csv', module.DISTILLED_ROOT / 'manuscript_acceptance_gate.csv']
        for (_, train_seed) in module.RUNS:
            required.extend([module.DISTILLED_ROOT / f'seed_{train_seed}' / 'selected_models' / module.PROPOSED_MODEL / 'best_model.pt', module.DISTILLED_ROOT / f'seed_{train_seed}' / 'selected_models' / module.PROPOSED_MODEL / 'metrics.json'])
        missing = [str(path) for path in required if not path.exists()]
        if missing:
            raise FileNotFoundError('Missing completed 07 prerequisite: ' + ', '.join(missing))
        module.OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
        contract_path = module.OUTPUT_ROOT / 'learned_imputation_contract.json'
        payload = {'method': 'ten training-only ExtraTrees sensor reconstruction models', 'imputer_settings': module.IMPUTER_SETTINGS, 'input_to_imputer': 'the other nine scaled sensor measurements', 'target': 'the held-out scaled sensor measurement', 'fairness': 'every classifier receives identical reconstructed arrays', 'runs': [{'split_seed': split_seed, 'train_search_seed': train_seed} for (split_seed, train_seed) in module.RUNS], 'distilled_script_sha256': module.sha256_file(module.DISTILLED_SCRIPT), 'reference_metrics_sha256': module.sha256_file(module.REFERENCE_ROOT / 'all_robustness_metrics.csv'), 'distilled_metrics_sha256': module.sha256_file(module.DISTILLED_ROOT / 'all_distilled_robust_metrics.csv')}
        if contract_path.exists():
            old = module.load_json(contract_path)
            if old != payload:
                raise RuntimeError('The 08 experiment contract changed. Use a new output folder.')
        else:
            module.save_json(contract_path, payload)
    module.validate_or_create_contract = validate_or_create_contract

    def load_distilled_model(train_seed: int, device: module.torch.device) -> module.Tuple[str, module.Any, module.Dict[str, module.Any]]:
        model_dir = module.DISTILLED_ROOT / f'seed_{train_seed}' / 'selected_models' / module.PROPOSED_MODEL
        payload = module.load_json(model_dir / 'metrics.json')
        checkpoint = module.torch.load(model_dir / 'best_model.pt', map_location=device, weights_only=True)
        model = module.four_stage.CommonCNN(payload['config']).to(device)
        model.load_state_dict(checkpoint['state_dict'])
        model.eval()
        return ('cnn', model, payload)
    module.load_distilled_model = load_distilled_model

    def train_imputers_and_reconstruct(arrays: module.Dict[str, module.np.ndarray], split_seed: int, seed_dir: module.Path) -> module.Tuple[module.List[module.Tuple[int, module.np.ndarray]], module.pd.DataFrame]:
        train = arrays['train_x'].reshape(len(arrays['train_x']), -1)
        validation = arrays['val_x'].reshape(len(arrays['val_x']), -1)
        test = arrays['test_x'].reshape(len(arrays['test_x']), -1)
        reconstructed_arrays: module.List[module.Tuple[int, module.np.ndarray]] = []
        metric_rows: module.List[module.Dict[str, module.Any]] = []
        imputer_dir = seed_dir / 'sensor_imputers'
        imputer_dir.mkdir(parents=True, exist_ok=True)
        for feature_index in range(train.shape[1]):
            predictors = [index for index in range(train.shape[1]) if index != feature_index]
            estimator = module.ExtraTreesRegressor(random_state=split_seed * 100 + feature_index, **module.IMPUTER_SETTINGS)
            estimator.fit(train[:, predictors], train[:, feature_index])
            validation_prediction = estimator.predict(validation[:, predictors])
            test_prediction = estimator.predict(test[:, predictors])
            metric_rows.append({'split_seed': split_seed, 'missing_feature_index': feature_index, 'missing_feature_number': feature_index + 1, 'validation_mae': float(module.mean_absolute_error(validation[:, feature_index], validation_prediction)), 'validation_rmse': float(module.math.sqrt(module.mean_squared_error(validation[:, feature_index], validation_prediction))), 'validation_r2': float(module.r2_score(validation[:, feature_index], validation_prediction)), 'test_mae': float(module.mean_absolute_error(test[:, feature_index], test_prediction)), 'test_rmse': float(module.math.sqrt(module.mean_squared_error(test[:, feature_index], test_prediction))), 'test_r2': float(module.r2_score(test[:, feature_index], test_prediction))})
            reconstructed = test.copy()
            reconstructed[:, feature_index] = test_prediction.astype(module.np.float32)
            reconstructed_arrays.append((feature_index, reconstructed.astype(module.np.float32).reshape(arrays['test_x'].shape)))
            module.pd.DataFrame({'sample_index': module.np.arange(len(test_prediction)), 'true_value': test[:, feature_index], 'imputed_value': test_prediction}).to_csv(imputer_dir / f'feature_{feature_index + 1:02d}_test_imputation.csv', index=False, encoding='utf-8-sig')
        metrics = module.pd.DataFrame(metric_rows)
        metrics.to_csv(seed_dir / 'imputation_quality.csv', index=False, encoding='utf-8-sig')
        return (reconstructed_arrays, metrics)
    module.train_imputers_and_reconstruct = train_imputers_and_reconstruct

    def run_one_split(complete: module.Dict[str, module.Any], groups: module.np.ndarray, split_seed: int, train_seed: int, device: module.torch.device) -> None:
        seed_dir = module.OUTPUT_ROOT / f'seed_{train_seed}'
        seed_dir.mkdir(parents=True, exist_ok=True)
        result_path = seed_dir / 'learned_missing_metrics.csv'
        if result_path.exists():
            module.print(f'seed {train_seed}: existing 08 result found, skipping')
            return
        (arrays, _) = module.repeated.prepare_one_split(complete, groups, split_seed, train_seed, seed_dir)
        module.print('  Fitting ten training-only sensor reconstructors')
        (reconstructed, _) = module.train_imputers_and_reconstruct(arrays, split_seed, seed_dir)
        rows: module.List[module.Dict[str, module.Any]] = []
        for model_name in module.MODEL_ORDER:
            module.print(f'  Evaluating learned missingness: {model_name}')
            if model_name == module.PROPOSED_MODEL:
                (model_kind, model, payload) = module.load_distilled_model(train_seed, device)
            else:
                (model_kind, model, payload) = module.robustness.load_locked_model(model_name, train_seed, device)
            for (feature_index, reconstructed_x) in reconstructed:
                metrics = module.robustness.evaluate_locked(model_name, model_kind, model, payload, reconstructed_x, arrays['test_y'], train_seed, device)
                row = {'split_seed': split_seed, 'train_search_seed': train_seed, 'model': model_name, 'condition': 'OneSensorMissing', 'level': float('nan'), 'repetition': feature_index + 1, 'missing_feature_index': feature_index, 'imputation_method': 'training_only_ExtraTrees'}
                row.update(metrics)
                rows.append(row)
            del model
            if module.torch.cuda.is_available():
                module.torch.cuda.empty_cache()
        module.pd.DataFrame(rows).to_csv(result_path, index=False, encoding='utf-8-sig')
    module.run_one_split = run_one_split

    def collect_new_rows() -> module.Tuple[module.pd.DataFrame, module.pd.DataFrame]:
        metric_frames: module.List[module.pd.DataFrame] = []
        quality_frames: module.List[module.pd.DataFrame] = []
        for (_, train_seed) in module.RUNS:
            seed_dir = module.OUTPUT_ROOT / f'seed_{train_seed}'
            metric_path = seed_dir / 'learned_missing_metrics.csv'
            quality_path = seed_dir / 'imputation_quality.csv'
            if metric_path.exists():
                metric_frames.append(module.pd.read_csv(metric_path))
            if quality_path.exists():
                quality_frames.append(module.pd.read_csv(quality_path))
        metrics = module.pd.concat(metric_frames, ignore_index=True) if metric_frames else module.pd.DataFrame()
        quality = module.pd.concat(quality_frames, ignore_index=True) if quality_frames else module.pd.DataFrame()
        if not metrics.empty:
            metrics.to_csv(module.OUTPUT_ROOT / 'all_learned_missing_metrics.csv', index=False, encoding='utf-8-sig')
        if not quality.empty:
            quality.to_csv(module.OUTPUT_ROOT / 'all_imputation_quality.csv', index=False, encoding='utf-8-sig')
        return (metrics, quality)
    module.collect_new_rows = collect_new_rows

    def exact_sign_flip_pvalue(differences: module.np.ndarray) -> float:
        observed = abs(float(module.np.mean(differences)))
        extreme = 0
        total = 2 ** len(differences)
        for signs_tuple in module.itertools.product((-1.0, 1.0), repeat=len(differences)):
            signs = module.np.asarray(signs_tuple, dtype=float)
            if abs(float(module.np.mean(signs * differences))) >= observed - 1e-15:
                extreme += 1
        return float(extreme / total)
    module.exact_sign_flip_pvalue = exact_sign_flip_pvalue

    def holm_adjust(values: module.np.ndarray) -> module.np.ndarray:
        adjusted = module.np.full(len(values), module.np.nan, dtype=float)
        finite = module.np.flatnonzero(module.np.isfinite(values))
        if not len(finite):
            return adjusted
        local = values[finite]
        order = module.np.argsort(local)
        running = 0.0
        for (rank, index) in enumerate(order):
            running = max(running, (len(local) - rank) * local[index])
            adjusted[finite[index]] = min(1.0, running)
        return adjusted
    module.holm_adjust = holm_adjust

    def paired_tests(scores: module.pd.DataFrame) -> module.pd.DataFrame:
        pivot = scores.pivot(index='split_seed', columns='model', values='robust_macro_f1_mean')
        rows: module.List[module.Dict[str, module.Any]] = []
        for comparison in module.COMPARISON_MODELS:
            paired = pivot[[module.PROPOSED_MODEL, comparison]].dropna()
            proposed_values = paired[module.PROPOSED_MODEL].to_numpy(dtype=float)
            comparison_values = paired[comparison].to_numpy(dtype=float)
            difference = proposed_values - comparison_values
            if module.np.all(module.np.abs(difference) <= 1e-15):
                t_p = 1.0
            else:
                t_p = float(module.ttest_rel(proposed_values, comparison_values).pvalue)
            rows.append({'proposed_model': module.PROPOSED_MODEL, 'comparison_model': comparison, 'n_pairs': len(difference), 'mean_macro_f1_difference': float(module.np.mean(difference)), 'wins_proposed': int(module.np.sum(difference > 1e-12)), 'ties': int(module.np.sum(module.np.abs(difference) <= 1e-12)), 'wins_comparison': int(module.np.sum(difference < -1e-12)), 'paired_t_p_raw': t_p, 'exact_sign_flip_p_raw': module.exact_sign_flip_pvalue(difference)})
        frame = module.pd.DataFrame(rows)
        frame['paired_t_p_holm'] = module.holm_adjust(frame['paired_t_p_raw'].to_numpy(dtype=float))
        frame['exact_sign_flip_p_holm'] = module.holm_adjust(frame['exact_sign_flip_p_raw'].to_numpy(dtype=float))
        return frame
    module.paired_tests = paired_tests

    def write_acceptance_gate(condition_summary: module.pd.DataFrame, composite_summary: module.pd.DataFrame, scores: module.pd.DataFrame) -> None:
        accuracy_ranked = composite_summary.sort_values('robust_accuracy_mean_mean', ascending=False).reset_index(drop=True)
        f1_ranked = composite_summary.sort_values('robust_macro_f1_mean_mean', ascending=False).reset_index(drop=True)
        accuracy_rank = int(accuracy_ranked.index[accuracy_ranked['model'] == module.PROPOSED_MODEL][0] + 1)
        f1_rank = int(f1_ranked.index[f1_ranked['model'] == module.PROPOSED_MODEL][0] + 1)
        proposed = composite_summary[composite_summary['model'] == module.PROPOSED_MODEL].iloc[0]
        best_other_accuracy = accuracy_ranked[accuracy_ranked['model'] != module.PROPOSED_MODEL].iloc[0]
        best_other_f1 = f1_ranked[f1_ranked['model'] != module.PROPOSED_MODEL].iloc[0]
        clean = condition_summary[condition_summary['condition'] == 'Clean']
        proposed_clean = clean[clean['model'] == module.PROPOSED_MODEL].iloc[0]
        original_clean = clean[clean['model'] == module.ORIGINAL_MODEL].iloc[0]
        clean_retained = bool(float(proposed_clean['accuracy_mean']) >= float(original_clean['accuracy_mean']) - module.CLEAN_TOLERANCE)
        pivot = scores.pivot(index='split_seed', columns='model', values='robust_macro_f1_mean')
        paired = pivot[[module.PROPOSED_MODEL, 'Tuned_KNN']].dropna()
        difference = paired[module.PROPOSED_MODEL].to_numpy(dtype=float) - paired['Tuned_KNN'].to_numpy(dtype=float)
        complete = bool(len(paired) == len(module.RUNS))
        rank_passed = bool(accuracy_rank == 1 and f1_rank == 1)
        module.pd.DataFrame([{'model': module.PROPOSED_MODEL, 'completed_split_count': len(paired), 'all_splits_complete': complete, 'robust_accuracy_mean': float(proposed['robust_accuracy_mean_mean']), 'robust_accuracy_rank': accuracy_rank, 'best_other_accuracy_model': str(best_other_accuracy['model']), 'best_other_accuracy_mean': float(best_other_accuracy['robust_accuracy_mean_mean']), 'robust_macro_f1_mean': float(proposed['robust_macro_f1_mean_mean']), 'robust_macro_f1_rank': f1_rank, 'best_other_macro_f1_model': str(best_other_f1['model']), 'best_other_macro_f1_mean': float(best_other_f1['robust_macro_f1_mean_mean']), 'wins_vs_knn_across_five_splits': int(module.np.sum(difference > 1e-12)), 'clean_accuracy_mean': float(proposed_clean['accuracy_mean']), 'original_clean_accuracy_mean': float(original_clean['accuracy_mean']), 'clean_accuracy_retained': clean_retained, 'rank_gate_passed': rank_passed, 'overall_gate_passed': bool(complete and clean_retained and rank_passed), 'missing_imputation': 'training_only_ExtraTrees_for_all_models'}]).to_csv(module.OUTPUT_ROOT / 'manuscript_acceptance_gate.csv', index=False, encoding='utf-8-sig')
    module.write_acceptance_gate = write_acceptance_gate

    def refresh_outputs() -> None:
        (learned_missing, _) = module.collect_new_rows()
        if learned_missing.empty or learned_missing['split_seed'].nunique() < 2:
            return
        original = module.pd.read_csv(module.REFERENCE_ROOT / 'all_robustness_metrics.csv')
        proposed = module.pd.read_csv(module.DISTILLED_ROOT / 'all_distilled_robust_metrics.csv')
        original = original[original['condition'] != 'OneSensorMissing']
        proposed = proposed[proposed['condition'] != 'OneSensorMissing']
        combined = module.pd.concat([original, proposed, learned_missing], ignore_index=True, sort=False)
        combined.to_csv(module.OUTPUT_ROOT / 'all_metrics_with_learned_imputation.csv', index=False, encoding='utf-8-sig')
        per_split = module.base.build_per_split_table(combined)
        per_split.to_csv(module.OUTPUT_ROOT / 'per_split_all_models.csv', index=False, encoding='utf-8-sig')
        condition_summary = module.base.t_summary(per_split)
        condition_summary.sort_values(['condition', 'model']).to_csv(module.OUTPUT_ROOT / 'paper_table_all_conditions_student_t_ci.csv', index=False, encoding='utf-8-sig')
        condition_summary[condition_summary['condition'] != 'Clean'].sort_values(['condition', 'model']).to_csv(module.OUTPUT_ROOT / 'paper_table_perturbed_only_student_t_ci.csv', index=False, encoding='utf-8-sig')
        scores = module.base.composite_scores(per_split)
        scores.to_csv(module.OUTPUT_ROOT / 'per_split_composite.csv', index=False, encoding='utf-8-sig')
        composite_summary = module.base.summarize_composite(scores)
        composite_summary.sort_values('robust_accuracy_mean_mean', ascending=False).to_csv(module.OUTPUT_ROOT / 'paper_table_composite_student_t_ci.csv', index=False, encoding='utf-8-sig')
        module.paired_tests(scores).to_csv(module.OUTPUT_ROOT / 'paired_tests_learned_imputation.csv', index=False, encoding='utf-8-sig')
        module.write_acceptance_gate(condition_summary, composite_summary, scores)
    module.refresh_outputs = refresh_outputs

    def main() -> None:
        module.validate_or_create_contract()
        complete = module.repeated.load_stored_complete_dataset()
        groups = module.repeated.exact_feature_groups(complete['x_stored'])
        device = module.torch.device('cuda' if module.torch.cuda.is_available() else 'cpu')
        module.print(f'Device: {device}')
        module.print(f'Output: {module.OUTPUT_ROOT}')
        for (split_seed, train_seed) in module.RUNS:
            module.print(f'\n========== split_seed={split_seed}, train_search_seed={train_seed} ==========')
            module.run_one_split(complete, groups, split_seed, train_seed, device)
            module.refresh_outputs()
        module.refresh_outputs()
        module.print('\nLearned-imputation robustness experiment completed.')
        module.print('Acceptance gate:', module.OUTPUT_ROOT / 'manuscript_acceptance_gate.csv')
        module.print('Composite table:', module.OUTPUT_ROOT / 'paper_table_composite_student_t_ci.csv')
        module.print('Imputation quality:', module.OUTPUT_ROOT / 'all_imputation_quality.csv')
    module.main = main
    return module

def build_robust_helpers():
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
    import sys
    module.sys = sys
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
    import pandas as pd
    module.pd = pd
    import torch
    module.torch = torch
    from scipy.stats import ttest_rel
    module.ttest_rel = ttest_rel
    from sklearn.ensemble import ExtraTreesRegressor
    module.ExtraTreesRegressor = ExtraTreesRegressor
    module.SCRIPT_DIR = module.Path(module.__file__).resolve().parent
    module.IMPUTATION_SCRIPT = module.SCRIPT_DIR / 'models.py'
    module.imputation = build_imputation()
    module.distilled = module.imputation.distilled
    module.base = module.imputation.base
    module.four_stage = module.imputation.four_stage
    module.repeated = module.imputation.repeated
    module.robustness = module.imputation.robustness
    module.RUNS: module.List[module.Tuple[int, int]] = list(module.imputation.RUNS)
    module.CNN_ROOT = module.base.CNN_ROOT
    module.DISTILLED_ROOT = module.imputation.DISTILLED_ROOT
    module.IMPUTATION_ROOT = module.imputation.OUTPUT_ROOT
    module.OUTPUT_ROOT = module.SCRIPT_DIR / 'results_model_soup_robustness' / 'formal_v1'
    module.ORIGINAL_MODEL = 'NSGAII_BO_CNN'
    module.DISTILLED_MODEL = module.imputation.PROPOSED_MODEL
    module.PROPOSED_MODEL = 'ModelSoup_NSGAII_BO_CNN'
    module.CLEAN_TOLERANCE = 0.005
    module.MIXING_WEIGHTS = [0.1, 0.2, 0.35, 0.5]
    module.MAX_GREEDY_STEPS = 7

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
        with path.open('w', encoding='utf-8') as handle:
            module.json.dump(payload, handle, indent=2, ensure_ascii=False, default=module.json_default)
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
        required = [module.IMPUTATION_SCRIPT, module.IMPUTATION_ROOT / 'all_metrics_with_learned_imputation.csv', module.IMPUTATION_ROOT / 'manuscript_acceptance_gate.csv']
        for (_, train_seed) in module.RUNS:
            endpoint_dir = module.DISTILLED_ROOT / f'seed_{train_seed}' / 'selected_models' / module.DISTILLED_MODEL
            required.extend([module.CNN_ROOT / f'seed_{train_seed}' / 'selected_models' / module.ORIGINAL_MODEL / 'best_model.pt', module.CNN_ROOT / f'seed_{train_seed}' / 'selected_models' / module.ORIGINAL_MODEL / 'metrics.json', endpoint_dir / 'best_model.pt', endpoint_dir / 'metrics.json'])
            required.extend(sorted(endpoint_dir.glob('endpoint_*.pt')))
            if len(list(endpoint_dir.glob('endpoint_*.pt'))) != 6:
                raise FileNotFoundError(f'Expected six saved robust endpoints in {endpoint_dir}')
        missing = [str(path) for path in required if not path.exists()]
        if missing:
            raise FileNotFoundError('Missing completed prerequisite: ' + ', '.join(missing))
        module.OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
        path = module.OUTPUT_ROOT / 'model_soup_contract.json'
        payload = {'method': 'validation-selected greedy weight soup', 'candidate_architecture': 'same NSGA-II-BO-CNN for every checkpoint', 'candidate_sources': ['original locked checkpoint', '07 selected distilled checkpoint', 'six pre-test 07 robust endpoints'], 'mixing_weights': module.MIXING_WEIGHTS, 'max_greedy_steps': module.MAX_GREEDY_STEPS, 'clean_tolerance': module.CLEAN_TOLERANCE, 'missing_data': 'training-only ExtraTrees reconstruction from 08', 'selection': 'validation composite Macro-F1 only', 'test_used_for_selection': False, 'runs': [{'split_seed': split_seed, 'train_search_seed': train_seed} for (split_seed, train_seed) in module.RUNS], 'imputation_script_sha256': module.sha256_file(module.IMPUTATION_SCRIPT), 'imputation_reference_sha256': module.sha256_file(module.IMPUTATION_ROOT / 'all_metrics_with_learned_imputation.csv')}
        if path.exists():
            old = module.load_json(path)
            if old != payload:
                raise RuntimeError('The 09 contract changed. Use a new output folder.')
        else:
            module.save_json(path, payload)
    module.validate_or_create_contract = validate_or_create_contract

    def clone_state(state: module.Dict[str, module.torch.Tensor]) -> module.Dict[str, module.torch.Tensor]:
        return {key: value.detach().clone() for (key, value) in state.items()}
    module.clone_state = clone_state

    def cpu_state(state: module.Dict[str, module.torch.Tensor]) -> module.Dict[str, module.torch.Tensor]:
        return {key: value.detach().cpu().clone() for (key, value) in state.items()}
    module.cpu_state = cpu_state

    def mix_states(current: module.Dict[str, module.torch.Tensor], candidate: module.Dict[str, module.torch.Tensor], candidate_weight: float) -> module.Dict[str, module.torch.Tensor]:
        result: module.Dict[str, module.torch.Tensor] = {}
        for key in current:
            left = current[key]
            right = candidate[key].to(left.device)
            if module.torch.is_floating_point(left):
                result[key] = (1.0 - candidate_weight) * left + candidate_weight * right
            else:
                result[key] = right if candidate_weight >= 0.5 else left
        return result
    module.mix_states = mix_states

    def load_candidates(train_seed: int, device: module.torch.device) -> module.Tuple[module.Dict[str, module.Any], module.List[module.Dict[str, module.Any]]]:
        original_dir = module.CNN_ROOT / f'seed_{train_seed}' / 'selected_models' / module.ORIGINAL_MODEL
        original_payload = module.load_json(original_dir / 'metrics.json')
        config = original_payload['config']
        original_checkpoint = module.torch.load(original_dir / 'best_model.pt', map_location=device, weights_only=True)
        candidates: module.List[module.Dict[str, module.Any]] = [{'name': 'original_locked', 'state_dict': {key: value.to(device) for (key, value) in original_checkpoint['state_dict'].items()}}]
        distilled_dir = module.DISTILLED_ROOT / f'seed_{train_seed}' / 'selected_models' / module.DISTILLED_MODEL
        selected_checkpoint = module.torch.load(distilled_dir / 'best_model.pt', map_location=device, weights_only=True)
        candidates.append({'name': 'distilled_selected', 'state_dict': {key: value.to(device) for (key, value) in selected_checkpoint['state_dict'].items()}})
        for path in sorted(distilled_dir.glob('endpoint_*.pt')):
            checkpoint = module.torch.load(path, map_location=device, weights_only=True)
            candidates.append({'name': path.stem, 'state_dict': {key: value.to(device) for (key, value) in checkpoint['state_dict'].items()}})
        return (config, candidates)
    module.load_candidates = load_candidates

    def learned_missing_arrays(arrays: module.Dict[str, module.np.ndarray], split_seed: int) -> module.Tuple[module.List[module.Tuple[str, module.np.ndarray]], module.List[module.Tuple[int, module.np.ndarray]]]:
        train = arrays['train_x'].reshape(len(arrays['train_x']), -1)
        validation = arrays['val_x'].reshape(len(arrays['val_x']), -1)
        test = arrays['test_x'].reshape(len(arrays['test_x']), -1)
        validation_arrays: module.List[module.Tuple[str, module.np.ndarray]] = []
        test_arrays: module.List[module.Tuple[int, module.np.ndarray]] = []
        for feature_index in range(train.shape[1]):
            predictors = [index for index in range(train.shape[1]) if index != feature_index]
            estimator = module.ExtraTreesRegressor(random_state=split_seed * 100 + feature_index, **module.imputation.IMPUTER_SETTINGS)
            estimator.fit(train[:, predictors], train[:, feature_index])
            validation_reconstructed = validation.copy()
            validation_reconstructed[:, feature_index] = estimator.predict(validation[:, predictors]).astype(module.np.float32)
            validation_arrays.append((f'OneSensorMissing_{feature_index + 1:02d}', validation_reconstructed.astype(module.np.float32).reshape(arrays['val_x'].shape)))
            test_reconstructed = test.copy()
            test_reconstructed[:, feature_index] = estimator.predict(test[:, predictors]).astype(module.np.float32)
            test_arrays.append((feature_index, test_reconstructed.astype(module.np.float32).reshape(arrays['test_x'].shape)))
        return (validation_arrays, test_arrays)
    module.learned_missing_arrays = learned_missing_arrays

    def validation_conditions_with_learned_missing(arrays: module.Dict[str, module.np.ndarray], split_seed: int, learned_validation: module.List[module.Tuple[str, module.np.ndarray]]) -> module.List[module.Tuple[str, module.np.ndarray]]:
        ordinary = [item for item in module.base.fixed_validation_conditions(arrays, split_seed) if not item[0].startswith('OneSensorMissing_')]
        return ordinary + learned_validation
    module.validation_conditions_with_learned_missing = validation_conditions_with_learned_missing

    def evaluate_state(model: module.torch.nn.Module, state: module.Dict[str, module.torch.Tensor], arrays: module.Dict[str, module.np.ndarray], conditions: module.Sequence[module.Tuple[str, module.np.ndarray]], config: module.Dict[str, module.Any], train_seed: int, device: module.torch.device) -> module.Dict[str, float]:
        model.load_state_dict(state)
        return module.base.validation_scores(model, arrays, conditions, int(config['batch_size']), train_seed, device)
    module.evaluate_state = evaluate_state

    def scores_better(new: module.Dict[str, float], old: module.Dict[str, float]) -> bool:
        if new['robust_macro_f1'] > old['robust_macro_f1'] + 1e-12:
            return True
        if abs(new['robust_macro_f1'] - old['robust_macro_f1']) <= 1e-12:
            return new['clean_macro_f1'] > old['clean_macro_f1']
        return False
    module.scores_better = scores_better

    def select_model_soup(arrays: module.Dict[str, module.np.ndarray], split_seed: int, train_seed: int, device: module.torch.device, seed_dir: module.Path) -> module.Tuple[module.torch.nn.Module, module.Dict[str, module.Any], module.List[module.Tuple[int, module.np.ndarray]]]:
        model_dir = seed_dir / 'selected_models' / module.PROPOSED_MODEL
        checkpoint_path = model_dir / 'best_model.pt'
        metadata_path = model_dir / 'metrics.json'
        search_path = model_dir / 'validation_soup_search.csv'
        model_dir.mkdir(parents=True, exist_ok=True)
        (config, candidates) = module.load_candidates(train_seed, device)
        (learned_validation, learned_test) = module.learned_missing_arrays(arrays, split_seed)
        conditions = module.validation_conditions_with_learned_missing(arrays, split_seed, learned_validation)
        model = module.four_stage.CommonCNN(config).to(device)
        if checkpoint_path.exists() and metadata_path.exists() and search_path.exists():
            checkpoint = module.torch.load(checkpoint_path, map_location=device, weights_only=True)
            model.load_state_dict(checkpoint['state_dict'])
            return (model, module.load_json(metadata_path), learned_test)
        search_rows: module.List[module.Dict[str, module.Any]] = []
        single_results: module.List[module.Dict[str, module.Any]] = []
        original_scores: module.Dict[str, float] | None = None
        for candidate in candidates:
            scores = module.evaluate_state(model, candidate['state_dict'], arrays, conditions, config, train_seed, device)
            if candidate['name'] == 'original_locked':
                original_scores = dict(scores)
            single_results.append({'candidate': candidate, 'scores': dict(scores)})
        if original_scores is None:
            raise RuntimeError('Original checkpoint was not evaluated')
        clean_floor = original_scores['clean_macro_f1'] - module.CLEAN_TOLERANCE
        for item in single_results:
            eligible = item['scores']['clean_macro_f1'] >= clean_floor - 1e-12
            item['eligible'] = eligible
            search_rows.append({'step': 0, 'current_soup': 'single', 'candidate': item['candidate']['name'], 'mixing_weight': 1.0, **item['scores'], 'clean_floor': clean_floor, 'eligible': eligible, 'accepted': False})
        eligible_singles = [item for item in single_results if item['eligible']]
        if not eligible_singles:
            raise RuntimeError('No validation-eligible checkpoint exists')
        eligible_singles.sort(key=lambda item: (-item['scores']['robust_macro_f1'], -item['scores']['clean_macro_f1'], item['candidate']['name']))
        best_single = eligible_singles[0]
        current_state = module.clone_state(best_single['candidate']['state_dict'])
        current_scores = dict(best_single['scores'])
        selected_names = [best_single['candidate']['name']]
        selected_weights = {best_single['candidate']['name']: 1.0}
        remaining = [item['candidate'] for item in single_results if item['candidate']['name'] not in selected_names]
        for row in search_rows:
            if row['candidate'] == selected_names[0]:
                row['accepted'] = True
        for step in range(1, module.MAX_GREEDY_STEPS + 1):
            best_trial: module.Dict[str, module.Any] | None = None
            for candidate in remaining:
                for mixing_weight in module.MIXING_WEIGHTS:
                    trial_state = module.mix_states(current_state, candidate['state_dict'], mixing_weight)
                    scores = module.evaluate_state(model, trial_state, arrays, conditions, config, train_seed, device)
                    eligible = scores['clean_macro_f1'] >= clean_floor - 1e-12
                    trial = {'candidate': candidate, 'mixing_weight': float(mixing_weight), 'state_dict': trial_state, 'scores': dict(scores), 'eligible': eligible}
                    if eligible and (best_trial is None or module.scores_better(trial['scores'], best_trial['scores'])):
                        best_trial = trial
                    search_rows.append({'step': step, 'current_soup': '+'.join(selected_names), 'candidate': candidate['name'], 'mixing_weight': float(mixing_weight), **scores, 'clean_floor': clean_floor, 'eligible': eligible, 'accepted': False})
            if best_trial is None or not module.scores_better(best_trial['scores'], current_scores):
                break
            chosen_name = best_trial['candidate']['name']
            chosen_weight = float(best_trial['mixing_weight'])
            current_state = module.clone_state(best_trial['state_dict'])
            current_scores = dict(best_trial['scores'])
            selected_names.append(chosen_name)
            selected_weights = {name: weight * (1.0 - chosen_weight) for (name, weight) in selected_weights.items()}
            selected_weights[chosen_name] = chosen_weight
            remaining = [item for item in remaining if item['name'] != chosen_name]
            for row in reversed(search_rows):
                if int(row['step']) == step and row['candidate'] == chosen_name and (abs(float(row['mixing_weight']) - chosen_weight) <= 1e-12):
                    row['accepted'] = True
                    break
            if not remaining:
                break
        module.pd.DataFrame(search_rows).to_csv(search_path, index=False, encoding='utf-8-sig')
        module.torch.save({'state_dict': module.cpu_state(current_state), 'config': config, 'selected_components': selected_names, 'selected_weights': selected_weights, 'split_seed': split_seed, 'train_search_seed': train_seed}, checkpoint_path)
        metadata = {'model': module.PROPOSED_MODEL, 'base_model': module.ORIGINAL_MODEL, 'config': config, 'parameter_count': int(module.load_json(module.CNN_ROOT / f'seed_{train_seed}' / 'selected_models' / module.ORIGINAL_MODEL / 'metrics.json')['parameter_count']), 'split_seed': split_seed, 'train_search_seed': train_seed, 'candidate_count': len(candidates), 'selected_components': selected_names, 'selected_weights': selected_weights, 'original_validation': original_scores, 'clean_floor': clean_floor, 'selected_validation': current_scores, 'test_used_for_selection': False}
        module.save_json(metadata_path, metadata)
        model.load_state_dict(current_state)
        return (model, metadata, learned_test)
    module.select_model_soup = select_model_soup

    def evaluate_locked_test(model: module.torch.nn.Module, metadata: module.Dict[str, module.Any], arrays: module.Dict[str, module.np.ndarray], learned_test: module.List[module.Tuple[int, module.np.ndarray]], split_seed: int, train_seed: int, device: module.torch.device) -> module.pd.DataFrame:
        ordinary = [item for item in module.robustness.generate_conditions(arrays, split_seed) if item[0] != 'OneSensorMissing']
        learned = [('OneSensorMissing', float('nan'), feature_index + 1, feature_index, x) for (feature_index, x) in learned_test]
        rows: module.List[module.Dict[str, module.Any]] = []
        payload = {'config': metadata['config']}
        for (condition, level, repetition, feature_index, x) in ordinary + learned:
            metrics = module.robustness.evaluate_locked(module.PROPOSED_MODEL, 'cnn', model, payload, x, arrays['test_y'], train_seed, device)
            row = {'split_seed': split_seed, 'train_search_seed': train_seed, 'model': module.PROPOSED_MODEL, 'condition': condition, 'level': level, 'repetition': repetition, 'missing_feature_index': feature_index, 'imputation_method': 'training_only_ExtraTrees' if condition == 'OneSensorMissing' else 'not_applicable'}
            row.update(metrics)
            rows.append(row)
        return module.pd.DataFrame(rows)
    module.evaluate_locked_test = evaluate_locked_test

    def run_one_split(complete: module.Dict[str, module.Any], groups: module.np.ndarray, split_seed: int, train_seed: int, device: module.torch.device) -> None:
        seed_dir = module.OUTPUT_ROOT / f'seed_{train_seed}'
        seed_dir.mkdir(parents=True, exist_ok=True)
        result_path = seed_dir / 'robustness_metrics.csv'
        if result_path.exists():
            module.print(f'seed {train_seed}: existing 09 result found, skipping')
            return
        (arrays, _) = module.repeated.prepare_one_split(complete, groups, split_seed, train_seed, seed_dir)
        module.print('  Building validation-selected model soup')
        (model, metadata, learned_test) = module.select_model_soup(arrays, split_seed, train_seed, device, seed_dir)
        module.print('  Selected components:', ', '.join(metadata['selected_components']))
        module.print('  Locked test evaluation')
        module.evaluate_locked_test(model, metadata, arrays, learned_test, split_seed, train_seed, device).to_csv(result_path, index=False, encoding='utf-8-sig')
        del model
        if module.torch.cuda.is_available():
            module.torch.cuda.empty_cache()
    module.run_one_split = run_one_split

    def collect_new_rows() -> module.pd.DataFrame:
        frames: module.List[module.pd.DataFrame] = []
        selections: module.List[module.Dict[str, module.Any]] = []
        for (_, train_seed) in module.RUNS:
            seed_dir = module.OUTPUT_ROOT / f'seed_{train_seed}'
            result_path = seed_dir / 'robustness_metrics.csv'
            metadata_path = seed_dir / 'selected_models' / module.PROPOSED_MODEL / 'metrics.json'
            if result_path.exists():
                frames.append(module.pd.read_csv(result_path))
            if metadata_path.exists():
                payload = module.load_json(metadata_path)
                selections.append({'split_seed': payload['split_seed'], 'train_search_seed': payload['train_search_seed'], 'selected_components': ';'.join(payload['selected_components']), 'selected_weights': module.json.dumps(payload['selected_weights']), 'original_clean_macro_f1': payload['original_validation']['clean_macro_f1'], 'selected_clean_macro_f1': payload['selected_validation']['clean_macro_f1'], 'original_robust_macro_f1': payload['original_validation']['robust_macro_f1'], 'selected_robust_macro_f1': payload['selected_validation']['robust_macro_f1']})
        if selections:
            module.pd.DataFrame(selections).to_csv(module.OUTPUT_ROOT / 'selected_model_soups.csv', index=False, encoding='utf-8-sig')
        if not frames:
            return module.pd.DataFrame()
        raw = module.pd.concat(frames, ignore_index=True)
        raw.to_csv(module.OUTPUT_ROOT / 'all_model_soup_metrics.csv', index=False, encoding='utf-8-sig')
        return raw
    module.collect_new_rows = collect_new_rows

    def exact_sign_flip_pvalue(differences: module.np.ndarray) -> float:
        observed = abs(float(module.np.mean(differences)))
        extreme = 0
        total = 2 ** len(differences)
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
        for (rank, index) in enumerate(order):
            running = max(running, (len(local) - rank) * local[index])
            adjusted[finite[index]] = min(1.0, running)
        return adjusted
    module.holm_adjust = holm_adjust

    def paired_tests(scores: module.pd.DataFrame) -> module.pd.DataFrame:
        comparisons = [module.ORIGINAL_MODEL, module.DISTILLED_MODEL, 'Tuned_KNN']
        pivot = scores.pivot(index='split_seed', columns='model', values='robust_macro_f1_mean')
        rows: module.List[module.Dict[str, module.Any]] = []
        for comparison in comparisons:
            paired = pivot[[module.PROPOSED_MODEL, comparison]].dropna()
            proposed_values = paired[module.PROPOSED_MODEL].to_numpy(dtype=float)
            comparison_values = paired[comparison].to_numpy(dtype=float)
            difference = proposed_values - comparison_values
            t_p = 1.0 if module.np.all(module.np.abs(difference) <= 1e-15) else float(module.ttest_rel(proposed_values, comparison_values).pvalue)
            rows.append({'proposed_model': module.PROPOSED_MODEL, 'comparison_model': comparison, 'n_pairs': len(difference), 'mean_macro_f1_difference': float(module.np.mean(difference)), 'wins_proposed': int(module.np.sum(difference > 1e-12)), 'ties': int(module.np.sum(module.np.abs(difference) <= 1e-12)), 'wins_comparison': int(module.np.sum(difference < -1e-12)), 'paired_t_p_raw': t_p, 'exact_sign_flip_p_raw': module.exact_sign_flip_pvalue(difference)})
        frame = module.pd.DataFrame(rows)
        frame['paired_t_p_holm'] = module.holm_adjust(frame['paired_t_p_raw'].to_numpy(dtype=float))
        frame['exact_sign_flip_p_holm'] = module.holm_adjust(frame['exact_sign_flip_p_raw'].to_numpy(dtype=float))
        return frame
    module.paired_tests = paired_tests

    def write_acceptance_gate(condition_summary: module.pd.DataFrame, composite_summary: module.pd.DataFrame, scores: module.pd.DataFrame) -> None:
        accuracy_ranked = composite_summary.sort_values('robust_accuracy_mean_mean', ascending=False).reset_index(drop=True)
        f1_ranked = composite_summary.sort_values('robust_macro_f1_mean_mean', ascending=False).reset_index(drop=True)
        accuracy_rank = int(accuracy_ranked.index[accuracy_ranked['model'] == module.PROPOSED_MODEL][0] + 1)
        f1_rank = int(f1_ranked.index[f1_ranked['model'] == module.PROPOSED_MODEL][0] + 1)
        proposed = composite_summary[composite_summary['model'] == module.PROPOSED_MODEL].iloc[0]
        best_other_accuracy = accuracy_ranked[accuracy_ranked['model'] != module.PROPOSED_MODEL].iloc[0]
        best_other_f1 = f1_ranked[f1_ranked['model'] != module.PROPOSED_MODEL].iloc[0]
        clean = condition_summary[condition_summary['condition'] == 'Clean']
        proposed_clean = clean[clean['model'] == module.PROPOSED_MODEL].iloc[0]
        original_clean = clean[clean['model'] == module.ORIGINAL_MODEL].iloc[0]
        clean_retained = bool(float(proposed_clean['accuracy_mean']) >= float(original_clean['accuracy_mean']) - module.CLEAN_TOLERANCE)
        pivot = scores.pivot(index='split_seed', columns='model', values='robust_macro_f1_mean')
        paired = pivot[[module.PROPOSED_MODEL, 'Tuned_KNN']].dropna()
        difference = paired[module.PROPOSED_MODEL].to_numpy(dtype=float) - paired['Tuned_KNN'].to_numpy(dtype=float)
        complete = bool(len(paired) == len(module.RUNS))
        rank_passed = bool(accuracy_rank == 1 and f1_rank == 1)
        module.pd.DataFrame([{'model': module.PROPOSED_MODEL, 'completed_split_count': len(paired), 'all_splits_complete': complete, 'robust_accuracy_mean': float(proposed['robust_accuracy_mean_mean']), 'robust_accuracy_rank': accuracy_rank, 'best_other_accuracy_model': str(best_other_accuracy['model']), 'best_other_accuracy_mean': float(best_other_accuracy['robust_accuracy_mean_mean']), 'robust_macro_f1_mean': float(proposed['robust_macro_f1_mean_mean']), 'robust_macro_f1_rank': f1_rank, 'best_other_macro_f1_model': str(best_other_f1['model']), 'best_other_macro_f1_mean': float(best_other_f1['robust_macro_f1_mean_mean']), 'wins_vs_knn_across_five_splits': int(module.np.sum(difference > 1e-12)), 'clean_accuracy_mean': float(proposed_clean['accuracy_mean']), 'original_clean_accuracy_mean': float(original_clean['accuracy_mean']), 'clean_accuracy_retained': clean_retained, 'rank_gate_passed': rank_passed, 'overall_gate_passed': bool(complete and clean_retained and rank_passed), 'single_model_parameter_count_preserved': True}]).to_csv(module.OUTPUT_ROOT / 'manuscript_acceptance_gate.csv', index=False, encoding='utf-8-sig')
    module.write_acceptance_gate = write_acceptance_gate

    def refresh_outputs() -> None:
        new_raw = module.collect_new_rows()
        if new_raw.empty or new_raw['split_seed'].nunique() < 2:
            return
        reference = module.pd.read_csv(module.IMPUTATION_ROOT / 'all_metrics_with_learned_imputation.csv')
        combined = module.pd.concat([reference, new_raw], ignore_index=True, sort=False)
        per_split = module.base.build_per_split_table(combined)
        per_split.to_csv(module.OUTPUT_ROOT / 'per_split_all_models.csv', index=False, encoding='utf-8-sig')
        condition_summary = module.base.t_summary(per_split)
        condition_summary.sort_values(['condition', 'model']).to_csv(module.OUTPUT_ROOT / 'paper_table_all_conditions_student_t_ci.csv', index=False, encoding='utf-8-sig')
        condition_summary[condition_summary['condition'] != 'Clean'].sort_values(['condition', 'model']).to_csv(module.OUTPUT_ROOT / 'paper_table_perturbed_only_student_t_ci.csv', index=False, encoding='utf-8-sig')
        scores = module.base.composite_scores(per_split)
        scores.to_csv(module.OUTPUT_ROOT / 'per_split_composite.csv', index=False, encoding='utf-8-sig')
        composite_summary = module.base.summarize_composite(scores)
        composite_summary.sort_values('robust_accuracy_mean_mean', ascending=False).to_csv(module.OUTPUT_ROOT / 'paper_table_composite_student_t_ci.csv', index=False, encoding='utf-8-sig')
        module.paired_tests(scores).to_csv(module.OUTPUT_ROOT / 'paired_tests_model_soup.csv', index=False, encoding='utf-8-sig')
        module.write_acceptance_gate(condition_summary, composite_summary, scores)
    module.refresh_outputs = refresh_outputs

    def main() -> None:
        module.validate_or_create_contract()
        complete = module.repeated.load_stored_complete_dataset()
        groups = module.repeated.exact_feature_groups(complete['x_stored'])
        device = module.torch.device('cuda' if module.torch.cuda.is_available() else 'cpu')
        module.print(f'Device: {device}')
        module.print(f'Output: {module.OUTPUT_ROOT}')
        for (split_seed, train_seed) in module.RUNS:
            module.print(f'\n========== split_seed={split_seed}, train_search_seed={train_seed} ==========')
            module.run_one_split(complete, groups, split_seed, train_seed, device)
            module.refresh_outputs()
        module.refresh_outputs()
        module.print('\nModel-soup robustness experiment completed.')
        module.print('Acceptance gate:', module.OUTPUT_ROOT / 'manuscript_acceptance_gate.csv')
        module.print('Composite table:', module.OUTPUT_ROOT / 'paper_table_composite_student_t_ci.csv')
        module.print('Selected soups:', module.OUTPUT_ROOT / 'selected_model_soups.csv')
    module.main = main
    return module

def build_nested_knn():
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
    import sys
    module.sys = sys
    import time
    module.time = time
    from pathlib import Path
    module.Path = Path
    from typing import Any, Dict, List, Sequence, Tuple
    module.Any = Any
    module.Dict = Dict
    module.List = List
    module.Sequence = Sequence
    module.Tuple = Tuple
    import joblib
    module.joblib = joblib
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
    from sklearn.metrics import accuracy_score, f1_score
    module.accuracy_score = accuracy_score
    module.f1_score = f1_score
    from sklearn.model_selection import StratifiedGroupKFold
    module.StratifiedGroupKFold = StratifiedGroupKFold
    module.SCRIPT_DIR = module.Path(module.__file__).resolve().parent
    module.MODEL_SOUP_SCRIPT = module.SCRIPT_DIR / 'models.py'
    module.CLASSICAL_SCRIPT = module.SCRIPT_DIR / 'models.py'
    module.OUTPUT_ROOT = module.SCRIPT_DIR / 'results_knn_nested_cv_audit' / 'formal_v1'
    module.INNER_FOLDS = 5
    module.NEW_KNN_MODEL = 'NestedCV_KNN'
    module.OLD_KNN_MODEL = 'Tuned_KNN'
    module.soup = build_robust_helpers()
    module.classical = build_classical_models()
    module.repeated = module.soup.repeated
    module.robustness = module.soup.robustness
    module.base = module.soup.base
    module.RUNS: module.List[module.Tuple[int, int]] = list(module.soup.RUNS)
    module.PROPOSED_MODEL = module.soup.PROPOSED_MODEL
    module.ORIGINAL_MODEL = module.soup.ORIGINAL_MODEL
    module.KNN_CONFIGS: module.List[module.Dict[str, module.Any]] = [dict(item) for item in module.classical.KNN_CONFIGS]
    module.REFERENCE_08_ROOT = module.soup.IMPUTATION_ROOT
    module.REFERENCE_09_ROOT = module.soup.OUTPUT_ROOT
    module.REFERENCE_ALL_METRICS = module.REFERENCE_08_ROOT / 'all_metrics_with_learned_imputation.csv'
    module.REFERENCE_SOUP_METRICS = module.REFERENCE_09_ROOT / 'all_model_soup_metrics.csv'
    module.REFERENCE_09_COMPOSITE = module.REFERENCE_09_ROOT / 'per_split_composite.csv'
    module.METRIC_NAMES = list(module.base.METRIC_NAMES)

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
        with path.open('w', encoding='utf-8') as handle:
            module.json.dump(payload, handle, ensure_ascii=False, indent=2, default=module.json_default)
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

    def config_signature(config: module.Dict[str, module.Any]) -> str:
        text = module.json.dumps(config, sort_keys=True, separators=(',', ':'))
        return module.hashlib.sha256(text.encode('utf-8')).hexdigest()[:16]
    module.config_signature = config_signature

    def validate_or_create_contract() -> None:
        required = [module.MODEL_SOUP_SCRIPT, module.CLASSICAL_SCRIPT, module.REFERENCE_ALL_METRICS, module.REFERENCE_SOUP_METRICS, module.REFERENCE_09_COMPOSITE]
        missing = [str(path) for path in required if not path.exists()]
        if missing:
            raise FileNotFoundError('Missing required completed inputs:\n' + '\n'.join(missing))
        if len(module.KNN_CONFIGS) != 48:
            raise RuntimeError(f'Expected 48 locked KNN configurations, found {len(module.KNN_CONFIGS)}')
        module.OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
        contract_path = module.OUTPUT_ROOT / 'knn_nested_cv_contract.json'
        payload = {'purpose': 'validation-independent audit of the KNN selection result', 'runs': [{'split_seed': split_seed, 'train_search_seed': train_seed} for (split_seed, train_seed) in module.RUNS], 'outer_split': 'same grouped 8:1:1 split used by 01B; the outer 80% training partition alone is used for KNN selection and fitting', 'inner_cv': 'five-fold shuffled StratifiedGroupKFold inside outer training; byte-identical feature groups never cross an inner fold', 'inner_scaling': 'per-feature min-max [-1,1] fitted on each inner training fold only; inner validation is never used to fit scaling', 'final_scaling': 'per-feature min-max [-1,1] fitted on the complete outer training partition only, inherited from 01B', 'search_space_size': len(module.KNN_CONFIGS), 'search_space': module.KNN_CONFIGS, 'selection_rule': 'highest mean inner-CV macro-F1, then highest mean accuracy, then lowest macro-F1 SD, then deterministic configuration signature', 'outer_validation_use': 'reported only; never used for selection', 'outer_test_use': 'evaluated once after the KNN configuration is locked', 'robustness_conditions': 'identical noise/bias seeds and levels as 05; training-only ExtraTrees reconstruction for missing sensors as 08/09', 'model_soup_script_sha256': module.sha256_file(module.MODEL_SOUP_SCRIPT), 'classical_script_sha256': module.sha256_file(module.CLASSICAL_SCRIPT), 'reference_08_sha256': module.sha256_file(module.REFERENCE_ALL_METRICS), 'reference_09_sha256': module.sha256_file(module.REFERENCE_SOUP_METRICS), 'confidence_interval': 'two-sided Student-t 95%, df=n-1', 'test_result_target': None}
        if contract_path.exists():
            old = module.load_json(contract_path)
            if old != payload:
                raise RuntimeError('KNN audit contract changed. Use a new OUTPUT_ROOT instead of mixing incompatible results.')
        else:
            module.save_json(contract_path, payload)
    module.validate_or_create_contract = validate_or_create_contract

    def scale_inner_fold(x_train_raw: module.np.ndarray, x_validation_raw: module.np.ndarray) -> module.Tuple[module.np.ndarray, module.np.ndarray]:
        feature_min = module.np.min(x_train_raw, axis=0, keepdims=True)
        feature_max = module.np.max(x_train_raw, axis=0, keepdims=True)
        feature_range = feature_max - feature_min
        safe_range = module.np.where(feature_range > 0, feature_range, 1.0)

        def transform(x: module.np.ndarray) -> module.np.ndarray:
            scaled = 2.0 * (x - feature_min) / safe_range - 1.0
            return module.np.asarray(scaled, dtype=module.np.float32).reshape(len(x), -1)
        return (transform(x_train_raw), transform(x_validation_raw))
    module.scale_inner_fold = scale_inner_fold

    def build_inner_folds(complete: module.Dict[str, module.Any], groups: module.np.ndarray, global_train_indices: module.np.ndarray, split_seed: int, seed_dir: module.Path) -> module.List[module.Dict[str, module.np.ndarray]]:
        x_raw = complete['x_raw'][global_train_indices]
        y = complete['y'][global_train_indices].astype(module.np.int64)
        local_groups = groups[global_train_indices]
        splitter = module.StratifiedGroupKFold(n_splits=module.INNER_FOLDS, shuffle=True, random_state=split_seed + 9001)
        folds: module.List[module.Dict[str, module.np.ndarray]] = []
        assignment = module.np.full(len(global_train_indices), -1, dtype=module.np.int64)
        dummy = module.np.zeros((len(y), 1), dtype=module.np.float32)
        for (fold_number, (train_local, validation_local)) in enumerate(splitter.split(dummy, y, local_groups), start=1):
            overlap = set(local_groups[train_local].tolist()) & set(local_groups[validation_local].tolist())
            if overlap:
                raise RuntimeError(f'Exact duplicate groups cross inner fold {fold_number}')
            assignment[validation_local] = fold_number
            (train_x, validation_x) = module.scale_inner_fold(x_raw[train_local], x_raw[validation_local])
            folds.append({'fold': module.np.asarray(fold_number), 'train_x': train_x, 'train_y': y[train_local], 'validation_x': validation_x, 'validation_y': y[validation_local]})
        if module.np.any(assignment < 1):
            raise RuntimeError('Some outer-training samples were not assigned to an inner fold')
        module.pd.DataFrame({'global_index': global_train_indices, 'source_sample_id': complete['sample_ids'][global_train_indices], 'label_id': y, 'exact_feature_group': local_groups, 'inner_validation_fold': assignment}).to_csv(seed_dir / 'inner_cv_indices.csv', index=False, encoding='utf-8-sig')
        return folds
    module.build_inner_folds = build_inner_folds

    def evaluate_cv_candidate(config: module.Dict[str, module.Any], folds: module.Sequence[module.Dict[str, module.np.ndarray]], train_seed: int, cache_dir: module.Path) -> module.Dict[str, module.Any]:
        signature = module.config_signature(config)
        cache_path = cache_dir / f'{signature}.json'
        if cache_path.exists():
            return module.load_json(cache_path)
        fold_rows: module.List[module.Dict[str, module.Any]] = []
        fit_seconds = 0.0
        for fold in folds:
            estimator = module.classical.make_estimator(module.OLD_KNN_MODEL, config, train_seed, probability=True)
            start = module.time.perf_counter()
            estimator.fit(fold['train_x'], fold['train_y'])
            fit_seconds += module.time.perf_counter() - start
            prediction = estimator.predict(fold['validation_x'])
            fold_rows.append({'fold': int(fold['fold']), 'accuracy': float(module.accuracy_score(fold['validation_y'], prediction)), 'macro_f1': float(module.f1_score(fold['validation_y'], prediction, average='macro', zero_division=0))})
        accuracy = module.np.asarray([row['accuracy'] for row in fold_rows], dtype=float)
        macro_f1 = module.np.asarray([row['macro_f1'] for row in fold_rows], dtype=float)
        payload = {'signature': signature, 'config': config, 'fold_metrics': fold_rows, 'mean_accuracy': float(module.np.mean(accuracy)), 'sd_accuracy': float(module.np.std(accuracy, ddof=1)), 'mean_macro_f1': float(module.np.mean(macro_f1)), 'sd_macro_f1': float(module.np.std(macro_f1, ddof=1)), 'sum_fit_seconds': float(fit_seconds), 'outer_validation_used': False, 'outer_test_used': False}
        module.save_json(cache_path, payload)
        return payload
    module.evaluate_cv_candidate = evaluate_cv_candidate

    def candidate_sort_key(candidate: module.Dict[str, module.Any]) -> module.Tuple[float, float, float, str]:
        return (-float(candidate['mean_macro_f1']), -float(candidate['mean_accuracy']), float(candidate['sd_macro_f1']), str(candidate['signature']))
    module.candidate_sort_key = candidate_sort_key

    def select_knn_by_inner_cv(folds: module.Sequence[module.Dict[str, module.np.ndarray]], train_seed: int, seed_dir: module.Path) -> module.Dict[str, module.Any]:
        search_dir = seed_dir / 'inner_cv_search'
        cache_dir = search_dir / 'candidate_cache'
        cache_dir.mkdir(parents=True, exist_ok=True)
        candidates: module.List[module.Dict[str, module.Any]] = []
        for (index, config) in enumerate(module.KNN_CONFIGS, start=1):
            candidate = module.evaluate_cv_candidate(config, folds, train_seed, cache_dir)
            candidates.append(candidate)
            module.print(f"  KNN {index:02d}/{len(module.KNN_CONFIGS)}: CV F1={candidate['mean_macro_f1']:.6f} +/- {candidate['sd_macro_f1']:.6f}, ACC={candidate['mean_accuracy']:.6f}")
        candidate_rows: module.List[module.Dict[str, module.Any]] = []
        fold_rows: module.List[module.Dict[str, module.Any]] = []
        for candidate in candidates:
            candidate_rows.append({'signature': candidate['signature'], **{f'param_{key}': value for (key, value) in candidate['config'].items()}, 'mean_accuracy': candidate['mean_accuracy'], 'sd_accuracy': candidate['sd_accuracy'], 'mean_macro_f1': candidate['mean_macro_f1'], 'sd_macro_f1': candidate['sd_macro_f1'], 'sum_fit_seconds': candidate['sum_fit_seconds']})
            for row in candidate['fold_metrics']:
                fold_rows.append({'signature': candidate['signature'], **{f'param_{key}': value for (key, value) in candidate['config'].items()}, **row})
        module.pd.DataFrame(candidate_rows).to_csv(search_dir / 'all_candidates_inner_cv.csv', index=False, encoding='utf-8-sig')
        module.pd.DataFrame(fold_rows).to_csv(search_dir / 'all_fold_metrics.csv', index=False, encoding='utf-8-sig')
        selected = dict(sorted(candidates, key=module.candidate_sort_key)[0])
        module.save_json(search_dir / 'selected_on_inner_cv.json', selected)
        return selected
    module.select_knn_by_inner_cv = select_knn_by_inner_cv

    def fit_selected_and_evaluate(arrays: module.Dict[str, module.np.ndarray], selected: module.Dict[str, module.Any], split_seed: int, train_seed: int, seed_dir: module.Path, device: module.torch.device) -> module.pd.DataFrame:
        model_dir = seed_dir / 'selected_model' / module.NEW_KNN_MODEL
        model_dir.mkdir(parents=True, exist_ok=True)
        model_path = model_dir / 'model.joblib'
        metrics_path = model_dir / 'outer_metrics.json'
        estimator = module.classical.make_estimator(module.OLD_KNN_MODEL, selected['config'], train_seed, probability=True)
        start = module.time.perf_counter()
        estimator.fit(module.classical.flatten(arrays['train_x']), arrays['train_y'])
        fit_seconds = module.time.perf_counter() - start
        module.joblib.dump(estimator, model_path)
        outer_metrics: module.Dict[str, module.Any] = {}
        for (split_key, split_name) in (('val', 'validation'), ('test', 'test')):
            x = module.classical.flatten(arrays[f'{split_key}_x'])
            y = arrays[f'{split_key}_y']
            prediction = estimator.predict(x)
            probabilities = module.classical.align_probabilities(estimator, estimator.predict_proba(x))
            outer_metrics[split_name] = module.classical.calculate_metrics(y, prediction, probabilities)
            if split_key == 'test':
                predictions = module.pd.DataFrame({'sample_index': module.np.arange(len(y)), 'y_true': y, 'y_pred': prediction})
                for (class_index, label) in enumerate(module.classical.LABEL_NAMES):
                    predictions[f'p_{label}'] = probabilities[:, class_index]
                predictions.to_csv(model_dir / 'test_predictions.csv', index=False, encoding='utf-8-sig')
        module.save_json(metrics_path, {'model': module.NEW_KNN_MODEL, 'split_seed': split_seed, 'train_search_seed': train_seed, 'config': selected['config'], 'signature': selected['signature'], 'inner_cv_selection': {'mean_accuracy': selected['mean_accuracy'], 'sd_accuracy': selected['sd_accuracy'], 'mean_macro_f1': selected['mean_macro_f1'], 'sd_macro_f1': selected['sd_macro_f1']}, 'selected_model_fit_seconds': fit_seconds, 'outer_metrics': outer_metrics})
        ordinary = [item for item in module.robustness.generate_conditions(arrays, split_seed) if item[0] != 'OneSensorMissing']
        (_, learned_test) = module.soup.learned_missing_arrays(arrays, split_seed)
        learned = [('OneSensorMissing', float('nan'), feature_index + 1, feature_index, x) for (feature_index, x) in learned_test]
        rows: module.List[module.Dict[str, module.Any]] = []
        payload = {'config': selected['config']}
        for (condition, level, repetition, feature_index, x) in ordinary + learned:
            metrics = module.robustness.evaluate_locked(module.NEW_KNN_MODEL, 'sklearn', estimator, payload, x, arrays['test_y'], train_seed, device)
            row = {'split_seed': split_seed, 'train_search_seed': train_seed, 'model': module.NEW_KNN_MODEL, 'condition': condition, 'level': level, 'repetition': repetition, 'missing_feature_index': feature_index, 'imputation_method': 'training_only_ExtraTrees' if condition == 'OneSensorMissing' else 'not_applicable'}
            row.update(metrics)
            rows.append(row)
        return module.pd.DataFrame(rows)
    module.fit_selected_and_evaluate = fit_selected_and_evaluate

    def run_one_split(complete: module.Dict[str, module.Any], groups: module.np.ndarray, split_seed: int, train_seed: int, device: module.torch.device) -> None:
        seed_dir = module.OUTPUT_ROOT / f'seed_{train_seed}'
        seed_dir.mkdir(parents=True, exist_ok=True)
        result_path = seed_dir / 'nested_cv_knn_robustness_metrics.csv'
        if result_path.exists():
            module.print(f'seed {train_seed}: completed audit result found, skipping')
            return
        (arrays, _) = module.repeated.prepare_one_split(complete, groups, split_seed, train_seed, seed_dir)
        split_frame = module.pd.read_csv(seed_dir / 'split_protocol' / 'split_indices.csv')
        global_train_indices = split_frame.loc[split_frame['role'] == 'train', 'global_index'].to_numpy(dtype=module.np.int64)
        if len(global_train_indices) != len(arrays['train_y']):
            raise RuntimeError('Outer training-index count does not match prepared arrays')
        module.print('  Building five training-only grouped inner folds')
        folds = module.build_inner_folds(complete, groups, global_train_indices, split_seed, seed_dir)
        module.print('  Selecting KNN from the locked 48-configuration search space')
        selected = module.select_knn_by_inner_cv(folds, train_seed, seed_dir)
        module.print('  Selected config:', selected['config'])
        module.print('  Locked outer validation and test evaluation')
        frame = module.fit_selected_and_evaluate(arrays, selected, split_seed, train_seed, seed_dir, device)
        frame.to_csv(result_path, index=False, encoding='utf-8-sig')
    module.run_one_split = run_one_split

    def collect_new_knn_rows() -> module.pd.DataFrame:
        frames: module.List[module.pd.DataFrame] = []
        selections: module.List[module.Dict[str, module.Any]] = []
        for (split_seed, train_seed) in module.RUNS:
            seed_dir = module.OUTPUT_ROOT / f'seed_{train_seed}'
            result_path = seed_dir / 'nested_cv_knn_robustness_metrics.csv'
            selected_path = seed_dir / 'inner_cv_search' / 'selected_on_inner_cv.json'
            outer_path = seed_dir / 'selected_model' / module.NEW_KNN_MODEL / 'outer_metrics.json'
            if result_path.exists():
                frames.append(module.pd.read_csv(result_path))
            if selected_path.exists() and outer_path.exists():
                selected = module.load_json(selected_path)
                outer = module.load_json(outer_path)
                selections.append({'split_seed': split_seed, 'train_search_seed': train_seed, **{f'param_{key}': value for (key, value) in selected['config'].items()}, 'inner_cv_accuracy_mean': selected['mean_accuracy'], 'inner_cv_accuracy_sd': selected['sd_accuracy'], 'inner_cv_macro_f1_mean': selected['mean_macro_f1'], 'inner_cv_macro_f1_sd': selected['sd_macro_f1'], 'outer_validation_accuracy': outer['outer_metrics']['validation']['accuracy'], 'outer_validation_macro_f1': outer['outer_metrics']['validation']['macro_f1'], 'outer_test_accuracy': outer['outer_metrics']['test']['accuracy'], 'outer_test_macro_f1': outer['outer_metrics']['test']['macro_f1']})
        if selections:
            module.pd.DataFrame(selections).to_csv(module.OUTPUT_ROOT / 'selected_nested_cv_knn_configs.csv', index=False, encoding='utf-8-sig')
        if not frames:
            return module.pd.DataFrame()
        new_rows = module.pd.concat(frames, ignore_index=True)
        new_rows.to_csv(module.OUTPUT_ROOT / 'all_nested_cv_knn_metrics.csv', index=False, encoding='utf-8-sig')
        return new_rows
    module.collect_new_knn_rows = collect_new_knn_rows

    def exact_sign_flip_pvalue(differences: module.np.ndarray) -> float:
        differences = module.np.asarray(differences, dtype=float)
        observed = abs(float(module.np.mean(differences)))
        if observed <= 1e-15:
            return 1.0
        extreme = 0
        total = 2 ** len(differences)
        for signs in module.itertools.product((-1.0, 1.0), repeat=len(differences)):
            statistic = abs(float(module.np.mean(module.np.asarray(signs) * differences)))
            if statistic >= observed - 1e-15:
                extreme += 1
        return float(extreme / total)
    module.exact_sign_flip_pvalue = exact_sign_flip_pvalue

    def paired_result(scores: module.pd.DataFrame, metric: str, model_a: str, model_b: str) -> module.Dict[str, module.Any]:
        pivot = scores.pivot(index='split_seed', columns='model', values=metric)
        paired = pivot[[model_a, model_b]].dropna()
        a = paired[model_a].to_numpy(dtype=float)
        b = paired[model_b].to_numpy(dtype=float)
        difference = a - b
        if len(difference) < 2:
            t_p = float('nan')
        elif module.np.all(module.np.abs(difference) <= 1e-15):
            t_p = 1.0
        else:
            t_p = float(module.ttest_rel(a, b).pvalue)
        return {'metric': metric, 'model_a': model_a, 'model_b': model_b, 'n_pairs': len(difference), 'mean_difference_a_minus_b': float(module.np.mean(difference)), 'wins_a': int(module.np.sum(difference > 1e-12)), 'ties': int(module.np.sum(module.np.abs(difference) <= 1e-12)), 'wins_b': int(module.np.sum(difference < -1e-12)), 'paired_t_p_raw': t_p, 'exact_sign_flip_p_raw': module.exact_sign_flip_pvalue(difference)}
    module.paired_result = paired_result

    def write_old_vs_new_knn(scores: module.pd.DataFrame) -> None:
        old = module.pd.read_csv(module.REFERENCE_09_COMPOSITE)
        old = old[old['model'] == module.OLD_KNN_MODEL].copy()
        new = scores[scores['model'] == module.NEW_KNN_MODEL].copy()
        comparison = old.merge(new, on=['split_seed', 'train_search_seed'], suffixes=('_old_single_validation', '_new_nested_cv'))
        comparison['accuracy_change_new_minus_old'] = comparison['robust_accuracy_mean_new_nested_cv'] - comparison['robust_accuracy_mean_old_single_validation']
        comparison['macro_f1_change_new_minus_old'] = comparison['robust_macro_f1_mean_new_nested_cv'] - comparison['robust_macro_f1_mean_old_single_validation']
        comparison.to_csv(module.OUTPUT_ROOT / 'old_vs_nested_cv_knn_by_split.csv', index=False, encoding='utf-8-sig')
        if not comparison.empty:
            module.pd.DataFrame([{'n_splits': len(comparison), 'old_knn_robust_accuracy_mean': float(comparison['robust_accuracy_mean_old_single_validation'].mean()), 'nested_cv_knn_robust_accuracy_mean': float(comparison['robust_accuracy_mean_new_nested_cv'].mean()), 'accuracy_change_new_minus_old': float(comparison['accuracy_change_new_minus_old'].mean()), 'old_knn_robust_macro_f1_mean': float(comparison['robust_macro_f1_mean_old_single_validation'].mean()), 'nested_cv_knn_robust_macro_f1_mean': float(comparison['robust_macro_f1_mean_new_nested_cv'].mean()), 'macro_f1_change_new_minus_old': float(comparison['macro_f1_change_new_minus_old'].mean())}]).to_csv(module.OUTPUT_ROOT / 'old_vs_nested_cv_knn_summary.csv', index=False, encoding='utf-8-sig')
    module.write_old_vs_new_knn = write_old_vs_new_knn

    def write_decision_table(condition_summary: module.pd.DataFrame, composite_summary: module.pd.DataFrame, scores: module.pd.DataFrame) -> None:
        accuracy_ranked = composite_summary.sort_values('robust_accuracy_mean_mean', ascending=False).reset_index(drop=True)
        f1_ranked = composite_summary.sort_values('robust_macro_f1_mean_mean', ascending=False).reset_index(drop=True)
        proposed = composite_summary[composite_summary['model'] == module.PROPOSED_MODEL].iloc[0]
        knn = composite_summary[composite_summary['model'] == module.NEW_KNN_MODEL].iloc[0]
        accuracy_rank = int(accuracy_ranked.index[accuracy_ranked['model'] == module.PROPOSED_MODEL][0] + 1)
        f1_rank = int(f1_ranked.index[f1_ranked['model'] == module.PROPOSED_MODEL][0] + 1)
        paired = scores.pivot(index='split_seed', columns='model', values='robust_macro_f1_mean')[[module.PROPOSED_MODEL, module.NEW_KNN_MODEL]].dropna()
        difference = paired[module.PROPOSED_MODEL].to_numpy(dtype=float) - paired[module.NEW_KNN_MODEL].to_numpy(dtype=float)
        clean = condition_summary[condition_summary['condition'] == 'Clean']
        proposed_clean = clean[clean['model'] == module.PROPOSED_MODEL].iloc[0]
        original_clean = clean[clean['model'] == module.ORIGINAL_MODEL].iloc[0]
        clean_retained = bool(float(proposed_clean['accuracy_mean']) >= float(original_clean['accuracy_mean']) - float(module.soup.CLEAN_TOLERANCE))
        complete = bool(len(paired) == len(module.RUNS))
        proposed_above_knn = bool(float(proposed['robust_accuracy_mean_mean']) > float(knn['robust_accuracy_mean_mean']) and float(proposed['robust_macro_f1_mean_mean']) > float(knn['robust_macro_f1_mean_mean']))
        rank_passed = bool(accuracy_rank == 1 and f1_rank == 1)
        module.pd.DataFrame([{'proposed_model': module.PROPOSED_MODEL, 'knn_model': module.NEW_KNN_MODEL, 'completed_split_count': len(paired), 'all_splits_complete': complete, 'proposed_robust_accuracy_mean': float(proposed['robust_accuracy_mean_mean']), 'knn_robust_accuracy_mean': float(knn['robust_accuracy_mean_mean']), 'accuracy_gap_proposed_minus_knn': float(proposed['robust_accuracy_mean_mean'] - knn['robust_accuracy_mean_mean']), 'proposed_robust_macro_f1_mean': float(proposed['robust_macro_f1_mean_mean']), 'knn_robust_macro_f1_mean': float(knn['robust_macro_f1_mean_mean']), 'macro_f1_gap_proposed_minus_knn': float(proposed['robust_macro_f1_mean_mean'] - knn['robust_macro_f1_mean_mean']), 'wins_proposed_vs_knn_across_five_splits': int(module.np.sum(difference > 1e-12)), 'proposed_accuracy_rank_all_models': accuracy_rank, 'proposed_macro_f1_rank_all_models': f1_rank, 'clean_accuracy_retained': clean_retained, 'proposed_above_nested_cv_knn': proposed_above_knn, 'rank_gate_passed': rank_passed, 'overall_gate_passed': bool(complete and clean_retained and proposed_above_knn and rank_passed), 'selection_used_outer_validation': False, 'selection_used_outer_test': False}]).to_csv(module.OUTPUT_ROOT / 'manuscript_acceptance_gate.csv', index=False, encoding='utf-8-sig')
    module.write_decision_table = write_decision_table

    def refresh_outputs() -> None:
        new_knn = module.collect_new_knn_rows()
        if new_knn.empty or new_knn['split_seed'].nunique() < 2:
            return
        reference = module.pd.read_csv(module.REFERENCE_ALL_METRICS)
        reference = reference[reference['model'] != module.OLD_KNN_MODEL].copy()
        model_soup = module.pd.read_csv(module.REFERENCE_SOUP_METRICS)
        combined = module.pd.concat([reference, model_soup, new_knn], ignore_index=True, sort=False)
        combined.to_csv(module.OUTPUT_ROOT / 'all_metrics_with_nested_cv_knn.csv', index=False, encoding='utf-8-sig')
        per_split = module.base.build_per_split_table(combined)
        per_split.to_csv(module.OUTPUT_ROOT / 'per_split_all_models.csv', index=False, encoding='utf-8-sig')
        condition_summary = module.base.t_summary(per_split)
        condition_summary.sort_values(['condition', 'model']).to_csv(module.OUTPUT_ROOT / 'paper_table_all_conditions_student_t_ci.csv', index=False, encoding='utf-8-sig')
        condition_summary[condition_summary['condition'] != 'Clean'].sort_values(['condition', 'model']).to_csv(module.OUTPUT_ROOT / 'paper_table_perturbed_only_student_t_ci.csv', index=False, encoding='utf-8-sig')
        scores = module.base.composite_scores(per_split)
        scores.to_csv(module.OUTPUT_ROOT / 'per_split_composite.csv', index=False, encoding='utf-8-sig')
        composite_summary = module.base.summarize_composite(scores)
        composite_summary.sort_values('robust_accuracy_mean_mean', ascending=False).to_csv(module.OUTPUT_ROOT / 'paper_table_composite_student_t_ci.csv', index=False, encoding='utf-8-sig')
        paired_rows = [module.paired_result(scores, metric, module.PROPOSED_MODEL, module.NEW_KNN_MODEL) for metric in ('robust_accuracy_mean', 'robust_macro_f1_mean')]
        module.pd.DataFrame(paired_rows).to_csv(module.OUTPUT_ROOT / 'paired_tests_model_soup_vs_nested_cv_knn.csv', index=False, encoding='utf-8-sig')
        module.write_old_vs_new_knn(scores)
        module.write_decision_table(condition_summary, composite_summary, scores)
    module.refresh_outputs = refresh_outputs

    def main() -> None:
        module.validate_or_create_contract()
        complete = module.repeated.load_stored_complete_dataset()
        groups = module.repeated.exact_feature_groups(complete['x_stored'])
        device = module.torch.device('cuda' if module.torch.cuda.is_available() else 'cpu')
        module.print(f'Device: {device}')
        module.print(f'Output: {module.OUTPUT_ROOT}')
        module.print('Protocol: outer test locked; KNN selected only by five grouped folds inside the outer training partition')
        for (split_seed, train_seed) in module.RUNS:
            module.print(f'\n========== split_seed={split_seed}, train_search_seed={train_seed} ==========')
            module.run_one_split(complete, groups, split_seed, train_seed, device)
            module.refresh_outputs()
        module.refresh_outputs()
        module.print('\nNested-CV KNN audit completed.')
        module.print('Decision table:', module.OUTPUT_ROOT / 'manuscript_acceptance_gate.csv')
        module.print('Composite table:', module.OUTPUT_ROOT / 'paper_table_composite_student_t_ci.csv')
        module.print('Old-vs-new KNN summary:', module.OUTPUT_ROOT / 'old_vs_nested_cv_knn_summary.csv')
    module.main = main
    return module

def build_multiscale_cnn():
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
    import os
    module.os = os
    import random
    module.random = random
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
    import torch.nn as nn
    module.nn = nn
    import torch.nn.functional as F
    module.F = F
    from scipy.stats import ttest_rel
    module.ttest_rel = ttest_rel
    from sklearn.model_selection import StratifiedGroupKFold
    module.StratifiedGroupKFold = StratifiedGroupKFold
    module.SCRIPT_DIR = module.Path(module.__file__).resolve().parent
    module.SOUP_SCRIPT = module.SCRIPT_DIR / 'models.py'
    module.REFERENCE_09B_ROOT = module.SCRIPT_DIR / 'results_knn_nested_cv_audit' / 'formal_v1'
    module.REFERENCE_09B_RAW = module.REFERENCE_09B_ROOT / 'all_metrics_with_nested_cv_knn.csv'
    module.OUTPUT_ROOT = module.SCRIPT_DIR / 'results_residual_multiscale_four_stage_from_09B' / 'formal_v1'
    module.INNER_FOLDS = 3
    module.EQUAL_BUDGET = 8
    module.NSGA_POPULATION = 4
    module.INNER_WARMUP_EPOCHS = 30
    module.INNER_ROBUST_EPOCHS = 21
    module.FINAL_WARMUP_EPOCHS = 45
    module.FINAL_ROBUST_EPOCHS = 30
    module.VALIDATE_EVERY = 3
    module.WARMUP_PATIENCE_CHECKS = 7
    module.ROBUST_PATIENCE_CHECKS = 6
    module.TOP_ROBUST_ENDPOINTS = 3
    module.INTERPOLATION_ALPHAS = [0.5, 0.75, 1.0]
    module.CLEAN_MACRO_F1_TOLERANCE = 0.005
    module.TEMPERATURE = 2.0
    module.LABEL_SMOOTHING = 0.02
    module.LOSS_WEIGHTS = {'clean_ce': 1.25, 'robust_ce': 1.0, 'clean_kd': 0.75, 'consistency': 0.5, 'l2sp': 8.0}
    module.PERTURBATION_FRACTIONS = {'noise': 0.25, 'bias': 0.25, 'missing': 0.5}
    module.BASIC_CONFIG: module.Dict[str, module.Any] = {'width': 32, 'residual_blocks': 2, 'dense_hidden_units': 64, 'batch_size': 64, 'optimizer_type': 'adamw', 'learning_rate': 0.0008, 'weight_decay': 0.0001, 'clipnorm': 1.0, 'dropout': 0.1}
    module.SEARCH_SPACE: module.Dict[str, module.List[module.Any]] = {'width': [16, 24, 32, 48], 'residual_blocks': [1, 2], 'dense_hidden_units': [32, 64, 96], 'batch_size': [32, 64], 'optimizer_type': ['adam', 'adamw'], 'learning_rate': [0.0005, 0.0008, 0.001, 0.0012], 'weight_decay': [1e-05, 5e-05, 0.0001, 0.0002], 'clipnorm': [0.5, 1.0, 1.5], 'dropout': [0.0, 0.05, 0.1, 0.15]}
    module.PROGRESSIVE_STAGE_ORDER = ['Basic_CNN', 'Tuned_CNN', 'BO_CNN', 'NSGAII_BO_CNN']
    module.ABLATION_METHOD_ORDER = ['RandomSearch_equal_budget', 'TPE_equal_budget', 'NSGAII_equal_budget']
    module.REFERENCE_MODELS_TO_REUSE = ['Tuned_SVM', 'NestedCV_KNN', 'DNN', 'AE', 'DBN', 'GAN']
    module.PAPER_NAMES = {'Basic_CNN': 'Basic CNN', 'Tuned_CNN': 'Tuned-CNN', 'BO_CNN': 'BO-CNN', 'NSGAII_BO_CNN': 'NSGAII-BO-CNN', 'RandomSearch_equal_budget': 'Random Search', 'TPE_equal_budget': 'TPE', 'NSGAII_equal_budget': 'NSGA-II', 'NestedCV_KNN': 'KNN', 'Tuned_SVM': 'SVM', 'DNN': 'DNN', 'AE': 'AE', 'DBN': 'DBN', 'GAN': 'GAN'}
    module.soup = build_robust_helpers()
    module.base = module.soup.base
    module.four_stage = module.soup.four_stage
    module.repeated = module.soup.repeated
    module.robustness = module.soup.robustness
    module.RUNS: module.List[module.Tuple[int, int]] = list(module.soup.RUNS)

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

    def config_signature(config: module.Dict[str, module.Any]) -> str:
        text = module.json.dumps(config, sort_keys=True, separators=(',', ':'))
        return module.hashlib.sha256(text.encode('utf-8')).hexdigest()[:16]
    module.config_signature = config_signature

    def seed_everything(seed: int) -> None:
        module.os.environ['PYTHONHASHSEED'] = str(seed)
        module.random.seed(seed)
        module.np.random.seed(seed)
        module.torch.manual_seed(seed)
        if module.torch.cuda.is_available():
            module.torch.cuda.manual_seed(seed)
            module.torch.cuda.manual_seed_all(seed)
        module.torch.backends.cudnn.benchmark = False
        module.torch.backends.cudnn.deterministic = True
    module.seed_everything = seed_everything

    def stable_seed(train_seed: int, signature: str, fold: int, phase: int) -> int:
        return int(train_seed * 100000 + int(signature[:8], 16) % 70000 + fold * 1000 + phase * 100 + 13000)
    module.stable_seed = stable_seed

    def clone_state(state: module.Dict[str, module.torch.Tensor]) -> module.Dict[str, module.torch.Tensor]:
        return {key: value.detach().clone() for (key, value) in state.items()}
    module.clone_state = clone_state

    def cpu_state(state: module.Dict[str, module.torch.Tensor]) -> module.Dict[str, module.torch.Tensor]:
        return {key: value.detach().cpu().clone() for (key, value) in state.items()}
    module.cpu_state = cpu_state

    def mix_states(left: module.Dict[str, module.torch.Tensor], right: module.Dict[str, module.torch.Tensor], right_weight: float) -> module.Dict[str, module.torch.Tensor]:
        mixed: module.Dict[str, module.torch.Tensor] = {}
        for (key, left_value) in left.items():
            right_value = right[key].to(left_value.device)
            if module.torch.is_floating_point(left_value):
                mixed[key] = (1.0 - right_weight) * left_value + right_weight * right_value
            else:
                mixed[key] = right_value if right_weight >= 0.5 else left_value
        return mixed
    module.mix_states = mix_states

    def validate_or_create_contract() -> None:
        required = [module.SOUP_SCRIPT, module.REFERENCE_09B_RAW]
        missing = [str(path) for path in required if not path.exists()]
        if missing:
            raise FileNotFoundError('Missing completed prerequisite:\n' + '\n'.join(missing))
        reference = module.pd.read_csv(module.REFERENCE_09B_RAW, nrows=200)
        required_columns = {'split_seed', 'train_search_seed', 'model', 'condition', 'accuracy', 'macro_f1'}
        absent = sorted(required_columns - set(reference.columns))
        if absent:
            raise RuntimeError('09B reference table is missing columns: ' + ', '.join(absent))
        module.OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
        contract_path = module.OUTPUT_ROOT / 'experiment_contract.json'
        payload = {'experiment': '13B residual multi-scale CNN four-stage experiment', 'runs': [{'split_seed': split_seed, 'train_search_seed': train_seed} for (split_seed, train_seed) in module.RUNS], 'outer_split': 'same grouped 8:1:1 splits as 01B and 09B', 'inner_selection': 'three-fold shuffled StratifiedGroupKFold strictly inside each outer 80% training partition', 'inner_scaling': 'per-feature min-max fitted on each inner-training fold', 'inner_missing_reconstruction': 'ExtraTrees fitted on each inner-training fold only', 'outer_validation_use': 'checkpoint selection after configuration is locked by inner CV', 'outer_test_use': 'one locked evaluation per selected stage/method', 'backbone': 'residual multi-scale 1D CNN with 3/5/7 branches, BatchNorm, GELU, squeeze-excitation and adaptive average/max pooling', 'reused_reference_models': module.REFERENCE_MODELS_TO_REUSE, 'nested_cv_knn_is_locked': True, 'inner_folds': module.INNER_FOLDS, 'equal_budget_per_optimizer': module.EQUAL_BUDGET, 'tpe_startup_trials': 4, 'nsga_population': module.NSGA_POPULATION, 'common_search_space': module.SEARCH_SPACE, 'basic_config': module.BASIC_CONFIG, 'inner_epochs': [module.INNER_WARMUP_EPOCHS, module.INNER_ROBUST_EPOCHS], 'final_epochs': [module.FINAL_WARMUP_EPOCHS, module.FINAL_ROBUST_EPOCHS], 'clean_macro_f1_tolerance': module.CLEAN_MACRO_F1_TOLERANCE, 'loss_weights': module.LOSS_WEIGHTS, 'perturbation_fractions': module.PERTURBATION_FRACTIONS, 'selection_rule': 'highest mean inner-CV robust Macro-F1, then robust accuracy, clean Macro-F1, lower robust-F1 SD, then smaller parameter count', 'test_used_for_selection': False, 'result_gates_are_diagnostic_only': True, 'reference_09B_sha256': module.sha256_file(module.REFERENCE_09B_RAW), 'soup_dependency_sha256': module.sha256_file(module.SOUP_SCRIPT)}
        if contract_path.exists():
            old = module.load_json(contract_path)
            if old != payload:
                raise RuntimeError('The 13B contract changed. Use a new formal_v2 folder instead of mixing incompatible results.')
        else:
            module.save_json(contract_path, payload)
    module.validate_or_create_contract = validate_or_create_contract

    class SqueezeExcitation1D(module.nn.Module):

        def __init__(self, channels: int):
            super().__init__()
            reduced = max(4, channels // 4)
            self.fc1 = module.nn.Linear(channels, reduced)
            self.fc2 = module.nn.Linear(reduced, channels)

        def forward(self, x: module.torch.Tensor) -> module.torch.Tensor:
            scale = module.torch.mean(x, dim=2)
            scale = module.F.gelu(self.fc1(scale))
            scale = module.torch.sigmoid(self.fc2(scale)).unsqueeze(2)
            return x * scale
    module.SqueezeExcitation1D = SqueezeExcitation1D

    class MultiScaleResidualBlock(module.nn.Module):

        def __init__(self, channels: int, dropout: float):
            super().__init__()
            branch_channels = max(8, channels // 2)
            self.branch3 = module.nn.Conv1d(channels, branch_channels, kernel_size=3, padding=1, bias=False)
            self.branch5 = module.nn.Conv1d(channels, branch_channels, kernel_size=5, padding=2, bias=False)
            self.branch7 = module.nn.Conv1d(channels, branch_channels, kernel_size=7, padding=3, bias=False)
            merged_channels = branch_channels * 3
            self.merge = module.nn.Conv1d(merged_channels, channels, kernel_size=1, bias=False)
            self.norm1 = module.nn.BatchNorm1d(channels)
            self.refine = module.nn.Conv1d(channels, channels, kernel_size=3, padding=1, bias=False)
            self.norm2 = module.nn.BatchNorm1d(channels)
            self.se = module.SqueezeExcitation1D(channels)
            self.dropout = module.nn.Dropout1d(dropout) if dropout > 0 else module.nn.Identity()

        def forward(self, x: module.torch.Tensor) -> module.torch.Tensor:
            residual = x
            merged = module.torch.cat([self.branch3(x), self.branch5(x), self.branch7(x)], dim=1)
            x = module.F.gelu(self.norm1(self.merge(merged)))
            x = self.norm2(self.refine(x))
            x = self.se(x)
            x = self.dropout(x)
            return module.F.gelu(x + residual)
    module.MultiScaleResidualBlock = MultiScaleResidualBlock

    class ResidualMultiScaleCNN(module.nn.Module):

        def __init__(self, config: module.Dict[str, module.Any]):
            super().__init__()
            width = int(config['width'])
            hidden = int(config['dense_hidden_units'])
            dropout = float(config['dropout'])
            blocks = int(config['residual_blocks'])
            self.stem = module.nn.Sequential(module.nn.Conv1d(1, width, kernel_size=3, padding=1, bias=False), module.nn.BatchNorm1d(width), module.nn.GELU())
            self.blocks = module.nn.Sequential(*[module.MultiScaleResidualBlock(width, dropout) for _ in range(blocks)])
            self.head = module.nn.Sequential(module.nn.Linear(width * 2, hidden), module.nn.LayerNorm(hidden), module.nn.GELU(), module.nn.Dropout(dropout) if dropout > 0 else module.nn.Identity(), module.nn.Linear(hidden, module.four_stage.NUM_CLASSES))

        def forward(self, x: module.torch.Tensor) -> module.torch.Tensor:
            x = self.blocks(self.stem(x))
            average = module.F.adaptive_avg_pool1d(x, 1).squeeze(2)
            maximum = module.F.adaptive_max_pool1d(x, 1).squeeze(2)
            return self.head(module.torch.cat([average, maximum], dim=1))
    module.ResidualMultiScaleCNN = ResidualMultiScaleCNN

    def parameter_count(config: module.Dict[str, module.Any]) -> int:
        model = module.ResidualMultiScaleCNN(config)
        return int(sum((parameter.numel() for parameter in model.parameters())))
    module.parameter_count = parameter_count

    def scale_inner_fold(x_train_raw: module.np.ndarray, x_validation_raw: module.np.ndarray) -> module.Tuple[module.np.ndarray, module.np.ndarray]:
        feature_min = module.np.min(x_train_raw, axis=0, keepdims=True)
        feature_max = module.np.max(x_train_raw, axis=0, keepdims=True)
        feature_range = feature_max - feature_min
        safe_range = module.np.where(feature_range > 0, feature_range, 1.0)

        def transform(x: module.np.ndarray) -> module.np.ndarray:
            return module.np.asarray(2.0 * (x - feature_min) / safe_range - 1.0, dtype=module.np.float32)
        return (transform(x_train_raw), transform(x_validation_raw))
    module.scale_inner_fold = scale_inner_fold

    def build_inner_folds(complete: module.Dict[str, module.Any], groups: module.np.ndarray, seed_dir: module.Path, split_seed: int) -> module.List[module.Dict[str, module.Any]]:
        split_frame = module.pd.read_csv(seed_dir / 'split_protocol' / 'split_indices.csv')
        global_train_indices = split_frame.loc[split_frame['role'] == 'train', 'global_index'].to_numpy(dtype=module.np.int64)
        x_raw = complete['x_raw'][global_train_indices]
        y = complete['y'][global_train_indices].astype(module.np.int64)
        local_groups = groups[global_train_indices]
        splitter = module.StratifiedGroupKFold(n_splits=module.INNER_FOLDS, shuffle=True, random_state=split_seed + 13501)
        dummy = module.np.zeros((len(y), 1), dtype=module.np.float32)
        assignment = module.np.full(len(y), -1, dtype=module.np.int64)
        folds: module.List[module.Dict[str, module.Any]] = []
        for (fold_index, (train_local, validation_local)) in enumerate(splitter.split(dummy, y, local_groups), start=1):
            overlap = set(local_groups[train_local].tolist()) & set(local_groups[validation_local].tolist())
            if overlap:
                raise RuntimeError(f'Exact duplicate groups cross inner fold {fold_index}')
            assignment[validation_local] = fold_index
            (train_x, validation_x) = module.scale_inner_fold(x_raw[train_local], x_raw[validation_local])
            arrays = {'train_x': train_x, 'train_y': y[train_local], 'val_x': validation_x, 'val_y': y[validation_local], 'test_x': validation_x.copy(), 'test_y': y[validation_local].copy()}
            (learned_validation, _) = module.soup.learned_missing_arrays(arrays, split_seed * 10 + fold_index)
            conditions = module.soup.validation_conditions_with_learned_missing(arrays, split_seed * 10 + fold_index, learned_validation)
            folds.append({'fold': fold_index, 'arrays': arrays, 'conditions': conditions, 'train_global_indices': global_train_indices[train_local], 'validation_global_indices': global_train_indices[validation_local]})
        if module.np.any(assignment < 1):
            raise RuntimeError('Some outer-training samples lack an inner fold')
        module.pd.DataFrame({'global_index': global_train_indices, 'source_sample_id': complete['sample_ids'][global_train_indices], 'label_id': y, 'exact_feature_group': local_groups, 'inner_validation_fold': assignment}).to_csv(seed_dir / 'inner_cv_assignments.csv', index=False, encoding='utf-8-sig')
        return folds
    module.build_inner_folds = build_inner_folds

    def make_optimizer(model: module.nn.Module, config: module.Dict[str, module.Any], learning_rate: float) -> module.torch.optim.Optimizer:
        kwargs = {'lr': float(learning_rate), 'weight_decay': float(config['weight_decay'])}
        if config['optimizer_type'] == 'adamw':
            return module.torch.optim.AdamW(model.parameters(), **kwargs)
        return module.torch.optim.Adam(model.parameters(), **kwargs)
    module.make_optimizer = make_optimizer

    @module.torch.no_grad()
    def evaluate_array(model: module.nn.Module, x: module.np.ndarray, y: module.np.ndarray, batch_size: int, seed: int, device: module.torch.device) -> module.Dict[str, module.Any]:
        loader = module.four_stage.make_loader(x, y, batch_size, False, seed)
        return module.four_stage.predict(model, loader, device, module.nn.CrossEntropyLoss())
    module.evaluate_array = evaluate_array

    def validation_scores(model: module.nn.Module, arrays: module.Dict[str, module.np.ndarray], conditions: module.Sequence[module.Tuple[str, module.np.ndarray]], batch_size: int, seed: int, device: module.torch.device) -> module.Dict[str, float]:
        condition_f1: module.Dict[str, float] = {}
        condition_accuracy: module.Dict[str, float] = {}
        for (condition_name, x) in conditions:
            result = module.evaluate_array(model, x, arrays['val_y'], batch_size, seed, device)
            condition_f1[condition_name] = float(result['macro_f1'])
            condition_accuracy[condition_name] = float(result['accuracy'])
        missing_f1 = float(module.np.mean([value for (name, value) in condition_f1.items() if name.startswith('OneSensorMissing_')]))
        missing_accuracy = float(module.np.mean([value for (name, value) in condition_accuracy.items() if name.startswith('OneSensorMissing_')]))
        robust_names = ['GaussianNoise_1pct', 'GaussianNoise_3pct', 'GaussianNoise_5pct', 'SensorBias_1pct', 'SensorBias_3pct', 'SensorBias_5pct']
        robust_f1 = [condition_f1[name] for name in robust_names] + [missing_f1]
        robust_accuracy = [condition_accuracy[name] for name in robust_names] + [missing_accuracy]
        return {'clean_macro_f1': condition_f1['Clean'], 'clean_accuracy': condition_accuracy['Clean'], 'robust_macro_f1': float(module.np.mean(robust_f1)), 'robust_accuracy': float(module.np.mean(robust_accuracy)), 'missing_macro_f1': missing_f1, 'missing_accuracy': missing_accuracy}
    module.validation_scores = validation_scores

    def make_augmented_versions(x: module.torch.Tensor, feature_mean: module.torch.Tensor, feature_std: module.torch.Tensor) -> module.Tuple[module.torch.Tensor, module.torch.Tensor, module.torch.Tensor]:
        batch_size = len(x)
        device = x.device
        noise_level = module.torch.empty((batch_size, 1, 1), device=device).uniform_(0.01, 0.05)
        noisy = x + module.torch.randn_like(x) * feature_std * noise_level
        bias_level = module.torch.empty((), device=device).uniform_(0.01, 0.05)
        signs = module.torch.where(module.torch.rand((1, 1, x.shape[2]), device=device) < 0.5, -module.torch.ones((1, 1, x.shape[2]), device=device), module.torch.ones((1, 1, x.shape[2]), device=device))
        biased = x + bias_level * feature_std * signs
        missing = x.clone()
        missing_index = module.torch.randint(0, x.shape[2], (batch_size,), device=device)
        row_index = module.torch.arange(batch_size, device=device)
        missing[row_index, 0, missing_index] = feature_mean[0, 0, missing_index]
        return (noisy, biased, missing)
    module.make_augmented_versions = make_augmented_versions

    def kl_divergence(student_logits: module.torch.Tensor, target_logits: module.torch.Tensor) -> module.torch.Tensor:
        return module.F.kl_div(module.F.log_softmax(student_logits / module.TEMPERATURE, dim=1), module.F.softmax(target_logits / module.TEMPERATURE, dim=1), reduction='batchmean') * module.TEMPERATURE ** 2
    module.kl_divergence = kl_divergence

    def parameter_drift(model: module.nn.Module, reference: module.Dict[str, module.torch.Tensor]) -> module.torch.Tensor:
        total = module.torch.zeros((), device=next(model.parameters()).device)
        count = 0
        for (name, parameter) in model.named_parameters():
            total = total + module.torch.sum((parameter - reference[name]) ** 2)
            count += parameter.numel()
        return total / max(count, 1)
    module.parameter_drift = parameter_drift

    def endpoint_key(endpoint: module.Dict[str, module.Any]) -> module.Tuple[float, float, float, int]:
        scores = endpoint['scores']
        return (-float(scores['robust_macro_f1']), -float(scores['robust_accuracy']), -float(scores['clean_macro_f1']), int(endpoint.get('epoch', 0)))
    module.endpoint_key = endpoint_key

    def train_model(config: module.Dict[str, module.Any], arrays: module.Dict[str, module.np.ndarray], conditions: module.Sequence[module.Tuple[str, module.np.ndarray]], split_seed: int, train_seed: int, fold_index: int, device: module.torch.device, output_dir: module.Path, warmup_epochs: int, robust_epochs: int) -> module.Dict[str, module.Any]:
        result_path = output_dir / 'result.json'
        checkpoint_path = output_dir / 'best_model.pt'
        history_path = output_dir / 'history.csv'
        interpolation_path = output_dir / 'validation_interpolation.csv'
        if result_path.exists() and checkpoint_path.exists() and history_path.exists() and interpolation_path.exists():
            return module.load_json(result_path)
        output_dir.mkdir(parents=True, exist_ok=True)
        signature = module.config_signature(config)
        run_seed = module.stable_seed(train_seed, signature, fold_index, 1)
        module.seed_everything(run_seed)
        start = module.time.perf_counter()
        batch_size = int(config['batch_size'])
        learning_rate = float(config['learning_rate'])
        clipnorm = float(config['clipnorm'])
        criterion = module.nn.CrossEntropyLoss(label_smoothing=module.LABEL_SMOOTHING)
        model = module.ResidualMultiScaleCNN(config).to(device)
        history_rows: module.List[module.Dict[str, module.Any]] = []
        loader = module.four_stage.make_loader(arrays['train_x'], arrays['train_y'], batch_size, True, run_seed)
        optimizer = module.make_optimizer(model, config, learning_rate)
        scheduler = module.torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=warmup_epochs, eta_min=learning_rate * 0.05)
        best_clean_state: module.Dict[str, module.torch.Tensor] | None = None
        best_clean_scores: module.Dict[str, float] | None = None
        checks_without_improvement = 0
        for epoch in range(1, warmup_epochs + 1):
            model.train()
            loss_sum = 0.0
            example_count = 0
            for (x_batch, y_batch) in loader:
                x_batch = x_batch.to(device, non_blocking=True)
                y_batch = y_batch.to(device, non_blocking=True)
                optimizer.zero_grad(set_to_none=True)
                logits = model(x_batch)
                loss = criterion(logits, y_batch)
                loss.backward()
                module.torch.nn.utils.clip_grad_norm_(model.parameters(), clipnorm)
                optimizer.step()
                loss_sum += float(loss.item()) * len(y_batch)
                example_count += len(y_batch)
            scheduler.step()
            if epoch % module.VALIDATE_EVERY != 0 and epoch != warmup_epochs:
                continue
            clean = module.evaluate_array(model, arrays['val_x'], arrays['val_y'], batch_size, run_seed, device)
            scores = {'clean_accuracy': float(clean['accuracy']), 'clean_macro_f1': float(clean['macro_f1'])}
            improved = best_clean_scores is None or scores['clean_macro_f1'] > best_clean_scores['clean_macro_f1'] + 1e-12 or (abs(scores['clean_macro_f1'] - best_clean_scores['clean_macro_f1']) <= 1e-12 and scores['clean_accuracy'] > best_clean_scores['clean_accuracy'] + 1e-12)
            if improved:
                best_clean_state = module.clone_state(model.state_dict())
                best_clean_scores = dict(scores)
                checks_without_improvement = 0
            else:
                checks_without_improvement += 1
            history_rows.append({'phase': 'clean_warmup', 'epoch': epoch, 'learning_rate': float(optimizer.param_groups[0]['lr']), 'train_loss': loss_sum / max(example_count, 1), 'validation_clean_accuracy': scores['clean_accuracy'], 'validation_clean_macro_f1': scores['clean_macro_f1'], 'validation_robust_accuracy': module.np.nan, 'validation_robust_macro_f1': module.np.nan})
            if checks_without_improvement >= module.WARMUP_PATIENCE_CHECKS:
                break
        if best_clean_state is None:
            raise RuntimeError(f'No clean checkpoint for {signature}, fold {fold_index}')
        teacher = module.ResidualMultiScaleCNN(config).to(device)
        teacher.load_state_dict(best_clean_state)
        teacher.eval()
        for parameter in teacher.parameters():
            parameter.requires_grad_(False)
        model.load_state_dict(best_clean_state)
        original_parameters = {name: parameter.detach().clone() for (name, parameter) in model.named_parameters()}
        initial_scores = module.validation_scores(model, arrays, conditions, batch_size, run_seed, device)
        clean_floor = float(initial_scores['clean_macro_f1']) - module.CLEAN_MACRO_F1_TOLERANCE
        train_flat = arrays['train_x'].reshape(len(arrays['train_x']), -1)
        feature_mean_np = module.np.mean(train_flat, axis=0).astype(module.np.float32)
        feature_std_np = module.np.std(train_flat, axis=0, ddof=1).astype(module.np.float32)
        feature_std_np = module.np.where(feature_std_np > 0, feature_std_np, 1.0)
        feature_mean = module.torch.from_numpy(feature_mean_np).view(1, 1, -1).to(device)
        feature_std = module.torch.from_numpy(feature_std_np).view(1, 1, -1).to(device)
        robust_loader = module.four_stage.make_loader(arrays['train_x'], arrays['train_y'], batch_size, True, run_seed + 1)
        robust_lr = learning_rate * 0.2
        optimizer = module.make_optimizer(model, config, robust_lr)
        scheduler = module.torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=robust_epochs, eta_min=robust_lr * 0.05)
        top_endpoints: module.List[module.Dict[str, module.Any]] = []
        checks_without_improvement = 0
        best_eligible_f1 = float(initial_scores['robust_macro_f1'])
        for epoch in range(1, robust_epochs + 1):
            model.train()
            loss_sum = 0.0
            example_count = 0
            for (x_batch, y_batch) in robust_loader:
                x_batch = x_batch.to(device, non_blocking=True)
                y_batch = y_batch.to(device, non_blocking=True)
                (noisy, biased, missing) = module.make_augmented_versions(x_batch, feature_mean, feature_std)
                optimizer.zero_grad(set_to_none=True)
                with module.torch.no_grad():
                    teacher_clean = teacher(x_batch)
                logits = model(module.torch.cat([x_batch, noisy, biased, missing], dim=0))
                (clean_logits, noise_logits, bias_logits, missing_logits) = module.torch.chunk(logits, 4, dim=0)
                clean_ce = criterion(clean_logits, y_batch)
                noise_ce = criterion(noise_logits, y_batch)
                bias_ce = criterion(bias_logits, y_batch)
                missing_ce = criterion(missing_logits, y_batch)
                robust_ce = module.PERTURBATION_FRACTIONS['noise'] * noise_ce + module.PERTURBATION_FRACTIONS['bias'] * bias_ce + module.PERTURBATION_FRACTIONS['missing'] * missing_ce
                clean_kd = module.kl_divergence(clean_logits, teacher_clean)
                clean_reference = clean_logits.detach()
                consistency = module.PERTURBATION_FRACTIONS['noise'] * module.kl_divergence(noise_logits, clean_reference) + module.PERTURBATION_FRACTIONS['bias'] * module.kl_divergence(bias_logits, clean_reference) + module.PERTURBATION_FRACTIONS['missing'] * module.kl_divergence(missing_logits, clean_reference)
                drift = module.parameter_drift(model, original_parameters)
                loss = module.LOSS_WEIGHTS['clean_ce'] * clean_ce + module.LOSS_WEIGHTS['robust_ce'] * robust_ce + module.LOSS_WEIGHTS['clean_kd'] * clean_kd + module.LOSS_WEIGHTS['consistency'] * consistency + module.LOSS_WEIGHTS['l2sp'] * drift
                loss.backward()
                module.torch.nn.utils.clip_grad_norm_(model.parameters(), clipnorm)
                optimizer.step()
                loss_sum += float(loss.item()) * len(y_batch)
                example_count += len(y_batch)
            scheduler.step()
            if epoch % module.VALIDATE_EVERY != 0 and epoch != robust_epochs:
                continue
            scores = module.validation_scores(model, arrays, conditions, batch_size, run_seed, device)
            top_endpoints.append({'epoch': epoch, 'scores': dict(scores), 'state_dict': module.clone_state(model.state_dict())})
            top_endpoints = sorted(top_endpoints, key=module.endpoint_key)[:module.TOP_ROBUST_ENDPOINTS]
            eligible_improvement = scores['clean_macro_f1'] >= clean_floor - 1e-12 and scores['robust_macro_f1'] > best_eligible_f1 + 1e-12
            if eligible_improvement:
                best_eligible_f1 = float(scores['robust_macro_f1'])
                checks_without_improvement = 0
            else:
                checks_without_improvement += 1
            history_rows.append({'phase': 'robust_distillation', 'epoch': epoch, 'learning_rate': float(optimizer.param_groups[0]['lr']), 'train_loss': loss_sum / max(example_count, 1), 'validation_clean_accuracy': scores['clean_accuracy'], 'validation_clean_macro_f1': scores['clean_macro_f1'], 'validation_robust_accuracy': scores['robust_accuracy'], 'validation_robust_macro_f1': scores['robust_macro_f1']})
            if checks_without_improvement >= module.ROBUST_PATIENCE_CHECKS:
                break
        candidates: module.List[module.Dict[str, module.Any]] = [{'source': 'clean_teacher', 'epoch': 0, 'alpha': 0.0, 'state_dict': module.clone_state(best_clean_state), 'scores': dict(initial_scores)}]
        for endpoint in top_endpoints:
            for alpha in module.INTERPOLATION_ALPHAS:
                state = module.mix_states(best_clean_state, endpoint['state_dict'], alpha)
                model.load_state_dict(state)
                scores = module.validation_scores(model, arrays, conditions, batch_size, run_seed, device)
                candidates.append({'source': 'robust_endpoint', 'epoch': int(endpoint['epoch']), 'alpha': float(alpha), 'state_dict': state, 'scores': dict(scores)})
        interpolation_rows: module.List[module.Dict[str, module.Any]] = []
        for candidate in candidates:
            eligible = bool(candidate['scores']['clean_macro_f1'] >= clean_floor - 1e-12)
            candidate['eligible'] = eligible
            interpolation_rows.append({'source': candidate['source'], 'epoch': candidate['epoch'], 'alpha': candidate['alpha'], 'eligible': eligible, 'clean_floor': clean_floor, **candidate['scores']})
        eligible_candidates = [item for item in candidates if item['eligible']]
        if not eligible_candidates:
            eligible_candidates = [candidates[0]]
        eligible_candidates.sort(key=lambda item: (-float(item['scores']['robust_macro_f1']), -float(item['scores']['robust_accuracy']), -float(item['scores']['clean_macro_f1']), int(item['epoch'])))
        selected = eligible_candidates[0]
        elapsed = module.time.perf_counter() - start
        module.torch.save({'state_dict': module.cpu_state(selected['state_dict']), 'config': config, 'signature': signature, 'split_seed': split_seed, 'train_search_seed': train_seed, 'fold_index': fold_index, 'selected_source': selected['source'], 'selected_epoch': selected['epoch'], 'selected_alpha': selected['alpha']}, checkpoint_path)
        module.pd.DataFrame(history_rows).to_csv(history_path, index=False, encoding='utf-8-sig')
        module.pd.DataFrame(interpolation_rows).to_csv(interpolation_path, index=False, encoding='utf-8-sig')
        scores = selected['scores']
        result = {'signature': signature, 'config': config, 'split_seed': split_seed, 'train_search_seed': train_seed, 'fold_index': fold_index, 'parameter_count': module.parameter_count(config), 'val_clean_accuracy': float(scores['clean_accuracy']), 'val_clean_macro_f1': float(scores['clean_macro_f1']), 'val_robust_accuracy': float(scores['robust_accuracy']), 'val_robust_macro_f1': float(scores['robust_macro_f1']), 'val_missing_accuracy': float(scores['missing_accuracy']), 'val_missing_macro_f1': float(scores['missing_macro_f1']), 'clean_floor': float(clean_floor), 'selected_source': selected['source'], 'selected_epoch': int(selected['epoch']), 'selected_alpha': float(selected['alpha']), 'training_seconds': float(elapsed), 'checkpoint_path': str(checkpoint_path), 'test_used_for_selection': False}
        module.save_json(result_path, result)
        del model, teacher
        if module.torch.cuda.is_available():
            module.torch.cuda.empty_cache()
        return result
    module.train_model = train_model

    def cv_score_key(candidate: module.Dict[str, module.Any]) -> module.Tuple[float, float, float, float, int, str]:
        return (-float(candidate['cv_robust_macro_f1_mean']), -float(candidate['cv_robust_accuracy_mean']), -float(candidate['cv_clean_macro_f1_mean']), float(candidate['cv_robust_macro_f1_sd']), int(candidate['parameter_count']), str(candidate['signature']))
    module.cv_score_key = cv_score_key

    def select_best(candidates: module.Sequence[module.Dict[str, module.Any]]) -> module.Dict[str, module.Any]:
        if not candidates:
            raise RuntimeError('No candidate is available for selection')
        unique: module.Dict[str, module.Dict[str, module.Any]] = {}
        for candidate in candidates:
            signature = str(candidate['signature'])
            if signature not in unique or module.cv_score_key(candidate) < module.cv_score_key(unique[signature]):
                unique[signature] = dict(candidate)
        return dict(sorted(unique.values(), key=module.cv_score_key)[0])
    module.select_best = select_best

    def dominates(left: module.Dict[str, module.Any], right: module.Dict[str, module.Any]) -> bool:
        left_values = (float(left['cv_robust_macro_f1_mean']), float(left['cv_clean_macro_f1_mean']), -float(left['parameter_count']))
        right_values = (float(right['cv_robust_macro_f1_mean']), float(right['cv_clean_macro_f1_mean']), -float(right['parameter_count']))
        not_worse = all((a >= b - 1e-12 for (a, b) in zip(left_values, right_values)))
        better = any((a > b + 1e-12 for (a, b) in zip(left_values, right_values)))
        return bool(not_worse and better)
    module.dominates = dominates

    def pareto_front(candidates: module.Sequence[module.Dict[str, module.Any]]) -> module.List[module.Dict[str, module.Any]]:
        unique = {str(candidate['signature']): dict(candidate) for candidate in candidates}
        values = list(unique.values())
        return [candidate for candidate in values if not any((module.dominates(other, candidate) for other in values if other['signature'] != candidate['signature']))]
    module.pareto_front = pareto_front

    def evaluate_config_cv(config: module.Dict[str, module.Any], folds: module.Sequence[module.Dict[str, module.Any]], split_seed: int, train_seed: int, device: module.torch.device, cache_root: module.Path) -> module.Dict[str, module.Any]:
        signature = module.config_signature(config)
        candidate_dir = cache_root / signature
        result_path = candidate_dir / 'cv_result.json'
        if result_path.exists():
            return module.load_json(result_path)
        fold_results: module.List[module.Dict[str, module.Any]] = []
        for fold in folds:
            fold_index = int(fold['fold'])
            module.print(f'      config {signature}, inner fold {fold_index}/{module.INNER_FOLDS}')
            result = module.train_model(config, fold['arrays'], fold['conditions'], split_seed, train_seed, fold_index, device, candidate_dir / f'fold_{fold_index}', module.INNER_WARMUP_EPOCHS, module.INNER_ROBUST_EPOCHS)
            fold_results.append(result)

        def values(name: str) -> module.np.ndarray:
            return module.np.asarray([row[name] for row in fold_results], dtype=float)
        payload = {'signature': signature, 'config': config, 'split_seed': split_seed, 'train_search_seed': train_seed, 'n_inner_folds': len(fold_results), 'parameter_count': module.parameter_count(config), 'cv_clean_accuracy_mean': float(module.np.mean(values('val_clean_accuracy'))), 'cv_clean_accuracy_sd': float(module.np.std(values('val_clean_accuracy'), ddof=1)), 'cv_clean_macro_f1_mean': float(module.np.mean(values('val_clean_macro_f1'))), 'cv_clean_macro_f1_sd': float(module.np.std(values('val_clean_macro_f1'), ddof=1)), 'cv_robust_accuracy_mean': float(module.np.mean(values('val_robust_accuracy'))), 'cv_robust_accuracy_sd': float(module.np.std(values('val_robust_accuracy'), ddof=1)), 'cv_robust_macro_f1_mean': float(module.np.mean(values('val_robust_macro_f1'))), 'cv_robust_macro_f1_sd': float(module.np.std(values('val_robust_macro_f1'), ddof=1)), 'cv_missing_accuracy_mean': float(module.np.mean(values('val_missing_accuracy'))), 'cv_missing_macro_f1_mean': float(module.np.mean(values('val_missing_macro_f1'))), 'sum_training_seconds': float(sum((row['training_seconds'] for row in fold_results))), 'fold_results': fold_results, 'outer_validation_used_for_configuration_selection': False, 'outer_test_used_for_selection': False}
        module.save_json(result_path, payload)
        return payload
    module.evaluate_config_cv = evaluate_config_cv

    def random_config(rng: module.random.Random) -> module.Dict[str, module.Any]:
        return {key: rng.choice(values) for (key, values) in module.SEARCH_SPACE.items()}
    module.random_config = random_config

    def suggest_config(trial: module.optuna.Trial) -> module.Dict[str, module.Any]:
        return {key: trial.suggest_categorical(key, values) for (key, values) in module.SEARCH_SPACE.items()}
    module.suggest_config = suggest_config

    def export_candidates(candidates: module.Sequence[module.Dict[str, module.Any]], path: module.Path, origin: str) -> None:
        rows: module.List[module.Dict[str, module.Any]] = []
        for candidate in candidates:
            row = {'origin': origin, 'signature': candidate['signature'], 'n_inner_folds': candidate['n_inner_folds'], 'parameter_count': candidate['parameter_count'], 'cv_clean_accuracy_mean': candidate['cv_clean_accuracy_mean'], 'cv_clean_accuracy_sd': candidate['cv_clean_accuracy_sd'], 'cv_clean_macro_f1_mean': candidate['cv_clean_macro_f1_mean'], 'cv_clean_macro_f1_sd': candidate['cv_clean_macro_f1_sd'], 'cv_robust_accuracy_mean': candidate['cv_robust_accuracy_mean'], 'cv_robust_accuracy_sd': candidate['cv_robust_accuracy_sd'], 'cv_robust_macro_f1_mean': candidate['cv_robust_macro_f1_mean'], 'cv_robust_macro_f1_sd': candidate['cv_robust_macro_f1_sd'], 'cv_missing_accuracy_mean': candidate['cv_missing_accuracy_mean'], 'sum_training_seconds': candidate['sum_training_seconds']}
            row.update({f'param_{key}': value for (key, value) in candidate['config'].items()})
            rows.append(row)
        module.pd.DataFrame(rows).to_csv(path, index=False, encoding='utf-8-sig')
    module.export_candidates = export_candidates

    def run_random_search(folds: module.Sequence[module.Dict[str, module.Any]], split_seed: int, train_seed: int, device: module.torch.device, seed_dir: module.Path, cache_root: module.Path) -> module.List[module.Dict[str, module.Any]]:
        rng = module.random.Random(train_seed + 13601)
        configs: module.List[module.Dict[str, module.Any]] = []
        signatures = set()
        basic_signature = module.config_signature(module.BASIC_CONFIG)
        while len(configs) < module.EQUAL_BUDGET:
            config = module.random_config(rng)
            signature = module.config_signature(config)
            if signature in signatures or signature == basic_signature:
                continue
            signatures.add(signature)
            configs.append(config)
        candidates: module.List[module.Dict[str, module.Any]] = []
        for (index, config) in enumerate(configs, start=1):
            candidate = module.evaluate_config_cv(config, folds, split_seed, train_seed, device, cache_root)
            candidates.append(candidate)
            module.print(f"    Random {index:02d}/{module.EQUAL_BUDGET}: CV robust F1={candidate['cv_robust_macro_f1_mean']:.6f}")
        module.export_candidates(candidates, seed_dir / 'random_cv_candidates.csv', 'Random')
        return candidates
    module.run_random_search = run_random_search

    def study_storage(path: module.Path) -> str:
        return 'sqlite:///' + path.resolve().as_posix()
    module.study_storage = study_storage

    def run_tpe_search(folds: module.Sequence[module.Dict[str, module.Any]], split_seed: int, train_seed: int, device: module.torch.device, seed_dir: module.Path, cache_root: module.Path) -> module.List[module.Dict[str, module.Any]]:
        study = module.optuna.create_study(study_name=f'formal13b_tpe_seed_{train_seed}', direction='maximize', sampler=module.optuna.samplers.TPESampler(seed=train_seed + 13701, n_startup_trials=4, multivariate=True), storage=module.study_storage(seed_dir / 'tpe_inner_cv.sqlite3'), load_if_exists=True)

        def objective(trial: module.optuna.Trial) -> float:
            candidate = module.evaluate_config_cv(module.suggest_config(trial), folds, split_seed, train_seed, device, cache_root)
            trial.set_user_attr('signature', candidate['signature'])
            trial.set_user_attr('cv_clean_macro_f1_mean', candidate['cv_clean_macro_f1_mean'])
            trial.set_user_attr('cv_robust_accuracy_mean', candidate['cv_robust_accuracy_mean'])
            trial.set_user_attr('parameter_count', candidate['parameter_count'])
            return float(candidate['cv_robust_macro_f1_mean'])
        completed = len([trial for trial in study.trials if trial.state == module.optuna.trial.TrialState.COMPLETE])
        if completed < module.EQUAL_BUDGET:
            study.optimize(objective, n_trials=module.EQUAL_BUDGET - completed, gc_after_trial=True)
        candidates: module.List[module.Dict[str, module.Any]] = []
        seen = set()
        for trial in study.trials:
            if trial.state != module.optuna.trial.TrialState.COMPLETE:
                continue
            config = {key: trial.params[key] for key in module.SEARCH_SPACE}
            signature = module.config_signature(config)
            if signature in seen:
                continue
            seen.add(signature)
            candidates.append(module.evaluate_config_cv(config, folds, split_seed, train_seed, device, cache_root))
        module.export_candidates(candidates, seed_dir / 'tpe_cv_candidates.csv', 'TPE')
        return candidates
    module.run_tpe_search = run_tpe_search

    def run_nsga_search(folds: module.Sequence[module.Dict[str, module.Any]], split_seed: int, train_seed: int, device: module.torch.device, seed_dir: module.Path, cache_root: module.Path) -> module.List[module.Dict[str, module.Any]]:
        study = module.optuna.create_study(study_name=f'formal13b_nsga_seed_{train_seed}', directions=['maximize', 'maximize', 'minimize'], sampler=module.optuna.samplers.NSGAIISampler(seed=train_seed + 13801, population_size=module.NSGA_POPULATION), storage=module.study_storage(seed_dir / 'nsga_inner_cv.sqlite3'), load_if_exists=True)

        def objective(trial: module.optuna.Trial) -> module.Tuple[float, float, float]:
            candidate = module.evaluate_config_cv(module.suggest_config(trial), folds, split_seed, train_seed, device, cache_root)
            trial.set_user_attr('signature', candidate['signature'])
            trial.set_user_attr('cv_robust_accuracy_mean', candidate['cv_robust_accuracy_mean'])
            return (float(candidate['cv_robust_macro_f1_mean']), float(candidate['cv_clean_macro_f1_mean']), float(candidate['parameter_count']))
        completed = len([trial for trial in study.trials if trial.state == module.optuna.trial.TrialState.COMPLETE])
        if completed < module.EQUAL_BUDGET:
            study.optimize(objective, n_trials=module.EQUAL_BUDGET - completed, gc_after_trial=True)
        candidates: module.List[module.Dict[str, module.Any]] = []
        seen = set()
        for trial in study.trials:
            if trial.state != module.optuna.trial.TrialState.COMPLETE:
                continue
            config = {key: trial.params[key] for key in module.SEARCH_SPACE}
            signature = module.config_signature(config)
            if signature in seen:
                continue
            seen.add(signature)
            candidates.append(module.evaluate_config_cv(config, folds, split_seed, train_seed, device, cache_root))
        module.export_candidates(candidates, seed_dir / 'nsga_cv_candidates.csv', 'NSGA-II')
        return candidates
    module.run_nsga_search = run_nsga_search

    def train_final_configuration(candidate: module.Dict[str, module.Any], arrays: module.Dict[str, module.np.ndarray], outer_conditions: module.Sequence[module.Tuple[str, module.np.ndarray]], split_seed: int, train_seed: int, device: module.torch.device, final_cache: module.Path) -> module.Dict[str, module.Any]:
        signature = str(candidate['signature'])
        trained = module.train_model(candidate['config'], arrays, outer_conditions, split_seed, train_seed, 0, device, final_cache / signature, module.FINAL_WARMUP_EPOCHS, module.FINAL_ROBUST_EPOCHS)
        result = dict(candidate)
        result['outer_validation'] = {'clean_accuracy': trained['val_clean_accuracy'], 'clean_macro_f1': trained['val_clean_macro_f1'], 'robust_accuracy': trained['val_robust_accuracy'], 'robust_macro_f1': trained['val_robust_macro_f1'], 'missing_accuracy': trained['val_missing_accuracy'], 'missing_macro_f1': trained['val_missing_macro_f1']}
        result['checkpoint_path'] = trained['checkpoint_path']
        result['final_training_seconds'] = trained['training_seconds']
        result['selected_epoch'] = trained['selected_epoch']
        result['selected_alpha'] = trained['selected_alpha']
        return result
    module.train_final_configuration = train_final_configuration

    def load_final_model(candidate: module.Dict[str, module.Any], device: module.torch.device) -> module.nn.Module:
        checkpoint = module.torch.load(candidate['checkpoint_path'], map_location=device, weights_only=True)
        model = module.ResidualMultiScaleCNN(candidate['config']).to(device)
        model.load_state_dict(checkpoint['state_dict'])
        model.eval()
        return model
    module.load_final_model = load_final_model

    def evaluate_locked_candidate(model_label: str, candidate: module.Dict[str, module.Any], arrays: module.Dict[str, module.np.ndarray], learned_test: module.Sequence[module.Tuple[int, module.np.ndarray]], split_seed: int, train_seed: int, device: module.torch.device) -> module.pd.DataFrame:
        model = module.load_final_model(candidate, device)
        ordinary = [item for item in module.robustness.generate_conditions(arrays, split_seed) if item[0] != 'OneSensorMissing']
        learned = [('OneSensorMissing', float('nan'), feature_index + 1, feature_index, x) for (feature_index, x) in learned_test]
        rows: module.List[module.Dict[str, module.Any]] = []
        for (condition, level, repetition, feature_index, x) in ordinary + learned:
            result = module.evaluate_array(model, x, arrays['test_y'], int(candidate['config']['batch_size']), train_seed, device)
            metrics = {'loss': float(result['loss']), **module.four_stage.full_metrics(result['y_true'], result['y_pred'], result['probabilities'])}
            rows.append({'split_seed': split_seed, 'train_search_seed': train_seed, 'model': model_label, 'condition': condition, 'level': level, 'repetition': repetition, 'missing_feature_index': feature_index, 'imputation_method': 'training_only_ExtraTrees' if condition == 'OneSensorMissing' else 'not_applicable', **metrics})
        del model
        if module.torch.cuda.is_available():
            module.torch.cuda.empty_cache()
        return module.pd.DataFrame(rows)
    module.evaluate_locked_candidate = evaluate_locked_candidate

    def run_one_split(complete: module.Dict[str, module.Any], groups: module.np.ndarray, split_seed: int, train_seed: int, device: module.torch.device) -> None:
        seed_dir = module.OUTPUT_ROOT / f'seed_{train_seed}'
        seed_dir.mkdir(parents=True, exist_ok=True)
        main_result_path = seed_dir / 'main_stage_test_metrics.csv'
        ablation_result_path = seed_dir / 'equal_budget_ablation_test_metrics.csv'
        if main_result_path.exists() and ablation_result_path.exists():
            module.print(f'seed {train_seed}: complete result found, skipping')
            return
        (arrays, _) = module.repeated.prepare_one_split(complete, groups, split_seed, train_seed, seed_dir)
        module.print('  Building three training-only grouped inner folds')
        folds = module.build_inner_folds(complete, groups, seed_dir, split_seed)
        candidate_cache = seed_dir / 'candidate_inner_cv_cache'
        module.print('  [1/4] Inner-CV evaluation of fixed Basic CNN')
        basic = module.evaluate_config_cv(module.BASIC_CONFIG, folds, split_seed, train_seed, device, candidate_cache)
        module.print(f'  [2/4] Random search: {module.EQUAL_BUDGET} configurations x {module.INNER_FOLDS} folds')
        random_candidates = module.run_random_search(folds, split_seed, train_seed, device, seed_dir, candidate_cache)
        module.print(f'  [3/4] TPE: {module.EQUAL_BUDGET} configurations x {module.INNER_FOLDS} folds')
        tpe_candidates = module.run_tpe_search(folds, split_seed, train_seed, device, seed_dir, candidate_cache)
        module.print(f'  [4/4] NSGA-II: {module.EQUAL_BUDGET} configurations x {module.INNER_FOLDS} folds')
        nsga_candidates = module.run_nsga_search(folds, split_seed, train_seed, device, seed_dir, candidate_cache)
        if not tpe_candidates or not nsga_candidates:
            raise RuntimeError('TPE or NSGA-II produced no completed candidate')
        tuned = module.select_best([basic] + random_candidates)
        bo = module.select_best([tuned] + tpe_candidates)
        final = module.select_best(module.pareto_front([bo] + nsga_candidates))
        progressive_cv = {'Basic_CNN': basic, 'Tuned_CNN': tuned, 'BO_CNN': bo, 'NSGAII_BO_CNN': final}
        ablation_cv = {'RandomSearch_equal_budget': module.select_best(random_candidates), 'TPE_equal_budget': module.select_best(tpe_candidates), 'NSGAII_equal_budget': module.select_best(module.pareto_front(nsga_candidates))}
        module.print('  Fitting outer-training reconstruction and locking configurations')
        (learned_validation, learned_test) = module.soup.learned_missing_arrays(arrays, split_seed)
        outer_conditions = module.soup.validation_conditions_with_learned_missing(arrays, split_seed, learned_validation)
        final_cache = seed_dir / 'final_full_outer_train_cache'
        final_by_signature: module.Dict[str, module.Dict[str, module.Any]] = {}

        def get_final(candidate: module.Dict[str, module.Any]) -> module.Dict[str, module.Any]:
            signature = str(candidate['signature'])
            if signature not in final_by_signature:
                final_by_signature[signature] = module.train_final_configuration(candidate, arrays, outer_conditions, split_seed, train_seed, device, final_cache)
            return final_by_signature[signature]
        progressive = {name: get_final(candidate) for (name, candidate) in progressive_cv.items()}
        ablation = {name: get_final(candidate) for (name, candidate) in ablation_cv.items()}
        selection_rows: module.List[module.Dict[str, module.Any]] = []
        selected_dir = seed_dir / 'selected_models'
        selected_dir.mkdir(parents=True, exist_ok=True)
        for (selection_type, mapping) in (('progressive_stage', progressive), ('equal_budget_ablation', ablation)):
            for (name, candidate) in mapping.items():
                payload = {'selection_type': selection_type, 'model': name, 'paper_name': module.PAPER_NAMES[name], 'signature': candidate['signature'], 'config': candidate['config'], 'parameter_count': candidate['parameter_count'], 'inner_cv': {'clean_accuracy_mean': candidate['cv_clean_accuracy_mean'], 'clean_macro_f1_mean': candidate['cv_clean_macro_f1_mean'], 'robust_accuracy_mean': candidate['cv_robust_accuracy_mean'], 'robust_macro_f1_mean': candidate['cv_robust_macro_f1_mean'], 'robust_macro_f1_sd': candidate['cv_robust_macro_f1_sd']}, 'outer_validation': candidate['outer_validation'], 'test_used_for_selection': False}
                module.save_json(selected_dir / f'{name}.json', payload)
                selection_rows.append({'split_seed': split_seed, 'train_search_seed': train_seed, 'selection_type': selection_type, 'model': name, 'paper_name': module.PAPER_NAMES[name], 'signature': candidate['signature'], 'parameter_count': candidate['parameter_count'], 'cv_clean_accuracy_mean': candidate['cv_clean_accuracy_mean'], 'cv_clean_macro_f1_mean': candidate['cv_clean_macro_f1_mean'], 'cv_robust_accuracy_mean': candidate['cv_robust_accuracy_mean'], 'cv_robust_macro_f1_mean': candidate['cv_robust_macro_f1_mean'], 'cv_robust_macro_f1_sd': candidate['cv_robust_macro_f1_sd'], 'outer_val_clean_accuracy': candidate['outer_validation']['clean_accuracy'], 'outer_val_robust_accuracy': candidate['outer_validation']['robust_accuracy'], 'outer_val_robust_macro_f1': candidate['outer_validation']['robust_macro_f1']})
        module.pd.DataFrame(selection_rows).to_csv(seed_dir / 'selected_configurations.csv', index=False, encoding='utf-8-sig')
        module.print('  Locked outer-test evaluation: progressive stages')
        module.pd.concat([module.evaluate_locked_candidate(name, candidate, arrays, learned_test, split_seed, train_seed, device) for (name, candidate) in progressive.items()], ignore_index=True).to_csv(main_result_path, index=False, encoding='utf-8-sig')
        module.print('  Locked outer-test evaluation: equal-budget ablation')
        module.pd.concat([module.evaluate_locked_candidate(name, candidate, arrays, learned_test, split_seed, train_seed, device) for (name, candidate) in ablation.items()], ignore_index=True).to_csv(ablation_result_path, index=False, encoding='utf-8-sig')
        effort_rows = []
        for (method, candidates) in (('Random', random_candidates), ('TPE', tpe_candidates), ('NSGA-II', nsga_candidates)):
            effort_rows.append({'split_seed': split_seed, 'train_search_seed': train_seed, 'method': method, 'declared_trial_budget': module.EQUAL_BUDGET, 'inner_folds_per_candidate': module.INNER_FOLDS, 'completed_trials': module.EQUAL_BUDGET, 'unique_candidates': len({item['signature'] for item in candidates}), 'sum_inner_training_seconds': float(sum((item['sum_training_seconds'] for item in candidates)))})
        module.pd.DataFrame(effort_rows).to_csv(seed_dir / 'search_effort.csv', index=False, encoding='utf-8-sig')
    module.run_one_split = run_one_split

    def collect_seed_files(filename: str) -> module.pd.DataFrame:
        frames: module.List[module.pd.DataFrame] = []
        for (_, train_seed) in module.RUNS:
            path = module.OUTPUT_ROOT / f'seed_{train_seed}' / filename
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
                if model_a not in pivot.columns or model_b not in pivot.columns:
                    continue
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
        if not frame.empty:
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
        final_clean = float(clean.loc['NSGAII_BO_CNN', 'accuracy_mean']) if 'NSGAII_BO_CNN' in clean.index else float('nan')
        ranking = composite.sort_values('robust_accuracy_mean_mean', ascending=False).reset_index(drop=True)
        final_rank = int(ranking.index[ranking['model'] == 'NSGAII_BO_CNN'][0] + 1)
        gates = {'all_five_splits_complete': bool(len(paired) == len(module.RUNS)), 'basic_above_locked_knn': means['Basic_CNN'] > means['NestedCV_KNN'], 'progressive_accuracy_non_decreasing': bool(means['Tuned_CNN'] >= means['Basic_CNN'] - 1e-12 and means['BO_CNN'] >= means['Tuned_CNN'] - 1e-12 and (means['NSGAII_BO_CNN'] >= means['BO_CNN'] - 1e-12)), 'final_rank_is_one': final_rank == 1, 'final_accuracy_at_least_0_965': means['NSGAII_BO_CNN'] >= 0.965, 'final_gap_vs_knn_at_least_0_010': means['NSGAII_BO_CNN'] - means['NestedCV_KNN'] >= 0.01, 'final_wins_at_least_four_splits_vs_knn': int(module.np.sum(differences > 1e-12)) >= 4, 'final_clean_accuracy_at_least_0_980': final_clean >= 0.98}
        module.pd.DataFrame([{'completed_split_count': len(paired), 'basic_robust_accuracy_mean': means['Basic_CNN'], 'knn_robust_accuracy_mean': means['NestedCV_KNN'], 'basic_gap_vs_knn': means['Basic_CNN'] - means['NestedCV_KNN'], 'tuned_robust_accuracy_mean': means['Tuned_CNN'], 'bo_robust_accuracy_mean': means['BO_CNN'], 'final_robust_accuracy_mean': means['NSGAII_BO_CNN'], 'final_robust_macro_f1_mean': f1_means['NSGAII_BO_CNN'], 'final_gap_vs_knn': means['NSGAII_BO_CNN'] - means['NestedCV_KNN'], 'final_wins_vs_knn': int(module.np.sum(differences > 1e-12)), 'final_accuracy_rank': final_rank, 'final_clean_accuracy_mean': final_clean, **gates, 'overall_gate_passed': bool(all(gates.values())), 'gate_used_for_selection': False}]).to_csv(module.OUTPUT_ROOT / 'manuscript_acceptance_gate.csv', index=False, encoding='utf-8-sig')
    module.write_gate = write_gate

    def summarize_equal_budget(raw: module.pd.DataFrame) -> None:
        if raw.empty:
            return
        per_split = module.base.build_per_split_table(raw)
        per_split.to_csv(module.OUTPUT_ROOT / 'per_split_equal_budget_ablation.csv', index=False, encoding='utf-8-sig')
        scores = module.base.composite_scores(per_split)
        scores.to_csv(module.OUTPUT_ROOT / 'per_split_equal_budget_ablation_composite.csv', index=False, encoding='utf-8-sig')
        summary = module.base.summarize_composite(scores).sort_values('robust_accuracy_mean_mean', ascending=False)
        module.add_paper_names(summary).to_csv(module.OUTPUT_ROOT / 'paper_table_equal_budget_ablation_student_t_ci.csv', index=False, encoding='utf-8-sig')
    module.summarize_equal_budget = summarize_equal_budget

    def refresh_outputs() -> None:
        new_main = module.collect_seed_files('main_stage_test_metrics.csv')
        new_ablation = module.collect_seed_files('equal_budget_ablation_test_metrics.csv')
        selections = module.collect_seed_files('selected_configurations.csv')
        effort = module.collect_seed_files('search_effort.csv')
        if new_main.empty:
            return
        new_main.to_csv(module.OUTPUT_ROOT / 'all_new_four_stage_metrics.csv', index=False, encoding='utf-8-sig')
        if not new_ablation.empty:
            new_ablation.to_csv(module.OUTPUT_ROOT / 'all_equal_budget_ablation_metrics.csv', index=False, encoding='utf-8-sig')
            module.summarize_equal_budget(new_ablation)
        if not selections.empty:
            selections.to_csv(module.OUTPUT_ROOT / 'all_selected_configurations.csv', index=False, encoding='utf-8-sig')
        if not effort.empty:
            effort.to_csv(module.OUTPUT_ROOT / 'search_effort_by_split.csv', index=False, encoding='utf-8-sig')
        completed_splits = set(new_main['split_seed'].astype(int).unique().tolist())
        reference = module.pd.read_csv(module.REFERENCE_09B_RAW)
        reference = reference[reference['model'].isin(module.REFERENCE_MODELS_TO_REUSE) & reference['split_seed'].astype(int).isin(completed_splits)].copy()
        combined = module.pd.concat([reference, new_main], ignore_index=True, sort=False)
        combined.to_csv(module.OUTPUT_ROOT / 'all_main_models_metrics.csv', index=False, encoding='utf-8-sig')
        per_split = module.base.build_per_split_table(combined)
        per_split.to_csv(module.OUTPUT_ROOT / 'per_split_all_main_models.csv', index=False, encoding='utf-8-sig')
        condition_summary = module.base.t_summary(per_split).sort_values(['condition', 'model'])
        module.add_paper_names(condition_summary).to_csv(module.OUTPUT_ROOT / 'paper_table_all_conditions_student_t_ci.csv', index=False, encoding='utf-8-sig')
        scores = module.base.composite_scores(per_split)
        scores.to_csv(module.OUTPUT_ROOT / 'per_split_composite.csv', index=False, encoding='utf-8-sig')
        composite = module.base.summarize_composite(scores).sort_values('robust_accuracy_mean_mean', ascending=False)
        module.add_paper_names(composite).to_csv(module.OUTPUT_ROOT / 'paper_table_composite_student_t_ci.csv', index=False, encoding='utf-8-sig')
        stage_table = composite[composite['model'].isin(module.PROGRESSIVE_STAGE_ORDER)].copy()
        stage_table['stage_order'] = stage_table['model'].map({name: index + 1 for (index, name) in enumerate(module.PROGRESSIVE_STAGE_ORDER)})
        module.add_paper_names(stage_table.sort_values('stage_order')).to_csv(module.OUTPUT_ROOT / 'paper_table_progressive_four_stage_student_t_ci.csv', index=False, encoding='utf-8-sig')
        module.paired_tests(scores).to_csv(module.OUTPUT_ROOT / 'paired_tests_four_stage_and_knn.csv', index=False, encoding='utf-8-sig')
        module.write_gate(composite, scores, condition_summary)
    module.refresh_outputs = refresh_outputs

    def package_results() -> None:
        gate_path = module.OUTPUT_ROOT / 'manuscript_acceptance_gate.csv'
        if not gate_path.exists():
            return
        gate = module.pd.read_csv(gate_path)
        if gate.empty or int(gate.iloc[0]['completed_split_count']) < len(module.RUNS):
            return
        send_dir = module.OUTPUT_ROOT / 'send_to_chat'
        send_dir.mkdir(parents=True, exist_ok=True)
        files = [('01_result_gate.csv', 'manuscript_acceptance_gate.csv'), ('02_paper_table_composite_student_t_ci.csv', 'paper_table_composite_student_t_ci.csv'), ('03_paper_table_progressive_four_stage_student_t_ci.csv', 'paper_table_progressive_four_stage_student_t_ci.csv'), ('04_paired_tests_four_stage_and_knn.csv', 'paired_tests_four_stage_and_knn.csv'), ('05_paper_table_equal_budget_ablation_student_t_ci.csv', 'paper_table_equal_budget_ablation_student_t_ci.csv'), ('06_all_selected_configurations.csv', 'all_selected_configurations.csv'), ('07_search_effort_by_split.csv', 'search_effort_by_split.csv'), ('08_paper_table_all_conditions_student_t_ci.csv', 'paper_table_all_conditions_student_t_ci.csv')]
        manifest_rows: module.List[module.Dict[str, module.Any]] = []
        for (destination_name, source_name) in files:
            source = module.OUTPUT_ROOT / source_name
            if not source.exists():
                continue
            destination = send_dir / destination_name
            module.shutil.copy2(source, destination)
            manifest_rows.append({'file': destination_name, 'source': source_name, 'sha256': module.sha256_file(destination), 'bytes': destination.stat().st_size})
        module.pd.DataFrame(manifest_rows).to_csv(send_dir / '00_manifest_send_all_files.csv', index=False, encoding='utf-8-sig')
        (send_dir / '09_readme.txt').write_text('Send the whole send_to_chat folder or send_to_chat.zip.\nConfigurations were selected by three-fold grouped CV inside outer training.\nOuter validation selected checkpoints only; test never selected a model.\nThe 09B KNN and non-CNN baselines were reused unchanged.\n', encoding='utf-8')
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
        module.print(f'Inner CV: {module.INNER_FOLDS} folds; equal optimizer budget: {module.EQUAL_BUDGET} configurations')
        module.print('09B KNN and non-CNN baselines are locked and reused.')
        for (split_seed, train_seed) in module.RUNS:
            module.print(f'\n========== split_seed={split_seed}, train_search_seed={train_seed} ==========')
            module.run_one_split(complete, groups, split_seed, train_seed, device)
            module.refresh_outputs()
        module.refresh_outputs()
        module.package_results()
        module.print('\nFormal 13B experiment completed.')
        module.print('Gate:', module.OUTPUT_ROOT / 'manuscript_acceptance_gate.csv')
        module.print('Paper table:', module.OUTPUT_ROOT / 'paper_table_composite_student_t_ci.csv')
        module.print('Send folder:', module.OUTPUT_ROOT / 'send_to_chat')
        module.print('Send zip:', module.OUTPUT_ROOT / 'send_to_chat.zip')
    module.main = main
    return module

