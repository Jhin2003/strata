from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass, field
from datetime import datetime, timezone
from threading import RLock
from typing import Any, Optional
import uuid

import pandas as pd


@dataclass
class StoredDataset:
    dataset_id: str
    filename: str
    df: pd.DataFrame
    default_target: Optional[str] = None
    is_sample: bool = False
    created_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))


@dataclass
class StoredModel:
    model_id: str
    dataset_id: str
    algorithm_id: str
    algorithm_name: str
    task_type: str
    pipeline: Any
    feature_columns: list[str]
    numeric_columns: list[str]
    categorical_columns: list[str]
    target_column: Optional[str]
    class_labels: Optional[list[str]] = None
    supports_predict: bool = True
    created_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))


class BoundedLRUStore:
    def __init__(self, max_size: int = 15) -> None:
        self._max_size = max_size
        self._items: OrderedDict[str, Any] = OrderedDict()
        self._lock = RLock()

    def put(self, key: str, value: Any) -> None:
        with self._lock:
            if key in self._items:
                self._items.move_to_end(key)
            self._items[key] = value
            while len(self._items) > self._max_size:
                self._items.popitem(last=False)

    def get(self, key: str) -> Optional[Any]:
        with self._lock:
            if key not in self._items:
                return None
            self._items.move_to_end(key)
            return self._items[key]

    def __len__(self) -> int:
        with self._lock:
            return len(self._items)


class WorkbenchStore:
    def __init__(self, max_datasets: int = 15, max_models: int = 30) -> None:
        self._datasets = BoundedLRUStore(max_size=max_datasets)
        self._sample_datasets: dict[str, StoredDataset] = {}
        self._models = BoundedLRUStore(max_size=max_models)

    def save_dataset(
        self,
        filename: str,
        df: pd.DataFrame,
        default_target: Optional[str] = None,
        dataset_id: Optional[str] = None,
        is_sample: bool = False,
    ) -> StoredDataset:
        ds_id = dataset_id or f"ds_{uuid.uuid4().hex[:10]}"
        record = StoredDataset(
            dataset_id=ds_id,
            filename=filename,
            df=df,
            default_target=default_target,
            is_sample=is_sample,
        )
        if is_sample:
            self._sample_datasets[ds_id] = record
        else:
            self._datasets.put(ds_id, record)
        return record

    def get_dataset(self, dataset_id: str) -> Optional[StoredDataset]:
        if dataset_id in self._sample_datasets:
            return self._sample_datasets[dataset_id]
        return self._datasets.get(dataset_id)

    def save_model(self, model: StoredModel) -> StoredModel:
        self._models.put(model.model_id, model)
        return model

    def get_model(self, model_id: str) -> Optional[StoredModel]:
        return self._models.get(model_id)


store = WorkbenchStore(max_datasets=15, max_models=30)
