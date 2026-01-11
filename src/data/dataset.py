"""
Dataset Management

Handles dataset creation, splitting, and management for the antibiotic discovery pipeline.
"""

import json
import pickle
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, StratifiedKFold

from src.utils.logger import get_logger, LoggerMixin
from src.utils.helpers import ensure_dir, compute_hash, set_seed

logger = get_logger(__name__)


class BGCDataset(LoggerMixin):
    """
    Dataset class for BGC antibiotic classification.
    
    Handles data loading, splitting, and iteration.
    """
    
    def __init__(
        self,
        data: Optional[pd.DataFrame] = None,
        target_column: str = "is_antibiotic",
        random_state: int = 42
    ):
        """
        Initialize BGC dataset.
        
        Args:
            data: DataFrame with BGC features
            target_column: Name of target column
            random_state: Random seed for reproducibility
        """
        self.data = data
        self.target_column = target_column
        self.random_state = random_state
        
        self._train_data = None
        self._val_data = None
        self._test_data = None
        self._feature_columns = None
        
        set_seed(random_state)
        
        self.logger.info("Initialized BGC dataset")
    
    @classmethod
    def from_parsed_data(
        cls,
        parsed_data: List[Dict],
        target_column: str = "is_antibiotic",
        random_state: int = 42
    ) -> "BGCDataset":
        """
        Create dataset from parsed BGC data.
        
        Args:
            parsed_data: List of parsed BGC dictionaries
            target_column: Target column name
            random_state: Random seed
            
        Returns:
            BGCDataset instance
        """
        from src.data.parser import BGCParser
        
        parser = BGCParser()
        df = parser.to_dataframe(parsed_data)
        
        return cls(data=df, target_column=target_column, random_state=random_state)
    
    @classmethod
    def from_csv(
        cls,
        csv_path: Union[str, Path],
        target_column: str = "is_antibiotic",
        random_state: int = 42
    ) -> "BGCDataset":
        """
        Load dataset from CSV file.
        
        Args:
            csv_path: Path to CSV file
            target_column: Target column name
            random_state: Random seed
            
        Returns:
            BGCDataset instance
        """
        df = pd.read_csv(csv_path)
        return cls(data=df, target_column=target_column, random_state=random_state)
    
    @classmethod
    def from_parquet(
        cls,
        parquet_path: Union[str, Path],
        target_column: str = "is_antibiotic",
        random_state: int = 42
    ) -> "BGCDataset":
        """
        Load dataset from Parquet file.
        
        Args:
            parquet_path: Path to Parquet file
            target_column: Target column name
            random_state: Random seed
            
        Returns:
            BGCDataset instance
        """
        df = pd.read_parquet(parquet_path)
        return cls(data=df, target_column=target_column, random_state=random_state)
    
    @property
    def n_samples(self) -> int:
        """Get total number of samples."""
        return len(self.data) if self.data is not None else 0
    
    @property
    def n_features(self) -> int:
        """Get number of features."""
        return len(self.feature_columns)
    
    @property
    def feature_columns(self) -> List[str]:
        """Get list of feature column names."""
        if self._feature_columns is not None:
            return self._feature_columns
        
        if self.data is None:
            return []
        
        # Exclude non-feature columns
        exclude_cols = {
            self.target_column,
            "bgc_id",
            "organism",
            "compound_names",
            "bgc_types_all"
        }
        
        self._feature_columns = [
            col for col in self.data.columns
            if col not in exclude_cols and not col.startswith("_")
        ]
        
        return self._feature_columns
    
    @property
    def class_distribution(self) -> Dict[int, int]:
        """Get class distribution."""
        if self.data is None or self.target_column not in self.data.columns:
            return {}
        
        return self.data[self.target_column].value_counts().to_dict()
    
    @property
    def class_weights(self) -> Dict[int, float]:
        """Calculate class weights for imbalanced data."""
        dist = self.class_distribution
        if not dist:
            return {}
        
        total = sum(dist.values())
        n_classes = len(dist)
        
        weights = {}
        for cls, count in dist.items():
            weights[cls] = total / (n_classes * count)
        
        return weights
    
    def split(
        self,
        train_ratio: float = 0.7,
        val_ratio: float = 0.15,
        test_ratio: float = 0.15,
        stratify: bool = True
    ) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """
        Split data into train, validation, and test sets.
        
        Args:
            train_ratio: Proportion for training
            val_ratio: Proportion for validation
            test_ratio: Proportion for test
            stratify: Whether to stratify by target
            
        Returns:
            Tuple of (train_df, val_df, test_df)
        """
        if self.data is None:
            raise ValueError("No data loaded")
        
        # Validate ratios
        total = train_ratio + val_ratio + test_ratio
        if not np.isclose(total, 1.0):
            raise ValueError(f"Ratios must sum to 1.0, got {total}")
        
        stratify_col = self.data[self.target_column] if stratify else None
        
        # First split: train+val vs test
        train_val_data, test_data = train_test_split(
            self.data,
            test_size=test_ratio,
            stratify=stratify_col,
            random_state=self.random_state
        )
        
        # Second split: train vs val
        val_size = val_ratio / (train_ratio + val_ratio)
        stratify_col = train_val_data[self.target_column] if stratify else None
        
        train_data, val_data = train_test_split(
            train_val_data,
            test_size=val_size,
            stratify=stratify_col,
            random_state=self.random_state
        )
        
        self._train_data = train_data.reset_index(drop=True)
        self._val_data = val_data.reset_index(drop=True)
        self._test_data = test_data.reset_index(drop=True)
        
        self.logger.info(
            f"Data split: train={len(train_data)}, "
            f"val={len(val_data)}, test={len(test_data)}"
        )
        
        return self._train_data, self._val_data, self._test_data
    
    def get_train_data(self) -> Tuple[pd.DataFrame, pd.Series]:
        """
        Get training features and labels.
        
        Returns:
            Tuple of (X_train, y_train)
        """
        if self._train_data is None:
            self.split()
        
        X = self._train_data[self.feature_columns]
        y = self._train_data[self.target_column]
        
        return X, y
    
    def get_val_data(self) -> Tuple[pd.DataFrame, pd.Series]:
        """
        Get validation features and labels.
        
        Returns:
            Tuple of (X_val, y_val)
        """
        if self._val_data is None:
            self.split()
        
        X = self._val_data[self.feature_columns]
        y = self._val_data[self.target_column]
        
        return X, y
    
    def get_test_data(self) -> Tuple[pd.DataFrame, pd.Series]:
        """
        Get test features and labels.
        
        Returns:
            Tuple of (X_test, y_test)
        """
        if self._test_data is None:
            self.split()
        
        X = self._test_data[self.feature_columns]
        y = self._test_data[self.target_column]
        
        return X, y
    
    def get_cv_splits(
        self,
        n_folds: int = 5,
        shuffle: bool = True
    ) -> List[Tuple[np.ndarray, np.ndarray]]:
        """
        Get cross-validation fold indices.
        
        Args:
            n_folds: Number of CV folds
            shuffle: Whether to shuffle before splitting
            
        Returns:
            List of (train_indices, val_indices) tuples
        """
        if self.data is None:
            raise ValueError("No data loaded")
        
        skf = StratifiedKFold(
            n_splits=n_folds,
            shuffle=shuffle,
            random_state=self.random_state
        )
        
        X = self.data[self.feature_columns]
        y = self.data[self.target_column]
        
        return list(skf.split(X, y))
    
    def save(self, output_dir: Union[str, Path]) -> Dict[str, Path]:
        """
        Save dataset to files.
        
        Args:
            output_dir: Output directory
            
        Returns:
            Dictionary of saved file paths
        """
        output_dir = Path(output_dir)
        ensure_dir(output_dir)
        
        saved_paths = {}
        
        # Save full dataset
        full_path = output_dir / "full_dataset.parquet"
        self.data.to_parquet(full_path, index=False)
        saved_paths["full"] = full_path
        
        # Save splits if available
        if self._train_data is not None:
            train_path = output_dir / "train.parquet"
            self._train_data.to_parquet(train_path, index=False)
            saved_paths["train"] = train_path
        
        if self._val_data is not None:
            val_path = output_dir / "val.parquet"
            self._val_data.to_parquet(val_path, index=False)
            saved_paths["val"] = val_path
        
        if self._test_data is not None:
            test_path = output_dir / "test.parquet"
            self._test_data.to_parquet(test_path, index=False)
            saved_paths["test"] = test_path
        
        # Save metadata
        metadata = {
            "n_samples": self.n_samples,
            "n_features": self.n_features,
            "feature_columns": self.feature_columns,
            "target_column": self.target_column,
            "class_distribution": self.class_distribution,
            "random_state": self.random_state,
            "data_hash": compute_hash(self.data.to_json())
        }
        
        metadata_path = output_dir / "metadata.json"
        with open(metadata_path, "w") as f:
            json.dump(metadata, f, indent=2, default=str)
        saved_paths["metadata"] = metadata_path
        
        self.logger.info(f"Saved dataset to {output_dir}")
        
        return saved_paths
    
    @classmethod
    def load(cls, data_dir: Union[str, Path]) -> "BGCDataset":
        """
        Load dataset from saved files.
        
        Args:
            data_dir: Directory containing saved dataset
            
        Returns:
            Loaded BGCDataset instance
        """
        data_dir = Path(data_dir)
        
        # Load metadata
        metadata_path = data_dir / "metadata.json"
        with open(metadata_path, "r") as f:
            metadata = json.load(f)
        
        # Load full dataset
        full_path = data_dir / "full_dataset.parquet"
        data = pd.read_parquet(full_path)
        
        dataset = cls(
            data=data,
            target_column=metadata["target_column"],
            random_state=metadata["random_state"]
        )
        dataset._feature_columns = metadata["feature_columns"]
        
        # Load splits if available
        train_path = data_dir / "train.parquet"
        if train_path.exists():
            dataset._train_data = pd.read_parquet(train_path)
        
        val_path = data_dir / "val.parquet"
        if val_path.exists():
            dataset._val_data = pd.read_parquet(val_path)
        
        test_path = data_dir / "test.parquet"
        if test_path.exists():
            dataset._test_data = pd.read_parquet(test_path)
        
        logger.info(f"Loaded dataset from {data_dir}")
        
        return dataset
    
    def get_summary(self) -> Dict[str, Any]:
        """
        Get dataset summary statistics.
        
        Returns:
            Summary dictionary
        """
        summary = {
            "n_samples": self.n_samples,
            "n_features": self.n_features,
            "target_column": self.target_column,
            "class_distribution": self.class_distribution,
            "class_weights": self.class_weights,
            "feature_columns": self.feature_columns[:10],  # First 10
            "has_splits": self._train_data is not None
        }
        
        if self._train_data is not None:
            summary["split_sizes"] = {
                "train": len(self._train_data),
                "val": len(self._val_data) if self._val_data is not None else 0,
                "test": len(self._test_data) if self._test_data is not None else 0
            }
        
        return summary
    
    def __repr__(self) -> str:
        return (
            f"BGCDataset(n_samples={self.n_samples}, "
            f"n_features={self.n_features}, "
            f"target='{self.target_column}')"
        )
