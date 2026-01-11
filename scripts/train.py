#!/usr/bin/env python
"""
Training Script

Train antibiotic classification model from BGC data.
"""

import argparse
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parents[1]))

from src.data import MIBiGDownloader, SyntheticDataGenerator, BGCParser, BGCDataset
from src.features import BGCFeatureExtractor, BGCPreprocessor, FeaturePipeline
from src.models import ModelTrainer
from src.evaluation import ModelEvaluator
from src.utils import load_config, set_seed, Timer, get_logger

logger = get_logger(__name__)


def main():
    parser = argparse.ArgumentParser(
        description="Train antibiotic classification model"
    )
    parser.add_argument(
        "--config", "-c",
        type=str,
        default="config/config.yaml",
        help="Path to configuration file"
    )
    parser.add_argument(
        "--data-dir", "-d",
        type=str,
        default=None,
        help="Path to BGC data directory"
    )
    parser.add_argument(
        "--output-dir", "-o",
        type=str,
        default="data/models",
        help="Output directory for trained model"
    )
    parser.add_argument(
        "--synthetic", "-s",
        action="store_true",
        help="Use synthetic data for training"
    )
    parser.add_argument(
        "--n-samples",
        type=int,
        default=1000,
        help="Number of synthetic samples"
    )
    parser.add_argument(
        "--tune",
        action="store_true",
        help="Perform hyperparameter tuning"
    )
    parser.add_argument(
        "--cv-folds",
        type=int,
        default=5,
        help="Number of cross-validation folds"
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed"
    )
    
    args = parser.parse_args()
    
    # Set seed
    set_seed(args.seed)
    
    # Load configuration
    config = load_config(args.config)
    
    logger.info("=" * 60)
    logger.info("ANTIBIOTIC DISCOVERY - MODEL TRAINING")
    logger.info("=" * 60)
    
    with Timer("Total training time"):
        # Step 1: Load or generate data
        logger.info("\n[Step 1] Loading data...")
        
        if args.synthetic:
            logger.info(f"Generating {args.n_samples} synthetic BGC samples")
            generator = SyntheticDataGenerator(seed=args.seed)
            bgc_data = generator.generate_dataset(
                n_samples=args.n_samples,
                antibiotic_ratio=0.3
            )
        else:
            data_dir = args.data_dir or config["data"]["directories"]["raw"]
            
            # Download if needed
            if not Path(data_dir).exists() or not list(Path(data_dir).rglob("*.json")):
                logger.info("Downloading MIBiG data...")
                downloader = MIBiGDownloader(
                    version=config["data"]["mibig"]["version"]
                )
                data_dir = downloader.download()
            
            # Parse data
            parser_obj = BGCParser()
            bgc_data = parser_obj.parse_directory(data_dir)
        
        n_antibiotic = sum(1 for b in bgc_data if b.get("is_antibiotic", False))
        logger.info(
            f"Loaded {len(bgc_data)} BGCs "
            f"({n_antibiotic} antibiotic, {len(bgc_data) - n_antibiotic} non-antibiotic)"
        )
        
        # Step 2: Feature extraction
        logger.info("\n[Step 2] Extracting features...")
        
        feature_pipeline = FeaturePipeline(
            extractor_config={
                "include_domains": config["features"]["domains"]["enabled"],
                "include_structural": config["features"]["structural"]["enabled"],
                "include_taxonomic": config["features"]["taxonomic"]["enabled"],
            },
            preprocessor_config={
                "normalization": config["features"]["preprocessing"]["normalization"],
                "handle_missing": config["features"]["preprocessing"]["handle_missing"],
                "remove_low_variance": config["features"]["preprocessing"]["remove_low_variance"],
            }
        )
        
        X, y = feature_pipeline.fit_transform(bgc_data)
        logger.info(f"Feature matrix shape: {X.shape}")
        
        # Step 3: Create dataset and split
        logger.info("\n[Step 3] Splitting data...")
        
        import pandas as pd
        full_df = pd.concat([X, y.rename("is_antibiotic")], axis=1)
        
        dataset = BGCDataset(
            data=full_df,
            target_column="is_antibiotic",
            random_state=args.seed
        )
        
        split_config = config["data"]["split"]
        train_df, val_df, test_df = dataset.split(
            train_ratio=split_config["train_ratio"],
            val_ratio=split_config["val_ratio"],
            test_ratio=split_config["test_ratio"],
            stratify=split_config["stratify"]
        )
        
        X_train, y_train = dataset.get_train_data()
        X_val, y_val = dataset.get_val_data()
        X_test, y_test = dataset.get_test_data()
        
        logger.info(f"Train: {len(X_train)}, Val: {len(X_val)}, Test: {len(X_test)}")
        
        # Step 4: Train model
        logger.info("\n[Step 4] Training model...")
        
        model_config = config["model"]
        trainer = ModelTrainer(
            model_type=model_config["type"],
            model_params=model_config.get(model_config["type"], {}),
            cv_folds=args.cv_folds,
            scoring="roc_auc",
            random_state=args.seed,
            output_dir=args.output_dir
        )
        
        # Hyperparameter tuning
        if args.tune:
            logger.info("Performing hyperparameter tuning...")
            tune_config = config["training"]["hyperparameter_tuning"]
            trainer.tune_hyperparameters(
                X_train, y_train,
                method=tune_config.get("method", "optuna"),
                n_trials=tune_config.get("n_trials", 50)
            )
        
        # Train
        model = trainer.train(X_train, y_train, X_val, y_val)
        
        # Cross-validation
        cv_results = trainer.cross_validate(X_train, y_train)
        
        # Step 5: Evaluate
        logger.info("\n[Step 5] Evaluating model...")
        
        evaluator = ModelEvaluator(
            optimize_threshold=True,
            output_dir=args.output_dir
        )
        
        y_pred = model.predict(X_test)
        y_proba = model.predict_proba(X_test)[:, 1]
        
        results = evaluator.evaluate(y_test, y_pred=y_pred, y_proba=y_proba)
        
        # Print results
        logger.info("\n" + "=" * 40)
        logger.info("TEST SET RESULTS")
        logger.info("=" * 40)
        logger.info(f"Accuracy:     {results['accuracy']:.4f}")
        logger.info(f"Precision:    {results['precision']:.4f}")
        logger.info(f"Recall:       {results['recall']:.4f}")
        logger.info(f"F1 Score:     {results['f1_score']:.4f}")
        logger.info(f"ROC-AUC:      {results['roc_auc']:.4f}")
        logger.info(f"PR-AUC:       {results['pr_auc']:.4f}")
        logger.info(f"MCC:          {results['matthews_corrcoef']:.4f}")
        
        # Feature importance
        logger.info("\nTop 10 Important Features:")
        importance_df = model.get_feature_importance()
        for i, row in importance_df.head(10).iterrows():
            logger.info(f"  {row['feature']}: {row['importance']:.4f}")
        
        # Step 6: Save model and artifacts
        logger.info("\n[Step 6] Saving model and artifacts...")
        
        # Save model
        model_path = trainer.save_model("best_model")
        
        # Save feature pipeline
        feature_pipeline.save(args.output_dir)
        
        # Save evaluation results
        evaluator.save_results()
        
        # Generate plots
        try:
            evaluator.plot_results(y_test.values, y_pred, y_proba)
            evaluator.plot_feature_importance(importance_df)
        except Exception as e:
            logger.warning(f"Could not generate plots: {e}")
        
        # Save dataset
        dataset.save(Path(args.output_dir) / "dataset")
        
        logger.info(f"\nModel saved to: {model_path}")
    
    logger.info("\n" + "=" * 60)
    logger.info("TRAINING COMPLETE")
    logger.info("=" * 60)


if __name__ == "__main__":
    main()
