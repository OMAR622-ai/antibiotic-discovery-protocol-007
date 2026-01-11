#!/usr/bin/env python
"""
Evaluation Script

Evaluate trained model on test data.
"""

import argparse
import json
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parents[1]))

from src.models import load_predictor, AntibioticRandomForest
from src.data import BGCDataset
from src.evaluation import ModelEvaluator, evaluate_model
from src.utils import get_logger, ensure_dir

logger = get_logger(__name__)


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate trained model"
    )
    parser.add_argument(
        "--model-path", "-m",
        type=str,
        required=True,
        help="Path to trained model"
    )
    parser.add_argument(
        "--test-data", "-t",
        type=str,
        required=True,
        help="Path to test data (CSV or Parquet)"
    )
    parser.add_argument(
        "--output-dir", "-o",
        type=str,
        default="data/evaluation",
        help="Output directory for results"
    )
    parser.add_argument(
        "--target-column",
        type=str,
        default="is_antibiotic",
        help="Target column name"
    )
    parser.add_argument(
        "--optimize-threshold",
        action="store_true",
        help="Optimize classification threshold"
    )
    parser.add_argument(
        "--plot",
        action="store_true",
        default=True,
        help="Generate evaluation plots"
    )
    
    args = parser.parse_args()
    
    logger.info("=" * 60)
    logger.info("ANTIBIOTIC DISCOVERY - MODEL EVALUATION")
    logger.info("=" * 60)
    
    # Load model
    logger.info(f"\nLoading model from {args.model_path}...")
    model = AntibioticRandomForest.load(args.model_path)
    
    # Load test data
    logger.info(f"Loading test data from {args.test_data}...")
    test_path = Path(args.test_data)
    
    if test_path.suffix == ".csv":
        import pandas as pd
        test_df = pd.read_csv(test_path)
    elif test_path.suffix == ".parquet":
        import pandas as pd
        test_df = pd.read_parquet(test_path)
    else:
        raise ValueError(f"Unsupported format: {test_path.suffix}")
    
    # Separate features and target
    y_test = test_df[args.target_column]
    X_test = test_df.drop(columns=[args.target_column])
    
    # Remove non-feature columns if present
    for col in ["bgc_id", "organism", "compound_names", "bgc_types_all"]:
        if col in X_test.columns:
            X_test = X_test.drop(columns=[col])
    
    logger.info(f"Test samples: {len(X_test)}")
    logger.info(f"Features: {X_test.shape[1]}")
    
    # Evaluate
    logger.info("\nEvaluating model...")
    
    ensure_dir(args.output_dir)
    
    evaluator = ModelEvaluator(
        optimize_threshold=args.optimize_threshold,
        output_dir=args.output_dir
    )
    
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]
    
    results = evaluator.evaluate(y_test, y_pred=y_pred, y_proba=y_proba)
    
    # Print results
    logger.info("\n" + "=" * 40)
    logger.info("EVALUATION RESULTS")
    logger.info("=" * 40)
    logger.info(f"Threshold:    {results['threshold']:.2f}")
    logger.info(f"Accuracy:     {results['accuracy']:.4f}")
    logger.info(f"Precision:    {results['precision']:.4f}")
    logger.info(f"Recall:       {results['recall']:.4f}")
    logger.info(f"F1 Score:     {results['f1_score']:.4f}")
    logger.info(f"Specificity:  {results['specificity']:.4f}")
    logger.info(f"ROC-AUC:      {results['roc_auc']:.4f}")
    logger.info(f"PR-AUC:       {results['pr_auc']:.4f}")
    logger.info(f"MCC:          {results['matthews_corrcoef']:.4f}")
    
    # Confusion matrix
    cm = results["confusion_matrix"]
    logger.info(f"\nConfusion Matrix:")
    logger.info(f"  TN: {cm['tn']}, FP: {cm['fp']}")
    logger.info(f"  FN: {cm['fn']}, TP: {cm['tp']}")
    
    # Classification report
    logger.info(f"\nClassification Report:")
    report = evaluator.get_classification_report(y_test.values, y_pred)
    print(report)
    
    # Feature importance
    if hasattr(model, "get_feature_importance"):
        logger.info("\nTop 15 Important Features:")
        importance_df = model.get_feature_importance()
        for i, row in importance_df.head(15).iterrows():
            logger.info(f"  {row['feature']}: {row['importance']:.4f}")
    
    # Generate plots
    if args.plot:
        logger.info("\nGenerating evaluation plots...")
        try:
            evaluator.plot_results(y_test.values, y_pred, y_proba)
            
            if hasattr(model, "get_feature_importance"):
                evaluator.plot_feature_importance(importance_df)
            
            logger.info(f"Plots saved to {args.output_dir}")
        except Exception as e:
            logger.warning(f"Could not generate plots: {e}")
    
    # Save results
    evaluator.save_results()
    
    # Save detailed results
    detailed_results = {
        "metrics": evaluator.get_summary(),
        "confusion_matrix": cm,
        "threshold": results["threshold"],
        "n_samples": len(y_test),
        "model_path": str(args.model_path)
    }
    
    with open(Path(args.output_dir) / "detailed_results.json", "w") as f:
        json.dump(detailed_results, f, indent=2)
    
    logger.info("\n" + "=" * 60)
    logger.info("EVALUATION COMPLETE")
    logger.info("=" * 60)


if __name__ == "__main__":
    main()
