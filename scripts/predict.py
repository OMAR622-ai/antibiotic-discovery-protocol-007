#!/usr/bin/env python
"""
Prediction Script

Make predictions on new BGC data.
"""

import argparse
import json
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parents[1]))

from src.models import load_predictor
from src.data import BGCParser
from src.utils import get_logger, ensure_dir

logger = get_logger(__name__)


def main():
    parser = argparse.ArgumentParser(
        description="Make predictions on BGC data"
    )
    parser.add_argument(
        "--input", "-i",
        type=str,
        required=True,
        help="Input file or directory with BGC data"
    )
    parser.add_argument(
        "--output", "-o",
        type=str,
        default="data/predictions/results.json",
        help="Output file for predictions"
    )
    parser.add_argument(
        "--model-dir", "-m",
        type=str,
        default="data/models",
        help="Directory containing model files"
    )
    parser.add_argument(
        "--model-name",
        type=str,
        default="best_model",
        help="Name of model file"
    )
    parser.add_argument(
        "--threshold", "-t",
        type=float,
        default=0.5,
        help="Classification threshold"
    )
    parser.add_argument(
        "--explain",
        action="store_true",
        help="Include feature explanations"
    )
    parser.add_argument(
        "--format", "-f",
        type=str,
        choices=["json", "csv"],
        default="json",
        help="Output format"
    )
    
    args = parser.parse_args()
    
    logger.info("=" * 60)
    logger.info("ANTIBIOTIC DISCOVERY - PREDICTION")
    logger.info("=" * 60)
    
    # Load predictor
    logger.info(f"\nLoading model from {args.model_dir}...")
    predictor = load_predictor(args.model_dir, args.model_name)
    predictor.threshold = args.threshold
    
    # Load input data
    input_path = Path(args.input)
    
    if input_path.is_dir():
        logger.info(f"Parsing BGC files from {input_path}...")
        parser_obj = BGCParser()
        bgc_data = parser_obj.parse_directory(input_path)
    elif input_path.suffix == ".json":
        logger.info(f"Loading JSON file: {input_path}")
        with open(input_path, "r") as f:
            bgc_data = json.load(f)
        if isinstance(bgc_data, dict):
            bgc_data = [bgc_data]
    elif input_path.suffix == ".csv":
        import pandas as pd
        logger.info(f"Loading CSV file: {input_path}")
        df = pd.read_csv(input_path)
        # Predict directly from features
        results = predictor.predict(df)
    else:
        logger.error(f"Unsupported input format: {input_path.suffix}")
        sys.exit(1)
    
    # Make predictions
    if input_path.suffix != ".csv":
        logger.info(f"\nMaking predictions for {len(bgc_data)} BGCs...")
        results = predictor.predict_batch(bgc_data)
    
    # Print summary
    logger.info("\n" + "=" * 40)
    logger.info("PREDICTION SUMMARY")
    logger.info("=" * 40)
    logger.info(f"Total predictions: {results['summary']['total']}")
    logger.info(f"Predicted antibiotic: {results['summary']['antibiotic']}")
    logger.info(f"Predicted non-antibiotic: {results['summary']['non_antibiotic']}")
    
    # Print top antibiotic candidates
    antibiotic_preds = [
        p for p in results["predictions"]
        if p["prediction"] == 1
    ]
    antibiotic_preds.sort(key=lambda x: x.get("probability_antibiotic", 0), reverse=True)
    
    if antibiotic_preds:
        logger.info("\nTop Antibiotic Candidates:")
        for pred in antibiotic_preds[:10]:
            prob = pred.get("probability_antibiotic", 0)
            logger.info(f"  {pred['bgc_id']}: {prob:.4f}")
    
    # Save results
    output_path = Path(args.output)
    ensure_dir(output_path.parent)
    
    if args.format == "json":
        with open(output_path, "w") as f:
            json.dump(results, f, indent=2)
    elif args.format == "csv":
        import pandas as pd
        df = pd.DataFrame(results["predictions"])
        df.to_csv(output_path, index=False)
    
    logger.info(f"\nResults saved to: {output_path}")
    
    logger.info("\n" + "=" * 60)
    logger.info("PREDICTION COMPLETE")
    logger.info("=" * 60)


if __name__ == "__main__":
    main()
