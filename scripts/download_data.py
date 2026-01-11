#!/usr/bin/env python
"""
Download Script

Download MIBiG data or generate synthetic data.
"""

import argparse
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parents[1]))

from src.data import MIBiGDownloader, SyntheticDataGenerator, BGCParser
from src.utils import load_config, get_logger, ensure_dir

logger = get_logger(__name__)


def main():
    parser = argparse.ArgumentParser(
        description="Download MIBiG data or generate synthetic data"
    )
    parser.add_argument(
        "--config", "-c",
        type=str,
        default="config/config.yaml",
        help="Path to configuration file"
    )
    parser.add_argument(
        "--output-dir", "-o",
        type=str,
        default="data/raw/mibig",
        help="Output directory"
    )
    parser.add_argument(
        "--version", "-v",
        type=str,
        default="3.1",
        help="MIBiG version to download"
    )
    parser.add_argument(
        "--force", "-f",
        action="store_true",
        help="Force re-download"
    )
    parser.add_argument(
        "--synthetic", "-s",
        action="store_true",
        help="Generate synthetic data instead"
    )
    parser.add_argument(
        "--n-samples",
        type=int,
        default=1000,
        help="Number of synthetic samples"
    )
    parser.add_argument(
        "--parse",
        action="store_true",
        help="Parse downloaded data"
    )
    parser.add_argument(
        "--stats",
        action="store_true",
        help="Print data statistics"
    )
    
    args = parser.parse_args()
    
    logger.info("=" * 60)
    logger.info("ANTIBIOTIC DISCOVERY - DATA DOWNLOAD")
    logger.info("=" * 60)
    
    if args.synthetic:
        logger.info(f"\nGenerating {args.n_samples} synthetic BGC samples...")
        
        generator = SyntheticDataGenerator(seed=42)
        dataset = generator.generate_dataset(
            n_samples=args.n_samples,
            antibiotic_ratio=0.3
        )
        
        output_dir = Path(args.output_dir) / "synthetic"
        generator.save_dataset(dataset, output_dir)
        
        logger.info(f"Saved synthetic data to {output_dir}")
        
        if args.stats:
            n_antibiotic = sum(1 for b in dataset if b.get("is_antibiotic", False))
            logger.info(f"\nStatistics:")
            logger.info(f"  Total BGCs: {len(dataset)}")
            logger.info(f"  Antibiotic: {n_antibiotic}")
            logger.info(f"  Non-antibiotic: {len(dataset) - n_antibiotic}")
    else:
        logger.info(f"\nDownloading MIBiG version {args.version}...")
        
        downloader = MIBiGDownloader(
            version=args.version,
            download_dir=args.output_dir
        )
        
        data_path = downloader.download(force=args.force)
        logger.info(f"Data downloaded to {data_path}")
        
        if args.stats:
            logger.info("\nLoading data for statistics...")
            bgc_data = downloader.load_bgc_data(data_path)
            stats = downloader.get_statistics()
            
            logger.info(f"\nStatistics:")
            logger.info(f"  Total BGCs: {stats['total_bgcs']}")
            
            logger.info("\n  BGC Types:")
            for bgc_type, count in sorted(
                stats['bgc_types'].items(),
                key=lambda x: x[1],
                reverse=True
            )[:10]:
                logger.info(f"    {bgc_type}: {count}")
        
        if args.parse:
            logger.info("\nParsing BGC data...")
            
            parser_obj = BGCParser()
            parsed_data = parser_obj.parse_directory(data_path)
            
            output_file = Path(args.output_dir) / "parsed_bgcs.json"
            parser_obj.save_parsed_data(parsed_data, output_file, format="json")
            
            logger.info(f"Parsed data saved to {output_file}")
    
    logger.info("\n" + "=" * 60)
    logger.info("DOWNLOAD COMPLETE")
    logger.info("=" * 60)


if __name__ == "__main__":
    main()
