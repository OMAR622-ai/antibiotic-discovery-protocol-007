"""
MIBiG Data Downloader

Downloads and manages Biosynthetic Gene Cluster data from the MIBiG database.
"""

import gzip
import json
import os
import shutil
import tarfile
import zipfile
from pathlib import Path
from typing import Dict, List, Optional, Union
from urllib.parse import urljoin

import requests
from tqdm import tqdm

from src.utils.logger import get_logger, LoggerMixin
from src.utils.helpers import ensure_dir, compute_hash

logger = get_logger(__name__)


class MIBiGDownloader(LoggerMixin):
    """
    Downloader for MIBiG (Minimum Information about a Biosynthetic Gene cluster) database.
    
    Attributes:
        version: MIBiG database version
        base_url: Base URL for downloads
        download_dir: Local directory for downloaded files
    """
    
    # Known MIBiG versions and their download URLs
    VERSIONS = {
        "3.1": "https://dl.secondarymetabolites.org/mibig/mibig_json_3.1.tar.gz",
        "3.0": "https://dl.secondarymetabolites.org/mibig/mibig_json_3.0.tar.gz",
        "2.0": "https://dl.secondarymetabolites.org/mibig/mibig_json_2.0.tar.gz",
        "1.4": "https://dl.secondarymetabolites.org/mibig/mibig_json_1.4.tar.gz",
    }
    
    def __init__(
        self,
        version: str = "3.1",
        download_dir: Union[str, Path] = "data/raw/mibig",
        cache_enabled: bool = True
    ):
        """
        Initialize MIBiG downloader.
        
        Args:
            version: MIBiG database version
            download_dir: Directory to store downloaded data
            cache_enabled: Whether to use cached data if available
        """
        self.version = version
        self.download_dir = Path(download_dir)
        self.cache_enabled = cache_enabled
        
        # Validate version
        if version not in self.VERSIONS:
            available = ", ".join(self.VERSIONS.keys())
            raise ValueError(f"Unknown MIBiG version: {version}. Available: {available}")
        
        self.download_url = self.VERSIONS[version]
        self._bgc_data: Optional[Dict] = None
        
        self.logger.info(f"Initialized MIBiG downloader for version {version}")
    
    def download(self, force: bool = False) -> Path:
        """
        Download MIBiG database.
        
        Args:
            force: Force re-download even if cached
            
        Returns:
            Path to extracted data directory
        """
        ensure_dir(self.download_dir)
        
        archive_path = self.download_dir / f"mibig_json_{self.version}.tar.gz"
        extract_dir = self.download_dir / f"mibig_{self.version}"
        
        # Check cache
        if self.cache_enabled and extract_dir.exists() and not force:
            self.logger.info(f"Using cached MIBiG data from {extract_dir}")
            return extract_dir
        
        # Download archive
        self.logger.info(f"Downloading MIBiG {self.version} from {self.download_url}")
        self._download_file(self.download_url, archive_path)
        
        # Extract archive
        self.logger.info(f"Extracting to {extract_dir}")
        self._extract_archive(archive_path, extract_dir)
        
        # Cleanup archive to save space
        if archive_path.exists():
            archive_path.unlink()
            self.logger.debug(f"Removed archive {archive_path}")
        
        return extract_dir
    
    def _download_file(self, url: str, output_path: Path) -> None:
        """
        Download file with progress bar.
        
        Args:
            url: URL to download
            output_path: Local output path
        """
        response = requests.get(url, stream=True)
        response.raise_for_status()
        
        total_size = int(response.headers.get("content-length", 0))
        block_size = 8192
        
        with open(output_path, "wb") as f:
            with tqdm(
                total=total_size,
                unit="iB",
                unit_scale=True,
                desc=f"Downloading {output_path.name}"
            ) as pbar:
                for chunk in response.iter_content(block_size):
                    f.write(chunk)
                    pbar.update(len(chunk))
        
        self.logger.info(f"Downloaded {output_path}")
    
    def _extract_archive(self, archive_path: Path, extract_dir: Path) -> None:
        """
        Extract archive file.
        
        Args:
            archive_path: Path to archive
            extract_dir: Directory to extract to
        """
        # Clean existing directory
        if extract_dir.exists():
            shutil.rmtree(extract_dir)
        
        ensure_dir(extract_dir)
        
        if archive_path.suffix == ".gz" or str(archive_path).endswith(".tar.gz"):
            with tarfile.open(archive_path, "r:gz") as tar:
                tar.extractall(extract_dir)
        elif archive_path.suffix == ".zip":
            with zipfile.ZipFile(archive_path, "r") as zip_ref:
                zip_ref.extractall(extract_dir)
        else:
            raise ValueError(f"Unknown archive format: {archive_path.suffix}")
        
        self.logger.info(f"Extracted to {extract_dir}")
    
    def load_bgc_data(self, data_dir: Optional[Path] = None) -> Dict[str, Dict]:
        """
        Load all BGC JSON files from extracted directory.
        
        Args:
            data_dir: Directory containing BGC JSON files
            
        Returns:
            Dictionary mapping BGC ID to BGC data
        """
        if data_dir is None:
            data_dir = self.download_dir / f"mibig_{self.version}"
        
        if not data_dir.exists():
            self.logger.info("Data not found, downloading...")
            data_dir = self.download()
        
        bgc_data = {}
        json_files = list(data_dir.rglob("*.json"))
        
        self.logger.info(f"Loading {len(json_files)} BGC files from {data_dir}")
        
        for json_file in tqdm(json_files, desc="Loading BGC data"):
            try:
                with open(json_file, "r") as f:
                    data = json.load(f)
                
                # Handle different JSON structures
                if "cluster" in data:
                    bgc_id = data["cluster"].get("mibig_accession", json_file.stem)
                    bgc_data[bgc_id] = data["cluster"]
                else:
                    bgc_id = data.get("mibig_accession", json_file.stem)
                    bgc_data[bgc_id] = data
                    
            except json.JSONDecodeError as e:
                self.logger.warning(f"Failed to parse {json_file}: {e}")
            except Exception as e:
                self.logger.warning(f"Error loading {json_file}: {e}")
        
        self._bgc_data = bgc_data
        self.logger.info(f"Loaded {len(bgc_data)} BGC entries")
        
        return bgc_data
    
    def get_statistics(self) -> Dict:
        """
        Get statistics about loaded BGC data.
        
        Returns:
            Dictionary with statistics
        """
        if self._bgc_data is None:
            self.load_bgc_data()
        
        stats = {
            "total_bgcs": len(self._bgc_data),
            "bgc_types": {},
            "compound_classes": {},
            "organisms": {}
        }
        
        for bgc_id, bgc in self._bgc_data.items():
            # Count BGC types
            bgc_type = bgc.get("biosyn_class", ["Unknown"])
            if isinstance(bgc_type, list):
                for t in bgc_type:
                    stats["bgc_types"][t] = stats["bgc_types"].get(t, 0) + 1
            
            # Count compound classes
            compounds = bgc.get("compounds", [])
            for compound in compounds:
                chem_class = compound.get("compound", "Unknown")
                stats["compound_classes"][chem_class] = \
                    stats["compound_classes"].get(chem_class, 0) + 1
            
            # Count organisms
            organism = bgc.get("organism_name", "Unknown")
            stats["organisms"][organism] = stats["organisms"].get(organism, 0) + 1
        
        return stats


class SyntheticDataGenerator(LoggerMixin):
    """
    Generate synthetic BGC data for testing and development.
    
    Useful when MIBiG data is not available or for unit testing.
    """
    
    BGC_TYPES = ["NRPS", "PKS", "RiPP", "Terpene", "Saccharide", "Alkaloid", "Other"]
    
    DOMAIN_TYPES = [
        "AMP-binding", "Condensation", "PKS_KS", "PKS_AT", "PP-binding",
        "Thioesterase", "Epimerization", "NAD_binding", "Methyltransf",
        "KR", "DH", "ER", "Aminotran", "Oxidored"
    ]
    
    ANTIBIOTIC_CLASSES = [
        "Antibacterial", "Antifungal", "Bacteriocin", "Glycopeptide antibiotic"
    ]
    
    NON_ANTIBIOTIC_CLASSES = [
        "Pigment", "Siderophore", "Toxin", "Signaling molecule", "Other"
    ]
    
    def __init__(self, seed: int = 42):
        """
        Initialize synthetic data generator.
        
        Args:
            seed: Random seed for reproducibility
        """
        import numpy as np
        self.rng = np.random.default_rng(seed)
        self.logger.info(f"Initialized synthetic data generator with seed {seed}")
    
    def generate_bgc(
        self,
        is_antibiotic: bool = None,
        bgc_type: str = None
    ) -> Dict:
        """
        Generate a synthetic BGC entry.
        
        Args:
            is_antibiotic: Whether BGC produces antibiotic (random if None)
            bgc_type: BGC type (random if None)
            
        Returns:
            Synthetic BGC data dictionary
        """
        import numpy as np
        
        if is_antibiotic is None:
            is_antibiotic = self.rng.random() < 0.3  # 30% antibiotic
        
        if bgc_type is None:
            # Weight NRPS and PKS higher for antibiotics
            if is_antibiotic:
                weights = [0.35, 0.35, 0.1, 0.05, 0.05, 0.05, 0.05]
            else:
                weights = [0.15, 0.15, 0.15, 0.2, 0.15, 0.1, 0.1]
            bgc_type = self.rng.choice(self.BGC_TYPES, p=weights)
        
        # Generate BGC ID
        bgc_id = f"BGC{self.rng.integers(1000000, 9999999)}"
        
        # Generate domain counts based on BGC type
        domain_counts = self._generate_domain_counts(bgc_type, is_antibiotic)
        
        # Generate compound class
        if is_antibiotic:
            compound_class = self.rng.choice(self.ANTIBIOTIC_CLASSES)
        else:
            compound_class = self.rng.choice(self.NON_ANTIBIOTIC_CLASSES)
        
        # Generate structural features
        bgc_length = int(self.rng.integers(10000, 100000))
        gene_count = int(self.rng.integers(5, 50))
        
        return {
            "mibig_accession": bgc_id,
            "biosyn_class": [bgc_type],
            "compounds": [{"compound": compound_class, "chem_acts": [compound_class]}],
            "organism_name": f"Synthetic organism {self.rng.integers(1, 1000)}",
            "loci": {
                "complete": "complete",
                "nucl_acc": [{"start": 1, "end": bgc_length}]
            },
            "genes": {"annotations": [{"id": f"gene_{i}"} for i in range(gene_count)]},
            "domains": domain_counts,
            "is_antibiotic": is_antibiotic
        }
    
    def _generate_domain_counts(
        self,
        bgc_type: str,
        is_antibiotic: bool
    ) -> Dict[str, int]:
        """Generate realistic domain counts based on BGC type."""
        import numpy as np
        
        domain_counts = {}
        
        # Base domain profiles for different BGC types
        if bgc_type == "NRPS":
            base_domains = ["AMP-binding", "Condensation", "PP-binding", "Epimerization"]
            counts = self.rng.poisson(5, len(base_domains))
        elif bgc_type == "PKS":
            base_domains = ["PKS_KS", "PKS_AT", "PP-binding", "KR", "DH", "ER"]
            counts = self.rng.poisson(4, len(base_domains))
        else:
            base_domains = self.rng.choice(self.DOMAIN_TYPES, size=4, replace=False)
            counts = self.rng.poisson(2, len(base_domains))
        
        for domain, count in zip(base_domains, counts):
            domain_counts[domain] = max(1, int(count))
        
        # Add some random domains
        extra_domains = self.rng.choice(
            [d for d in self.DOMAIN_TYPES if d not in base_domains],
            size=self.rng.integers(0, 4),
            replace=False
        )
        for domain in extra_domains:
            domain_counts[domain] = int(self.rng.integers(1, 3))
        
        return domain_counts
    
    def generate_dataset(
        self,
        n_samples: int = 1000,
        antibiotic_ratio: float = 0.3
    ) -> List[Dict]:
        """
        Generate a synthetic dataset.
        
        Args:
            n_samples: Number of samples to generate
            antibiotic_ratio: Proportion of antibiotic-producing BGCs
            
        Returns:
            List of synthetic BGC entries
        """
        dataset = []
        n_antibiotic = int(n_samples * antibiotic_ratio)
        
        # Generate antibiotic BGCs
        for _ in range(n_antibiotic):
            dataset.append(self.generate_bgc(is_antibiotic=True))
        
        # Generate non-antibiotic BGCs
        for _ in range(n_samples - n_antibiotic):
            dataset.append(self.generate_bgc(is_antibiotic=False))
        
        # Shuffle
        self.rng.shuffle(dataset)
        
        self.logger.info(
            f"Generated {n_samples} synthetic BGCs "
            f"({n_antibiotic} antibiotic, {n_samples - n_antibiotic} non-antibiotic)"
        )
        
        return dataset
    
    def save_dataset(
        self,
        dataset: List[Dict],
        output_dir: Union[str, Path]
    ) -> Path:
        """
        Save synthetic dataset to files.
        
        Args:
            dataset: List of BGC entries
            output_dir: Output directory
            
        Returns:
            Path to output directory
        """
        output_dir = Path(output_dir)
        ensure_dir(output_dir)
        
        for bgc in dataset:
            bgc_id = bgc["mibig_accession"]
            output_file = output_dir / f"{bgc_id}.json"
            
            with open(output_file, "w") as f:
                json.dump(bgc, f, indent=2)
        
        self.logger.info(f"Saved {len(dataset)} BGC files to {output_dir}")
        
        return output_dir


def download_mibig(
    version: str = "3.1",
    output_dir: str = "data/raw/mibig",
    force: bool = False
) -> Path:
    """
    Convenience function to download MIBiG data.
    
    Args:
        version: MIBiG version
        output_dir: Output directory
        force: Force re-download
        
    Returns:
        Path to extracted data
    """
    downloader = MIBiGDownloader(version=version, download_dir=output_dir)
    return downloader.download(force=force)
