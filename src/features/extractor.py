"""
Feature Extraction Module

Extracts features from Biosynthetic Gene Clusters for antibiotic prediction.
"""

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple, Union

import numpy as np
import pandas as pd
from sklearn.preprocessing import OneHotEncoder, LabelEncoder

from src.utils.logger import get_logger, LoggerMixin
from src.utils.helpers import ensure_dir

logger = get_logger(__name__)


class BGCFeatureExtractor(LoggerMixin):
    """
    Feature extractor for Biosynthetic Gene Clusters.
    
    Extracts multiple feature types:
    - BGC type features (one-hot encoded)
    - Protein domain features (counts)
    - Structural features (length, gene count, etc.)
    - Taxonomic features (organism information)
    """
    
    # Standard BGC types for one-hot encoding
    STANDARD_BGC_TYPES = [
        "NRPS", "PKS", "PKS-NRPS_Hybrids", "RiPP", 
        "Terpene", "Saccharide", "Alkaloid", "Other"
    ]
    
    # Important protein domains for antibiotic BGCs
    IMPORTANT_DOMAINS = [
        "AMP-binding", "Condensation", "PKS_KS", "PKS_AT", "PP-binding",
        "Thioesterase", "Epimerization", "NAD_binding", "Methyltransf",
        "KR", "DH", "ER", "Aminotran", "Oxidored", "PCP", "A-domain",
        "C-domain", "E-domain", "TE-domain", "TD-domain", "Heterocyclization"
    ]
    
    def __init__(
        self,
        bgc_types: Optional[List[str]] = None,
        include_domains: bool = True,
        include_structural: bool = True,
        include_taxonomic: bool = True,
        min_domain_count: int = 5,
        max_domain_features: int = 500
    ):
        """
        Initialize feature extractor.
        
        Args:
            bgc_types: List of BGC types for encoding (uses standard if None)
            include_domains: Whether to include domain features
            include_structural: Whether to include structural features
            include_taxonomic: Whether to include taxonomic features
            min_domain_count: Minimum domain occurrences to include
            max_domain_features: Maximum number of domain features
        """
        self.bgc_types = bgc_types or self.STANDARD_BGC_TYPES
        self.include_domains = include_domains
        self.include_structural = include_structural
        self.include_taxonomic = include_taxonomic
        self.min_domain_count = min_domain_count
        self.max_domain_features = max_domain_features
        
        # Encoders (fitted during transform)
        self._bgc_type_encoder = None
        self._taxonomy_encoder = None
        self._domain_vocabulary = None
        self._is_fitted = False
        
        self.logger.info(
            f"Initialized feature extractor with "
            f"domains={include_domains}, structural={include_structural}, "
            f"taxonomic={include_taxonomic}"
        )
    
    def fit(self, bgc_data: List[Dict]) -> "BGCFeatureExtractor":
        """
        Fit the feature extractor on BGC data.
        
        Args:
            bgc_data: List of parsed BGC dictionaries
            
        Returns:
            Self
        """
        self.logger.info(f"Fitting feature extractor on {len(bgc_data)} BGCs")
        
        # Fit BGC type encoder
        self._bgc_type_encoder = OneHotEncoder(
            categories=[self.bgc_types],
            sparse_output=False,
            handle_unknown="ignore"
        )
        bgc_types = [[bgc.get("bgc_types", ["Other"])[0]] for bgc in bgc_data]
        self._bgc_type_encoder.fit(bgc_types)
        
        # Build domain vocabulary
        if self.include_domains:
            self._build_domain_vocabulary(bgc_data)
        
        # Fit taxonomy encoder
        if self.include_taxonomic:
            self._fit_taxonomy_encoder(bgc_data)
        
        self._is_fitted = True
        self.logger.info("Feature extractor fitted successfully")
        
        return self
    
    def _build_domain_vocabulary(self, bgc_data: List[Dict]) -> None:
        """Build vocabulary of protein domains."""
        domain_counts = {}
        
        for bgc in bgc_data:
            domains = bgc.get("domains", {})
            for domain in domains:
                domain_counts[domain] = domain_counts.get(domain, 0) + 1
        
        # Filter by minimum count
        filtered_domains = [
            d for d, c in domain_counts.items()
            if c >= self.min_domain_count
        ]
        
        # Sort by frequency and limit
        sorted_domains = sorted(
            filtered_domains,
            key=lambda d: domain_counts[d],
            reverse=True
        )[:self.max_domain_features]
        
        # Add important domains that may have been filtered
        for domain in self.IMPORTANT_DOMAINS:
            if domain not in sorted_domains and domain in domain_counts:
                sorted_domains.append(domain)
        
        self._domain_vocabulary = sorted_domains
        self.logger.info(f"Built domain vocabulary with {len(sorted_domains)} domains")
    
    def _fit_taxonomy_encoder(self, bgc_data: List[Dict]) -> None:
        """Fit taxonomy encoder."""
        organisms = []
        for bgc in bgc_data:
            org = bgc.get("organism", {}).get("name", "Unknown")
            # Extract phylum or higher level taxonomy
            org_parts = org.split()
            if org_parts:
                organisms.append(org_parts[0])  # Use genus
            else:
                organisms.append("Unknown")
        
        self._taxonomy_encoder = LabelEncoder()
        self._taxonomy_encoder.fit(organisms)
    
    def transform(self, bgc_data: List[Dict]) -> pd.DataFrame:
        """
        Transform BGC data to feature matrix.
        
        Args:
            bgc_data: List of parsed BGC dictionaries
            
        Returns:
            DataFrame with extracted features
        """
        if not self._is_fitted:
            self.fit(bgc_data)
        
        self.logger.info(f"Transforming {len(bgc_data)} BGCs to features")
        
        features_list = []
        
        for bgc in bgc_data:
            features = {}
            
            # BGC type features
            bgc_type_features = self._extract_bgc_type_features(bgc)
            features.update(bgc_type_features)
            
            # Domain features
            if self.include_domains:
                domain_features = self._extract_domain_features(bgc)
                features.update(domain_features)
            
            # Structural features
            if self.include_structural:
                structural_features = self._extract_structural_features(bgc)
                features.update(structural_features)
            
            # Taxonomic features
            if self.include_taxonomic:
                taxonomic_features = self._extract_taxonomic_features(bgc)
                features.update(taxonomic_features)
            
            # Add metadata (not features)
            features["bgc_id"] = bgc.get("bgc_id", "unknown")
            features["is_antibiotic"] = bgc.get("is_antibiotic", False)
            
            features_list.append(features)
        
        df = pd.DataFrame(features_list)
        
        # Ensure consistent column order
        feature_cols = self.get_feature_names()
        meta_cols = ["bgc_id", "is_antibiotic"]
        
        # Fill missing columns with 0
        for col in feature_cols:
            if col not in df.columns:
                df[col] = 0
        
        # Reorder columns
        all_cols = feature_cols + [c for c in meta_cols if c in df.columns]
        df = df[all_cols]
        
        self.logger.info(f"Extracted {len(feature_cols)} features")
        
        return df
    
    def fit_transform(self, bgc_data: List[Dict]) -> pd.DataFrame:
        """
        Fit and transform in one step.
        
        Args:
            bgc_data: List of parsed BGC dictionaries
            
        Returns:
            DataFrame with extracted features
        """
        self.fit(bgc_data)
        return self.transform(bgc_data)
    
    def _extract_bgc_type_features(self, bgc: Dict) -> Dict[str, float]:
        """Extract BGC type one-hot features."""
        features = {}
        
        bgc_types = bgc.get("bgc_types", ["Other"])
        primary_type = bgc_types[0] if bgc_types else "Other"
        
        # One-hot encode
        encoded = self._bgc_type_encoder.transform([[primary_type]])
        
        for i, bgc_type in enumerate(self.bgc_types):
            features[f"bgc_type_{bgc_type}"] = encoded[0, i]
        
        # Multi-hot for all types
        for bgc_type in self.bgc_types:
            features[f"has_type_{bgc_type}"] = 1.0 if bgc_type in bgc_types else 0.0
        
        return features
    
    def _extract_domain_features(self, bgc: Dict) -> Dict[str, int]:
        """Extract protein domain count features."""
        features = {}
        
        domains = bgc.get("domains", {})
        
        # Count features for vocabulary domains
        for domain in self._domain_vocabulary:
            features[f"domain_{domain}"] = domains.get(domain, 0)
        
        # Aggregate features
        total_domains = sum(domains.values())
        unique_domains = len(domains)
        
        features["total_domain_count"] = total_domains
        features["unique_domain_count"] = unique_domains
        
        # Domain diversity
        if total_domains > 0:
            features["domain_diversity"] = unique_domains / total_domains
        else:
            features["domain_diversity"] = 0.0
        
        return features
    
    def _extract_structural_features(self, bgc: Dict) -> Dict[str, float]:
        """Extract structural features."""
        features = {}
        
        # Locus info
        locus = bgc.get("locus_info", {})
        bgc_length = locus.get("length", 0)
        
        features["bgc_length"] = bgc_length
        features["bgc_length_log"] = np.log1p(bgc_length)
        
        # Gene info
        genes = bgc.get("genes", [])
        n_genes = len(genes)
        
        features["gene_count"] = n_genes
        features["gene_count_log"] = np.log1p(n_genes)
        
        # Derived features
        if bgc_length > 0 and n_genes > 0:
            features["avg_gene_length"] = bgc_length / n_genes
            features["gene_density"] = n_genes / (bgc_length / 1000)  # genes per kb
        else:
            features["avg_gene_length"] = 0
            features["gene_density"] = 0
        
        # Domain density
        domains = bgc.get("domains", {})
        total_domains = sum(domains.values())
        
        if bgc_length > 0:
            features["domain_density"] = total_domains / (bgc_length / 1000)
        else:
            features["domain_density"] = 0
        
        # Compound count
        compounds = bgc.get("compounds", [])
        features["compound_count"] = len(compounds)
        
        return features
    
    def _extract_taxonomic_features(self, bgc: Dict) -> Dict[str, float]:
        """Extract taxonomic features."""
        features = {}
        
        organism = bgc.get("organism", {}).get("name", "Unknown")
        org_parts = organism.split()
        genus = org_parts[0] if org_parts else "Unknown"
        
        # Encode genus
        try:
            genus_encoded = self._taxonomy_encoder.transform([genus])[0]
        except ValueError:
            genus_encoded = -1  # Unknown
        
        features["taxonomy_genus_encoded"] = genus_encoded
        
        # Binary features for common antibiotic-producing genera
        known_producers = {
            "Streptomyces", "Bacillus", "Pseudomonas", "Actinomyces",
            "Nocardia", "Micromonospora", "Amycolatopsis"
        }
        
        for producer in known_producers:
            features[f"is_{producer.lower()}"] = 1.0 if genus == producer else 0.0
        
        features["is_known_producer"] = 1.0 if genus in known_producers else 0.0
        
        return features
    
    def get_feature_names(self) -> List[str]:
        """
        Get list of all feature names.
        
        Returns:
            List of feature names
        """
        feature_names = []
        
        # BGC type features
        for bgc_type in self.bgc_types:
            feature_names.append(f"bgc_type_{bgc_type}")
            feature_names.append(f"has_type_{bgc_type}")
        
        # Domain features
        if self.include_domains and self._domain_vocabulary:
            for domain in self._domain_vocabulary:
                feature_names.append(f"domain_{domain}")
            feature_names.extend([
                "total_domain_count",
                "unique_domain_count",
                "domain_diversity"
            ])
        
        # Structural features
        if self.include_structural:
            feature_names.extend([
                "bgc_length",
                "bgc_length_log",
                "gene_count",
                "gene_count_log",
                "avg_gene_length",
                "gene_density",
                "domain_density",
                "compound_count"
            ])
        
        # Taxonomic features
        if self.include_taxonomic:
            feature_names.append("taxonomy_genus_encoded")
            known_producers = [
                "streptomyces", "bacillus", "pseudomonas", "actinomyces",
                "nocardia", "micromonospora", "amycolatopsis"
            ]
            for producer in known_producers:
                feature_names.append(f"is_{producer}")
            feature_names.append("is_known_producer")
        
        return feature_names
    
    def save(self, output_path: Union[str, Path]) -> Path:
        """
        Save feature extractor configuration.
        
        Args:
            output_path: Output file path
            
        Returns:
            Path to saved file
        """
        output_path = Path(output_path)
        ensure_dir(output_path.parent)
        
        config = {
            "bgc_types": self.bgc_types,
            "include_domains": self.include_domains,
            "include_structural": self.include_structural,
            "include_taxonomic": self.include_taxonomic,
            "min_domain_count": self.min_domain_count,
            "max_domain_features": self.max_domain_features,
            "domain_vocabulary": self._domain_vocabulary,
            "feature_names": self.get_feature_names(),
            "is_fitted": self._is_fitted
        }
        
        # Save taxonomy encoder classes if fitted
        if self._taxonomy_encoder is not None:
            config["taxonomy_classes"] = self._taxonomy_encoder.classes_.tolist()
        
        with open(output_path, "w") as f:
            json.dump(config, f, indent=2)
        
        self.logger.info(f"Saved feature extractor to {output_path}")
        
        return output_path
    
    @classmethod
    def load(cls, config_path: Union[str, Path]) -> "BGCFeatureExtractor":
        """
        Load feature extractor from configuration.
        
        Args:
            config_path: Path to configuration file
            
        Returns:
            Loaded feature extractor
        """
        with open(config_path, "r") as f:
            config = json.load(f)
        
        extractor = cls(
            bgc_types=config["bgc_types"],
            include_domains=config["include_domains"],
            include_structural=config["include_structural"],
            include_taxonomic=config["include_taxonomic"],
            min_domain_count=config["min_domain_count"],
            max_domain_features=config["max_domain_features"]
        )
        
        extractor._domain_vocabulary = config.get("domain_vocabulary")
        extractor._is_fitted = config.get("is_fitted", False)
        
        # Restore BGC type encoder
        extractor._bgc_type_encoder = OneHotEncoder(
            categories=[config["bgc_types"]],
            sparse_output=False,
            handle_unknown="ignore"
        )
        extractor._bgc_type_encoder.fit([[t] for t in config["bgc_types"]])
        
        # Restore taxonomy encoder
        if "taxonomy_classes" in config:
            extractor._taxonomy_encoder = LabelEncoder()
            extractor._taxonomy_encoder.classes_ = np.array(config["taxonomy_classes"])
        
        logger.info(f"Loaded feature extractor from {config_path}")
        
        return extractor


def extract_features(
    bgc_data: List[Dict],
    output_path: Optional[Union[str, Path]] = None,
    **kwargs
) -> pd.DataFrame:
    """
    Convenience function to extract features from BGC data.
    
    Args:
        bgc_data: List of parsed BGC dictionaries
        output_path: Optional path to save features
        **kwargs: Additional arguments for BGCFeatureExtractor
        
    Returns:
        DataFrame with extracted features
    """
    extractor = BGCFeatureExtractor(**kwargs)
    features_df = extractor.fit_transform(bgc_data)
    
    if output_path:
        output_path = Path(output_path)
        features_df.to_parquet(output_path, index=False)
        
        # Save extractor config
        config_path = output_path.parent / "feature_config.json"
        extractor.save(config_path)
    
    return features_df
