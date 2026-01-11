"""
BGC Data Parser

Parses Biosynthetic Gene Cluster data from various formats.
"""

import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple, Union

import pandas as pd

from src.utils.logger import get_logger, LoggerMixin
from src.utils.helpers import ensure_dir

logger = get_logger(__name__)


class BGCParser(LoggerMixin):
    """
    Parser for Biosynthetic Gene Cluster data.
    
    Handles parsing of MIBiG JSON files and extraction of relevant
    biological annotations.
    """
    
    # Known antibiotic-related compound activities
    ANTIBIOTIC_ACTIVITIES = {
        "antibacterial",
        "antifungal",
        "antibiotic",
        "bacteriocin",
        "antimicrobial",
        "cytotoxic",
        "antitumor",
        "antiviral"
    }
    
    # BGC type mappings for standardization
    BGC_TYPE_MAPPING = {
        "nrps": "NRPS",
        "polyketide": "PKS",
        "pks": "PKS",
        "t1pks": "PKS",
        "t2pks": "PKS",
        "t3pks": "PKS",
        "transatpks": "PKS",
        "ripp": "RiPP",
        "ribosomal": "RiPP",
        "lanthipeptide": "RiPP",
        "bacteriocin": "RiPP",
        "terpene": "Terpene",
        "saccharide": "Saccharide",
        "alkaloid": "Alkaloid",
        "other": "Other"
    }
    
    def __init__(self):
        """Initialize BGC parser."""
        self.logger.info("Initialized BGC parser")
    
    def parse_bgc_file(self, file_path: Union[str, Path]) -> Dict[str, Any]:
        """
        Parse a single BGC JSON file.
        
        Args:
            file_path: Path to BGC JSON file
            
        Returns:
            Parsed BGC data dictionary
        """
        file_path = Path(file_path)
        
        with open(file_path, "r") as f:
            raw_data = json.load(f)
        
        # Handle nested structure
        if "cluster" in raw_data:
            raw_data = raw_data["cluster"]
        
        return self._standardize_bgc_data(raw_data)
    
    def _standardize_bgc_data(self, raw_data: Dict) -> Dict[str, Any]:
        """
        Standardize BGC data structure.
        
        Args:
            raw_data: Raw BGC data
            
        Returns:
            Standardized BGC data
        """
        standardized = {
            "bgc_id": raw_data.get("mibig_accession", "unknown"),
            "organism": self._extract_organism(raw_data),
            "bgc_types": self._extract_bgc_types(raw_data),
            "compounds": self._extract_compounds(raw_data),
            "genes": self._extract_genes(raw_data),
            "domains": self._extract_domains(raw_data),
            "locus_info": self._extract_locus_info(raw_data),
            "is_antibiotic": self._classify_antibiotic(raw_data),
            "raw_data": raw_data
        }
        
        return standardized
    
    def _extract_organism(self, data: Dict) -> Dict[str, str]:
        """Extract organism information."""
        return {
            "name": data.get("organism_name", "Unknown"),
            "ncbi_tax_id": str(data.get("ncbi_tax_id", "")),
        }
    
    def _extract_bgc_types(self, data: Dict) -> List[str]:
        """Extract and standardize BGC types."""
        raw_types = data.get("biosyn_class", [])
        
        if isinstance(raw_types, str):
            raw_types = [raw_types]
        
        standardized_types = []
        for raw_type in raw_types:
            normalized = raw_type.lower().replace(" ", "").replace("-", "")
            
            for pattern, standard in self.BGC_TYPE_MAPPING.items():
                if pattern in normalized:
                    standardized_types.append(standard)
                    break
            else:
                standardized_types.append("Other")
        
        return list(set(standardized_types)) or ["Other"]
    
    def _extract_compounds(self, data: Dict) -> List[Dict]:
        """Extract compound information."""
        compounds = []
        
        for compound in data.get("compounds", []):
            compound_info = {
                "name": compound.get("compound", "Unknown"),
                "activities": [],
                "classes": []
            }
            
            # Extract chemical activities
            activities = compound.get("chem_acts", [])
            if isinstance(activities, list):
                for act in activities:
                    if isinstance(act, dict):
                        compound_info["activities"].append(act.get("activity", ""))
                    else:
                        compound_info["activities"].append(str(act))
            
            # Extract chemical classes
            chem_class = compound.get("chem_struct", {})
            if isinstance(chem_class, dict):
                compound_info["classes"].append(chem_class.get("class", ""))
            
            compounds.append(compound_info)
        
        return compounds
    
    def _extract_genes(self, data: Dict) -> List[Dict]:
        """Extract gene information."""
        genes = []
        
        genes_data = data.get("genes", {})
        annotations = genes_data.get("annotations", [])
        
        for gene in annotations:
            gene_info = {
                "id": gene.get("id", ""),
                "name": gene.get("name", ""),
                "product": gene.get("product", ""),
                "functions": []
            }
            
            # Extract gene functions
            functions = gene.get("functions", [])
            for func in functions:
                if isinstance(func, dict):
                    gene_info["functions"].append(func.get("category", ""))
                else:
                    gene_info["functions"].append(str(func))
            
            genes.append(gene_info)
        
        return genes
    
    def _extract_domains(self, data: Dict) -> Dict[str, int]:
        """
        Extract protein domain counts.
        
        In real scenarios, this would come from HMMER/Pfam analysis.
        For MIBiG data, we extract from module information.
        """
        domain_counts = {}
        
        # Extract from nrps/pks module information
        modules = data.get("nrps", {}).get("modules", [])
        modules.extend(data.get("polyketide", {}).get("modules", []))
        
        for module in modules:
            domains = module.get("domains", [])
            for domain in domains:
                domain_type = domain.get("domain_type", "unknown")
                domain_counts[domain_type] = domain_counts.get(domain_type, 0) + 1
        
        # If domains are directly provided (synthetic data)
        if "domains" in data and isinstance(data["domains"], dict):
            domain_counts.update(data["domains"])
        
        return domain_counts
    
    def _extract_locus_info(self, data: Dict) -> Dict[str, Any]:
        """Extract genomic locus information."""
        loci = data.get("loci", {})
        
        # Calculate BGC length
        bgc_length = 0
        nucl_accs = loci.get("nucl_acc", [])
        for acc in nucl_accs:
            start = acc.get("start", 0)
            end = acc.get("end", 0)
            if end > start:
                bgc_length = max(bgc_length, end - start)
        
        return {
            "complete": loci.get("complete", "unknown"),
            "length": bgc_length,
            "accession": loci.get("accession", "")
        }
    
    def _classify_antibiotic(self, data: Dict) -> bool:
        """
        Classify whether BGC produces antibiotic compounds.
        
        Args:
            data: BGC data
            
        Returns:
            True if BGC is likely antibiotic-producing
        """
        # Check if already labeled
        if "is_antibiotic" in data:
            return data["is_antibiotic"]
        
        # Check compound activities
        compounds = data.get("compounds", [])
        for compound in compounds:
            activities = compound.get("chem_acts", [])
            for activity in activities:
                if isinstance(activity, dict):
                    activity_str = activity.get("activity", "").lower()
                else:
                    activity_str = str(activity).lower()
                
                if any(ab in activity_str for ab in self.ANTIBIOTIC_ACTIVITIES):
                    return True
        
        return False
    
    def parse_directory(
        self,
        data_dir: Union[str, Path],
        pattern: str = "*.json"
    ) -> List[Dict]:
        """
        Parse all BGC files in a directory.
        
        Args:
            data_dir: Directory containing BGC files
            pattern: File pattern to match
            
        Returns:
            List of parsed BGC data
        """
        data_dir = Path(data_dir)
        bgc_files = list(data_dir.rglob(pattern))
        
        self.logger.info(f"Parsing {len(bgc_files)} BGC files from {data_dir}")
        
        parsed_data = []
        errors = []
        
        for file_path in bgc_files:
            try:
                bgc_data = self.parse_bgc_file(file_path)
                parsed_data.append(bgc_data)
            except Exception as e:
                errors.append((file_path, str(e)))
                self.logger.warning(f"Failed to parse {file_path}: {e}")
        
        if errors:
            self.logger.warning(f"Failed to parse {len(errors)} files")
        
        self.logger.info(f"Successfully parsed {len(parsed_data)} BGC entries")
        
        return parsed_data
    
    def to_dataframe(self, bgc_list: List[Dict]) -> pd.DataFrame:
        """
        Convert parsed BGC data to pandas DataFrame.
        
        Args:
            bgc_list: List of parsed BGC data
            
        Returns:
            DataFrame with BGC information
        """
        records = []
        
        for bgc in bgc_list:
            record = {
                "bgc_id": bgc["bgc_id"],
                "organism": bgc["organism"]["name"],
                "bgc_type": bgc["bgc_types"][0] if bgc["bgc_types"] else "Other",
                "bgc_types_all": "|".join(bgc["bgc_types"]),
                "n_compounds": len(bgc["compounds"]),
                "n_genes": len(bgc["genes"]),
                "bgc_length": bgc["locus_info"]["length"],
                "is_antibiotic": bgc["is_antibiotic"],
                "n_domains": sum(bgc["domains"].values()) if bgc["domains"] else 0
            }
            
            # Add compound names
            compound_names = [c["name"] for c in bgc["compounds"]]
            record["compound_names"] = "|".join(compound_names)
            
            # Add domain counts as separate columns
            for domain, count in bgc["domains"].items():
                record[f"domain_{domain}"] = count
            
            records.append(record)
        
        df = pd.DataFrame(records)
        
        # Fill missing domain columns with 0
        domain_cols = [c for c in df.columns if c.startswith("domain_")]
        df[domain_cols] = df[domain_cols].fillna(0).astype(int)
        
        return df
    
    def save_parsed_data(
        self,
        bgc_list: List[Dict],
        output_path: Union[str, Path],
        format: str = "json"
    ) -> Path:
        """
        Save parsed BGC data.
        
        Args:
            bgc_list: List of parsed BGC data
            output_path: Output file path
            format: Output format (json, csv, parquet)
            
        Returns:
            Path to saved file
        """
        output_path = Path(output_path)
        ensure_dir(output_path.parent)
        
        if format == "json":
            # Remove raw_data to reduce file size
            clean_list = []
            for bgc in bgc_list:
                clean_bgc = {k: v for k, v in bgc.items() if k != "raw_data"}
                clean_list.append(clean_bgc)
            
            with open(output_path, "w") as f:
                json.dump(clean_list, f, indent=2)
                
        elif format == "csv":
            df = self.to_dataframe(bgc_list)
            df.to_csv(output_path, index=False)
            
        elif format == "parquet":
            df = self.to_dataframe(bgc_list)
            df.to_parquet(output_path, index=False)
            
        else:
            raise ValueError(f"Unknown format: {format}")
        
        self.logger.info(f"Saved parsed data to {output_path}")
        
        return output_path


def parse_mibig_data(
    data_dir: Union[str, Path],
    output_path: Optional[Union[str, Path]] = None
) -> List[Dict]:
    """
    Convenience function to parse MIBiG data.
    
    Args:
        data_dir: Directory containing MIBiG data
        output_path: Optional path to save parsed data
        
    Returns:
        List of parsed BGC data
    """
    parser = BGCParser()
    parsed_data = parser.parse_directory(data_dir)
    
    if output_path:
        parser.save_parsed_data(parsed_data, output_path)
    
    return parsed_data
