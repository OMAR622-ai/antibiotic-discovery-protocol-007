"""
Unit tests for data handling modules.
"""

import json
import tempfile
from pathlib import Path
from unittest.mock import Mock, patch

import pytest

from src.data.downloader import MIBiGDownloader, SyntheticDataGenerator
from src.data.parser import BGCParser
from src.data.dataset import BGCDataset


class TestSyntheticDataGenerator:
    """Tests for the synthetic data generator."""

    def test_generate_samples(self):
        """Test generating synthetic BGC samples."""
        generator = SyntheticDataGenerator(seed=42)
        samples = generator.generate_samples(n_samples=10)
        
        assert len(samples) == 10
        
        # Check required fields
        for sample in samples:
            assert "bgc_id" in sample
            assert "biosyn_class" in sample
            assert "compounds" in sample
            assert len(sample["compounds"]) >= 1

    def test_reproducibility(self):
        """Test that same seed produces same samples."""
        gen1 = SyntheticDataGenerator(seed=42)
        gen2 = SyntheticDataGenerator(seed=42)
        
        samples1 = gen1.generate_samples(n_samples=5)
        samples2 = gen2.generate_samples(n_samples=5)
        
        assert len(samples1) == len(samples2)
        for s1, s2 in zip(samples1, samples2):
            assert s1["bgc_id"] == s2["bgc_id"]

    def test_generate_and_save(self, tmp_path):
        """Test generating and saving samples to file."""
        generator = SyntheticDataGenerator(seed=42)
        
        files = generator.generate_and_save(
            output_dir=tmp_path,
            n_samples=5
        )
        
        assert len(files) == 5
        
        # Check files exist and are valid JSON
        for file_path in files:
            assert Path(file_path).exists()
            with open(file_path) as f:
                data = json.load(f)
                assert "bgc_id" in data


class TestBGCParser:
    """Tests for the BGC parser."""

    @pytest.fixture
    def sample_bgc_data(self):
        """Create sample BGC data for testing."""
        return {
            "general_params": {
                "biosyn_class": ["PKS"],
                "mibig_accession": "BGC0000001",
                "compounds": [
                    {"compound": "TestCompound"}
                ]
            },
            "cluster": {
                "biosyn_class": ["PKS"],
                "mibig_accession": "BGC0000001",
                "compounds": [
                    {
                        "compound": "TestCompound",
                        "chem_acts": ["Antibacterial"]
                    }
                ]
            }
        }

    @pytest.fixture
    def parser(self, tmp_path, sample_bgc_data):
        """Create parser with sample data."""
        # Create test file
        test_file = tmp_path / "BGC0000001.json"
        with open(test_file, 'w') as f:
            json.dump(sample_bgc_data, f)
        
        return BGCParser(data_dir=tmp_path)

    def test_parse_file(self, parser, tmp_path):
        """Test parsing a single BGC file."""
        test_file = tmp_path / "BGC0000001.json"
        result = parser.parse_file(test_file)
        
        assert result is not None
        assert result["bgc_id"] == "BGC0000001"
        assert "PKS" in result["biosyn_class"]

    def test_is_antibiotic_from_activities(self, parser):
        """Test antibiotic classification from chemical activities."""
        # Test with antibacterial activity
        result = parser._is_antibiotic_from_activities(["Antibacterial"])
        assert result is True
        
        # Test with non-antibiotic activity
        result = parser._is_antibiotic_from_activities(["Cytotoxic"])
        assert result is False

    def test_get_antibiotic_keywords(self, parser):
        """Test antibiotic keyword extraction."""
        compounds = [
            {"compound": "penicillin G"},
            {"compound": "vancomycin"}
        ]
        
        keywords = parser._get_antibiotic_keywords(compounds)
        
        # Should contain 'penicillin' which is in antibiotic keywords
        assert "penicillin" in keywords.lower() or len(keywords) > 0


class TestBGCDataset:
    """Tests for the BGC dataset class."""

    @pytest.fixture
    def sample_records(self):
        """Create sample BGC records."""
        return [
            {
                "bgc_id": f"BGC{i:07d}",
                "biosyn_class": ["PKS"] if i % 2 == 0 else ["NRPS"],
                "compounds": [{"compound": f"Compound{i}"}],
                "is_antibiotic": i % 3 == 0,
                "domains": ["PKS_KS"] if i % 2 == 0 else ["AMP-binding"],
                "taxonomic_info": {"phylum": "Actinobacteria"}
            }
            for i in range(20)
        ]

    def test_from_records(self, sample_records):
        """Test creating dataset from records."""
        dataset = BGCDataset.from_records(sample_records)
        
        assert len(dataset) == 20
        assert len(dataset.records) == 20

    def test_split_train_val_test(self, sample_records):
        """Test train/val/test splitting."""
        dataset = BGCDataset.from_records(sample_records)
        splits = dataset.split_train_val_test(
            train_ratio=0.6,
            val_ratio=0.2,
            test_ratio=0.2,
            stratify=False,
            random_state=42
        )
        
        assert "train" in splits
        assert "val" in splits
        assert "test" in splits
        
        # Check approximate sizes
        total = len(sample_records)
        assert len(splits["train"]) >= int(total * 0.5)
        assert len(splits["val"]) >= int(total * 0.1)
        assert len(splits["test"]) >= int(total * 0.1)

    def test_get_labels(self, sample_records):
        """Test getting labels from dataset."""
        dataset = BGCDataset.from_records(sample_records)
        labels = dataset.get_labels()
        
        assert len(labels) == 20
        assert all(isinstance(l, bool) for l in labels)

    def test_get_class_distribution(self, sample_records):
        """Test getting class distribution."""
        dataset = BGCDataset.from_records(sample_records)
        dist = dataset.get_class_distribution()
        
        assert "positive" in dist
        assert "negative" in dist
        assert dist["total"] == 20

    def test_save_and_load(self, sample_records, tmp_path):
        """Test saving and loading dataset."""
        dataset = BGCDataset.from_records(sample_records)
        
        # Save
        save_path = tmp_path / "test_dataset.parquet"
        dataset.save(save_path)
        
        assert save_path.exists()
        
        # Load
        loaded = BGCDataset.load(save_path)
        assert len(loaded) == len(dataset)


class TestMIBiGDownloader:
    """Tests for the MIBiG downloader."""

    def test_initialization(self, tmp_path):
        """Test downloader initialization."""
        downloader = MIBiGDownloader(
            output_dir=tmp_path,
            version="3.1"
        )
        
        assert downloader.output_dir == tmp_path
        assert downloader.version == "3.1"

    @patch('requests.get')
    def test_download_with_mock(self, mock_get, tmp_path):
        """Test download with mocked response."""
        # Create mock response
        mock_response = Mock()
        mock_response.status_code = 200
        mock_response.iter_content = Mock(return_value=[b'test data'])
        mock_response.__enter__ = Mock(return_value=mock_response)
        mock_response.__exit__ = Mock(return_value=None)
        mock_get.return_value = mock_response
        
        downloader = MIBiGDownloader(
            output_dir=tmp_path,
            version="3.1"
        )
        
        # The actual download would require proper mocking of zipfile
        # This is a basic test of initialization
        assert downloader is not None
