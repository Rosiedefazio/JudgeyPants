"""Tests for dataset loading."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

import pytest

from evaluation.dataset import load_dataset, load_human_ratings


class TestLoadDataset:
    def test_load_sample_items(self):
        items = load_dataset("tests/fixtures/sample_items.jsonl")
        assert len(items) == 5
        assert items[0]["id"] == "item_1"
        assert items[0]["context"] == "What is the capital of France?"
        assert items[0]["text"] == "The capital of France is Paris."

    def test_missing_file_raises(self):
        with pytest.raises(FileNotFoundError):
            load_dataset("nonexistent.jsonl")

    def test_auto_id_assignment(self):
        with tempfile.NamedTemporaryFile(mode="w", suffix=".jsonl", delete=False) as f:
            f.write('{"context": "Q", "text": "A"}\n')
            f.write('{"context": "Q2", "text": "A2"}\n')
            f.flush()
            items = load_dataset(f.name)
            assert items[0]["id"] == "item_1"
            assert items[1]["id"] == "item_2"
        Path(f.name).unlink()

    def test_missing_required_field_raises(self):
        with tempfile.NamedTemporaryFile(mode="w", suffix=".jsonl", delete=False) as f:
            f.write('{"id": "test"}\n')  # Missing context and text
            f.flush()
            with pytest.raises(ValueError, match="Missing 'context' or 'text'"):
                load_dataset(f.name)
        Path(f.name).unlink()

    def test_invalid_json_raises(self):
        with tempfile.NamedTemporaryFile(mode="w", suffix=".jsonl", delete=False) as f:
            f.write("not json\n")
            f.flush()
            with pytest.raises(ValueError, match="Invalid JSON"):
                load_dataset(f.name)
        Path(f.name).unlink()

    def test_empty_lines_skipped(self):
        with tempfile.NamedTemporaryFile(mode="w", suffix=".jsonl", delete=False) as f:
            f.write('{"context": "Q", "text": "A"}\n\n\n')
            f.flush()
            items = load_dataset(f.name)
            assert len(items) == 1
        Path(f.name).unlink()


class TestLoadHumanRatings:
    def test_load_ratings(self):
        ratings = load_human_ratings("tests/fixtures/human_ratings.jsonl")
        assert len(ratings) == 15
        assert ratings[0]["item_id"] == "item_1"
        assert ratings[0]["rater_id"] == "rater_1"
        assert ratings[0]["score"] == 5

    def test_missing_file_raises(self):
        with pytest.raises(FileNotFoundError):
            load_human_ratings("nonexistent.jsonl")

    def test_default_comments(self):
        with tempfile.NamedTemporaryFile(mode="w", suffix=".jsonl", delete=False) as f:
            f.write('{"item_id": "test", "rater_id": "r1", "score": 4}\n')
            f.flush()
            ratings = load_human_ratings(f.name)
            assert ratings[0]["comments"] == ""
        Path(f.name).unlink()
