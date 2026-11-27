"""Tests for CLI."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest


class TestCLI:
    def test_help(self):
        result = subprocess.run(
            [sys.executable, "cli.py", "--help"],
            capture_output=True, text=True,
        )
        assert result.returncode == 0
        assert "LLM-as-a-Judge" in result.stdout

    def test_subcommands_help(self):
        result = subprocess.run(
            [sys.executable, "cli.py", "run", "--help"],
            capture_output=True, text=True,
        )
        assert result.returncode == 0
        assert "--config" in result.stdout

    def test_run_missing_config(self, tmp_path, monkeypatch):
        """Test that run exits with error on missing config."""
        result = subprocess.run(
            [sys.executable, "cli.py", "run", "--config", "nonexistent.yaml"],
            capture_output=True, text=True,
        )
        assert result.returncode != 0
        assert "not found" in result.stderr.lower() or "missing" in result.stderr.lower()

    def test_human_subcommand_help(self):
        result = subprocess.run(
            [sys.executable, "cli.py", "human", "--help"],
            capture_output=True, text=True,
        )
        assert result.returncode == 0
        assert "--dataset" in result.stdout
