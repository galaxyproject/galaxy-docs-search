"""Unit tests for GTN frontmatter metadata extraction and manifest gtn_commit."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

from pipelines.gtn import extract_gtn_metadata
from retrieval import manifest as manifest_mod
from scripts.write_manifest import detect_gtn_commit


SAMPLE_TUTORIAL = """---
layout: tutorial_hands_on
title: Quality Control
questions:
  - How do I inspect read quality with {% tool [FastQC](fastqc) %}?
  - When should I trim adapters with Cutadapt?
objectives:
  - Run FastQC and interpret per-base quality plots
  - Trim low-quality ends using Cutadapt
key_points:
  - Always check raw reads before downstream alignment
  - MultiQC aggregates FastQC and Cutadapt reports
---

# Introduction

Body text here.
"""


def test_extract_gtn_metadata_parses_frontmatter_and_path():
    meta = extract_gtn_metadata(
        "/srv/training-material/topics/sequence-analysis/tutorials/quality-control/tutorial.md",
        SAMPLE_TUTORIAL,
    )
    assert meta["topic"] == "sequence-analysis"
    assert meta["tutorial"] == "quality-control"
    assert meta["title"] == "Quality Control"
    assert "Run FastQC" in meta["objectives"]
    assert "trim adapters with Cutadapt" in meta["questions"]
    assert "{%" not in meta["questions"]
    assert "MultiQC aggregates" in meta["key_points"]
    assert "Objectives:" in meta["about"]
    assert "Questions:" in meta["about"]
    assert "Key points:" in meta["about"]
    assert all(isinstance(v, str) and v for v in meta.values())


def test_extract_gtn_metadata_handles_missing_or_malformed_frontmatter():
    no_fm = extract_gtn_metadata(
        "topics/microbiome/tutorials/taxonomic-profiling/tutorial.md",
        "# Just a heading\nNo frontmatter here.",
    )
    assert no_fm == {"topic": "microbiome", "tutorial": "taxonomic-profiling"}

    bad_yaml = extract_gtn_metadata(
        "topics/microbiome/tutorials/taxonomic-profiling/tutorial.md",
        "---\ntitle: [unterminated\n---\nBody",
    )
    assert bad_yaml == {"topic": "microbiome", "tutorial": "taxonomic-profiling"}


def test_detect_gtn_commit_and_manifest_roundtrip(tmp_path: Path):
    repo = tmp_path / "training-material"
    topics = repo / "topics"
    topics.mkdir(parents=True)
    subprocess.run(["git", "init", str(repo)], check=True, capture_output=True)
    subprocess.run(
        ["git", "-C", str(repo), "config", "user.email", "test@example.org"],
        check=True,
        capture_output=True,
    )
    subprocess.run(
        ["git", "-C", str(repo), "config", "user.name", "Tester"],
        check=True,
        capture_output=True,
    )
    (topics / "placeholder.txt").write_text("ok\n")
    subprocess.run(["git", "-C", str(repo), "add", "."], check=True, capture_output=True)
    subprocess.run(["git", "-C", str(repo), "commit", "-m", "init"], check=True, capture_output=True)

    sha = detect_gtn_commit(topics)
    assert sha is not None and len(sha) == 40
    assert detect_gtn_commit(repo) == sha

    emb_dir = tmp_path / "embeddings"
    emb_dir.mkdir()
    (emb_dir / "manifest.json").write_text(
        json.dumps(
            {
                "model": "test-model",
                "embeddings_base_url": "http://stub",
                "built_at": "2026-12-14T00:00:00Z",
                "gtn_commit": sha,
                "collections": {},
            }
        )
    )
    loaded = manifest_mod.load(emb_dir)
    assert loaded is not None
    assert loaded.gtn_commit == sha
