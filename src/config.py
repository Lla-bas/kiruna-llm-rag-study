"""Load central configuration from config.yaml.

All modules read parameters from here so the team uses the same values
and results stay comparable.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import yaml


@dataclass(frozen=True)
class ModelsConfig:
    llm: str
    embedder: str


@dataclass(frozen=True)
class ChunkConfig:
    size: int
    overlap: int


@dataclass(frozen=True)
class RetrievalConfig:
    top_k: int


@dataclass(frozen=True)
class LLMConfig:
    temperature: float


@dataclass(frozen=True)
class CollectionConfig:
    name: str
    dir: str


@dataclass(frozen=True)
class PathsConfig:
    data_dir: str
    questions_dir: str
    results_dir: str
    cache_dir: str
    report_dir: str


@dataclass(frozen=True)
class Settings:
    models: ModelsConfig
    chunk: ChunkConfig
    retrieval: RetrievalConfig
    llm: LLMConfig
    paths: PathsConfig
    collections: list[CollectionConfig]


def load_config(config_path: str | Path = "config.yaml") -> Settings:
    """Read config.yaml and return a Settings object."""
    with open(config_path, "r", encoding="utf-8") as f:
        raw = yaml.safe_load(f)

    return Settings(
        models=ModelsConfig(
            llm=raw["models"]["llm"],
            embedder=raw["models"]["embedder"],
        ),
        chunk=ChunkConfig(
            size=raw["chunk"]["size"],
            overlap=raw["chunk"]["overlap"],
        ),
        retrieval=RetrievalConfig(
            top_k=raw["retrieval"]["top_k"],
        ),
        llm=LLMConfig(
            temperature=raw["llm"]["temperature"],
        ),
        paths=PathsConfig(
            data_dir=raw["paths"]["data_dir"],
            questions_dir=raw["paths"]["questions_dir"],
            results_dir=raw["paths"]["results_dir"],
            cache_dir=raw["paths"]["cache_dir"],
            report_dir=raw["paths"]["report_dir"],
        ),
        collections=[
            CollectionConfig(name=c["name"], dir=c["dir"])
            for c in raw["collections"]
        ],
    )


SETTINGS = load_config()
