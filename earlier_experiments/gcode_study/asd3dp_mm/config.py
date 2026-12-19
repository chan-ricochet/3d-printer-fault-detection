"""Configuration loading and shared paths."""
from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path

import yaml

PACKAGE_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = PACKAGE_ROOT / "configs" / "default.yaml"


@dataclass
class Paths:
    release: Path
    work: Path
    repo: Path

    @property
    def ann(self) -> Path:
        return self.release / "annotations"

    @property
    def features(self) -> Path:
        return self.work / "features"

    @property
    def results(self) -> Path:
        return self.work / "results"

    @property
    def checks(self) -> Path:
        return self.work / "checks"


def load_config(path: str | os.PathLike | None = None) -> dict:
    with open(path or DEFAULT_CONFIG) as handle:
        cfg = yaml.safe_load(handle)
    env = {"release_root": "RELEASE_ROOT", "work_root": "WORK_ROOT", "repo_root": "REPO_ROOT"}
    for key, var in env.items():
        if os.environ.get(var):
            cfg["paths"][key] = os.environ[var]
    return cfg


def get_paths(cfg: dict) -> Paths:
    p = cfg["paths"]
    paths = Paths(Path(p["release_root"]), Path(p["work_root"]), Path(p["repo_root"]))
    for d in (paths.work, paths.features, paths.results, paths.checks):
        d.mkdir(parents=True, exist_ok=True)
    return paths


class CheckLog:
    """Collects pass/fail lines for one stage and writes them as JSON and text."""

    def __init__(self, paths: Paths, stage: str):
        self.path = paths.checks / f"{stage}.json"
        self.stage = stage
        self.rows: list[dict] = []

    def add(self, name: str, ok: bool | None, detail: str = "") -> bool | None:
        status = "PASS" if ok else ("WARN" if ok is None else "FAIL")
        self.rows.append({"check": name, "status": status, "detail": detail})
        print(f"[{self.stage}] {status:4s} {name}: {detail}")
        return ok

    @property
    def failed(self) -> bool:
        return any(r["status"] == "FAIL" for r in self.rows)

    def write(self) -> None:
        self.path.write_text(json.dumps({"stage": self.stage, "failed": self.failed,
                                         "checks": self.rows}, indent=2))
        print(f"[{self.stage}] wrote {self.path} ({'FAILED' if self.failed else 'all passed'})")
