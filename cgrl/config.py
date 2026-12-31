"""Load and validate the YAML configs in ``configs/``.

Every run records ``config_hash()`` so results can be traced to the exact configs.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import yaml

CONFIG_DIR = Path(__file__).resolve().parent.parent / "configs"
CONFIG_FILES = ("families", "protocols", "ppo", "methods")


def load_configs(config_dir: Path | str = CONFIG_DIR) -> dict[str, Any]:
    config_dir = Path(config_dir)
    cfg = {}
    for name in CONFIG_FILES:
        with open(config_dir / f"{name}.yaml", encoding="utf-8") as f:
            cfg[name] = yaml.safe_load(f)
    apply_frozen_pilot(cfg, config_dir)
    apply_frozen_g(cfg, config_dir)
    apply_frozen_tuned(cfg, config_dir)
    validate(cfg)
    return cfg


PILOT_FILE = Path("frozen") / "pilot.yaml"
TUNED_FILE = Path("frozen") / "tuned.yaml"


def apply_frozen_pilot(cfg: dict[str, Any], config_dir: Path) -> None:
    """Decision rules 1 and 5 (Phase 4): budget per regime and the BC loss scale c."""
    path = Path(config_dir) / PILOT_FILE
    if path.exists():
        doc = yaml.safe_load(path.read_text(encoding="utf-8"))
        _check(int(doc["budget_per_regime"]) == int(cfg["ppo"]["budget_per_regime"]),
               f"{path}: budget differs from ppo.yaml")
        cfg["ppo"]["bc"]["loss_scale_c"] = float(doc["loss_scale_c"])


def apply_frozen_tuned(cfg: dict[str, Any], config_dir: Path) -> None:
    """Phase 7: tuned values per method (written by cgrl.tuning). Absent until tuning is done."""
    path = Path(config_dir) / TUNED_FILE
    if path.exists():
        doc = yaml.safe_load(path.read_text(encoding="utf-8"))
        cfg["tuned"] = {m: dict(v) for m, v in doc["values"].items()}


G_FILE = Path("frozen") / "sgbc_g.yaml"
G_VALUES = ("one", "distance")


def apply_frozen_g(cfg: dict[str, Any], config_dir: Path) -> None:
    """Decision rule 2: the shape of SGBC's g is written by the Phase 6 analysis script to
    configs/frozen/sgbc_g.yaml. Until that file exists, ppo.sgbc.g stays null (SGBC then uses g = 1)."""
    path = Path(config_dir) / G_FILE
    if path.exists():
        doc = yaml.safe_load(path.read_text(encoding="utf-8"))
        _check(doc.get("g") in G_VALUES, f"{path}: g must be one of {G_VALUES}")
        cfg["ppo"]["sgbc"]["g"] = doc["g"]


def config_hash(cfg: dict[str, Any]) -> str:
    blob = json.dumps(cfg, sort_keys=True, default=str).encode()
    return hashlib.sha256(blob).hexdigest()[:16]


def file_hash(cfg: dict[str, Any], name: str) -> str:
    """Hash of one config file's content (the pools depend only on `families`)."""
    blob = json.dumps(cfg[name], sort_keys=True, default=str).encode()
    return hashlib.sha256(blob).hexdigest()[:16]


def all_regimes(fam: dict[str, Any]) -> dict[str, dict]:
    """Flat map regime name -> spec, for every regime that can appear in a protocol or Stage 1."""
    out: dict[str, dict] = {}
    for section in ("main", "size_base", "p4", "tuning", "robustness"):
        out.update(fam.get(section, {}))
    for group in fam["graded"].values():
        out.update(group["variants"])
    return out


class ConfigError(ValueError):
    pass


def _check(cond: bool, msg: str) -> None:
    if not cond:
        raise ConfigError(msg)


def validate(cfg: dict[str, Any]) -> None:
    fam, prot, ppo, meth = (cfg[k] for k in CONFIG_FILES)
    regimes = all_regimes(fam)
    main = list(fam["main"])

    # P1 / P3 orders are permutations of the main families
    for p in ("P1", "P3"):
        _check(len(prot[p]["orders"]) == 3, f"{p} needs 3 orders")
        for o in prot[p]["orders"]:
            _check(sorted(o) == sorted(main), f"{p} order {o} is not a permutation of {main}")
    # P2 triples use main families, three distinct
    for o in prot["P2"]["orders"]:
        _check(len(set(o.values())) == 3 and all(v in main for v in o.values()), f"bad P2 triple {o}")
    # P4 orders are permutations of the P4 regimes
    for o in prot["P4"]["orders"]:
        _check(sorted(o) == sorted(fam["p4"]), f"P4 order {o} is not a permutation of the P4 regimes")
    # tuning sequence only uses tuning families (no leakage into main families)
    for o in prot["TUNING"]["orders"]:
        _check(all(r in fam["tuning"] for r in o), "tuning sequence must use tuning families only")
    # graded bases exist
    for g in fam["graded"].values():
        _check(g["base"] in regimes, f"graded base {g['base']} unknown")
    # every protocol regime is defined
    for p in ("P1", "P3", "P4", "TUNING"):
        for o in prot[p]["orders"]:
            for r in o:
                _check(r in regimes, f"regime {r} in {p} is not defined")

    # methods: 14, one tuned parameter with 3 values each
    ms = meth["methods"]
    _check(len(ms) == 14, f"expected 14 methods, found {len(ms)}")
    for mid, m in ms.items():
        _check(len(m["tune"]["grid"]) == 3, f"{mid}: tuning grid must have exactly 3 values")
        # YAML 1.1 reads 1.0e2 (no exponent sign) as a STRING; every grid value must be a number
        _check(all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in m["tune"]["grid"]),
               f"{mid}: tuning grid values must be numbers, got {m['tune']['grid']!r}")
    _check(len(meth["ablations"]) - 1 == 5, "expected 5 ablations (A5: Amendment 4)")  # minus 'protocols'
    _check(meth["ablations"]["A5"].get("protocols") == ["C1"], "A5 runs on C1 only (Amendment 4)")
    _check(len(prot["seeds"]) == 5, "5 seeds required")
    _check(ppo["budget_per_regime"] in (500_000, 1_000_000), "budget must be 500k or 1M (pilot rule)")
