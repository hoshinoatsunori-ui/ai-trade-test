from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]


def load_config(path=ROOT / "config" / "settings.yaml"):
    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))
