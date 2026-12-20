# Every robot card must name files that exist, and every obs file it names must load.
from pathlib import Path
import yaml
import pytest
from fallcheck.config import load_config

ROOT = Path(__file__).resolve().parents[1]
CARDS = sorted((ROOT / "robots").glob("*/card.yaml"))
KEYS = {"name", "kind", "simulator", "model", "obs", "policy", "checked", "not_checked", "contributed_by"}
BANNED = ("safe", "verified", "validated", "certified", "compliant")


def test_cards_exist():
    assert CARDS


@pytest.mark.parametrize("card", CARDS, ids=lambda p: p.parent.name)
def test_card(card):
    data = yaml.safe_load(card.read_text())
    assert KEYS <= set(data), f"missing keys: {KEYS - set(data)}"
    assert data["name"] == card.parent.name
    for rel in data["obs"]:
        path = ROOT / rel
        assert path.exists(), rel
        load_config(str(path), allow_unconfirmed=True)
    low = card.read_text().lower().replace("not_checked", "")
    for word in BANNED:
        assert word not in low.split(), f"banned word {word}"
