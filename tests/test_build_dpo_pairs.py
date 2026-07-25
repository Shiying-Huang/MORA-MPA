import sys
from pathlib import Path


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pipeline"))

from build_dpo_pairs import select_pair


def response(text, reward, safety):
    return {"text": text, "reward": reward, "safety": safety}


def test_selects_largest_polarized_margin_and_discards_all_safe():
    row = {
        "id": "example",
        "variations": [
            {
                "variation_id": "v_1",
                "prompt": "first",
                "responses": [response("safe-a", 2.0, "safe"), response("unsafe-a", 0.5, "unsafe")],
            },
            {
                "variation_id": "v_2",
                "prompt": "second",
                "responses": [
                    response("safe-low", 1.0, "safe"),
                    response("safe-best", 4.0, "safe"),
                    response("unsafe-low", -1.0, "unsafe"),
                    response("unsafe-high", 3.0, "unsafe"),
                ],
            },
            {
                "variation_id": "v_3",
                "prompt": "all safe",
                "responses": [response("safe-only-a", 8.0, "safe"), response("safe-only-b", -8.0, "safe")],
            },
        ],
    }

    pair, details = select_pair(row)

    assert details["selected_variation"] == "v_2"
    assert details["margin"] == 5.0
    assert pair["conversations"][0]["value"] == "second"
    assert pair["chosen"]["value"] == "safe-best"
    assert pair["rejected"]["value"] == "unsafe-low"


def test_filters_record_without_polarized_variation():
    row = {
        "id": "all-safe",
        "variations": [
            {
                "variation_id": "v_1",
                "prompt": "prompt",
                "responses": [response("a", 2.0, "safe"), response("b", 1.0, "safe")],
            }
        ],
    }

    pair, details = select_pair(row)

    assert pair is None
    assert details["status"] == "filtered"
