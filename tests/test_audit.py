from preferencefit.audit import audit


def test_no_leakage():
    d = {
        "features": ["a"],
        "comparisons": [
            {"prompt": i // 2, "left": [i + 1], "right": [0], "label": i % 2}
            for i in range(6)
        ],
    }
    a = audit(d, {})
    d["comparisons"][0]["label"] = 1
    assert a["probability_left"][:2] == audit(d, {})["probability_left"][:2]
    assert a["reversal_error"] < 1e-12
    assert sum(b["count"] for b in a["calibration"]) == 6


def test_one_prompt():
    d = {
        "features": ["a"],
        "comparisons": [{"prompt": "x", "left": [2], "right": [1], "label": 1}],
    }
    assert "status" in audit(d, {})
