from coder42.reviewer import ReviewerModel


def test_parse_valid_json() -> None:
    raw = '{"verdict":"approve","confidence":0.77,"feedback":"Looks good.","key_hint":"Ship it."}'
    parsed = ReviewerModel.parse_review_response(raw)
    assert parsed["verdict"] == "approve"
    assert parsed["confidence"] == 0.77


def test_parse_recovers_embedded_json() -> None:
    raw = 'Some preface\n{"verdict":"revise","confidence":0.2,"feedback":"Missed edge case","key_hint":"Handle null."}\nThanks'
    parsed = ReviewerModel.parse_review_response(raw)
    assert parsed["verdict"] == "revise"
    assert parsed["confidence"] == 0.2


def test_parse_fallback_on_invalid_json() -> None:
    parsed = ReviewerModel.parse_review_response("not-json")
    assert parsed["verdict"] == "revise"
    assert parsed["confidence"] == 0.0
