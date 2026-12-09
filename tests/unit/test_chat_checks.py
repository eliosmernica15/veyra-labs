from ml.evaluation.chat_checks import TASKS, evaluate_responses


def test_exact_and_json_are_scored_but_unknown_quality_never_promotes():
    out = evaluate_responses({"math-01": "323", "json-01": '{"ready":true}', "conversation-01": "Hello!"})
    by_id = {r["id"]: r for r in out["results"]}
    assert by_id["math-01"]["passed"] and by_id["json-01"]["passed"]
    assert by_id["conversation-01"]["status"] == "needs_independent_review"
    assert by_id["longcontext-01"]["status"] == "unavailable"
    assert out["scored"] == 2 and out["promotable_to_chat"] is False
    assert len({t["category"] for t in TASKS}) == 13


def test_json_requires_exact_boolean_and_manual_review_is_explicit():
    out = evaluate_responses({"json-01": '{"ready":1}', "math-01": "324", "coding-01": "example"},
                             reviews={"coding-01": False})
    results = {r["id"]: r for r in out["results"]}
    assert results["json-01"]["passed"] is False and results["math-01"]["passed"] is False
    assert results["coding-01"]["status"] == "human_reviewed" and results["coding-01"]["passed"] is False
    assert out["promotable_to_chat"] is False
