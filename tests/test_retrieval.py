from evals.retrieval_eval import score_question
from tutor.retrieve import rrf


def test_rrf_rewards_agreement():
    fused = dict(rrf([["a", "b", "c"], ["b", "d"]]))
    assert max(fused, key=fused.get) == "b"
    assert fused["a"] > fused["d"]


def test_scoring_single_and_multi_part():
    row = score_question(["x", "gold", "y"], [["gold"]])
    assert row["hit@1"] == 0 and row["hit@3"] == 1 and row["mrr"] == 0.5
    multi = score_question(["a", "b"], [["a"], ["z"]])
    assert multi["group_recall"] == 0.5 and multi["hit@1"] == 1
