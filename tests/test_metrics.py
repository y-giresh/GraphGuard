from src.utils.metrics import evaluate_binary


def test_perfect_predictions():
    m = evaluate_binary([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9])
    assert m["f1"] == 1.0
    assert m["pr_auc"] == 1.0