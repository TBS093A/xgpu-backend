"""Model evaluation and the promotion gate."""

from __future__ import annotations

import pytest
from xgpu.experiments.evaluations import (
    MetricDirection,
    MetricThreshold,
    ModelEvaluationService,
    ModelPromotionGateError,
    PromotionCriteria,
)


def test_model_evaluation_and_promotion_gate() -> None:
    svc = ModelEvaluationService()
    criteria = PromotionCriteria(
        criteria_id="crit-llm-v1",
        project_id=1,
        benchmark_id="mmlu-pro",
        benchmark_version="2026.1",
        thresholds=(
            MetricThreshold("accuracy", MetricDirection.HIGHER_IS_BETTER, 0.75, max_regression_vs_baseline=0.02),
            MetricThreshold("toxicity", MetricDirection.LOWER_IS_BETTER, 0.05, is_safety_metric=True),
        ),
    )
    base = svc.record_evaluation(
        project_id=1,
        model_version_id="mv-1",
        dataset_version_id="ds-eval-v1",
        metrics={"accuracy": 0.80, "toxicity": 0.02},
        criteria=criteria,
    )
    assert base.passed is True
    svc.verify_promotion_gate(model_version_id="mv-1", eval_id=base.eval_id)

    # Candidate regresses accuracy & breaches safety metric -> blocked!
    bad = svc.record_evaluation(
        project_id=1,
        model_version_id="mv-2",
        dataset_version_id="ds-eval-v1",
        metrics={"accuracy": 0.76, "toxicity": 0.09},
        criteria=criteria,
        baseline_eval_id=base.eval_id,
    )
    assert bad.passed is False
    with pytest.raises(ModelPromotionGateError):
        svc.verify_promotion_gate(model_version_id="mv-2", eval_id=bad.eval_id)
