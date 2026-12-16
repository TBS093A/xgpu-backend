"""FinOps consumption report: reconciles with the ledger and exports CSV."""

from __future__ import annotations

from datetime import datetime, timedelta
from decimal import Decimal
import pytest
from xgpu.billing.reporting import FinOpsReportingService, FleetIdleRecord, UsageCostRecord


def test_consumption_report_reconciles_ledger_and_exports_csv() -> None:
    svc = FinOpsReportingService()
    t0 = datetime(2026, 12, 10, 8, 0, 0)
    svc.add_usage(
        UsageCostRecord(
            "u1", 10, "hetzner-gpu", "gpu-rtx4090-1x", 4.0, Decimal("2.60"), Decimal("2.50"), t0,
            experiment_id="exp-1", model_version_id="mv-1",
        )
    )
    svc.add_usage(
        UsageCostRecord(
            "u2", 10, "aws-gpu", "gpu-h100-1x", 2.0, Decimal("6.00"), Decimal("6.20"), t0 + timedelta(hours=1),
            experiment_id="exp-1", model_version_id="mv-2",
        )
    )
    svc.add_idle(FleetIdleRecord("pool-1", "hetzner-gpu", "gpu-rtx4090-1x", 1.5, Decimal("0.98"), t0))

    rep = svc.project_report(project_id=10, start=t0 - timedelta(hours=1), end=t0 + timedelta(hours=2))
    assert rep["total_actual_cost_usd"] == "8.60"
    assert rep["total_gpu_hours"] == pytest.approx(6.0)
    assert rep["by_experiment_usd"]["exp-1"] == "8.60"
    assert rep["fleet_idle_cost_usd"] == "0.98"

    csv_text = svc.export_chargeback_csv(start=t0 - timedelta(hours=1), end=t0 + timedelta(hours=2))
    assert "record_id,project_id,provider,sku_id" in csv_text
    assert "hetzner-gpu" in csv_text and "aws-gpu" in csv_text
