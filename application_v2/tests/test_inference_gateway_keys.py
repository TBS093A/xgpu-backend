"""Inference gateway consumer keys: isolation, rotation, rate limits and retention."""

from __future__ import annotations

from datetime import datetime, timedelta
import pytest
from xgpu.endpoints.gateway import (
    ConsumerAuthError,
    ConsumerLimits,
    InferenceGateway,
    RateLimitExceededError,
    RetentionPolicy,
)


def test_scoped_keys_isolated_rotation_rate_limits_and_retention() -> None:
    gw = InferenceGateway()
    t0 = datetime(2026, 12, 10, 12, 0, 0)

    k_a, secret_a = gw.issue_key(
        endpoint_id="ep-1",
        project_id=10,
        consumer_id="tenant-a",
        limits=ConsumerLimits(max_requests_per_minute=2, max_tokens_per_minute=1000, max_concurrent_requests=2),
        retention_policy=RetentionPolicy.ZERO_RETENTION,
        now=t0,
    )
    k_b, secret_b = gw.issue_key(
        endpoint_id="ep-1",
        project_id=10,
        consumer_id="tenant-b",
        limits=ConsumerLimits(max_requests_per_minute=10, max_tokens_per_minute=5000, max_concurrent_requests=4),
        retention_policy=RetentionPolicy.REDACTED_METADATA_ONLY,
        now=t0,
    )

    # Inference key CANNOT read datasets or submit training jobs or call another endpoint
    with pytest.raises(ConsumerAuthError):
        gw.authenticate(secret_a, required_scope="datasets:read")
    with pytest.raises(ConsumerAuthError):
        gw.authenticate(secret_a, required_scope="jobs:submit")
    with pytest.raises(ConsumerAuthError):
        gw.admit_invoke(raw_secret=secret_a, endpoint_id="ep-other", now=t0)

    # Tenant A hits its RPM limit (2) -> 3rd call raises RateLimitExceededError (429)
    admitted_1 = gw.admit_invoke(raw_secret=secret_a, endpoint_id="ep-1", estimated_tokens=100, now=t0)
    out_a = gw.complete_invoke(
        key=admitted_1,
        input_tokens=80,
        output_tokens=40,
        prompt_payload={"prompt": "secret user prompt"},
        response_payload={"text": "secret output"},
    )
    assert out_a["stored_prompt"] is None
    assert out_a["stored_response"] is None
    assert out_a["billed_tokens"] == 120

    admitted_2 = gw.admit_invoke(raw_secret=secret_a, endpoint_id="ep-1", estimated_tokens=100, now=t0)
    gw.complete_invoke(key=admitted_2, input_tokens=50, output_tokens=50)

    with pytest.raises(RateLimitExceededError) as exc_info:
        gw.admit_invoke(raw_secret=secret_a, endpoint_id="ep-1", estimated_tokens=50, now=t0)
    assert exc_info.value.status_code == 429

    # Tenant B is completely unaffected by Tenant A's 429!
    admitted_b = gw.admit_invoke(raw_secret=secret_b, endpoint_id="ep-1", estimated_tokens=200, now=t0)
    out_b = gw.complete_invoke(
        key=admitted_b,
        input_tokens=150,
        output_tokens=50,
        prompt_payload={"prompt": "hello"},
        response_payload={"text": "world"},
    )
    assert out_b["stored_prompt"]["redacted"] is True
    assert gw.usage_for("ep-1", "tenant-a").total_requests == 2
    assert gw.usage_for("ep-1", "tenant-b").total_input_tokens == 150

    # Rotating Tenant A's key invalidates only Tenant A's old key; Tenant B keeps working seamlessly!
    k_a_new, secret_a_new = gw.rotate_key(k_a.key_id, now=t0 + timedelta(minutes=2))
    assert k_a_new.rotated_from_key_id == k_a.key_id
    with pytest.raises(ConsumerAuthError):
        gw.authenticate(secret_a)
    assert gw.authenticate(secret_a_new).consumer_id == "tenant-a"
    assert gw.authenticate(secret_b).consumer_id == "tenant-b"
