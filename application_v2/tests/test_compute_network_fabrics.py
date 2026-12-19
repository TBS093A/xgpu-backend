"""Unit tests for auto-discovered network fabrics, NAT locality matching, and fastest interconnect routing."""

from __future__ import annotations

from types import SimpleNamespace

from xgpu.compute.network import (
    bandwidth_score,
    discover_network_groups,
    extract_client_public_ip,
    normalize_interfaces,
    select_best_shared_network,
)
from xgpu.scheduling.placement import Candidate, _select_from_eligible
from xgpu.scheduling.selectors import NO_PLACEMENT
from xgpu.workloads.base import Requirements


def _nic(name: str, ip: str, subnet: str, kind: str = "ethernet", speed_mbps: int = 1000, is_private: bool = True):
    return {
        "name": name,
        "ip": ip,
        "cidr": f"{ip}/{subnet.split('/')[1]}",
        "subnet": subnet,
        "kind": kind,
        "speed_mbps": speed_mbps,
        "is_private": is_private,
    }


def _node(
    server_id: int,
    *,
    name: str | None = None,
    site: str = "default",
    public_ip: str | None = None,
    preferred_subnet: str | None = None,
    interfaces: list[dict] | None = None,
    status: str = "ONLINE",
):
    return SimpleNamespace(
        id=server_id,
        name=name or f"node-{server_id}",
        site=site,
        public_ip=public_ip,
        preferred_subnet=preferred_subnet,
        network_interfaces=interfaces or [],
        address=None,
        status=status,
    )


def test_extract_client_public_ip_ignores_private_proxy_hops():
    assert extract_client_public_ip({"X-Forwarded-For": "172.18.0.5, 83.10.22.4"}, "172.18.0.2") == "83.10.22.4"
    assert extract_client_public_ip({"CF-Connecting-IP": "91.50.60.7", "X-Forwarded-For": "10.0.0.1"}) == "91.50.60.7"
    assert extract_client_public_ip({"X-Real-IP": "192.168.1.5"}, "127.0.0.1") is None


def test_normalize_interfaces_filters_loopback_and_sorts_by_bandwidth():
    cleaned = normalize_interfaces(
        [
            _nic("lo", "127.0.0.1", "127.0.0.0/8", "ethernet", 10000),
            _nic("Wi-Fi", "192.168.1.20", "192.168.1.0/24", "wifi", 867),
            _nic("eth10g", "10.0.10.20", "10.0.10.0/24", "ethernet", 10000),
            _nic("vEthernet (WSL)", "172.24.0.1", "172.24.0.0/20", "virtual", 10000),
        ]
    )
    assert [n["name"] for n in cleaned] == ["eth10g", "Wi-Fi", "vEthernet (WSL)"]
    assert bandwidth_score("infiniband", 100_000) > bandwidth_score("ethernet", 10_000)
    assert bandwidth_score("ethernet", 10_000) > bandwidth_score("ethernet", 1_000)
    assert bandwidth_score("ethernet", 1_000) > bandwidth_score("wifi", 867)
    assert bandwidth_score("wifi", 867) > bandwidth_score("overlay", 250)


def test_auto_discovery_matches_same_public_nat_ip_and_separates_different_offices():
    home_a = _node(1, name="win-a2000", site="default", public_ip="83.10.22.4", interfaces=[_nic("Ethernet", "192.168.1.10", "192.168.1.0/24", "ethernet", 1000)])
    home_b = _node(2, name="win-960m", site="default", public_ip="83.10.22.4", interfaces=[_nic("Ethernet", "192.168.1.11", "192.168.1.0/24", "ethernet", 1000)])
    office_c = _node(3, name="office-gpu", site="default", public_ip="91.50.60.7", interfaces=[_nic("Ethernet", "192.168.1.12", "192.168.1.0/24", "ethernet", 1000)])

    sel_home = select_best_shared_network([home_a, home_b])
    assert sel_home is not None
    assert sel_home.subnet == "192.168.1.0/24"
    assert sel_home.peers[1].ip == "192.168.1.10"
    assert sel_home.peers[2].ip == "192.168.1.11"

    # Office C has the same RFC1918 subnet 192.168.1.0/24 but a different public NAT IP -> must NOT match!
    assert select_best_shared_network([home_a, office_c]) is None

    groups = discover_network_groups([home_a, home_b, office_c])
    assert len(groups["fabrics"]) == 2
    home_fab = next(f for f in groups["fabrics"] if f["nat_public_ip"] == "83.10.22.4")
    office_fab = next(f for f in groups["fabrics"] if f["nat_public_ip"] == "91.50.60.7")
    assert home_fab["distributed_ready"] is True
    assert home_fab["server_ids"] == [1, 2]
    assert office_fab["distributed_ready"] is False
    assert office_fab["server_ids"] == [3]


def test_select_best_shared_network_picks_fastest_and_honors_manual_override():
    n1 = _node(
        1,
        site="lab",
        public_ip="83.10.22.4",
        interfaces=[
            _nic("Wi-Fi", "192.168.1.10", "192.168.1.0/24", "wifi", 867),
            _nic("Ethernet 10G", "10.0.10.10", "10.0.10.0/24", "ethernet", 10000),
            _nic("tailscale0", "100.88.0.10", "100.64.0.0/10", "overlay", 0),
        ],
    )
    n2 = _node(
        2,
        site="lab",
        public_ip="83.10.22.4",
        interfaces=[
            _nic("Wi-Fi", "192.168.1.11", "192.168.1.0/24", "wifi", 867),
            _nic("Ethernet 2.5G", "10.0.10.11", "10.0.10.0/24", "ethernet", 2500),
            _nic("tailscale0", "100.88.0.11", "100.64.0.0/10", "overlay", 0),
        ],
    )

    # Auto mode picks 10.0.10.0/24 (Ethernet bottleneck 2500 Mbps) over Wi-Fi and Tailscale
    auto_sel = select_best_shared_network([n1, n2])
    assert auto_sel is not None
    assert auto_sel.subnet == "10.0.10.0/24"
    assert auto_sel.min_speed_mbps == 2500
    assert auto_sel.preference_mode == "auto"
    assert auto_sel.peers[1].interface == "Ethernet 10G"
    assert auto_sel.peers[2].interface == "Ethernet 2.5G"

    # Manual override switches cleanly to Tailscale overlay
    n1.preferred_subnet = "100.64.0.0/10"
    n2.preferred_subnet = "100.64.0.0/10"
    manual_sel = select_best_shared_network([n1, n2])
    assert manual_sel is not None
    assert manual_sel.subnet == "100.64.0.0/10"
    assert manual_sel.preference_mode == "manual"
    assert manual_sel.peers[1].ip == "100.88.0.10"

    # discover_network_groups reports multiple shared networks on the location for UI switcher
    groups = discover_network_groups([n1, n2])
    loc = next(item for item in groups["locations"] if item["nat_public_ip"] == "83.10.22.4")
    assert loc["has_multiple_shared_networks"] is True
    assert loc["fastest_subnet"] == "10.0.10.0/24"


def test_gang_placement_uses_auto_discovered_nat_fabric_without_manual_address():
    c1 = Candidate(
        server_id=10,
        owner_id=1,
        site="default",
        is_shared=False,
        capabilities=frozenset({"inference-server"}),
        free_slots=1,
        active=0,
        gpu_memory_mb=6138,
        address=None,
        public_ip="83.10.22.4",
        network_interfaces=(_nic("Ethernet", "192.168.1.50", "192.168.1.0/24", "ethernet", 1000),),
    )
    c2 = Candidate(
        server_id=11,
        owner_id=1,
        site="default",
        is_shared=False,
        capabilities=frozenset({"inference-server"}),
        free_slots=1,
        active=0,
        gpu_memory_mb=4096,
        address=None,
        public_ip="83.10.22.4",
        network_interfaces=(_nic("Ethernet", "192.168.1.51", "192.168.1.0/24", "ethernet", 1000),),
    )
    chosen, hist = _select_from_eligible(
        [c1, c2],
        size=2,
        user_id=1,
        req=Requirements(gpu=True),
        placement=NO_PLACEMENT,
    )
    assert hist == {}
    assert chosen is not None
    assert [c.server_id for c in chosen] == [10, 11]
