"""Pure-domain network fabric discovery, NAT locality matching, and fastest-interconnect selection.

Agents report their active non-loopback IPv4 interfaces (subnet, medium kind, link speed) on
``PUT /agent/v1/self`` and the backend records the client's public egress IP (when behind NAT).
This module groups nodes that share a routable network fabric and selects the highest-bandwidth
shared subnet for multi-node distributed workloads (Pipeline/Tensor Parallelism, PyTorch DDP, DiLoCo).
"""

from __future__ import annotations

import ipaddress
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

KIND_PRIORITY: dict[str, int] = {
    "infiniband": 5,
    "ethernet": 4,
    "wifi": 3,
    "overlay": 2,
    "virtual": 0,
}

KIND_DEFAULT_SPEED_MBPS: dict[str, int] = {
    "infiniband": 100_000,
    "ethernet": 1_000,
    "wifi": 300,
    "overlay": 250,
    "virtual": 0,
}

VALID_KINDS = frozenset(KIND_PRIORITY.keys())


@dataclass(frozen=True)
class PeerEndpoint:
    ip: str
    interface: str
    kind: str
    speed_mbps: int


@dataclass(frozen=True)
class SharedNetworkSelection:
    subnet: str
    kind: str
    min_speed_mbps: int
    max_speed_mbps: int
    score: int
    peers: dict[int, PeerEndpoint]
    preference_mode: str = "auto"  # "auto" | "manual"


def _is_global_ip(raw: str) -> str | None:
    candidate = raw.strip()
    if not candidate:
        return None
    try:
        addr = ipaddress.ip_address(candidate)
    except ValueError:
        return None
    if addr.is_private or addr.is_loopback or addr.is_link_local or addr.is_multicast or addr.is_unspecified:
        return None
    return str(addr)


def extract_client_public_ip(headers: Mapping[str, str], client_host: str | None = None) -> str | None:
    """Extract the node's public NAT/egress IP from reverse-proxy headers or socket peer."""
    lower = {k.lower(): v for k, v in headers.items()}
    for single_header in ("cf-connecting-ip", "true-client-ip"):
        if single_header in lower:
            found = _is_global_ip(lower[single_header])
            if found:
                return found
    if "x-forwarded-for" in lower:
        for part in lower["x-forwarded-for"].split(","):
            found = _is_global_ip(part)
            if found:
                return found
    if "x-real-ip" in lower:
        found = _is_global_ip(lower["x-real-ip"])
        if found:
            return found
    if client_host:
        return _is_global_ip(client_host)
    return None


def normalize_interfaces(raw: Any) -> list[dict[str, Any]]:
    """Validate and normalize agent-reported network interfaces into canonical dicts."""
    if not isinstance(raw, list):
        return []
    cleaned: list[dict[str, Any]] = []
    seen: set[tuple[str, str]] = set()
    for item in raw:
        if not isinstance(item, Mapping):
            continue
        ip_str = str(item.get("ip") or "").strip()
        subnet_str = str(item.get("subnet") or "").strip()
        name = str(item.get("name") or "").strip()[:128]
        if not ip_str or not subnet_str or not name:
            continue
        try:
            ip_obj = ipaddress.ip_address(ip_str)
            net_obj = ipaddress.ip_network(subnet_str, strict=False)
        except ValueError:
            continue
        if ip_obj.is_loopback or ip_obj.is_link_local or ip_obj.is_unspecified:
            continue
        canonical_subnet = str(net_obj)
        dedupe_key = (name, str(ip_obj))
        if dedupe_key in seen:
            continue
        seen.add(dedupe_key)
        kind = str(item.get("kind") or "ethernet").lower().strip()
        if kind not in VALID_KINDS:
            kind = "ethernet"
        try:
            speed = max(0, int(item.get("speed_mbps") or 0))
        except (TypeError, ValueError):
            speed = 0
        is_private = bool(item.get("is_private", ip_obj.is_private))
        cidr = str(item.get("cidr") or f"{ip_obj}/{net_obj.prefixlen}")
        cleaned.append(
            {
                "name": name,
                "ip": str(ip_obj),
                "cidr": cidr,
                "subnet": canonical_subnet,
                "kind": kind,
                "speed_mbps": speed,
                "is_private": is_private,
            }
        )
    cleaned.sort(key=lambda n: (-bandwidth_score(n["kind"], n["speed_mbps"]), n["name"], n["ip"]))
    return cleaned


def bandwidth_score(kind: str, speed_mbps: int | None = None) -> int:
    """Deterministic interconnect ranking: medium tier first, then bottleneck link speed (Mbps)."""
    tier = KIND_PRIORITY.get(kind, 0)
    if tier == 0:
        return 0
    effective_speed = speed_mbps if (speed_mbps and speed_mbps > 0) else KIND_DEFAULT_SPEED_MBPS.get(kind, 100)
    return tier * 1_000_000 + min(effective_speed, 999_999)


def best_interface_address(interfaces: Sequence[Mapping[str, Any]] | None) -> str | None:
    """Highest-priority non-virtual IPv4 address for legacy single-address fallback."""
    if not interfaces:
        return None
    candidates = [nic for nic in interfaces if nic.get("kind") != "virtual" and nic.get("ip")]
    if not candidates:
        return None
    best = max(candidates, key=lambda n: bandwidth_score(str(n.get("kind", "ethernet")), int(n.get("speed_mbps") or 0)))
    return str(best["ip"])


def _node_info(node: Any) -> dict[str, Any]:
    """Read common attributes from either an ORM Server or a scheduling Candidate."""
    raw_id = getattr(node, "server_id", None)
    server_id = int(raw_id if raw_id is not None else node.id)
    site = str(getattr(node, "site", None) or "default")
    public_ip = getattr(node, "public_ip", None) or None
    preferred_subnet = getattr(node, "preferred_subnet", None) or None
    raw_ifaces = getattr(node, "network_interfaces", None) or ()
    status_val = getattr(node, "status", None)
    status_str = status_val.value if hasattr(status_val, "value") else str(status_val or "ONLINE")
    pool_obj = getattr(node, "pool", None)
    pool_labels = getattr(pool_obj, "labels", None) if pool_obj is not None else None
    pool_auto_merge = bool(
        isinstance(pool_labels, Mapping) and str(pool_labels.get("fabric.auto_merge", "")).strip().lower() == "true"
    )
    return {
        "server_id": server_id,
        "name": str(getattr(node, "name", f"node-{server_id}")),
        "status": status_str,
        "site": site,
        "pool_id": getattr(node, "pool_id", None),
        "pool_name": getattr(node, "pool_name", None),
        "pool_auto_merge": pool_auto_merge,
        "public_ip": str(public_ip) if public_ip else None,
        "preferred_subnet": str(preferred_subnet) if preferred_subnet else None,
        "address": getattr(node, "address", None) or None,
        "interfaces": [dict(i) for i in raw_ifaces if isinstance(i, Mapping) and i.get("kind") != "virtual"],
    }


def _location_key_for_interface(info: Mapping[str, Any], nic: Mapping[str, Any]) -> tuple[str, str]:
    """Return (location_key, location_label) governing which nodes can reach each other on ``nic``."""
    site = info["site"]
    pub = info["public_ip"]
    kind = str(nic.get("kind") or "ethernet")
    is_private = bool(nic.get("is_private", True))

    if kind == "overlay" or not is_private:
        if site != "default":
            return f"site:{site}", site
        return "overlay:global", "overlay"
    if pub:
        # Shared public NAT IP groups LAN machines behind the same router even when site == "default".
        if site != "default":
            return f"nat:{pub}", f"{site} (NAT {pub})"
        return f"nat:{pub}", f"NAT {pub}"
    return f"site:{site}", site


def node_fabric_keys(node: Any) -> list[tuple[str, str, int]]:
    """Return distinct ``(location_key, subnet, bandwidth_score)`` pairs for a node, fastest first."""
    info = _node_info(node)
    best_by_fabric: dict[tuple[str, str], int] = {}
    for nic in info["interfaces"]:
        subnet = str(nic.get("subnet") or "").strip()
        if not subnet:
            continue
        loc_key, _ = _location_key_for_interface(info, nic)
        score = bandwidth_score(str(nic.get("kind") or "ethernet"), int(nic.get("speed_mbps") or 0))
        key = (loc_key, subnet)
        if score > best_by_fabric.get(key, -1):
            best_by_fabric[key] = score
    return sorted(
        [(loc, sub, score) for (loc, sub), score in best_by_fabric.items()],
        key=lambda item: (-item[2], item[1], item[0]),
    )


def _nodes_share_lan_locality(infos: Sequence[Mapping[str, Any]]) -> bool:
    """True when all nodes can reach each other on a private LAN subnet."""
    explicit_sites = {i["site"] for i in infos if i["site"] != "default"}
    if len(explicit_sites) > 1:
        return False
    public_ips = {i["public_ip"] for i in infos if i["public_ip"]}
    if len(public_ips) > 1 and not explicit_sites:
        return False
    if len(public_ips) == 1 and all(i["public_ip"] for i in infos):
        return True
    # Fall back to matching explicit site (or uniform default site when no public IPs are recorded, e.g. on-prem/tests)
    sites = {i["site"] for i in infos}
    return len(sites) == 1


def _best_nic_for_subnet(interfaces: Sequence[Mapping[str, Any]], subnet: str) -> Mapping[str, Any] | None:
    matching = [nic for nic in interfaces if nic.get("subnet") == subnet and nic.get("kind") != "virtual"]
    if not matching:
        return None
    return max(matching, key=lambda n: bandwidth_score(str(n.get("kind", "ethernet")), int(n.get("speed_mbps") or 0)))


def _resolve_preferred_subnet(infos: Sequence[Mapping[str, Any]], explicit_preference: str | None) -> str | None:
    if explicit_preference:
        return explicit_preference.strip()
    prefs = [i["preferred_subnet"] for i in infos if i["preferred_subnet"]]
    if not prefs:
        return None
    # Honor the operator's subnet preference if consistent across configured nodes
    unique = set(prefs)
    if len(unique) == 1:
        return next(iter(unique))
    return None


def _evaluate_shared_subnet(
    infos: Sequence[Mapping[str, Any]],
    subnet: str,
    *,
    preference_mode: str,
) -> SharedNetworkSelection | None:
    peers: dict[int, PeerEndpoint] = {}
    kinds: list[str] = []
    speeds: list[int] = []
    any_private_lan = False

    for info in infos:
        nic = _best_nic_for_subnet(info["interfaces"], subnet)
        if nic is None:
            return None
        kind = str(nic.get("kind") or "ethernet")
        speed = int(nic.get("speed_mbps") or 0)
        if bool(nic.get("is_private", True)) and kind != "overlay":
            any_private_lan = True
        peers[info["server_id"]] = PeerEndpoint(
            ip=str(nic["ip"]),
            interface=str(nic["name"]),
            kind=kind,
            speed_mbps=speed,
        )
        kinds.append(kind)
        speeds.append(speed if speed > 0 else KIND_DEFAULT_SPEED_MBPS.get(kind, 100))

    if any_private_lan and not _nodes_share_lan_locality(infos):
        return None

    worst_kind = min(kinds, key=lambda k: KIND_PRIORITY.get(k, 0))
    min_speed = min(speeds) if speeds else 0
    reported_speeds = [p.speed_mbps for p in peers.values() if p.speed_mbps > 0]
    return SharedNetworkSelection(
        subnet=subnet,
        kind=worst_kind,
        min_speed_mbps=min(reported_speeds) if reported_speeds else 0,
        max_speed_mbps=max(reported_speeds) if reported_speeds else 0,
        score=bandwidth_score(worst_kind, min_speed),
        peers=peers,
        preference_mode=preference_mode,
    )


def select_best_shared_network(
    nodes: Sequence[Any],
    *,
    preferred_subnet: str | None = None,
) -> SharedNetworkSelection | None:
    """Find the best shared subnet across all ``nodes`` (honoring manual preference, else max bandwidth)."""
    if len(nodes) < 2:
        return None
    infos = [_node_info(n) for n in nodes]
    if any(not info["interfaces"] for info in infos):
        return None

    subnet_sets = [{str(nic["subnet"]) for nic in info["interfaces"] if nic.get("subnet")} for info in infos]
    common_subnets = sorted(set.intersection(*subnet_sets))
    if not common_subnets:
        return None

    pref = _resolve_preferred_subnet(infos, preferred_subnet)
    if pref and pref in common_subnets:
        chosen = _evaluate_shared_subnet(infos, pref, preference_mode="manual")
        if chosen is not None:
            return chosen

    candidates = [
        sel
        for subnet in common_subnets
        if (sel := _evaluate_shared_subnet(infos, subnet, preference_mode="auto")) is not None
    ]
    if not candidates:
        return None
    candidates.sort(key=lambda s: (-s.score, s.subnet))
    return candidates[0]


def _summarize_fabric_pools(members: list[dict[str, Any]]) -> list[dict[str, Any]]:
    pool_groups: dict[tuple[int, str], dict[str, Any]] = {}
    for m in members:
        if m.get("pool_id") is not None and m.get("pool_name"):
            key = (int(m["pool_id"]), str(m["pool_name"]))
            grp = pool_groups.setdefault(
                key,
                {"id": key[0], "name": key[1], "server_ids": [], "auto_merge": False},
            )
            grp["server_ids"].append(m["server_id"])
            if m.get("pool_auto_merge"):
                grp["auto_merge"] = True
    return [
        {
            "id": grp["id"],
            "name": grp["name"],
            "member_count": len(grp["server_ids"]),
            "server_ids": sorted(grp["server_ids"]),
            "auto_merge": grp["auto_merge"],
        }
        for grp in sorted(pool_groups.values(), key=lambda g: (-len(g["server_ids"]), g["name"]))
    ]


def _build_fabric_record(
    loc_key: str,
    subnet: str,
    entries: list[tuple[dict[str, Any], dict[str, Any]]],
) -> dict[str, Any]:
    # Deduplicate per server_id: keep that server's fastest NIC on this subnet
    by_server: dict[int, tuple[dict[str, Any], dict[str, Any]]] = {}
    for info, nic in entries:
        sid = info["server_id"]
        prev = by_server.get(sid)
        if prev is None or bandwidth_score(nic["kind"], nic["speed_mbps"]) > bandwidth_score(
            prev[1]["kind"], prev[1]["speed_mbps"]
        ):
            by_server[sid] = (info, nic)

    members: list[dict[str, Any]] = []
    sites: set[str] = set()
    nat_ips: set[str] = set()
    kinds: list[str] = []
    reported_speeds: list[int] = []
    effective_speeds: list[int] = []
    online_count = 0

    for sid in sorted(by_server):
        info, nic = by_server[sid]
        if info["site"] != "default":
            sites.add(info["site"])
        if info["public_ip"]:
            nat_ips.add(info["public_ip"])
        kind = str(nic.get("kind") or "ethernet")
        speed = int(nic.get("speed_mbps") or 0)
        kinds.append(kind)
        if speed > 0:
            reported_speeds.append(speed)
        effective_speeds.append(speed if speed > 0 else KIND_DEFAULT_SPEED_MBPS.get(kind, 100))
        if info["status"] == "ONLINE":
            online_count += 1
        members.append(
            {
                "server_id": sid,
                "server_name": info["name"],
                "status": info["status"],
                "site": info["site"],
                "pool_id": info["pool_id"],
                "pool_name": info["pool_name"],
                "pool_auto_merge": info["pool_auto_merge"],
                "ip": str(nic["ip"]),
                "cidr": str(nic.get("cidr") or nic["ip"]),
                "interface": str(nic["name"]),
                "kind": kind,
                "speed_mbps": speed,
                "preferred_subnet": info["preferred_subnet"],
            }
        )

    worst_kind = min(kinds, key=lambda k: KIND_PRIORITY.get(k, 0)) if kinds else "ethernet"
    min_eff = min(effective_speeds) if effective_speeds else 0
    site_label = sorted(sites)[0] if len(sites) == 1 else (", ".join(sorted(sites)) if sites else "default")
    nat_ip = sorted(nat_ips)[0] if len(nat_ips) == 1 else None
    pool_names = sorted({m["pool_name"] for m in members if m.get("pool_name")})
    fabric_pools = _summarize_fabric_pools(members)
    unassigned_server_ids = [m["server_id"] for m in members if m.get("pool_id") is None]
    return {
        "id": f"{loc_key}|{subnet}",
        "location_key": loc_key,
        "subnet": subnet,
        "site": site_label,
        "nat_public_ip": nat_ip,
        "kind": worst_kind,
        "min_speed_mbps": min(reported_speeds) if reported_speeds else 0,
        "max_speed_mbps": max(reported_speeds) if reported_speeds else 0,
        "bandwidth_score": bandwidth_score(worst_kind, min_eff),
        "online_count": online_count,
        "total_count": len(members),
        "distributed_ready": online_count >= 2,
        "is_active_for_distributed": False,
        "preference_mode": "auto",
        "pool_names": pool_names,
        "pools": fabric_pools,
        "unassigned_server_ids": unassigned_server_ids,
        "all_assigned": bool(members) and len(unassigned_server_ids) == 0,
        "server_ids": [m["server_id"] for m in members],
        "members": members,
    }


def _annotate_location_preferences(fabrics: list[dict[str, Any]]) -> list[dict[str, Any]]:
    by_loc: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for fab in fabrics:
        by_loc[fab["location_key"]].append(fab)

    locations: list[dict[str, Any]] = []
    for loc_key in sorted(by_loc):
        group = by_loc[loc_key]
        group.sort(key=lambda f: (-int(f["distributed_ready"]), -f["bandwidth_score"], f["subnet"]))
        shared = [f for f in group if f["distributed_ready"]]
        all_server_ids = sorted({sid for f in group for sid in f["server_ids"]})
        prefs = {
            m["preferred_subnet"]
            for f in group
            for m in f["members"]
            if m.get("preferred_subnet")
        }
        chosen_manual = next(iter(prefs)) if len(prefs) == 1 else None
        fastest_subnet = shared[0]["subnet"] if shared else (group[0]["subnet"] if group else None)
        shared_subnets = {f["subnet"] for f in shared}
        if chosen_manual and chosen_manual in shared_subnets:
            active_subnet = chosen_manual
            mode = "manual"
        else:
            active_subnet = fastest_subnet
            mode = "auto"

        for f in group:
            f["is_active_for_distributed"] = bool(f["distributed_ready"] and f["subnet"] == active_subnet)
            f["preference_mode"] = mode if f["subnet"] == active_subnet else "auto"

        first = group[0]
        locations.append(
            {
                "location_key": loc_key,
                "site": first["site"],
                "nat_public_ip": first["nat_public_ip"],
                "server_ids": all_server_ids,
                "active_subnet": active_subnet,
                "fastest_subnet": fastest_subnet,
                "preference_mode": mode,
                "has_multiple_shared_networks": len(shared) > 1,
                "shared_subnets": [
                    {
                        "subnet": f["subnet"],
                        "kind": f["kind"],
                        "min_speed_mbps": f["min_speed_mbps"],
                        "online_count": f["online_count"],
                        "bandwidth_score": f["bandwidth_score"],
                    }
                    for f in shared
                ],
            }
        )
    return locations


def discover_network_groups(servers: Sequence[Any]) -> dict[str, Any]:
    """Group servers by detected network fabric (subnet + NAT/site locality) and rank by bandwidth."""
    grouped: dict[tuple[str, str], list[tuple[dict[str, Any], dict[str, Any]]]] = defaultdict(list)
    unassigned: list[int] = []

    for server in servers:
        info = _node_info(server)
        if not info["interfaces"]:
            unassigned.append(info["server_id"])
            continue
        for nic in info["interfaces"]:
            loc_key, _ = _location_key_for_interface(info, nic)
            grouped[(loc_key, str(nic["subnet"]))].append((info, nic))

    fabrics = [
        _build_fabric_record(loc_key, subnet, entries)
        for (loc_key, subnet), entries in grouped.items()
    ]
    locations = _annotate_location_preferences(fabrics)
    fabrics.sort(key=lambda f: (-int(f["distributed_ready"]), -f["bandwidth_score"], f["subnet"], f["location_key"]))
    return {
        "fabrics": fabrics,
        "locations": locations,
        "unassigned_server_ids": sorted(unassigned),
    }
