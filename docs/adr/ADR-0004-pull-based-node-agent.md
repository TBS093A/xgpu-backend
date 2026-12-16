# ADR-0004: Nodes pull work over a heartbeat; Core never connects to a node

**Status:** Accepted
**Date:** 2026-12-05 (decided in `a92fd92`, PR #26, protocol `/agent/v1`). Backfilled on
2026-12-15 from the code and the history. The options below are reconstructed, because the
original discussion was not written down.

## Context

Nodes are the users' own servers, shared servers and group servers: home machines, labs, cloud
VMs and Windows desktops (`xgpu-desktop`). Many sit behind NAT or a firewall that Core cannot
open. Some are untrusted (`ROADMAP.md`, stage 3). Core has several replicas, and an attempt must
survive a replica restart.

## Options

1. **Push:** Core calls an API on each node to start, stop and inspect work (the v1 Jenkins
   model). Each node then needs a reachable address, an open port and a server that Core
   authenticates to. NAT and home networks rule that out, and an open port on an untrusted
   machine is another attack surface.
2. **A persistent connection** (WebSocket or gRPC stream from the node). It works behind NAT,
   but every replica has to keep connection state and route commands to the replica holding the
   node's stream. Reconnect storms after a deploy hit all nodes at once.
3. **Pull over a heartbeat:** the node calls `POST /agent/v1/heartbeat` at an interval Core sets.
   It reports the attempts it holds and its metrics, and the answer carries new assignments and
   the attempts to stop.

## Decision

Option 3 (`xgpu/agent/api.py:199-280`; xgpu-agent `README.md:12-17`: "Work is pulled, so the
node can sit behind NAT and needs no open ports").
- The heartbeat renews the leases of the attempts the node reports (ADR-0003).
- It answers `stop` for any attempt that was cancelled, lost, reassigned or is unknown.
- Attempt rows are locked with SKIP LOCKED, so a busy job never blocks a node.

The main reason: it is the only option that works for nodes Core cannot reach, and it needs no
per-replica connection state.

## Consequences

- Latency to start or stop work is bounded by the heartbeat interval. Core sets it in every
  answer, as a quarter of the lease (`heartbeat_interval_seconds`, `xgpu/agent/api.py:277`), so it
  changes without an agent release.
- The node needs nothing open. Files move through presigned URLs (ADR-0006), so a node never
  holds storage credentials.
- The agent protocol is a contract with another repository (xgpu-agent, in Go), and the nodes
  update on their own schedule. Changes so far were additive within `/agent/v1`, and the agent
  reports its version (`7523c12`). How a breaking change would be rolled out is **not decided
  yet**.
- An offline node is detected only by silence (`XGPU_HEARTBEAT_TIMEOUT`). Its attempts become
  LOST when their leases expire, and they run again elsewhere.
