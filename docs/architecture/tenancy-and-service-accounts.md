# Multi-Tenant Organizations/Projects & Scoped Service Accounts (G01 + G03)

## Overview

XGPU introduces a first-class multi-tenant hierarchy (`Organization -> Group -> Project ->
ProjectMember`) paired with a unified `Principal` context (`User | PAT | ServiceAccount`) enforced
centrally across HTTP, WebSocket, and presigned transfer-refresh endpoints.

## Organization -> Group -> Project

- A **group** is a stream of work inside one organization (`groups.organization_id`). The
  organization's owner (or a platform admin) creates it with `POST /groups {organization_id, ...}`.
  An attached group never moves to another organization (`409`); a group from before the hierarchy
  whose admin owned no organization is attached once with `PUT /groups/{id} {organization_id}`.
- A **project** belongs to its organization and, optionally, to one group of the same organization
  (`projects.group_id`): set it on creation (`POST /organizations/{id}/projects {group_id}`) or move
  it with `PUT /projects/{id}/group {group_id | null}` (project managers and the organization owner;
  a group of another organization is `422`). Deleting a group keeps its projects, ungrouped.
- Access stays per project: a group carries no project permissions. Group membership keeps its
  meaning of sharing models, nodes, renders, datasets and jobs.
- `GET /organizations/{id}/overview` is the organization dashboard: groups with their project ids,
  projects with member, node (online / total), running / pending job counts, the last 30 days of
  spend (`AllocationUsage.user_charge`) and the budget, plus totals. The owner and admins see
  everything; a project member sees their projects and the groups holding them or that they belong
  to; anyone else gets `404`.

## Key Design Decisions

1. **Dedicated Tenancy Bounded Context (`xgpu/tenancy/`)**:
   - `Organization`, `Project`, `ProjectMember` (`OWNER`, `ADMIN`, `MEMBER`, `VIEWER`) are modeled
     independently of legacy `ACLGroup`.
   - Core resources (`jobs`, `datasets`, `ai_models`, `three_d_models`, `three_d_renders`,
     `inference_endpoints`, `pipelines`, `sweeps`, `servers`) carry a consistent `project_id` FK.
2. **Strict Tenant Isolation (`xgpu/authz/policy.py`)**:
   - Whenever `project_id IS NOT NULL`, non-admin access requires live membership in that exact
     project; public flags, legacy groups, or prior submission ownership never leak project data.
   - Removing a member immediately revokes their project-scoped PATs and cuts off session/WS/transfer
     access on the next request.
3. **Central `Principal` Context (`xgpu/auth/principal.py`, `xgpu/auth/deps.py`)**:
   - Automation (`ServiceAccount`) is strictly distinct from human users and can never receive
     global admin privileges (`admin:users`).
   - All PATs and ServiceAccount tokens are stored only as SHA-256 hashes, support explicit TTL,
     record `last_used_at`, and honor immediate revocation.
   - Scope checks (`require_principal(...)`) govern HTTP routes, WebSocket upgrades
     (`/jobs/{id}/events`), and transfer refreshes (`/jobs/{id}/transfer-refresh`).
