"""Organization -> Group -> Project: groups belong to an organization, projects to one of its groups,
and the organization dashboard aggregates them for the people who may see them."""

from __future__ import annotations

from xgpu.compute.models import Server, ServerStatus
from xgpu.db import unit_of_work
from xgpu.jobs.models import Job


def _project(api, headers, org_id: int, slug: str, group_id: int | None = None):
    return api.client.post(
        f"/organizations/{org_id}/projects",
        json={"slug": slug, "name": slug.title(), "group_id": group_id},
        headers=headers,
    )


def test_groups_live_in_an_organization_and_hold_its_projects(api):
    alice = api.user("alice")
    bob = api.user("bob")
    acme = api.organization(alice, "acme")
    other = api.organization(bob, "other")

    # a group needs an organization the caller shapes
    missing = api.client.post("/groups", json={"name": "loose", "description": "d"}, headers=alice)
    assert missing.status_code == 422
    foreign = api.client.post(
        "/groups", json={"name": "intruder", "description": "d", "organization_id": acme["id"]}, headers=bob
    )
    assert foreign.status_code == 403
    research = api.group(alice, "research", acme["id"])
    assert research["organization_id"] == acme["id"]
    bobs = api.group(bob, "bobs", other["id"])

    created = _project(api, alice, acme["id"], "vision", research["id"])
    assert created.status_code == 201, created.text
    project = created.json()
    assert project["group_id"] == research["id"]
    # a project never sits in a group of another organization
    assert _project(api, alice, acme["id"], "cross", bobs["id"]).status_code == 422

    moved = api.client.put(f"/projects/{project['id']}/group", json={"group_id": None}, headers=alice)
    assert moved.status_code == 200 and moved.json()["group_id"] is None
    assert (
        api.client.put(f"/projects/{project['id']}/group", json={"group_id": bobs["id"]}, headers=alice).status_code
        == 422
    )
    assert (
        api.client.put(f"/projects/{project['id']}/group", json={"group_id": research["id"]}, headers=bob).status_code
        == 403
    )
    back = api.client.put(f"/projects/{project['id']}/group", json={"group_id": research["id"]}, headers=alice)
    assert back.json()["group_id"] == research["id"]

    # an attached group never changes organization; deleting it keeps its projects, ungrouped
    assert (
        api.client.put(f"/groups/{research['id']}", json={"organization_id": other["id"]}, headers=alice).status_code
        == 409
    )
    assert api.client.delete(f"/groups/{research['id']}", headers=alice).status_code == 200
    assert api.client.get(f"/projects/{project['id']}", headers=alice).json()["group_id"] is None


def test_a_group_from_before_the_hierarchy_is_adopted_by_an_organization_owner(api):
    alice = api.user("alice")
    group = api.group(alice, "legacy")
    acme = api.organization(alice, "acme")
    with unit_of_work() as db:
        from xgpu.groups.models import Group

        db.get(Group, group["id"]).organization_id = None
    adopted = api.client.put(f"/groups/{group['id']}", json={"organization_id": acme["id"]}, headers=alice)
    assert adopted.status_code == 200, adopted.text
    assert adopted.json()["organization_id"] == acme["id"]


def test_organization_overview_aggregates_groups_projects_and_is_scoped_to_the_viewer(api):
    alice = api.user("alice")
    bob = api.user("bob")
    carol = api.user("carol")
    acme = api.organization(alice, "acme")
    research = api.group(alice, "research", acme["id"])
    vision = _project(api, alice, acme["id"], "vision", research["id"]).json()
    ops = _project(api, alice, acme["id"], "ops").json()
    api.client.post(
        f"/projects/{vision['id']}/members", json={"user_id": api.user_id(bob), "role": "MEMBER"}, headers=alice
    )

    node = api.server(alice, name="gpu-1")
    model = api.blend_model(alice)
    job = api.render_job(alice, model["id"])
    with unit_of_work() as db:
        server = db.get(Server, node["id"])
        server.project_id = vision["id"]
        server.status = ServerStatus.ONLINE
        db.get(Job, job["id"]).project_id = vision["id"]

    owner_view = api.client.get(f"/organizations/{acme['id']}/overview", headers=alice)
    assert owner_view.status_code == 200, owner_view.text
    body = owner_view.json()
    assert body["can_manage"] is True
    assert [g["name"] for g in body["groups"]] == ["research"]
    assert body["groups"][0]["project_ids"] == [vision["id"]]
    assert body["ungrouped_project_ids"] == [ops["id"]]
    rows = {p["slug"]: p for p in body["projects"]}
    assert rows["vision"]["member_count"] == 2
    assert rows["vision"]["server_count"] == 1 and rows["vision"]["servers_online"] == 1
    assert rows["vision"]["jobs_running"] + rows["vision"]["jobs_pending"] == 1
    assert rows["vision"]["spend_30d"] == "0.00" and rows["vision"]["budget"] is None
    assert body["totals"]["projects"] == 2 and body["totals"]["servers"] == 1

    # a project member sees the organization, but only their project and the group holding it
    assert [o["slug"] for o in api.client.get("/organizations", headers=bob).json()] == ["acme"]
    member_view = api.client.get(f"/organizations/{acme['id']}/overview", headers=bob).json()
    assert member_view["can_manage"] is False
    assert [p["slug"] for p in member_view["projects"]] == ["vision"]
    assert [g["id"] for g in member_view["groups"]] == [research["id"]]

    # an outsider does not learn the organization exists
    assert api.client.get(f"/organizations/{acme['id']}/overview", headers=carol).status_code == 404
