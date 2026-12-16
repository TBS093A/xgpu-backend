"""The sharing rules of ``xgpu/authz/policy.py``, checked directly against PostgreSQL.

The HTTP tests reach these rules through a few endpoints each. Here every branch is pinned on
its own: legacy group roles and flags, the personal / public / group-shared visibility of an
object, and strict tenant isolation for project-scoped objects and project-pinned credentials.
"""

from __future__ import annotations

import itertools
from types import SimpleNamespace

import pytest

from xgpu.auth.principal import Principal
from xgpu.authz import policy
from xgpu.authz.policy import DATASETS, SharedResource
from xgpu.catalog.models import Dataset
from xgpu.compute.models import Server
from xgpu.db import SessionLocal
from xgpu.groups.models import Group, GroupDataset, GroupMember, GroupServer
from xgpu.identity.models import User, UserRole
from xgpu.tenancy.models import Organization, PrincipalKind, Project, ProjectMember, ProjectRole

_ids = itertools.count(1)

# Datasets without the project column, without group links and public flag: the other shapes of
# SharedResource that `visible` has to handle.
UNSCOPED_DATASETS = SharedResource("Dataset", Dataset, project_column=None)
PRIVATE_DATASETS = SharedResource("Dataset", Dataset)


@pytest.fixture
def db():
    with SessionLocal() as session:
        yield session


def user(db, role=UserRole.USER) -> User:
    n = next(_ids)
    row = User(login=f"user{n}", email=f"user{n}@example.test", password="x", role=role)
    db.add(row)
    db.flush()
    return row


def group(db, admin: User, **flags) -> Group:
    row = Group(name=f"group{next(_ids)}", admin_id=admin.id, **flags)
    db.add(row)
    db.flush()
    return row


def member(db, grp: Group, who: User, role: UserRole) -> None:
    db.add(GroupMember(group_id=grp.id, user_id=who.id, role=role))
    db.flush()


def project(db, *members: tuple[User, ProjectRole]) -> Project:
    n = next(_ids)
    org = Organization(slug=f"org{n}", name=f"org{n}")
    db.add(org)
    db.flush()
    row = Project(organization_id=org.id, slug=f"p{n}", name=f"p{n}")
    db.add(row)
    db.flush()
    for who, role in members:
        db.add(ProjectMember(project_id=row.id, user_id=who.id, role=role))
    db.flush()
    return row


def dataset(db, owner: User, *, project_id=None, public=False, shared_with: Group | None = None) -> Dataset:
    row = Dataset(user_id=owner.id, name=f"ds{next(_ids)}", path="p/", project_id=project_id, is_public=public)
    db.add(row)
    db.flush()
    if shared_with is not None:
        db.add(GroupDataset(group_id=shared_with.id, dataset_id=row.id))
        db.flush()
    return row


def pinned(who: User | None, project_id: int, kind=PrincipalKind.PAT) -> Principal:
    return Principal(kind=kind, actor_id="pat:1", scopes=frozenset({"*"}), user=who, project_id=project_id)


def service_account() -> Principal:
    return Principal(kind=PrincipalKind.SERVICE_ACCOUNT, actor_id="sa:1", scopes=frozenset({"*"}))


def ids(query) -> set[int]:
    return {row.id for row in query.all()}


# --- legacy groups ------------------------------------------------------------------------------


def test_group_permission_needs_the_group_and_a_membership_or_its_admin(db):
    admin, alice, bob = user(db), user(db), user(db)
    grp = group(db, admin)
    member(db, grp, alice, UserRole.PRO_USER)

    assert policy.check_group_permissions(db, grp.id + 1000, admin.id) is False
    assert policy.check_group_permissions(db, grp.id, admin.id, UserRole.USER) is True
    assert policy.check_group_permissions(db, grp.id, bob.id) is False
    assert policy.check_group_permissions(db, grp.id, alice.id) is True
    assert policy.check_group_permissions(db, grp.id, alice.id, UserRole.PRO_USER) is True
    assert policy.check_group_permissions(db, grp.id, alice.id, UserRole.USER) is False
    # A membership counts only in its own group.
    other_grp = group(db, admin)
    assert policy.check_group_permissions(db, other_grp.id, alice.id) is False
    assert policy.check_object_permissions(db, other_grp.id, alice.id, alice.id) is False
    assert policy.check_object_remove_permissions(db, other_grp.id, alice.id, bob.id) is False


def test_writing_another_members_object_follows_the_flag_of_the_writers_role(db):
    admin, owner, plain, pro, boss, outsider = (user(db) for _ in range(6))
    grp = group(db, admin, user_write_allowed=True, moderator_write_allowed=False)
    for who, role in ((owner, UserRole.USER), (plain, UserRole.USER), (pro, UserRole.PRO_USER), (boss, UserRole.ADMIN)):
        member(db, grp, who, role)
    check = policy.check_object_permissions

    assert check(db, grp.id + 1000, admin.id, owner.id, is_write=True) is False
    assert check(db, grp.id, admin.id, owner.id, is_write=True) is True
    assert check(db, grp.id, outsider.id, owner.id) is False
    assert check(db, grp.id, owner.id, owner.id, is_write=True) is True
    assert check(db, grp.id, pro.id, owner.id) is True  # reading needs only the membership
    assert check(db, grp.id, plain.id, owner.id, is_write=True) is True  # user_write_allowed
    assert check(db, grp.id, pro.id, owner.id, is_write=True) is False  # moderator_write_allowed
    assert check(db, grp.id, boss.id, owner.id, is_write=True) is True

    grp.user_write_allowed, grp.moderator_write_allowed = False, True
    db.flush()
    assert check(db, grp.id, plain.id, owner.id, is_write=True) is False
    assert check(db, grp.id, pro.id, owner.id, is_write=True) is True


def test_removing_another_members_object_follows_the_remove_flag_of_the_role(db):
    admin, owner, plain, pro, boss, outsider = (user(db) for _ in range(6))
    grp = group(db, admin, user_remove_allowed=True, moderator_remove_allowed=False)
    for who, role in ((plain, UserRole.USER), (pro, UserRole.PRO_USER), (boss, UserRole.ADMIN)):
        member(db, grp, who, role)
    check = policy.check_object_remove_permissions

    assert check(db, grp.id + 1000, admin.id, owner.id) is False
    assert check(db, grp.id, admin.id, owner.id) is True
    assert check(db, grp.id, owner.id, owner.id) is True  # the owner, even without a membership
    assert check(db, grp.id, outsider.id, owner.id) is False
    assert check(db, grp.id, plain.id, owner.id) is True
    assert check(db, grp.id, pro.id, owner.id) is False
    assert check(db, grp.id, boss.id, owner.id) is False  # no flag lets an ADMIN-role member remove

    grp.user_remove_allowed, grp.moderator_remove_allowed = False, True
    db.flush()
    assert check(db, grp.id, plain.id, owner.id) is False
    assert check(db, grp.id, pro.id, owner.id) is True


def test_readable_groups_are_the_administered_ones_and_memberships_whose_role_may_read(db):
    me, other = user(db), user(db)
    mine = group(db, me, user_read_allowed=False, moderator_read_allowed=False)
    as_user_open = group(db, other, user_read_allowed=True, moderator_read_allowed=False)
    as_user_closed = group(db, other, user_read_allowed=False, moderator_read_allowed=True)
    as_pro_open = group(db, other, user_read_allowed=False, moderator_read_allowed=True)
    as_pro_closed = group(db, other, user_read_allowed=True, moderator_read_allowed=False)
    as_admin = group(db, other, user_read_allowed=False, moderator_read_allowed=False)
    not_mine = group(db, other)
    member(db, as_user_open, me, UserRole.USER)
    member(db, as_user_closed, me, UserRole.USER)
    member(db, as_pro_open, me, UserRole.PRO_USER)
    member(db, as_pro_closed, me, UserRole.PRO_USER)
    member(db, as_admin, me, UserRole.ADMIN)

    readable = policy.readable_group_ids(db, me.id)

    assert readable == {mine.id, as_user_open.id, as_pro_open.id, as_admin.id}
    assert not_mine.id not in readable


# --- visible ------------------------------------------------------------------------------------


def test_a_user_sees_own_public_group_shared_and_member_project_objects_only(db):
    me, other, admin = user(db), user(db), user(db)
    shared = group(db, admin)
    member(db, shared, me, UserRole.USER)
    unreadable = group(db, admin, user_read_allowed=False)
    member(db, unreadable, me, UserRole.USER)
    mine_p = project(db, (me, ProjectRole.VIEWER))
    foreign_p = project(db, (other, ProjectRole.OWNER))

    own = dataset(db, me)
    public = dataset(db, other, public=True)
    via_group = dataset(db, other, shared_with=shared)
    via_unreadable_group = dataset(db, other, shared_with=unreadable)
    private = dataset(db, other)
    in_my_project = dataset(db, other, project_id=mine_p.id)
    own_in_foreign_project = dataset(db, me, project_id=foreign_p.id)
    public_in_foreign_project = dataset(db, other, project_id=foreign_p.id, public=True)

    seen = ids(policy.visible(db, me, DATASETS))

    assert seen == {own.id, public.id, via_group.id, in_my_project.id}
    for hidden in (via_unreadable_group, private, own_in_foreign_project, public_in_foreign_project):
        assert hidden.id not in seen


def test_without_projects_only_personal_objects_are_seen(db):
    me, other = user(db), user(db)
    own, _private, public = dataset(db, me), dataset(db, other), dataset(db, other, public=True)
    elsewhere = project(db, (other, ProjectRole.OWNER))
    dataset(db, me, project_id=elsewhere.id)

    assert ids(policy.visible(db, me, DATASETS)) == {own.id, public.id}
    assert ids(policy.visible(db, me, PRIVATE_DATASETS)) == {own.id}


def test_a_resource_without_a_project_column_or_group_link_shows_own_objects(db):
    me, other, admin = user(db), user(db), user(db)
    shared = group(db, admin)
    member(db, shared, me, UserRole.USER)
    own = dataset(db, me)
    dataset(db, other, shared_with=shared)
    dataset(db, other)

    assert ids(policy.visible(db, me, PRIVATE_DATASETS)) == {own.id}
    assert ids(policy.visible(db, me, UNSCOPED_DATASETS)) == {own.id}
    p = project(db, (me, ProjectRole.OWNER))
    assert ids(policy.visible(db, me, UNSCOPED_DATASETS, project_id=p.id)) == set()


def test_filtering_by_project_needs_a_membership_of_that_project(db):
    me, other = user(db), user(db)
    mine = project(db, (me, ProjectRole.MEMBER))
    foreign = project(db, (other, ProjectRole.OWNER))
    in_mine = dataset(db, other, project_id=mine.id)
    dataset(db, other, project_id=foreign.id)
    dataset(db, me)

    assert ids(policy.visible(db, me, DATASETS, project_id=mine.id)) == {in_mine.id}
    assert ids(policy.visible(db, me, DATASETS, project_id=foreign.id)) == set()


def test_an_admin_sees_everything_or_one_project(db):
    admin, other = user(db, UserRole.ADMIN), user(db)
    p = project(db, (other, ProjectRole.OWNER))
    personal, scoped = dataset(db, other), dataset(db, other, project_id=p.id)

    assert ids(policy.visible(db, admin, DATASETS)) == {personal.id, scoped.id}
    assert ids(policy.visible(db, admin, DATASETS, project_id=p.id)) == {scoped.id}
    assert ids(policy.visible(db, admin, UNSCOPED_DATASETS, project_id=p.id)) == {personal.id, scoped.id}


def test_a_project_pinned_credential_sees_only_its_project(db):
    me, other = user(db), user(db)
    p = project(db, (me, ProjectRole.OWNER))
    q = project(db, (me, ProjectRole.OWNER))
    in_p = dataset(db, other, project_id=p.id)
    dataset(db, me, project_id=q.id)
    dataset(db, me)
    token = pinned(me, p.id)

    assert ids(policy.visible(db, token, DATASETS)) == {in_p.id}
    assert ids(policy.visible(db, token, DATASETS, project_id=p.id)) == {in_p.id}
    assert ids(policy.visible(db, token, DATASETS, project_id=q.id)) == set()
    assert ids(policy.visible(db, token, UNSCOPED_DATASETS)) == set()


def test_a_service_account_without_a_project_sees_nothing(db):
    me = user(db)
    dataset(db, me, public=True)

    assert ids(policy.visible(db, service_account(), DATASETS)) == set()


# --- can_read / can_edit / can_remove -------------------------------------------------------------


def test_can_read(db):
    me, other, admin = user(db), user(db), user(db, UserRole.ADMIN)
    shared = group(db, admin)
    member(db, shared, me, UserRole.USER)
    p = project(db, (me, ProjectRole.VIEWER))
    foreign = project(db, (other, ProjectRole.OWNER))
    own, private = dataset(db, me), dataset(db, other)
    via_group = dataset(db, other, shared_with=shared)
    in_p, in_foreign = dataset(db, other, project_id=p.id), dataset(db, me, project_id=foreign.id)

    assert policy.can_read(db, me, own, DATASETS) is True
    assert policy.can_read(db, me, via_group, DATASETS) is True
    assert policy.can_read(db, me, private, DATASETS) is False
    assert policy.can_read(db, me, in_p, DATASETS) is True
    assert policy.can_read(db, me, in_foreign, DATASETS) is False  # owning it is not enough
    assert policy.can_read(db, admin, in_foreign, DATASETS) is True
    assert policy.can_read(db, admin, private, DATASETS) is True
    assert policy.can_read(db, pinned(me, p.id), in_p, DATASETS) is True
    assert policy.can_read(db, pinned(me, p.id), in_foreign, DATASETS) is False
    assert policy.can_read(db, pinned(me, p.id), own, DATASETS) is False
    assert policy.can_read(db, service_account(), own, DATASETS) is False


def test_can_edit(db):
    me, other, boss = user(db), user(db), user(db)
    admin = user(db, UserRole.ADMIN)
    p = project(db, (me, ProjectRole.MEMBER), (boss, ProjectRole.ADMIN), (other, ProjectRole.VIEWER))
    mine_in_p, others_in_p = dataset(db, me, project_id=p.id), dataset(db, other, project_id=p.id)
    viewers_own = others_in_p
    own, private = dataset(db, me), dataset(db, other)

    assert policy.can_edit(me, own) is True
    assert policy.can_edit(me, private) is False
    assert policy.can_edit(me, mine_in_p, db=db) is True
    assert policy.can_edit(me, mine_in_p) is False  # no session: the membership cannot be checked
    assert policy.can_edit(me, others_in_p, db=db) is False  # MEMBER: own objects only
    assert policy.can_edit(boss, others_in_p, db=db) is True  # ADMIN of the project
    assert policy.can_edit(other, viewers_own, db=db) is False  # VIEWER is read-only
    assert policy.can_edit(admin, private) is True
    assert policy.can_edit(pinned(me, p.id), others_in_p) is True
    assert policy.can_edit(pinned(me, p.id + 1000), mine_in_p) is False
    assert policy.can_edit(service_account(), own) is False
    stranger = user(db)
    assert policy.can_edit(stranger, mine_in_p, db=db) is False


def test_can_remove(db):
    me, other, admin = user(db), user(db), user(db)
    open_group = group(db, admin, user_remove_allowed=True)
    closed_group = group(db, admin, user_remove_allowed=False)
    administered = group(db, me)
    for grp in (open_group, closed_group):
        member(db, grp, me, UserRole.USER)
    p = project(db, (me, ProjectRole.MEMBER), (other, ProjectRole.VIEWER))

    own = dataset(db, me)
    removable = dataset(db, other, shared_with=open_group)
    not_removable = dataset(db, other, shared_with=closed_group)
    in_administered = dataset(db, other, shared_with=administered)
    private = dataset(db, other)
    mine_in_p, viewers_in_p = dataset(db, me, project_id=p.id), dataset(db, other, project_id=p.id)

    assert policy.can_remove(db, me, own, DATASETS) is True
    assert policy.can_remove(db, me, removable, DATASETS) is True
    assert policy.can_remove(db, me, not_removable, DATASETS) is False
    assert policy.can_remove(db, me, in_administered, DATASETS) is True
    assert policy.can_remove(db, me, private, DATASETS) is False
    assert policy.can_remove(db, me, removable, SharedResource("Dataset", Dataset)) is False  # no links
    assert policy.can_remove(db, me, mine_in_p, DATASETS) is True
    assert policy.can_remove(db, other, viewers_in_p, DATASETS) is False
    # A project object is never removable through a group share.
    shared_in_p = dataset(db, other, project_id=p.id, shared_with=administered)
    assert policy.can_remove(db, me, shared_in_p, DATASETS) is False
    assert policy.can_remove(db, pinned(None, p.id + 1000, PrincipalKind.SERVICE_ACCOUNT), removable, DATASETS) is False


# --- servers ------------------------------------------------------------------------------------


def test_usable_servers_come_from_readable_groups(db):
    me, admin = user(db), user(db)
    readable = group(db, admin)
    closed = group(db, admin, user_read_allowed=False)
    member(db, readable, me, UserRole.USER)
    member(db, closed, me, UserRole.USER)
    servers = []
    for grp in (readable, closed):
        server = Server(user_id=admin.id, name=f"srv{next(_ids)}", token_hash=f"{next(_ids):064d}")
        db.add(server)
        db.flush()
        db.add(GroupServer(group_id=grp.id, server_id=server.id))
        servers.append(server)
    db.flush()

    assert policy.usable_server_ids_via_groups(db, me.id) == {servers[0].id}
    assert policy.usable_server_ids_via_groups(db, admin.id) == {s.id for s in servers}
    assert policy.usable_server_ids_via_groups(db, user(db).id) == set()


@pytest.mark.parametrize(
    ("owner", "shared", "groups", "usable"),
    [(1, False, set(), True), (2, True, set(), True), (2, False, {7}, True), (2, False, {8}, False)],
)
def test_a_job_runs_on_own_shared_or_group_servers(owner, shared, groups, usable):
    server = SimpleNamespace(id=7, user_id=owner, is_shared=shared)

    assert policy.can_use_server(1, server, groups) is usable
