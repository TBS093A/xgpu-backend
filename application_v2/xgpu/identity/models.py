import enum

import bcrypt
from sqlalchemy import Boolean, Column, DateTime, Enum, ForeignKey, Integer, String
from sqlalchemy.orm import relationship

from xgpu.db import Base

# bcrypt reads at most 72 bytes of a password. passlib, which made the hashes already stored,
# cut longer passwords to 72 bytes silently; bcrypt 5 raises instead, so cut them here the same way.
BCRYPT_MAX_PASSWORD_BYTES = 72


def _password_bytes(password: str) -> bytes:
    return password.encode("utf-8")[:BCRYPT_MAX_PASSWORD_BYTES]


def get_password_hash(password: str) -> str:
    """A bcrypt hash (``$2b$``, 12 rounds), the same format passlib produced."""
    return bcrypt.hashpw(_password_bytes(password), bcrypt.gensalt(rounds=12)).decode("ascii")


def verify_password(plain_password: str, hashed_password: str | None) -> bool:
    """True when the password matches; False for a missing or malformed hash."""
    if not hashed_password:
        return False
    try:
        return bcrypt.checkpw(_password_bytes(plain_password), hashed_password.encode("ascii"))
    except ValueError:
        return False


class UserRole(str, enum.Enum):
    USER = "USER"
    PRO_USER = "PRO_USER"
    ADMIN = "ADMIN"
    SUPER_ADMIN = "SUPER_ADMIN"


ADMIN_ROLES = (UserRole.ADMIN, UserRole.SUPER_ADMIN)


class User(Base):
    __tablename__ = "users"
    id = Column(Integer, primary_key=True, index=True)
    login = Column(String, unique=True, index=True)
    password = Column(String)
    email = Column(String, unique=True, index=True)
    avatar = Column(String, nullable=True)  # base64 string
    role = Column(Enum(UserRole), default=UserRole.USER)
    is_active = Column(Boolean, default=True)
    is_banned = Column(Boolean, default=False)
    objections = Column(String, nullable=True)
    # per-user limits (xgpu.quotas); None: the defaults of the role and the settings
    max_priority = Column(Integer, nullable=True)
    max_guest_tasks = Column(Integer, nullable=True)

    tokens = relationship("Token", back_populates="user", cascade="all, delete-orphan")
    three_d_models = relationship("ThreeDModel", back_populates="user")
    ai_models = relationship("AiModel", back_populates="user")
    renders = relationship("ThreeDRender", back_populates="user")
    datasets = relationship("Dataset", back_populates="user")
    servers = relationship("Server", back_populates="user")
    owned_groups = relationship("Group", back_populates="admin", foreign_keys="Group.admin_id")
    group_memberships = relationship("GroupMember", back_populates="user", cascade="all, delete-orphan")

    @property
    def is_admin(self) -> bool:
        return self.role in ADMIN_ROLES

    def verify_password(self, password: str) -> bool:
        return verify_password(password, self.password)


class Token(Base):
    __tablename__ = "tokens"
    id = Column(Integer, primary_key=True, index=True)
    user_id = Column(Integer, ForeignKey("users.id", ondelete="CASCADE"))
    expiration = Column(DateTime)
    token_hash = Column(String(64), unique=True, index=True, nullable=False)  # see xgpu.auth.tokens
    user = relationship("User", back_populates="tokens")
