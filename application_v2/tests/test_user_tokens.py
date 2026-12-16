"""User session tokens: what a login issues, and that tokens issued before the move to PyJWT still work."""

from __future__ import annotations

from datetime import datetime

import jwt
import pytest

from xgpu.auth.tokens import hash_token
from xgpu.config import get_settings
from xgpu.db import SessionLocal
from xgpu.identity.models import Token, User, UserRole
from xgpu.identity.service import create_user_token, revoke_token, verify_token

# Issued by python-jose 3.4.0 (the library before PyJWT) for these claims, HS256 and the test
# SECRET_KEY of conftest.py:
# {"sub": "legacy", "id": 1, "email": "legacy@example.test", "role": "USER",
#  "exp": datetime(2099, 1, 1), "jti": "0123456789abcdef"}
JOSE_TOKEN = (
    "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9."
    "eyJzdWIiOiJsZWdhY3kiLCJpZCI6MSwiZW1haWwiOiJsZWdhY3lAZXhhbXBsZS50ZXN0Iiwicm9sZSI6IlVTRVIiLCJleHAiOjQwNzA5MDg4MDAsImp0aSI6IjAxMjM0NTY3ODlhYmNkZWYifQ."
    "5TXLAJ0vxSp0HfGG8_3TbG30Oz99Gs9AkFgaUsaAzAE"
)
JOSE_CLAIMS = {
    "sub": "legacy",
    "id": 1,
    "email": "legacy@example.test",
    "role": "USER",
    "exp": datetime(2099, 1, 1),
    "jti": "0123456789abcdef",
}


@pytest.fixture
def db():
    with SessionLocal() as session:
        yield session


def _user(db, login: str = "alice") -> User:
    user = User(login=login, email=f"{login}@example.test", password="x", role=UserRole.PRO_USER)
    db.add(user)
    db.commit()
    return user


def test_the_same_claims_give_the_same_token_as_python_jose():
    assert jwt.encode(JOSE_CLAIMS, get_settings().secret_key, algorithm="HS256") == JOSE_TOKEN


def test_a_login_token_is_an_hs256_jwt_with_the_user_claims_and_the_stored_expiry(db):
    user = _user(db)
    settings = get_settings()

    token = create_user_token(user, db)

    assert jwt.get_unverified_header(token) == {"alg": settings.secret_key_algorithm, "typ": "JWT"}
    claims = jwt.decode(token, settings.secret_key, algorithms=[settings.secret_key_algorithm])
    assert (claims["sub"], claims["id"], claims["email"], claims["role"]) == (
        "alice",
        user.id,
        "alice@example.test",
        "PRO_USER",
    )
    stored = db.query(Token).filter(Token.token_hash == hash_token(token)).one()
    # `exp` is the stored (naive UTC) expiry, to the second.
    assert claims["exp"] == int((stored.expiration - datetime(1970, 1, 1)).total_seconds())
    assert verify_token(token, db).id == user.id

    revoke_token(token, db)
    db.commit()
    assert verify_token(token, db) is None


def test_a_token_issued_before_pyjwt_still_signs_in(db):
    user = _user(db, "legacy")
    db.add(Token(user_id=user.id, expiration=datetime(2099, 1, 1), token_hash=hash_token(JOSE_TOKEN)))
    db.commit()

    assert verify_token(JOSE_TOKEN, db).id == user.id
