"""Password hashing: bcrypt used directly, compatible with the hashes passlib stored before."""

from __future__ import annotations

import pytest

from xgpu.identity.models import get_password_hash, verify_password

# Made by passlib 1.7.4 with bcrypt 4.0.1 and CryptContext(schemes=["bcrypt"]), as xgpu did.
PASSLIB_SHORT = ("correct horse battery staple", "$2b$12$zBIjC/lKLO1VaJKorti9eOw00rX8W0A8wescEesRbBCzm9.SVAI5m")
# 101 bytes of UTF-8: passlib hashed only the first 72.
PASSLIB_LONG = (
    "ż" * 40 + "-tail-beyond-72-bytes",
    "$2b$12$wzmQOoRrCr.qGhP91QQax.op.HEDLFcB9hgP7jE4DX1hdrWcfXZ.O",
)


@pytest.mark.parametrize(("password", "stored"), [PASSLIB_SHORT, PASSLIB_LONG])
def test_hashes_stored_by_passlib_still_verify(password, stored):
    assert verify_password(password, stored) is True
    assert verify_password(password + "!", stored) is (len(password.encode()) > 72)
    assert verify_password("wrong", stored) is False


def test_a_new_hash_has_the_format_passlib_used_and_verifies():
    stored = get_password_hash("s3cret-pass")

    assert stored.startswith("$2b$12$") and len(stored) == 60
    assert verify_password("s3cret-pass", stored) is True
    assert verify_password("s3cret-pasS", stored) is False
    assert get_password_hash("s3cret-pass") != stored  # salted


def test_a_password_longer_than_72_bytes_hashes_its_first_72_bytes():
    long = "a" * 72
    stored = get_password_hash(long + "anything")

    assert verify_password(long, stored) is True
    assert verify_password(long + "else", stored) is True


@pytest.mark.parametrize("stored", [None, "", "not-a-bcrypt-hash", "$2b$12$short"])
def test_a_missing_or_malformed_hash_never_verifies(stored):
    assert verify_password("anything", stored) is False
