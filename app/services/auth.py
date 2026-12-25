from functools import lru_cache
from typing import Any, Dict

import jwt
from fastapi import Depends, HTTPException, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from jwt import PyJWKClient

from app.core.config import settings

_bearer = HTTPBearer(auto_error=False)


@lru_cache(maxsize=1)
def _get_jwks_client() -> PyJWKClient:
    return PyJWKClient(settings.CLERK_JWKS_URL, cache_keys=True)


def get_current_user(
    credentials: HTTPAuthorizationCredentials | None = Depends(_bearer),
) -> Dict[str, Any]:
    # Local-only convenience. Production settings reject missing Clerk config.
    if settings.APP_ENV.lower() != "production" and not settings.CLERK_JWKS_URL:
        return {"id": "local-development", "email": "local@localhost"}

    if credentials is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Sign in is required",
            headers={"WWW-Authenticate": "Bearer"},
        )

    try:
        signing_key = _get_jwks_client().get_signing_key_from_jwt(credentials.credentials)
        claims = jwt.decode(
            credentials.credentials,
            signing_key.key,
            algorithms=["RS256"],
            issuer=settings.CLERK_ISSUER,
            options={"verify_aud": False},
        )
        allowed_origins = settings.CORS_ORIGINS if isinstance(settings.CORS_ORIGINS, list) else [settings.CORS_ORIGINS]
        authorized_party = claims.get("azp")
        if settings.APP_ENV.lower() == "production" and authorized_party not in allowed_origins:
            raise ValueError("Token was issued for an untrusted origin")
        subject = claims.get("sub")
        if not isinstance(subject, str) or not subject:
            raise ValueError("Token has no user subject")
        return {"id": subject, "claims": claims}
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or expired sign-in token",
            headers={"WWW-Authenticate": "Bearer"},
        ) from exc


def get_current_bank_id(user: Dict[str, Any]) -> str:
    """Resolve the bank tenant from Clerk organization/metadata claims.

    Local development falls back to a stable local tenant. Production requires
    the Clerk organization claim or a bank_id public metadata claim so records
    cannot silently cross bank boundaries.
    """
    claims = user.get("claims") or {}
    public_metadata = claims.get("public_metadata") or claims.get("metadata") or {}
    bank_id = (
        claims.get("org_id")
        or claims.get("organization_id")
        or public_metadata.get("bank_id")
    )
    if isinstance(bank_id, str) and bank_id.strip():
        return bank_id.strip()
    if settings.APP_ENV.lower() != "production":
        return "local-bank"
    raise HTTPException(
        status_code=status.HTTP_403_FORBIDDEN,
        detail="Your Clerk account is not assigned to a bank organization",
    )
