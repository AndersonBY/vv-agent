"""Local Ed25519 signing and public-key verification for S1 ledgers."""

import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from functools import cache, lru_cache
from operator import call
from types import BuiltinMethodType

from cryptography.exceptions import InvalidSignature, UnsupportedAlgorithm
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey, Ed25519PublicKey

from vv_agent.kernel._sql import _CHECKPOINT_DOMAIN, _INPUT_ADMISSION_DOMAIN, LedgerIntegrityError

_VERIFIED_SIGNATURE_LIMIT = 1024
_CACHEABLE_MESSAGE_BYTES = 1024
_PROOF_ID = rb'"[A-Za-z0-9._:/-]+"'
_PROOF_UINT = rb"(?:0|[1-9][0-9]{0,15})"
_PROOF_DIGEST = rb'"[0-9a-f]{64}"'

# Only closed checkpoint and admission metadata with simple identifiers may be retained.
_CACHEABLE_PROOFS = (
    re.compile(
        rb'\{"chain_digest":%s,"domain":"%s","key_id":%s,"seq":%s,"session_id":%s,"signed_ms":%s,"tenant_id":%s\}'
        % (_PROOF_DIGEST, re.escape(_CHECKPOINT_DOMAIN.encode()), _PROOF_ID, _PROOF_UINT, _PROOF_ID, _PROOF_UINT, _PROOF_ID)
    ),
    re.compile(
        rb'\{"body_digest":%s,"domain":"%s","input_id":%s,"input_seq":%s,"key_id":%s,"received_ms":%s,'
        rb'"session_id":%s,"signed_ms":%s,"tenant_id":%s\}'
        % (
            _PROOF_DIGEST,
            re.escape(_INPUT_ADMISSION_DOMAIN.encode()),
            _PROOF_ID,
            _PROOF_UINT,
            _PROOF_ID,
            _PROOF_UINT,
            _PROOF_ID,
            _PROOF_UINT,
            _PROOF_ID,
        )
    ),
)


@cache
def _native_public_key_type() -> type[Ed25519PublicKey] | None:
    try:
        # Use the encoded base point to discover the backend type via the public factory.
        return type(Ed25519PublicKey.from_public_bytes(b"\x58" + b"\x66" * 31))
    except UnsupportedAlgorithm:
        return None


@dataclass(frozen=True)
class _Ed25519KeyBinding:
    key_id: str
    private_key: Ed25519PrivateKey = field(repr=False)

    def sign(self, message: bytes) -> bytes:
        return self.private_key.sign(message)


class Ed25519LedgerVerifier:
    """Verify with trusted public keys, including retired keys retained for reads."""

    def __init__(self, public_keys: Mapping[str, Ed25519PublicKey]) -> None:
        self._public_keys = dict(public_keys)
        if not self._public_keys or any(not isinstance(key_id, str) or not key_id.strip() for key_id in self._public_keys):
            raise ValueError("ledger verification requires nonempty key identifiers")
        if any(not isinstance(key, Ed25519PublicKey) for key in self._public_keys.values()):
            raise ValueError("ledger verification requires Ed25519 public keys")
        self._verified_signature = lru_cache(maxsize=_VERIFIED_SIGNATURE_LIMIT)(call)

    def bind_key(self) -> _Ed25519KeyBinding:
        raise LedgerIntegrityError("public-key ledger verification cannot sign")

    def verify(self, key_id: str, message: bytes, signature: bytes) -> bool:
        public_key = self._public_keys.get(key_id)
        if public_key is None:
            return False
        try:
            verify_signature = public_key.verify
            # Custom key implementations may enforce their own live policy.
            if (
                type(message) is bytes
                and len(message) <= _CACHEABLE_MESSAGE_BYTES
                and type(signature) is bytes
                and len(signature) == 64
                and type(public_key) is _native_public_key_type()
                and type(verify_signature) is BuiltinMethodType
                and verify_signature.__self__ is public_key
                and any(pattern.fullmatch(message) for pattern in _CACHEABLE_PROOFS)
            ):
                self._verified_signature(verify_signature, signature, message)
            else:
                verify_signature(signature, message)
        except InvalidSignature:
            return False
        return True


class Ed25519LedgerSigner(Ed25519LedgerVerifier):
    """Sign with one active key and verify retained history across key rotation."""

    def __init__(
        self,
        key_id: str,
        private_key: Ed25519PrivateKey,
        *,
        retired_keys: Mapping[str, Ed25519PublicKey] | None = None,
    ) -> None:
        public_keys = dict(retired_keys or {})
        if key_id in public_keys:
            raise ValueError("active ledger key identifier is already assigned to a retired key")
        if not isinstance(private_key, Ed25519PrivateKey):
            raise ValueError("ledger signing requires an Ed25519 private key")
        public_keys[key_id] = private_key.public_key()
        super().__init__(public_keys)
        self._binding = _Ed25519KeyBinding(key_id, private_key)

    def bind_key(self) -> _Ed25519KeyBinding:
        return self._binding
