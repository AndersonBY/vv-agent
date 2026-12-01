"""Version-bound Aliyun KMS ledger signing and offline public-key verification."""

from __future__ import annotations

import asyncio
import base64
import re
from collections.abc import Callable, Mapping
from contextlib import AbstractContextManager, suppress
from copy import copy
from dataclasses import dataclass, field
from hashlib import sha256
from importlib import import_module
from time import monotonic_ns
from typing import TYPE_CHECKING, Any, Literal, Protocol

from cryptography.exceptions import InvalidSignature, UnsupportedAlgorithm
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.asymmetric import padding, rsa
from cryptography.hazmat.primitives.serialization import load_pem_public_key

from vv_agent.kernel._content import KeyUnavailable
from vv_agent.kernel._sql import LedgerIntegrityError

if TYPE_CHECKING:
    from vv_agent.kernel._sql import LedgerSigner

_KEY_PREFIX = "aliyun-kms-rsa-v1/"
_KEY_PART = re.compile(r"[A-Za-z0-9][A-Za-z0-9-]{0,127}")
_ALGORITHM = "RSA_PKCS1_SHA_256"
_RSA_KEY_SIZES = {2048, 3072}
_MAX_PEM_CHARS = 2048
_MAX_SIGNATURE_CHARS = 512


@dataclass(frozen=True, slots=True)
class _KeyVersion:
    cmk_id: str
    version_id: str

    def __post_init__(self) -> None:
        if _KEY_PART.fullmatch(self.cmk_id) is None or _KEY_PART.fullmatch(self.version_id) is None:
            raise ValueError("Aliyun KMS requires explicit key and version identifiers without aliases")

    @property
    def ledger_id(self) -> str:
        return f"{_KEY_PREFIX}{self.cmk_id}/{self.version_id}"


def _is_aliyun_ledger_key_id(key_id: str) -> bool:
    if not key_id.startswith(_KEY_PREFIX):
        return False
    cmk_id, separator, version_id = key_id.removeprefix(_KEY_PREFIX).partition("/")
    return bool(separator and _KEY_PART.fullmatch(cmk_id) and _KEY_PART.fullmatch(version_id))


class _AliyunKmsTransport(Protocol):
    def execute(
        self,
        action: Literal["GetPublicKey", "AsymmetricSign"],
        request: Mapping[str, str],
        *,
        deadline_ns: int,
        clock_ns: Callable[[], int],
    ) -> Mapping[str, object]:
        """Perform one bounded API call, returning its response body with SDK retries disabled."""
        ...


class _SdkTransport:
    def __init__(self, config: Any) -> None:
        try:
            client_type = import_module("alibabacloud_kms20160120.client").Client
            self._models = import_module("alibabacloud_kms20160120.models")
            self._runtime_options = import_module("darabonba.runtime").RuntimeOptions
            retry_options = import_module("darabonba.policy.retry").RetryOptions(retryable=False)
        except ImportError:
            raise RuntimeError("Aliyun KMS signing requires the vv-agent[aliyun-kms] extra") from None
        config = copy(config)
        config.protocol = "HTTPS"
        config.retry_options = retry_options
        self._client = client_type(config)

    def execute(
        self,
        action: Literal["GetPublicKey", "AsymmetricSign"],
        request: Mapping[str, str],
        *,
        deadline_ns: int,
        clock_ns: Callable[[], int],
    ) -> Mapping[str, object]:
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            pass
        else:
            raise KeyUnavailable("Aliyun KMS signing requires the synchronous host worker")

        async def call() -> Mapping[str, object]:
            remaining_ns = deadline_ns - clock_ns()
            if remaining_ns < 1_000_000:
                raise KeyUnavailable("Aliyun KMS request deadline expired")
            timeout_ms = remaining_ns // 1_000_000
            options = self._runtime_options(connect_timeout=timeout_ms, read_timeout=timeout_ms, ignore_ssl=False)
            ids = {"key_id": request["KeyId"], "key_version_id": request["KeyVersionId"]}
            async with asyncio.timeout(remaining_ns / 1_000_000_000):
                if action == "GetPublicKey":
                    response = await self._client.get_public_key_with_options_async(
                        self._models.GetPublicKeyRequest(**ids), options
                    )
                else:
                    response = await self._client.asymmetric_sign_with_options_async(
                        self._models.AsymmetricSignRequest(**ids, algorithm=request["Algorithm"], digest=request["Digest"]),
                        options,
                    )
            if response.status_code != 200 or response.body is None:
                raise KeyUnavailable("Aliyun KMS response unavailable")
            return response.body.to_map()

        loop = asyncio.new_event_loop()
        try:
            return loop.run_until_complete(call())
        finally:
            # Closing the loop does not wait for a DNS resolver still running in its executor.
            loop.close()


def _request(
    transport: _AliyunKmsTransport,
    action: Literal["GetPublicKey", "AsymmetricSign"],
    key: _KeyVersion,
    *,
    deadline_ns: int,
    clock_ns: Callable[[], int],
    fields: Mapping[str, str],
) -> Mapping[str, object]:
    if clock_ns() >= deadline_ns:
        raise KeyUnavailable("Aliyun KMS request deadline expired")
    try:
        response = transport.execute(
            action,
            {**fields, "KeyId": key.cmk_id, "KeyVersionId": key.version_id},
            deadline_ns=deadline_ns,
            clock_ns=clock_ns,
        )
    except Exception:
        raise KeyUnavailable("Aliyun KMS request unavailable") from None
    if clock_ns() >= deadline_ns:
        raise KeyUnavailable("Aliyun KMS request deadline expired")
    if not isinstance(response, Mapping) or response.get("KeyId") != key.cmk_id or response.get("KeyVersionId") != key.version_id:
        raise LedgerIntegrityError("Aliyun KMS response does not match the bound key version")
    return response


def _supports_public_key(public_key: object) -> bool:
    return isinstance(public_key, rsa.RSAPublicKey) and public_key.key_size in _RSA_KEY_SIZES


def _get_public_key(
    transport: _AliyunKmsTransport, key: _KeyVersion, *, deadline_ns: int, clock_ns: Callable[[], int]
) -> rsa.RSAPublicKey:
    response = _request(transport, "GetPublicKey", key, deadline_ns=deadline_ns, clock_ns=clock_ns, fields={})
    value = response.get("PublicKey")
    public_key = None
    if isinstance(value, str) and len(value) <= _MAX_PEM_CHARS:
        with suppress(ValueError, UnsupportedAlgorithm):
            public_key = load_pem_public_key(value.replace("\\n", "\n").encode("ascii"))
    if not isinstance(public_key, rsa.RSAPublicKey) or not _supports_public_key(public_key):
        raise LedgerIntegrityError("Aliyun KMS returned an unsupported public key")
    return public_key


class _AliyunKmsLedgerVerifier:
    def __init__(self, public_keys: Mapping[str, rsa.RSAPublicKey]) -> None:
        if not public_keys or any(
            not _is_aliyun_ledger_key_id(key_id) or not _supports_public_key(key) for key_id, key in public_keys.items()
        ):
            raise ValueError("Aliyun ledger verification requires supported RSA keys and exact key versions")
        self._public_keys = dict(public_keys)

    def bind_key(self) -> _AliyunKmsKeyBinding:
        raise LedgerIntegrityError("public-key ledger verification cannot sign")

    def verify(self, key_id: str, message: bytes, signature: bytes) -> bool:
        key = self._public_keys.get(key_id)
        if key is None:
            return False
        try:
            key.verify(signature, message, padding.PKCS1v15(), hashes.SHA256())
        except InvalidSignature:
            return False
        return True


class _PersistenceBudget(Protocol):
    def __call__(self, *, reserve_ns: int) -> AbstractContextManager[tuple[int, Callable[[], int]]]: ...


@dataclass(frozen=True, slots=True)
class _AliyunKmsKeyBinding:
    version: _KeyVersion
    _transport: _AliyunKmsTransport = field(repr=False)
    _reserve_ns: int
    _persistence_timeout_ns: int | None

    @property
    def key_id(self) -> str:
        return self.version.ledger_id

    def sign(self, message: bytes) -> bytes:
        raise KeyUnavailable("Aliyun KMS signing requires a deadline-bound outer transaction")

    def _fallback_persistence_deadline(self) -> tuple[int, Callable[[], int]] | None:
        if self._persistence_timeout_ns is None:
            return None
        return monotonic_ns() + self._persistence_timeout_ns, monotonic_ns

    def _sign_with_budget(self, message: bytes, budget: _PersistenceBudget) -> bytes:
        with budget(reserve_ns=self._reserve_ns) as (deadline_ns, clock_ns):
            response = _request(
                self._transport,
                "AsymmetricSign",
                self.version,
                deadline_ns=deadline_ns,
                clock_ns=clock_ns,
                fields={"Algorithm": _ALGORITHM, "Digest": base64.b64encode(sha256(message).digest()).decode("ascii")},
            )
            value = response.get("Value")
            signature = b""
            if isinstance(value, str) and len(value) <= _MAX_SIGNATURE_CHARS:
                with suppress(ValueError):
                    signature = base64.b64decode(value, validate=True)
            if not signature:
                raise LedgerIntegrityError("Aliyun KMS returned an invalid signature encoding")
            return signature


class _AliyunKmsLedgerSigner(_AliyunKmsLedgerVerifier):
    def __init__(
        self,
        version: _KeyVersion,
        public_key: rsa.RSAPublicKey,
        transport: _AliyunKmsTransport,
        *,
        reserve_ns: int,
        persistence_timeout_ns: int | None = None,
        retired_keys: Mapping[str, rsa.RSAPublicKey] | None = None,
    ) -> None:
        public_keys = dict(retired_keys or {})
        if version.ledger_id in public_keys:
            raise ValueError("active Aliyun KMS key version is already present in retired keys")
        if type(reserve_ns) is not int or reserve_ns <= 0:
            raise ValueError("Aliyun KMS signing requires a positive SQL commit reserve")
        public_keys[version.ledger_id] = public_key
        super().__init__(public_keys)
        self._binding = _AliyunKmsKeyBinding(version, transport, reserve_ns, persistence_timeout_ns)

    def bind_key(self) -> _AliyunKmsKeyBinding:
        return self._binding


def aliyun_kms_ledger_signer(
    config: Any,
    *,
    key_id: str,
    key_version_id: str,
    timeout_ms: int = 3_000,
    retired_keys: Mapping[str, rsa.RSAPublicKey] | None = None,
) -> LedgerSigner:
    """Bind an Alibaba KMS SDK Config to one write version and its offline verification keys."""
    reserve_ms = 250
    if type(timeout_ms) is not int or timeout_ms <= reserve_ms:
        raise ValueError("Aliyun KMS timeout must exceed the 250 ms SQL commit reserve")
    version = _KeyVersion(key_id, key_version_id)
    transport = _SdkTransport(config)
    timeout_ns = timeout_ms * 1_000_000
    public_key = _get_public_key(transport, version, deadline_ns=monotonic_ns() + timeout_ns, clock_ns=monotonic_ns)
    return _AliyunKmsLedgerSigner(
        version,
        public_key,
        transport,
        reserve_ns=reserve_ms * 1_000_000,
        persistence_timeout_ns=timeout_ns,
        retired_keys=retired_keys,
    )
