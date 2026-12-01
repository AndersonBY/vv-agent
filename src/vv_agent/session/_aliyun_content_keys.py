"""Session-scoped SQL content keys backed by preprovisioned Aliyun KMS Secrets."""

from __future__ import annotations

import asyncio
import base64
import re
import secrets
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from copy import copy
from hashlib import sha256
from importlib import import_module
from time import monotonic_ns
from typing import Any

from cryptography.exceptions import InvalidTag
from cryptography.hazmat.primitives.ciphers.aead import AESGCM

from vv_agent.kernel._canonical_json import canonical_json_bytes
from vv_agent.kernel._content import KeyDestroyOutcome, KeyDestroyStatus, KeyUnavailable, WrappedDataKey

_SECRET_NAME = re.compile(r"[A-Za-z0-9_./+=@-]{1,192}")
_IDENTIFIER = re.compile(r"[A-Za-z0-9-]{1,128}")
_VERSION_ID = re.compile(r"[a-f0-9]{32,64}")
_PREFIX = "aliyun-secret-v1"
_ABSENT = "Forbidden.ResourceNotFound"


class _SecretAbsent(KeyUnavailable):
    pass


def _digest(*fields: str) -> str:
    return sha256(canonical_json_bytes(list(fields))).hexdigest()


class AliyunKmsKeyProvider:
    """Wrap each session DEK with a dedicated KMS Generic Secret's random key."""

    def __init__(
        self,
        config: Any,
        *,
        account_id: str,
        region_id: str,
        instance_id: str,
        encryption_key_id: str,
        secrets_by_session: Mapping[tuple[str, str], tuple[str, str]],
        retirement_evidence: Mapping[str, str] | None = None,
        timeout_ms: int = 3_000,
    ) -> None:
        if (
            re.fullmatch(r"[0-9]{1,32}", account_id) is None
            or any(_IDENTIFIER.fullmatch(value) is None for value in (region_id, instance_id, encryption_key_id))
            or type(timeout_ms) is not int
            or timeout_ms <= 250
        ):
            raise ValueError("Aliyun content keys require an exact KMS scope and a bounded timeout")
        self._arn_prefix = f"acs:kms:{region_id}:{account_id}:secret/"
        self._instance_id = instance_id
        self._cmk_id = encryption_key_id
        self.provider_id = _PREFIX + "-" + _digest(self._arn_prefix, instance_id, encryption_key_id)
        self._bindings = dict(secrets_by_session)
        self._key_ids: dict[str, tuple[str, str]] = {}
        names = set()
        for (tenant, session), (name, version) in self._bindings.items():
            if (
                not tenant
                or not session
                or _SECRET_NAME.fullmatch(name) is None
                or name.startswith("acs/")
                or _VERSION_ID.fullmatch(version) is None
                or name in names
            ):
                raise ValueError("Aliyun content keys require a different exact Generic Secret for each session")
            names.add(name)
            self._key_ids[self._key_id(tenant, session, name, version)] = (tenant, session)
        self._retirement_evidence = dict(retirement_evidence or {})
        if self._retirement_evidence.keys() - self._key_ids.keys() or any(
            _IDENTIFIER.fullmatch(value) is None for value in self._retirement_evidence.values()
        ):
            raise ValueError("Aliyun retirement evidence must identify an enrolled key and exact provider request")
        self._timeout_ns = timeout_ms * 1_000_000
        self._budget: ContextVar[tuple[int, Callable[[], int]] | None] = ContextVar("aliyun_content_key_budget", default=None)
        try:
            client_type = import_module("alibabacloud_kms20160120.client").Client
            self._models = import_module("alibabacloud_kms20160120.models")
            self._options = import_module("darabonba.runtime").RuntimeOptions
            self._client_error = import_module("alibabacloud_tea_openapi.exceptions").ClientException
            no_retry = import_module("darabonba.policy.retry").RetryOptions(retryable=False)
        except ImportError:
            raise RuntimeError("Aliyun content keys require the vv-agent[aliyun-kms] extra") from None
        config = copy(config)
        config.region_id = region_id
        config.protocol = "HTTPS"
        config.retry_options = no_retry
        self._client = client_type(config)

    def _fallback_persistence_deadline(self) -> tuple[int, Callable[[], int]]:
        return monotonic_ns() + self._timeout_ns, monotonic_ns

    @contextmanager
    def _with_persistence_budget(self, deadline_ns: int, clock_ns: Callable[[], int]) -> Iterator[None]:
        token = self._budget.set((deadline_ns, clock_ns))
        try:
            yield
        finally:
            self._budget.reset(token)

    def _call(self, operation: str, request_model: str, **fields: str) -> dict[str, Any]:
        deadline_ns, clock_ns = self._budget.get() or self._fallback_persistence_deadline()
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            pass
        else:
            raise KeyUnavailable("Aliyun content keys require a synchronous host worker")

        async def call() -> dict[str, Any]:
            remaining_ns = min(deadline_ns - clock_ns(), self._timeout_ns)
            if remaining_ns < 1_000_000:
                raise KeyUnavailable("Aliyun content key request deadline expired")
            timeout_ms = remaining_ns // 1_000_000
            options = self._options(connect_timeout=timeout_ms, read_timeout=timeout_ms, ignore_ssl=False)
            try:
                async with asyncio.timeout(remaining_ns / 1_000_000_000):
                    response = await getattr(self._client, operation + "_with_options_async")(
                        getattr(self._models, request_model)(**fields), options
                    )
            except self._client_error as exc:
                if clock_ns() < deadline_ns and operation == "describe_secret" and exc.status_code == 404 and exc.code == _ABSENT:
                    raise _SecretAbsent("Aliyun content secret is absent") from None
                raise KeyUnavailable("Aliyun content key request unavailable") from None
            except Exception:
                raise KeyUnavailable("Aliyun content key request unavailable") from None
            if clock_ns() >= deadline_ns or response.status_code != 200 or response.body is None:
                raise KeyUnavailable("Aliyun content key response unavailable")
            return response.body.to_map()

        loop = asyncio.new_event_loop()
        try:
            return loop.run_until_complete(call())
        finally:
            loop.close()

    def _key_id(self, tenant: str, session: str, name: str, version: str) -> str:
        return _PREFIX + "-" + _digest(self.provider_id, tenant, session, name, version)

    def _binding(self, tenant: str, session: str) -> tuple[str, str, str]:
        binding = self._bindings.get((tenant, session))
        if binding is None:
            raise KeyUnavailable("session has no enrolled Aliyun content secret")
        name, version = binding
        key_id = self._key_id(tenant, session, name, version)
        if key_id in self._retirement_evidence:
            raise KeyUnavailable("Aliyun content key is retired")
        return name, version, key_id

    def _describe(self, name: str) -> Mapping[str, Any]:
        body = self._call("describe_secret", "DescribeSecretRequest", secret_name=name)
        if (
            body.get("SecretName") != name
            or body.get("Arn") != self._arn_prefix + name
            or body.get("SecretType") != "Generic"
            or body.get("EncryptionKeyId") != self._cmk_id
            or body.get("DKMSInstanceId") != self._instance_id
        ):
            raise KeyUnavailable("Aliyun content secret does not match the enrolled authority")
        return body

    def _wrapping_key(self, name: str, version: str) -> bytes:
        body = self._call("get_secret_value", "GetSecretValueRequest", secret_name=name, version_id=version)
        data = body.get("SecretData")
        if (
            body.get("SecretName") != name
            or body.get("VersionId") != version
            or body.get("SecretType") != "Generic"
            or body.get("SecretDataType") != "text"
            or not isinstance(data, str)
            or len(data) != 44
        ):
            raise KeyUnavailable("Aliyun content secret response does not match the enrolled version")
        try:
            key = base64.b64decode(data, validate=True)
        except ValueError:
            raise KeyUnavailable("Aliyun content wrapping key is invalid") from None
        if len(key) != 32:
            raise KeyUnavailable("Aliyun content wrapping key is invalid")
        return key

    @staticmethod
    def _aad(tenant_id: str, session_id: str, key_id: str) -> bytes:
        return canonical_json_bytes([_PREFIX, tenant_id, session_id, key_id])

    def generate_data_key(self, tenant_id: str, session_id: str) -> WrappedDataKey:
        name, version, key_id = self._binding(tenant_id, session_id)
        deadline = self._budget.get() or self._fallback_persistence_deadline()
        with self._with_persistence_budget(*deadline):
            if self._describe(name).get("PlannedDeleteTime"):
                raise KeyUnavailable("Aliyun content secret is pending deletion")
            kek = self._wrapping_key(name, version)
        nonce = secrets.token_bytes(12)
        wrapped = nonce + AESGCM(kek).encrypt(nonce, secrets.token_bytes(32), self._aad(tenant_id, session_id, key_id))
        return WrappedDataKey(tenant_id, session_id, key_id, wrapped)

    def unwrap(self, tenant_id: str, session_id: str, wrapped_key: WrappedDataKey) -> bytes:
        name, version, key_id = self._binding(tenant_id, session_id)
        if (wrapped_key.tenant_id, wrapped_key.session_id, wrapped_key.key_id) != (tenant_id, session_id, key_id):
            raise KeyUnavailable("wrapped Aliyun key belongs to another session")
        wrapped = wrapped_key.wrapped_key
        if len(wrapped) != 60:
            raise KeyUnavailable("wrapped Aliyun key is invalid")
        try:
            return AESGCM(self._wrapping_key(name, version)).decrypt(
                wrapped[:12], wrapped[12:], self._aad(tenant_id, session_id, key_id)
            )
        except InvalidTag:
            raise KeyUnavailable("wrapped Aliyun key failed authentication") from None

    def destroy(self, tenant_id: str, key_id: str) -> KeyDestroyOutcome:
        owner = self._key_ids.get(key_id)
        if owner is None or owner[0] != tenant_id:
            return KeyDestroyOutcome(False, KeyDestroyStatus.BINDING_MISMATCH, None, "Aliyun content key owner does not match")
        name, version = self._bindings[owner]
        deadline = self._budget.get() or self._fallback_persistence_deadline()
        try:
            with self._with_persistence_budget(*deadline):
                return self._destroy(name, version, key_id)
        except KeyUnavailable:
            return KeyDestroyOutcome(
                False,
                KeyDestroyStatus.KEY_UNAVAILABLE,
                self._retirement_evidence.get(key_id),
                "Aliyun secret erasure is unconfirmed",
            )

    def _destroy(self, name: str, version: str, key_id: str) -> KeyDestroyOutcome:
        try:
            state = self._describe(name)
        except _SecretAbsent:
            receipt = self._retirement_evidence.get(key_id)
            if receipt is None:
                raise KeyUnavailable("Aliyun secret erasure is unconfirmed") from None
            return KeyDestroyOutcome(True, KeyDestroyStatus.ALREADY_DESTROYED, receipt)
        receipt = self._retirement_evidence.get(key_id)
        if receipt is not None or state.get("PlannedDeleteTime"):
            return KeyDestroyOutcome(True, KeyDestroyStatus.DESTROYING, receipt)
        # DeleteSecret targets a name, so confirm the enrolled version before deleting.
        self._wrapping_key(name, version)
        reply = self._call("delete_secret", "DeleteSecretRequest", secret_name=name, force_delete_without_recovery="true")
        receipt = reply.get("RequestId")
        if reply.get("SecretName") != name or not isinstance(receipt, str) or _IDENTIFIER.fullmatch(receipt) is None:
            raise KeyUnavailable("Aliyun secret erasure acknowledgment is invalid")
        self._retirement_evidence[key_id] = receipt
        try:
            self._describe(name)
        except _SecretAbsent:
            return KeyDestroyOutcome(True, KeyDestroyStatus.DESTROYED, receipt)
        return KeyDestroyOutcome(True, KeyDestroyStatus.DESTROYING, receipt)
