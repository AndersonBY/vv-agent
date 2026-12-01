"""One active PUT address for a dedicated unversioned S3 bucket."""

import json
import time

from vv_agent.kernel._content import ContentUnavailable

from ._s3_transport import _S3Reply, _S3Request, _S3Transport, _S3TransportError


class _S3AllocationPolicy:
    def __init__(self, transport: _S3Transport, bucket: str) -> None:
        self._transport = transport
        self._bucket = bucket

    def _call(self, request: _S3Request, deadline_ns: int) -> _S3Reply:
        try:
            return self._transport.execute(request, deadline_ns=deadline_ns)
        except _S3TransportError:
            raise ContentUnavailable("external allocation policy request did not confirm success") from None

    def _document(self, key: str | None) -> dict:
        resource = f"arn:aws:s3:::{self._bucket}/"
        target = {"Resource": resource + "*"} if key is None else {"NotResource": resource + key}
        return {
            "Version": "2012-10-17",
            "Statement": [{"Effect": "Deny", "Principal": "*", "Action": "s3:PutObject", **target}],
        }

    def require_fresh_bucket(self) -> None:
        deadline = time.monotonic_ns() + 5_000_000_000
        version = self._call(_S3Request("get_bucket_versioning", self._bucket), deadline)
        if version.status != 200 or version.versioning is not None:
            raise ContentUnavailable("external allocation policy requires a verified unversioned bucket")
        reply = self._call(_S3Request("get_bucket_policy", self._bucket), deadline)
        if reply.error != "missing":
            raise ContentUnavailable("external allocation policy requires a bucket with no existing policy")

    def require(self, key: str | None, *, deadline_ns: int | None = None) -> None:
        deadline = time.monotonic_ns() + 5_000_000_000 if deadline_ns is None else deadline_ns
        reply = self._call(_S3Request("get_bucket_policy", self._bucket), deadline)
        if reply.status == 200 and reply.policy is not None:
            try:
                if json.loads(reply.policy) == self._document(key):
                    return
            except ValueError:
                pass
        raise ContentUnavailable("external allocation policy does not match the settled issuance state")

    def replace(self, key: str | None, *, deadline_ns: int) -> None:
        body = json.dumps(self._document(key), separators=(",", ":")).encode()
        reply = self._call(_S3Request("put_bucket_policy", self._bucket, body=body), deadline_ns)
        if reply.status != 204:
            raise ContentUnavailable("external allocation policy update did not confirm success")

    def erase_and_verify_absent(self, key: str, *, deadline_ns: int) -> None:
        probe = _S3Request("get_object", self._bucket, key, ciphertext_size=1)
        present = self._call(probe, deadline_ns)
        if present.error == "missing":
            return
        if present.status != 200 or present.version_id is not None:
            raise ContentUnavailable("retired ciphertext presence is unavailable")
        reply = self._call(_S3Request("delete_object", self._bucket, key), deadline_ns)
        if reply.status != 204 or reply.version_id is not None or reply.delete_marker:
            raise ContentUnavailable("retired ciphertext deletion did not confirm success")
        if self._call(probe, deadline_ns).error != "missing":
            raise ContentUnavailable("retired ciphertext absence was not confirmed")
