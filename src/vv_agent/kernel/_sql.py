"""Shared SQL transaction rules for the PostgreSQL reference and single-host SQLite store."""

from __future__ import annotations

import sys
import types

from . import _sql_codecs as _sql_codecs
from ._sql_codecs import (
    _CACHEABLE_CHECKPOINT_PROOF as _CACHEABLE_CHECKPOINT_PROOF,
)
from ._sql_codecs import (
    _CACHEABLE_PROOF_BYTES as _CACHEABLE_PROOF_BYTES,
)
from ._sql_codecs import (
    _CHAIN_DOMAIN as _CHAIN_DOMAIN,
)
from ._sql_codecs import (
    _CHECKPOINT_DOMAIN as _CHECKPOINT_DOMAIN,
)
from ._sql_codecs import (
    _CHECKPOINT_PREIMAGE_CACHE_LIMIT as _CHECKPOINT_PREIMAGE_CACHE_LIMIT,
)
from ._sql_codecs import (
    _COMMIT_PARSE_CACHE_LIMIT as _COMMIT_PARSE_CACHE_LIMIT,
)
from ._sql_codecs import (
    _CONFIGURED_VERIFIER as _CONFIGURED_VERIFIER,
)
from ._sql_codecs import (
    _DRIVE_DUE_SQL as _DRIVE_DUE_SQL,
)
from ._sql_codecs import (
    _DRIVE_RUNNABLE_SQL as _DRIVE_RUNNABLE_SQL,
)
from ._sql_codecs import (
    _INPUT_ADMISSION_DOMAIN as _INPUT_ADMISSION_DOMAIN,
)
from ._sql_codecs import (
    _INPUT_ITEM_PARSE_CACHE_LIMIT as _INPUT_ITEM_PARSE_CACHE_LIMIT,
)
from ._sql_codecs import (
    _PROOF_DIGEST as _PROOF_DIGEST,
)
from ._sql_codecs import (
    _PROOF_ID as _PROOF_ID,
)
from ._sql_codecs import (
    _PROOF_UINT as _PROOF_UINT,
)
from ._sql_codecs import (
    _RECORD_READ_PAGE_SIZE as _RECORD_READ_PAGE_SIZE,
)
from ._sql_codecs import (
    _STRICT_WRITES_ENABLED_SQL as _STRICT_WRITES_ENABLED_SQL,
)
from ._sql_codecs import (
    _W6B_WRITES_ENABLED_SQL as _W6B_WRITES_ENABLED_SQL,
)
from ._sql_codecs import (
    MAX_WORKER_FEATURE_LEVEL as MAX_WORKER_FEATURE_LEVEL,
)
from ._sql_codecs import (
    ConsumerNotRegistered as ConsumerNotRegistered,
)
from ._sql_codecs import (
    DeletionScopeEntry as DeletionScopeEntry,
)
from ._sql_codecs import (
    InputAdmissionProofError as InputAdmissionProofError,
)
from ._sql_codecs import (
    LedgerIntegrityError as LedgerIntegrityError,
)
from ._sql_codecs import (
    LedgerSigner as LedgerSigner,
)
from ._sql_codecs import (
    SessionNotLive as SessionNotLive,
)
from ._sql_codecs import (
    UnsupportedFeatureLevel as UnsupportedFeatureLevel,
)
from ._sql_codecs import (
    UnsupportedWorkerCapabilities as UnsupportedWorkerCapabilities,
)
from ._sql_codecs import (
    _checkpoint_message as _checkpoint_message,
)
from ._sql_codecs import (
    _commit_manifest as _commit_manifest,
)
from ._sql_codecs import (
    _CommitPayload as _CommitPayload,
)
from ._sql_codecs import (
    _copy_input_item as _copy_input_item,
)
from ._sql_codecs import (
    _digest_bytes as _digest_bytes,
)
from ._sql_codecs import (
    _extend_chain_digest as _extend_chain_digest,
)
from ._sql_codecs import (
    _identity as _identity,
)
from ._sql_codecs import (
    _initial_chain_digest as _initial_chain_digest,
)
from ._sql_codecs import (
    _input_admission_message as _input_admission_message,
)
from ._sql_codecs import (
    _input_body as _input_body,
)
from ._sql_codecs import (
    _length_prefixed as _length_prefixed,
)
from ._sql_codecs import (
    _level as _level,
)
from ._sql_codecs import (
    _natural as _natural,
)
from ._sql_codecs import (
    _positive as _positive,
)
from ._sql_codecs import (
    _Prefix as _Prefix,
)
from ._sql_codecs import (
    _ProjectionIndexes as _ProjectionIndexes,
)
from ._sql_codecs import (
    _record_level as _record_level,
)
from ._sql_codecs import (
    _require_expected_head as _require_expected_head,
)
from ._sql_codecs import (
    _RoutingCache as _RoutingCache,
)
from ._sql_codecs import (
    _supports_required_level as _supports_required_level,
)
from ._sql_codecs import (
    _supports_worker_level as _supports_worker_level,
)
from ._sql_codecs import (
    _tenant as _tenant,
)
from ._sql_codecs import (
    _TransactionState as _TransactionState,
)
from ._sql_codecs import (
    _verify_inbox_identity as _verify_inbox_identity,
)
from ._sql_codecs import (
    _w3_declaration as _w3_declaration,
)
from ._sql_codecs import (
    _w3_record as _w3_record,
)
from ._sql_codecs import (
    _WorkerObservationProfiles as _WorkerObservationProfiles,
)
from ._sql_codecs import (
    stored_input_proof as stored_input_proof,
)
from ._sql_store import SQLStore as SQLStore
from ._sql_store import _TenantSQLStore as _TenantSQLStore
from ._sql_tx import SQLSessionTx as SQLSessionTx

_FORWARDED_CODEC_ATTRS = frozenset(
    {
        "_RECORD_READ_PAGE_SIZE",
        "_checkpoint_message",
        "_CHECKPOINT_PREIMAGE_CACHE_LIMIT",
    }
)


class _SQLFacadeModule(types.ModuleType):
    """Forward monkeypatched codec tuning hooks to _sql_codecs while preserving facade identity."""

    def __setattr__(self, name: str, value: object) -> None:
        super().__setattr__(name, value)
        if name in _FORWARDED_CODEC_ATTRS:
            setattr(_sql_codecs, name, value)

    def __delattr__(self, name: str) -> None:
        super().__delattr__(name)
        if name in _FORWARDED_CODEC_ATTRS:
            delattr(_sql_codecs, name)


sys.modules[__name__].__class__ = _SQLFacadeModule

__all__ = [
    "MAX_WORKER_FEATURE_LEVEL",
    "ConsumerNotRegistered",
    "DeletionScopeEntry",
    "InputAdmissionProofError",
    "LedgerIntegrityError",
    "LedgerSigner",
    "SQLSessionTx",
    "SQLStore",
    "SessionNotLive",
    "UnsupportedFeatureLevel",
    "UnsupportedWorkerCapabilities",
    "stored_input_proof",
]
