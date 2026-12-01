from concurrent.futures import ThreadPoolExecutor

import pytest

from vv_agent.kernel._allocation_journal import JournalIdentity
from vv_agent.kernel._content import ContentUnavailable
from vv_agent.session import _sqlite_allocation_issuer
from vv_agent.session._sqlite_allocation_issuer import _SQLiteAllocationIssuer

_JOURNAL = JournalIdentity("journal", "primary", "namespace")
_TARGET = ("http://127.0.0.1:9000", "bucket", "prefix/")


def test_address_and_each_send_grant_are_consumed_across_reopen(tmp_path, monkeypatch):
    monkeypatch.setattr(_sqlite_allocation_issuer, "_MAX_ADDRESS", 2)
    path = tmp_path / "issuer.sqlite"
    issuer = _SQLiteAllocationIssuer(path, _JOURNAL, _TARGET, provision=True)
    first = issuer.issue()
    with pytest.raises(ContentUnavailable, match="no send grant"):
        issuer.consume_send(first, ciphertext=True)
    issuer.consume_send(first, ciphertext=False)

    reopened = _SQLiteAllocationIssuer(path, _JOURNAL, _TARGET)
    with pytest.raises(ContentUnavailable, match="no send grant"):
        reopened.consume_send(first, ciphertext=False)
    reopened.consume_send(first, ciphertext=True)
    with pytest.raises(ContentUnavailable, match="no send grant"):
        issuer.consume_send(first, ciphertext=True)
    second = reopened.issue()
    assert first[:24] == second[:24]
    assert second != first
    with pytest.raises(ContentUnavailable, match="no send grant"):
        reopened.consume_send(first, ciphertext=False)
    with pytest.raises(ContentUnavailable, match="exhausted"):
        _SQLiteAllocationIssuer(path, _JOURNAL, _TARGET).issue()
    reopened.consume_send(second, ciphertext=False)


def test_concurrent_issuance_preserves_binding_and_distinct_addresses(tmp_path):
    path = tmp_path / "issuer.sqlite"
    first = _SQLiteAllocationIssuer(path, _JOURNAL, _TARGET, provision=True)
    second = _SQLiteAllocationIssuer(path, _JOURNAL, _TARGET)
    with ThreadPoolExecutor(max_workers=2) as pool:
        addresses = tuple(pool.map(lambda issuer: issuer.issue(), (first, second)))
    assert len(set(addresses)) == 2
    assert all(address[:24].hex() == first.identity for address in addresses)
    with pytest.raises(ContentUnavailable, match="binding does not match"):
        _SQLiteAllocationIssuer(path, _JOURNAL, (_TARGET[0], "other-bucket", _TARGET[2]))
    with pytest.raises(ContentUnavailable, match="binding does not match"):
        _SQLiteAllocationIssuer(path, JournalIdentity("another", "primary", "namespace"), _TARGET)
    with pytest.raises(ContentUnavailable, match="unavailable"):
        _SQLiteAllocationIssuer(tmp_path / "missing.sqlite", _JOURNAL, _TARGET)
    with pytest.raises(ContentUnavailable, match="could not be provisioned"):
        _SQLiteAllocationIssuer(path, _JOURNAL, _TARGET, provision=True)
