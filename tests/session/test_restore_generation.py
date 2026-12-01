from __future__ import annotations

import sqlite3
from contextlib import closing
from dataclasses import replace
from hashlib import sha256
from multiprocessing import get_context

import pytest
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey, Ed25519PublicKey

from vv_agent.kernel._content import ContentUnavailable, _ExactKeyIntent
from vv_agent.session._restore_generation import (
    _RestoreEvidence,
    _RestoreGenerationRegister,
    _RestoreManifest,
)
from vv_agent.session.content_store import LocalKeyProvider, _restore_provider_digest

_SCOPE = {"installation_id": "fixture-installation", "tenant_id": "fixture-tenant"}
_EVIDENCE = _RestoreEvidence(*(sha256(component).hexdigest() for component in (b"primary", b"journal", b"provider", b"objects")))
_WAIT = 15


def _register(path, public_bytes):
    return _RestoreGenerationRegister(path, verifier=Ed25519PublicKey.from_public_bytes(public_bytes), **_SCOPE)


def _sign(manifest, key):
    return replace(manifest, signature=key.sign(manifest.signing_bytes()))


@pytest.fixture
def generation(tmp_path):
    key = Ed25519PrivateKey.generate()
    public_bytes = key.public_key().public_bytes_raw()
    path = tmp_path / "authority.sqlite"
    register = _register(path, public_bytes)
    register.provision()
    manifest = _sign(
        _RestoreManifest(**_SCOPE, ticket=register.seal_ticket(), target_id="fixture-target", evidence=_EVIDENCE, signature=b""),
        key,
    )
    return path, public_bytes, register, key, manifest


def _activate(register, manifest):
    return register.activate(manifest, target_id=manifest.target_id, observed=_EVIDENCE)


def test_restore_generation_binds_scope_signer_target_and_all_evidence(generation):
    path, public_bytes, register, _, manifest = generation
    with pytest.raises(FileExistsError):
        register.provision()
    wrong_verifier = Ed25519PrivateKey.generate().public_key().public_bytes_raw()
    with pytest.raises(ContentUnavailable, match="register scope"):
        _register(path, wrong_verifier).seal_ticket()
    with pytest.raises(ContentUnavailable, match="signature"):
        register.seal(_sign(manifest, Ed25519PrivateKey.generate()))
    with pytest.raises(ContentUnavailable, match="manifest scope"):
        register.seal(replace(manifest, tenant_id="different-tenant"))
    with pytest.raises(ContentUnavailable, match="not current"):
        _activate(register, manifest)
    register.seal(manifest)
    for component in ("primary", "journal", "provider", "objects"):
        observed = replace(_EVIDENCE, **{component: sha256(b"different-evidence").hexdigest()})
        with pytest.raises(ContentUnavailable, match="component evidence"):
            register.activate(manifest, target_id=manifest.target_id, observed=observed)
    with pytest.raises(ContentUnavailable, match="target"):
        register.activate(manifest, target_id="different-target", observed=_EVIDENCE)
    unavailable = _register(path.with_name("missing.sqlite"), public_bytes)
    with pytest.raises(ContentUnavailable, match="register is unavailable"):
        _activate(unavailable, manifest)
    assert not path.with_name("missing.sqlite").exists()
    assert _activate(_register(path, public_bytes), manifest).generation == 2


def test_sealed_generation_requires_current_provider_inventory(generation, tmp_path):
    _, _, register, signing_key, manifest = generation
    current = tmp_path / "provider.sqlite"
    older = tmp_path / "provider-backup.sqlite"
    with closing(LocalKeyProvider(b"k" * 32, state_path=current)) as provider:
        instance = provider._provision_exact_key_lifecycle()
        intent = _ExactKeyIntent("s1-exact-key-" + "a" * 64, instance, _SCOPE["tenant_id"], "root", "root", "session/create")
        provider._allocate_exact_key(intent)
        with closing(sqlite3.connect(older)) as snapshot:
            provider._state_connection().backup(snapshot)
        old_digest = _restore_provider_digest(older, provider_instance_id=instance)
        assert _restore_provider_digest(current, provider_instance_id=instance) == old_digest

        provider._retire_exact_key(intent)
        evidence = replace(_EVIDENCE, provider=_restore_provider_digest(current, provider_instance_id=instance))
        assert _restore_provider_digest(older, provider_instance_id=instance) == old_digest != evidence.provider

    manifest = _sign(replace(manifest, evidence=evidence), signing_key)
    register.seal(manifest)
    with pytest.raises(ContentUnavailable, match="component evidence"):
        register.activate(manifest, target_id=manifest.target_id, observed=replace(evidence, provider=old_digest))
    assert register.activate(manifest, target_id=manifest.target_id, observed=evidence).generation == 2


def test_restore_provider_requires_available_dedicated_state(tmp_path):
    current = tmp_path / "provider.sqlite"
    with closing(LocalKeyProvider(b"k" * 32, state_path=current)) as provider:
        instance = provider._provision_exact_key_lifecycle()
        missing = tmp_path / "missing.sqlite"
        with pytest.raises(ContentUnavailable, match="evidence is unavailable"):
            _restore_provider_digest(missing, provider_instance_id=instance)
        assert not missing.exists()
        with pytest.raises(ContentUnavailable, match="instance does not match"):
            _restore_provider_digest(current, provider_instance_id="f" * 64)
        provider.generate_data_key("another-tenant", "root")
        with pytest.raises(ContentUnavailable, match="dedicated exact-key provider"):
            _restore_provider_digest(current, provider_instance_id=instance)


def test_restore_provider_rejects_rebuilt_inventory_without_its_primary_key(tmp_path):
    current = tmp_path / "provider.sqlite"
    backup = tmp_path / "backup.sqlite"
    with closing(LocalKeyProvider(b"k" * 32, state_path=current)) as provider, closing(sqlite3.connect(backup)) as copy:
        instance = provider._provision_exact_key_lifecycle()
        intent = _ExactKeyIntent("s1-exact-key-" + "a" * 64, instance, _SCOPE["tenant_id"], "root", "root", "session/create")
        provider._allocate_exact_key(intent)
        provider._state_connection().backup(copy)
        assert _restore_provider_digest(backup, provider_instance_id=instance) == _restore_provider_digest(
            current, provider_instance_id=instance
        )
        before = copy.execute("SELECT * FROM local_exact_keys").fetchall()
        with copy:
            copy.execute("DROP TABLE local_exact_keys")
            copy.execute("CREATE TABLE local_exact_keys (key_id TEXT, binding BLOB NOT NULL, evidence_id TEXT) STRICT")
            copy.executemany("INSERT INTO local_exact_keys VALUES (?,?,?)", before)
        assert copy.execute("SELECT * FROM local_exact_keys").fetchall() == before
        with pytest.raises(ContentUnavailable, match="provider schema does not match"):
            _restore_provider_digest(backup, provider_instance_id=instance)


def _race_activation(path, public_bytes, manifest, ready, start, queue):
    register = _register(path, public_bytes)
    ready.set()
    assert start.wait(_WAIT)
    try:
        active = _activate(register, manifest)
    except ContentUnavailable as exc:
        queue.put(str(exc))
    else:
        queue.put(active)


def test_restore_generation_consumes_a_manifest_once_across_processes(generation):
    path, public_bytes, register, key, manifest = generation
    register.seal(manifest)
    context = get_context("spawn")
    start, queue = context.Event(), context.Queue()
    ready = [context.Event(), context.Event()]
    contenders = [
        context.Process(target=_race_activation, args=(path, public_bytes, manifest, event, start, queue)) for event in ready
    ]
    try:
        for contender in contenders:
            contender.start()
        assert all(event.wait(_WAIT) for event in ready)
        start.set()
        outcomes = [queue.get(timeout=_WAIT), queue.get(timeout=_WAIT)]
        for contender in contenders:
            contender.join(_WAIT)
            assert contender.exitcode == 0
    finally:
        for contender in contenders:
            if contender.is_alive():
                contender.kill()
                contender.join(_WAIT)
        queue.close()

    assert outcomes.count("sealed restore manifest is not current") == 1
    (active,) = (outcome for outcome in outcomes if not isinstance(outcome, str))
    with register.publication(active, "first-publication"), pytest.raises(ContentUnavailable, match="still owns publication"):
        register.drain(active)
    next_ticket = register.drain(active)
    assert next_ticket == _register(path, public_bytes).seal_ticket()
    assert next_ticket.generation > active.generation
    with pytest.raises(ContentUnavailable, match="ticket is not current"):
        register.seal(manifest)
    with (
        pytest.raises(ContentUnavailable, match="unavailable for publication"),
        register.publication(active, "stale-publication"),
    ):
        pytest.fail("drained generation admitted a publication")
    successor = _sign(replace(manifest, ticket=next_ticket, target_id="next-target"), key)
    register.seal(successor)
    assert _activate(register, successor).generation > next_ticket.generation


def test_restore_generation_settlement_matches_the_reserved_attempt(generation):
    _, _, register, _, manifest = generation
    register.seal(manifest)
    active = _activate(register, manifest)
    first = register._reserve_publication(active, "same-input")
    first()
    current = register._reserve_publication(active, "same-input")
    with pytest.raises(ContentUnavailable, match="settlement could not be confirmed"):
        first()
    with pytest.raises(ContentUnavailable, match="still owns publication"):
        register.drain(active)
    current()
    assert register.drain(active).generation > active.generation


def _publish_to_postgres(database, path, public_bytes, active, cut, staged, proceed, committed, settle):
    import psycopg

    register = _register(path, public_bytes)
    try:
        with register.publication(active, "durable-input"), psycopg.connect(database) as connection:
            with connection.transaction():
                connection.execute("SELECT pg_advisory_xact_lock(9056249)")
                connection.execute("INSERT INTO restore_effects VALUES ('durable-input')")
                staged.set()
                assert proceed.wait(_WAIT)
            committed.set()
            if cut == "after_commit":
                # The SQL commit returned but the authority has not acknowledged the outcome.
                assert settle.wait(_WAIT)
    except psycopg.OperationalError:
        if cut != "backend_exit":
            raise


@pytest.mark.postgres
@pytest.mark.parametrize("cut", ["acknowledged", "before_commit", "backend_exit", "after_commit"])
def test_restore_publication_holds_exclusion_through_postgres_commit(generation, database, cut):
    import psycopg

    path, public_bytes, register, _, manifest = generation
    register.seal(manifest)
    active = _activate(register, manifest)
    with psycopg.connect(database, autocommit=True) as connection:
        connection.execute("CREATE TABLE restore_effects(input_id TEXT PRIMARY KEY)")
        context = get_context("spawn")
        staged, proceed, committed = context.Event(), context.Event(), context.Event()
        settle = context.Event()
        writer = context.Process(
            target=_publish_to_postgres,
            args=(database, path, public_bytes, active, cut, staged, proceed, committed, settle),
        )
        writer.start()
        try:
            assert staged.wait(_WAIT)
            assert connection.execute("SELECT * FROM restore_effects").fetchall() == []
            contender = _register(path, public_bytes)
            with pytest.raises(ContentUnavailable, match="not current"):
                _activate(contender, manifest)
            with pytest.raises(ContentUnavailable, match="still owns publication"):
                contender.drain(active)
            with (
                pytest.raises(ContentUnavailable, match="unavailable for publication"),
                contender.publication(active, "neighbor"),
            ):
                pytest.fail("the existing operation lost durable exclusion")

            if cut == "backend_exit":
                assert connection.execute(
                    "SELECT pg_terminate_backend(pid,5000) FROM pg_locks "
                    "WHERE locktype='advisory' AND classid=0 AND objid=9056249 AND objsubid=1 AND granted "
                    "AND database=(SELECT oid FROM pg_database WHERE datname=current_database())"
                ).fetchall() == [(True,)]
            if cut != "before_commit":
                proceed.set()
            if cut in {"acknowledged", "after_commit"}:
                assert committed.wait(_WAIT)
            if cut == "after_commit":
                with pytest.raises(ContentUnavailable, match="still owns publication"):
                    contender.drain(active)
            if cut in {"before_commit", "after_commit"}:
                assert writer.is_alive()
                writer.kill()
            writer.join(_WAIT)
            assert writer.exitcode is not None
            assert (writer.exitcode != 0) == (cut in {"before_commit", "after_commit"})

            with connection.transaction():
                connection.execute("SET LOCAL lock_timeout='3s'")
                connection.execute("LOCK TABLE restore_effects IN ACCESS EXCLUSIVE MODE")
                expected_rows = [("durable-input",)] if cut in {"acknowledged", "after_commit"} else []
                assert connection.execute("SELECT * FROM restore_effects").fetchall() == expected_rows
            if cut == "acknowledged":
                assert contender.drain(active).generation > active.generation
            else:
                with pytest.raises(ContentUnavailable, match="still owns publication"):
                    contender.drain(active)
                with closing(sqlite3.connect(path)) as authority:
                    assert authority.execute("SELECT pending FROM restore_generation").fetchone() == ("durable-input",)
        finally:
            if writer.is_alive():
                writer.kill()
                writer.join(_WAIT)
