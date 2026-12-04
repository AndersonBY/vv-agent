from contextlib import closing
from pathlib import Path

import pytest

from vv_agent import Agent, Message, RunConfig, ScriptedModelProvider
from vv_agent.kernel._content import ContentLabels, ContentRef, ContentUnavailable
from vv_agent.session.content_runtime import SessionContentWriter, durable_content_store
from vv_agent.session.content_store import LocalKeyProvider
from vv_agent.session.postgres import PostgresStore
from vv_agent.session.projection import hydrate_record_payload, hydration_for_session_store
from vv_agent.session.sqlite import SQLiteStore
from vv_agent.session.surfaces import SessionDriver
from vv_agent.types import LLMResponse

MASTER_KEY = b"n" * 32
SESSION = "nested-slots"
PROVIDER_SLOTS = (
    "provider.result",
    "provider.usage",
    "provider.evidence",
    "provider.handle.job_id",
    "provider.handle.evidence",
    "provider.handle.query_ref",
    "provider.handle.cancel_ref",
)


def _links(store: SQLiteStore) -> dict[str, object]:
    with store.atomic() as tx:
        writer = SessionContentWriter.bind(tx, tenant_id="default", session_id=SESSION)
        return {link.slot: link.ref for link in writer.durable.read_links("default", SESSION, record_seq=1)}


def test_creation_links_seed_and_child_admission_nested_slots(tmp_path: Path) -> None:
    seed_message = {"role": "user", "content": "seed"}
    initial_message = {"role": "user", "content": "child-initial"}
    input_message = {"role": "user", "content": "child-input"}
    attributes = {
        "seed": {"messages": [seed_message]},
        "child_admission": {
            "definition": {
                "task": {
                    "initial_messages": [initial_message],
                    "metadata": {"vv_session": {"input_messages": [input_message]}},
                }
            }
        },
    }

    with SQLiteStore.standalone(str(tmp_path / "nested-slots.sqlite")) as store:
        store.configure_input_admission(allow_unsigned=True)
        store.install_schema()
        driver = SessionDriver(store=store, content_key_provider=LocalKeyProvider(MASTER_KEY))
        driver.create(SESSION, "/workspace", attributes)

        assert {
            "session.attributes.seed.messages[0]",
            "session.attributes.child_admission.definition.task.initial_messages[0]",
            "session.attributes.child_admission.definition.task.metadata.vv_session.input_messages[0]",
        } <= set(_links(store))


def test_creation_rejects_a_foreign_nested_principal_ref(tmp_path: Path) -> None:
    with (
        SQLiteStore.standalone(str(tmp_path / "foreign-nested.sqlite")) as store,
        closing(LocalKeyProvider(MASTER_KEY, state_path=tmp_path / "keys.sqlite3")) as provider,
    ):
        store.install_schema()
        store.configure_input_admission(allow_unsigned=True)
        with closing(SessionDriver(store=store, content_key_provider=provider)) as driver:
            driver.create("source", "/workspace")
            created = store.read("source", limit=1).records[0].record.payload
            foreign = ContentRef.from_dict(created["principal"]["attributes"])
            with pytest.raises(ContentUnavailable, match="content is unavailable"):
                driver.create(
                    "target",
                    "/workspace",
                    principal={
                        "tenant_id": "default",
                        "subject_id": "host",
                        "subject_kind": "user",
                        "attributes": {"seed": {"messages": [foreign]}},
                    },
                )
            assert store.list_sessions() == ("source",)


@pytest.mark.persistent_store
def test_consumed_inbox_and_gc_preserve_repeated_nested_messages(store: SQLiteStore | PostgresStore, tmp_path: Path) -> None:
    repeated = Message("user", "repeated seed message").to_dict()
    prompt = "new inbox message"
    with (
        closing(LocalKeyProvider(MASTER_KEY, state_path=tmp_path / "keys.sqlite3")) as provider,
        closing(SessionDriver(store=store, content_key_provider=provider)) as driver,
    ):
        driver.create(SESSION, str(tmp_path), {"seed": {"messages": [repeated, repeated], "shared_state": {}}})
        config = RunConfig(
            workspace=tmp_path,
            model_provider=ScriptedModelProvider.from_steps("test", "m", [LLMResponse("complete")]),
        )
        handle = driver.start(SESSION, Agent("test", "Answer the prompt."), config, prompt, input_id="turn-input")
        assert handle.result(timeout=30).final_output == "complete"

        records = store.read(SESSION).records
        assert store.peek_inbox(SESSION) == ()
        (applied,) = [row for row in records if row.record.kind == "input_applied"]
        assert applied.record.payload["input"]["input_id"] == "turn-input"
        (planned,) = [row for row in records if row.record.kind == "op_planned"]

        contents = durable_content_store(store)
        with store.atomic():
            orphan = contents.put("default", SESSION, b"staging pin control", ContentLabels())
            assert contents.collect_garbage("default", SESSION) == 0
        assert contents.get("default", SESSION, orphan) == b"staging pin control"

        with store.atomic():
            store._rows(
                "UPDATE sk_content SET pin_until_ms=%s WHERE tenant_id=%s AND session_id=%s AND content_id=%s",
                (store._now() - 1, "default", SESSION, orphan.content_id),
            )
            assert contents.collect_garbage("default", SESSION) == 1
            assert contents.collect_garbage("default", SESSION) == 0
        with pytest.raises(ContentUnavailable):
            contents.get("default", SESSION, orphan)

        hydration = hydration_for_session_store(store, SESSION)
        seed = hydrate_record_payload(records[0], hydration)["attributes"]["seed"]["messages"]
        messages = hydrate_record_payload(planned, hydration)["request"]["messages"]
        assert seed == [repeated, repeated]
        assert [message for message in messages if message["role"] == "user"] == [
            repeated,
            repeated,
            Message("user", prompt).to_dict(),
        ]
        seed_links = {link.slot: link.ref for link in contents.read_links("default", SESSION, record_seq=records[0].seq)}
        request_links = {link.slot: link.ref for link in contents.read_links("default", SESSION, record_seq=planned.seq)}
        repeated_ref = seed_links["session.attributes.seed.messages[0]"]
        assert seed_links["session.attributes.seed.messages[1]"] == repeated_ref
        assert all(
            request_links[f"request.messages[{index}]"] == repeated_ref
            for index, message in enumerate(messages)
            if message == repeated
        )
        repeated_links = store._rows(
            "SELECT slot,input_id FROM sk_content_link WHERE tenant_id=%s AND session_id=%s AND content_id=%s",
            ("default", SESSION, repeated_ref.content_id),
        )
        assert all(
            input_id is None
            and slot.startswith(("session.attributes.seed.messages[", "definition.task.initial_messages[", "request.messages["))
            for slot, input_id in repeated_links
        )


def test_record_links_keep_provider_slots(tmp_path: Path) -> None:
    with SQLiteStore.standalone(str(tmp_path / "provider-slots.sqlite")) as store:
        store.configure_input_admission(allow_unsigned=True)
        store.install_schema()
        driver = SessionDriver(store=store, content_key_provider=LocalKeyProvider(MASTER_KEY))
        driver.create(SESSION, "/workspace", {})

        with store.atomic() as tx:
            writer = SessionContentWriter.bind(tx, tenant_id="default", session_id=SESSION)
            for slot in PROVIDER_SLOTS:
                writer.link_record(1, writer.put_json({"slot": slot}), slot)

        assert set(PROVIDER_SLOTS) <= set(_links(store))


@pytest.mark.parametrize(
    "slot",
    (
        "session.attributes.child_admission.definition.task.unexpected[0]",
        "session.attributes.child_admission.definition.task.initial_messages[*]",
        "session.attributes.child_admission.definition.task.**",
        "session.attributes.child_admission.definition.task.initial_messages[0].content",
    ),
)
def test_writer_rejects_undeclared_or_recursive_slots_before_sql_link(tmp_path: Path, slot: str) -> None:
    with SQLiteStore.standalone(str(tmp_path / "rejected-slot.sqlite")) as store:
        store.configure_input_admission(allow_unsigned=True)
        store.install_schema()
        driver = SessionDriver(store=store, content_key_provider=LocalKeyProvider(MASTER_KEY))
        driver.create(SESSION, "/workspace", {})

        with pytest.raises(ValueError, match="stable declared slot"), store.atomic() as tx:
            writer = SessionContentWriter.bind(tx, tenant_id="default", session_id=SESSION)
            writer.link_record(1, writer.put_json({"slot": slot}), slot)

        assert slot not in _links(store)
