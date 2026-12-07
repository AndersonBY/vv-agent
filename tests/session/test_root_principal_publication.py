from contextlib import closing

from vv_agent.kernel._content import ContentRef
from vv_agent.kernel._content_runtime import INTERNAL_LABELS, SESSION_PRINCIPAL_ATTRIBUTES, SessionContentWriter
from vv_agent.session.records import SessionSpec
from vv_agent.session.surfaces import SessionDriver


def test_fresh_default_root_principal_is_published_once_without_readback(monkeypatch):
    principal_puts, reads = [], []
    put_bytes, get_json = SessionContentWriter.put_bytes, SessionContentWriter.get_json

    def put(self, value, **kwargs):
        if value == b'{"role":"local"}':
            principal_puts.append(kwargs["labels"])
        return put_bytes(self, value, **kwargs)

    def get(self, ref):
        reads.append(ref)
        return get_json(self, ref)

    with closing(SessionDriver()) as driver:
        monkeypatch.setattr(SessionContentWriter, "put_bytes", put)
        monkeypatch.setattr(SessionContentWriter, "get_json", get)
        driver.create("root", "/workspace")

        (created,) = driver.store.read("root").records
        principal = created.record.payload["principal"]
        ref = ContentRef.from_dict(principal["attributes"])
        assert principal["subject_id"] == "local" and principal["subject_kind"] == "service"
        assert principal_puts == [INTERNAL_LABELS]
        assert reads == []
        assert ref.labels == INTERNAL_LABELS

        driver.create("root", "/workspace")

        assert reads == [ref]
        assert driver.store.read("root").records == (created,)
        assert driver.read_record_content("root", 1, ref, slot=SESSION_PRINCIPAL_ATTRIBUTES) == {"role": "local"}


def test_other_producer_principal_references_keep_nested_readback(monkeypatch):
    reads = []
    written: dict[str, ContentRef] = {}
    get_json = SessionContentWriter.get_json

    def get(self, ref):
        reads.append(ref)
        return get_json(self, ref)

    message = {"role": "user", "content": "Retained fixture message."}
    with closing(SessionDriver()) as driver:
        monkeypatch.setattr(SessionContentWriter, "get_json", get)

        def create(content):
            written["message"] = content.put_json(message)
            principal, written["principal"] = content.service_principal(
                "custom", attributes={"seed": {"messages": [written["message"].to_dict()]}}
            )
            return SessionSpec(
                "custom",
                principal,
                content.put_json("/workspace").to_dict(),
                attributes={},
            )

        with driver.store.atomic() as tx:
            writer = SessionContentWriter.bind(tx, tenant_id=driver.tenant_id, session_id="custom")
            writer.create_session(create, consumers=("events",))

        assert reads == [written["principal"]]
        (created,) = driver.store.read("custom").records
        outer_ref = ContentRef.from_dict(created.record.payload["principal"]["attributes"])
        assert outer_ref.labels == INTERNAL_LABELS
        attributes = driver.read_record_content("custom", 1, outer_ref, slot=SESSION_PRINCIPAL_ATTRIBUTES)
        (nested_ref,) = attributes["seed"]["messages"]
        assert ContentRef.from_dict(nested_ref) == written["message"]
        nested_slot = f"{SESSION_PRINCIPAL_ATTRIBUTES}.seed.messages[0]"
        assert driver.read_record_content("custom", 1, nested_ref, slot=nested_slot) == message
