"""Real vv-llm -> vendor SDK -> MockTransport, including hidden retries."""

import json
from contextlib import closing, contextmanager
from functools import partial
from unittest.mock import patch

import httpx2
import pytest
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from vv_llm.utilities.retry_executor import execute_with_retry

from vv_agent import Agent, RunConfig, ScriptedModelProvider
from vv_agent.llm.base import LlmRequest
from vv_agent.llm.vv_llm_client import EndpointTarget, VvLlmClient
from vv_agent.model_settings import ModelSettings
from vv_agent.session.content_store import LocalKeyProvider
from vv_agent.session.kernel import drive
from vv_agent.session.ledger import Ed25519LedgerSigner
from vv_agent.session.records import InboxItem
from vv_agent.session.surfaces import SessionDriver
from vv_agent.types import Message

from .helpers import create_fixture_session, fixture_content_reader, push_fixture_input, read_fixture_state, wrap_fixture_store
from .test_model_response_completion import response_for
from .test_recovery_matrix import records_of, runtime


@pytest.mark.parametrize("provider", ["openai", "anthropic"])
@pytest.mark.parametrize("case", ["timeout_then_400", "500_then_400", "always_429", "single_400"])
def test_vendor_retries_are_observed(store, database, provider, case):
    with local_vendor_transport(case) as (requests, clients):
        content_store = wrap_fixture_store(store)
        create_fixture_session(
            content_store,
            "s",
            attributes={
                "seed": {
                    "messages": [],
                    "shared_state": {},
                    "unseen_input_protection": True,
                    "response_rejection": True,
                }
            },
        )
        push_fixture_input(content_store, "s", InboxItem("initial", "user", {"content": "go"}))
        rt = runtime(database, [], content_reader=fixture_content_reader(content_store, "s"))
        if provider == "anthropic":
            rt.config.model_settings = ModelSettings(max_tokens=4096)
        rt.llm = VvLlmClient([EndpointTarget("a", "synthetic-unused", "https://provider.invalid")], backend=provider)
        drive(content_store, "s", runtime=rt)
    unknown = case in {"timeout_then_400", "500_then_400"}
    _, hydrated, _ = read_fixture_state(store, "s")
    terminal = next(row.record for row in reversed(hydrated) if row.record.kind == "turn_ended").payload
    assert terminal["reason"] == ("model_outcome_unknown" if unknown else "model_request_rejected")
    assert len(requests) == (4 if unknown else 6 if case == "always_429" else 1)
    assert len(records_of(store, "op_planned")) == (2 if unknown or case == "always_429" else 1)
    assert len(records_of(store, "op_unknown")) == (2 if unknown else 0)
    assert bool(terminal["unconfirmed_operations"]) is unknown
    assert all(r.payload["duplicate_cost_risk"] for r in records_of(store, "op_unknown"))
    assert all(client.is_closed for client in clients)


@pytest.mark.persistent_store
def test_signed_session_disables_vvllm_request_dumps_without_changing_direct_client(store, tmp_path, monkeypatch):
    sent = []

    def handle(request):
        sent.append(json.loads(request.content)["messages"])
        response, _ = response_for("success_openai", 200)
        return response

    original = httpx2.Client.__init__

    def local_client(self, **kwargs):
        kwargs.update(transport=httpx2.MockTransport(handle), trust_env=False)
        original(self, **kwargs)

    monkeypatch.setattr(httpx2.Client, "__init__", local_client)
    dumps = tmp_path / "debug"
    model = "gpt-4o-mini"
    client = VvLlmClient([EndpointTarget("a", "synthetic-unused", "https://provider.invalid")], debug_dump_dir=str(dumps))
    config = RunConfig(
        model_provider=ScriptedModelProvider(backend="openai", default_model=model, llm=client),
        workspace=tmp_path,
        session_memory_enabled=False,
        debug_dump_dir=str(dumps),
    )
    session_prompt = "synthetic-private-session-prompt"
    store.configure_input_admission(Ed25519LedgerSigner("debug-dump", Ed25519PrivateKey.generate()))
    with (
        closing(LocalKeyProvider(b"d" * 32, state_path=tmp_path / "keys.sqlite")) as key_provider,
        closing(SessionDriver(store=store, content_key_provider=key_provider)) as driver,
    ):
        driver.create("s", str(tmp_path))
        with driver.start("s", Agent("s1", "Answer."), config, session_prompt) as run:
            result = run.result(timeout=15)
            assert result.final_output == "done", (result.status, result.error_code, result.raw_result.error)
        store.verify_ledger("s")

    assert len(sent) == 1 and session_prompt in json.dumps(sent[0])
    assert not dumps.exists()
    assert client.debug_dump_dir == str(dumps)

    direct_prompt = "synthetic-direct-debug-prompt"
    assert client.complete(LlmRequest(model, [Message("user", direct_prompt)])).content == "done"
    assert len(sent) == 2
    (dump,) = dumps.glob("request_*.json")
    retained = dump.read_text(encoding="utf-8")
    assert direct_prompt in retained and session_prompt not in retained


@contextmanager
def local_vendor_transport(case, *, rejection=None):
    """Inject only local HTTP, leaving vv-llm and vendor construction/retries real."""
    requests, clients = [], []

    def handle(request):
        requests.append(request.method)
        position = (len(requests) - 1) % 2
        if case == "timeout_then_400" and position == 0:
            raise httpx2.ReadTimeout("synthetic timeout after submission", request=request)
        status = 500 if case == "500_then_400" and position == 0 else 429 if case == "always_429" else 400
        body = {"error": {"message": "Synthetic rejected", "type": "invalid_request_error"}}
        if rejection is not None:
            status, detail = rejection
            body = {"error": detail}
        return httpx2.Response(status, json=body)

    original = httpx2.Client.__init__

    def local_client(self, **kwargs):
        kwargs["transport"] = httpx2.MockTransport(handle)
        original(self, **kwargs)
        clients.append(self)

    with (
        patch.object(httpx2.Client, "__init__", local_client),
        patch("openai._base_client.SyncAPIClient._sleep_for_retry", lambda *a, **k: None),
        patch("vv_llm.chat_clients._anthropic_http.execute_with_retry", partial(execute_with_retry, sleep=lambda _: None)),
        patch("vv_agent.kernel._driver_outcomes.MODEL_REJECTION_BACKOFF_SECONDS", 0),
    ):
        yield requests, clients
