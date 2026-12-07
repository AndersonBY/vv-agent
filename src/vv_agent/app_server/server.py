from __future__ import annotations

from typing import Any

from vv_agent.app_server.host import AppServerHost, DefaultAppServerHost
from vv_agent.app_server.outgoing import OutgoingRouter
from vv_agent.app_server.processor import MessageProcessor
from vv_agent.app_server.thread_state import ThreadStateManager
from vv_agent.app_server.transport import AppServerTransport, StdioJsonlTransport
from vv_agent.gateway.bus import StreamBus, WakeBus
from vv_agent.session._gateway_stream import AuthorizeStream


class AppServer:
    def __init__(
        self,
        *,
        transport: AppServerTransport | None = None,
        host: AppServerHost | None = None,
        store=None,
        content_key_provider=None,
        worker_level: int = 1,
        state_manager: ThreadStateManager | None = None,
        router: OutgoingRouter | None = None,
        processor: MessageProcessor | None = None,
        wake_bus: WakeBus | None = None,
        stream_bus: StreamBus | None = None,
        authorize_stream: AuthorizeStream | None = None,
        claim_owner: str | None = None,
    ) -> None:
        from vv_agent.session.app_server import _KernelRunAdapter, _KernelThreadStore
        from vv_agent.session.surfaces import SessionDriver

        self.transport = transport or StdioJsonlTransport()
        self.host = host or DefaultAppServerHost()
        self.kernel = SessionDriver(
            store=store,
            content_key_provider=content_key_provider,
            worker_level=worker_level,
            wake_bus=wake_bus,
            stream_bus=stream_bus,
            authorize_stream=authorize_stream,
            claim_owner=claim_owner,
        )
        self.store = _KernelThreadStore(self.kernel)
        self.state_manager = state_manager or ThreadStateManager()
        self.router = router or OutgoingRouter()
        self.run_adapter = _KernelRunAdapter(
            kernel=self.kernel,
            host=self.host,
            store=self.store,
            state_manager=self.state_manager,
            router=self.router,
            recover_gateway_work=wake_bus is not None and self.kernel._can_drive_client_sessions,
        )
        self.processor = processor or MessageProcessor(
            router=self.router, host=self.host, store=self.store, state_manager=self.state_manager, run_adapter=self.run_adapter
        )
        self.router.register_transport(self.transport)
        if wake_bus is not None and self.kernel._can_drive_client_sessions:
            self.kernel._worker.start()

    def wake(self, thread_id: str) -> None:
        """Try pending work after an inbox commit; trusted host/scheduler entry point."""
        self.run_adapter.wake(thread_id, recover_unbound=True)

    def run_forever(self) -> None:
        connection_id = self.transport.connection_id
        try:
            for payload in self.transport.read_messages():
                if not isinstance(payload, dict):
                    raise ValueError("App Server transport yielded a non-object payload")
                typed_payload: dict[str, Any] = payload
                self.processor.process_message(connection_id, typed_payload)
                if not self.router.is_registered(connection_id):
                    return
        finally:
            self.processor.disconnect_connection(connection_id)
