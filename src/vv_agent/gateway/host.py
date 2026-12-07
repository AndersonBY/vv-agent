"""Bind authenticated network connections to tenant-scoped App Server instances."""

from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping
from contextlib import AbstractContextManager, ExitStack, contextmanager
from threading import Lock, Thread, current_thread
from typing import Any, Protocol

from vv_agent.app_server.host import (
    AgentResolutionRequest,
    AppServerHost,
    RunConfigResolutionRequest,
    ToolResultResourceAuthorizationRequest,
)
from vv_agent.app_server.processor import CLIENT_METHODS
from vv_agent.app_server.protocol import (
    AppServerError,
    AppServerErrorCode,
    JsonRpcError,
    JsonRpcMessage,
    JsonRpcRequest,
    JsonRpcResponse,
    ModelListRequest,
    RequestId,
)
from vv_agent.app_server.server import AppServer
from vv_agent.app_server.transport import OutboundAppServerTransport
from vv_agent.kernel._canonical_json import canonical_json_bytes
from vv_agent.kernel._content import ContentIntegrityError, ContentUnavailable, KeyUnavailable
from vv_agent.kernel._hydration import HydrationError
from vv_agent.kernel._records import copy_json
from vv_agent.kernel._sql import LedgerIntegrityError, SessionNotLive, UnsupportedFeatureLevel
from vv_agent.session.store import Conflict
from vv_agent.session.surfaces import _ingress_principal


class GatewayError(Exception):
    def __init__(self, code: str) -> None:
        super().__init__(code)
        self.code = code


def _valid_thread_id(thread_id: Any) -> bool:
    return isinstance(thread_id, str) and bool(thread_id) and "\x00" not in thread_id


@contextmanager
def _thread_read_errors() -> Iterator[None]:
    try:
        yield
    except (KeyError, SessionNotLive) as exc:
        raise GatewayError("thread_not_found") from exc
    except (
        ContentIntegrityError,
        ContentUnavailable,
        HydrationError,
        KeyUnavailable,
        LedgerIntegrityError,
        UnsupportedFeatureLevel,
    ) as exc:
        raise GatewayError("connection_unavailable") from exc
    except Conflict as exc:
        if str(exc) not in {"session or cursor not found", "session not found in tenant"}:
            raise
        raise GatewayError("thread_not_found") from exc


class Authenticator(Protocol):
    def authenticate(self, headers: Mapping[str, str]) -> Mapping[str, Any] | None:
        """Return the authenticated host ingress principal."""


type Authorizer = Callable[[Mapping[str, Any], str, dict[str, Any]], bool]
type OutputAuthorizer = Callable[[Mapping[str, Any], str, str, dict[str, Any]], bool]


class _ConnectionHost:
    def __init__(self, host: AppServerHost, grant: Authorizer) -> None:
        self._host = host
        self._grant = grant
        self.connections: dict[str, GatewayConnection] = {}

    def resolve_agent(self, request: AgentResolutionRequest):
        return self._host.resolve_agent(request)

    def build_run_config(self, request: RunConfigResolutionRequest):
        return self._host.build_run_config(request)

    def resolve_model(self, request: dict[str, Any]):
        return self._host.resolve_model(request)

    def list_models(self, request: ModelListRequest):
        return self._host.list_models(request)

    def authorize(self, connection_id: str, method: str, params: dict[str, Any]) -> bool:
        connection = self.connections.get(connection_id)
        return bool(
            connection is not None
            and self._grant(connection.principal, method, copy_json(params))
            and self._host.authorize(connection_id, method, params)
        )

    def resolve_principal(self, connection_id: str, method: str, params: dict[str, Any]) -> dict[str, Any]:
        del method, params
        connection = self.connections.get(connection_id)
        if connection is None:
            raise PermissionError("connection_unavailable")
        return connection.principal

    def is_connected(self, connection_id: str) -> bool:
        connection = self.connections.get(connection_id)
        return connection is not None and connection._is_connected()

    def can_offer_approval(self, connection_id: str, params: dict[str, Any]) -> bool:
        connection = self.connections.get(connection_id)
        return connection is not None and connection._can_offer_approval(params)

    def authorize_tool_result_resource(self, request: ToolResultResourceAuthorizationRequest) -> bool:
        return request.connection_id in self.connections and self._host.authorize_tool_result_resource(request)


class GatewayHostFactory:
    def __init__(
        self,
        authenticator: Authenticator,
        server_factory: Callable[[str, AppServerHost], AppServer | AbstractContextManager[AppServer]],
        *,
        host: AppServerHost,
        authorize: Authorizer,
        output_authorizer: OutputAuthorizer,
    ) -> None:
        self._authenticator = authenticator
        self._server_factory = server_factory
        self._host = host
        self._authorize = authorize
        self._output_authorizer = output_authorizer
        self._tenants: dict[str, tuple[AppServer, _ConnectionHost]] = {}
        self._lock = Lock()
        self._closed = False

    def authenticate(self, headers: Mapping[str, str]) -> dict[str, Any] | None:
        principal = self._authenticator.authenticate(headers)
        return None if principal is None else self._validated_principal(principal)

    @staticmethod
    def _validated_principal(principal: Mapping[str, Any]) -> dict[str, Any]:
        if not isinstance(principal, Mapping):
            raise GatewayError("permission_denied")
        try:
            trusted = _ingress_principal(principal, tenant_id=principal.get("tenant_id", ""))
            canonical_json_bytes(trusted)
        except (TypeError, ValueError) as exc:
            raise GatewayError("permission_denied") from exc
        return copy_json(trusted)

    def open(self, principal: Mapping[str, Any], transport: OutboundAppServerTransport) -> GatewayConnection:
        trusted = self._validated_principal(principal)
        tenant_id = trusted["tenant_id"]
        with self._lock:
            if self._closed:
                raise GatewayError("connection_unavailable")
            if tenant_id not in self._tenants:
                self._tenants[tenant_id] = self._open_tenant(tenant_id)
            server, host = self._tenants[tenant_id]
            if server.router.is_registered(transport.connection_id):
                raise GatewayError("connection_unavailable")
            connection = GatewayConnection(server, host, trusted, transport, self._output_authorizer)
            host.connections[transport.connection_id] = connection
            server.router.register_transport(connection)
            return connection

    def _open_tenant(self, tenant_id: str) -> tuple[AppServer, _ConnectionHost]:
        host = _ConnectionHost(self._host, self._authorize)
        with ExitStack() as stack:
            supplied = self._server_factory(tenant_id, host)
            server = supplied if isinstance(supplied, AppServer) else stack.enter_context(supplied)
            stack.callback(server.kernel.close)
            if server.host is not host or server.kernel.tenant_id != tenant_id or server.kernel._can_drive_client_sessions:
                raise ValueError("gateway requires an observer App Server bound to its authenticated tenant and host")
            resources = stack.pop_all()

        def disconnected(connection_id: str) -> None:
            with self._lock:
                connection = host.connections.pop(connection_id, None)
                last = connection is not None and not host.connections
                if last:
                    self._tenants.pop(tenant_id, None)
            try:
                server.processor._handle_disconnect(connection_id)
            finally:
                try:
                    if connection is not None:
                        connection._close_transport()
                finally:
                    if last:
                        if current_thread() is server.kernel._worker._thread:
                            # A failed outbound write can disconnect on the observer itself.
                            Thread(target=resources.close, name="gateway-tenant-close", daemon=True).start()
                        else:
                            resources.close()

        server.router.set_disconnect_handler(disconnected)
        server.processor._gateway_connected = host.is_connected
        server.run_adapter._gateway_approval_eligible = host.can_offer_approval
        return server, host

    def close(self) -> None:
        with self._lock:
            self._closed = True
            connections = tuple(connection for _, host in self._tenants.values() for connection in host.connections.values())
        with ExitStack() as stack:
            for connection in connections:
                stack.callback(connection.close)


class GatewayConnection:
    def __init__(
        self,
        server: AppServer,
        host: _ConnectionHost,
        principal: dict[str, Any],
        transport: OutboundAppServerTransport,
        output_authorizer: OutputAuthorizer,
    ) -> None:
        self.server = server
        self.connection_id = transport.connection_id
        self.tenant_id: str = principal["tenant_id"]
        self._host = host
        self._principal = principal
        self._transport = transport
        self._output_authorizer = output_authorizer
        self._requests: dict[str | int, tuple[str, str | None, dict[str, Any]]] = {}
        self._approval_subscriptions: dict[str, object] = {}
        self._dispatch_lock = Lock()

    @property
    def principal(self) -> dict[str, Any]:
        return copy_json(self._principal)

    def _is_open(self) -> bool:
        return self._host.connections.get(self.connection_id) is self

    def _is_connected(self) -> bool:
        is_open = getattr(self._transport, "is_open", None)
        return self._is_open() and (not callable(is_open) or is_open())

    def _check_open(self) -> None:
        if not self._is_open():
            raise GatewayError("connection_unavailable")

    def close(self) -> None:
        if self._is_open():
            self.server.processor.disconnect_connection(self.connection_id)

    def _close_transport(self) -> None:
        close = getattr(self._transport, "close", None)
        if callable(close):
            close()

    def authorize_thread(
        self, thread_id: str, method: str = "thread/events/list", *, params: dict[str, Any] | None = None
    ) -> None:
        self._check_open()
        if not _valid_thread_id(thread_id):
            raise GatewayError("invalid_frame")
        params = {"threadId": thread_id} if params is None else params
        permitted = self._host.authorize(self.connection_id, method, params)
        if not permitted and not self._host.authorize(self.connection_id, "thread/read", {"threadId": thread_id}):
            raise GatewayError("thread_not_found")
        with _thread_read_errors():
            first = self.server.kernel.store.read(thread_id, limit=1)
        if not first.records:
            raise GatewayError("thread_not_found")
        if not permitted:
            raise GatewayError("permission_denied")

    def allows_output(self, thread_id: str, kind: str, payload: dict[str, Any]) -> bool:
        self._check_open()
        return self._output_authorizer(self.principal, thread_id, kind, copy_json(payload))

    def _permits_delivery(self, thread_id: str | None, method: str, params: dict[str, Any], payload: dict[str, Any]) -> bool:
        if not self._is_open() or not self._host.authorize(self.connection_id, method, params):
            return False
        return self._output_authorizer(self.principal, thread_id or "", "rpc", copy_json(payload))

    def _write_guarded(self, payload: dict[str, Any], permits: Callable[[], bool]) -> None:
        write_guarded = getattr(self._transport, "write_guarded", None)
        if callable(write_guarded):
            write_guarded(payload, permits)
        else:
            self._transport.write_outbound(payload)

    def subscribe_approvals(self, thread_id: str, subscription: object) -> None:
        self._approval_subscriptions[thread_id] = subscription
        self.server.run_adapter.subscribe(thread_id, self.connection_id, gateway_subscription=True)

    def unsubscribe_approvals(self, thread_id: str) -> None:
        if self._approval_subscriptions.pop(thread_id, None) is not None:
            self.server.run_adapter.unsubscribe(thread_id, self.connection_id)

    def _can_offer_approval(self, params: dict[str, Any]) -> bool:
        thread_id = params["threadId"]
        if thread_id not in self._approval_subscriptions or not self._is_connected():
            return False
        try:
            self.authorize_thread(thread_id)
        except GatewayError:
            return False
        payload = {"jsonrpc": "2.0", "id": params["requestId"], "method": "approval/request", "params": params}
        return self._permits_delivery(thread_id, "approval/resolve", params, payload)

    def dispatch(self, payload: dict[str, Any]) -> None:
        with self._dispatch_lock:
            self._check_open()
            try:
                message = JsonRpcMessage.from_dict(payload).message
            except (KeyError, TypeError, ValueError):
                self.server.processor.process_message(self.connection_id, payload)
                return
            if isinstance(message, (JsonRpcResponse, JsonRpcError)) and message.id.to_wire() is not None:
                pending = self.server.router.get_pending_server_request(message.id)
                if (
                    pending is not None
                    and pending.method == "approval/request"
                    and (
                        pending.connection_id != self.connection_id
                        or pending.params is None
                        or not self._can_offer_approval(pending.params)
                    )
                ):
                    return
            if not isinstance(message, JsonRpcRequest) or message.method not in CLIENT_METHODS:
                self.server.processor.process_message(self.connection_id, payload)
                return

            method = message.method
            params = copy_json(message.params) if isinstance(message.params, dict) else {}
            thread_id = params.get("inputId" if method == "thread/start" else "threadId")
            thread_id = thread_id if type(thread_id) is str and thread_id else None
            try:
                if thread_id is not None and not _valid_thread_id(thread_id):
                    raise GatewayError("invalid_frame")
                if thread_id is not None and method.startswith(("thread/", "turn/", "approval/")) and method != "thread/start":
                    self.authorize_thread(thread_id, method, params=params)
                elif not self._host.authorize(self.connection_id, method, params):
                    raise GatewayError("permission_denied")
            except GatewayError as exc:
                if exc.code == "thread_not_found":
                    error = AppServerError.thread_not_found()
                elif exc.code == "invalid_frame":
                    error = AppServerError.invalid_params("Session identity must be nonempty text without NUL")
                elif exc.code == "connection_unavailable":
                    error = AppServerError.internal_error()
                else:
                    error = AppServerError(AppServerErrorCode.PERMISSION_DENIED, "permission_denied")
                self.write_outbound(JsonRpcError(message.id, error).to_dict())
                return

            if method == "thread/resume" and (params.get("subscribe", True) is True):
                payload = payload | {"params": params | {"subscribe": False}}
            request_id = message.id.require_wire()
            self._requests[request_id] = (method, thread_id, params)
            try:
                self.server.processor.process_message(self.connection_id, payload)
            finally:
                self._requests.pop(request_id, None)

    def write_outbound(self, payload: dict[str, Any]) -> None:
        if not self._is_open():
            return
        method = payload.get("method")
        if method is not None:
            if method != "approval/request":
                return
            params = payload["params"]
            approval_thread_id: str = params["threadId"]
            subscription = self._approval_subscriptions.get(approval_thread_id)

            def permits_approval() -> bool:
                return (
                    subscription is not None
                    and self._approval_subscriptions.get(approval_thread_id) is subscription
                    and self._can_offer_approval(params)
                )

            if permits_approval():
                write_approval = getattr(self._transport, "write_approval", None)
                if callable(write_approval):
                    write_approval(payload, permits_approval, subscription)
                else:
                    self._write_guarded(payload, permits_approval)
            else:
                self.server.router.cancel_server_request(RequestId(params["requestId"]))
            return
        request_id = payload.get("id")
        scope = self._requests.get(request_id) if request_id is not None else None
        error = payload.get("error")
        if isinstance(error, dict) and error.get("code") == AppServerErrorCode.INTERNAL_ERROR:
            payload = payload | {"error": AppServerError.internal_error().to_dict()}
        if scope is not None:
            request_method, thread_id, params = scope
            response = payload

            def permits_response() -> bool:
                return self._permits_delivery(thread_id, request_method, params, response)

            if permits_response():
                self._write_guarded(response, permits_response)
                return
            payload = {
                "jsonrpc": "2.0",
                "id": request_id,
                "error": AppServerError(AppServerErrorCode.PERMISSION_DENIED, "permission_denied").to_dict(),
            }
        self._transport.write_outbound(payload)
