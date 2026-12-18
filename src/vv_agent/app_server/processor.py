from __future__ import annotations

from collections.abc import Callable
from contextlib import suppress
from dataclasses import dataclass, field
from time import monotonic
from typing import Any, cast

from vv_agent.app_server.host import AppServerHost, DefaultAppServerHost, TrustedPrincipal
from vv_agent.app_server.outgoing import OutgoingRouter
from vv_agent.app_server.protocol import (
    ApprovalDecision,
    AppServerError,
    AppServerErrorCode,
    InitializeResponse,
    JsonRpcError,
    JsonRpcMessage,
    JsonRpcNotification,
    JsonRpcRequest,
    JsonRpcResponse,
    ModelListRequest,
    RequestId,
    ThreadModelSelectParams,
    TurnActionParams,
)
from vv_agent.app_server.request_serialization import (
    RequestAccess,
    RequestQueueOverloaded,
    RequestScope,
    RequestSerializationQueues,
)
from vv_agent.app_server.run_adapter import RunAdapter, TurnResumeError
from vv_agent.app_server.thread_state import ThreadStateManager
from vv_agent.app_server.thread_store import ThreadRecord, ThreadStore
from vv_agent.app_server.transport import ChannelTransport
from vv_agent.kernel._requirements import SessionRequirements
from vv_agent.kernel._sql import UnsupportedFeatureLevel
from vv_agent.session.app_server import (
    SubmissionConflict,
    TurnMismatch,
    _KernelRunAdapter,
    _KernelThreadStore,
    _ThreadStatusProjection,
)
from vv_agent.session.interactions import InteractionError
from vv_agent.session.runtime import static_session_requirements
from vv_agent.session.store import Conflict
from vv_agent.session.surfaces import _ControlApplicationPending, _principal_payload

CLIENT_METHODS: tuple[str, ...] = (
    "initialize",
    "initialized",
    "model/list",
    "thread/start",
    "thread/fork",
    "thread/resume",
    "thread/read",
    "thread/context/read",
    "thread/compact/start",
    "thread/events/list",
    "thread/toolResult/read",
    "thread/model/select",
    "thread/status",
    "thread/list",
    "thread/archive",
    "thread/unsubscribe",
    "turn/start",
    "turn/resume",
    "turn/steer",
    "turn/followUp",
    "turn/interrupt",
    "turn/action",
    "approval/resolve",
    "schema/export",
)

SERVER_NOTIFICATION_METHODS: tuple[str, ...] = (
    "thread/started",
    "thread/status/changed",
    "thread/archived",
    "turn/started",
    "item/started",
    "item/agentMessage/delta",
    "item/reasoning/delta",
    "item/toolCall/delta",
    "item/completed",
    "approval/requested",
    "approval/resolved",
    "error/warning",
    "turn/completed",
    "contextCompaction/started",
    "contextCompaction/completed",
    "contextCompaction/failed",
)

SERVER_REQUEST_METHODS: tuple[str, ...] = ("approval/request",)
_GATEWAY_ARCHIVE_WAIT_SECONDS = 2.0

SERVER_CAPABILITIES: dict[str, object] = {
    "modelList": True,
    "threadLifecycle": True,
    "notificationOptOut": True,
    "schemaExport": True,
    "approvalResolve": True,
    "controllerAdmission": True,
}


@dataclass(slots=True)
class ConnectionState:
    initialized: bool = False
    ready_for_notifications: bool = False
    client_name: str | None = None
    client_title: str | None = None
    client_version: str | None = None
    experimental_api: bool = False
    reasoning: bool = False
    opt_out_notification_methods: set[str] = field(default_factory=set)


class MessageProcessor:
    def __init__(
        self,
        *,
        router: OutgoingRouter,
        host: AppServerHost | None = None,
        store: _KernelThreadStore | None = None,
        state_manager: ThreadStateManager | None = None,
        run_adapter: _KernelRunAdapter | None = None,
        serialization_queues: RequestSerializationQueues | None = None,
    ) -> None:
        self._router = router
        self._host = host or DefaultAppServerHost()
        self._store = store or ThreadStore()
        self._state_manager = state_manager or ThreadStateManager()
        self._serialization_queues = serialization_queues or RequestSerializationQueues()
        self._run_adapter = run_adapter or RunAdapter(
            host=self._host,
            store=self._store,
            state_manager=self._state_manager,
            router=self._router,
        )
        self._connections: dict[str, ConnectionState] = {}
        self._gateway_connected: Callable[[str], bool] | None = None
        self._router.set_notification_filter(self._should_send_notification)
        self._router.set_disconnect_handler(self._handle_disconnect)

    def process_next(self, transport: ChannelTransport) -> None:
        self.process_message(transport.connection_id, transport.receive_inbound())

    def process_message(self, connection_id: str, payload: dict[str, Any]) -> None:
        try:
            message = JsonRpcMessage.from_dict(payload).message
        except (KeyError, TypeError, ValueError):
            if isinstance(payload, dict) and "method" not in payload and ("result" in payload or "error" in payload):
                return
            raw_id = payload.get("id")
            request_id = RequestId(raw_id if isinstance(raw_id, (str, int)) and not isinstance(raw_id, bool) else None)
            self._router.send_error(connection_id, request_id, AppServerError.invalid_request())
            return
        if isinstance(message, JsonRpcResponse):
            self._handle_server_response(connection_id, message)
            return
        if isinstance(message, JsonRpcError):
            if message.id.to_wire() is None:
                return
            self._router.resolve_error(connection_id, message)
            return
        if isinstance(message, JsonRpcNotification):
            self._handle_notification(connection_id, message)
            return
        self._handle_request(connection_id, message)

    def _handle_server_response(self, connection_id: str, response: JsonRpcResponse) -> None:
        pending = self._router.get_pending_server_request(response.id)
        if pending is None or pending.connection_id != connection_id or pending.method != "approval/request":
            self._router.resolve_response(connection_id, response)
            return

        params = pending.params
        if not isinstance(params, dict):
            return
        thread_id = self._pending_approval_identity(params.get("threadId"))
        turn_id = self._pending_approval_identity(params.get("turnId"))
        request_id = self._pending_approval_identity(params.get("requestId"))
        if thread_id is None or turn_id is None or request_id is None or request_id != response.id.to_wire():
            return
        if not isinstance(response.result, dict):
            return
        try:
            decision = self._approval_decision_payload(
                response.result,
                allowed={"decision", "reason", "metadata"},
            )
        except ValueError:
            return

        def resolve() -> None:
            if not self._host.authorize(connection_id, "approval/resolve", params):
                return
            principal = self._trusted_principal(connection_id, "approval/resolve", params)
            self._run_adapter.resolve_approval(
                connection_id=connection_id,
                thread_id=thread_id,
                turn_id=turn_id,
                request_id=request_id,
                decision=decision,
                actor=principal,
            )

        try:
            future = self._serialization_queues.enqueue(
                key=RequestScope.thread(thread_id),
                access="exclusive",
                fn=resolve,
            )
            future.result()
        except Exception:
            # A response has no response. Keep the durable wait recoverable for
            # an explicit approval/resolve after invalid, stale, or failed input.
            return

    def _handle_notification(self, connection_id: str, notification: JsonRpcNotification) -> None:
        if notification.method == "initialized":
            state = self._state(connection_id)
            if state.initialized:
                state.ready_for_notifications = True

    def _handle_request(self, connection_id: str, request: JsonRpcRequest) -> None:
        state = self._state(connection_id)
        if request.method == "initialize":
            self._handle_initialize(connection_id, request, state)
            return
        if not state.initialized:
            self._router.send_error(connection_id, request.id, AppServerError.not_initialized())
            return
        if request.method == "model/list":
            self._serialize_or_run(connection_id, request, lambda: self._handle_model_list(connection_id, request))
            return
        if request.method == "thread/start":
            self._serialize_or_run(
                connection_id,
                request,
                lambda principal=None: self._handle_thread_start(connection_id, request, principal),
                uses_principal=True,
            )
            return
        if request.method == "thread/fork":
            self._serialize_or_run(
                connection_id,
                request,
                lambda principal=None: self._handle_thread_fork(connection_id, request, principal),
                uses_principal=True,
            )
            return
        if request.method == "thread/model/select":
            self._serialize_or_run(
                connection_id,
                request,
                lambda principal=None: self._handle_model_select(connection_id, request, principal),
                uses_principal=True,
            )
            return
        if request.method == "thread/context/read":
            self._serialize_or_run(connection_id, request, lambda: self._handle_context_read(connection_id, request))
            return
        if request.method == "thread/compact/start":
            self._serialize_or_run(
                connection_id,
                request,
                lambda principal=None: self._handle_compact_start(connection_id, request, principal),
                uses_principal=True,
            )
            return
        if request.method == "thread/read":
            self._serialize_or_run(connection_id, request, lambda: self._handle_thread_read(connection_id, request))
            return
        if request.method == "thread/events/list":
            self._serialize_or_run(connection_id, request, lambda: self._handle_events_list(connection_id, request))
            return
        if request.method == "thread/toolResult/read":
            self._serialize_or_run(connection_id, request, lambda: self._handle_tool_result_read(connection_id, request))
            return
        if request.method == "thread/status":
            self._serialize_or_run(connection_id, request, lambda: self._handle_thread_status(connection_id, request))
            return
        if request.method == "thread/resume":
            self._serialize_or_run(connection_id, request, lambda: self._handle_thread_resume(connection_id, request))
            return
        if request.method == "thread/list":
            self._serialize_or_run(connection_id, request, lambda: self._handle_thread_list(connection_id, request))
            return
        if request.method == "thread/archive":
            self._serialize_or_run(
                connection_id,
                request,
                lambda principal=None: self._handle_thread_archive(connection_id, request, principal),
                uses_principal=True,
            )
            return
        if request.method == "thread/unsubscribe":
            self._serialize_or_run(connection_id, request, lambda: self._handle_thread_unsubscribe(connection_id, request))
            return
        if request.method == "turn/start":
            self._serialize_or_run(
                connection_id,
                request,
                lambda principal=None: self._handle_turn_start(connection_id, request, principal),
                uses_principal=True,
            )
            return
        if request.method == "turn/resume":
            self._serialize_or_run(connection_id, request, lambda: self._handle_turn_resume(connection_id, request))
            return
        if request.method == "turn/steer":
            self._serialize_or_run(
                connection_id,
                request,
                lambda principal=None: self._handle_turn_steer(connection_id, request, principal),
                uses_principal=True,
            )
            return
        if request.method == "turn/followUp":
            self._serialize_or_run(
                connection_id,
                request,
                lambda principal=None: self._handle_turn_follow_up(connection_id, request, principal),
                uses_principal=True,
            )
            return
        if request.method == "turn/interrupt":
            self._serialize_or_run(
                connection_id,
                request,
                lambda principal=None: self._handle_turn_interrupt(connection_id, request, principal),
                uses_principal=True,
            )
            return
        if request.method == "turn/action":
            self._serialize_or_run(
                connection_id,
                request,
                lambda principal=None: self._handle_turn_action(connection_id, request, principal),
                uses_principal=True,
            )
            return
        if request.method == "approval/resolve":
            self._serialize_or_run(
                connection_id,
                request,
                lambda principal=None: self._handle_approval_resolve(connection_id, request, principal),
                uses_principal=True,
            )
            return
        if request.method == "schema/export":
            self._serialize_or_run(connection_id, request, lambda: self._handle_schema_export(connection_id, request))
            return
        self._router.send_error(connection_id, request.id, AppServerError.method_not_found(request.method))

    def _serialize_or_run(
        self,
        connection_id: str,
        request: JsonRpcRequest,
        handler: Callable[..., None],
        *,
        uses_principal: bool = False,
    ) -> None:
        def authorized_dispatch():
            params = request.params if isinstance(request.params, dict) else {}
            principal = None
            if request.method.startswith(("thread/", "turn/")) or request.method == "approval/resolve":
                if not self._host.authorize(connection_id, request.method, params):
                    self._router.send_error(
                        connection_id,
                        request.id,
                        AppServerError(
                            AppServerErrorCode.PERMISSION_DENIED,
                            "permission_denied",
                            {"reason": "permission_denied"} if request.method == "thread/toolResult/read" else None,
                        ),
                    )
                    return
                principal = self._trusted_principal(connection_id, request.method, params)
            if uses_principal:
                handler(principal)
            else:
                handler()

        try:
            future = self._serialization_queues.enqueue(
                key=self._request_scope(request),
                access=self._request_access(request.method),
                fn=authorized_dispatch,
            )
        except RequestQueueOverloaded:
            self._router.send_error(connection_id, request.id, AppServerError.server_overloaded())
            return
        try:
            future.result()
        except InteractionError as exc:
            self._router.send_error(connection_id, request.id, AppServerError(-32602, exc.reason, {"reason": exc.reason}))
        except PermissionError:
            self._router.send_error(
                connection_id, request.id, AppServerError(-32027, "permission_denied", {"reason": "permission_denied"})
            )
        except SubmissionConflict:
            self._router.send_error(
                connection_id, request.id, AppServerError(AppServerErrorCode.SUBMISSION_CONFLICT, "submission_conflict")
            )
        except TurnMismatch as exc:
            self._router.send_error(
                connection_id, request.id, AppServerError(AppServerErrorCode.SUBMISSION_TURN_MISMATCH, str(exc))
            )
        except ValueError as exc:
            self._router.send_error(connection_id, request.id, AppServerError.invalid_params(str(exc)))
        except Exception as exc:
            self._router.send_error(connection_id, request.id, AppServerError.internal_error(str(exc)))

    def _trusted_principal(
        self,
        connection_id: str,
        method: str,
        params: dict[str, Any],
    ) -> TrustedPrincipal | None:
        resolver = getattr(self._host, "resolve_principal", None)
        if not callable(resolver):
            return None
        principal = resolver(connection_id, method, params)
        if principal is None:
            return None
        payload = _principal_payload(principal)
        if payload["tenant_id"] != self._store.kernel.tenant_id:
            raise PermissionError("principal tenant does not match the session store tenant")
        return payload

    def _request_scope(self, request: JsonRpcRequest) -> RequestScope:
        if request.method == "model/list":
            return RequestScope.global_read("model")
        if request.method == "schema/export":
            return RequestScope.global_read("schema")
        if request.method == "thread/start":
            return RequestScope.global_scope("thread-create")
        if request.method == "thread/list":
            return RequestScope.global_read("thread-list")
        thread_id = self._thread_id_from_request(request)
        return RequestScope.thread(thread_id or "missing-thread")

    def _request_access(self, method: str) -> RequestAccess:
        if method in {
            "model/list",
            "schema/export",
            "thread/list",
            "thread/read",
            "thread/status",
            "thread/events/list",
            "thread/toolResult/read",
            "thread/context/read",
        }:
            return "shared_read"
        return "exclusive"

    def _handle_initialize(self, connection_id: str, request: JsonRpcRequest, state: ConnectionState) -> None:
        if state.initialized:
            self._router.send_error(connection_id, request.id, AppServerError.already_initialized())
            return
        if not isinstance(request.params, dict):
            self._router.send_error(connection_id, request.id, AppServerError.invalid_params("params must be an object"))
            return
        params = request.params
        raw_client_info = params.get("clientInfo")
        if not isinstance(raw_client_info, dict):
            self._router.send_error(connection_id, request.id, AppServerError.invalid_params("clientInfo is required"))
            return
        client_info = raw_client_info
        client_name = client_info.get("name")
        if not isinstance(client_name, str) or not client_name.strip():
            self._router.send_error(connection_id, request.id, AppServerError.invalid_params("clientInfo.name is required"))
            return
        for field_name in ("title", "version"):
            value = client_info.get(field_name)
            if value is not None and not isinstance(value, str):
                self._router.send_error(
                    connection_id,
                    request.id,
                    AppServerError.invalid_params(f"clientInfo.{field_name} must be a string"),
                )
                return
        raw_capabilities = params.get("capabilities")
        if raw_capabilities is not None and not isinstance(raw_capabilities, dict):
            self._router.send_error(connection_id, request.id, AppServerError.invalid_params("capabilities must be an object"))
            return
        capabilities = raw_capabilities if isinstance(raw_capabilities, dict) else {}
        experimental_api = capabilities.get("experimentalApi", False)
        if not isinstance(experimental_api, bool):
            self._router.send_error(
                connection_id,
                request.id,
                AppServerError.invalid_params("experimentalApi must be a boolean"),
            )
            return
        reasoning = capabilities.get("reasoning", False)
        if not isinstance(reasoning, bool):
            self._router.send_error(
                connection_id,
                request.id,
                AppServerError.invalid_params("reasoning must be a boolean"),
            )
            return
        raw_opt_out = capabilities.get("optOutNotificationMethods", [])
        if not isinstance(raw_opt_out, list):
            self._router.send_error(
                connection_id,
                request.id,
                AppServerError.invalid_params("optOutNotificationMethods must be a list of strings"),
            )
            return
        opt_out_methods: list[str] = []
        for method in raw_opt_out:
            if not isinstance(method, str):
                self._router.send_error(
                    connection_id,
                    request.id,
                    AppServerError.invalid_params("optOutNotificationMethods must be a list of strings"),
                )
                return
            opt_out_methods.append(method)
        state.initialized = True
        state.client_name = client_name
        state.client_title = client_info.get("title")
        state.client_version = client_info.get("version")
        state.experimental_api = experimental_api
        state.reasoning = reasoning
        state.opt_out_notification_methods = set(opt_out_methods)
        state.ready_for_notifications = True
        self._run_adapter.set_reasoning_capability(connection_id, reasoning)
        response_capabilities = dict(SERVER_CAPABILITIES)
        if reasoning:
            response_capabilities["reasoning"] = True
        response = InitializeResponse(
            user_agent="vv-agent-app-server",
            protocol_version="v5",
            capabilities=response_capabilities,
        )
        self._router.send_response(connection_id, request.id, response.to_dict())

    def connection_state(self, connection_id: str) -> ConnectionState:
        return self._state(connection_id)

    def disconnect_connection(self, connection_id: str) -> None:
        self._router.unregister_transport(connection_id)

    def _should_send_notification(self, connection_id: str, method: str) -> bool:
        state = self._connections.get(connection_id)
        if state is None or not state.initialized:
            return False
        return method not in state.opt_out_notification_methods

    def _state(self, connection_id: str) -> ConnectionState:
        state = self._connections.get(connection_id)
        if state is None:
            state = ConnectionState()
            self._connections[connection_id] = state
        return state

    def _handle_disconnect(self, connection_id: str) -> None:
        self._connections.pop(connection_id, None)
        self._run_adapter.set_reasoning_capability(connection_id, False)
        self._run_adapter.unsubscribe_connection(connection_id)

    def _handle_model_list(self, connection_id: str, request: JsonRpcRequest) -> None:
        params = self._params_object(connection_id, request, allow_missing=True)
        if params is None:
            return
        if not self._closed_params(connection_id, request, params, {"agentKey", "provider"}):
            return
        agent_key = self._optional_string_param(connection_id, request, params, "agentKey")
        if agent_key is _INVALID_PARAM:
            return
        assert agent_key is None or isinstance(agent_key, str)
        provider = self._optional_string_param(connection_id, request, params, "provider")
        if provider is _INVALID_PARAM:
            return
        assert provider is None or isinstance(provider, str)
        model_request = ModelListRequest(agent_key=agent_key, provider=provider)
        self._router.send_response(connection_id, request.id, self._host.list_models(model_request).to_dict())

    def _static_session_bootstrap(self, agent, config, *, agent_key: str, resolved) -> SessionRequirements:
        """Build the host-owned L2 floor for the initially frozen runtime."""

        del agent_key
        handler_version = self._run_adapter.kernel.default_handler_version
        return static_session_requirements(
            agent,
            config,
            resolved,
            level=2,
            handler_version=handler_version,
            extra_capabilities=self._run_adapter.kernel.capabilities,
        )

    def _handle_thread_start(
        self,
        connection_id: str,
        request: JsonRpcRequest,
        principal: TrustedPrincipal | None,
    ) -> None:
        params = self._params_object(connection_id, request, allow_missing=True)
        if params is None:
            return
        agent_key = params.get("agentKey", "default")
        if not isinstance(agent_key, str):
            self._router.send_error(connection_id, request.id, AppServerError.invalid_params("agentKey must be a string"))
            return
        cwd = params.get("cwd")
        if cwd is not None and not isinstance(cwd, str):
            self._router.send_error(connection_id, request.id, AppServerError.invalid_params("cwd must be a string"))
            return
        metadata = params.get("metadata")
        if metadata is not None and not isinstance(metadata, dict):
            self._router.send_error(connection_id, request.id, AppServerError.invalid_params("metadata must be an object"))
            return
        input_id = self._required_identity(connection_id, request, params, "inputId")
        if input_id is None or not self._closed_params(
            connection_id, request, params, {"inputId", "agentKey", "cwd", "metadata"}
        ):
            return
        try:
            context = None
            bootstrap = None
            strict_policy = False
            try:
                context = self._run_adapter.kernel.session_attributes(input_id).get("app_server_context")
            except (KeyError, Conflict):
                from vv_agent.app_server.host import AgentResolutionRequest, RunConfigResolutionRequest

                agent = self._host.resolve_agent(AgentResolutionRequest(input_id, agent_key, cwd, metadata))
                config = self._host.build_run_config(RunConfigResolutionRequest(input_id, agent_key, cwd, metadata))
                strict_policy = config.strict_policy
                if config.model_provider is not None or strict_policy:
                    runtime = self._run_adapter.kernel.runtime(agent, config)
                    bootstrap = self._static_session_bootstrap(
                        agent,
                        config,
                        agent_key=agent_key,
                        resolved=runtime.resolved,
                    )
                    if not self._store.prepare_static_session(bootstrap, strict_policy=strict_policy):
                        bootstrap = None
                    task = runtime.compile("", input_id + "/context", control=True)
                    context = runtime._definition(task)
            payload = self._store.create_thread_receipt(
                input_id=input_id,
                agent_key=agent_key,
                cwd=cwd,
                metadata=metadata,
                context=context,
                principal=principal,
                bootstrap=bootstrap,
                strict_policy=strict_policy,
            )
        except Conflict as exc:
            raise SubmissionConflict("submission_conflict") from exc
        self._run_adapter.subscribe(input_id, connection_id)
        self._router.send_response(connection_id, request.id, payload)
        if not payload["replayed"]:
            self._router.send_notification(
                connection_id, "thread/started", {k: v for k, v in payload.items() if k not in {"accepted", "replayed"}}
            )

    def _handle_thread_fork(
        self,
        connection_id: str,
        request: JsonRpcRequest,
        principal: TrustedPrincipal | None,
    ) -> None:
        params = self._params_object(connection_id, request)
        if params is None:
            return
        from vv_agent.session.fork import validate_params

        try:
            validate_params(params)
            result = self._run_adapter.fork_thread(params, principal=principal)
        except KeyError:
            self._router.send_error(connection_id, request.id, AppServerError.thread_not_found())
            return
        except SubmissionConflict:
            raise
        except UnsupportedFeatureLevel as exc:
            self._router.send_error(
                connection_id,
                request.id,
                AppServerError.invalid_params(str(exc), {"reason": "model_selection_unavailable"}),
            )
            return
        except ValueError as exc:
            self._router.send_error(connection_id, request.id, AppServerError.invalid_params(str(exc)))
            return
        self._router.send_response(connection_id, request.id, result)

    def _handle_model_select(
        self,
        connection_id: str,
        request: JsonRpcRequest,
        principal: TrustedPrincipal | None,
    ) -> None:
        params = self._params_object(connection_id, request)
        if params is None:
            return
        try:
            selection = ThreadModelSelectParams.from_dict(params)
            result = self._run_adapter.select_model(
                thread_id=selection.thread_id,
                input_id=selection.input_id,
                selection=selection.selection,
                actor=principal,
            )
        except KeyError:
            self._router.send_error(connection_id, request.id, AppServerError.thread_not_found())
            return
        except SubmissionConflict:
            raise
        except UnsupportedFeatureLevel as exc:
            self._router.send_error(
                connection_id,
                request.id,
                AppServerError.invalid_params(str(exc), {"reason": "model_selection_unavailable"}),
            )
            return
        except ValueError as exc:
            self._router.send_error(connection_id, request.id, AppServerError.invalid_params(str(exc)))
            return
        self._router.send_response(connection_id, request.id, result)

    def _handle_context_read(self, connection_id: str, request: JsonRpcRequest) -> None:
        params = self._params_object(connection_id, request)
        if params is None:
            return
        thread_id = self._required_string_param(connection_id, request, params, "threadId")
        if not thread_id or not self._closed_params(connection_id, request, params, {"threadId"}):
            return
        from vv_agent.session.context_view import ContextSnapshotBusy

        try:
            result = self._run_adapter.read_context(thread_id)
        except ContextSnapshotBusy:
            self._router.send_error(connection_id, request.id, AppServerError.server_overloaded())
            return
        except KeyError:
            self._router.send_error(connection_id, request.id, AppServerError.thread_not_found())
            return
        self._router.send_response(connection_id, request.id, result)

    def _handle_compact_start(
        self,
        connection_id: str,
        request: JsonRpcRequest,
        principal: TrustedPrincipal | None,
    ) -> None:
        import re

        from vv_agent.session.app_server import ContextVersionMismatch

        params = self._params_object(connection_id, request)
        if params is None:
            return
        thread_id = self._required_string_param(connection_id, request, params, "threadId")
        action_id = self._required_identity(connection_id, request, params, "actionId")
        if (
            not thread_id
            or not action_id
            or not self._closed_params(connection_id, request, params, {"threadId", "actionId", "expectedContextVersion"})
        ):
            return
        expected = params.get("expectedContextVersion")
        if "expectedContextVersion" in params and (
            not isinstance(expected, str) or re.fullmatch(r"[0-9a-f]{64}", expected) is None
        ):
            self._router.send_error(
                connection_id, request.id, AppServerError.invalid_params("expectedContextVersion must be a SHA-256 digest")
            )
            return
        try:
            result = self._run_adapter.compact_thread(
                thread_id=thread_id,
                action_id=action_id,
                expected_context_version=expected,
                connection_id=connection_id,
                actor=principal,
            )
        except KeyError:
            self._router.send_error(connection_id, request.id, AppServerError.thread_not_found())
            return
        except ContextVersionMismatch:
            self._router.send_error(
                connection_id, request.id, AppServerError(AppServerErrorCode.CONTEXT_VERSION_MISMATCH, "context_version_mismatch")
            )
            return
        except TurnResumeError as exc:
            self._router.send_error(connection_id, request.id, AppServerError.invalid_params(str(exc)))
            return
        self._router.send_response(connection_id, request.id, result)

    def _handle_thread_read(self, connection_id: str, request: JsonRpcRequest) -> None:
        params = self._params_object(connection_id, request)
        if params is None:
            return
        thread_id = self._required_string_param(connection_id, request, params, "threadId")
        if not thread_id:
            return
        if not self._closed_params(connection_id, request, params, {"threadId"}):
            return
        try:
            snapshot, status = self._snapshot_to_dict(thread_id, connection_id=connection_id)
        except KeyError:
            self._router.send_error(connection_id, request.id, AppServerError.thread_not_found())
            return
        snapshot["state"] = self._run_adapter._visible_thread_status(connection_id, status)
        self._router.send_response(connection_id, request.id, snapshot)

    def _handle_thread_status(self, connection_id: str, request: JsonRpcRequest) -> None:
        params = self._params_object(connection_id, request)
        if params is None:
            return
        if set(params) != {"threadId"}:
            self._router.send_error(
                connection_id, request.id, AppServerError.invalid_params("thread/status requires exactly threadId")
            )
            return
        thread_id = self._required_string_param(connection_id, request, params, "threadId")
        if not thread_id:
            return
        try:
            _, status = self._store._read_thread_projection(
                thread_id, can_read_child=lambda child_id: self._run_adapter._can_read_child(connection_id, child_id)
            )
        except KeyError:
            self._router.send_error(connection_id, request.id, AppServerError.thread_not_found())
            return
        self._router.send_response(connection_id, request.id, self._run_adapter._visible_thread_status(connection_id, status))

    def _handle_thread_resume(self, connection_id: str, request: JsonRpcRequest) -> None:
        params = self._params_object(connection_id, request)
        if params is None:
            return
        thread_id = self._required_string_param(connection_id, request, params, "threadId")
        if not thread_id:
            return
        subscribe = params.get("subscribe", True)
        if not self._closed_params(connection_id, request, params, {"threadId", "subscribe"}):
            return
        if not isinstance(subscribe, bool):
            self._router.send_error(connection_id, request.id, AppServerError.invalid_params("subscribe must be a boolean"))
            return
        try:
            while True:
                generation = self._state_manager.notification_generation(thread_id) if subscribe else 0
                snapshot, status = self._snapshot_to_dict(thread_id, connection_id=connection_id, read_only=subscribe)
                if not subscribe:
                    break
                thread = snapshot["thread"]
                if thread["status"] == "closed":
                    self._router.send_error(connection_id, request.id, AppServerError.invalid_params("Thread is closed"))
                    return
                if thread["archivedAt"] is not None:
                    self._router.send_error(connection_id, request.id, AppServerError.thread_archived())
                    return
                previous = self._state_manager.is_subscribed(thread_id, connection_id)
                try:
                    if self._run_adapter.subscribe(
                        thread_id, connection_id, resume_position=(snapshot["state"]["projectionWatermark"], generation)
                    ):
                        break
                except BaseException:
                    if not previous and self._state_manager.is_subscribed(thread_id, connection_id):
                        with suppress(Exception):
                            self._run_adapter.unsubscribe(thread_id, connection_id)
                    raise
        except KeyError:
            self._router.send_error(connection_id, request.id, AppServerError.thread_not_found())
            return
        snapshot["state"] = self._run_adapter._visible_thread_status(connection_id, status)
        self._router.send_response(connection_id, request.id, snapshot)

        if subscribe:
            cast(Any, self._run_adapter).recover(connection_id, thread_id)

    def _handle_thread_list(self, connection_id: str, request: JsonRpcRequest) -> None:
        params = self._params_object(connection_id, request, allow_missing=True)
        if params is None:
            return
        include_archived = params.get("includeArchived", False)
        archived = params.get("archived")
        if not isinstance(include_archived, bool):
            self._router.send_error(
                connection_id,
                request.id,
                AppServerError.invalid_params("includeArchived must be a boolean"),
            )
            return
        if archived is not None and not isinstance(archived, bool):
            self._router.send_error(connection_id, request.id, AppServerError.invalid_params("archived must be a boolean"))
            return
        offset = self._optional_non_negative_int(connection_id, request, params, "offset")
        if offset is _INVALID_PARAM:
            return
        assert offset is None or isinstance(offset, int)
        limit = self._optional_non_negative_int(connection_id, request, params, "limit")
        if limit is _INVALID_PARAM:
            return
        assert limit is None or isinstance(limit, int)
        include_archived = include_archived or archived is True
        records = self._store.list_threads(
            include_archived=include_archived,
            authorize=lambda sid: self._host.authorize(connection_id, request.method, params | {"threadId": sid}),
            archived=archived,
            offset=offset or 0,
            limit=limit,
        )
        self._router.send_response(
            connection_id,
            request.id,
            {"threads": [self._thread_record_to_dict(record) for record in records]},
        )

    def _handle_thread_archive(
        self,
        connection_id: str,
        request: JsonRpcRequest,
        principal: TrustedPrincipal | None,
    ) -> None:
        params = self._params_object(connection_id, request)
        if params is None:
            return
        thread_id = self._required_string_param(connection_id, request, params, "threadId")
        if not thread_id:
            return
        connected = self._gateway_connected
        try:
            if connected is None:
                self._store.archive_thread(thread_id, actor=principal)
            else:
                deadline = monotonic() + _GATEWAY_ARCHIVE_WAIT_SECONDS
                self._store.archive_thread(
                    thread_id, actor=principal, keep_waiting=lambda: monotonic() < deadline and connected(connection_id)
                )
        except _ControlApplicationPending:
            self._router.send_error(connection_id, request.id, AppServerError.server_overloaded())
            return
        except KeyError:
            self._router.send_error(connection_id, request.id, AppServerError.thread_not_found())
            return
        self._state_manager.set_status(thread_id, "archived")
        payload = {"threadId": thread_id, "archived": True}
        status_payload = self._run_adapter._thread_status_projection(thread_id, connection_id=connection_id)
        self._router.send_response(connection_id, request.id, payload)
        self._router.send_notification(connection_id, "thread/archived", payload)
        self._run_adapter._send_thread_notification(
            connection_id,
            "thread/status/changed",
            status_payload,
        )

    def _handle_thread_unsubscribe(self, connection_id: str, request: JsonRpcRequest) -> None:
        params = self._params_object(connection_id, request)
        if params is None:
            return
        thread_id = self._required_string_param(connection_id, request, params, "threadId")
        if not thread_id:
            return
        try:
            self._store.read_thread(thread_id)
        except KeyError:
            self._router.send_error(connection_id, request.id, AppServerError.thread_not_found())
            return
        if self._gateway_connected is None:
            self._run_adapter.unsubscribe(thread_id, connection_id)
        self._router.send_response(connection_id, request.id, {"threadId": thread_id, "subscribed": False})

    def _submission_params(self, connection_id, request):
        params = self._params_object(connection_id, request)
        if params is None:
            return None
        fields = {"threadId", "inputId", "expectedTurnId", "input"}
        allowed = fields | ({"metadata"} if request.method == "turn/start" else set())
        if not self._closed_params(connection_id, request, params, allowed):
            return None
        if not fields <= set(params):
            self._router.send_error(
                connection_id,
                request.id,
                AppServerError.invalid_params("Submission requires threadId, inputId, expectedTurnId and input"),
            )
            return None
        for key in ("threadId", "inputId"):
            if self._required_identity(connection_id, request, params, key) is None:
                return None
        expected = params["expectedTurnId"]
        if (expected is not None or request.method != "turn/start") and self._required_identity(
            connection_id, request, params, "expectedTurnId"
        ) is None:
            return None
        if not isinstance(params["input"], list) or any(not isinstance(x, dict) for x in params["input"]):
            self._router.send_error(connection_id, request.id, AppServerError.invalid_params("input must be a list of objects"))
            return None
        if not isinstance(params.get("metadata", {}), dict):
            self._router.send_error(connection_id, request.id, AppServerError.invalid_params("metadata must be an object"))
            return None
        try:
            thread = self._store.read_thread(params["threadId"]).thread
        except KeyError:
            self._router.send_error(connection_id, request.id, AppServerError.thread_not_found())
            return None
        # Replays must reach the retained admission before lifecycle validation.
        if not self._store.kernel.store.read_input(params["threadId"], params["inputId"]):
            if thread.status == "closed":
                self._router.send_error(connection_id, request.id, AppServerError.invalid_params("Thread is closed"))
                return None
            if thread.archived_at is not None:
                self._router.send_error(connection_id, request.id, AppServerError.thread_archived())
                return None
        return params

    def _handle_turn_start(
        self,
        connection_id: str,
        request: JsonRpcRequest,
        principal: TrustedPrincipal | None,
    ) -> None:
        params = self._submission_params(connection_id, request)
        if params is None:
            return
        self._run_adapter.start_turn(
            connection_id=connection_id,
            thread_id=params["threadId"],
            input=params["input"],
            input_id=params["inputId"],
            expected_turn_id=params["expectedTurnId"],
            metadata=params.get("metadata"),
            request_id=request.id,
            actor=principal,
        )

    def _handle_turn_resume(self, connection_id: str, request: JsonRpcRequest) -> None:
        params = self._params_object(connection_id, request)
        if params is None:
            return
        expected_fields = {"threadId", "turnId"}
        if set(params) != expected_fields:
            self._router.send_error(
                connection_id,
                request.id,
                AppServerError.invalid_params("turn/resume requires exactly threadId and turnId"),
            )
            return
        thread_id = self._required_string_param(connection_id, request, params, "threadId")
        if not thread_id:
            return
        turn_id = self._required_string_param(connection_id, request, params, "turnId")
        if not turn_id:
            return
        try:
            snapshot = self._store.read_thread(thread_id)
        except KeyError:
            self._router.send_error(connection_id, request.id, AppServerError.thread_not_found())
            return
        if snapshot.thread.archived_at is not None and snapshot.thread.status != "closed":
            self._router.send_error(connection_id, request.id, AppServerError.thread_archived())
            return
        try:
            self._run_adapter.resume_turn(
                connection_id=connection_id,
                thread_id=thread_id,
                turn_id=turn_id,
                request_id=request.id,
            )
        except TurnResumeError as exc:
            self._router.send_error(connection_id, request.id, AppServerError.invalid_params(str(exc)))

    def _handle_turn_steer(
        self,
        connection_id: str,
        request: JsonRpcRequest,
        principal: TrustedPrincipal | None,
    ) -> None:
        self._handle_queue_input(connection_id, request, "steer", principal)

    def _handle_turn_follow_up(
        self,
        connection_id: str,
        request: JsonRpcRequest,
        principal: TrustedPrincipal | None,
    ) -> None:
        self._handle_queue_input(connection_id, request, "follow_up", principal)

    def _handle_queue_input(self, connection_id, request, kind, principal):
        params = self._submission_params(connection_id, request)
        if params is None:
            return
        payload, _ = self._run_adapter.submit_input(
            connection_id=connection_id,
            thread_id=params["threadId"],
            input_id=params["inputId"],
            expected_turn_id=params["expectedTurnId"],
            kind=kind,
            input=params["input"],
            actor=principal,
        )
        self._router.send_response(connection_id, request.id, payload)
        if kind == "follow_up":
            self._run_adapter.recover(connection_id, params["threadId"])
        elif not payload["replayed"]:
            # The response reflects the commit even if this wake hint is lost.
            with suppress(RuntimeError):
                self._run_adapter.wake(params["threadId"])

    def _handle_turn_interrupt(
        self,
        connection_id: str,
        request: JsonRpcRequest,
        principal: TrustedPrincipal | None,
    ) -> None:
        params = self._params_object(connection_id, request)
        if params is None or not self._closed_params(connection_id, request, params, {"threadId", "expectedTurnId", "actionId"}):
            return
        for name in ("threadId", "expectedTurnId", "actionId"):
            if self._required_identity(connection_id, request, params, name) is None:
                return
        try:
            payload = self._run_adapter.controller_action(
                connection_id=connection_id,
                thread_id=params["threadId"],
                turn_id=params["expectedTurnId"],
                action_id=params["actionId"],
                action={"kind": "cancel"},
                actor=principal,
            )
        except (KeyError, TurnResumeError) as exc:
            self._router.send_error(connection_id, request.id, AppServerError.invalid_params(str(exc)))
            return
        self._router.send_response(connection_id, request.id, payload)

    def _handle_turn_action(
        self,
        connection_id: str,
        request: JsonRpcRequest,
        principal: TrustedPrincipal | None,
    ) -> None:
        params = self._params_object(connection_id, request)
        if params is None:
            return
        try:
            action = TurnActionParams.from_dict(params)
        except (TypeError, ValueError):
            self._router.send_error(
                connection_id,
                request.id,
                AppServerError(-32602, "invalid_interaction_answer", {"reason": "invalid_interaction_answer"}),
            )
            return
        try:
            archived, known_turn = self._store._controller_turn_flags(action.thread_id, action.turn_id)
        except KeyError:
            self._router.send_error(connection_id, request.id, AppServerError.thread_not_found())
            return
        if archived:
            self._router.send_error(connection_id, request.id, AppServerError.thread_archived())
            return
        if not known_turn:
            self._router.send_error(
                connection_id, request.id, AppServerError(-32025, "Turn does not belong to the requested thread")
            )
            return
        try:
            payload = self._run_adapter.controller_action(
                thread_id=action.thread_id,
                turn_id=action.turn_id,
                action_id=action.action_id,
                action=action.action,
                connection_id=connection_id,
                actor=principal,
            )
        except TurnResumeError as exc:
            self._router.send_error(connection_id, request.id, AppServerError.invalid_params(str(exc)))
            return
        status_payload = self._run_adapter._thread_status_projection(action.thread_id)
        self._router.send_response(connection_id, request.id, payload)
        self._run_adapter._notify_subscribers(action.thread_id, "thread/status/changed", status_payload)

    def _handle_approval_resolve(
        self,
        connection_id: str,
        request: JsonRpcRequest,
        principal: TrustedPrincipal | None,
    ) -> None:
        params = self._params_object(connection_id, request)
        if params is None:
            return
        thread_id = self._required_string_param(connection_id, request, params, "threadId")
        if not thread_id:
            return
        turn_id = self._required_string_param(connection_id, request, params, "turnId")
        if not turn_id:
            return
        approval_request_id = self._required_string_param(connection_id, request, params, "requestId")
        if not approval_request_id:
            return
        try:
            decision = self._approval_decision_payload(
                params,
                allowed={"threadId", "turnId", "requestId", "decision", "reason", "metadata"},
            )
        except ValueError as exc:
            self._router.send_error(connection_id, request.id, AppServerError.invalid_params(str(exc)))
            return
        try:
            self._run_adapter.resolve_approval(
                connection_id=connection_id,
                thread_id=thread_id,
                turn_id=turn_id,
                request_id=approval_request_id,
                decision=decision,
                actor=principal,
                authorization_params=params,
            )
        except SubmissionConflict:
            raise
        except (KeyError, ValueError) as exc:
            self._router.send_error(connection_id, request.id, AppServerError.invalid_params(str(exc)))
            return
        self._router.send_response(connection_id, request.id, {})

    def _handle_schema_export(self, connection_id: str, request: JsonRpcRequest) -> None:
        from vv_agent.app_server.schema import export_schema_bundles

        params = self._params_object(connection_id, request, allow_missing=True)
        if params is None:
            return
        if params:
            self._router.send_error(connection_id, request.id, AppServerError.invalid_params("params must be empty"))
            return
        self._router.send_response(connection_id, request.id, export_schema_bundles())

    def _thread_id_from_request(self, request: JsonRpcRequest) -> str:
        params = request.params if isinstance(request.params, dict) else {}
        return str(params.get("threadId") or "")

    def _snapshot_to_dict(
        self, thread_id: str, *, connection_id: str, read_only: bool = False
    ) -> tuple[dict[str, Any], _ThreadStatusProjection]:
        snapshot, status = self._store._read_thread_projection(
            thread_id,
            read_only=read_only,
            can_read_child=lambda child_id: self._run_adapter._can_read_child(connection_id, child_id),
        )
        result: dict[str, Any] = {
            "thread": self._thread_record_to_dict(snapshot.thread),
            "turns": [
                {
                    "turnId": turn.turn_id,
                    "threadId": turn.thread_id,
                    "runId": turn.run_id,
                    "status": turn.status,
                    "startedAt": turn.started_at,
                    "completedAt": turn.completed_at,
                    "input": [dict(item) for item in turn.input],
                    "result": dict(turn.result),
                }
                for turn in snapshot.turns
            ],
            "items": [
                item.to_dict()
                for item in snapshot.items
                if item.item_type != "reasoning" or self._run_adapter.can_read_reasoning(connection_id, thread_id, item.turn_id)
            ],
            "state": snapshot.state,
        }
        return result, status

    def _handle_events_list(self, connection_id, request):
        from vv_agent.session.replay import InvalidCursor, list_events

        params = self._params_object(connection_id, request)
        if params is None or not self._closed_params(
            connection_id, request, params, {"threadId", "afterCursor", "throughCursor", "limit"}
        ):
            return
        sid = self._required_identity(connection_id, request, params, "threadId")
        if sid is None:
            return
        if any(name in params and not isinstance(params[name], dict) for name in ("afterCursor", "throughCursor")):
            self._router.send_error(
                connection_id, request.id, AppServerError(AppServerErrorCode.INVALID_CURSOR, "invalid_cursor")
            )
            return
        limit = params.get("limit")
        if type(limit) is not int or not 1 <= limit <= 256:
            self._router.send_error(
                connection_id, request.id, AppServerError.invalid_params("limit must be an integer in 1..256")
            )
            return
        try:
            result = list_events(
                self._store.kernel.store, sid, limit=limit, after=params.get("afterCursor"), through=params.get("throughCursor")
            )
        except InvalidCursor:
            self._router.send_error(
                connection_id, request.id, AppServerError(AppServerErrorCode.INVALID_CURSOR, "invalid_cursor")
            )
            return
        except (KeyError, Conflict):
            self._router.send_error(connection_id, request.id, AppServerError.thread_not_found())
            return
        if not self._run_adapter.can_read_reasoning(connection_id, sid):
            result = {
                **result,
                "events": [
                    entry
                    for entry in result["events"]
                    if not (
                        isinstance(entry, dict)
                        and isinstance(entry.get("event"), dict)
                        and entry["event"].get("type") == "reasoning_delta"
                    )
                ],
            }
        self._router.send_response(connection_id, request.id, result)

    def _handle_tool_result_read(self, connection_id, request):
        import json

        from vv_agent.session.tool_result_read import ToolResultReadError, read_tool_result
        from vv_agent.session.tool_results import RESPONSE_BYTES

        params = self._params_object(connection_id, request)
        if params is None:
            return
        try:
            if set(params) != {"threadId", "ref", "part", "offset", "limit"}:
                raise ToolResultReadError("invalid_result_ref")
            if not isinstance(params["threadId"], str) or not params["threadId"]:
                raise ToolResultReadError("invalid_result_ref")
            result = read_tool_result(self._run_adapter, self._host, connection_id, params)
            envelope = {"jsonrpc": "2.0", "id": request.id.require_wire(), "result": result}
            if len(json.dumps(envelope, ensure_ascii=False, separators=(",", ":")).encode("utf-8")) > RESPONSE_BYTES:
                raise ToolResultReadError("invalid_range")
        except ToolResultReadError as exc:
            code = AppServerErrorCode.PERMISSION_DENIED if exc.denied else AppServerErrorCode.INVALID_PARAMS
            self._router.send_error(connection_id, request.id, AppServerError(code, exc.reason, {"reason": exc.reason}))
            return
        except KeyError:
            self._router.send_error(connection_id, request.id, AppServerError.thread_not_found())
            return
        self._router.send_response(connection_id, request.id, result)

    def _closed_params(self, connection_id, request, params, allowed):
        if set(params) - allowed:
            self._router.send_error(connection_id, request.id, AppServerError.invalid_params("Unknown parameter"))
            return False
        return True

    @staticmethod
    def _pending_approval_identity(value: object) -> str | None:
        if isinstance(value, str) and bool(value.strip()) and "\x00" not in value and len(value.encode("utf-8")) <= 512:
            return value
        return None

    @staticmethod
    def _approval_decision_payload(payload: dict[str, Any], *, allowed: set[str]) -> dict[str, Any]:
        if set(payload) - allowed:
            raise ValueError("Unknown parameter")
        raw_decision = payload.get("decision")
        if not isinstance(raw_decision, str):
            raise ValueError("decision must be a string")
        try:
            decision = ApprovalDecision.from_wire(raw_decision)
        except ValueError as exc:
            raise ValueError("Invalid approval decision") from exc
        reason = payload.get("reason", "")
        if not isinstance(reason, str):
            raise ValueError("reason must be a string")
        metadata = payload.get("metadata", {})
        if not isinstance(metadata, dict):
            raise ValueError("metadata must be an object")
        return {"action": decision.value, "reason": reason, "metadata": dict(metadata)}

    def _required_identity(self, connection_id, request, params, name):
        value = params.get(name)
        if name in {"inputId", "actionId"}:
            from .protocol.identity import client_id

            try:
                return client_id(value, name)
            except ValueError as exc:
                self._router.send_error(connection_id, request.id, AppServerError.invalid_params(str(exc)))
                return None
        if not isinstance(value, str) or not value.strip() or "\x00" in value or len(value.encode("utf-8")) > 512:
            self._router.send_error(
                connection_id, request.id, AppServerError.invalid_params(f"{name} must be an identity of 1..512 bytes")
            )
            return None
        return value

    def _params_object(
        self,
        connection_id: str,
        request: JsonRpcRequest,
        *,
        allow_missing: bool = False,
    ) -> dict[str, Any] | None:
        if request.params is None and allow_missing:
            return {}
        if not isinstance(request.params, dict):
            self._router.send_error(connection_id, request.id, AppServerError.invalid_params("params must be an object"))
            return None
        return request.params

    def _required_string_param(
        self,
        connection_id: str,
        request: JsonRpcRequest,
        params: dict[str, Any],
        name: str,
    ) -> str | None:
        value = params.get(name)
        if not isinstance(value, str) or not value:
            self._router.send_error(connection_id, request.id, AppServerError.invalid_params(f"Missing {name}"))
            return None
        return value

    def _optional_string_param(
        self,
        connection_id: str,
        request: JsonRpcRequest,
        params: dict[str, Any],
        name: str,
    ) -> str | None | object:
        value = params.get(name)
        if value is not None and not isinstance(value, str):
            self._router.send_error(connection_id, request.id, AppServerError.invalid_params(f"{name} must be a string"))
            return _INVALID_PARAM
        return value

    def _optional_non_negative_int(
        self,
        connection_id: str,
        request: JsonRpcRequest,
        params: dict[str, Any],
        name: str,
    ) -> int | None | object:
        value = params.get(name)
        if value is not None and (isinstance(value, bool) or not isinstance(value, int) or value < 0):
            self._router.send_error(
                connection_id,
                request.id,
                AppServerError.invalid_params(f"{name} must be a non-negative integer"),
            )
            return _INVALID_PARAM
        return value

    def _thread_record_to_dict(self, record: ThreadRecord) -> dict[str, Any]:
        return {
            "threadId": record.thread_id,
            "agentKey": record.agent_key,
            "cwd": record.cwd,
            "createdAt": record.created_at,
            "updatedAt": record.updated_at,
            "archivedAt": record.archived_at,
            "status": record.status,
            "metadata": dict(record.metadata),
        }


_INVALID_PARAM = object()
