# Network gateway

W5 is in development against the Contract 44.2.0 draft. The released SDK is
0.43.0. To try the gateway from the development checkout, run
`uv sync --extra gateway --extra postgres`. The gateway carries App Server
v5 JSON-RPC over WebSocket or HTTP with SSE. Sessions use the existing S1
store and worker lease rules.

## Run a gateway and worker

Use a tenant-scoped PostgreSQL login for gateway session access and a
separate worker login. Both processes use the same installed session database
and tenant IDs. This example uses PostgreSQL's SQL content store. The host
supplies the input signer, the content key provider and the
App Server host configuration. Reconstruct the same agent, tool and provider
bindings on each worker. The input signer and content keys must be available
to both sides as required by their roles. See [PostgreSQL tenant RLS](postgres-rls.md)
and [cloud host integration](host-integration.md).

This example runs one gateway process or one worker for the tenant named in
`VV_WORKER_TENANT`. Run another worker with the same tenant to take over an
expired lease. Install the broker schema once using the broker owner DSN
with `PostgresConnectionRouter(owner_dsn).install_schema()`.

```python
from contextlib import ExitStack, contextmanager
from os import environ
from signal import SIGINT, SIGTERM, signal
from sys import argv
from threading import Event

import uvicorn

from vv_agent.app_server.server import AppServer
from vv_agent.app_server.transport import ChannelTransport
from vv_agent.gateway.asgi import GatewayApp
from vv_agent.gateway.bus import PostgresStreamBus, PostgresWakeBus
from vv_agent.gateway.host import GatewayHostFactory
from vv_agent.gateway.routing import PostgresConnectionRouter
from vv_agent.session.postgres import PostgresStore

from app_host import (
    app_host, authenticator, authorize_output, authorize_rpc,
    authorize_stream, content_keys, gateway_dsn, input_signer,
)


def main(mode):
    with ExitStack() as stack:
        broker = environ["VV_NOTIFICATION_DSN"]
        bus_options = {"namespace": "agent", "trusted_broker": True}
        wake = stack.enter_context(PostgresWakeBus(broker, **bus_options))
        stream = stack.enter_context(PostgresStreamBus(broker, **bus_options))

        def server(store, host, **kwargs):
            return AppServer(
                host=host, transport=ChannelTransport(),
                store=store, content_key_provider=content_keys,
                worker_level=5, wake_bus=wake, **kwargs,
            )

        if mode == "worker":
            root = stack.enter_context(PostgresStore.worker_standalone(environ["VV_WORKER_DSN"]))
            root.configure_input_admission(input_signer)
            worker = server(
                root.for_tenant(environ["VV_WORKER_TENANT"]), app_host,
                stream_bus=stream, authorize_stream=authorize_stream,
            )
            stack.callback(worker.kernel.close)
            stop = Event()
            signal(SIGINT, lambda *_: stop.set())
            signal(SIGTERM, lambda *_: stop.set())
            stop.wait()
            return

        @contextmanager
        def observer(tenant_id, bound_host):
            with PostgresStore.tenant_standalone(gateway_dsn(tenant_id), tenant_id=tenant_id) as store:
                store.configure_input_admission(input_signer)
                yield server(store, bound_host)

        factory = GatewayHostFactory(
            authenticator, observer, host=app_host,
            authorize=authorize_rpc, output_authorizer=authorize_output,
        )
        stack.callback(factory.close)
        gateway = GatewayApp(
            factory, router=PostgresConnectionRouter(environ["VV_ROUTE_DSN"]),
            stream_bus=stream, allowed_origins=("https://app.example",),
        )
        uvicorn.run(gateway, host="127.0.0.1", port=8000)


if __name__ == "__main__":
    main(argv[1])
```

Save the example as `serve.py` and run `uv run python serve.py gateway` and
`uv run python serve.py worker` in separate service processes. The
`app_host` module in the example belongs to the host application.

- `authenticator.authenticate(headers)` verifies the login and returns
  a mapping with `tenant_id`, `subject_id`, `subject_kind` and JSON
  `attributes`, or `None` for rejected credentials. Derive identity and
  tenant grants from trusted host data. The principal mapping feeds signed
  input admission. Keep credentials out of its attributes.
- `authorize_rpc(principal, method, params)` checks access for each
  action and thread. `authorize_output(principal, thread_id, kind, payload)`
  checks each reply, event or delta against the user's current grants and
  content clearance. A client-supplied thread ID never selects a database
  role. `gateway_dsn(tenant_id)` retrieves the configured DSN for the
  authenticated tenant.
- `authorize_stream(key, labels)` is the worker's publication policy.
  Return true only for assistant text that may enter the trusted broker
  under the host policy. Gateway delivery still checks each recipient.

The observer accepts requests, commits inbox inputs, publishes wake hints
after commit and tails authorized records. Its session login gives it
observer behavior. The worker App Server starts the tenant scan when it
receives a wake bus. It reconstructs admitted work, acquires leases and
publishes permitted live deltas. The scan also finds committed work when a
wake is lost.

## Broker and connection routing

Use a dedicated PostgreSQL broker database. `LISTEN/NOTIFY` payloads are
visible to roles connected to that database. A namespace separates traffic
from other deployments and carries no authorization. Restrict database
connections and the network boundary to trusted services. Set
`trusted_broker=True` after establishing that trust boundary. Supply TLS
PostgreSQL DSNs with `sslmode=verify-full` and a trusted root certificate
when connecting over the network.

Use a migration owner for `install_schema()`. Give the notification login
`CONNECT` for the broker database without table grants. Give the
connection-router login `CONNECT`, `USAGE` on `vv_gateway`, and the
following runtime permissions. Revoke database `CONNECT` and `TEMPORARY`
from `PUBLIC`, and keep the broker logins separate from the session
database's role grants.

```sql
GRANT SELECT, INSERT, UPDATE, DELETE
    ON vv_gateway.connections, vv_gateway.tenant_budget TO vv_gateway_route;
GRANT SELECT, INSERT, DELETE ON vv_gateway.mailbox TO vv_gateway_route;
GRANT USAGE ON SEQUENCE vv_gateway.mailbox_seq_seq TO vv_gateway_route;
```

The shared router lets an HTTP POST reach the owner of an SSE connection
through any gateway. It stores short-lived routing and mailbox entries
separately from the S1 ledger. A client establishes a fresh connection after
disconnect and resumes from its last durable cursor. For local development,
the in-process router and buses work within one process. Install the
`gateway-redis` extra to use `RedisWakeBus` and `RedisStreamBus` instead of
the PostgreSQL notification buses. Use a `rediss` URL and scoped Redis Pub/Sub
ACLs. The PostgreSQL router still supplies cross-node HTTP routing.

## Browser transport and credentials

Use TLS at the ASGI server or a trusted reverse proxy that supports WebSocket
upgrades and disables response buffering for SSE. Restrict direct access to
the ASGI socket and bound frame sizes and request ingress at the proxy.
Repeated Cookie fields are joined with `; ` and other list-valued fields with
`, `. Authentication and framing headers that must be singular reject a
duplicate field. `GatewayLimits` sets connection, message, subscription and
delivery budgets.

Set `allowed_origins` to the exact browser origins. The default empty tuple
rejects requests with an Origin header. WebSocket, SSE GET and SSE POST all
check any supplied Origin, then authenticate. Requests without Origin still
require credentials. For cross-origin HTTP, the host supplies CORS preflight
and response headers for the same trusted origins. Send application credentials
over TLS. The browser WebSocket constructor works with same-origin
secure cookies, while the SSE client can supply an Authorization header on
each GET and POST. Avoid credentials in URLs. HTTP `202` acknowledges
delivery to the connection owner. The actual JSON-RPC result arrives on SSE.

## TypeScript reconnect and replay

Build the client from this checkout using Node.js 22 or later. The generator
reads the Contract 44.2.0 schema from the SDK's vendored snapshot.

```sh
uv run python scripts/generate_gateway_client.py
npm --prefix typescript/gateway-client ci
npm --prefix typescript/gateway-client run build
```

The local package is `@vv-agent/gateway-client`. Supply alternate origins
for the same authenticated principal. Restore the full cursor from
application storage in `subscribe(threadId, {afterCursor, apply, onLive})`.
Apply each event and save its cursor together. Deduplicate by `event_id`.
A checkpoint supplies a cursor without an event and can advance to a positive
offset when the server filters content. Persist a checkpoint with the same
atomic progress rule. The cursor includes thread ID, record sequence, event
offset and record digest.

On reconnect the client reauthenticates and restores subscriptions with
bounded backoff. A stale or invalid cursor raises a subscription error.
Use an authorized snapshot to reconcile and explicitly select a new starting
position. Transport loss rejects pending requests. Retrieve the recorded
outcome before retrying a write with its original input or action ID.

Live previews have separate UTF-8 byte offsets and can lose chunks even
when durable replay succeeds. A writer epoch change clears the older
preview. Reconcile to the authorized durable result or a v5 thread
snapshot. See the [TypeScript client example](../typescript/gateway-client/README.md).
