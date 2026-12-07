# vv-agent gateway client

The browser and Node.js client uses App Server v5 JSON-RPC over WebSocket or
HTTP and SSE. Supply the HTTPS origins of gateways for the same tenant and
identity. A reconnect rotates through the origins and initializes a fresh
connection.

```ts
import {GatewayClient} from "@vv-agent/gateway-client";

const client = new GatewayClient({
  origins: ["https://gateway-a.example", "https://gateway-b.example"],
  transport: {
    kind: "sse",
    headers: async (_url, signal) => ({
      Authorization: `Bearer ${await getAccessToken(signal)}`,
    }),
  },
  initialize: {clientInfo: {name: "workspace"}},
  onError: (error) => console.error(error),
});

client.subscribe(threadId, {
  afterCursor: await loadCursor(threadId),
  apply: ({cursor, event}) => saveProgress(threadId, cursor, event),
  onLive: updateAssistantPreview,
});
client.start();
```

`apply` runs in delivery order. Apply the event, deduplicate by `event_id`, and
save the cursor in the same application transaction. A checkpoint has a cursor
and no event. Resolve the callback once progress has committed. Make callbacks
idempotent so application recovery can resume an interrupted write. Schedule
RPC work outside `apply` so incoming responses can continue while it runs.
`onCaughtUp` fires when the applied cursor reaches the subscription's fixed
replay boundary. Call `unsubscribe(threadId)` to release a subscription.

Wait for `onConnected` before calling `client.request({method, params})`.
Transport loss rejects in-flight RPCs. A caller deciding to retry a write
must keep its original stable input or action ID and reconcile the recorded
result. `onRpc` exposes server requests and a reply function bound to their
connection. `close()` releases the connection and stops automatic reconnects.

Use `transport: {kind: "websocket"}` with same-origin browser cookie
authentication. For a non-browser host with authenticated WebSocket
construction, supply a fresh socket from `transport.open(url, signal)`.
SSE resolves `headers` again for every stream open and message POST. A 401 or
403 stops the current client. Use a new client after regaining access and
pass the stored cursor. Loopback HTTP is supported for local development.

Render preview updates as disposable. A new writer epoch clears older
previews, and a gap marks a preview incomplete. Model completion can
supply authorized retained text from the same record. Otherwise display
`run_completed.final_output` or read the authorized v5 thread snapshot.

## Build

From the Python repository root, generate types and validation inputs from
the pinned Contract, then build with Node.js 22 or newer.

```sh
uv run python scripts/generate_gateway_client.py
npm --prefix typescript/gateway-client ci
npm --prefix typescript/gateway-client run build
npm --prefix typescript/gateway-client test
```

During a Contract draft pass `--schema ../vv-agent-contract/fixtures/gateway_w5.schema.json`
to the generator. Add `--check` to check generated files for drift.
The build emits an ESM package with generated declarations and static frame
validators. The published runtime has no package dependencies.
