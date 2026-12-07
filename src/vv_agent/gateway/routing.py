"""Route short-lived SSE connections through an isolated, trusted PostgreSQL broker."""

from __future__ import annotations

from collections import deque
from collections.abc import Mapping
from dataclasses import dataclass, field
from threading import Lock
from time import monotonic
from typing import Any, Protocol

from vv_agent.kernel._canonical_json import canonical_json_sha256

from .limits import GatewayLimits


@dataclass(frozen=True, slots=True)
class ConnectionIdentity:
    tenant_id: str
    subject_kind: str
    subject_id: str
    fingerprint: str

    @classmethod
    def from_principal(cls, principal: Mapping[str, Any]) -> ConnectionIdentity:
        return cls(
            principal["tenant_id"], principal["subject_kind"], principal["subject_id"], canonical_json_sha256(dict(principal))
        )


@dataclass(frozen=True, slots=True)
class RoutedFrame:
    connection_id: str
    fingerprint: str
    body: bytes


class ConnectionRouter(Protocol):
    def register(
        self,
        connection_id: str,
        owner: str,
        identity: ConnectionIdentity,
        *,
        sse: bool,
        limits: GatewayLimits,
    ) -> bool: ...

    def admit(self, connection_id: str, identity: ConnectionIdentity, body: bytes, limits: GatewayLimits) -> int: ...

    def charge(self, tenant_id: str, limits: GatewayLimits) -> bool: ...

    def poll(self, owner: str, connections: Mapping[str, int]) -> tuple[set[str], list[RoutedFrame]]: ...

    def remove(self, connection_id: str, owner: str) -> None: ...


@dataclass
class _LocalRoute:
    owner: str
    identity: ConnectionIdentity
    sse: bool
    expires: float
    frames: deque[bytes] = field(default_factory=deque)


class InProcessConnectionRouter:
    def __init__(self) -> None:
        self._lock = Lock()
        self._routes: dict[str, _LocalRoute] = {}
        self._rate: dict[str, tuple[int, int]] = {}

    def _prune(self, now: float) -> None:
        expired = [key for key, route in self._routes.items() if route.expires <= now]
        for key in expired:
            del self._routes[key]
        self._rate = {key: entry for key, entry in self._rate.items() if entry[0] == int(now)}

    def register(
        self,
        connection_id: str,
        owner: str,
        identity: ConnectionIdentity,
        *,
        sse: bool,
        limits: GatewayLimits,
    ) -> bool:
        with self._lock:
            now = monotonic()
            self._prune(now)
            if sum(r.identity.tenant_id == identity.tenant_id for r in self._routes.values()) >= limits.connections:
                return False
            self._routes[connection_id] = _LocalRoute(owner, identity, sse, now + 15)
            return True

    def _charge(self, tenant_id: str, limits: GatewayLimits, now: float) -> bool:
        window = int(now)
        before, count = self._rate.get(tenant_id, (window, 0))
        count = count if before == window else 0
        if count >= limits.messages_per_second:
            return False
        self._rate[tenant_id] = window, count + 1
        return True

    def charge(self, tenant_id: str, limits: GatewayLimits) -> bool:
        with self._lock:
            now = monotonic()
            self._prune(now)
            return self._charge(tenant_id, limits, now)

    def admit(self, connection_id: str, identity: ConnectionIdentity, body: bytes, limits: GatewayLimits) -> int:
        with self._lock:
            now = monotonic()
            route = self._routes.get(connection_id)
            if route is None or route.identity != identity or route.expires <= now or not route.sse:
                return 404
            if not self._charge(identity.tenant_id, limits, now) or len(route.frames) >= limits.pending_frames:
                return 429
            route.frames.append(body)
            return 202

    def poll(self, owner: str, connections: Mapping[str, int]) -> tuple[set[str], list[RoutedFrame]]:
        live, frames = set(), []
        with self._lock:
            now = monotonic()
            self._prune(now)
            for connection_id, capacity in connections.items():
                route = self._routes.get(connection_id)
                if route is None or route.owner != owner:
                    continue
                live.add(connection_id)
                route.expires = now + 15
                for _ in range(min(capacity, len(route.frames))):
                    frames.append(RoutedFrame(connection_id, route.identity.fingerprint, route.frames.popleft()))
        return live, frames

    def remove(self, connection_id: str, owner: str) -> None:
        with self._lock:
            route = self._routes.get(connection_id)
            if route is not None and route.owner == owner:
                del self._routes[connection_id]


class PostgresConnectionRouter:
    """Use a dedicated broker database with access restricted to trusted gateway nodes."""

    def __init__(self, dsn: str) -> None:
        self._dsn = dsn

    def _connect(self):
        import psycopg

        return psycopg.connect(self._dsn, connect_timeout=2, options="-c statement_timeout=1500 -c lock_timeout=1000")

    def install_schema(self) -> None:
        with self._connect() as db:
            db.execute("""
                CREATE SCHEMA IF NOT EXISTS vv_gateway;
                REVOKE ALL ON SCHEMA vv_gateway FROM PUBLIC;
                CREATE TABLE IF NOT EXISTS vv_gateway.tenant_budget (
                    tenant text PRIMARY KEY, window_second bigint NOT NULL DEFAULT 0, used integer NOT NULL DEFAULT 0,
                    last_activity timestamptz NOT NULL DEFAULT clock_timestamp()
                );
                CREATE TABLE IF NOT EXISTS vv_gateway.connections (
                    id text PRIMARY KEY, owner text NOT NULL, tenant text NOT NULL, fingerprint text NOT NULL,
                    sse boolean NOT NULL, expires timestamptz NOT NULL
                );
                CREATE INDEX IF NOT EXISTS vv_gateway_connections_tenant ON vv_gateway.connections(tenant);
                CREATE INDEX IF NOT EXISTS vv_gateway_connections_expiry ON vv_gateway.connections(expires);
                CREATE TABLE IF NOT EXISTS vv_gateway.mailbox (
                    seq bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
                    connection text NOT NULL REFERENCES vv_gateway.connections(id) ON DELETE CASCADE,
                    frame bytea NOT NULL
                );
                CREATE INDEX IF NOT EXISTS vv_gateway_mailbox_connection ON vv_gateway.mailbox(connection, seq);
                """)

    @staticmethod
    def _tenant(db, tenant_id: str) -> None:
        db.execute(
            """
            INSERT INTO vv_gateway.tenant_budget(tenant) VALUES (%s)
            ON CONFLICT (tenant) DO UPDATE SET last_activity=clock_timestamp()
            """,
            (tenant_id,),
        )

    @staticmethod
    def _charge(db, tenant_id: str, limits: GatewayLimits) -> bool:
        return (
            db.execute(
                """
            WITH current_window AS (SELECT floor(extract(epoch FROM clock_timestamp()))::bigint AS second)
            UPDATE vv_gateway.tenant_budget b
            SET used=CASE WHEN window_second=current_window.second THEN used+1 ELSE 1 END,
                window_second=current_window.second
            FROM current_window WHERE tenant=%s AND (window_second<>current_window.second OR used<%s) RETURNING 1
            """,
                (tenant_id, limits.messages_per_second),
            ).fetchone()
            is not None
        )

    def register(
        self,
        connection_id: str,
        owner: str,
        identity: ConnectionIdentity,
        *,
        sse: bool,
        limits: GatewayLimits,
    ) -> bool:
        with self._connect() as db:
            self._tenant(db, identity.tenant_id)
            row = db.execute(
                """
                INSERT INTO vv_gateway.connections(id,owner,tenant,fingerprint,sse,expires)
                SELECT %s,%s,%s,%s,%s,clock_timestamp()+interval '15 seconds'
                WHERE (SELECT count(*) FROM vv_gateway.connections WHERE tenant=%s AND expires>clock_timestamp())<%s
                RETURNING 1
                """,
                (connection_id, owner, identity.tenant_id, identity.fingerprint, sse, identity.tenant_id, limits.connections),
            )
            return row.fetchone() is not None

    def charge(self, tenant_id: str, limits: GatewayLimits) -> bool:
        with self._connect() as db:
            self._tenant(db, tenant_id)
            return self._charge(db, tenant_id, limits)

    def admit(self, connection_id: str, identity: ConnectionIdentity, body: bytes, limits: GatewayLimits) -> int:
        with self._connect() as db:
            self._tenant(db, identity.tenant_id)
            route = db.execute(
                """
                SELECT 1 FROM vv_gateway.connections
                WHERE id=%s AND tenant=%s AND fingerprint=%s AND sse AND expires>clock_timestamp()
                FOR UPDATE
                """,
                (connection_id, identity.tenant_id, identity.fingerprint),
            ).fetchone()
            if route is None:
                return 404
            if not self._charge(db, identity.tenant_id, limits):
                return 429
            row = db.execute(
                """
                INSERT INTO vv_gateway.mailbox(connection,frame)
                SELECT %s,%s
                WHERE (SELECT count(*) FROM vv_gateway.mailbox WHERE connection=%s)<%s
                  AND EXISTS (SELECT 1 FROM vv_gateway.connections WHERE id=%s AND expires>clock_timestamp())
                RETURNING 1
                """,
                (connection_id, body, connection_id, limits.pending_frames, connection_id),
            ).fetchone()
            return 202 if row is not None else 429

    def poll(self, owner: str, connections: Mapping[str, int]) -> tuple[set[str], list[RoutedFrame]]:
        with self._connect() as db:
            live = db.execute(
                """
                UPDATE vv_gateway.connections SET expires=clock_timestamp()+interval '15 seconds'
                WHERE owner=%s AND id=ANY(%s) AND expires>clock_timestamp() RETURNING id,fingerprint
                """,
                (owner, list(connections)),
            ).fetchall()
            rows = db.execute(
                """
                WITH requested AS (SELECT * FROM unnest(%s::text[], %s::integer[]) AS r(id,capacity)),
                taken AS (
                    SELECT r.id, m.seq FROM requested r JOIN LATERAL (
                        SELECT seq FROM vv_gateway.mailbox WHERE connection=r.id ORDER BY seq LIMIT r.capacity
                    ) m ON true
                )
                DELETE FROM vv_gateway.mailbox m USING taken t
                WHERE m.connection=t.id AND m.seq=t.seq
                RETURNING m.connection,m.seq,m.frame
                """,
                ([key for key, _ in live], [connections[key] for key, _ in live]),
            ).fetchall()
            db.execute("""
                DELETE FROM vv_gateway.connections WHERE id IN (
                    SELECT id FROM vv_gateway.connections WHERE expires<=clock_timestamp()
                    ORDER BY expires LIMIT 100 FOR UPDATE SKIP LOCKED
                )
                """)
            db.execute("""
                DELETE FROM vv_gateway.tenant_budget WHERE tenant IN (
                    SELECT tenant FROM vv_gateway.tenant_budget
                    WHERE last_activity<clock_timestamp()-interval '1 minute'
                    ORDER BY last_activity LIMIT 100 FOR UPDATE SKIP LOCKED
                )
                """)
        fingerprints = dict(live)
        frames = [RoutedFrame(key, fingerprints[key], body) for key, _, body in sorted(rows, key=lambda row: row[1])]
        return set(fingerprints), frames

    def remove(self, connection_id: str, owner: str) -> None:
        with self._connect() as db:
            db.execute("DELETE FROM vv_gateway.connections WHERE id=%s AND owner=%s", (connection_id, owner))
