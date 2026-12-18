"""Build and test each supported wheel extra in an isolated, disposable venv."""

import argparse
import gzip
import io
import json
import os
import subprocess
import sys
import tarfile
import tempfile
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXTRAS = (
    "",
    "postgres",
    "s3",
    "postgres,s3",
    "aliyun-kms",
    "postgres,s3,aliyun-kms",
    "gateway",
    "gateway-redis",
    "gateway,postgres,gateway-redis",
    "otel",
)
PROBE = r"""
import base64
import importlib
import importlib.metadata as metadata
import importlib.util
import json
import os
import sys
from contextlib import ExitStack, nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from uuid import uuid4

import vv_agent
from vv_agent import Agent, RunConfig, Runner, ScriptedModelProvider, SQLiteStore
from vv_agent.cli import main as cli_main
from vv_agent.constants import get_default_tool_schemas
from vv_agent.session.content_store import LocalKeyProvider
from vv_agent.session.ledger import aliyun_kms_ledger_signer
from vv_agent.session.surfaces import SessionDriver
from vv_agent.types import LLMResponse

def packages():
    return {d.metadata['Name'].lower().replace('_', '-'): d.version for d in metadata.distributions()}

def resolve(path):
    if path.startswith('list[') and path.endswith(']'):
        return list[resolve(path[5:-1])]
    parts = path.split('.')
    for count in range(len(parts), 0, -1):
        name = '.'.join(parts[:count])
        try:
            value = importlib.import_module(name)
        except ModuleNotFoundError as exc:
            if exc.name != name and not name.startswith(exc.name + '.'):
                raise
            continue
        for attribute in parts[count:]:
            value = getattr(value, attribute)
        return value
    raise AssertionError(path)

extras = sys.argv[2].split(',') if sys.argv[2] else []
fixture = json.loads(Path(sys.argv[1]).read_text())
exports = [resolve(c['python']) for d in fixture['domains'] for c in d['capabilities']]
for name in vv_agent.__all__:
    assert getattr(vv_agent, name) is not None, name
for surface in fixture['surfaces']:
    resolve(surface['python_target'])
    for group in ('members', 'protocol_operations', 'supporting_operations'):
        for member in surface.get(group, []):
            mapping = member['python']
            if mapping['kind'] in ('method', 'function'):
                assert callable(getattr(resolve(mapping.get('target', surface['python_target'])), mapping['name']))
assert get_default_tool_schemas(), 'builtin schemas absent'
installed = packages()
for extra, package in (('postgres', 'psycopg'), ('s3', 'boto3'), ('aliyun-kms', 'alibabacloud-kms20160120')):
    assert (package in installed) == (extra in extras), installed
# vv-llm currently brings the OpenTelemetry API transitively.  The SDK is the
# exporter-side dependency owned by this optional extra and is the matrix
# boundary we can assert without coupling to vv-llm's dependency graph.
assert ('opentelemetry-sdk' in installed) == ('otel' in extras), installed
assert callable(cli_main) and 'alibabacloud_kms20160120' not in sys.modules
assert ('redis' in installed) == ('gateway-redis' in extras)
assert ('uvicorn' in installed) == ('gateway' in extras)
assert 'celery' not in installed and 'celery' not in sys.modules
if 'gateway' in extras:
    from uvicorn.importer import import_from_string
    from websockets.asyncio.client import connect
    from vv_agent.gateway.asgi import GatewayApp
    assert import_from_string('vv_agent.gateway.asgi:GatewayApp') is GatewayApp and callable(connect)
if 'gateway-redis' in extras:
    from redis import Redis
    from vv_agent.gateway.bus import RedisStreamBus, RedisWakeBus
    assert callable(Redis.from_url) and callable(RedisStreamBus) and callable(RedisWakeBus)
if not extras:
    assert not any(p in installed for p in ('psycopg', 'psycopg-binary', 'boto3', 'redis', 'celery', 'opentelemetry-sdk'))
    assert not any(p in sys.modules for p in ('psycopg', 'boto3', 'redis', 'celery'))
if 'otel' in extras:
    from vv_agent import MetricRecorder, OpenTelemetryTraceProcessor
    from opentelemetry import metrics, trace
    assert callable(MetricRecorder) and callable(OpenTelemetryTraceProcessor)
    assert callable(metrics.get_meter) and callable(trace.get_tracer)

def kms_signer(patches):
    key_id, version = 'fixture-key', 'fixture-version'
    if 'aliyun-kms' not in extras:
        assert importlib.util.find_spec('alibabacloud_kms20160120') is None
        try:
            aliyun_kms_ledger_signer(object(), key_id=key_id, key_version_id=version)
        except RuntimeError as error:
            assert 'vv-agent[aliyun-kms]' in str(error)
        else:
            raise AssertionError('signer accepted a missing SDK')
        return None

    from alibabacloud_kms20160120 import models
    from alibabacloud_kms20160120.client import Client
    from alibabacloud_tea_openapi.utils_models import Config
    from cryptography.hazmat.primitives import hashes
    from cryptography.hazmat.primitives.asymmetric import padding, rsa, utils
    from cryptography.hazmat.primitives.serialization import Encoding, PublicFormat

    private = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    ids = {'key_id': key_id, 'key_version_id': version}

    async def get_key(client, request, runtime):
        assert (request.key_id, request.key_version_id) == (key_id, version)
        pem = private.public_key().public_bytes(Encoding.PEM, PublicFormat.SubjectPublicKeyInfo)
        return models.GetPublicKeyResponse(
            status_code=200, body=models.GetPublicKeyResponseBody(**ids, public_key=pem.decode())
        )

    async def sign(client, request, runtime):
        assert (request.key_id, request.key_version_id) == (key_id, version)
        assert request.algorithm == 'RSA_PKCS1_SHA_256'
        signature = private.sign(base64.b64decode(request.digest), padding.PKCS1v15(), utils.Prehashed(hashes.SHA256()))
        return models.AsymmetricSignResponse(
            status_code=200, body=models.AsymmetricSignResponseBody(**ids, value=base64.b64encode(signature).decode())
        )

    patches.enter_context(patch.object(Client, 'get_public_key_with_options_async', get_key))
    patches.enter_context(patch.object(Client, 'asymmetric_sign_with_options_async', sign))
    return aliyun_kms_ledger_signer(Config(region_id='cn-hangzhou'), **ids)

def turn(workspace, store=None, signer=None):
    marker = f"install-matrix-{uuid4().hex}"
    key_provider = None
    if store is not None:
        store.configure_input_admission(signer, allow_unsigned=signer is None)
        key_provider = LocalKeyProvider(
            b"i" * 32,
            state_path=workspace / f"key-state-{uuid4().hex}.sqlite3",
        )
    config = RunConfig(model_provider=ScriptedModelProvider.new('test', 'm', [LLMResponse(marker)]),
                       workspace=workspace, session_memory_enabled=False)
    driver = SessionDriver(store=store, content_key_provider=key_provider) if store is not None else None
    # Runner fixes SQLite memory internally; only replace its store-constructor binding.
    # The real Runner, handle, driver, model and SQL operations all run unchanged.
    try:
        with patch('vv_agent.session.surfaces.SessionDriver', return_value=driver) if driver else nullcontext():
            result = Runner.run_sync(Agent('install', 'Finish.', model='m'), marker, run_config=config)
        assert result.final_output == marker and result.status.value == 'completed'
        if store is not None:
            if signer is not None:
                [(session_id,)] = store._rows('SELECT session_id FROM sk_session')
                head_seq, _ = store.verify_ledger(session_id)
                assert head_seq > 1
            ciphertext = [bytes(row[0]) for row in store._rows(
                'SELECT ciphertext FROM sk_content WHERE tenant_id=%s AND ciphertext IS NOT NULL',
                (store.tenant_id,),
            )]
            assert ciphertext, 'durable turn wrote no encrypted content'
            assert all(marker.encode() not in value for value in ciphertext), 'durable content contains plaintext'
            for table in ('sk_record', 'sk_inbox', 'sk_commit'):
                bodies = [bytes(row[0]) for row in store._rows(
                    f'SELECT body FROM {table} WHERE tenant_id=%s',
                    (store.tenant_id,),
                )]
                assert all(marker.encode() not in value for value in bodies), f'{table} contains plaintext content'
    finally:
        if driver:
            driver.close()
        if key_provider:
            key_provider.close()

with ExitStack() as patches, TemporaryDirectory(prefix='vvsk-install-turn-') as directory:
    ledger_signer = kms_signer(patches)
    workspace = Path(directory)
    turn(workspace)
    with SQLiteStore.standalone(str(workspace / 'session.sqlite')) as store:
        store.install_schema()
        turn(workspace, store, ledger_signer)
    pg = 'not applicable'
    if 'postgres' in extras:
        dsn = os.environ.get('VV_AGENT_TEST_POSTGRES_DSN')
        pg = 'skipped: VV_AGENT_TEST_POSTGRES_DSN is not configured'
        if dsn:
            import psycopg
            from psycopg import sql
            from psycopg.conninfo import make_conninfo
            from vv_agent import PostgresStore
            name = 'vvsk_test_install_' + uuid4().hex
            with psycopg.connect(dsn, autocommit=True) as admin:
                admin.execute(sql.SQL('CREATE DATABASE {}').format(sql.Identifier(name)))
                try:
                    with PostgresStore.standalone(make_conninfo(dsn, dbname=name)) as store:
                        store.install_schema()
                        turn(workspace, store, ledger_signer)
                    pg = 'passed'
                finally:
                    admin.execute(sql.SQL('DROP DATABASE {}').format(sql.Identifier(name)))
print(json.dumps({'extra': sys.argv[2] or 'base', 'version': metadata.version('vv-agent'),
                  'api_capabilities': len(exports), 'sqlite_memory': 'passed', 'sqlite_file': 'passed',
                  'postgres': pg, 'aliyun_kms': 'signed' if ledger_signer else 'SDK absent',
                  'packages': installed}, sort_keys=True))
"""


def command(args, *, cwd, env):
    result = subprocess.run(args, cwd=cwd, env=env, text=True, capture_output=True)
    if result.returncode:
        raise RuntimeError(f"{args[0]} failed ({result.returncode}):\n{result.stdout}\n{result.stderr}")
    return result.stdout


def check_artifacts(sdist, wheel):
    with gzip.open(sdist, "rb") as compressed:
        tar_bytes = compressed.read()
    with tarfile.open(fileobj=io.BytesIO(tar_bytes), mode="r:") as archive:
        members = archive.getnames()
        forbidden = {"tests", "fixtures", "tmp", ".venv", "__pycache__", ".pytest_cache", ".git", "local_settings.py"}
        assert not [name for name in members if forbidden.intersection(Path(name).parts)], "sdist contains development junk"
        # PyPI accepts POSIX pax archives and will reject GNU headers in new
        # source distributions. Inspect every member header because
        # tarfile.PAX_FORMAT describes the writer default, not the bytes read.
        headers = {tar_bytes[member.offset + 257 : member.offset + 265] for member in archive.getmembers()}
        assert headers == {b"ustar\x0000"}, f"sdist is not pax format: {sorted(headers)!r}"
    with zipfile.ZipFile(wheel) as archive:
        files = [p for p in (ROOT / "src/vv_agent").rglob("*") if p.is_file() and "__pycache__" not in p.parts]
        for path in files:
            name = path.relative_to(ROOT / "src").as_posix()
            assert archive.read(name) == path.read_bytes(), f"wheel missing or changed package data: {name}"
    return {"sdist_members": len(members), "wheel_package_files": len(files), "package_data": "passed"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build-constraints", type=Path, help="use a hash-pinned build environment")
    args = parser.parse_args()
    env = {k: v for k, v in os.environ.items() if k not in {"PYTHONPATH", "VIRTUAL_ENV"}}
    env["PYTHONNOUSERSITE"] = "1"
    with tempfile.TemporaryDirectory(prefix="vv-agent-install-matrix-") as directory:
        temp = Path(directory)
        build = ["uv", "build", "--out-dir", str(temp / "dist")]
        if args.build_constraints is not None:
            # The bundled uv backend can otherwise bypass build constraints.
            build.extend(["--force-pep517", "--require-hashes", "--build-constraints", str(args.build_constraints.resolve())])
        command(build, cwd=ROOT, env=env)
        wheel = next((temp / "dist").glob("*.whl"))
        artifacts = check_artifacts(next((temp / "dist").glob("*.tar.gz")), wheel)
        probe = temp / "probe.py"
        probe.write_text(PROBE)
        results = []
        for index, extra in enumerate(EXTRAS):
            venv = temp / f"venv-{index}"
            command(["uv", "venv", "--python", sys.executable, str(venv)], cwd=temp, env=env)
            python = venv / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
            requirement = str(wheel) + (f"[{extra}]" if extra else "")
            command(["uv", "pip", "install", "--python", str(python), requirement], cwd=temp, env=env)
            args = [str(python), str(probe), str(ROOT / "tests/fixtures/parity/public_api.json"), extra]
            result = json.loads(command(args, cwd=temp, env=env))
            before = result.pop("packages")
            for retired in ("redis", "celery"):
                command(["uv", "pip", "install", "--python", str(python), f"{wheel}[{retired}]"], cwd=temp, env=env)
                after = json.loads(
                    command(
                        [
                            str(python),
                            "-c",
                            "import importlib.metadata as m,json; print(json.dumps({"
                            "d.metadata['Name'].lower().replace('_','-'):d.version for d in m.distributions()}))",
                        ],
                        cwd=temp,
                        env=env,
                    )
                )
                assert before == after, f"removed extra {retired} installed additional packages"
            result["removed_extras"] = "both install no additional packages"
            results.append(result)
            print(json.dumps(result, sort_keys=True), flush=True)
        print(json.dumps({"artifacts": artifacts, "matrix": results}, sort_keys=True))


if __name__ == "__main__":
    main()
