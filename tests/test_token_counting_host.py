"""The actual local counter is usable without importing the SDK memory package."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PROBE = r"""
import importlib.abc
import json
import logging
import os
import sys
from pathlib import Path
sys.path.insert(0, str(Path(sys.argv[1]) / 'src'))
leaf = sys.argv[2] == 'leaf'
class ForbiddenSDKImport(BaseException): pass
class CounterHostOnly(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if (fullname == 'vv_agent' or fullname.startswith('vv_agent.')) and not (
            fullname in {'vv_agent', 'vv_agent.kernel', 'vv_agent._token_counting'}
            or fullname.startswith('vv_agent.kernel.')
        ):
            raise ForbiddenSDKImport(fullname)
if leaf:
    sys.meta_path.insert(0, CounterHostOnly())
class ForbiddenHostIO(BaseException): pass
def audit(event, args):
    if event in {'socket.connect', 'socket.getaddrinfo', 'socket.sendto', 'subprocess.Popen'}:
        raise ForbiddenHostIO(event)
    if event == 'open' and isinstance(args[0], (str, bytes)):
        name = Path(os.fsdecode(args[0])).name
        if name == 'local_settings.py' or name.startswith('.env') or name == 'credentials':
            raise ForbiddenHostIO(name)
sys.addaudithook(audit)
if leaf:
    from vv_agent import _token_counting as counting
    drain = counting._drain_counts
    assert 'vv_llm' not in sys.modules and 'tiktoken' not in sys.modules
    assert counting.estimate_text_pressure('') == counting.estimate_message_pressure([]) == 0
else:
    from vv_agent.memory import token_utils as counting
    from vv_agent.memory._counting import _drain_counts as drain
from vv_agent.kernel._token_count import TokenCount
messages = [{'role': 'user', 'content': 'hello'}, {'role': 'assistant', 'content': '世界 facts.'}]
expected = (len(json.dumps(messages,ensure_ascii=False,separators=(',',':')).encode())+2)//3
for model in ('deepseek-chat','qwen4-max','qwen4-35b-a3b','claude','gpt-4o','unknown'):
    assert counting.estimate_message_pressure(messages,model=model)==expected
assert counting.estimate_text_pressure('你好世界') == 4
assert not {'tiktoken','deepseek_tokenizer','qwen_tokenizer'} & sys.modules.keys()
if leaf:
    assert 'vv_llm' not in sys.modules
closed = []
def work():
    try:
        return (yield TokenCount(messages, 'gpt-4o'))
    finally:
        closed.append(True)
assert drain(work(), lambda request: counting.estimate_message_pressure(request.messages, model=request.model)) == expected
assert closed == [True]
print(json.dumps(expected))
"""


def run_probe(mode, cwd):
    result = subprocess.run(
        [sys.executable, "-I", "-B", "-c", PROBE, str(ROOT), mode],
        cwd=cwd,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    return json.loads(result.stdout)


def test_real_host_counter_matches_sdk_without_other_sdk_imports(tmp_path):
    assert run_probe("leaf", tmp_path) == run_probe("sdk", tmp_path)


def test_existing_exports_and_sdk_consumers_share_actual_owner():
    from vv_agent import _token_counting as owner
    from vv_agent.memory import manager, session_memory, token_utils
    from vv_agent.session import compaction, reducer

    assert manager.estimate_message_pressure is compaction.estimate_message_pressure is reducer.estimate_message_pressure
    assert manager.estimate_message_pressure is owner.estimate_message_pressure
    assert token_utils.estimate_text_pressure is session_memory.estimate_text_pressure
    assert not hasattr(owner, "_TOKEN_CACHE")
