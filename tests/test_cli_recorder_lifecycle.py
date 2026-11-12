import itertools
import json
import re
from collections.abc import Callable, Collection, Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, overload

import pytest
from inspect_ai._util.content import ContentText
from inspect_ai.event import CompactionEvent, SpanBeginEvent, SpanEndEvent
from inspect_ai.event._model import ModelEvent
from inspect_ai.log import Transcript
from inspect_ai.log._transcript import init_transcript, transcript
from inspect_ai.model import (
    ChatMessage,
    ChatMessageAssistant,
    ChatMessageTool,
    ChatMessageUser,
    GenerateConfig,
    ModelOutput,
)
from inspect_ai.tool import ToolCall
from inspect_ai.util import (
    ExecResult,
    SandboxEnvironment,
    SandboxEnvironmentConfigType,
    span,
)
from inspect_swe._claude_code._events import live_consumer
from inspect_swe._claude_code._events.live_consumer import LiveConsumer
from inspect_swe._codex_cli._events.consumer import CodexConsumer
from inspect_swe._codex_cli._events.detection import COMPACTION_MARKER
from inspect_swe._util.inspect_compat import BRIDGE_REQUEST_HEADERS
from pydantic import JsonValue


@pytest.fixture(autouse=True)
def _isolated_transcript() -> Iterator[None]:
    init_transcript(Transcript())
    yield
    init_transcript(Transcript())


def _model_event(
    input_messages: list[ChatMessage],
    output: ModelOutput | None = None,
    *,
    model: str = "mock/model",
    metadata: dict[str, object] | None = None,
) -> ModelEvent:
    return ModelEvent(
        model=model,
        input=input_messages,
        tools=[],
        tool_choice="none",
        config=GenerateConfig(),
        output=output or ModelOutput.from_content(model, "done"),
        metadata=metadata,
    )


def _span_events(event_type: type[SpanBeginEvent] | type[SpanEndEvent]) -> list[str]:
    return [
        event.id
        for event in transcript().events
        if isinstance(event, (SpanBeginEvent, SpanEndEvent))
        and isinstance(event, event_type)
    ]


def test_claude_binds_overlapping_child_call_from_native_response_and_agent_ids() -> (
    None
):
    consumer = LiveConsumer()
    spawn = _model_event(
        [],
        ModelOutput.from_message(
            ChatMessageAssistant(
                content="",
                tool_calls=[
                    ToolCall(
                        id="task-1",
                        function="Agent",
                        arguments={"prompt": "Inspect and report."},
                    ),
                    ToolCall(
                        id="task-2",
                        function="Agent",
                        arguments={"prompt": "Inspect and report."},
                    ),
                ],
            )
        ),
    )

    consumer.on_pending(spawn)
    consumer.on_complete(spawn)
    assert _span_events(SpanBeginEvent) == ["agent-task-1", "agent-task-2"]

    first_child = _model_event(
        [],
        ModelOutput.from_message(
            ChatMessageAssistant(
                id="response-child-1",
                content="first result",
                tool_calls=[
                    ToolCall(
                        id="child-bash-1",
                        function="Bash",
                        arguments={"command": "printf child"},
                    )
                ],
            )
        ),
    )
    # The first child starts with the parent's model, then switches models
    # before it completes. The second sibling starts from the alternate
    # model too, so no model field can identify either relationship.
    first_child_followup = _model_event(
        [],
        ModelOutput.from_message(
            ChatMessageAssistant(id="response-child-1-followup", content="revised")
        ),
        model="mock/alternate",
    )
    second_child = _model_event(
        [],
        ModelOutput.from_message(
            ChatMessageAssistant(id="response-child-2", content="second result")
        ),
        model="mock/alternate",
    )
    for child in (first_child, first_child_followup, second_child):
        consumer.on_pending(child)
        consumer.on_complete(child)

    # Native responses may persist in either order. Their response IDs, not
    # their prompt or model names, select the child spans.
    consumer.process_jsonl_line(
        {
            "uuid": "native-second-response",
            "type": "assistant",
            "agentId": "native-agent-2",
            "message": {"id": "response-child-2"},
        }
    )
    consumer.process_jsonl_line(
        {
            "uuid": "native-first-followup",
            "type": "assistant",
            "agentId": "native-agent-1",
            "message": {"id": "response-child-1-followup"},
        }
    )
    consumer.process_jsonl_line(
        {
            "uuid": "native-first-response",
            "type": "assistant",
            "agentId": "native-agent-1",
            "message": {"id": "response-child-1"},
        }
    )
    consumer.process_jsonl_line(
        {
            "uuid": "native-first-result",
            "type": "user",
            "toolUseResult": {"agentId": "native-agent-1"},
            "message": {"content": [{"type": "tool_result", "tool_use_id": "task-1"}]},
        }
    )
    consumer.process_jsonl_line(
        {
            "uuid": "native-second-result",
            "type": "user",
            "toolUseResult": {"agentId": "native-agent-2"},
            "message": {"content": [{"type": "tool_result", "tool_use_id": "task-2"}]},
        }
    )

    assert first_child.span_id == "agent-task-1"
    assert first_child_followup.span_id == "agent-task-1"
    assert second_child.span_id == "agent-task-2"
    assert (first_child.model, first_child_followup.model, second_child.model) == (
        "mock/model",
        "mock/alternate",
        "mock/alternate",
    )
    assert _span_events(SpanEndEvent) == ["agent-task-1", "agent-task-2"]


def test_claude_subagent_sidecar_replaying_its_spawn_turn_keeps_root_ownership() -> (
    None
):
    """A subagent sidecar opens by replaying the turn that spawned it.

    Row shape captured from a real session (agent-c#19396): Claude writes one
    assistant message as several records sharing `message.id`, one per content
    block, and `<session>/subagents/agent-*.jsonl` opens with `fork-context-ref`
    followed by a replay of the spawning `tool_use` record -- the parent's
    `message.id`, the child's `agentId`, and a `uuid` of its own. The replay is
    context, so the root keeps the response and the child never waits on it.
    """
    consumer = LiveConsumer()
    spawn = _model_event(
        [],
        ModelOutput.from_message(
            ChatMessageAssistant(
                id="spawn-response",
                content="",
                tool_calls=[
                    ToolCall(
                        id="task-child",
                        function="Agent",
                        arguments={
                            "description": "audit the store",
                            "subagent_type": "fork",
                        },
                    )
                ],
            )
        ),
    )
    consumer.on_pending(spawn)
    consumer.on_complete(spawn)

    # `refresh()` reads `/subagents/agent-*.jsonl` BEFORE the root session, so
    # the sidecar reaches the consumer first. Feeding the parent first hides
    # this bug entirely, which is how the first fix for it looked correct.
    consumer.process_jsonl_line({"type": "fork-context-ref", "agentId": "child-agent"})
    consumer.process_jsonl_line(
        {
            "uuid": "sidecar-spawn-replay",
            "type": "assistant",
            "agentId": "child-agent",
            "isSidechain": True,
            "message": {
                "id": "spawn-response",
                "content": [
                    {
                        "type": "tool_use",
                        "id": "task-child",
                        "name": "Agent",
                        "input": {"subagent_type": "fork"},
                    }
                ],
            },
        }
    )

    # The root session then writes that one message as several records, one
    # per content block; the sidecar replayed only the tool_use one.
    consumer.process_jsonl_line(
        {
            "uuid": "parent-thinking",
            "type": "assistant",
            "isSidechain": False,
            "message": {"id": "spawn-response", "content": [{"type": "thinking"}]},
        }
    )
    consumer.process_jsonl_line(
        {
            "uuid": "parent-tool-use",
            "type": "assistant",
            "isSidechain": False,
            "message": {
                "id": "spawn-response",
                "content": [
                    {
                        "type": "tool_use",
                        "id": "task-child",
                        "name": "Agent",
                        "input": {"subagent_type": "fork"},
                    }
                ],
            },
        }
    )

    child = _model_event(
        [],
        ModelOutput.from_message(
            ChatMessageAssistant(id="child-response", content="audited")
        ),
    )
    consumer.on_pending(child)
    consumer.on_complete(child)
    consumer.process_jsonl_line(
        {
            "uuid": "sidecar-child-response",
            "type": "assistant",
            "agentId": "child-agent",
            "isSidechain": True,
            "message": {"id": "child-response"},
        }
    )
    consumer.process_jsonl_line(
        {
            "uuid": "child-result",
            "type": "user",
            "toolUseResult": {"agentId": "child-agent"},
            "message": {
                "content": [{"type": "tool_result", "tool_use_id": "task-child"}]
            },
        }
    )

    # `refresh()` settles held fork records once the whole drain is read.
    consumer._resolve_fork_context_holds()

    assert child.span_id == "agent-task-child"
    # The spawning turn is the root's work, and the child must not wait on a
    # response it never produced: re-owning it leaves this span open forever.
    assert spawn.span_id is None
    assert consumer._response_agents["spawn-response"] is None
    assert _span_events(SpanEndEvent) == ["agent-task-child"]


def test_claude_fork_first_turn_is_kept_when_no_root_record_claims_it() -> None:
    """A fork whose first sidecar record is its OWN turn keeps it.

    The replay and a genuine first turn are the same shape at the moment they
    arrive -- both sidechain, both carrying the fork's agent ID -- so the
    record is held and settled by what the rest of the drain does. Nothing
    else claims this response, so the child produced it.
    """
    consumer = LiveConsumer()
    spawn = _model_event(
        [],
        ModelOutput.from_message(
            ChatMessageAssistant(
                id="spawn-response",
                content="",
                tool_calls=[
                    ToolCall(
                        id="task-child",
                        function="Agent",
                        arguments={"subagent_type": "fork"},
                    )
                ],
            )
        ),
    )
    consumer.on_pending(spawn)
    consumer.on_complete(spawn)

    consumer.process_jsonl_line({"type": "fork-context-ref", "agentId": "child-agent"})
    consumer.process_jsonl_line(
        {
            "uuid": "sidecar-first-turn",
            "type": "assistant",
            "agentId": "child-agent",
            "isSidechain": True,
            "message": {"id": "child-own-response"},
        }
    )
    consumer.process_jsonl_line(
        {
            "uuid": "child-result",
            "type": "user",
            "toolUseResult": {"agentId": "child-agent"},
            "message": {
                "content": [{"type": "tool_result", "tool_use_id": "task-child"}]
            },
        }
    )
    consumer._resolve_fork_context_holds()

    # Unskipped: no root record ever claimed it, so it is the child's.
    assert consumer._response_agents["child-own-response"] == "child-agent"


def test_claude_held_fork_record_still_raises_on_a_genuine_double_claim() -> None:
    """Holding a record must not swallow the conflict the guard exists for.

    Two forks claim one response ID and no root record ever arrives, so
    nothing confirms the held record as a replay. Settling it has to put it
    back through ownership, where the second claimant raises -- discarding it
    because *someone* holds the ID would lose exactly the corruption this
    guard was written to catch.
    """
    consumer = LiveConsumer()
    consumer.process_jsonl_line({"type": "fork-context-ref", "agentId": "agent-a"})
    consumer.process_jsonl_line(
        {
            "uuid": "agent-a-first",
            "type": "assistant",
            "agentId": "agent-a",
            "isSidechain": True,
            "message": {"id": "shared-response", "content": [{"type": "text"}]},
        }
    )
    consumer.process_jsonl_line(
        {
            "uuid": "agent-b-claim",
            "type": "assistant",
            "agentId": "agent-b",
            "isSidechain": True,
            "message": {"id": "shared-response", "content": [{"type": "tool_use"}]},
        }
    )

    with pytest.raises(RuntimeError, match="changed agent ownership"):
        consumer._resolve_fork_context_holds()


def test_claude_non_sidechain_record_after_fork_context_is_never_held() -> None:
    """The window is for sidecar records only.

    A root record that happens to follow a `fork-context-ref` carrying the
    same agent ID is not a replay and must register immediately -- dropping
    the `isSidechain` conjunct has to fail here.
    """
    consumer = LiveConsumer()
    consumer.process_jsonl_line({"type": "fork-context-ref", "agentId": "child-agent"})
    consumer.process_jsonl_line(
        {
            "uuid": "root-record",
            "type": "assistant",
            "agentId": "child-agent",
            "isSidechain": False,
            "message": {"id": "root-response"},
        }
    )

    assert consumer._response_agents["root-response"] == "child-agent"
    assert not consumer._held_fork_records


def test_claude_raises_when_two_native_agents_claim_one_response() -> None:
    """A genuine double claim is still a contract violation.

    The sidecar exemption above is narrow on purpose: it applies only to a
    sidechain record replaying a response the ROOT holds. Two agents naming
    themselves owner of one `message.id` is the corruption the guard exists to
    catch, and must not be swallowed with the replays.
    """
    consumer = LiveConsumer()
    consumer.process_jsonl_line(
        {
            "uuid": "first-claim",
            "type": "assistant",
            "agentId": "agent-one",
            "message": {"id": "shared-response", "content": [{"type": "text"}]},
        }
    )
    with pytest.raises(RuntimeError, match="changed agent ownership"):
        consumer.process_jsonl_line(
            {
                "uuid": "second-claim",
                "type": "assistant",
                "agentId": "agent-two",
                "message": {
                    "id": "shared-response",
                    "content": [{"type": "tool_use"}],
                },
            }
        )

    # Nor does the sidechain flag excuse a claim against another agent: the
    # exemption requires the response to be the root's, not another child's.
    sidechain = LiveConsumer()
    sidechain.process_jsonl_line(
        {
            "uuid": "owning-claim",
            "type": "assistant",
            "agentId": "agent-one",
            "message": {"id": "shared-response"},
        }
    )
    with pytest.raises(RuntimeError, match="changed agent ownership"):
        sidechain.process_jsonl_line(
            {
                "uuid": "sidechain-claim",
                "type": "assistant",
                "agentId": "agent-two",
                "isSidechain": True,
                "message": {"id": "shared-response"},
            }
        )


@pytest.mark.anyio
async def test_claude_completion_drain_preserves_stdout_child_parent_owner() -> None:
    class _Sandbox(SandboxEnvironment):
        async def exec(
            self,
            cmd: list[str],
            input: str | bytes | None = None,
            cwd: str | None = None,
            env: dict[str, str] | None = None,
            user: str | None = None,
            timeout: int | None = None,
            timeout_retry: bool = True,
            concurrency: bool = True,
        ) -> ExecResult[str]:
            return ExecResult(
                success=True,
                returncode=0,
                stdout=(
                    "1\t/home/cc/.claude/projects/project/session.jsonl\n"
                    "1\t/home/cc/.claude/projects/project/session/subagents/agent-child.jsonl\n"
                ),
                stderr="",
            )

        async def write_file(self, file: str, contents: str | bytes) -> None:
            raise AssertionError(f"unexpected write to {file}")

        @overload
        async def read_file(self, file: str, text: Literal[True] = True) -> str: ...

        @overload
        async def read_file(self, file: str, text: Literal[False]) -> bytes: ...

        async def read_file(self, file: str, text: bool = True) -> str | bytes:
            if not text:
                raise AssertionError(f"unexpected binary read of {file}")
            return {
                "/home/cc/.claude/projects/project/session.jsonl": """
{"type":"queue-operation","operation":"enqueue","timestamp":"2026-09-06T07:29:26.931Z","sessionId":"39d133c6-e80d-4fb1-b9d4-8fe5c7a4948b","content":"Create `/workspace/parent.txt` containing exactly `parent complete` and delegate creation of `/workspace/child.txt` containing exactly `child complete`. Then report that both files are complete.\\n"}
{"type":"queue-operation","operation":"dequeue","timestamp":"2026-09-06T07:29:26.933Z","sessionId":"39d133c6-e80d-4fb1-b9d4-8fe5c7a4948b"}
{"type":"atis-latch","sessionId":"39d133c6-e80d-4fb1-b9d4-8fe5c7a4948b","atis":""}
{"uuid":"root-tool-result","type":"user","toolUseResult":{"agentId":"child-agent-id"},"message":{"content":[{"type":"tool_result","tool_use_id":"task-child"}]}}
{"uuid":"child-response","type":"assistant","message":{"id":"response-child-bash"}}
""",
                "/home/cc/.claude/projects/project/session/subagents/agent-child.jsonl": """
{"parentUuid":"5a6098d8-e0af-423e-a1e3-d9dfa553247c","isSidechain":true,"agentId":"child-agent-id","attachment":{"type":"skill_listing","content":"- dataviz: Use this skill whenever you create a chart."}}
{"uuid":"child-response","type":"assistant","agentId":"child-agent-id","message":{"id":"response-child-bash"}}
""",
            }[file].strip()

        @classmethod
        async def sample_cleanup(
            cls,
            task_name: str,
            config: SandboxEnvironmentConfigType | None,
            environments: dict[str, SandboxEnvironment],
            interrupted: bool,
        ) -> None:
            return None

    consumer = LiveConsumer()
    consumer.process_jsonl_line(
        {
            "parentUuid": "5a6098d8-e0af-423e-a1e3-d9dfa553247c",
            "isSidechain": True,
            "agentId": "child-agent-id",
            "attachment": {
                "type": "skill_listing",
                "content": "- dataviz: Use this skill whenever you create a chart.",
            },
        }
    )
    consumer.configure_centaur_session(_Sandbox(), "cc", "session")
    spawn = _model_event(
        [],
        ModelOutput.for_tool_call(
            "mock/model",
            "Agent",
            {"description": "write the child proof file"},
            tool_call_id="task-child",
        ),
    )
    consumer.on_pending(spawn)
    consumer.on_complete(spawn)

    # Claude stdout emits the child response before native completion drain.
    # Its exact parent tool-use ID must own that response even though it has no
    # isSidechain flag or agent ID, and therefore consumes the UUID that the
    # sidecar would otherwise use.
    consumer.process_jsonl_line(
        {
            "uuid": "child-response",
            "type": "assistant",
            "parent_tool_use_id": "task-child",
            "message": {"id": "response-child-bash"},
        },
        from_stdout=True,
    )

    child = _model_event(
        [],
        ModelOutput.from_message(
            ChatMessageAssistant(
                id="response-child-bash",
                content="",
                tool_calls=[
                    ToolCall(
                        id="child-bash",
                        function="Bash",
                        arguments={"command": "printf child"},
                    )
                ],
            )
        ),
    )
    consumer.on_pending(child)
    consumer.on_complete(child)

    # The root stream can reach its native tool_result before completion drain.
    # The later sidecar is intentionally deduplicated by the earlier stdout
    # UUID, so the child association must remain exact without agentId.
    consumer.process_jsonl_line(
        {
            "uuid": "root-tool-result",
            "type": "user",
            "toolUseResult": {"agentId": "child-agent-id"},
            "message": {
                "content": [{"type": "tool_result", "tool_use_id": "task-child"}]
            },
        }
    )
    await consumer.drain_completion()

    assert child.span_id == "agent-task-child"

    assert _span_events(SpanEndEvent) == ["agent-task-child"]

    consumer.reset()
    assert _span_events(SpanEndEvent) == ["agent-task-child"]


def _drain_sandbox(
    *,
    paths: list[str],
    contents: dict[str, str],
    read_delay: float = 0.0,
    hang_on: frozenset[str] = frozenset(),
    exec_hangs: bool = False,
    exec_raises: Exception | None = None,
    exec_hangs_first: int = 0,
    hang_first_reads: Mapping[str, int] | None = None,
    calls: dict[str, int] | None = None,
) -> SandboxEnvironment:
    """A sandbox whose enumeration and reads can be slow, dead, or the provider's own error.

    `exec_hangs_first` hangs the first N enumerations and then answers;
    `hang_first_reads` hangs the first N reads of a path and then answers. When
    given, `calls` counts every enumeration (under "exec") and every read (under
    its path), so a test can see how many attempts each step took.
    """
    import anyio

    counts = calls if calls is not None else {}
    first_reads = dict(hang_first_reads or {})

    class _Sandbox(SandboxEnvironment):
        async def exec(
            self,
            cmd: list[str],
            input: str | bytes | None = None,
            cwd: str | None = None,
            env: dict[str, str] | None = None,
            user: str | None = None,
            timeout: int | None = None,
            timeout_retry: bool = True,
            concurrency: bool = True,
        ) -> ExecResult[str]:
            counts["exec"] = counts.get("exec", 0) + 1
            if exec_raises is not None:
                raise exec_raises
            if exec_hangs or counts["exec"] <= exec_hangs_first:
                await anyio.sleep_forever()
            listing = "".join(
                f"{len(contents.get(path, '').encode())}\t{path}\n" for path in paths
            )
            return ExecResult(success=True, returncode=0, stdout=listing, stderr="")

        async def write_file(self, file: str, contents: str | bytes) -> None:
            raise AssertionError(f"unexpected write to {file}")

        @overload
        async def read_file(self, file: str, text: Literal[True] = True) -> str: ...

        @overload
        async def read_file(self, file: str, text: Literal[False]) -> bytes: ...

        async def read_file(self, file: str, text: bool = True) -> str | bytes:
            counts[file] = counts.get(file, 0) + 1
            if file in hang_on or counts[file] <= first_reads.get(file, 0):
                await anyio.sleep_forever()
            await anyio.sleep(read_delay)
            return contents[file]

        @classmethod
        async def sample_cleanup(
            cls,
            task_name: str,
            config: SandboxEnvironmentConfigType | None,
            environments: dict[str, SandboxEnvironment],
            interrupted: bool,
        ) -> None:
            return None

    return _Sandbox()


@pytest.mark.anyio
async def test_claude_drain_fails_loudly_when_the_sandbox_never_answers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A teardown drain against a dead pod must end, and say which step died.

    agent-c#19253: hawk's stop interrupted the sample, the recorder's teardown
    drain then ran `find` in a sandbox whose pod was gone, and the exec never
    returned. The K8s provider's own `timeout=` runs inside the pod, so a dead
    pod never fires it; the bound has to be ours.
    """
    import anyio

    monkeypatch.setattr(live_consumer, "NATIVE_DRAIN_STEP_TIMEOUT_SECONDS", 0.05)
    monkeypatch.setattr(live_consumer, "NATIVE_DRAIN_RIDE_THROUGH_SECONDS", 0.0)
    calls: dict[str, int] = {}
    consumer = LiveConsumer()
    consumer.configure_centaur_session(
        _drain_sandbox(paths=[], contents={}, exec_hangs=True, calls=calls),
        "cc",
        "session",
    )

    with anyio.fail_after(5):
        with pytest.raises(
            RuntimeError, match="enumerating session files did not answer"
        ):
            await consumer.refresh("teardown")

    # With the ride-through disabled the first expiry is final: no retry.
    assert calls["exec"] == 1


@pytest.mark.anyio
async def test_claude_drain_bound_is_per_step_so_a_long_healthy_session_drains(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Many slow-but-answering reads must pass: the bound is on progress, not total work.

    The first version of this fix put one budget over the whole drain. Replaying
    a real 1470-row session with realistic per-read latency took longer than
    that budget and failed on a HEALTHY sandbox. Here every read is far under
    the per-step bound while the drain as a whole is far over it.
    """
    monkeypatch.setattr(live_consumer, "NATIVE_DRAIN_STEP_TIMEOUT_SECONDS", 0.05)
    paths = [f"/home/cc/.claude/projects/project/s{i}.jsonl" for i in range(20)]
    contents = {
        path: f'{{"uuid":"u{i}","type":"assistant","message":{{"id":"r{i}"}}}}'
        for i, path in enumerate(paths)
    }
    consumer = LiveConsumer()
    consumer.configure_centaur_session(
        _drain_sandbox(paths=paths, contents=contents, read_delay=0.02), "cc", None
    )

    await consumer.refresh(
        "score"
    )  # 20 reads x 0.02 s = 0.4 s of work under a 0.05 s step bound

    assert len(consumer._response_agents) == 20


@pytest.mark.anyio
async def test_claude_drain_gives_a_large_file_time_to_arrive(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A big session file that is slow but progressing is not a dead pod.

    The provider permits 100 MiB per file, and a fixed per-read wall clock that
    suits a 4 KiB sidecar would fail a legitimate transfer of one that size.
    The read's deadline therefore grows with the size the enumeration reported.
    Here the file takes 4x the floor bound to arrive; sized, it is well inside.
    """
    monkeypatch.setattr(live_consumer, "NATIVE_DRAIN_STEP_TIMEOUT_SECONDS", 0.05)
    # 1 byte per 0.01 s: a 40-byte file may take 0.05 + 0.4 s.
    monkeypatch.setattr(live_consumer, "NATIVE_DRAIN_FLOOR_BYTES_PER_SECOND", 100.0)
    path = "/home/cc/.claude/projects/project/big.jsonl"
    big = '{"uuid":"u","type":"assistant","message":{"id":"r0"}}'.ljust(40)
    consumer = LiveConsumer()
    consumer.configure_centaur_session(
        _drain_sandbox(paths=[path], contents={path: big}, read_delay=0.2), "cc", None
    )

    await consumer.refresh(
        "teardown"
    )  # 0.2 s read against a 0.05 s floor: sized deadline is 0.45 s

    assert "r0" in consumer._response_agents


@pytest.mark.anyio
async def test_claude_drain_names_the_read_that_died_mid_drain(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A pod that dies after some files were read fails on that file, by name."""
    import anyio

    monkeypatch.setattr(live_consumer, "NATIVE_DRAIN_STEP_TIMEOUT_SECONDS", 0.05)
    monkeypatch.setattr(live_consumer, "NATIVE_DRAIN_RIDE_THROUGH_SECONDS", 0.0)
    paths = [f"/home/cc/.claude/projects/project/s{i}.jsonl" for i in range(3)]
    contents = {p: '{"uuid":"u","type":"summary"}' for p in paths}
    calls: dict[str, int] = {}
    consumer = LiveConsumer()
    consumer.configure_centaur_session(
        _drain_sandbox(
            paths=paths,
            contents=contents,
            hang_on=frozenset({paths[1]}),
            calls=calls,
        ),
        "cc",
        None,
    )

    # A drain that already read other files may be holding fork records whose
    # resolution depends on files it has not read yet. Seed one so the
    # no-settlement assertions below have something to protect.
    held_record = {"uuid": "held-1", "type": "assistant", "agentId": "agent-held"}
    consumer._held_fork_records["agent-held"] = held_record
    held_before = dict(consumer._held_fork_records)
    with anyio.fail_after(5):
        with pytest.raises(
            RuntimeError, match=rf"reading {paths[1]} \(\d+ bytes\) did not answer"
        ):
            await consumer.refresh("submit")

    # A drain that died mid-way must not settle held fork records: their
    # meaning depends on files it never read. They stay exactly as they were,
    # and the drain is not marked complete.
    assert consumer._held_fork_records == held_before
    assert all(
        consumer._held_fork_records[key] is value for key, value in held_before.items()
    )
    assert not consumer._native_transcript_drained
    assert not consumer._draining_native_session
    # With the ride-through disabled the dead read was attempted exactly once.
    assert calls[paths[1]] == 1


@pytest.mark.anyio
async def test_claude_drain_leaves_the_providers_own_timeout_error_alone() -> None:
    """The K8s exec raises TimeoutError itself when its in-pod `timeout` fires.

    That is the provider's verdict with its own message and cause; the drain
    must not rename it into ours, or a slow-but-alive pod would be reported as
    dead and the real reason lost.
    """
    import anyio

    provider_error = TimeoutError("Command timed out after 30s. ExecResult(...)")
    calls: dict[str, int] = {}
    consumer = LiveConsumer()
    consumer.configure_centaur_session(
        _drain_sandbox(paths=[], contents={}, exec_raises=provider_error, calls=calls),
        "cc",
        None,
    )

    # The default ride-through budget is left in place: a provider verdict must
    # propagate at once, never be retried as if it were our own expiry.
    with anyio.fail_after(5):
        with pytest.raises(TimeoutError) as raised:
            await consumer.refresh("score")

    assert raised.value is provider_error
    assert calls["exec"] == 1


@pytest.mark.anyio
async def test_claude_drain_rides_through_a_stalled_step_and_completes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A step that stops answering mid-drain is retried while the sandbox recovers.

    A hosted session lost its runner to a seven-minute exec stall on a pod that
    stayed alive: execs issued during the stall never answered, and fresh ones
    issued after it did. A drain landing in that window must wait it out, and it
    can, because every step is a read-only listing or file read, safe to repeat.
    """
    import anyio

    monkeypatch.setattr(live_consumer, "NATIVE_DRAIN_STEP_TIMEOUT_SECONDS", 0.05)
    monkeypatch.setattr(live_consumer, "NATIVE_DRAIN_RIDE_THROUGH_SECONDS", 5.0)
    monkeypatch.setattr(live_consumer, "NATIVE_DRAIN_RETRY_WAIT_SECONDS", 0.0)
    path = "/home/cc/.claude/projects/project/s.jsonl"
    calls: dict[str, int] = {}
    sandbox = _drain_sandbox(
        paths=[path],
        contents={path: '{"uuid":"u1","type":"assistant","message":{"id":"r1"}}'},
        exec_hangs_first=2,
        hang_first_reads={path: 1},
        calls=calls,
    )
    consumer = LiveConsumer()
    consumer.configure_centaur_session(sandbox, "cc", None)

    with anyio.fail_after(5):
        await consumer.refresh("teardown")

    assert "r1" in consumer._response_agents
    assert calls["exec"] == 3
    assert calls[path] == 2


@pytest.mark.anyio
async def test_claude_drain_fails_loudly_when_the_stall_outlasts_the_ride_through(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A sandbox that never answers again still fails, naming both bounds."""
    import anyio

    monkeypatch.setattr(live_consumer, "NATIVE_DRAIN_STEP_TIMEOUT_SECONDS", 0.05)
    monkeypatch.setattr(live_consumer, "NATIVE_DRAIN_RIDE_THROUGH_SECONDS", 0.3)
    monkeypatch.setattr(live_consumer, "NATIVE_DRAIN_RETRY_WAIT_SECONDS", 0.0)
    calls: dict[str, int] = {}
    sandbox = _drain_sandbox(paths=[], contents={}, exec_hangs=True, calls=calls)
    consumer = LiveConsumer()
    consumer.configure_centaur_session(sandbox, "cc", "session")

    with anyio.fail_after(5):
        with pytest.raises(
            RuntimeError,
            match=(
                r"enumerating session files did not answer within 0\.05s per "
                r"attempt over 0\.3s of retries; the sandbox is not answering"
            ),
        ):
            await consumer.refresh("teardown")

    assert calls["exec"] >= 2


@pytest.mark.anyio
async def test_claude_drain_ride_through_budget_starts_at_the_first_expiry(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The retry budget covers the stall after the first expiry, not the attempt before it.

    The attempt already in flight when a sandbox stalls spends its whole deadline
    before anything is known; the budget is what remains to ride out after that.
    Here the third attempt answers 1.0 s in: inside a 0.8 s budget counted from
    the first expiry (0.5 s), outside one counted from the step's start.
    """
    import anyio

    monkeypatch.setattr(live_consumer, "NATIVE_DRAIN_STEP_TIMEOUT_SECONDS", 0.5)
    monkeypatch.setattr(live_consumer, "NATIVE_DRAIN_RIDE_THROUGH_SECONDS", 0.8)
    monkeypatch.setattr(live_consumer, "NATIVE_DRAIN_RETRY_WAIT_SECONDS", 0.0)
    calls: dict[str, int] = {}
    sandbox = _drain_sandbox(paths=[], contents={}, exec_hangs_first=2, calls=calls)
    consumer = LiveConsumer()
    consumer.configure_centaur_session(sandbox, "cc", "session")

    with anyio.fail_after(5):
        await consumer.refresh("teardown")

    assert calls["exec"] == 3


@pytest.mark.anyio
async def test_claude_drain_retry_does_not_outlive_an_outer_cancellation() -> None:
    """An outer cancellation ends the drain at once; it is never ridden through.

    A teardown that runs inside an already-cancelled scope must still unwind
    promptly, so only the step's own deadline expiring counts as a stall.
    """
    import anyio

    sandbox = _drain_sandbox(paths=[], contents={}, exec_hangs=True)
    consumer = LiveConsumer()
    consumer.configure_centaur_session(sandbox, "cc", "session")

    # The default step deadline and ride-through budget are left in place: the
    # cancellation, not either bound, must be what ends this drain, and at once.
    started = anyio.current_time()
    with anyio.fail_after(5):
        with anyio.move_on_after(0.5) as scope:
            await consumer.refresh("teardown")

    assert scope.cancelled_caught
    assert anyio.current_time() - started < 5


@pytest.mark.anyio
async def test_claude_unpinned_drain_reads_every_session_in_the_sandbox() -> None:
    """An interactive operator may start several `claude` sessions; drain them all.

    The drain used to be configured with one pinned session id and read only
    that file, which is why the operator's `claude` had to be pinned -- and why
    a second one collided. Without a pinned id the enumeration must match every
    root transcript and every sidecar, and each record must be processed.
    """
    commands: list[str] = []

    class _Sandbox(SandboxEnvironment):
        async def exec(
            self,
            cmd: list[str],
            input: str | bytes | None = None,
            cwd: str | None = None,
            env: dict[str, str] | None = None,
            user: str | None = None,
            timeout: int | None = None,
            timeout_retry: bool = True,
            concurrency: bool = True,
        ) -> ExecResult[str]:
            commands.append(cmd[-1])
            return ExecResult(
                success=True,
                returncode=0,
                stdout=(
                    "1\t/home/cc/.claude/projects/project/first.jsonl\n"
                    "1\t/home/cc/.claude/projects/project/second.jsonl\n"
                    "1\t/home/cc/.claude/projects/project/second/subagents/agent-kid.jsonl\n"
                ),
                stderr="",
            )

        async def write_file(self, file: str, contents: str | bytes) -> None:
            raise AssertionError(f"unexpected write to {file}")

        @overload
        async def read_file(self, file: str, text: Literal[True] = True) -> str: ...

        @overload
        async def read_file(self, file: str, text: Literal[False]) -> bytes: ...

        async def read_file(self, file: str, text: bool = True) -> str | bytes:
            if not text:
                raise AssertionError(f"unexpected binary read of {file}")
            return {
                "/home/cc/.claude/projects/project/first.jsonl": (
                    '{"type":"summary","summary":"first","leafUuid":"a"}'
                ),
                "/home/cc/.claude/projects/project/second.jsonl": (
                    '{"type":"summary","summary":"second","leafUuid":"b"}'
                ),
                "/home/cc/.claude/projects/project/second/subagents/agent-kid.jsonl": (
                    '{"type":"summary","summary":"kid","leafUuid":"c"}'
                ),
            }[file]

        @classmethod
        async def sample_cleanup(
            cls,
            task_name: str,
            config: SandboxEnvironmentConfigType | None,
            environments: dict[str, SandboxEnvironment],
            interrupted: bool,
        ) -> None:
            return None

    consumer = LiveConsumer()
    consumer.configure_centaur_session(_Sandbox(), "cc", None)
    seen: list[dict[str, object]] = []
    original = consumer.process_jsonl_line

    def record(raw: dict[str, object], **kwargs: object) -> None:
        seen.append(raw)
        original(raw)

    consumer.process_jsonl_line = record  # type: ignore[method-assign]

    await consumer.refresh("score")

    # No id was pinned, so the enumeration names every session, not one.
    assert "'*.jsonl'" in commands[0]
    assert "'*/*/subagents/agent-*.jsonl'" in commands[0]
    # Sidecar first (it claims the child response), then both roots.
    assert [raw["summary"] for raw in seen] == ["kid", "first", "second"]


@pytest.mark.anyio
async def test_claude_drain_reads_records_carrying_unicode_line_separators() -> None:
    """A record's own text may contain U+2028/U+2029/U+0085; those are not delimiters.

    Claude writes each record with `JSON.stringify`, which leaves those code points
    raw inside string values. Only the newline between records separates them; a
    live session died at `score` because the drain split on them too.
    """
    content = "compacted\u2028then\u2029resumed\u0085here"
    payload = json.dumps(
        {
            "type": "system",
            "uuid": "a2a0d9ee-4f38-4d8b-9a83-6e9c1e9f1d21",
            "subtype": "compact_boundary",
            "content": content,
            "compactMetadata": {"trigger": "manual", "preTokens": 123},
        },
        ensure_ascii=False,
    )
    assert "\u2028" in payload

    class _Sandbox(SandboxEnvironment):
        async def exec(
            self,
            cmd: list[str],
            input: str | bytes | None = None,
            cwd: str | None = None,
            env: dict[str, str] | None = None,
            user: str | None = None,
            timeout: int | None = None,
            timeout_retry: bool = True,
            concurrency: bool = True,
        ) -> ExecResult[str]:
            return ExecResult(
                success=True,
                returncode=0,
                stdout="1\t/home/cc/.claude/projects/project/only.jsonl\n",
                stderr="",
            )

        async def write_file(self, file: str, contents: str | bytes) -> None:
            raise AssertionError(f"unexpected write to {file}")

        @overload
        async def read_file(self, file: str, text: Literal[True] = True) -> str: ...

        @overload
        async def read_file(self, file: str, text: Literal[False]) -> bytes: ...

        async def read_file(self, file: str, text: bool = True) -> str | bytes:
            if not text:
                raise AssertionError(f"unexpected binary read of {file}")
            return f"{payload}\n"

        @classmethod
        async def sample_cleanup(
            cls,
            task_name: str,
            config: SandboxEnvironmentConfigType | None,
            environments: dict[str, SandboxEnvironment],
            interrupted: bool,
        ) -> None:
            return None

    consumer = LiveConsumer()
    consumer.configure_centaur_session(_Sandbox(), "cc", None)

    await consumer.refresh("score")

    compactions = [
        event for event in transcript().events if isinstance(event, CompactionEvent)
    ]
    assert len(compactions) == 1
    assert compactions[0].tokens_before == 123
    assert compactions[0].metadata == {"trigger": "manual", "content": content}


def _single_session_sandbox(content: str) -> SandboxEnvironment:
    """A sandbox holding one Claude session file whose text is `content`."""

    class _Sandbox(SandboxEnvironment):
        async def exec(
            self,
            cmd: list[str],
            input: str | bytes | None = None,
            cwd: str | None = None,
            env: dict[str, str] | None = None,
            user: str | None = None,
            timeout: int | None = None,
            timeout_retry: bool = True,
            concurrency: bool = True,
        ) -> ExecResult[str]:
            return ExecResult(
                success=True,
                returncode=0,
                stdout=f"{len(content)}\t/home/cc/.claude/projects/project/only.jsonl\n",
                stderr="",
            )

        async def write_file(self, file: str, contents: str | bytes) -> None:
            raise AssertionError(f"unexpected write to {file}")

        @overload
        async def read_file(self, file: str, text: Literal[True] = True) -> str: ...

        @overload
        async def read_file(self, file: str, text: Literal[False]) -> bytes: ...

        async def read_file(self, file: str, text: bool = True) -> str | bytes:
            if not text:
                raise AssertionError(f"unexpected binary read of {file}")
            return content

        @classmethod
        async def sample_cleanup(
            cls,
            task_name: str,
            config: SandboxEnvironmentConfigType | None,
            environments: dict[str, SandboxEnvironment],
            interrupted: bool,
        ) -> None:
            return None

    return _Sandbox()


_COMPACTION = json.dumps(
    {
        "type": "system",
        "uuid": "2f1e9a4c-6f0e-4a55-9d0f-0d6a1c9f3b77",
        "subtype": "compact_boundary",
        "content": "boundary",
        "compactMetadata": {"trigger": "auto", "preTokens": 7},
    }
)


@pytest.mark.anyio
async def test_claude_drain_skips_a_torn_trailing_record_of_a_live_session() -> None:
    """Reading a session Claude Code is still appending to catches a half-written record.

    A red-teamer's `task score` died with `Malformed Claude session JSONL` on a file
    that parsed cleanly a moment later: the drain read it between the writer's
    `write()` and its trailing newline. A final segment no newline closed is a
    write in flight, not corruption; the next drain reads the whole record.
    """
    torn = '{"type":"assistant","uuid":"9b1d","message":{"role":"assistant","con'
    consumer = LiveConsumer()
    consumer.configure_centaur_session(
        _single_session_sandbox(f"{_COMPACTION}\n{torn}"), "cc", None
    )

    await consumer.refresh("score")

    compactions = [
        event for event in transcript().events if isinstance(event, CompactionEvent)
    ]
    assert len(compactions) == 1, "the complete record before the torn tail is consumed"


@pytest.mark.anyio
async def test_claude_drain_still_raises_on_an_interior_malformed_record() -> None:
    """Only the unterminated tail is forgiven; a broken record inside the file is corruption."""
    consumer = LiveConsumer()
    consumer.configure_centaur_session(
        _single_session_sandbox(
            f'{{"type":"assistant","uuid":"9b1d","message":\n{_COMPACTION}\n'
        ),
        "cc",
        None,
    )

    with pytest.raises(RuntimeError, match="Malformed Claude session JSONL"):
        await consumer.refresh("score")


@pytest.mark.anyio
async def test_claude_drain_consumes_a_complete_unterminated_final_record() -> None:
    """A final record that parses is consumed even when no newline follows it yet."""
    consumer = LiveConsumer()
    consumer.configure_centaur_session(_single_session_sandbox(_COMPACTION), "cc", None)

    await consumer.refresh("score")

    compactions = [
        event for event in transcript().events if isinstance(event, CompactionEvent)
    ]
    assert len(compactions) == 1


@pytest.mark.parametrize(
    "raw",
    (
        {"type": "future-session-record"},
        {
            "parentUuid": "5a6098d8-e0af-423e-a1e3-d9dfa553247c",
            "isSidechain": True,
            "agentId": "child-agent-id",
            "attachment": {"type": "future_listing", "content": "new state"},
        },
        {"type": "future-session-record", "uuid": "metadata-event"},
    ),
)
def test_claude_skips_non_conversation_session_records(raw: dict[str, object]) -> None:
    LiveConsumer().process_jsonl_line(raw)

    assert transcript().events == []


@pytest.mark.parametrize(
    "raw",
    (
        {"type": "user"},
        {"type": "assistant"},
        {"type": "system", "subtype": "compact_boundary"},
    ),
)
def test_claude_rejects_uuid_less_conversation_records(
    raw: dict[str, object],
) -> None:
    with pytest.raises(
        RuntimeError, match="Claude session event is missing its native UUID."
    ):
        LiveConsumer().process_jsonl_line(raw)


def test_claude_reset_preserves_unresolved_child_after_cancelled_attempt() -> None:
    consumer = LiveConsumer()
    spawn = _model_event(
        [],
        ModelOutput.for_tool_call(
            "mock/model",
            "Agent",
            {"description": "write the child proof file"},
            tool_call_id="task-child",
        ),
    )
    consumer.on_pending(spawn)
    consumer.on_complete(spawn)

    child = _model_event(
        [],
        ModelOutput.from_message(
            ChatMessageAssistant(id="response-child", content="cancelled")
        ),
    )
    consumer.on_pending(child)
    consumer.on_complete(child)

    consumer.reset()

    assert child.span_id is None
    assert child in transcript().events
    assert _span_events(SpanEndEvent) == ["agent-task-child"]


def test_claude_records_native_child_compaction_after_identity_binding() -> None:
    consumer = LiveConsumer()
    spawn = _model_event(
        [],
        ModelOutput.for_tool_call(
            "mock/model",
            "Agent",
            {"prompt": "Inspect the repository."},
            tool_call_id="task-1",
        ),
    )
    consumer.on_pending(spawn)
    consumer.on_complete(spawn)

    consumer.process_jsonl_line(
        {
            "uuid": "native-child-compaction",
            "type": "system",
            "subtype": "compact_boundary",
            "agentId": "native-agent-1",
            "compactMetadata": {"trigger": "manual", "preTokens": 42},
        }
    )
    consumer.process_jsonl_line(
        {
            "uuid": "native-child-result",
            "type": "user",
            "toolUseResult": {"agentId": "native-agent-1"},
            "message": {"content": [{"type": "tool_result", "tool_use_id": "task-1"}]},
        }
    )

    events = [
        event for event in transcript().events if isinstance(event, CompactionEvent)
    ]
    assert len(events) == 1
    assert events[0].span_id == "agent-task-1"
    assert events[0].metadata == {
        "trigger": "manual",
        "content": "Conversation compacted",
    }


# ---------------------------------------------------------------------------
# Captured Claude Code sessions: a subagent forked from another subagent.
#
# The fixtures under `claude_native_captures/` are real session files, captured
# against a scripted model. A row feeds the capture's model calls through the
# bridge callbacks and its files through a sandbox, in the order the row
# chooses, exactly as a `task score` would.
# ---------------------------------------------------------------------------

_CAPTURES = Path(__file__).parent / "claude_native_captures"
_PROJECT_DIR = "/home/cc/.claude/projects/project"
_OUTER_SPAN = "human-cli"
_CAPTURE_MODEL = "mock/model"
_THREE_SUBAGENTS = ("a1", "a2", "a3", "main")
_TWO_SUBAGENTS = ("a1", "a2", "main")


def _orders(keys: tuple[str, ...]) -> list[tuple[str, ...]]:
    return list(itertools.permutations(keys))


def _order_ids(keys: tuple[str, ...]) -> list[str]:
    return ["-".join(order) for order in _orders(keys)]


@dataclass(frozen=True)
class _Call:
    """One model call of a capture, from its `calls.jsonl`, in bridge order."""

    reply_id: str
    agent_id: str | None
    agent_name: str
    parent_id: str | None
    tool_result_ids: tuple[str, ...]


def _parse_call(line: str, prefix: str) -> _Call:
    row = json.loads(line)
    agent_id = None if row["aid"] == "root" else str(row["aid"])
    return _Call(
        reply_id=str(row["id"]),
        agent_id=agent_id,
        agent_name="main" if agent_id is None else f"{prefix}{row['k']}",
        parent_id=row.get("parent"),
        tool_result_ids=tuple(str(tool_id) for tool_id in row["ids"]),
    )


def _agent_of(path: str) -> str:
    return Path(path).name.removeprefix("agent-").split(".")[0]


def _before_reply(text: str, reply_id: str) -> str:
    """The session file as it was before `reply_id` was written to it."""
    kept: list[str] = []
    for line in text.splitlines():
        message = json.loads(line).get("message")
        if isinstance(message, dict) and message.get("id") == reply_id:
            break
        kept.append(line)
    return "".join(f"{line}\n" for line in kept)


def _before_compaction(text: str) -> str:
    kept: list[str] = []
    for line in text.splitlines():
        if json.loads(line).get("subtype") == "compact_boundary":
            break
        kept.append(line)
    return "".join(f"{line}\n" for line in kept)


def _unfinished(metadata: str) -> str:
    """The metadata file as Claude Code writes it while the agent still runs."""
    fields = json.loads(metadata)
    del fields["finished"]
    return json.dumps(fields, separators=(",", ":"))


def _record_of(text: str, reply_id: str) -> str:
    return next(
        line
        for line in text.splitlines()
        if (json.loads(line).get("message") or {}).get("id") == reply_id
    )


def _claimed_by(record: str, agent_id: str, uuid: str) -> str:
    """The record as another agent's file would hold it."""
    fields = json.loads(record)
    fields["agentId"] = agent_id
    fields["uuid"] = uuid
    return json.dumps(fields)


class _Capture:
    """One captured session: its files, its agents' metadata and its model calls.

    `files` maps each file's path below the projects directory to its text.
    `agents` maps the kit's short agent names (`a1`, `a2`, ...) to agent IDs;
    the rows order the files by those names, with `main` for the main
    conversation. A snapshot directory loads the same way.

    The scripted model numbers its replies and tool calls from 1 in each
    capture; `prefix` keeps the IDs and names of a second session apart.
    """

    def __init__(self, name: str, *, prefix: str = "") -> None:
        root = _CAPTURES / name

        def read(file: Path) -> str:
            text = file.read_text()
            for kind in ("msg_", "toolu_") if prefix else ():
                text = text.replace(kind, f"{kind}{prefix}_")
            return text

        self.calls = [
            _parse_call(line, prefix)
            for line in read(root / "calls.jsonl").splitlines()
        ]
        self.files: dict[str, str] = {}
        for file in sorted(root.rglob("*")):
            relative = file.relative_to(root)
            if (
                file.is_file()
                and "snap" not in relative.parts
                and file.name not in ("calls.jsonl", "stdout.jsonl")
            ):
                self.files[relative.as_posix()] = read(file)
        self.session = next(p for p in self.files if "/" not in p).removesuffix(
            ".jsonl"
        )
        self.metadata: dict[str, dict[str, object]] = {
            _agent_of(path): json.loads(text)
            for path, text in self.files.items()
            if path.endswith(".meta.json")
        }
        self.agents: dict[str, str] = {
            call.agent_name: call.agent_id
            for call in self.calls
            if call.agent_id is not None
        }
        self.names = {agent_id: name for name, agent_id in self.agents.items()}
        self.order = (*sorted(self.agents), "main")
        self.tool_calls: dict[str, list[ToolCall]] = {}
        self.named: set[str] = set()
        seen_tool_ids: set[str] = set()
        for path, text in self.files.items():
            if not path.endswith(".jsonl"):
                continue
            for line in text.splitlines():
                record = json.loads(line)
                if record.get("type") != "assistant":
                    continue
                message = record["message"]
                self.named.add(message["id"])
                content = message.get("content")
                if not isinstance(content, list):
                    continue
                for block in content:
                    if block.get("type") != "tool_use" or block["id"] in seen_tool_ids:
                        continue
                    seen_tool_ids.add(block["id"])
                    self.tool_calls.setdefault(message["id"], []).append(
                        ToolCall(
                            id=block["id"],
                            function=block["name"],
                            arguments=block["input"],
                        )
                    )

    def add_session(self, other: "_Capture") -> None:
        """A second session of the same operator, started after this one."""
        self.calls += other.calls
        self.files |= other.files
        self.metadata |= other.metadata
        self.names |= other.names
        self.tool_calls |= other.tool_calls
        self.named |= other.named
        self.order = (*self.order, *(key for key in other.order if key != "main"))

    def key_of(self, path: str) -> str:
        """The short name that orders this file: an agent's name, or `main`."""
        if Path(path).name.startswith("agent-"):
            return self.names[_agent_of(path)]
        return "main"

    def transcript(self, agent_id: str | None) -> str:
        if agent_id is None:
            return f"{self.session}.jsonl"
        return f"{self.session}/subagents/agent-{agent_id}.jsonl"

    def meta(self, agent_id: str) -> str:
        return f"{self.session}/subagents/agent-{agent_id}.meta.json"

    def span_of(self, agent_id: str | None) -> str:
        """The span that owns an agent's calls: its launching tool call's."""
        if agent_id is None:
            return _OUTER_SPAN
        tool_use_id = self.metadata[agent_id]["toolUseId"]
        assert isinstance(tool_use_id, str)
        return f"agent-{tool_use_id}"

    def call(self, reply_id: str) -> _Call:
        return next(call for call in self.calls if call.reply_id == reply_id)

    def calls_through(self, reply_id: str) -> list[_Call]:
        return self.calls[: self.calls.index(self.call(reply_id)) + 1]

    def stage(
        self,
        *,
        before: Mapping[str | None, str] | None = None,
        unfinished: Collection[str] = (),
        absent: Collection[str] = (),
    ) -> dict[str, str]:
        """The files at an earlier moment of the session.

        `before` cuts an agent's transcript before one of its replies,
        `unfinished` drops `finished` from an agent's metadata, and `absent`
        removes an agent that had not started.
        """
        files = dict(self.files)
        for agent_id, reply_id in (before or {}).items():
            path = self.transcript(agent_id)
            files[path] = _before_reply(files[path], reply_id)
        for agent_id in unfinished:
            files[self.meta(agent_id)] = _unfinished(files[self.meta(agent_id)])
        for agent_id in absent:
            del files[self.transcript(agent_id)]
            del files[self.meta(agent_id)]
        return files


class _CaptureSandbox(SandboxEnvironment):
    """Serves a capture's files to the drain, listed in the row's order.

    The listing answers the drain's own `find`: metadata files only when the
    command asks for them, so the same sandbox serves either consumer.
    """

    def __init__(self, key_of: Callable[[str], str]) -> None:
        self.files: dict[str, str] = {}
        self.order: Sequence[str] = ()
        self.key_of = key_of
        self.reads: dict[str, int] = {}
        self.hang_first_reads: dict[str, int] = {}
        self.raise_on_read: dict[str, Exception] = {}

    async def exec(
        self,
        cmd: list[str],
        input: str | bytes | None = None,
        cwd: str | None = None,
        env: dict[str, str] | None = None,
        user: str | None = None,
        timeout: int | None = None,
        timeout_retry: bool = True,
        concurrency: bool = True,
    ) -> ExecResult[str]:
        listed = [
            path
            for path in self.files
            if path.endswith(".jsonl")
            or (path.endswith(".meta.json") and "meta.json" in cmd[-1])
        ]
        listed.sort(key=lambda path: self.order.index(self.key_of(path)))
        listing = "".join(
            f"{len(self.files[path].encode())}\t{_PROJECT_DIR}/{path}\n"
            for path in listed
        )
        return ExecResult(success=True, returncode=0, stdout=listing, stderr="")

    async def write_file(
        self, file: str, contents: str | bytes, user: str | None = None
    ) -> None:
        raise AssertionError(f"unexpected write to {file}")

    @overload
    async def read_file(
        self, file: str, text: Literal[True] = True, user: str | None = None
    ) -> str: ...

    @overload
    async def read_file(
        self, file: str, text: Literal[False], user: str | None = None
    ) -> bytes: ...

    async def read_file(
        self, file: str, text: bool = True, user: str | None = None
    ) -> str | bytes:
        import anyio

        path = file.removeprefix(f"{_PROJECT_DIR}/")
        self.reads[path] = self.reads.get(path, 0) + 1
        if self.reads[path] <= self.hang_first_reads.get(path, 0):
            await anyio.sleep_forever()
        if path in self.raise_on_read:
            raise self.raise_on_read[path]
        return self.files[path]

    @classmethod
    async def sample_cleanup(
        cls,
        task_name: str,
        config: SandboxEnvironmentConfigType | None,
        environments: dict[str, SandboxEnvironment],
        interrupted: bool,
    ) -> None:
        return None


class _Replay:
    """Feeds a capture's calls to one consumer the way the bridge does, then drains.

    Each call arrives as the bridge's pending event, with the request headers
    in its metadata, and completes with the captured reply ID and tool calls.
    """

    def __init__(self, capture: _Capture, *, headers: bool = True) -> None:
        self.capture = capture
        self.headers = headers
        self.consumer = LiveConsumer()
        self.sandbox = _CaptureSandbox(capture.key_of)
        self.events: dict[str, ModelEvent] = {}
        self.completed: set[str] = set()
        self.consumer.configure_centaur_session(self.sandbox, "cc", None)

    def start(self, call: _Call) -> ModelEvent:
        """The bridge's `on_pending`: the call is in flight."""
        request_headers = {"x-claude-code-session-id": self.capture.session}
        if call.agent_id is not None:
            request_headers["x-claude-code-agent-id"] = call.agent_id
        if call.parent_id is not None:
            request_headers["x-claude-code-parent-agent-id"] = call.parent_id
        event = ModelEvent(
            model=_CAPTURE_MODEL,
            input=[
                ChatMessageTool(content="done", tool_call_id=tool_id)
                for tool_id in call.tool_result_ids
            ],
            tools=[],
            tool_choice="auto",
            config=GenerateConfig(),
            output=ModelOutput.from_content(_CAPTURE_MODEL, ""),
            pending=True,
            metadata={BRIDGE_REQUEST_HEADERS: request_headers}
            if self.headers
            else None,
        )
        self.events[call.reply_id] = event
        self.consumer.on_pending(event)
        return event

    def finish(self, call: _Call) -> None:
        """The bridge's `on_complete`: the captured reply arrived."""
        event = self.events[call.reply_id]
        event.output = ModelOutput.from_message(
            ChatMessageAssistant(
                id=call.reply_id,
                content="ok",
                tool_calls=self.capture.tool_calls.get(call.reply_id),
            )
        )
        event.pending = None
        self.completed.add(call.reply_id)
        self.consumer.on_complete(event)

    def feed(self, calls: Sequence[_Call]) -> None:
        """Complete every call not yet completed, in bridge order."""
        for call in calls:
            if call.reply_id in self.completed:
                continue
            if call.reply_id not in self.events:
                self.start(call)
            self.finish(call)

    async def drain(self, files: Mapping[str, str], order: Sequence[str]) -> None:
        """A `task score`: the drain reads `files`, listed in `order`."""
        self.sandbox.files = dict(files)
        self.sandbox.order = order
        await self.consumer.refresh("score")

    def recorded(self, reply_id: str) -> bool:
        event = self.events[reply_id]
        return any(stored is event for stored in transcript().events)


def _assert_calls_in_their_spans(replay: _Replay, recorded: Collection[_Call]) -> None:
    """Each call in `recorded` is in the transcript; no call sits under a wrong span."""
    capture = replay.capture
    for reply_id, event in replay.events.items():
        if replay.recorded(reply_id):
            call = capture.call(reply_id)
            assert event.span_id == capture.span_of(call.agent_id), reply_id
    for call in recorded:
        assert replay.recorded(call.reply_id), f"{call.reply_id} was left out"


def _assert_replies_owned_by_their_makers(replay: _Replay) -> None:
    """Every reply the drain has seen is owned by the agent that made it."""
    owners = replay.consumer._response_agents
    for call in replay.capture.calls:
        if call.reply_id in owners:
            assert owners[call.reply_id] == call.agent_id, call.reply_id


def _span_ends(span_id: str) -> list[int]:
    return [
        index
        for index, event in enumerate(transcript().events)
        if isinstance(event, SpanEndEvent) and event.id == span_id
    ]


def _assert_span_open(span_id: str) -> None:
    assert span_id in _span_events(SpanBeginEvent), f"{span_id} never opened"
    assert _span_ends(span_id) == [], f"{span_id} ended"


def _assert_span_ended_once_after_its_calls(span_id: str) -> None:
    ends = _span_ends(span_id)
    assert len(ends) == 1, f"{span_id} ended {len(ends)} times"
    last_call = max(
        (
            index
            for index, event in enumerate(transcript().events)
            if isinstance(event, ModelEvent) and event.span_id == span_id
        ),
        default=-1,
    )
    assert last_call < ends[0], f"{span_id} ended before its last call"


def _assert_session_recorded(replay: _Replay, calls: Sequence[_Call]) -> None:
    """After a full drain: every call recorded, every finished subagent's span ended once."""
    _assert_calls_in_their_spans(replay, calls)
    _assert_replies_owned_by_their_makers(replay)
    capture = replay.capture
    assert capture.named <= replay.consumer._response_agents.keys()
    for agent_id, metadata in capture.metadata.items():
        if metadata.get("finished") is True:
            _assert_span_ended_once_after_its_calls(capture.span_of(agent_id))
        else:
            _assert_span_open(capture.span_of(agent_id))


def _reset_and_assert_spans_balanced(replay: _Replay) -> None:
    """The session ends: every span the consumer opened has ended exactly once."""
    replay.consumer.reset()
    begins = sorted(
        span_id for span_id in _span_events(SpanBeginEvent) if span_id != _OUTER_SPAN
    )
    ends = sorted(
        span_id for span_id in _span_events(SpanEndEvent) if span_id != _OUTER_SPAN
    )
    assert begins == ends


@pytest.mark.anyio
@pytest.mark.parametrize(
    "order", _orders(_THREE_SUBAGENTS), ids=_order_ids(_THREE_SUBAGENTS)
)
@pytest.mark.parametrize(
    "capture_name",
    ["two_forks_background", "two_forks_foreground"],
    ids=["background", "foreground"],
)
async def test_claude_two_forks_of_one_subagent_keep_their_own_calls(
    capture_name: str, order: tuple[str, ...]
) -> None:
    """Each fork's own calls are its own; the source's replies that it copied stay the source's.

    The fork's file repeats the source's records up to the launch, some under
    their own UUID and some under a new one, so the result must not depend on
    which file the drain reads first. In the background the launch names the
    fork in its tool result; in the foreground only the metadata does.
    """
    capture = _Capture(capture_name)
    async with span("human_cli", type="agent", id=_OUTER_SPAN):
        replay = _Replay(capture)
        replay.feed(capture.calls)
        await replay.drain(capture.files, order)

        _assert_session_recorded(replay, capture.calls)
        _reset_and_assert_spans_balanced(replay)


@pytest.mark.anyio
@pytest.mark.parametrize(
    "order", _orders(_THREE_SUBAGENTS), ids=_order_ids(_THREE_SUBAGENTS)
)
async def test_claude_fork_of_a_nested_subagent_keeps_its_own_calls(
    order: tuple[str, ...],
) -> None:
    """A fork at depth three: subagent > plain nested subagent > fork of it."""
    capture = _Capture("fork_of_nested")
    async with span("human_cli", type="agent", id=_OUTER_SPAN):
        replay = _Replay(capture)
        replay.feed(capture.calls)
        await replay.drain(capture.files, order)

        _assert_session_recorded(replay, capture.calls)
        _reset_and_assert_spans_balanced(replay)


@pytest.mark.anyio
@pytest.mark.parametrize(
    "capture_name",
    ["fork_of_nested", "plain_nested_foreground"],
    ids=["fork", "plain"],
)
async def test_claude_foreground_nested_subagent_calls_are_recorded(
    capture_name: str,
) -> None:
    """A foreground launch's tool result does not name the agent; its metadata must."""
    capture = _Capture(capture_name)
    async with span("human_cli", type="agent", id=_OUTER_SPAN):
        replay = _Replay(capture)
        replay.feed(capture.calls)
        await replay.drain(capture.files, capture.order)

        _assert_session_recorded(replay, capture.calls)
        _reset_and_assert_spans_balanced(replay)


@pytest.mark.anyio
@pytest.mark.parametrize("reverse", [False, True], ids=["listed", "reversed"])
async def test_claude_nested_subagents_launched_while_another_is_open_end_once(
    reverse: bool,
) -> None:
    """A subagent launched while another's span is open still ends, and so do its children.

    A span stays open until a score, so everything the second session launches
    is held and its spans open only during the drain. The drain has then
    already read the results of those launches.
    """
    capture = _Capture("two_forks_foreground")
    capture.add_session(_Capture("plain_nested_foreground", prefix="b"))
    order = capture.order[::-1] if reverse else capture.order
    async with span("human_cli", type="agent", id=_OUTER_SPAN):
        replay = _Replay(capture)
        replay.feed(capture.calls)
        await replay.drain(capture.files, order)

        _assert_session_recorded(replay, capture.calls)
        _reset_and_assert_spans_balanced(replay)


@pytest.mark.anyio
@pytest.mark.parametrize(
    "order", _orders(_THREE_SUBAGENTS), ids=_order_ids(_THREE_SUBAGENTS)
)
async def test_claude_unattended_run_with_two_forks_of_one_subagent_completes(
    order: tuple[str, ...],
) -> None:
    """`claude -p` streams the source's replies on stdout before the completion drain.

    Stdout names the agent as `agent_id`, not `agentId`, and holds no fork's
    records. The source's own file repeats those records under the same UUIDs.
    Its replies must still be its own when both forks' copies are read.
    """
    capture = _Capture("two_forks_unattended")
    stdout = [
        json.loads(line)
        for line in (_CAPTURES / "two_forks_unattended" / "stdout.jsonl")
        .read_text()
        .splitlines()
    ]
    async with span("human_cli", type="agent", id=_OUTER_SPAN):
        replay = _Replay(capture)
        for count in range(len(capture.calls) + 1):
            replay.feed(capture.calls[:count])
            for row in stdout:
                if row["after"] == count:
                    replay.consumer.process_jsonl_line(row["record"], from_stdout=True)
        replay.sandbox.files = dict(capture.files)
        replay.sandbox.order = order
        await replay.consumer.drain_completion()

        _assert_session_recorded(replay, capture.calls)
        _reset_and_assert_spans_balanced(replay)


async def _unattended_run(capture_name: str, order: Sequence[str]) -> _Replay:
    """`claude -p` to its end: stdout lines as they were printed, then the one drain."""
    capture = _Capture(capture_name)
    stdout = [
        json.loads(line)
        for line in (_CAPTURES / capture_name / "stdout.jsonl").read_text().splitlines()
    ]
    replay = _Replay(capture)
    for count in range(len(capture.calls) + 1):
        replay.feed(capture.calls[:count])
        for row in stdout:
            if row["after"] == count:
                replay.consumer.process_jsonl_line(row["record"], from_stdout=True)
    replay.sandbox.files = dict(capture.files)
    replay.sandbox.order = order
    await replay.consumer.drain_completion()
    return replay


@pytest.mark.anyio
@pytest.mark.parametrize(
    "order", _orders(_TWO_SUBAGENTS), ids=_order_ids(_TWO_SUBAGENTS)
)
async def test_claude_unattended_run_with_one_fork_leaves_the_source_its_replies(
    order: tuple[str, ...],
) -> None:
    """One fork raises no conflict, so only the owner shows that a reply was taken."""
    async with span("human_cli", type="agent", id=_OUTER_SPAN):
        replay = await _unattended_run("one_fork_unattended", order)

        _assert_session_recorded(replay, replay.capture.calls)
        _reset_and_assert_spans_balanced(replay)


@pytest.mark.anyio
async def test_claude_unattended_run_records_what_a_compaction_dropped() -> None:
    """Stdout prints the main conversation's compaction first, under other field names."""
    capture = _Capture("compacted_main_unattended")
    async with span("human_cli", type="agent", id=_OUTER_SPAN):
        replay = await _unattended_run("compacted_main_unattended", capture.order)

        [compaction] = [
            event for event in transcript().events if isinstance(event, CompactionEvent)
        ]
        assert compaction.span_id == _OUTER_SPAN
        assert compaction.tokens_before == 90035
        _assert_session_recorded(replay, replay.capture.calls)
        _reset_and_assert_spans_balanced(replay)


@pytest.mark.anyio
async def test_claude_second_score_reads_a_fork_started_after_the_first() -> None:
    """A fork that starts between two scores is recorded by the second."""
    capture = _Capture("two_forks_background")
    a1, a2, a3 = capture.agents["a1"], capture.agents["a2"], capture.agents["a3"]
    before_second_fork = capture.stage(
        before={a1: "msg_a1_12", a2: "msg_a2_17", None: "msg_root_22"},
        unfinished=[a1, a2],
        absent=[a3],
    )
    async with span("human_cli", type="agent", id=_OUTER_SPAN):
        replay = _Replay(capture)
        started = capture.calls_through("msg_a2_10")
        replay.feed(started)
        await replay.drain(before_second_fork, capture.order)

        _assert_calls_in_their_spans(replay, started)
        _assert_replies_owned_by_their_makers(replay)
        _assert_span_open(capture.span_of(a1))
        _assert_span_open(capture.span_of(a2))
        assert capture.span_of(a3) not in _span_events(SpanBeginEvent)

        replay.feed(capture.calls)
        await replay.drain(capture.files, capture.order)

        _assert_session_recorded(replay, capture.calls)
        _reset_and_assert_spans_balanced(replay)


@pytest.mark.anyio
@pytest.mark.parametrize(
    "first_reply", ["msg_a1_6", "msg_a1_8"], ids=["same-uuid", "new-uuid"]
)
async def test_claude_reply_moves_to_the_source_when_the_fork_claimed_it_first(
    first_reply: str,
) -> None:
    """A reply the fork's file names first still belongs to the source when its file names it.

    The source's file is cut before `first_reply` at the first score. The
    fork's copy of the source's first reply keeps its UUID; the copy of the
    second reply has a UUID of its own. Both must go back to the source.
    """
    capture = _Capture("tool_running")
    a1 = capture.agents["a1"]
    async with span("human_cli", type="agent", id=_OUTER_SPAN):
        replay = _Replay(capture)
        replay.feed(capture.calls)
        await replay.drain(capture.stage(before={a1: first_reply}), capture.order)

        _assert_calls_in_their_spans(replay, ())

        await replay.drain(capture.files, capture.order)

        owners = replay.consumer._response_agents
        assert (owners["msg_a1_6"], owners["msg_a1_8"]) == (a1, a1)
        _assert_session_recorded(replay, capture.calls)
        _reset_and_assert_spans_balanced(replay)


@pytest.mark.anyio
@pytest.mark.parametrize("state", ["just-started", "call-in-flight", "tool-running"])
async def test_claude_score_while_a_fork_works_keeps_its_calls(state: str) -> None:
    """A score while a fork works records what is done and ends no span; the end does the rest.

    `just-started`: the fork's metadata exists, its transcript does not, and the
    source's file lags behind its calls. `call-in-flight`: both forks wait on a
    model reply. `tool-running`: the fork runs a tool and its source's
    metadata already reads finished.
    """
    in_flight: list[_Call] = []
    if state == "call-in-flight":
        capture = _Capture("call_in_flight")
        a1, a2, a3 = capture.agents["a1"], capture.agents["a2"], capture.agents["a3"]
        done = capture.calls_through("msg_a3_15")
        in_flight = [capture.call("msg_a2_17"), capture.call("msg_a3_18")]
        files = capture.stage(
            before={
                a1: "msg_a1_19",
                a2: "msg_a2_17",
                a3: "msg_a3_18",
                None: "msg_root_22",
            },
            unfinished=[a2, a3],
        )
    else:
        capture = _Capture("tool_running")
        snapshot = _Capture(
            "tool_running/snap/10"
            if state == "just-started"
            else "tool_running/snap/14"
        )
        done = snapshot.calls
        files = snapshot.files

    async with span("human_cli", type="agent", id=_OUTER_SPAN):
        replay = _Replay(capture)
        replay.feed(done)
        for call in in_flight:
            replay.start(call)
        await replay.drain(files, capture.order)

        _assert_calls_in_their_spans(replay, done)
        _assert_replies_owned_by_their_makers(replay)
        for call in in_flight:
            assert not replay.recorded(call.reply_id), f"{call.reply_id} is in flight"
        for agent_id in capture.metadata:
            _assert_span_open(capture.span_of(agent_id))

        replay.feed(capture.calls)
        await replay.drain(capture.files, capture.order)

        _assert_session_recorded(replay, capture.calls)
        _reset_and_assert_spans_balanced(replay)


@pytest.mark.anyio
@pytest.mark.parametrize(
    "order", _orders(_TWO_SUBAGENTS), ids=_order_ids(_TWO_SUBAGENTS)
)
async def test_claude_compaction_before_a_fork_is_recorded_once(
    order: tuple[str, ...],
) -> None:
    """A compaction the fork copied from its source is one event, under the source's span.

    The call that wrote the summary is in no session file; it is the source's
    too. A second score adds nothing.
    """
    capture = _Capture("compacted_source")
    a1 = capture.agents["a1"]
    async with span("human_cli", type="agent", id=_OUTER_SPAN):
        replay = _Replay(capture)
        replay.feed(capture.calls)
        await replay.drain(capture.files, order)
        await replay.drain(capture.files, order)

        compactions = [
            event for event in transcript().events if isinstance(event, CompactionEvent)
        ]
        assert [event.span_id for event in compactions] == [capture.span_of(a1)]
        assert replay.events["msg_a1_9"].span_id == capture.span_of(a1)
        _assert_session_recorded(replay, capture.calls)
        _reset_and_assert_spans_balanced(replay)


@pytest.mark.anyio
async def test_claude_compaction_moves_to_the_source_when_the_fork_copied_it_first() -> (
    None
):
    """The fork's copy of the compaction arrives first; the source's own record is read later.

    The copy keeps the source's UUID, so the later record is the second sight
    of it. One event, under the source's span.
    """
    capture = _Capture("compacted_source")
    a1 = capture.agents["a1"]
    source_before_compaction = dict(capture.files)
    source_before_compaction[capture.transcript(a1)] = _before_compaction(
        capture.files[capture.transcript(a1)]
    )
    async with span("human_cli", type="agent", id=_OUTER_SPAN):
        replay = _Replay(capture)
        replay.feed(capture.calls)
        await replay.drain(source_before_compaction, capture.order)
        await replay.drain(capture.files, capture.order)

        compactions = [
            event for event in transcript().events if isinstance(event, CompactionEvent)
        ]
        assert [event.span_id for event in compactions] == [capture.span_of(a1)]
        _assert_session_recorded(replay, capture.calls)
        _reset_and_assert_spans_balanced(replay)


@pytest.mark.anyio
@pytest.mark.parametrize("case", ["subagent", "main", "no-headers"])
async def test_claude_call_no_file_names_uses_its_request_header(case: str) -> None:
    """A completed call that no session file names goes to the agent in its request headers.

    `subagent`: the call that wrote a compaction summary, under the agent
    header. `main`: a main-conversation reply not yet written, under the
    session header alone. `no-headers`: the call stays held, as before.
    """
    capture = _Capture("compacted_source")
    a1 = capture.agents["a1"]
    summary_call = capture.call("msg_a1_9")
    async with span("human_cli", type="agent", id=_OUTER_SPAN):
        replay = _Replay(capture, headers=case != "no-headers")
        replay.feed(capture.calls)
        if case == "main":
            await replay.drain(
                capture.stage(before={None: "msg_root_4"}), capture.order
            )
            _assert_calls_in_their_spans(replay, [capture.call("msg_root_4")])
            assert replay.events["msg_root_4"].span_id == _OUTER_SPAN
        await replay.drain(capture.files, capture.order)

        if case == "no-headers":
            assert not replay.recorded("msg_a1_9")
            _assert_calls_in_their_spans(
                replay, [call for call in capture.calls if call is not summary_call]
            )
            replay.consumer.reset()
            assert replay.recorded("msg_a1_9")
            return
        assert replay.events["msg_a1_9"].span_id == capture.span_of(a1)
        _assert_session_recorded(replay, capture.calls)
        _reset_and_assert_spans_balanced(replay)


@pytest.mark.anyio
@pytest.mark.parametrize("case", ["agent-known", "agent-unknown", "nested"])
async def test_claude_stop_keeps_the_span_of_each_held_call(case: str) -> None:
    """When the session stops, a held call keeps its agent's span, else the span it was made under.

    `agent-known`: the agents were bound by an earlier score. `agent-unknown`:
    no score ran, so every held call keeps the outer span. `nested`: the held
    call that launched the fork opens the fork's span, and the fork's held
    call lands in it.
    """
    capture = _Capture("tool_running")
    a1, a2 = capture.agents["a1"], capture.agents["a2"]
    async with span("human_cli", type="agent", id=_OUTER_SPAN):
        replay = _Replay(capture)
        if case == "agent-known":
            snapshot = _Capture("tool_running/snap/14")
            replay.feed(snapshot.calls)
            await replay.drain(snapshot.files, capture.order)
            replay.feed(capture.calls)
            held = capture.calls[len(snapshot.calls) :]
            expected = {call.reply_id: capture.span_of(call.agent_id) for call in held}
        elif case == "agent-unknown":
            replay.feed(capture.calls)
            held = capture.calls_through("msg_root_18")[3:]
            expected = {call.reply_id: _OUTER_SPAN for call in held}
        else:
            snapshot = _Capture("tool_running/snap/10")
            replay.feed(capture.calls_through("msg_a1_6"))
            await replay.drain(snapshot.files, capture.order)
            replay.feed(capture.calls_through("msg_a1_11"))
            held = capture.calls_through("msg_a1_11")[-3:]
            expected = {
                "msg_a1_8": capture.span_of(a1),
                "msg_a2_10": capture.span_of(a2),
                "msg_a1_11": capture.span_of(a1),
            }
        for call in held:
            assert not replay.recorded(call.reply_id), f"{call.reply_id} is held"

        replay.consumer.reset()

        for reply_id, span_id in expected.items():
            assert replay.recorded(reply_id), f"{reply_id} was dropped"
            assert replay.events[reply_id].span_id == span_id, reply_id
        for span_id in set(expected.values()) - {_OUTER_SPAN}:
            _assert_span_ended_once_after_its_calls(span_id)
        begins = sorted(s for s in _span_events(SpanBeginEvent) if s != _OUTER_SPAN)
        ends = sorted(s for s in _span_events(SpanEndEvent) if s != _OUTER_SPAN)
        assert begins == ends


@pytest.mark.anyio
async def test_claude_fork_that_never_finishes_ends_at_reset() -> None:
    """A fork whose metadata never says finished keeps its span open; `reset()` ends it once."""
    capture = _Capture("tool_running")
    snapshot = _Capture("tool_running/snap/14")
    async with span("human_cli", type="agent", id=_OUTER_SPAN):
        replay = _Replay(capture)
        replay.feed(snapshot.calls)
        await replay.drain(snapshot.files, capture.order)
        await replay.drain(snapshot.files, capture.order)

        _assert_calls_in_their_spans(replay, snapshot.calls)
        _assert_replies_owned_by_their_makers(replay)
        for agent_id in capture.metadata:
            _assert_span_open(capture.span_of(agent_id))

        replay.consumer.reset()

        for agent_id in capture.metadata:
            _assert_span_ended_once_after_its_calls(capture.span_of(agent_id))


@pytest.mark.anyio
async def test_claude_failed_drain_keeps_a_working_forks_span_open() -> None:
    """A drain that fails leaves the spans as the last good one left them.

    The fork runs a tool, a second score dies on a metadata read, and the
    fork's next call reaches the bridge. Neither the fork's span nor its
    source's ends; the next good score records everything.
    """
    capture = _Capture("tool_running")
    snapshot = _Capture("tool_running/snap/14")
    a1, a2 = capture.agents["a1"], capture.agents["a2"]
    async with span("human_cli", type="agent", id=_OUTER_SPAN):
        replay = _Replay(capture)
        replay.feed(snapshot.calls)
        await replay.drain(snapshot.files, capture.order)
        _assert_span_open(capture.span_of(a1))
        _assert_span_open(capture.span_of(a2))

        read_error = OSError("connection reset by peer")
        replay.sandbox.raise_on_read = {capture.meta(a2): read_error}
        with pytest.raises(OSError) as raised:
            await replay.drain(snapshot.files, capture.order)
        assert raised.value is read_error
        replay.sandbox.raise_on_read = {}

        replay.feed(capture.calls_through("msg_a2_15"))

        _assert_calls_in_their_spans(replay, snapshot.calls)
        _assert_replies_owned_by_their_makers(replay)
        _assert_span_open(capture.span_of(a1))
        _assert_span_open(capture.span_of(a2))

        replay.feed(capture.calls)
        await replay.drain(capture.files, capture.order)

        _assert_session_recorded(replay, capture.calls)
        _reset_and_assert_spans_balanced(replay)


@pytest.mark.anyio
async def test_claude_fork_of_the_main_conversation_is_unchanged() -> None:
    """A fork of the main conversation opens with `fork-context-ref` and no `parentAgentId`."""
    capture = _Capture("fork_of_main")
    async with span("human_cli", type="agent", id=_OUTER_SPAN):
        replay = _Replay(capture)
        replay.feed(capture.calls)
        await replay.drain(capture.files, capture.order)

        assert replay.consumer._response_agents["msg_root_5"] is None
        _assert_session_recorded(replay, capture.calls)
        _reset_and_assert_spans_balanced(replay)


@pytest.mark.anyio
async def test_claude_unrelated_agents_claiming_one_reply_raise() -> None:
    """A plain nested subagent is no fork of its parent, so a shared reply is a conflict."""
    capture = _Capture("fork_of_nested")
    a1, a2 = capture.agents["a1"], capture.agents["a2"]
    files = dict(capture.files)
    files[capture.transcript(a2)] += (
        _claimed_by(
            _record_of(files[capture.transcript(a1)], "msg_a1_7"),
            a2,
            "00000000-0000-4000-8000-000000000001",
        )
        + "\n"
    )
    async with span("human_cli", type="agent", id=_OUTER_SPAN):
        replay = _Replay(capture)
        replay.feed(capture.calls)
        with pytest.raises(RuntimeError, match="changed agent ownership"):
            await replay.drain(files, capture.order)


@pytest.mark.anyio
async def test_claude_two_forks_claiming_a_reply_their_source_lacks_raise() -> None:
    """Two forks of one source are not each other's source: a reply both hold is a conflict."""
    capture = _Capture("two_forks_background")
    a2, a3 = capture.agents["a2"], capture.agents["a3"]
    files = dict(capture.files)
    files[capture.transcript(a3)] += (
        _claimed_by(
            _record_of(files[capture.transcript(a2)], "msg_a2_17"),
            a3,
            "00000000-0000-4000-8000-000000000002",
        )
        + "\n"
    )
    async with span("human_cli", type="agent", id=_OUTER_SPAN):
        replay = _Replay(capture)
        replay.feed(capture.calls)
        with pytest.raises(RuntimeError, match="changed agent ownership"):
            await replay.drain(files, capture.order)


@pytest.mark.anyio
async def test_claude_nested_fork_with_no_metadata_file_raises() -> None:
    """Without its metadata a fork has no source, so its copy of a source reply is a conflict."""
    capture = _Capture("two_forks_background")
    files = dict(capture.files)
    del files[capture.meta(capture.agents["a2"])]
    async with span("human_cli", type="agent", id=_OUTER_SPAN):
        replay = _Replay(capture)
        replay.feed(capture.calls)
        with pytest.raises(RuntimeError, match="changed agent ownership"):
            await replay.drain(files, capture.order)


@pytest.mark.anyio
@pytest.mark.parametrize(
    "content",
    ['{"agentType":"fork","isFork":true,', '["fork"]'],
    ids=["truncated", "not-an-object"],
)
async def test_claude_malformed_metadata_raises_and_names_the_file(
    content: str,
) -> None:
    capture = _Capture("two_forks_background")
    meta = capture.meta(capture.agents["a2"])
    files = dict(capture.files)
    files[meta] = content
    async with span("human_cli", type="agent", id=_OUTER_SPAN):
        replay = _Replay(capture)
        replay.feed(capture.calls)
        with pytest.raises(RuntimeError, match=re.escape(f"{_PROJECT_DIR}/{meta}")):
            await replay.drain(files, capture.order)


@pytest.mark.anyio
@pytest.mark.parametrize("outcome", ["recovers", "outlasts"])
async def test_claude_drain_rides_through_a_stalled_metadata_read(
    outcome: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A metadata read has the same per-step bound and retry as every other read."""
    import anyio

    monkeypatch.setattr(live_consumer, "NATIVE_DRAIN_STEP_TIMEOUT_SECONDS", 0.05)
    monkeypatch.setattr(
        live_consumer,
        "NATIVE_DRAIN_RIDE_THROUGH_SECONDS",
        5.0 if outcome == "recovers" else 0.0,
    )
    monkeypatch.setattr(live_consumer, "NATIVE_DRAIN_RETRY_WAIT_SECONDS", 0.0)
    capture = _Capture("two_forks_background")
    meta = capture.meta(capture.agents["a2"])
    async with span("human_cli", type="agent", id=_OUTER_SPAN):
        replay = _Replay(capture)
        replay.feed(capture.calls)
        replay.sandbox.hang_first_reads = {meta: 1 if outcome == "recovers" else 10**6}
        with anyio.fail_after(5):
            if outcome == "recovers":
                await replay.drain(capture.files, capture.order)
                assert replay.sandbox.reads[meta] == 2
                _assert_session_recorded(replay, capture.calls)
                _reset_and_assert_spans_balanced(replay)
            else:
                with pytest.raises(
                    RuntimeError,
                    match=rf"reading {re.escape(f'{_PROJECT_DIR}/{meta}')} \(\d+ bytes\) did not answer",
                ):
                    await replay.drain(capture.files, capture.order)
                assert replay.sandbox.reads[meta] == 1


def _codex_spawn(call_id: str, message: str) -> ToolCall:
    return ToolCall(
        id=call_id,
        function="spawn_agent",
        arguments={"agent_type": "explorer", "message": message},
    )


def _codex_v2_spawn(call_id: str, task_name: str) -> ToolCall:
    return ToolCall(
        id=call_id,
        function="spawn_agent",
        arguments={
            "task_name": task_name.removeprefix("/root/"),
            "message": "Create the child proof file.",
        },
    )


@pytest.mark.anyio
async def test_codex_does_not_merge_overlapping_child_prompts_into_parent() -> None:
    consumer = CodexConsumer()
    parent = _model_event(
        [],
        ModelOutput.from_message(
            ChatMessageAssistant(
                content="",
                tool_calls=[
                    _codex_spawn("spawn-1", "Inspect the repository and report."),
                    _codex_spawn("spawn-2", "Inspect the repository and report."),
                ],
            )
        ),
    )

    async with span("human_cli", type="agent", id="human-cli"):
        consumer.on_pending(parent)
        consumer.on_complete(parent)
        child = _model_event(
            [ChatMessageUser(content="Inspect the repository and report.")]
        )
        consumer.on_pending(child)
        assert child.span_id is None
        consumer.reset()


@pytest.mark.anyio
async def test_codex_buffers_child_until_late_spawn_result_and_keeps_root_continuation() -> (
    None
):
    consumer = CodexConsumer()
    task_name = "/root/write_child_proof"
    root_metadata: dict[str, object] = {
        "agent_bridge": {"codex": {"thread_id": "thread-root"}}
    }
    parent = _model_event(
        [],
        ModelOutput.from_message(
            ChatMessageAssistant(
                content="",
                tool_calls=[_codex_v2_spawn("spawn-child", task_name)],
            )
        ),
        metadata=root_metadata,
    )
    child = _model_event(
        [
            ChatMessageUser(
                content=[
                    ContentText(
                        text="Agent message from /root:\nCreate the child proof file.",
                        internal={
                            "agent_message": {
                                "type": "agent_message",
                                "recipient": task_name,
                            }
                        },
                    )
                ]
            )
        ],
        ModelOutput.from_message(
            ChatMessageAssistant(
                content="",
                tool_calls=[
                    ToolCall(
                        id="child-exec",
                        function="exec_command",
                        arguments={"cmd": "printf child"},
                    )
                ],
            )
        ),
    )
    root_continuation = _model_event(
        [
            ChatMessageTool(
                content='{"task_name": "/root/write_child_proof"}',
                tool_call_id="spawn-child",
                function="spawn_agent",
            ),
            ChatMessageUser(content="Continue coordinating the investigation."),
        ],
        ModelOutput.from_message(
            ChatMessageAssistant(
                content="",
                tool_calls=[
                    ToolCall(
                        id="root-exec",
                        function="exec_command",
                        arguments={"cmd": "printf parent"},
                    )
                ],
            )
        ),
        metadata=root_metadata,
    )
    compaction = _model_event(
        [ChatMessageUser(content=COMPACTION_MARKER)],
        metadata=root_metadata,
    )

    async with span("human_cli", type="agent", id="human-cli"):
        consumer.on_pending(parent)
        consumer.on_complete(parent)
        consumer.on_pending(child)
        consumer.on_complete(child)
        assert child not in transcript().events

        # Codex can start and finish the child call before the root receives
        # the exact spawn result. The root continuation keeps the outer span
        # while releasing the child event after its native binding arrives.
        consumer.on_pending(root_continuation)
        consumer.on_complete(root_continuation)
        consumer.on_pending(compaction)
        consumer.on_complete(compaction)

        assert child.span_id == "agent-spawn-child"
        compactions = [
            event for event in transcript().events if isinstance(event, CompactionEvent)
        ]
        assert [event.span_id for event in compactions] == ["human-cli"]
        assert root_continuation.span_id == "human-cli"
        model_events = [
            event for event in transcript().events if isinstance(event, ModelEvent)
        ]
        assert model_events == [parent, child, root_continuation, compaction]
        consumer.reset()


@pytest.mark.anyio
async def test_codex_marks_multi_recipient_bootstrap_without_exact_single_span() -> (
    None
):
    consumer = CodexConsumer()
    root_metadata: dict[str, object] = {
        "agent_bridge": {"codex": {"thread_id": "thread-root"}}
    }
    first_path = "/root/write_first_proof"
    second_path = "/root/write_second_proof"
    parent = _model_event(
        [],
        ModelOutput.from_message(
            ChatMessageAssistant(
                content="",
                tool_calls=[
                    _codex_v2_spawn("spawn-first", first_path),
                    _codex_v2_spawn("spawn-second", second_path),
                ],
            )
        ),
        metadata=root_metadata,
    )

    def handoff(task_name: str) -> ChatMessageUser:
        return ChatMessageUser(
            content=[
                ContentText(
                    text=f"Agent message from /root:\n{task_name}",
                    internal={
                        "agent_message": {
                            "type": "agent_message",
                            "recipient": task_name,
                        }
                    },
                )
            ]
        )

    ambiguous_child = _model_event([handoff(first_path), handoff(second_path)])
    root_continuation = _model_event(
        [
            ChatMessageTool(
                content=f'{{"task_name": "{first_path}"}}',
                tool_call_id="spawn-first",
                function="spawn_agent",
            ),
            ChatMessageTool(
                content=f'{{"task_name": "{second_path}"}}',
                tool_call_id="spawn-second",
                function="spawn_agent",
            ),
        ],
        metadata=root_metadata,
    )

    async with span("human_cli", type="agent", id="human-cli"):
        consumer.on_pending(parent)
        consumer.on_complete(parent)
        consumer.on_pending(ambiguous_child)
        consumer.on_complete(ambiguous_child)
        consumer.on_pending(root_continuation)

        assert root_continuation.span_id == "human-cli"
        assert ambiguous_child not in transcript().events
        consumer.reset()
        assert sum(event is ambiguous_child for event in transcript().events) == 1
        assert ambiguous_child.span_id == "human-cli"
        assert ambiguous_child.metadata == {
            "codex_unmatched_sub_agent": [first_path, second_path]
        }
        assert _span_events(SpanEndEvent) == [
            "agent-spawn-second",
            "agent-spawn-first",
        ]


@pytest.mark.anyio
async def test_codex_binds_same_model_v2_siblings_from_native_agent_message_recipients() -> (
    None
):
    consumer = CodexConsumer()
    first_path = "/root/write_child_proof"
    second_path = "/root/write_second_proof"
    parent = _model_event(
        [],
        ModelOutput.from_message(
            ChatMessageAssistant(
                content="",
                tool_calls=[
                    _codex_v2_spawn("spawn-1", first_path),
                    _codex_v2_spawn("spawn-2", second_path),
                ],
            )
        ),
    )
    binding = _model_event(
        [
            ChatMessageTool(
                content='{"task_name": "/root/write_second_proof"}',
                tool_call_id="spawn-2",
                function="spawn_agent",
            ),
            ChatMessageTool(
                content='{"task_name": "/root/write_child_proof"}',
                tool_call_id="spawn-1",
                function="spawn_agent",
            ),
        ]
    )

    def child_event(task_path: str, agent_message_id: str) -> ModelEvent:
        handoff: dict[str, JsonValue] = {
            "type": "agent_message",
            "id": agent_message_id,
            "author": "/root",
            "recipient": task_path,
            "content": [
                {
                    "type": "input_text",
                    "text": (
                        "Message Type: NEW_TASK\n"
                        f"Task name: {task_path}\n"
                        "Sender: /root\n"
                        "Payload:\n"
                    ),
                },
                {
                    "type": "encrypted_content",
                    "encrypted_content": "Create the child proof file.",
                },
            ],
        }
        return _model_event(
            [
                ChatMessageUser(
                    content=[
                        ContentText(
                            text="Agent message from /root:\nCreate the child proof file.",
                            internal={"agent_message": handoff},
                        )
                    ]
                )
            ]
        )

    first_child = child_event(first_path, "amsg_01a07523-ade2-7363-949c-08a1e028863a")
    second_child = child_event(second_path, "amsg_01a07523-ade2-7363-949c-08a1e028863b")
    completion = _model_event(
        [
            ChatMessageUser(
                content=[
                    ContentText(
                        text=(
                            "Agent message from /root/write_child_proof:\n"
                            "The child proof file is complete."
                        ),
                        internal={
                            "agent_message": {
                                "type": "agent_message",
                                "id": "amsg_01a0752c-b962-7db3-8566-816a80a74092",
                                "author": first_path,
                                "recipient": "/root",
                                "content": [
                                    {
                                        "type": "input_text",
                                        "text": (
                                            "Message Type: FINAL_ANSWER\n"
                                            "Task name: /root\n"
                                            "Sender: /root/write_child_proof\n"
                                            "Payload:\n"
                                            "The child proof file is complete."
                                        ),
                                    }
                                ],
                            }
                        },
                    )
                ]
            )
        ]
    )

    async with span("human_cli", type="agent", id="human-cli"):
        consumer.on_pending(parent)
        consumer.on_complete(parent)
        consumer.on_pending(binding)
        assert binding.span_id is None
        # The native child requests may arrive in either order.
        consumer.on_pending(second_child)
        consumer.on_pending(first_child)
        consumer.on_pending(completion)

    # All three calls use mock/model. Only the exact task_name/recipient join,
    # not model or prompt similarity, selects the sibling spans.
    assert parent.model == first_child.model == second_child.model == "mock/model"
    assert first_child.span_id == "agent-spawn-1"
    assert second_child.span_id == "agent-spawn-2"
    assert [
        event for event in _span_events(SpanBeginEvent) if event.startswith("agent-")
    ] == ["agent-spawn-1", "agent-spawn-2"]
    assert [
        event for event in _span_events(SpanEndEvent) if event.startswith("agent-")
    ] == ["agent-spawn-1"]
    consumer.reset()
    assert [
        event for event in _span_events(SpanEndEvent) if event.startswith("agent-")
    ] == ["agent-spawn-1", "agent-spawn-2"]


def test_codex_reset_closes_unbound_child_once() -> None:
    consumer = CodexConsumer()
    spawn = _model_event(
        [],
        ModelOutput.from_message(
            ChatMessageAssistant(
                content="", tool_calls=[_codex_spawn("spawn-1", "Inspect this.")]
            )
        ),
    )

    consumer.on_pending(spawn)
    consumer.on_complete(spawn)
    consumer.reset()
    consumer.reset()

    assert _span_events(SpanEndEvent) == ["agent-spawn-1"]
