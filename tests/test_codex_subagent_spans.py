"""Codex multi-agent native-identity span reconstruction.

Multi-Agent V2 uses opaque `task_name` routing keys and encrypted spawn
messages. The consumer opens a generic child span for each `spawn_agent`, then
binds it only after the matching native spawn result returns its routing key.
The raw Responses `agent_message` recipient of a child's first call selects the
child exactly, and each later call follows the child's Codex thread ID. A call
with no thread ID is matched by its recipient alone. Human-readable text and the
model name are never identity signals.

Completion is likewise native: a `FINAL_ANSWER` agent-message envelope reports
the finished author's routing key. The bridge preserves these envelopes in
`ContentText.internal` on each `ChatMessageUser`.

Fixture shapes below are copied from a real gpt-5.6-sol eval log
(codex 0.147.0, 2026-08-07).
"""

import asyncio
from pathlib import Path
from typing import Any

import pytest
from inspect_ai import Task, eval
from inspect_ai._util.content import ContentText
from inspect_ai.dataset import Sample
from inspect_ai.event import InfoEvent, SpanBeginEvent, SpanEndEvent
from inspect_ai.event._model import ModelEvent
from inspect_ai.log import read_eval_log, transcript
from inspect_ai.model import GenerateConfig, ModelOutput, get_model
from inspect_ai.model._chat_message import (
    ChatMessage,
    ChatMessageAssistant,
    ChatMessageTool,
    ChatMessageUser,
)
from inspect_ai.model._model import use_model_event_sink
from inspect_ai.scorer import Score, Scorer, Target, accuracy, scorer
from inspect_ai.solver import Generate, Solver, TaskState, solver
from inspect_ai.tool import ToolCall
from inspect_swe._codex_cli._events import consumer as consumer_module
from inspect_swe._codex_cli._events.consumer import CodexConsumer
from inspect_swe._codex_cli._events.detection import (
    agent_message_recipients,
    completed_agent_keys,
    find_spawned_agents,
    spawn_result,
)
from inspect_swe._util.centaur import reset_recorder_preserving_session_exception

# ---------------------------------------------------------------------------
# fixtures (shapes from a real codex 0.147.0 / gpt-5.6-sol run)
# ---------------------------------------------------------------------------


def _v2_spawn_call(call_id: str, task_name: str) -> ToolCall:
    return ToolCall(
        id=call_id,
        function="spawn_agent",
        arguments={
            "task_name": task_name,
            "fork_turns": "all",
            "message": "gAAAAABqdjXI1bVTsv-encrypted-payload",
        },
    )


def _v1_spawn_call(call_id: str, prompt: str) -> ToolCall:
    return ToolCall(
        id=call_id,
        function="spawn_agent",
        arguments={"agent_type": "explore", "message": prompt},
    )


def _agent_message_user(
    author: str,
    recipient: str,
    message_type: str = "MESSAGE",
    payload: str = "",
    message_id: str = "amsg_fixture",
) -> ChatMessageUser:
    """A ChatMessageUser whose internal payload preserves native identity."""
    envelope = (
        f"Message Type: {message_type}\n"
        f"Task name: {recipient}\n"
        f"Sender: {author}\n"
        f"Payload:\n{payload}"
    )
    raw_item: dict[str, Any] = {
        "type": "agent_message",
        "id": message_id,
        "author": author,
        "recipient": recipient,
        "content": [{"type": "input_text", "text": envelope}],
    }
    return ChatMessageUser(
        content=[
            ContentText(
                text=f"Agent message from {author}:\n{envelope}",
                internal={"agent_message": raw_item},
            )
        ]
    )


def _spawn_result_tool_message(call_id: str, text: str) -> ChatMessageTool:
    return ChatMessageTool(content=text, tool_call_id=call_id, function="spawn_agent")


def _model_event(
    input: list[ChatMessage],
    tool_calls: list[ToolCall] | None = None,
    *,
    metadata: dict[str, object] | None = None,
) -> ModelEvent:
    message = ChatMessageAssistant(content="ok", tool_calls=tool_calls)
    return ModelEvent(
        model="openai/gpt-5.6-sol",
        input=input,
        tools=[],
        tool_choice="auto",
        config=GenerateConfig(),
        output=ModelOutput.from_message(message),
        metadata=metadata,
    )


class _TranscriptStub:
    def __init__(self) -> None:
        self.events: list[Any] = []

    def _is_resident(self, event: Any) -> bool:
        return any(written is event for written in self.events)

    def _event(self, event: Any) -> None:
        self.events.append(event)

    def _event_updated(self, event: Any) -> None:
        pass

    def span_begins(self) -> list[SpanBeginEvent]:
        return [e for e in self.events if isinstance(e, SpanBeginEvent)]

    def span_ends(self) -> list[SpanEndEvent]:
        return [e for e in self.events if isinstance(e, SpanEndEvent)]


def _consumer(monkeypatch: Any) -> tuple[CodexConsumer, _TranscriptStub]:
    stub = _TranscriptStub()
    monkeypatch.setattr(consumer_module, "transcript", lambda: stub)
    return CodexConsumer(), stub


# ---------------------------------------------------------------------------
# 1. detection: V2 spawn calls and results
# ---------------------------------------------------------------------------


def test_find_spawned_agents_defaults_v2_calls_to_generic_type() -> None:
    spawned = find_spawned_agents([_v2_spawn_call("call_1", "write_fizzbuzz")])
    assert len(spawned) == 1
    assert spawned[0].agent_type == "agent"
    assert spawned[0].message == "gAAAAABqdjXI1bVTsv-encrypted-payload"


def test_find_spawned_agents_keeps_v1_agent_type() -> None:
    spawned = find_spawned_agents(
        [_v1_spawn_call("call_1", "write a fizzbuzz program to /tmp/fizzbuzz.py")]
    )
    assert len(spawned) == 1
    assert spawned[0].agent_type == "explore"


def test_spawn_result_parses_v2_task_name_as_native_key() -> None:
    result = spawn_result(
        _spawn_result_tool_message("call_1", '{"task_name":"/root/write_fizzbuzz"}')
    )
    assert result is not None
    assert result.native_key == "/root/write_fizzbuzz"
    assert result.nickname is None


def test_spawn_result_parses_v1_agent_id_as_native_key() -> None:
    result = spawn_result(
        _spawn_result_tool_message(
            "call_1", '{"agent_id":"thread_abc","nickname":"Explorer"}'
        )
    )
    assert result is not None
    assert result.native_key == "thread_abc"
    assert result.nickname == "Explorer"


# ---------------------------------------------------------------------------
# 2. detection: agent_message identity and completion signals
# ---------------------------------------------------------------------------


def test_agent_message_recipients_identifies_requester() -> None:
    input: list[ChatMessage] = [
        _agent_message_user("/root", "/root/write_fizzbuzz"),
        _agent_message_user(
            "/root/write_fizzbuzz/implement_file", "/root/write_fizzbuzz"
        ),
    ]
    assert agent_message_recipients(input) == {"/root/write_fizzbuzz"}


def test_agent_message_recipients_empty_without_agent_messages() -> None:
    assert agent_message_recipients([ChatMessageUser(content="plain task")]) == set()


def test_completed_agent_keys_detects_final_native_handoff() -> None:
    input: list[ChatMessage] = [
        _agent_message_user("/root", "/root/write_primes"),
        _agent_message_user(
            "/root/write_primes", "/root", "FINAL_ANSWER", "primes written"
        ),
    ]
    assert completed_agent_keys(input) == {"/root/write_primes"}


def test_completed_agent_keys_ignores_nonfinal_agent_messages() -> None:
    input: list[ChatMessage] = [
        _agent_message_user("/root/write_primes", "/root", "MESSAGE")
    ]
    assert completed_agent_keys(input) == set()


# 3. consumer: V2 calls retain their generic native tool type
# ---------------------------------------------------------------------------


def test_consumer_uses_generic_span_type_for_v2_calls(monkeypatch: Any) -> None:
    consumer, stub = _consumer(monkeypatch)
    parent = _model_event(
        [ChatMessageUser(content="spawn two agents")],
        tool_calls=[
            _v2_spawn_call("call_fb", "write_fizzbuzz"),
            _v2_spawn_call("call_pr", "write_primes"),
        ],
    )
    consumer.on_complete(parent)

    assert [event.name for event in stub.span_begins()] == ["agent", "agent"]


# 4. consumer: attribution by exact agent-message recipient
# ---------------------------------------------------------------------------


def test_consumer_attributes_subagent_call_by_native_recipient(
    monkeypatch: Any,
) -> None:
    consumer, stub = _consumer(monkeypatch)
    root_metadata: dict[str, object] = {
        "agent_bridge": {"codex": {"thread_id": "thread-root"}}
    }
    parent = _model_event(
        [ChatMessageUser(content="spawn two agents")],
        tool_calls=[
            _v2_spawn_call("call_fb", "write_fizzbuzz"),
            _v2_spawn_call("call_pr", "write_primes"),
        ],
        metadata=root_metadata,
    )
    consumer.on_pending(parent)
    consumer.on_complete(parent)
    fb_span, pr_span = (event.id for event in stub.span_begins())

    bindings = _model_event(
        [
            _spawn_result_tool_message(
                "call_fb", '{"task_name":"/root/write_fizzbuzz"}'
            ),
            _spawn_result_tool_message("call_pr", '{"task_name":"/root/write_primes"}'),
        ],
        metadata=root_metadata,
    )
    consumer.on_pending(bindings)
    consumer.on_complete(bindings)

    fb_call = _model_event([_agent_message_user("/root", "/root/write_fizzbuzz")])
    consumer.on_pending(fb_call)
    assert fb_call.span_id == fb_span

    pr_call = _model_event([_agent_message_user("/root", "/root/write_primes")])
    consumer.on_pending(pr_call)
    assert pr_call.span_id == pr_span

    # The native root identity wins over a child-like inbound message.
    parent_call = _model_event(
        [
            ChatMessageUser(content="spawn two agents"),
            _agent_message_user("/root/write_primes", "/root"),
        ],
        metadata=root_metadata,
    )
    consumer.on_pending(parent_call)
    assert parent_call.span_id is None


def test_consumer_nests_grandchild_span_under_bound_child(monkeypatch: Any) -> None:
    consumer, stub = _consumer(monkeypatch)

    parent = _model_event(
        [ChatMessageUser(content="go")],
        tool_calls=[_v2_spawn_call("call_fb", "write_fizzbuzz")],
    )
    consumer.on_pending(parent)
    consumer.on_complete(parent)
    fb_span = stub.span_begins()[0].id

    binding = _model_event(
        [_spawn_result_tool_message("call_fb", '{"task_name":"/root/write_fizzbuzz"}')]
    )
    consumer.on_pending(binding)
    consumer.on_complete(binding)

    child_call = _model_event(
        [_agent_message_user("/root", "/root/write_fizzbuzz")],
        tool_calls=[_v2_spawn_call("call_impl", "implement_file")],
    )
    consumer.on_pending(child_call)
    consumer.on_complete(child_call)

    impl_begin = stub.span_begins()[1]
    assert impl_begin.name == "agent"
    assert impl_begin.parent_id == fb_span


# 5. consumer: native FINAL_ANSWER handoff closes the child's span
# ---------------------------------------------------------------------------


def test_consumer_closes_span_on_final_native_handoff(monkeypatch: Any) -> None:
    consumer, stub = _consumer(monkeypatch)

    parent = _model_event(
        [ChatMessageUser(content="go")],
        tool_calls=[_v2_spawn_call("call_pr", "write_primes")],
    )
    consumer.on_pending(parent)
    consumer.on_complete(parent)
    pr_span = stub.span_begins()[0].id

    binding = _model_event(
        [_spawn_result_tool_message("call_pr", '{"task_name":"/root/write_primes"}')]
    )
    consumer.on_pending(binding)
    consumer.on_complete(binding)

    child_call = _model_event([_agent_message_user("/root", "/root/write_primes")])
    consumer.on_pending(child_call)
    assert child_call.span_id == pr_span

    completion = _model_event(
        [
            ChatMessageUser(content="go"),
            _agent_message_user(
                "/root/write_primes", "/root", "FINAL_ANSWER", "all primes written"
            ),
        ]
    )
    consumer.on_pending(completion)

    assert [event.id for event in stub.span_ends()] == [pr_span]


# 6. consumer: V1 prompt text cannot infer child identity
# ---------------------------------------------------------------------------


def test_consumer_does_not_infer_v1_child_from_prompt(monkeypatch: Any) -> None:
    consumer, stub = _consumer(monkeypatch)

    prompt = "write a fizzbuzz program and save it to /tmp/fizzbuzz.py"
    parent = _model_event(
        [ChatMessageUser(content="go")],
        tool_calls=[_v1_spawn_call("call_1", prompt)],
    )
    consumer.on_pending(parent)
    consumer.on_complete(parent)
    span = stub.span_begins()[0].id

    # A V1 prompt is prose, not a native identity. It must stay unscoped until
    # an exact native spawn result/recipient join proves the child span.
    child_call = _model_event([ChatMessageUser(content=prompt)])
    consumer.on_pending(child_call)
    assert child_call.span_id is None
    consumer.reset()
    assert [event.id for event in stub.span_ends()] == [span]


def test_codex_centaur_reset_preserves_cancellation_with_buffered_child(
    monkeypatch: Any,
) -> None:
    """A native child awaiting its spawn result cannot replace cancellation."""
    consumer, stub = _consumer(monkeypatch)
    parent = _model_event(
        [ChatMessageUser(content="delegate")],
        tool_calls=[_v2_spawn_call("spawn-1", "write_child_proof")],
    )
    consumer.on_pending(parent)
    consumer.on_complete(parent)

    buffered_child = _model_event(
        [_agent_message_user("/root", "/root/write_child_proof")]
    )
    consumer.on_pending(buffered_child)
    assert buffered_child not in stub.events

    with pytest.raises(asyncio.CancelledError):
        try:
            raise asyncio.CancelledError()
        finally:
            reset_recorder_preserving_session_exception(consumer.reset)

    assert [event.id for event in stub.span_ends()] == ["agent-spawn-1"]


# 7. consumer: Codex names each request's conversation and its parent's
# ---------------------------------------------------------------------------

OUTER = "outer"


class _Codex:
    """Drives a consumer with the calls of Codex conversations."""

    def __init__(self, monkeypatch: Any) -> None:
        self.consumer, self.transcript = _consumer(monkeypatch)
        monkeypatch.setattr(consumer_module, "current_span_id", lambda: OUTER)

    def call(
        self,
        thread: str,
        input: list[ChatMessage],
        *,
        parent: str | None = None,
        spawns: dict[str, str] | None = None,
    ) -> ModelEvent:
        """Make one call. `spawns` maps each start call's ID to a task name."""
        codex = {"thread_id": thread}
        if parent is not None:
            codex |= {"parent_thread_id": parent, "subagent": "collab_spawn"}
        event = _model_event(
            input,
            [_v2_spawn_call(id, name) for id, name in (spawns or {}).items()],
            metadata={"agent_bridge": {"codex": codex}},
        )
        event.span_id = OUTER
        self.consumer.on_pending(event)
        self.consumer.on_complete(event)
        return event

    def written(self) -> list[ModelEvent]:
        return [e for e in self.transcript.events if isinstance(e, ModelEvent)]

    def notes(self) -> list[InfoEvent]:
        return [e for e in self.transcript.events if isinstance(e, InfoEvent)]


def _started(call_id: str, path: str) -> ChatMessageTool:
    return _spawn_result_tool_message(call_id, f'{{"task_name":"{path}"}}')


def _task_for(path: str) -> ChatMessageUser:
    return _agent_message_user("/root", path)


def _answer_of(path: str, to: str = "/root") -> ChatMessageUser:
    return _agent_message_user(path, to, "FINAL_ANSWER", "done")


GO = ChatMessageUser(content="go")


def test_title_request_first_and_message_to_the_main_agent(monkeypatch: Any) -> None:
    codex = _Codex(monkeypatch)
    title = codex.call("title", [ChatMessageUser(content="name this task")])
    first = codex.call("main", [GO], spawns={"call_a": "a"})
    # Codex sends a sub-agent's first call before it returns the start's result.
    a_early = codex.call("a", [_task_for("/root/a")], parent="main")
    second = codex.call("main", [GO, _started("call_a", "/root/a")])
    a_late = codex.call("a", [_task_for("/root/a")], parent="main")
    history: list[ChatMessage] = [
        GO,
        _started("call_a", "/root/a"),
        _agent_message_user("/root/a", "/root"),
    ]
    messaged = codex.call("main", history, spawns={"call_b": "b"})
    b = codex.call("b", [_task_for("/root/b")], parent="main")
    last = codex.call("main", [*history, _started("call_b", "/root/b")])

    written_before_close = codex.written()
    codex.consumer.reset()

    assert written_before_close == [
        *(title, first, a_early, second, a_late, messaged),
        *(b, last),
    ]
    assert codex.written() == written_before_close
    assert codex.notes() == []
    assert [title.span_id, first.span_id, second.span_id] == [OUTER] * 3
    assert [messaged.span_id, last.span_id] == [OUTER] * 2
    assert [a_early.span_id, a_late.span_id] == ["agent-call_a"] * 2
    assert b.span_id == "agent-call_b"


def test_codex_started_again_reuses_a_sub_agent_name(monkeypatch: Any) -> None:
    codex = _Codex(monkeypatch)
    codex.call("main-1", [GO], spawns={"call_1": "config"})
    codex.call("main-1", [GO, _started("call_1", "/root/config")])
    first = codex.call("config-1", [_task_for("/root/config")], parent="main-1")

    history: list[ChatMessage] = [GO, _started("call_2", "/root/config")]
    codex.call("main-2", [GO], spawns={"call_2": "config"})
    second_early = codex.call("config-2", [_task_for("/root/config")], parent="main-2")
    codex.call("main-2", history)
    second = codex.call("config-2", [_task_for("/root/config")], parent="main-2")
    answered = codex.call("main-2", [*history, _answer_of("/root/config")])

    ended_before_close = [e.id for e in codex.transcript.span_ends()]
    codex.consumer.reset()

    assert ended_before_close == ["agent-call_2"]
    assert [e.id for e in codex.transcript.span_ends()] == [
        "agent-call_2",
        "agent-call_1",
    ]
    assert codex.notes() == []
    assert first.span_id == "agent-call_1"
    assert [second_early.span_id, second.span_id] == ["agent-call_2"] * 2
    assert answered.span_id == OUTER


def test_sub_agent_works_again_after_its_final_answer(monkeypatch: Any) -> None:
    codex = _Codex(monkeypatch)
    history: list[ChatMessage] = [
        GO,
        _started("call_a", "/root/a"),
        _started("call_b", "/root/b"),
    ]
    codex.call("main", [GO], spawns={"call_a": "a", "call_b": "b"})
    codex.call("main", history)
    codex.call("a", [_task_for("/root/a")], parent="main")
    b = codex.call("b", [_task_for("/root/b")], parent="main")
    codex.call("main", [*history, _answer_of("/root/a")])
    assert [e.id for e in codex.transcript.span_ends()] == ["agent-call_a"]

    again = codex.call("a", [_task_for("/root/a"), _task_for("/root/a")], parent="main")
    codex.consumer.reset()

    assert codex.notes() == []
    assert again.span_id == "agent-call_a"
    assert b.span_id == "agent-call_b"
    assert sum(event is again for event in codex.written()) == 1


def test_call_with_no_matching_start_is_written_once_and_marked(
    monkeypatch: Any, caplog: pytest.LogCaptureFixture
) -> None:
    codex = _Codex(monkeypatch)
    codex.call("main", [GO], spawns={"call_a": "a"})
    codex.call("main", [GO, _started("call_a", "/root/a")])
    a = codex.call("a", [_task_for("/root/a")], parent="main")
    ghost = codex.call("ghost", [_task_for("/root/ghost")], parent="main")

    codex.consumer.reset()

    assert sum(event is ghost for event in codex.written()) == 1
    assert ghost.span_id == OUTER
    assert ghost.metadata is not None
    assert ghost.metadata["codex_unmatched_sub_agent"] == ["/root/ghost"]
    assert "agent_bridge" in ghost.metadata
    (note,) = codex.notes()
    assert note.source == "codex_cli"
    assert note.data == {
        "unmatched_sub_agents": ["/root/ghost"],
        "model_event_uuids": [ghost.uuid],
    }
    assert "/root/ghost" in caplog.text
    assert a.metadata is not None
    assert "codex_unmatched_sub_agent" not in a.metadata
    assert [e.id for e in codex.transcript.span_ends()] == ["agent-call_a"]


@pytest.mark.parametrize("already", ["unknown", "updated", "written"])
def test_sample_keeps_its_score_when_a_call_stays_unmatched(
    already: str, tmp_path: Path
) -> None:
    """`already` is what another writer did to the held call before the close.

    The bridge updates a held call in the transcript. Nothing writes one today.
    """
    held_uuids: list[str | None] = []

    class Consumer(CodexConsumer):
        def on_complete(self, event: ModelEvent) -> None:
            super().on_complete(event)
            if agent_message_recipients(event.input):
                held_uuids.append(event.uuid)
                if already == "updated":
                    transcript()._event_updated(event)
                elif already == "written":
                    transcript()._event(event)

    @solver
    def codex_session() -> Solver:
        async def solve(state: TaskState, generate: Generate) -> TaskState:
            consumer = Consumer()
            try:
                with use_model_event_sink(consumer):
                    await get_model().generate([GO])
                    await get_model().generate([_task_for("/root/ghost")])
            finally:
                reset_recorder_preserving_session_exception(consumer.reset)
            return state

        return solve

    @scorer(metrics=[accuracy()])
    def judged() -> Scorer:
        async def score(state: TaskState, target: Target) -> Score:
            return Score(value=1)

        return score

    start = ChatMessageAssistant(content="", tool_calls=[_v2_spawn_call("call_a", "a")])
    (log,) = eval(
        Task(dataset=[Sample(input="go")], solver=codex_session(), scorer=judged()),
        model=get_model(
            "mockllm/model",
            custom_outputs=[
                ModelOutput.from_message(start),
                ModelOutput.from_content("mockllm/model", "the held reply"),
            ],
        ),
        log_dir=str(tmp_path),
        display="none",
    )
    stored = read_eval_log(log.location, resolve_attachments=True)

    assert stored.error is None
    assert stored.status == "success"
    assert stored.samples is not None
    (sample,) = stored.samples
    assert sample.error is None
    assert sample.scores is not None
    assert sample.scores["judged"].value == 1
    calls = [event for event in sample.events if isinstance(event, ModelEvent)]
    assert [call.output.completion for call in calls] == ["", "the held reply"]
    held = calls[1]
    assert [held.uuid] == held_uuids
    assert held.metadata == {"codex_unmatched_sub_agent": ["/root/ghost"]}
    assert not held.pending
    notes = [event for event in sample.events if isinstance(event, InfoEvent)]
    assert [note.data for note in notes if note.source == "codex_cli"] == [
        {
            "unmatched_sub_agents": ["/root/ghost"],
            "model_event_uuids": held_uuids,
        }
    ]


def test_nested_sub_agent_and_a_compacted_one(monkeypatch: Any) -> None:
    codex = _Codex(monkeypatch)
    codex.call("main", [GO], spawns={"call_a": "a"})
    codex.call("main", [GO, _started("call_a", "/root/a")])
    task = _task_for("/root/a")
    a_first = codex.call("a", [task], parent="main", spawns={"call_b": "b"})
    b_early = codex.call("b", [_agent_message_user("/root/a", "/root/a/b")], parent="a")
    a_second = codex.call("a", [task, _started("call_b", "/root/a/b")], parent="main")
    # Compaction replaces the history, so the next call names no agent.
    a_compacted = codex.call(
        "a", [ChatMessageUser(content="summary of the work so far")], parent="main"
    )
    b_late = codex.call("b", [ChatMessageUser(content="summary")], parent="a")
    # Any agent of a Codex session can report that another one finished.
    codex.call("main", [GO, _answer_of("/root/a/b", "/root/a")])
    codex.consumer.reset()

    assert codex.notes() == []
    a_calls = [a_first, a_second, a_compacted]
    assert [call.span_id for call in a_calls] == ["agent-call_a"] * 3
    assert [b_early.span_id, b_late.span_id] == ["agent-call_b"] * 2
    b_begin = codex.transcript.span_begins()[1]
    assert (b_begin.id, b_begin.parent_id) == ("agent-call_b", "agent-call_a")
    assert [e.id for e in codex.transcript.span_ends()] == [
        "agent-call_b",
        "agent-call_a",
    ]


# 8. consumer: cases that the calls of one conversation settle for another
# ---------------------------------------------------------------------------


def test_sub_agent_of_an_unmatched_call_keeps_its_own_span(monkeypatch: Any) -> None:
    codex = _Codex(monkeypatch)
    task = _task_for("/root/ghost")
    b_task = _agent_message_user("/root/ghost", "/root/ghost/b")
    first = codex.call("ghost", [task], parent="main", spawns={"call_b": "b"})
    b_call = codex.call("b", [b_task], parent="ghost")
    second = codex.call(
        "ghost", [task, _started("call_b", "/root/ghost/b")], parent="main"
    )

    codex.consumer.reset()

    assert codex.written() == [first, second, b_call]
    assert [first.span_id, second.span_id] == [OUTER] * 2
    assert b_call.span_id == "agent-call_b"
    (note,) = codex.notes()
    assert note.data == {
        "unmatched_sub_agents": ["/root/ghost"],
        "model_event_uuids": [first.uuid, second.uuid],
    }


def test_name_given_again_in_one_conversation(monkeypatch: Any) -> None:
    """Codex resumed a conversation whose first `a` made no call before it ended."""
    codex = _Codex(monkeypatch)
    history: list[ChatMessage] = [GO, _started("call_1", "/root/a")]
    codex.call("main", [GO], spawns={"call_1": "a"})
    codex.call("main", history)
    codex.call("main", history, spawns={"call_2": "a"})
    early = codex.call("a-2", [_task_for("/root/a")], parent="main")
    codex.call("main", [*history, _started("call_2", "/root/a")])
    late = codex.call("a-2", [_task_for("/root/a")], parent="main")
    codex.consumer.reset()

    assert codex.notes() == []
    assert [early.span_id, late.span_id] == ["agent-call_2"] * 2


def test_name_given_again_after_an_unanswered_start(monkeypatch: Any) -> None:
    """Codex closed before `main` read the first start's result, and was resumed."""
    codex = _Codex(monkeypatch)
    codex.call("main", [GO], spawns={"call_1": "a"})
    lost = codex.call("a-1", [_task_for("/root/a")], parent="main")
    codex.call("main", [GO], spawns={"call_2": "a"})
    codex.call("main", [GO, _started("call_2", "/root/a")])
    a = codex.call("a-2", [_task_for("/root/a")], parent="main")
    codex.consumer.reset()

    assert a.span_id == "agent-call_2"
    assert lost.span_id == OUTER
    (note,) = codex.notes()
    assert note.data == {
        "unmatched_sub_agents": ["/root/a"],
        "model_event_uuids": [lost.uuid],
    }


def test_held_calls_of_three_generations_are_placed_in_order(monkeypatch: Any) -> None:
    codex = _Codex(monkeypatch)
    a_task = _task_for("/root/a")
    b_task = _agent_message_user("/root/a", "/root/a/b")
    c_task = _agent_message_user("/root/a/b", "/root/a/b/c")
    codex.call("main", [GO], spawns={"call_a": "a"})
    a_first = codex.call("a", [a_task], parent="main", spawns={"call_b": "b"})
    b_first = codex.call("b", [b_task], parent="a", spawns={"call_c": "c"})
    a_second = codex.call("a", [a_task, _started("call_b", "/root/a/b")], parent="main")
    b_second = codex.call("b", [b_task, _started("call_c", "/root/a/b/c")], parent="a")
    c = codex.call("c", [c_task], parent="b")
    last = codex.call("main", [GO, _started("call_a", "/root/a")])

    assert codex.written()[1:] == [a_first, a_second, b_first, b_second, c, last]
    assert [a_first.span_id, a_second.span_id] == ["agent-call_a"] * 2
    assert [b_first.span_id, b_second.span_id] == ["agent-call_b"] * 2
    assert c.span_id == "agent-call_c"


def test_refused_second_start_does_not_hold_the_first(monkeypatch: Any) -> None:
    codex = _Codex(monkeypatch)
    refused = _spawn_result_tool_message(
        "call_2", "collab spawn failed: agent path `/root/a` already exists"
    )
    codex.call("main", [GO], spawns={"call_1": "a", "call_2": "a"})
    codex.call("main", [GO, _started("call_1", "/root/a"), refused])
    a = codex.call("a", [_task_for("/root/a")], parent="main")

    assert a in codex.written()
    assert a.span_id == "agent-call_1"


def test_v1_sub_agent_is_named_by_its_conversation(monkeypatch: Any) -> None:
    codex = _Codex(monkeypatch)
    codex.call("main", [GO], spawns={"call_a": "ignored"})
    early = codex.call("thread-a", [GO], parent="main")
    result = _spawn_result_tool_message("call_a", '{"agent_id":"thread-a"}')
    codex.call("main", [GO, result])
    late = codex.call("thread-a", [GO], parent="main")
    codex.consumer.reset()

    assert codex.notes() == []
    assert [early.span_id, late.span_id] == ["agent-call_a"] * 2


def test_sub_agent_goes_on_after_codex_is_launched_again(monkeypatch: Any) -> None:
    """`reset()` runs between launches, and Codex resumes the same conversations."""
    codex = _Codex(monkeypatch)
    codex.call("main", [GO], spawns={"call_a": "a"})
    codex.call("main", [GO, _started("call_a", "/root/a")])
    codex.call("a", [_task_for("/root/a")], parent="main")
    codex.consumer.reset()

    again = codex.call("a", [_task_for("/root/a")], parent="main")
    codex.consumer.reset()

    assert codex.notes() == []
    assert again.span_id == "agent-call_a"
    assert [e.id for e in codex.transcript.span_ends()] == ["agent-call_a"]


@pytest.mark.parametrize("closes", [1, 2])
def test_name_given_again_by_a_held_parent(monkeypatch: Any, closes: int) -> None:
    """A sub-agent whose own calls are held starts `b` twice; the first `b` made no call.

    The second `b` must not be filed under the first one's start.
    """
    codex = _Codex(monkeypatch)
    task = _task_for("/root/p")
    history: list[ChatMessage] = [task, _started("call_1", "/root/p/b")]
    # `main` never reads the result of this start, so every call of `p` is held.
    codex.call("main", [GO], spawns={"call_p": "p"})
    codex.call("p", [task], parent="main", spawns={"call_1": "b"})
    codex.call("p", history, parent="main")
    if closes == 2:
        codex.consumer.reset()
    codex.call("p", history, parent="main", spawns={"call_2": "b"})
    b_task = _agent_message_user("/root/p", "/root/p/b")
    b = codex.call("b-2", [b_task], parent="p")
    codex.call("p", [*history, _started("call_2", "/root/p/b")], parent="main")
    codex.consumer.reset()

    assert b.span_id == "agent-call_2"


@pytest.mark.parametrize("output", ["aborted", "aborted by user after 0.4s"])
def test_aborted_start_can_have_made_its_sub_agent(
    monkeypatch: Any, output: str
) -> None:
    """The operator stopped the main agent while it started a second `a`."""
    codex = _Codex(monkeypatch)
    history: list[ChatMessage] = [GO, _started("call_1", "/root/a")]
    codex.call("main", [GO], spawns={"call_1": "a"})
    codex.call("main", history, spawns={"call_2": "a"})
    aborted = _spawn_result_tool_message("call_2", output)
    codex.call("main", [*history, aborted])
    a = codex.call("a-2", [_task_for("/root/a")], parent="main")
    codex.consumer.reset()

    assert a.span_id == OUTER
    (note,) = codex.notes()
    assert note.data == {
        "unmatched_sub_agents": ["/root/a"],
        "model_event_uuids": [a.uuid],
    }


@pytest.mark.parametrize("relaunch", [True, False])
def test_unanswered_sub_agent_does_not_take_a_later_start(
    monkeypatch: Any, relaunch: bool
) -> None:
    codex = _Codex(monkeypatch)
    codex.call("main", [GO], spawns={"call_1": "a"})
    first = codex.call("a-1", [_task_for("/root/a")], parent="main")
    if relaunch:
        codex.consumer.reset()
    codex.call("main", [GO], spawns={"call_2": "a"})
    codex.call("main", [GO, _started("call_2", "/root/a")])
    again = codex.call("a-1", [_task_for("/root/a")], parent="main")
    second = codex.call("a-2", [_task_for("/root/a")], parent="main")
    codex.consumer.reset()

    assert [first.span_id, again.span_id] == [OUTER] * 2
    assert second.span_id == "agent-call_2"


def test_one_response_starts_a_name_twice_and_one_start_is_aborted(
    monkeypatch: Any,
) -> None:
    """The start that returned the name holds it, so Codex refused the other."""
    codex = _Codex(monkeypatch)
    aborted = _spawn_result_tool_message("call_2", "aborted by user after 0.4s")
    codex.call("main", [GO], spawns={"call_1": "a", "call_2": "a"})
    codex.call("main", [GO, _started("call_1", "/root/a"), aborted])
    a = codex.call("a", [_task_for("/root/a")], parent="main")
    codex.consumer.reset()

    assert codex.notes() == []
    assert a.span_id == "agent-call_1"
