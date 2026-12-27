"""Bridge `ModelEventSink` for Codex CLI sub-agent spans.

The sink opens a span for each `spawn_agent` tool call (a start) and files each
later `ModelEvent` under the agent that made it, by the Codex thread IDs the
bridge copies onto the event's metadata. A call of a thread with no parent
thread is not a sub-agent's (the main agent, Codex's own title request, the
main agent after Codex starts again) and is written at once in the outer span.

A sub-agent's call names its parent's thread. Its first call is matched to a
start that its parent made and whose result returned the name the call
carries: v1 returns an `agent_id`, which is the sub-agent's thread ID; v2
returns the slash-prefixed `task_name`, which the bridge preserves as the raw
`agent_message` recipient of the call. Codex sends that first call before the
parent reads the start's result, so a call that matches nothing yet is held.
A match binds the thread to the agent, and every later call of the thread goes
to that agent's span, also after the span ended.

`reset()` runs between launches of Codex, which resumes the same conversations,
so what is known of each thread and agent stays. It ends the open spans and
writes each call still held, marked as unmatched, so no call is lost.

Codex's bridge-local compaction marker is emitted as a `CompactionEvent`.
"""

from dataclasses import dataclass
from logging import getLogger

from inspect_ai.event import CompactionEvent, InfoEvent, SpanBeginEvent, SpanEndEvent
from inspect_ai.event._model import ModelEvent
from inspect_ai.log import transcript
from inspect_ai.model._chat_message import ChatMessage, ChatMessageTool
from inspect_ai.model._model import ModelEventSink
from inspect_ai.util._span import current_span_id
from pydantic import JsonValue

from .detection import (
    agent_message_recipients,
    completed_agent_keys,
    find_close_targets,
    find_spawned_agents,
    is_aborted_result,
    is_compaction_request,
    spawn_result,
    thread_ids,
)
from .toolview import tool_view

logger = getLogger(__name__)


@dataclass
class _Agent:
    """A sub-agent: the start that opened its span and what Codex said of it."""

    span_id: str
    task_name: str | None
    # thread and Codex session of the call that made the start; None when that
    # call had no thread ID
    thread_id: str | None
    session: str | None
    # the consumer's clock when the call that made the start completed
    started: int
    # the name the start's result gave: a v1 `agent_id` or a v2 `task_name`
    name: str | None = None
    # whether the start's thread read a result for it; a refusal is one too
    resulted: bool = False
    # whether the sub-agent's thread is known: one of its calls matched the start
    bound: bool = False
    open: bool = True


@dataclass(eq=False)
class _Held:
    """A call that matches no start yet; compared by identity, as events are large."""

    event: ModelEvent
    thread_id: str | None
    parent_thread_id: str | None
    # the names the call carries: its recipients, else its own thread ID
    names: list[str]
    # the consumer's clock at the call's completion, if it completed
    completed: int | None = None


class CodexConsumer(ModelEventSink):
    def __init__(self) -> None:
        # start tool_call_id → agent, in span order (reset ends innermost first)
        self._agents: dict[str, _Agent] = {}
        # sub-agent thread ID → the agent it is bound to
        self._threads: dict[str, _Agent] = {}
        # thread ID → main thread ID of its Codex session, from its first call.
        # One lookup of the parent, never a walk: the IDs come from the sandbox.
        self._sessions: dict[str, str] = {}
        self._held: list[_Held] = []
        # Advanced by each callback, to compare a start with a thread.
        self._clock = 0
        # thread ID → the clock at its first call
        self._first_calls: dict[str, int] = {}
        # name → nickname (Codex's friendly per-agent name), for tool views
        self._nicknames: dict[str, str] = {}

    @property
    def outer_span_id(self) -> str | None:
        """Span for main-agent attribution, resolved at emission time.

        Must not be captured once at construction: with checkpointing
        active, the enclosing checkpoint span rotates at each fire and a
        frozen id would pin every event to the first checkpoint.
        """
        return current_span_id()

    def reset(self) -> None:
        """Write what is still held and end the open spans.

        Called between Codex launches and after the last, so the span tree
        stays balanced and no held call is lost. A held call that still matches
        nothing is written in the span it was made under and marked; what it
        started or read may then place another held call.
        """
        self._place_held()
        unmatched: list[_Held] = []
        while self._held:
            held = self._next_unmatched()
            self._held.remove(held)
            self._write_unmatched(held)
            unmatched.append(held)
            self._place_held()
        if unmatched:
            names = sorted({name for held in unmatched for name in held.names})
            data: dict[str, JsonValue] = {
                "unmatched_sub_agents": [*names],
                "model_event_uuids": [held.event.uuid for held in unmatched],
            }
            transcript()._event(InfoEvent(source="codex_cli", data=data))
            logger.warning(
                "Codex sub-agent calls matched no start and were written in the "
                f"span they were made under: {', '.join(names)}"
            )
        for agent in reversed(self._agents.values()):
            if agent.open:
                self._end(agent)

    # ------------------------------------------------------------------
    # ModelEventSink callbacks (called from the bridge)
    # ------------------------------------------------------------------

    def on_pending(self, event: ModelEvent) -> None:
        self._clock += 1
        thread_id, parent_thread_id = thread_ids(event.metadata)
        if thread_id is not None and thread_id not in self._sessions:
            self._first_calls[thread_id] = self._clock
            if parent_thread_id is None:
                self._sessions[thread_id] = thread_id
            else:
                self._sessions[thread_id] = self._sessions.get(
                    parent_thread_id, parent_thread_id
                )
        # A start's result arrives after its sub-agent's first call, so a result
        # read here may place a held call.
        self._read_spawn_results(event.input, thread_id)
        self._place_held()
        completed = completed_agent_keys(event.input)
        session = self._session_of(thread_id)
        for name in completed:
            self._end_agents(name, session)

        if thread_id is not None and parent_thread_id is None:
            event.span_id = self.outer_span_id
            self._write(event)
            return

        recipients = agent_message_recipients(event.input)
        names = sorted(recipients)
        if not names and thread_id is not None:
            names = [thread_id]
        call = _Held(event, thread_id, parent_thread_id, names)
        span_id = self._span_of(call)
        if span_id is not None:
            event.span_id = span_id
            self._write(event)
        elif thread_id is not None or (
            recipients and self._any_open() and not completed
        ):
            # Read now: the outer span can rotate before a held call is written.
            event.span_id = self.outer_span_id
            self._held.append(call)
        else:
            event.span_id = None if self._any_open() else self.outer_span_id
            self._write(event)

    def on_complete(self, event: ModelEvent) -> None:
        self._clock += 1
        for held in self._held:
            if held.event is event:
                held.completed = self._clock
                return
        self._complete_event(event, self._clock)

    # ------------------------------------------------------------------
    # internal
    # ------------------------------------------------------------------

    def _span_of(self, call: _Held) -> str | None:
        """The span the call belongs to, or None while it matches no start.

        A call with no thread ID matches by name alone, among the open agents
        of every session, exactly one. A sub-agent's call goes to the agent its
        thread is bound to; its first call matches a start by name and binds.
        """
        if call.thread_id is None:
            return self._span_by_name_alone(call.names)
        agent = self._threads.get(call.thread_id)
        if agent is None:
            if len(call.names) != 1 or call.parent_thread_id is None:
                return None
            agent = self._start_for(
                call.parent_thread_id, call.names[0], self._first_calls[call.thread_id]
            )
            if agent is None:
                return None
            self._threads[call.thread_id] = agent
            agent.bound = True
        return agent.span_id

    def _span_by_name_alone(self, names: list[str]) -> str | None:
        """The one open agent that the call's single name selects, else None."""
        if len(names) != 1:
            return None
        agents = [a for a in self._agents.values() if a.open and a.name == names[0]]
        return agents[0].span_id if len(agents) == 1 else None

    def _start_for(
        self, parent_thread_id: str, name: str, first_call: int
    ) -> _Agent | None:
        """The start by the parent thread that made the sub-agent `name`, or None.

        `first_call` is the clock at the sub-agent's first call. Codex makes a
        sub-agent from the finished response of its parent, so only a start that
        completed before then can be the one. While a call of the parent that
        completed before then is held, a start in it is not known yet.

        Of several such starts only the newest can be the one, by a rule of Codex
        that the log does not show: a name is given again only when its earlier
        holder can no longer work. Check it again when Codex moves. In
        rust-v0.174.0, `reserve_agent_path` (core/src/agent/registry.rs) refuses a
        name that an agent holds, and only `release_spawned_thread` frees it.

        That start must have returned the name, and no other thread may be bound
        to it. A refused start made no sub-agent and does not count.
        """
        if any(
            held.thread_id == parent_thread_id
            and held.completed is not None
            and held.completed < first_call
            for held in self._held
        ):
            return None
        task_name = name.rsplit("/", 1)[-1]
        starts = [
            agent
            for agent in self._agents.values()
            if agent.thread_id == parent_thread_id
            and agent.started < first_call
            and (
                agent.name == name
                or (not agent.resulted and agent.task_name == task_name)
            )
        ]
        latest = max((agent.started for agent in starts), default=None)
        # One response can hold two starts with the name, and Codex accepts one:
        # the start that returned the name.
        newest = [a for a in starts if a.started == latest and a.name == name]
        if len(newest) != 1 or newest[0].bound:
            return None
        return newest[0]

    def _place_held(self) -> None:
        """Write the oldest held call that matches, until none does.

        A placed call may read results or start agents that let another held
        call match. The search starts over at the oldest each time, so a thread's
        calls stay in order: the call that started an agent goes before the call
        that reads the start's result.
        """
        while True:
            for held in self._held:
                span_id = self._span_of(held)
                if span_id is not None:
                    break
            else:
                return
            self._held.remove(held)
            held.event.span_id = span_id
            self._write_held(held)

    def _write_held(self, held: _Held) -> None:
        # The earlier call that made a start may itself have been held, so the
        # start's result in this call was not read at arrival.
        self._read_spawn_results(held.event.input, held.thread_id)
        self._write(held.event)
        if held.completed is not None:
            self._complete_event(held.event, held.completed)

    def _next_unmatched(self) -> _Held:
        """The held call to write next: the oldest whose parent has no held call.

        A held call of the parent thread may start, or read the result that
        names, the agent the child's call matches, so it goes first. Parent IDs
        come from the sandbox and could form a cycle: then the oldest goes.
        """
        for held in self._held:
            parent = held.parent_thread_id
            if parent is None or all(other.thread_id != parent for other in self._held):
                return held
        return self._held[0]

    def _write_unmatched(self, held: _Held) -> None:
        """Write a held call in the span it was made under, marked unmatched."""
        event = held.event
        self._read_spawn_results(event.input, held.thread_id)
        event.metadata = {
            **(event.metadata or {}),
            "codex_unmatched_sub_agent": held.names,
        }
        # Only this consumer should write the event, but `_event` raises on a
        # second write, and a close must not fail.
        if transcript()._is_resident(event):
            transcript()._event_updated(event)
        else:
            self._write(event)
        if held.completed is not None:
            self._complete_event(event, held.completed)

    def _write(self, event: ModelEvent) -> None:
        if is_compaction_request(event.input):
            transcript()._event(
                CompactionEvent(
                    source="codex_cli",
                    span_id=event.span_id,
                    metadata={"trigger": "auto"},
                )
            )
        transcript()._event(event)

    def _complete_event(self, event: ModelEvent, completed: int) -> None:
        """Process a completed call's output; `completed` is the clock at its completion."""
        msg = event.output.message if event.output else None
        if msg is not None and msg.tool_calls:
            # custom rendering for Codex built-in tools (see toolview.py)
            for tc in msg.tool_calls:
                if tc.view is None:
                    custom = tool_view(tc.function, tc.arguments or {}, self._nicknames)
                    if custom is not None:
                        tc.view = custom

            thread_id, _ = thread_ids(event.metadata)
            session = self._session_of(thread_id)
            # Open each agent before its first call can arrive.
            parent_span_id = event.span_id or self.outer_span_id
            for spawned in find_spawned_agents(msg.tool_calls):
                if spawned.call_id in self._agents:
                    continue  # a start call ID seen again opens no second span
                span_id = f"agent-{spawned.call_id}"
                self._agents[spawned.call_id] = _Agent(
                    span_id=span_id,
                    task_name=spawned.task_name,
                    thread_id=thread_id,
                    session=session,
                    started=completed,
                )
                metadata: dict[str, str] = {"agent_type": spawned.agent_type}
                if spawned.reasoning_effort:
                    metadata["reasoning_effort"] = spawned.reasoning_effort
                transcript()._event(
                    SpanBeginEvent(
                        id=span_id,
                        parent_id=parent_span_id,
                        type="agent",
                        name=spawned.agent_type,
                        metadata=metadata,
                    )
                )

            for target in find_close_targets(msg.tool_calls):
                self._end_agents(target, session)

        transcript()._event_updated(event)

    def _read_spawn_results(
        self, input_messages: list[ChatMessage], thread_id: str | None
    ) -> None:
        """Take each start's result that the thread of the start reads.

        An aborted start has no result: its sub-agent can exist all the same.
        A sub-agent started with its parent's history carries a synthetic
        `aborted` result for its own start, so a result counts only in a call of
        the thread that made the start, or when either has no thread ID.
        """
        for msg in input_messages:
            if not isinstance(msg, ChatMessageTool) or msg.tool_call_id is None:
                continue
            agent = self._agents.get(msg.tool_call_id)
            if agent is None or agent.resulted or is_aborted_result(msg):
                continue
            if (
                agent.thread_id is not None
                and thread_id is not None
                and agent.thread_id != thread_id
            ):
                continue
            agent.resulted = True
            result = spawn_result(msg)
            if result is None:
                continue
            agent.name = result.native_key
            if result.nickname is not None:
                self._nicknames[result.native_key] = result.nickname

    def _session_of(self, thread_id: str | None) -> str | None:
        return self._sessions.get(thread_id) if thread_id is not None else None

    def _any_open(self) -> bool:
        return any(agent.open for agent in self._agents.values())

    def _end_agents(self, name: str, session: str | None) -> None:
        """End the open agents called `name`; a call with a thread ends its session's only."""
        for agent in self._agents.values():
            if (
                agent.open
                and agent.name == name
                and (session is None or agent.session == session)
            ):
                self._end(agent)

    def _end(self, agent: _Agent) -> None:
        agent.open = False
        transcript()._event(SpanEndEvent(id=agent.span_id))
