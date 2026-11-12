Claude Code 2.1.337 session files, captured against a scripted local model
server (two fork capture kits). No real model, credential or task content.

Each directory is one capture: the main conversation `<session>.jsonl`, every
`<session>/subagents/agent-*.jsonl` and `agent-*.meta.json`, and `calls.jsonl`,
one row per model call in order: `id` is the reply's message id, `aid` the agent
that made it (`root` is the main conversation), `k` null marks a side call (the
session title), `ids` the tool_use ids whose results are in the request.

Transform from the raw capture: only the record types the consumer reads are
kept (`user`, `assistant`, `system`, `fork-context-ref`), strings longer than
200 characters are cut, and the working directory reads `/workspace`. No ID, no
other field the consumer reads and no metadata byte changed; the metadata files
keep their missing final newline.

Capture                  Command (first or second kit)             Plan file
two_forks_background     irun.py i1 p2.json <port>                 p2.json
two_forks_foreground     run.sh p2 p2.json <port>                  p2.json
fork_of_nested           run.sh p4 p4.json <port>                  p4.json
plain_nested_foreground  run.sh p5 p5.json <port>                  p5.json
call_in_flight           irun_slow.py slow p2.json <port>          p2.json
tool_running             irun_snap.py mid midtool.json <port>      midtool.json
compacted_source         irun_snap.py comp2 compact.json <port>    compact.json
fork_of_main             irun_snap.py rootfork rootfork.json <port> rootfork.json

`run.sh` is `claude -p`: nested subagents run in the foreground. `irun*.py` drive
the interactive terminal: nested subagents run in the background. `irun_slow.py`
holds each fork's model calls for 3 s. `irun_snap.py` copies the session files
each second into `snap/<n>/`, each with the `calls.jsonl` made so far:
`tool_running/snap/10` is just after the fork started (its transcript does not
exist yet) and `snap/14` is while the fork runs an 8 s tool.

Shapes: two_forks_background launches name the agent in `toolUseResult`, and a
fork asks for one more fork, which is refused. two_forks_foreground launches do
not name the agent. fork_of_nested is subagent > plain subagent > fork.
plain_nested_foreground has no fork. compacted_source compacts the subagent's
history before it forks; the compaction's own call (msg_a1_9) is in no session
file. fork_of_main opens with `fork-context-ref` and its metadata has no
`parentAgentId`.

two_forks_unattended is one subagent whose single reply launches two forks, under
`claude -p go --output-format stream-json --verbose` with no
CLAUDE_CODE_FORK_SUBAGENT. `stdout.jsonl` is that run's stdout: `record` is the
line, `after` the number of model calls that had completed when it was printed.
Only its `user` and `assistant` lines are kept.
Its `calls.jsonl` `ids` are the tool results in each request.

one_fork_unattended (one subagent, one fork) and compacted_main_unattended (the
main conversation compacts its history, then starts a subagent with two forks) are
the same kind of run, with the same files. The second one's stdout also keeps its
`compact_boundary` line. It ran with CLAUDE_CODE_AUTO_COMPACT_WINDOW=100000 and
CLAUDE_AUTOCOMPACT_PCT_OVERRIDE=50. Both set CLAUDE_CODE_FORK_SUBAGENT=1.
