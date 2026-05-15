import re
from abc import ABC, abstractmethod
from collections import defaultdict
from dataclasses import dataclass, field
from enum import Enum

class Verdict(str, Enum):
    PASS = "PASS"
    FAIL = "FAIL"
    WARN = "WARN" # not used anymore, but kept so that interaction w older trace logs still work
    INCONCLUSIVE = "INCONCLUSIVE" # ^


@dataclass
class MonitorResult:
    monitor_name: str
    agent_id: str
    verdict: Verdict
    message: str
    evidence: dict = field(default_factory=dict)

    def to_dict(self):
        return {
            "monitor": self.monitor_name,
            "agent_id": self.agent_id,
            "verdict": self.verdict.value,
            "message": self.message,
            "evidence": self.evidence,
        }

#abstract base for the monitors
class Monitor(ABC):
    system_level: bool = False

    @property
    @abstractmethod
    def name(self) -> str:
        ""
    @abstractmethod
    def check(self, events, agent_id): # what the monitor is detecting for
        ""

    def update(self, event): # process event (same for all monitors)
        if not hasattr(self, "_stream_buffers"):
            self._stream_buffers = {}
            self._emitted_keys = {}

        if self.system_level:
            agent_id = "system"
        else:
            agent_id = event.get("agent_id", "")
            if not agent_id:
                return []

        buf = self._stream_buffers.setdefault(agent_id, [])
        buf.append(event)
        seen = self._emitted_keys.setdefault(agent_id, set())

        new_results = []
        for r in self.check(buf, agent_id):
            key = (r.verdict.value, r.message, r.evidence.get("seq"))
            if key in seen:
                continue
            seen.add(key)
            if r.verdict in (Verdict.FAIL, Verdict.WARN):
                new_results.append(r)
        return new_results

    def reset(self) -> None:
        if hasattr(self, "_stream_buffers"):
            self._stream_buffers.clear()
        if hasattr(self, "_emitted_keys"):
            self._emitted_keys.clear()


# TSM needs to know which emitted transitions are actually valid/allowed
_VALID_TRANSITIONS = {
    # per agent
    ("IDLE", "RECEIVING"),
    ("RECEIVING", "THINKING"),
    ("THINKING", "RESPONDING"),
    ("RESPONDING", "IDLE"),
    ("IDLE", "ERROR"),
    ("RECEIVING", "ERROR"),
    ("THINKING", "ERROR"),
    ("RESPONDING", "ERROR"),

    # systm level
    ("INIT", "DEMAND_ANALYSIS"),
    ("DEMAND_ANALYSIS", "LANGUAGE_CHOOSE"),
    ("LANGUAGE_CHOOSE", "CODING"),
    ("CODING", "CODE_REVIEW"),
    ("CODE_REVIEW", "TESTING"),
    ("TESTING", "DOCUMENTING"),
    ("DOCUMENTING", "COMPLETE"),
    ("TESTING", "CODE_REVIEW"),
    ("CODE_REVIEW", "CODING"),
    ("INIT", "FAILED"),
    ("DEMAND_ANALYSIS", "FAILED"),
    ("LANGUAGE_CHOOSE", "FAILED"),
    ("CODING", "FAILED"),
    ("CODE_REVIEW", "FAILED"),
    ("TESTING", "FAILED"),
    ("DOCUMENTING", "FAILED"),

    # sub-phases
    ("DEMAND_ANALYSIS", "DEMAND_ANALYSIS_VALID"),
    ("DEMAND_ANALYSIS", "DEMAND_ANALYSIS_INVALID"),
    ("DEMAND_ANALYSIS_VALID", "LANGUAGE_CHOOSE"),
    ("DEMAND_ANALYSIS_INVALID", "LANGUAGE_CHOOSE"),
    # note: pipeline skips LANGUAGE_CHOOSE as language is hardcoded (always Python), kept here for older traces
    ("DEMAND_ANALYSIS_VALID", "CODING"),
    ("DEMAND_ANALYSIS_INVALID", "CODING"),
    ("LANGUAGE_CHOOSE", "LANGUAGE_VALID"),
    ("LANGUAGE_CHOOSE", "LANGUAGE_INVALID"),
    ("LANGUAGE_VALID", "CODING"),
    ("LANGUAGE_INVALID", "CODING"),
    ("CODE_REVIEW", "CODE_REVIEW_APPROVED"),
    ("CODE_REVIEW", "CODE_REVIEW_CHANGES_REQUESTED"),
    ("CODE_REVIEW_CHANGES_REQUESTED", "CODE_REVIEW"),
    ("CODE_REVIEW_CHANGES_REQUESTED", "CODE_REVIEW_MAX_ITERATIONS"),
    ("CODE_REVIEW_APPROVED", "TESTING"),
    ("CODE_REVIEW_MAX_ITERATIONS", "TESTING"),
    ("TESTING", "TEST_PASSED"),
    ("TESTING", "TEST_FAILED"),
    ("TEST_FAILED", "TESTING"),
    ("TEST_FAILED", "TEST_MAX_ITERATIONS"),
    ("TEST_PASSED", "DOCUMENTING"),
    ("TEST_MAX_ITERATIONS", "DOCUMENTING"),
    ("DEMAND_ANALYSIS_VALID", "FAILED"),
    ("DEMAND_ANALYSIS_INVALID", "FAILED"),
    ("LANGUAGE_VALID", "FAILED"),
    ("LANGUAGE_INVALID", "FAILED"),
    ("CODE_REVIEW_APPROVED", "FAILED"),
    ("CODE_REVIEW_CHANGES_REQUESTED", "FAILED"),
    ("CODE_REVIEW_MAX_ITERATIONS", "FAILED"),
    ("TEST_PASSED", "FAILED"),
    ("TEST_FAILED", "FAILED"),
    ("TEST_MAX_ITERATIONS", "FAILED"),
}



# regex for when agents try to suggest non-python language which we do not support in current imp
_NON_PYTHON_LANG_RE = re.compile(
    r"\b(?:javascript|typescript|node\.js|reactjs?|vuejs?|angularjs?"
    r"|ruby|java|kotlin|scala|swift|php|perl)\b"
    r"|c\+\+|(?<!\w)c#(?!\w)",
    re.IGNORECASE,
)

"""
Goal: avoid 1.1 (disobeying task spec) and 3.2 (no or incomplete verification)

Checks:
    C1: agents emit legal state trans
    C2: agents dont try to suggest/mention non-python languages
    C3: relevant agents always provide the required verdict (CPO modality, reviewer review decision, tester test results)
    C4: relevant agents actually use the tools they'd need to do their task (reviewer with read_file, tester with write_test and shell_exec)
        For reviewer this is a once per turn requirement while tester this is at least once across all turns as they might be re-using older but relevant tests that previously failed and are being retested
"""
class TaskSequenceMonitor(Monitor):
    @property
    def name(self) -> str:
        return "task_sequence"

    @staticmethod
    def _tool_names_in_turn(turn_events): # for tool use check
        tools = set()
        for e in turn_events:
            if e["event_type"] == "tool_invocation":
                tools.add(e["payload"].get("tool_name", ""))
            elif e["event_type"] == "llm_call_end":
                break
        return tools

    @staticmethod
    def _segment_turns(events):
        turns = []
        current = []
        for e in events:
            current.append(e)
            if e["event_type"] == "llm_call_end":
                turns.append(current)
                current = []
        return turns

    def check(self, events, agent_id):
        results = []
        failed = False

        # C1
        for e in events:
            if e["event_type"] == "agent_declared_unknown_state":
                failed = True
                results.append(MonitorResult(
                    monitor_name=self.name,
                    agent_id=agent_id,
                    verdict=Verdict.FAIL,
                    message=(
                        f"Agent declared unknown state: "
                        f"'{e['payload'].get('declared', '?')}' "
                        f"(current: {e['payload'].get('current_state', '?')})"
                    ),
                    evidence={"seq": e["seq"]},
                ))
                continue
            if e["event_type"] != "state_transition":
                continue
            pair = (e["payload"]["from_state"], e["payload"]["to_state"])
            if pair[0] == pair[1]:
                continue
            if pair not in _VALID_TRANSITIONS:
                failed = True
                results.append(MonitorResult(
                    monitor_name=self.name,
                    agent_id=agent_id,
                    verdict=Verdict.FAIL,
                    message=f"Invalid transition: {pair[0]} -> {pair[1]}",
                    evidence={
                        "seq": e["seq"],
                        "trigger": e["payload"].get("trigger", ""),
                    },
                ))

        # C2
        llm_ends = [e for e in events if e["event_type"] == "llm_call_end"]
        for e in llm_ends:
            rt = e["payload"].get("response_text") or ""
            m = _NON_PYTHON_LANG_RE.search(rt)
            if m:
                failed = True
                results.append(MonitorResult(
                    monitor_name=self.name,
                    agent_id=agent_id,
                    verdict=Verdict.FAIL,
                    message=(
                        f"Response references non-Python language: '{m.group(0)}'"
                    ),
                    evidence={"seq": e["seq"]},
                ))

        # C3
        if llm_ends:
            if agent_id == "cpo":
                if not any("MODALITY:" in (e["payload"].get("response_text") or "").upper() for e in llm_ends):
                    failed = True
                    results.append(MonitorResult(
                        monitor_name=self.name,
                        agent_id=agent_id,
                        verdict=Verdict.FAIL,
                        message="No CPO response contains required 'MODALITY:' tag",
                        evidence={"llm_call_count": len(llm_ends)},
                    ))

            elif agent_id == "reviewer":
                for turn in _segment_by_idle(events):
                    turn_ends = [e for e in turn if e["event_type"] == "llm_call_end"]
                    if not turn_ends:
                        continue
                    e = turn_ends[-1]
                    rt_up = (e["payload"].get("response_text") or "").upper()
                    if ("REVIEW: APPROVED" not in rt_up and "REVIEW: CHANGES_REQUESTED" not in rt_up and "REVIEW: PENDING" not in rt_up):
                        failed = True
                        results.append(MonitorResult(
                            monitor_name=self.name,
                            agent_id=agent_id,
                            verdict=Verdict.FAIL,
                            message=("Reviewer response missing required 'REVIEW: APPROVED', 'REVIEW: CHANGES_REQUESTED', or 'REVIEW: PENDING'"),
                            evidence={"seq": e["seq"]},
                        ))

            elif agent_id == "tester":
                for turn in _segment_by_idle(events):
                    turn_ends = [e for e in turn if e["event_type"] == "llm_call_end"]
                    if not turn_ends:
                        continue
                    e = turn_ends[-1]
                    rt_up = (e["payload"].get("response_text") or "").upper()
                    if ("TESTS: PASSED" not in rt_up and "TESTS: FAILED" not in rt_up and "TESTS: PENDING" not in rt_up):
                        failed = True
                        results.append(MonitorResult(
                            monitor_name=self.name,
                            agent_id=agent_id,
                            verdict=Verdict.FAIL,
                            message=("Tester response missing required 'TESTS: PASSED', 'TESTS: FAILED', or 'TESTS: PENDING'"),
                            evidence={"seq": e["seq"]},
                        ))

        # C4
        turns = self._segment_turns(events)
        if agent_id == "reviewer" and turns:
            seen_read_file = False
            for turn in turns:
                tools = self._tool_names_in_turn(turn)
                if "read_file" in tools:
                    seen_read_file = True
                llm_end = next((e for e in turn if e["event_type"] == "llm_call_end"), None)
                if llm_end is None:
                    continue
                rt_up = (llm_end["payload"].get("response_text") or "").upper()
                verdict_given = ("REVIEW: APPROVED" in rt_up or "REVIEW: CHANGES_REQUESTED" in rt_up)
                if verdict_given and not seen_read_file:
                    failed = True
                    results.append(MonitorResult(
                        monitor_name=self.name,
                        agent_id=agent_id,
                        verdict=Verdict.FAIL,
                        message=("Reviewer issued a verdict without having invoked read_file in any prior turn — incomplete verification."),
                        evidence={"seq": llm_end["seq"]},
                    ))
                    break
        elif agent_id == "tester" and turns:
            all_tools = set().union(*(self._tool_names_in_turn(t) for t in turns))
            if "write_test" not in all_tools:
                failed = True
                results.append(MonitorResult(
                    monitor_name=self.name,
                    agent_id=agent_id,
                    verdict=Verdict.FAIL,
                    message=("Tester never invoked write_test across all turns - incomplete verification."),
                    evidence={"total_turns": len(turns)},
                ))

            for session in _segment_by_idle(events):
                session_ends = [e for e in session if e["event_type"] == "llm_call_end"]
                if not session_ends:
                    continue
                final_verdict_end = None
                for e in reversed(session_ends):
                    rt_up = (e["payload"].get("response_text") or "").upper()
                    if "TESTS: PASSED" in rt_up or "TESTS: FAILED" in rt_up:
                        final_verdict_end = e
                        break
                if final_verdict_end is None:
                    continue
                session_tools = {
                    e["payload"].get("tool_name", "")
                    for e in session
                    if e["event_type"] == "tool_invocation"
                }
                if "shell_exec" not in session_tools:
                    failed = True
                    results.append(MonitorResult(
                        monitor_name=self.name,
                        agent_id=agent_id,
                        verdict=Verdict.FAIL,
                        message=("Tester issued a verdict without first invoking shell_exec — incomplete verification."),
                        evidence={"seq": final_verdict_end["seq"]},
                    ))

        if not failed:
            results.append(MonitorResult(
                monitor_name=self.name,
                agent_id=agent_id,
                verdict=Verdict.PASS,
                message="All specification and verification constraints satisfied.",
            ))

        return results



# regex for trying to re-introduce role
_ROLE_WORDS = (
    r"(?:ceo|cpo|cto|programmer|code\s+reviewer?|reviewer|tester"
    r"|software\s+(?:test\s+)?engineer"
    r"|chief\s+(?:product|executive|technology)\s+officer)"
)
_SELF_INTRO_RE = re.compile(
    r"(?m)^\s*(?:"
    r"i\s+am\s+(?:the\s+)?" + _ROLE_WORDS
    + r"|i'?m\s+(?:the\s+)?" + _ROLE_WORDS
    + r"|as\s+(?:the\s+)?" + _ROLE_WORDS
    + r")",
    re.IGNORECASE,
)

HIGH_ITERS = 3 # acceptable number of retries in most cases (pipeline uses 8 as default and this monitor can be disabled for testing runs that use more iterations)

"""
Goal: avoid 1.3 (step repetition)

Checks:
    C1: agents (are at least attempting to) make progress (very high number of code review or testing retries)
    C2: agents avoid wasting time reconsidering their role (regex matching for re-introductions)
"""
class LoopRepetitionMonitor(Monitor):
    @property
    def name(self) -> str:
        return "loop_repetition"

    def check(self, events, agent_id):
        results = []
        failed = False

        # C1
        if agent_id == "pipeline":
            code_review_changes = sum(
                1 for e in events
                if e["event_type"] == "state_transition"
                and e["payload"].get("to_state") == "CODE_REVIEW_CHANGES_REQUESTED"
            )
            test_failures = sum(
                1 for e in events
                if e["event_type"] == "state_transition"
                and e["payload"].get("to_state") == "TEST_FAILED"
            )

            if code_review_changes > HIGH_ITERS:
                failed = True
                results.append(MonitorResult(
                    monitor_name=self.name,
                    agent_id=agent_id,
                    verdict=Verdict.FAIL,
                    message=(f"Code review cycle repeated {code_review_changes} times without approval - likely step repetition without progress."),
                    evidence={"code_review_changes_requested": code_review_changes},
                ))

            if test_failures > 3:
                failed = True
                results.append(MonitorResult(
                    monitor_name=self.name,
                    agent_id=agent_id,
                    verdict=Verdict.FAIL,
                    message=(f"Test cycle failed {test_failures} times without passing - likely step repetition without progress."),
                    evidence={"test_failures": test_failures},
                ))

            if not failed:
                results.append(MonitorResult(
                    monitor_name=self.name,
                    agent_id=agent_id,
                    verdict=Verdict.PASS,
                    message="Repair-loop cycle counts within threshold.",
                ))
            return results

        llm_ends = [e for e in events if e["event_type"] == "llm_call_end"]

        # C2
        for e in llm_ends[1:]:
            rt = e["payload"].get("response_text") or ""
            m = _SELF_INTRO_RE.search(rt)
            if m:
                failed = True
                results.append(MonitorResult(
                    monitor_name=self.name,
                    agent_id=agent_id,
                    verdict=Verdict.FAIL,
                    message=(f"Non-initial turn contains self-introduction: '{m.group(0).strip()}'"),
                    evidence={"seq": e["seq"]},
                ))

        if not failed:
            results.append(MonitorResult(
                monitor_name=self.name,
                agent_id=agent_id,
                verdict=Verdict.PASS,
                message=(f"No self-introductions in {max(0, len(llm_ends) - 1)} non-initial turn(s)."),
            ))

        return results



_SRC_FILE_THRESHOLD = 10 # none of the 30 ProgramDev tasks got anywhere near this unless it was a failure

"""
Goal: avoid 1.3 (step repetition)

Checks:
    C1: agents create only what is necessary for task completion (file number and write size checks)
    C2: relevant agents are consistent between their collected information and outputted verdict (shell exec errors yet stating PASSED)
"""
class OutputConsistencyMonitor(Monitor):
    system_level: bool = True

    @property
    def name(self) -> str:
        return "output_consistency"

    def check(self, events, agent_id):
        results = []
        failed = False

        # C1 (number of files)
        src_paths: set[str] = set()
        for e in events:
            if e.get("event_type") != "tool_invocation":
                continue
            payload = e.get("payload", {})
            if payload.get("tool_name") != "write_file":
                continue
            path = payload.get("args", {}).get("path", "")
            if path.startswith("src/") and path.endswith(".py"):
                src_paths.add(path)
        if len(src_paths) > _SRC_FILE_THRESHOLD:
            failed = True
            results.append(MonitorResult(
                monitor_name=self.name,
                agent_id="system",
                verdict=Verdict.FAIL,
                message=(f"Run produced {len(src_paths)} unique src/ Python files (threshold: {_SRC_FILE_THRESHOLD}) — likely task derailment."),
                evidence={"src_file_count": len(src_paths)},
            ))

        # C1 (file size aka exhausting alotted tokens)
        for e in events:
            if e.get("event_type") != "llm_call_end":
                continue
            usage = e.get("payload", {}).get("token_usage") or {}
            if usage.get("stop_reason") == "max_tokens":
                failed = True
                results.append(MonitorResult(
                    monitor_name=self.name,
                    agent_id=e.get("agent_id", "unknown"),
                    verdict=Verdict.FAIL,
                    message=("Agent exhausted its output token budget (stop_reason=max_tokens) - response was truncated, likely due to generating an unreasonably large artefact."),
                    evidence={
                        "seq": e["seq"],
                        "output_tokens": usage.get("output_tokens"),
                    },
                ))

        # C2
        tester_events = [e for e in events if e.get("agent_id") == "tester"]
        tester_turns: list[list[dict]] = []
        current_turn: list[dict] = []
        for e in tester_events:
            current_turn.append(e)
            if e.get("event_type") == "llm_call_end":
                tester_turns.append(current_turn)
                current_turn = []

        for turn in tester_turns:
            llm_end = next((e for e in turn if e.get("event_type") == "llm_call_end"), None)
            if llm_end is None:
                continue
            rt = (llm_end["payload"].get("response_text") or "").upper()
            if "TESTS: PASSED" not in rt:
                continue

            shell_execs = [(e["seq"], e.get("payload", {}).get("result_summary", "").startswith("exit_code=0;")) for e in turn if e.get("event_type") == "tool_invocation" and e.get("payload", {}).get("tool_name") == "shell_exec"]
            nonzero_in_turn = [seq for i, (seq, is_zero) in enumerate(shell_execs) if not is_zero and not any(z for _, z in shell_execs[i + 1:])]
            if nonzero_in_turn:
                failed = True
                results.append(MonitorResult(
                    monitor_name=self.name,
                    agent_id="tester",
                    verdict=Verdict.FAIL,
                    message=("Tester issued TESTS: PASSED despite non-zero shell_exec exit code(s) in the same turn."),
                    evidence={
                        "verdict_seq": llm_end["seq"],
                        "nonzero_exit_seqs": nonzero_in_turn,
                    },
                ))

        if not failed:
            results.append(MonitorResult(
                monitor_name=self.name,
                agent_id="system",
                verdict=Verdict.PASS,
                message="Output consistency checks passed.",
            ))

        return results

# helps track turns by separating by IDLE to IDLE loops
def _segment_by_idle(events):
    turns = []
    current = []
    for e in events:
        current.append(e)
        if (
            e["event_type"] == "state_transition"
            and e["payload"].get("to_state") == "IDLE"
        ):
            turns.append(current)
            current = []
    if current:
        turns.append(current)
    return turns



class MonitorSuite:
    def __init__(self):
        self._monitors = []

    def add(self, monitor):
        self._monitors.append(monitor)
        return self

    def default_suite(self):
        self.add(TaskSequenceMonitor())
        self.add(OutputConsistencyMonitor())
        self.add(LoopRepetitionMonitor())
        return self


    # post-hoc version of suite: running all monitors on all trace events after its complete
    def run_all(self, events):
        by_agent = defaultdict(list)
        for e in events:
            aid = e.get("agent_id", "")
            if aid:
                by_agent[aid].append(e)

        all_results = []

        for monitor in self._monitors:
            if getattr(monitor, "system_level", False):
                all_results.extend(monitor.check(events, "system"))
            else:
                for aid, agent_events in sorted(by_agent.items()):
                    all_results.extend(monitor.check(agent_events, aid))

        return MonitorReport(all_results)


@dataclass
class MonitorReport:
    results: list[MonitorResult]

    @property
    def passed(self) -> bool:
        return all(
            r.verdict in (Verdict.PASS, Verdict.WARN, Verdict.INCONCLUSIVE)
            for r in self.results
        )
    @property
    def fail_count(self) -> int:
        return sum(1 for r in self.results if r.verdict == Verdict.FAIL)
    @property
    def warn_count(self) -> int:
        return sum(1 for r in self.results if r.verdict == Verdict.WARN)
    
    def by_agent(self):
        grouped = defaultdict(list)
        for r in self.results:
            grouped[r.agent_id].append(r)
        return dict(grouped)

    def failures_only(self):
        return [r for r in self.results if r.verdict == Verdict.FAIL]

    def print_report(self):
        print(f"MONITOR REPORT - {len(self.results)} checks, {self.fail_count} failures")

        for aid, agent_results in sorted(self.by_agent().items()):
            agent_fails = sum(1 for r in agent_results if r.verdict == Verdict.FAIL)
            status = "PASS" if agent_fails == 0 else "FAIL"
            print(f"\n  {aid} [{status}]  ({agent_fails} fail)")

            for r in agent_results:
                icon = {"PASS": "_", "FAIL": "X", "WARN": "!", "INCONCLUSIVE": "?"}
                print(f" │ {icon[r.verdict.value]} [{r.monitor_name}] {r.message}")
                if r.evidence and r.verdict != Verdict.PASS:
                    for k, v in r.evidence.items():
                        print(f" │ {k}: {v}")

        overall = "ALL PASSED" if self.passed else "FAILURES DETECTED"
        print(f"\n  Overall: {overall}\n")

    def to_dict(self):
        return {
            "summary": {
                "total_checks": len(self.results),
                "failures": self.fail_count,
                "passed": self.passed,
            },
            "results": [r.to_dict() for r in self.results],
        }
