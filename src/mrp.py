import json
from collections import defaultdict
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from monitors import (LoopRepetitionMonitor, OutputConsistencyMonitor, TaskSequenceMonitor, Verdict)

_MAX_EXCHANGES = 8 # max orch/asst exchanges per phase (8 retries x 1 exchange each)
_MAX_RETRIES = 16 # max total retries (8 review + 8 test)
_MAX_MONITOR_FIRES = 4 # monitor fires this or more are considered assumed failure
_MAX_DIFF_MONITORS = 2 # if this or more many different monitors fire, also consider assumed failure

_FAILURE_PHASES = {"CODE_REVIEW_MAX_ITERATIONS", "TEST_MAX_ITERATIONS", "FAILED"}
_SUCCESS_PHASE = "COMPLETE"
_RETRY_TRIGGERS = {"review_retry", "test_retry"}

# major phase transitions, so they should reset exchange counters
_MAJOR_PHASES = {"INIT", "DEMAND_ANALYSIS", "CODING", "CODE_REVIEW", "TESTING", "DOCUMENTING", "COMPLETE", "FAILED"}

# Layered FSM representation
@dataclass(frozen=True)
class LayeredState:
    phase: str # ChatDevPhase.value for the current pipeline phase
    orch_exchanges: int # Orchestrator messages sent in the current phase (resets on major)
    asst_exchanges: int # Assistant messages sent in the current phase (resets on major)
    task_seq_fires: int # Cumulative FAIL verdicts from TaskSequenceMonitor
    loop_rep_fires: int # Cumulative FAIL verdicts from LoopRepetitionMonitor
    output_cons_fires: int # Cumulative FAIL verdicts from OutputConsistencyMonitor
    total_retries: int # Cumulative phase/iteration retries across entire run

    def _sort_key(self) -> tuple:
        return (self.phase, self.orch_exchanges, self.asst_exchanges, self.task_seq_fires, self.loop_rep_fires, self.output_cons_fires, self.total_retries,)

class StateClassification(str, Enum):
    ASSUMED_FAILURE = "assumed_failure"
    ASSUMED_SUCCESS = "assumed_success"
    UNKNOWN = "unknown"

@dataclass
class ObservedTransition:
    from_state: LayeredState
    action: str
    to_state: LayeredState
    tokens: int

INITIAL_STATE = LayeredState(
    phase="INIT",
    orch_exchanges=0,
    asst_exchanges=0,
    task_seq_fires=0,
    loop_rep_fires=0,
    output_cons_fires=0,
    total_retries=0,
)




class TraceProcessor: # converts raw trace into a seq of ObservedTransitions
    def __init__(self):
        self.current_state = INITIAL_STATE

    def process(self, events):
        """Walk events in sequence order and emit ObservedTransitions."""
        events_sorted = sorted(events, key=lambda e: e.get("seq", 0))

        monitors = {
            "task_sequence": TaskSequenceMonitor(),
            "loop_repetition": LoopRepetitionMonitor(),
            "output_consistency": OutputConsistencyMonitor(),
        }

        state = INITIAL_STATE
        transitions = []
        pending_tokens = 0
        phase_initiator = None
        current_major_phase = "INIT"

        for event in events_sorted:
            etype = event.get("event_type", "")
            payload = event.get("payload") or {}
            agent_id = event.get("agent_id", "")

            if etype == "llm_call_end":
                usage = payload.get("token_usage") or {}
                pending_tokens += usage.get("input_tokens", 0) + usage.get("output_tokens", 0)

            # collect potential fails from monitors
            new_fires: list[str] = []
            for mon_name, mon in monitors.items():
                for r in mon.update(event):
                    if r.verdict == Verdict.FAIL:
                        new_fires.append(mon_name)

            if etype == "state_transition" and agent_id == "pipeline":
                new_phase = payload.get("to_state", state.phase)
                trigger = payload.get("trigger", "")
                retry_delta = 1 if trigger in _RETRY_TRIGGERS else 0

                is_major = new_phase in _MAJOR_PHASES
                phase_changed = is_major and new_phase != current_major_phase
                new_state = LayeredState(
                    phase=new_phase,
                    orch_exchanges=0 if phase_changed else state.orch_exchanges, # reset only if major trans (eg not test or review iter)
                    asst_exchanges=0 if phase_changed else state.asst_exchanges, # ^
                    task_seq_fires=state.task_seq_fires,
                    loop_rep_fires=state.loop_rep_fires,
                    output_cons_fires=state.output_cons_fires,
                    total_retries=min(state.total_retries + retry_delta, _MAX_RETRIES),
                )
                transitions.append(ObservedTransition(state, f"phase_change:{state.phase}→{new_phase}", new_state, pending_tokens))
                pending_tokens = 0
                state = new_state
                if phase_changed:
                    current_major_phase = new_phase
                    phase_initiator = None

            elif etype == "message_pass":
                sender = agent_id
                receiver = payload.get("receiver_id", "")

                if phase_initiator is None:
                    phase_initiator = sender

                if sender == phase_initiator:
                    new_state = LayeredState(
                        phase=state.phase,
                        orch_exchanges=min(state.orch_exchanges + 1, _MAX_EXCHANGES),
                        asst_exchanges=state.asst_exchanges,
                        task_seq_fires=state.task_seq_fires,
                        loop_rep_fires=state.loop_rep_fires,
                        output_cons_fires=state.output_cons_fires,
                        total_retries=state.total_retries,
                    )
                else:
                    new_state = LayeredState(
                        phase=state.phase,
                        orch_exchanges=state.orch_exchanges,
                        asst_exchanges=min(state.asst_exchanges + 1, _MAX_EXCHANGES),
                        task_seq_fires=state.task_seq_fires,
                        loop_rep_fires=state.loop_rep_fires,
                        output_cons_fires=state.output_cons_fires,
                        total_retries=state.total_retries,
                    )
                transitions.append(ObservedTransition(state, f"message:{sender}→{receiver}", new_state, pending_tokens))
                pending_tokens = 0
                state = new_state

            elif etype == "tool_invocation":
                tool_name = payload.get("tool_name", "unknown_tool")
                transitions.append(ObservedTransition(state, f"tool:{tool_name}", state, pending_tokens))
                pending_tokens = 0

            elif etype == "pipeline_intervention" and payload.get("action") == "retry":
                new_state = LayeredState(
                    phase=state.phase,
                    orch_exchanges=state.orch_exchanges,
                    asst_exchanges=state.asst_exchanges,
                    task_seq_fires=state.task_seq_fires,
                    loop_rep_fires=state.loop_rep_fires,
                    output_cons_fires=state.output_cons_fires,
                    total_retries=min(state.total_retries + 1, _MAX_RETRIES),
                )
                transitions.append(ObservedTransition(
                    state, "retry", new_state, pending_tokens,
                ))
                pending_tokens = 0
                state = new_state

            for mon_name in new_fires:
                new_state = LayeredState(
                    phase=state.phase,
                    orch_exchanges=state.orch_exchanges,
                    asst_exchanges=state.asst_exchanges,
                    task_seq_fires=min(state.task_seq_fires + (1 if mon_name == "task_sequence" else 0), _MAX_MONITOR_FIRES),
                    loop_rep_fires=min(state.loop_rep_fires + (1 if mon_name == "loop_repetition" else 0), _MAX_MONITOR_FIRES),
                    output_cons_fires=min(state.output_cons_fires + (1 if mon_name == "output_consistency" else 0), _MAX_MONITOR_FIRES),
                    total_retries=state.total_retries,
                )
                transitions.append(ObservedTransition(
                    state, f"monitor_fire:{mon_name}", new_state, 0,
                ))
                state = new_state

        self.current_state = state
        return transitions



# runtime version for incremnetal trace processing similar to runtime monitor
class StreamingLayeredStateTracker:
    def __init__(
        self,
        mrp,
        pfail_threshold=None,
        etoken_threshold=None,
        on_intervention=None,
    ):
        self._mrp = mrp
        self._pfail_threshold = pfail_threshold
        self._etoken_threshold = etoken_threshold
        self._on_intervention = on_intervention
        self._current_state = INITIAL_STATE
        self._pending_tokens = 0
        self._phase_initiator = None
        self._current_major_phase = "INIT"
        self._monitors = {
            "task_sequence": TaskSequenceMonitor(),
            "loop_repetition": LoopRepetitionMonitor(),
            "output_consistency": OutputConsistencyMonitor(),
        }
        self._logger = None
        self._halted = False

    # same subscription wiring as runtime monitors
    def attach(self, logger):
        self._logger = logger
        logger.add_callback(self._on_event)
        return self
    def detach(self):
        if self._logger is not None:
            self._logger.remove_callback(self._on_event)
            self._logger = None
    def reset(self):
        for m in self._monitors.values():
            m.reset()
        self._current_state = INITIAL_STATE
        self._pending_tokens = 0
        self._phase_initiator = None
        self._current_major_phase = "INIT"
        self._halted = False

    @property
    def current_state(self):
        return self._current_state

    def predict(self):
        return self._mrp.predict(self._current_state)

    def should_halt(self): # specifically "sticky" in that if the threshold is crossed during any pt of phase (even if it goes back down right when a transition is going to happen), check still remains true
        if self._halted:
            return True
        if self._pfail_threshold is None and self._etoken_threshold is None:
            return False
        result = self.predict()
        if self._pfail_threshold is not None:
            p_fail = result.get("p_failure")
            if p_fail is not None and p_fail >= self._pfail_threshold:
                return True
        if self._etoken_threshold is not None:
            e_tok = result.get("expected_tokens")
            if e_tok is not None and e_tok >= self._etoken_threshold:
                return True
        return False

    def halt_reason(self):
        result = self.predict()
        return {
            "current_state": self._current_state,
            "p_failure": result.get("p_failure"),
            "expected_tokens": result.get("expected_tokens"),
            "pfail_threshold": self._pfail_threshold,
            "etoken_threshold": self._etoken_threshold,
        }

    def _on_event(self, event):
        etype    = event.get("event_type", "")
        payload  = event.get("payload") or {}
        agent_id = event.get("agent_id", "")

        if etype == "llm_call_end":
            usage = payload.get("token_usage") or {}
            self._pending_tokens += (usage.get("input_tokens", 0) + usage.get("output_tokens", 0)) # accum tokens

        # collect fail verdicts from monitors at runtime as well
        new_fires = []
        for mon_name, mon in self._monitors.items():
            for r in mon.update(event):
                if r.verdict == Verdict.FAIL:
                    new_fires.append(mon_name)

        state = self._current_state

        # pretty much same code as above trace processor for processing the diff event types incrementally
        if etype == "state_transition" and agent_id == "pipeline":
            new_phase = payload.get("to_state", state.phase)
            trigger = payload.get("trigger", "")
            retry_delta = 1 if trigger in _RETRY_TRIGGERS else 0

            is_major = new_phase in _MAJOR_PHASES
            phase_changed = is_major and new_phase != self._current_major_phase

            state = LayeredState(
                phase=new_phase,
                orch_exchanges=0 if phase_changed else state.orch_exchanges,
                asst_exchanges=0 if phase_changed else state.asst_exchanges,
                task_seq_fires=state.task_seq_fires,
                loop_rep_fires=state.loop_rep_fires,
                output_cons_fires=state.output_cons_fires,
                total_retries=min(state.total_retries + retry_delta, _MAX_RETRIES),
            )
            self._pending_tokens = 0
            if phase_changed:
                self._current_major_phase = new_phase
                self._phase_initiator = None

        elif etype == "message_pass":
            sender = agent_id
            if self._phase_initiator is None:
                self._phase_initiator = sender
            if sender == self._phase_initiator:
                state = LayeredState(
                    phase=state.phase,
                    orch_exchanges=min(state.orch_exchanges + 1, _MAX_EXCHANGES),
                    asst_exchanges=state.asst_exchanges,
                    task_seq_fires=state.task_seq_fires,
                    loop_rep_fires=state.loop_rep_fires,
                    output_cons_fires=state.output_cons_fires,
                    total_retries=state.total_retries,
                )
            else:
                state = LayeredState(
                    phase=state.phase,
                    orch_exchanges=state.orch_exchanges,
                    asst_exchanges=min(state.asst_exchanges + 1, _MAX_EXCHANGES),
                    task_seq_fires=state.task_seq_fires,
                    loop_rep_fires=state.loop_rep_fires,
                    output_cons_fires=state.output_cons_fires,
                    total_retries=state.total_retries,
                )
            self._pending_tokens = 0

        elif etype == "tool_invocation":
            self._pending_tokens = 0

        elif etype == "pipeline_intervention" and payload.get("action") == "retry":
            state = LayeredState(
                phase=state.phase,
                orch_exchanges=state.orch_exchanges,
                asst_exchanges=state.asst_exchanges,
                task_seq_fires=state.task_seq_fires,
                loop_rep_fires=state.loop_rep_fires,
                output_cons_fires=state.output_cons_fires,
                total_retries=min(state.total_retries + 1, _MAX_RETRIES),
            )
            self._pending_tokens = 0

        # collect potential fails from monitors
        for mon_name in new_fires:
            state = LayeredState(
                phase=state.phase,
                orch_exchanges=state.orch_exchanges,
                asst_exchanges=state.asst_exchanges,
                task_seq_fires=min(state.task_seq_fires + (1 if mon_name == "task_sequence" else 0), _MAX_MONITOR_FIRES),
                loop_rep_fires=min(state.loop_rep_fires + (1 if mon_name == "loop_repetition" else 0), _MAX_MONITOR_FIRES),
                output_cons_fires=min(state.output_cons_fires + (1 if mon_name == "output_consistency" else 0), _MAX_MONITOR_FIRES),
                total_retries=state.total_retries
            )

        self._current_state = state

        if not self._halted and self.should_halt():
            self._halted = True
            if self._on_intervention is not None:
                try:
                    self._on_intervention(self.halt_reason())
                except Exception as cb_exc:
                    print(f"[mrp_tracker] on_intervention raised {cb_exc!r}")

    # so that we can use "with" for suite and auto detach
    def __enter__(self):
        return self
    def __exit__(self, exc_type, exc_val, exc_tb):
        self.detach()




class SystemMRP:
    def __init__(self):
        self._counts = defaultdict(int) # (from_state, to_state) -> observation count
        self._out_counts = defaultdict(int) # from_state -> total outgoing count
        self._token_obs = defaultdict(list) # (from_state, to_state) -> [token observations]
        self._n_traces = 0

    def observe_trace(self, events):
        processor = TraceProcessor()
        for t in processor.process(events):
            key = (t.from_state, t.to_state)
            self._counts[key] += 1
            self._out_counts[t.from_state] += 1
            if t.tokens > 0:
                self._token_obs[key].append(t.tokens)
        self._n_traces += 1
        return processor.current_state

    def classify_state(self, state):
        if state.phase in _FAILURE_PHASES:
            return StateClassification.ASSUMED_FAILURE
        monitor_fires = [state.task_seq_fires, state.loop_rep_fires, state.output_cons_fires]
        if sum(1 for f in monitor_fires if f > 0) >= _MAX_DIFF_MONITORS:
            return StateClassification.ASSUMED_FAILURE
        if max(monitor_fires) >= _MAX_MONITOR_FIRES:
            return StateClassification.ASSUMED_FAILURE
        
        if state.phase == _SUCCESS_PHASE:
            return StateClassification.ASSUMED_SUCCESS
        
        return StateClassification.UNKNOWN # everything else

    def states(self):
        seen = set()
        for s, s_prime in self._counts:
            seen.add(s)
            seen.add(s_prime)
        return sorted(seen, key=lambda s: s._sort_key())

    # probabilities are empirically estimated (just count s to this s' / count s to all possible s')
    def transition_matrix(self):
        """Empirical P(s' | s) estimated from observation counts."""
        result = {}
        for (s, s_prime), count in self._counts.items():
            total = self._out_counts[s]
            if total == 0:
                continue
            result.setdefault(s, {})[s_prime] = count / total
        return result
    def avg_transition_tokens(self): # same empirical approach as ^, just take avg use)
        return {key: sum(vals) / len(vals) for key, vals in self._token_obs.items() if vals}

    def predict(self, current_state, max_iter=500, tol=1e-8):
        cls = self.classify_state(current_state)
        n_obs = self._out_counts[current_state]

        if cls == StateClassification.ASSUMED_SUCCESS:
            return {
                "classification": cls,
                "p_success": 1.0, # "value" of 1 for success
                "p_failure": 0.0, # ^ 0 for fail bc it is a success state
                "expected_tokens": 0.0,
                "n_observations": n_obs,
                "converged": True,
            }

        if cls == StateClassification.ASSUMED_FAILURE:
            return {
                "classification": cls,
                "p_success": 0.0, # opposite relatinoshi pas success state obviously, 0 "value" for success and 1 for fail
                "p_failure": 1.0,
                "expected_tokens": 0.0,
                "n_observations": n_obs,
                "converged": True,
            }

        all_states = self.states()
        if current_state not in set(all_states):
            return {
                "classification": cls,
                "p_success": None,
                "p_failure": None,
                "expected_tokens": None,
                "n_observations": 0,
                "converged": False,
            }

        v_suc, v_fail, v_tok, converged = self._value_iteration(all_states, max_iter, tol)
        return {
            "classification": cls,
            "p_success": round(v_suc[current_state], 8),
            "p_failure": round(v_fail[current_state], 8),
            "expected_tokens": round(v_tok[current_state], 2),
            "n_observations":  n_obs,
            "converged": converged,
        }

    def _value_iteration(self, states, max_iter, tol):
        tm = self.transition_matrix()
        avg_tok = self.avg_transition_tokens()

        v_suc = {}
        v_fail = {}
        v_tok = {}

        for s in states:
            cls = self.classify_state(s)
            if cls == StateClassification.ASSUMED_SUCCESS:
                v_suc[s] = 1.0; v_fail[s] = 0.0; v_tok[s] = 0.0
            elif cls == StateClassification.ASSUMED_FAILURE:
                v_suc[s] = 0.0; v_fail[s] = 1.0; v_tok[s] = 0.0
            else:
                v_suc[s] = 0.0; v_fail[s] = 0.0; v_tok[s] = 0.0

        converged = False
        for _ in range(max_iter):
            max_delta = 0.0
            new_suc = dict(v_suc)
            new_fail = dict(v_fail)
            new_tok = dict(v_tok)

            for s in states:
                if self.classify_state(s) != StateClassification.UNKNOWN:
                    continue
                neighbors = tm.get(s)
                if not neighbors:
                    continue
                self_prob = neighbors.get(s, 0.0)
                non_self_mass = 1.0 - self_prob

                if non_self_mass < 1e-12: # if there are technically outer trans but their probability is way too small to matter (for converging faster)
                    continue

                suc_sum = 0.0
                fail_sum = 0.0
                tok_sum = 0.0
                for s_prime, prob in neighbors.items():
                    if s_prime == s:
                        continue
                    suc_sum += prob * v_suc.get(s_prime, 0.0)
                    fail_sum += prob * v_fail.get(s_prime, 0.0)
                    tok_avg = avg_tok.get((s, s_prime), 0.0)
                    tok_sum += prob * (tok_avg + v_tok.get(s_prime, 0.0))

                self_tok = avg_tok.get((s, s), 0.0)
                new_s = suc_sum / non_self_mass
                new_f = fail_sum / non_self_mass
                new_t = (tok_sum + self_prob * self_tok) / non_self_mass

                max_delta = max(max_delta, abs(new_s - v_suc[s]), abs(new_f - v_fail[s]))
                new_suc[s]  = new_s
                new_fail[s] = new_f
                new_tok[s]  = new_t

            v_suc  = new_suc
            v_fail = new_fail
            v_tok  = new_tok

            if max_delta < tol:
                converged = True
                break

        return v_suc, v_fail, v_tok, converged

    def summary(self):
        all_states = self.states()
        if not all_states:
            return {"n_traces": self._n_traces, "n_states": 0, "states": []}

        v_suc, v_fail, v_tok, converged = self._value_iteration(all_states, 500, 1e-8)

        state_entries = []
        for s in all_states:
            cls = self.classify_state(s)
            out_edges = {
                f"{s_prime.phase}(o={s_prime.orch_exchanges},a={s_prime.asst_exchanges},"
                f"t={s_prime.task_seq_fires},{s_prime.loop_rep_fires},"
                f"{s_prime.output_cons_fires},"
                f"r={s_prime.total_retries})": round(cnt / self._out_counts[s], 4)
                for (from_s, s_prime), cnt in self._counts.items()
                if from_s == s
            } if self._out_counts[s] > 0 else {}

            state_entries.append({
                "state": {
                    "phase": s.phase,
                    "orch_exchanges": s.orch_exchanges,
                    "asst_exchanges": s.asst_exchanges,
                    "task_seq_fires": s.task_seq_fires,
                    "loop_rep_fires": s.loop_rep_fires,
                    "output_cons_fires": s.output_cons_fires,
                    "total_retries": s.total_retries,
                },
                "classification": cls.value,
                "n_outgoing_obs": self._out_counts[s],
                "p_success": round(v_suc[s], 6),
                "p_failure": round(v_fail[s], 6),
                "expected_tokens": round(v_tok[s], 2),
                "top_transitions": out_edges,
            })

        return {"n_traces": self._n_traces, "n_states": len(all_states), "value_iteration_converged": converged, "states": state_entries}

    def save(self, path): # serialize mrp into a json so we can loa dand re-use it
        data = {
            "n_traces": self._n_traces,
            "counts": [
                {"from": _state_to_dict(s), "to": _state_to_dict(sp), "count": c}
                for (s, sp), c in self._counts.items()
            ],
            "out_counts": [
                {"state": _state_to_dict(s), "count": c}
                for s, c in self._out_counts.items()
            ],
            "token_obs": [
                {"from": _state_to_dict(s), "to": _state_to_dict(sp), "tokens": toks}
                for (s, sp), toks in self._token_obs.items()
            ],
        }
        Path(path).write_text(json.dumps(data, indent=2))

    @classmethod
    def load(cls, path):
        data = json.loads(Path(path).read_text())
        mrp = cls()
        mrp._n_traces = data["n_traces"]
        for entry in data["counts"]:
            key = (_state_from_dict(entry["from"]), _state_from_dict(entry["to"]))
            mrp._counts[key] = entry["count"]
        for entry in data["out_counts"]:
            mrp._out_counts[_state_from_dict(entry["state"])] = entry["count"]
        for entry in data["token_obs"]:
            key = (_state_from_dict(entry["from"]), _state_from_dict(entry["to"]))
            mrp._token_obs[key] = entry["tokens"]
        return mrp

# helpers for conv
def _state_to_dict(s):
    return {
        "phase": s.phase,
        "orch_exchanges": s.orch_exchanges,
        "asst_exchanges": s.asst_exchanges,
        "task_seq_fires": s.task_seq_fires,
        "loop_rep_fires": s.loop_rep_fires,
        "output_cons_fires": s.output_cons_fires,
        "total_retries": s.total_retries,
    }
def _state_from_dict(d):
    return LayeredState(
        phase=d["phase"],
        orch_exchanges=d["orch_exchanges"],
        asst_exchanges=d["asst_exchanges"],
        task_seq_fires=d["task_seq_fires"],
        loop_rep_fires=d["loop_rep_fires"],
        output_cons_fires=d["output_cons_fires"],
        total_retries=d["total_retries"],
    )

def build_from_traces(trace_paths) -> SystemMRP:
    mrp = SystemMRP()
    for path in trace_paths:
        p = Path(path)
        if not p.exists():
            continue
        with open(p) as f:
            events = [json.loads(line) for line in f if line.strip()]
        if events:
            mrp.observe_trace(events)
    return mrp
