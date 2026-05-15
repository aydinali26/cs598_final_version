import json
import uuid
import hashlib
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

EVENT_LLM_CALL_START = "llm_call_start"
EVENT_LLM_CALL_END = "llm_call_end"
EVENT_TOOL_INVOCATION = "tool_invocation"
EVENT_STATE_TRANSITION = "state_transition"
EVENT_MESSAGE_PASS = "message_pass"
EVENT_AGENT_ERROR = "agent_error"
EVENT_PIPELINE_START = "pipeline_start"
EVENT_PIPELINE_END = "pipeline_end"

class TraceLogger:
    def __init__(self, log_dir="logs", run_id=None):
        self.run_id = run_id or uuid.uuid4().hex[:12]
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.log_path = self.log_dir / f"run_{self.run_id}.jsonl"
        self._event_seq = 0

        self._on_emit_callbacks = [] # callbacks for monitor suite and MRP

    def add_callback(self, fn) -> None:
        self._on_emit_callbacks.append(fn)
    def remove_callback(self, fn):
        if fn in self._on_emit_callbacks:
            self._on_emit_callbacks.remove(fn)

    # event tuple: (timestamp, agent id, event type, payload)
    def emit(self, agent_id, event_type, payload=None):
        self._event_seq += 1
        event = {"seq": self._event_seq, "timestamp": datetime.now(timezone.utc).isoformat(), "run_id": self.run_id, "agent_id": agent_id, "event_type": event_type, "payload": payload or {}}
        with open(self.log_path, "a") as f:
            f.write(json.dumps(event, default=str) + "\n")

        for cb in self._on_emit_callbacks:
            try:
                cb(event)
            except Exception as cb_exc:
                print(f"[trace_logger] callback {cb} raised {cb_exc!r}")

        return event

    def llm_call_start(self, agent_id, prompt_hash, model):
        return self.emit(agent_id, EVENT_LLM_CALL_START, {
            "prompt_hash": prompt_hash,
            "model": model,
        })
    def llm_call_end(self, agent_id, model, response_hash, latency_ms, token_usage=None, response_text=None):
        return self.emit(agent_id, EVENT_LLM_CALL_END, {
            "model": model,
            "response_hash": response_hash,
            "latency_ms": round(latency_ms, 2),
            "token_usage": token_usage or {},
            "response_text": response_text,
        })
    def tool_invocation(self, agent_id, tool_name, args, result_summary):
        return self.emit(agent_id, EVENT_TOOL_INVOCATION, {
            "tool_name": tool_name,
            "args": args,
            "result_summary": result_summary[:500],  # truncate large results
        })
    def state_transition(self, agent_id, from_state, to_state, trigger=""):
        return self.emit(agent_id, EVENT_STATE_TRANSITION, {
            "from_state": from_state,
            "to_state": to_state,
            "trigger": trigger,
        })
    def message_pass(self, sender_id, receiver_id, message_hash, byte_size):
        return self.emit(sender_id, EVENT_MESSAGE_PASS, {
            "receiver_id": receiver_id,
            "message_hash": message_hash,
            "byte_size": byte_size,
        })
    def agent_error(self, agent_id, error_type, message):
        return self.emit(agent_id, EVENT_AGENT_ERROR, {
            "error_type": error_type,
            "message": message[:1000],
        })
    def pipeline_start(self, task_description, agents):
        return self.emit("pipeline", EVENT_PIPELINE_START, {
            "task_description": task_description,
            "agents": agents,
        })
    def pipeline_end(self, status, summary=""):
        return self.emit("pipeline", EVENT_PIPELINE_END, {
            "status": status,
            "summary": summary,
        })

    def read_trace(self): # get list of events in trace (for monitor and mrp)
        if not self.log_path.exists():
            return []
        with open(self.log_path) as f:
            return [json.loads(line) for line in f if line.strip()]


def hash_content(content: str) -> str:
    return hashlib.sha256(content.encode()).hexdigest()[:16]